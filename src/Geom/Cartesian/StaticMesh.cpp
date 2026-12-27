#include "StaticMeshBatch.hpp"
#include "StaticTreeSizing.hpp"
#include "CartesianSolidBatch.hpp"
#include "CartesianSpaceBatch.hpp"
#include "Geom/DyadicTree/ConstructionBatch.hpp"
#include "Geom/Setup/PreparationBatch.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "MaterialSizing.hpp"
#include "StationaryWallRefinement.hpp"
#include <set>
#include "DNDS/Serializer/SerializerH5.hpp"
#include "Geom/Cartesian/CartesianSolidSnapshot.hpp"
#include "Geom/Cartesian/PreparedCartesianWall.hpp"
#include "Geom/Cartesian/PreparedWallSizing.hpp"
#include "Geom/IO/BoundaryCGNS.hpp"
#include "LogicalSymmetryPlane.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include "Geom/Access/GeometryRows.hpp"
#include <chrono>
#include <cstdio>

namespace DNDS::Geom::Cartesian
{
    namespace
    {
        using Clock = std::chrono::steady_clock;

        // One max reduction for all optional setup diagnostics. Each field
        // is a rank maximum, so timings need not sum to the rank-zero wall.
        using Timings = std::array<double, 18>;
        Timings MeasureSetup(
            const Geom::Cartesian::SizeUpdateCounters &size,
            const Geom::DyadicTree::TreeQueryCounters &mesh, uint64_t solidBoxes,
            double initialize, double assembly, double space, double solid)
        {
            const auto &balance = size.balance.queries;
            return {
                initialize - size.balanceSeconds - size.repartitionSeconds, size.repartitionSeconds,
                size.balanceSeconds - balance.contactSeconds, balance.contactSeconds + mesh.contactSeconds,
                assembly - mesh.contactSeconds, space, solid,
                double(size.localWorldBoxes), double(solidBoxes), double(size.peakLocalLeaves),
                double(balance.probes + mesh.probes), double(balance.remoteProbes + mesh.remoteProbes),
                double(balance.servedQueries + mesh.servedQueries), double(std::max(balance.peakPending, mesh.peakPending)),
                double(std::max(balance.peakReceived, mesh.peakReceived)), double(balance.exchange.sentBytes + mesh.exchange.sentBytes),
                double(size.migration.sentBytes), double(mesh.probes)};
        }
        void ReportSetup(const Timings &maxima)
        {
            const std::array<const char *, 18> names{
                "sizing_s", "repartition_s", "balance_other_s", "contacts_s", "assembly_s", "cell_space_s", "solid_s",
                "size_boxes", "solid_boxes", "peak_leaves", "probes", "remote_probes", "served_probes", "peak_pending",
                "peak_received", "contact_sent_bytes", "migration_sent_bytes", "assembly_probes"};
            nlohmann::ordered_json record;
            for (size_t i = 0; i < names.size(); ++i)
                record[names[i]] = maxima[i];
            std::fprintf(stderr, "CartesianSetupMax %s\n", record.dump().c_str());
        }

        template <int dim>
        ElementsGeometry::QueryBox WorldBox(const Box<dim> &box)
        {
            ElementsGeometry::QueryBox query;
            std::copy_n(box.lower.begin(), dim, query.lower.data());
            std::copy_n(box.upper.begin(), dim, query.upper.data());
            return query;
        }

        template <int dim>
        SizeField<dim> AnalyticalSizing(SizeField<dim> field, const std::vector<SolidBodyCertificate> &bodies,
                                        real background, real contact, bool exclude)
        {
            if (bodies.empty() || (!exclude && !contact))
                return field;
            return [field = std::move(field), bodies, background, contact, exclude](const Box<dim> &box)
            {
                const auto query = WorldBox(box);
                bool touches = false;
                for (const auto &body : bodies)
                {
                    const auto relation = SolidDetail::Query(body, query);
                    if (exclude && relation == RegionBoxRelation::Inside)
                        return SizeEnvelope{background, background, 1};
                    touches |= relation == RegionBoxRelation::Uncertain;
                }
                auto value = field(box);
                if (contact > 0 && touches)
                    value.lower = std::min(value.lower, contact);
                if (exclude)
                    value.upper = background;
                return value;
            };
        }

        template <int dim>
        void ConfigureSizing(const CartesianInput::CartesianMeshSettings &settings, SizeField<dim> &field,
                             SizeUpdateSettings &adaptation, std::vector<SolidBodyCertificate> &bodies)
        {
            field = RegionalSizing<dim>(settings, 1);
            ConfigureConstruction(adaptation, settings);
            adaptation.minimumSide = settings.minimumSide > 0 ? settings.minimumSide : std::ldexp(settings.side, -settings.maximumLevel);
            adaptation.maximumLevel = unsigned(settings.maximumLevel);
            // Permit finite level-wise propagation of balancing repairs;
            // zero is an intentional no-repair budget in the tree API.
            adaptation.balanceRoundLimit = unsigned(settings.maximumLevel) + 1;
            adaptation.balanceMode = StaticBalance(settings);
            for (const auto &input : settings.solids)
                bodies.push_back(SolidBodyCertificate::Analytic(input.id, input.zone, input.region.Build(dim)));
            if (settings.wall.file.empty() || !settings.excludeSolidInteriorFromSizing)
                field = AnalyticalSizing<dim>(std::move(field), bodies, settings.baseSize, settings.wallResolution, settings.excludeSolidInteriorFromSizing);
        }

        // Project only certified interior spans. Redistribution changes rank
        // cuts, while every descendant remains in its seed's SFC interval.
        using Span = std::array<uint64_t, 2>;
        template <int dim>
        std::vector<Span> InteriorSpans(const PreparedCartesianWall<dim> &wall,
                                        const DyadicTree::DistributedDyadicTree<dim> &tree)
        {
            std::vector<Span> spans;
            tree.Context()->LocalStage([&]
                                       {
                auto inside = wall.InsideBodies().Read();
                for (index i = 0; i < tree.OwnedCount(); ++i)
                {
                    if (inside.View()[i].size() == 0) continue;
                    const auto interval = tree.Codec().Interval(tree.OwnedNode(i));
                    if (!spans.empty() && spans.back()[1] == interval.begin)
                        spans.back()[1] = interval.end;
                    else
                        spans.push_back({interval.begin, interval.end});
                } });
            return spans;
        }

        template <int dim>
        SizePreparation<dim> ExcludeInterior(std::vector<Span> spans, SizePreparation<dim> caps, real background)
        {
            return [spans = std::move(spans), caps = std::move(caps), background](
                       const auto &tree, const auto &root, auto phase, const auto &keys,
                       const SizeField<dim> &base, uint64_t version) -> SizeField<dim>
            {
                const auto context = tree.Context();
                std::vector<std::vector<index>> send;
                context->LocalStage([&]
                                    {
                    send.resize(tree.Size());
                    for (size_t i = 0; i < spans.size(); ++i)
                    {
                        const int first = tree.Directory().Owner(spans[i][0]);
                        const int last = tree.Directory().Owner(spans[i][1] - 1);
                        for (int peer = first; peer <= last; ++peer)
                            if (tree.Directory().Cuts()[peer] < tree.Directory().Cuts()[peer+1])
                                send[peer].push_back(index(i));
                    } });
                const auto received = Setup::ExchangeRecords(context, spans, send);
                SizeField<dim> prepared;
                if (caps)
                    prepared = caps(tree, root, phase, keys, base, version);
                SizeField<dim> result;
                context->LocalStage([&]
                                    {
                    if (!caps) prepared = base;
                    auto read = received.rows.Read();
                    const auto rows = ReadGeometryRows<2>(read);
                    const RootQueryGeometry<dim> geometry(root, tree.Topology().Height());
                    std::set<std::array<uint64_t, 6>> interior;
                    // Both source rank order and the full-scan keys are in SFC order.
                    index i = 0;
                    for (const auto &key : keys)
                    {
                        const auto cell = tree.Codec().Interval(key);
                        while (i < received.rows.RowCount() && rows(i, 1) <= cell.begin) ++i;
                        if (i < received.rows.RowCount() && rows(i, 0) <= cell.begin && cell.end <= rows(i, 1))
                            interior.insert(SolidDetail::BoxControl(geometry.CellBounds(key)));
                    }
                    result = [interior = std::move(interior), prepared = std::move(prepared), background, version](const Box<dim> &box) {
                        if (interior.count(SolidDetail::BoxControl(WorldBox(box))))
                            return SizeEnvelope{background, background, version};
                        return prepared(box);
                    }; });
                return result;
            };
        }
    }

    template <int dim>
    Sizing::SizeField<dim> RegionalSizing(const CartesianInput::CartesianMeshSettings &settings, uint64_t version)
    {
        std::vector<SizeField<dim>> providers{Sizing::ConstantSize<dim>(settings.baseSize, version)};
        for (const auto &input : settings.sizeRegions)
            providers.push_back(Sizing::RegionSize<dim>(input.region.Build(dim), input.size, settings.baseSize, version));
        auto field = Sizing::MinimumSizeField<dim>(std::move(providers), version);
        if (settings.sizingExclusions.empty())
            return field;
        std::vector<AnalyticRegion> exclusions;
        for (const auto &region : settings.sizingExclusions)
            exclusions.push_back(region.Build(dim));
        return [field = std::move(field), exclusions = std::move(exclusions), background = settings.baseSize, version](const Box<dim> &box)
        {
            const auto query = WorldBox(box);
            for (const auto &region : exclusions)
                if (region.Classify(query) == RegionBoxRelation::Inside)
                    return SizeEnvelope{background, background, version};
            auto value = field(box);
            value.upper = background;
            return value;
        };
    }

    template Sizing::SizeField<2> RegionalSizing<2>(const CartesianInput::CartesianMeshSettings &, uint64_t);
    template Sizing::SizeField<3> RegionalSizing<3>(const CartesianInput::CartesianMeshSettings &, uint64_t);

    BoundaryGeometry ReadCartesianWallSource(int dim, const CartesianInput::CartesianWallSettings &settings,
                                             const std::shared_ptr<Runtime::CommunicationContext> &context,
                                             std::optional<BoundarySymmetry> symmetry)
    {
        Geom::BoundaryCGNSOptions options;
        context->LocalStage([&]
                            {
            options.physicalDimension = dim;
            options.readerRank = settings.readerRank;
            DNDS_check_throw_info(settings.distribution == "metis" || settings.distribution == "even", "wall.distribution must be metis or even");
            options.distribution = settings.distribution == "metis" ? Geom::BoundaryDistribution::Metis : Geom::BoundaryDistribution::Even;
            options.repartition = settings.repartition;
            options.checkSelfIntersections = settings.checkSelfIntersections;
            DNDS_check_throw_info(bool(symmetry) == (settings.symmetrySide >= 0), "missing or unexpected Cartesian wall symmetry plane");
            options.symmetry = std::move(symmetry);
            for (const auto &input : settings.bodies)
            {
                Geom::BoundaryWallSelection selection{input.id, input.name, {}};
                for (const auto &patch : input.patches)
                    selection.patches.push_back({patch.id, patch.nameOrPath});
                options.walls.push_back(std::move(selection));
            } });
        constexpr auto suffix = ".dnds.h5";
        const bool archive = settings.file.size() >= 8 && settings.file.compare(settings.file.size() - 8, 8, suffix) == 0;
        return archive ? Geom::ReadBoundaryArchive(MPIInfo(context->Communicator()), settings.file, options, context)
                       : Geom::ReadBoundaryCGNS(MPIInfo(context->Communicator()), settings.file, options, context);
    }

    PreparedBoundaryQueries ReadCartesianWall(int dim, const CartesianInput::CartesianWallSettings &settings,
                                              const std::shared_ptr<Runtime::CommunicationContext> &context,
                                              std::optional<BoundarySymmetry> symmetry)
    {
        auto wall = ReadCartesianWallSource(dim, settings, context, std::move(symmetry));
        BoundaryQuerySettings queries;
        queries.maximumRequestsPerRound = size_t(settings.maximumRequestsPerRound);
        return PreparedBoundaryQueries::Prepare(std::move(wall), context, queries);
    }

    DyadicTree::BalanceMode StaticBalance(const CartesianInput::CartesianMeshSettings &settings)
    {
        if (settings.balance == "face")
            return DyadicTree::BalanceMode::Face;
        if (settings.balance == "faceEdge")
            return DyadicTree::BalanceMode::FaceEdge;
        DNDS_check_throw_info(settings.balance == "full", "unknown Cartesian balance mode");
        return DyadicTree::BalanceMode::Full;
    }

    namespace
    {
        using Ingress = StaticMeshBatch;

        template <int dim>
        StaticMesh<dim> ReadStaticArchive(const Ingress::Input &request)
        {
            const auto &settings = request.settings;
            const auto &context = request.context;
            const auto &progress = request.progress;
            auto stage = progress.Stage("mesh/read-cartesian-archive");
            auto input = std::make_shared<Serializer::SerializerH5>(MPIInfo(context->Communicator()));
            input->OpenFile(settings.archive, true);
            DyadicTree::BalanceMode storedBalance;
            auto loaded = CartesianSolidSnapshot<dim>::ReadMesh(context, input, Serializer::ArrayGlobalOffset_EvenSplit, &storedBalance);
            input->CloseFile();
            auto &space = loaded.first;
            const auto requestedBalance = StaticBalance(settings);
            if (requestedBalance > storedBalance)
                DNDS_check_throw_info(space.Mesh().Periodic().IsBalanced(space.Mesh().Topology(), requestedBalance),
                                      "Cartesian archive fails requested 2:1 balance");
            std::shared_ptr<const PreparedBoundaryQueries> wall;
            if (!settings.wall.file.empty())
            {
                std::optional<BoundarySymmetry> symmetry;
                if (settings.wall.symmetrySide >= 0)
                    context->LocalStage([&]
                                        {
                        auto frame = settings;
                        const auto &root = space.Mesh().Root();
                        frame.side = root.side;
                        for (int axis = 0; axis < dim; ++axis)
                        {
                            frame.origin[axis] = root.origin[axis];
                            frame.periodicAxes[axis] = space.Mesh().Periodic().enabled[axis];
                            for (int column = 0; column < dim; ++column)
                                frame.axes[axis][column] = root.axes[axis][column];
                        }
                        symmetry = LogicalSymmetryPlane::FromSettings(frame, dim).AsBoundarySymmetry(); });
                wall = std::make_shared<const PreparedBoundaryQueries>(ReadCartesianWall(dim, settings.wall, context, symmetry));
            }
            StaticMesh<dim> result{std::move(space), std::move(loaded.second), std::move(wall), nullptr};
            return result;
        }

        /// Stable candidate storage through the contact seed, regional pass,
        /// optional material pass and final admission. No phase can mutate
        /// a tree or mask that was previously handed to a numerical operator.
        template <int dim>
        struct Candidate
        {
            const Ingress::Input &request;
            const CartesianInput::CartesianMeshSettings &settings;
            const std::shared_ptr<Runtime::CommunicationContext> &context;
            const Diagnostics::SetupProgress &progress;
            size_t batch;
            CartesianRoot<dim> root;
            SizeField<dim> field;
            SizeUpdateSettings adaptation;
            PeriodicAxes<dim> periodic;
            std::array<int32_t, 2 * dim> zones;
            SolidGuardSettings guards;
            std::vector<SolidBodyCertificate> bodies;
            SizePreparation<dim> preparation, sizingPreparation;
            std::vector<WallSizeRule> surfaceRules;
            std::vector<WallBodyZones> wallZones;
            std::optional<PreparedBoundaryQueries> boundary;
            std::shared_ptr<const PreparedMeshSizing> passive;
            std::optional<DyadicTree::DistributedDyadicTree<dim>> tree;
            DyadicTree::LeafFaceContacts<dim> contacts;
            SizeUpdateCounters sizing;
            std::optional<Diagnostics::SetupProgress::Scope> stage, volumeStage;
            uint64_t solidBoxes = 0;

            explicit Candidate(const Ingress::Input &in)
                : request(in), settings(in.settings), context(in.context), progress(in.progress),
                  batch(size_t(settings.wall.maximumFacetsPerRound)) {}

            bool Seed() const { return !settings.wall.file.empty() && settings.excludeSolidInteriorFromSizing; }
            // Candidate is the controller's staging area. It owns the
            // communication context, progress and imported field adapters.
            // Only the sizing, contact and mask operators are leaf kernels.
            void Initialize()
            {
                root.side = settings.side;
                for (int axis = 0; axis < dim; ++axis)
                {
                    root.origin[axis] = settings.origin[axis];
                    periodic.enabled[axis] = settings.periodicAxes[axis];
                    for (int row = 0; row < dim; ++row)
                        root.axes[row][axis] = settings.axes[row][axis];
                }
                for (int side = 0; side < 2 * dim; ++side)
                    zones[side] = periodic.enabled[side / 2] ? 0 : settings.boundaryZones[side];
                ConfigureSizing<dim>(settings, field, adaptation, bodies);
                guards.maximumHoleVolumeFraction = settings.maximumHoleVolumeFraction;
                guards.minimumActiveVolumeFraction = settings.minimumActiveVolumeFraction;
                for (const auto &point : settings.requiredFluidProbes)
                    guards.requiredFluidProbes.emplace_back(point[0], point[1], point[2]);
                const auto ordering = settings.ordering == "morton" ? DyadicTree::SfcOrdering::Morton : DyadicTree::SfcOrdering::Hilbert;
                tree.emplace(DyadicTree::ConstructionBatch::Root<dim>(context, unsigned(settings.height), ordering));
                stage.emplace(progress.Stage("mesh/tree-initialize"));
            }

            SizeField<dim> ApplyInterior(SizeField<dim> prepared) const
            {
                context->LocalStage([&]
                                    { prepared = AnalyticalSizing<dim>(std::move(prepared), bodies, settings.baseSize, settings.wallResolution, true); });
                return prepared;
            }

            void ReadWall()
            {
                auto stage = progress.Stage("mesh/read-boundary");
                std::vector<WallSizeRule> sizing;
                context->LocalStage([&]
                                    {
                    for (const auto &input : settings.wall.bodies)
                    {
                        wallZones.push_back({input.id, input.zone, {}});
                        const real cap = input.size > 0 ? input.size : settings.wallResolution;
                        if (cap > 0)
                            sizing.push_back({input.id, cap, input.band});
                        surfaceRules.push_back({input.id, cap > 0 ? cap : settings.baseSize, 0});
                    } });
                boundary.emplace(ReadCartesianWall(dim, settings.wall, context,
                                                   settings.wall.symmetrySide < 0 ? std::optional<BoundarySymmetry>{} : std::optional<BoundarySymmetry>{LogicalSymmetryPlane::FromSettings(settings, dim).AsBoundarySymmetry()}));

                if (!sizing.empty())
                    sizingPreparation = PreparedWallSizing<dim>::Prepare(
                                            boundary->Source(), context, std::move(sizing), {size_t(settings.wall.maximumFacetsPerRound), 1})
                                            .Preparation();
                if (!Seed())
                {
                    preparation = std::move(sizingPreparation);
                    return;
                }
                auto surface = PreparedWallSizing<dim>::Prepare(boundary->Source(), context, std::move(surfaceRules),
                                                                {batch, 1, settings.baseSize});
                preparation = [this, surface = std::move(surface)](const auto &current, const auto &frame,
                                                                   auto phase, const auto &keys, const auto &base, uint64_t version)
                {
                    if (!sizingPreparation)
                        return ApplyInterior(surface.Evaluate(current, frame, phase, keys, base, version));
                    auto all = sizingPreparation(current, frame, phase, keys, base, version);
                    return ApplyInterior(surface.Evaluate(current, frame, phase, keys, all, version));
                };
            }

            void Classify(const CartesianSpaceBatch::Result &result, bool seed)
            {
                const auto &space = std::get<CartesianCellSpace<dim>>(*result);
                if (seed)
                {
                    const auto classified = PreparedCartesianWall<dim>::Prepare(space, *boundary, wallZones, {}, {batch, 1});
                    auto spans = InteriorSpans(classified, *tree);
                    context->LocalStage([&]
                                        {
                        preparation = ExcludeInterior<dim>(std::move(spans), std::move(sizingPreparation), settings.baseSize);
                        if (!bodies.empty())
                            preparation = [this, imported = std::move(preparation)](const auto &...args)
                            { return ApplyInterior(imported(args...)); }; });
                    return;
                }
                auto wallStage = progress.Stage("mesh/tree-wall");
                auto prepared = PreparedCartesianWall<dim>::Prepare(space, *boundary, std::move(wallZones),
                                                                    guards.requiredFluidProbes, {batch, 1});
                context->LocalStage([&]
                                    {
                    auto imported = prepared.Certificates();
                    bodies.insert(bodies.end(), std::make_move_iterator(imported.begin()), std::make_move_iterator(imported.end())); });
            }

            void ReadPassive()
            {
                volumeStage.emplace(progress.Stage("mesh/volume-sizing"));
                passive = std::make_shared<PreparedMeshSizing>(dim, settings, context);
                auto contributions = passive->Contributions(request.motion);
                context->LocalStage([&]
                                    {
                    for(const auto &item:contributions)
                    {
                        const auto &source=settings.meshSizeSources.at(size_t(item.source));
                        DNDS_check_throw_info(item.cap>=std::max({request.minimumPassiveCap,adaptation.minimumSide,std::ldexp(root.side,-settings.maximumLevel)}),
                            "inadmissible cap on "+source.file+" persistent cell "+std::to_string(item.persistentCell)+
                            " required depth "+std::to_string(std::ceil(std::log2(root.side/item.cap))));
                    } });
                // Rebuild the remote cap table for the current ownership at
                // each split and on the final balanced publication. Imported
                // interior spans and analytical solids wrap the complete field.
                const bool admitted = Seed();
                preparation = [this, admitted, walls = std::move(preparation), contributions = std::move(contributions)](const auto &current, const auto &frame, auto phase, const auto &keys,
                                                                                                                         const auto &base, uint64_t version)
                {
                    auto caps = EvaluateDistributedSize(current, frame, contributions, settings.baseSize, version, nullptr,
                                                        bool(periodic.Mask()), adaptation.sizingRoute);
                    SizeField<dim> merged;
                    context->LocalStage([&]
                                        {
                        DNDS_check_throw_info(keys.size()==caps.size(),"incomplete passive sizing scan");
                        const RootQueryGeometry<dim> geometry(frame,current.Topology().Height());
                        std::map<std::array<uint64_t,6>,real> limits;
                        for(size_t j=0;j<caps.size();++j)
                        {
                            if(caps[j]>=settings.baseSize)continue;
                            const auto key=SolidDetail::BoxControl(geometry.CellBounds(keys[j]));
                            auto &limit=limits.try_emplace(key,caps[j]).first->second;
                            limit=std::min(limit,caps[j]);
                        }
                        merged=[limits=std::move(limits),base](const Box<dim> &box){
                            auto value=base(box);
                            if(auto it=limits.find(SolidDetail::BoxControl(WorldBox(box)));it!=limits.end())
                                value.lower=std::min(value.lower,it->second);
                            return value;
                        }; });
                    if (walls)
                        merged = walls(current, frame, phase, keys, merged, version);
                    if (!admitted && settings.excludeSolidInteriorFromSizing)
                        context->LocalStage([&]
                                            { merged = AnalyticalSizing<dim>(std::move(merged), bodies, settings.baseSize, settings.wallResolution, true); });
                    return merged;
                };
            }

            void SetSize(StaticTreeSizing::Slot &slot)
            {
                slot.emplace(StaticTreeSizing::Input<dim>{*tree, root, field, adaptation, periodic, preparation, contacts, sizing});
            }

            void SetSpace(CartesianSpaceBatch::FreshSlot &slot)
            {
                slot.emplace(CartesianSpaceBatch::Fresh<dim>{*tree, root, zones, periodic, contacts});
            }

            void SetMask(CartesianSolidBatch::Slot &slot, const CartesianSpaceBatch::Result &source)
            {
                const auto &space = std::get<CartesianCellSpace<dim>>(*source);
                solidBoxes = bodies.empty() ? 0 : uint64_t(space.Cells().NumOwned());
                slot.emplace(CartesianSolidBatch::Input<dim>{space, std::move(bodies), std::move(guards)});
            }

            void Publish(Ingress::Result &result, CartesianSpaceBatch::Result &space, CartesianSolidBatch::Mask &solid)
            {
                result.emplace(StaticMesh<dim>{std::get<CartesianCellSpace<dim>>(std::move(*space)),
                                               std::get<CartesianSolidMask<dim>>(std::move(*solid)),
                                               boundary ? std::make_shared<const PreparedBoundaryQueries>(std::move(*boundary)) : nullptr,
                                               std::move(passive)});
                stage.reset();
            }
        };

        struct TreeMember : Setup::MeshMember
        {
            const Ingress::Input &request;
            std::variant<Candidate<2>, Candidate<3>> state;
            static MPIInfo Membership(const Ingress::Input &r)
            {
                DNDS_check_throw_info(r.context, "Cartesian mesh requires a communication context");
                return MPIInfo(r.context->Communicator());
            }
            explicit TreeMember(const Ingress::Input &r)
                : MeshMember(Membership(r)), request(r), state(std::in_place_type<Candidate<2>>, r)
            {
                r.settings.Validate(r.dimension);
                DNDS_check_throw_info(r.settings.wall.readerRank < mpi.size, "bare-BC reader rank outside domain");
                if (r.dimension == 3)
                    state.emplace<Candidate<3>>(r);
            }

            std::string Describe() const
            {
                return std::to_string(request.dimension) + "/" + std::to_string(request.profile) + "/" +
                       nlohmann::ordered_json(request.settings).dump();
            }
        };

        /// An archive carries a complete grid. Each fresh grid proceeds
        /// through the same ordered collective rounds, even on an empty rank.
        struct Construction
        {
            using Members = std::vector<std::reference_wrapper<TreeMember>>;
            Setup::MeshGroup<TreeMember> group;
            Members fresh, archives, seeded, walls, passive, repairs;
            std::vector<Ingress::Result> results;
            bool hasSeed = false, hasPassive = false, profile = false;

            Construction(const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
                         const std::vector<Ingress::Slot> &inputs) : group(control, context, inputs)
            {
                std::array<int, 3> live{};
                MPI::LocalStage(control, [&]
                                {
                    results.resize(inputs.size());
                    for (TreeMember &m : group.members)
                    {
                        const auto &s = m.request.settings;
                        if (s.wallRefinement.maximumLevel >= 0) repairs.emplace_back(m);
                        if (!s.archive.empty())
                        {
                            archives.emplace_back(m);
                            continue;
                        }
                        fresh.emplace_back(m);
                        if (!s.wall.file.empty())
                        {
                            walls.emplace_back(m);
                            if (s.excludeSolidInteriorFromSizing) seeded.emplace_back(m);
                        }
                        if (!s.meshSizeSources.empty()) passive.emplace_back(m);
                        live[2] |= m.request.profile;
                    }
                    live[0] = !seeded.empty();
                    live[1] = !passive.empty(); });
                MPI::AllreduceInPlace<MPI::Reduction::Max>(live, control.comm);
                hasSeed = live[0];
                hasPassive = live[1];
                profile = live[2];
            }

            void Import()
            {
                Setup::PrepareGroups(group.control, archives, [&](TreeMember &m)
                                     {
                    if (m.request.dimension == 2) results[m.slot].emplace(ReadStaticArchive<2>(m.request));
                    else results[m.slot].emplace(ReadStaticArchive<3>(m.request)); }, "Cartesian archive import failed");
                MPI::LocalStage(group.control, [&]
                                {
                    for (TreeMember &m : fresh)
                        std::visit([](auto &c) { c.Initialize(); }, m.state); });
                Setup::PrepareGroups(group.control, walls, [](TreeMember &m)
                                     { std::visit([](auto &c)
                                                  { c.ReadWall(); }, m.state); }, "Cartesian wall import failed");
            }

            void Size(const Members &members, const std::string &name)
            {
                std::vector<StaticTreeSizing::Slot> slots;
                MPI::LocalStage(group.control, [&]
                                {
                    slots.resize(results.size());
                    for (TreeMember &m : members)
                        std::visit([&](auto &c) { c.SetSize(slots[m.slot]); }, m.state); });
                StaticTreeSizing::Run(group.context, slots);
                for (TreeMember &m : members)
                    std::visit([&](auto &c)
                               {
                        c.volumeStage.reset();
                        if (m.request.profile) ReportConstruction(name.c_str(), m.request.settings, c.sizing, m.mpi.rank); }, m.state);
            }

            auto Spaces(bool seed)
            {
                std::vector<CartesianSpaceBatch::FreshSlot> slots;
                MPI::LocalStage(group.control, [&]
                                {
                    slots.resize(results.size());
                    for (TreeMember &m : seed ? seeded : fresh)
                        std::visit([&](auto &c) { c.SetSpace(slots[m.slot]); }, m.state); });
                auto spaces = CartesianSpaceBatch::BuildFresh(group.context, slots);
                for (TreeMember &m : seed ? seeded : fresh)
                    std::visit([](auto &c)
                               { c.contacts = {}; }, m.state);
                return spaces;
            }

            void Refine()
            {
                if (hasSeed)
                {
                    Size(seeded, "contact");
                    auto seeds = Spaces(true);
                    Setup::PrepareGroups(group.control, seeded, [&](TreeMember &m)
                                         { std::visit([&](auto &c)
                                                      { c.Classify(seeds[m.slot], true); }, m.state); }, "Cartesian seed classification failed");
                }
                Size(fresh, "base");
                if (hasPassive)
                {
                    Setup::PrepareGroups(group.control, passive, [&](TreeMember &m)
                                         { std::visit([](auto &c)
                                                      { c.ReadPassive(); }, m.state); }, "Cartesian passive mesh import failed");
                    Size(passive, "passive");
                }
            }

            void Finish(std::vector<CartesianSpaceBatch::Result> &spaces)
            {
                Setup::PrepareGroups(group.control, walls, [&](TreeMember &m)
                                     { std::visit([&](auto &c)
                                                  { c.Classify(spaces[m.slot], false); }, m.state); }, "Cartesian wall classification failed");
                std::vector<CartesianSolidBatch::Slot> masks;
                MPI::LocalStage(group.control, [&]
                                {
                    masks.resize(results.size());
                    for (TreeMember &m : fresh)
                        std::visit([&](auto &c) { c.SetMask(masks[m.slot], spaces[m.slot]); }, m.state); });
                auto solids = CartesianSolidBatch::Build(group.context, std::move(masks));
                MPI::LocalStage(group.control, [&]
                                {
                    for (TreeMember &m : fresh)
                        std::visit([&](auto &c) { c.Publish(results[m.slot], spaces[m.slot], solids[m.slot]); }, m.state); });
                Setup::PrepareGroups(group.control, repairs, [&](TreeMember &m)
                                     { std::visit([&](auto &grid)
                                                  { RefineStationaryWall(grid, m.request.settings, m.request.progress); },
                                                  *results[m.slot]); }, "Cartesian stationary wall repair failed");
            }

            void Report(double refinement, double assembly, double solids)
            {
                if (!profile)
                    return;
                std::vector<double> packed;
                MPI::LocalStage(group.control, [&]
                                {
                    packed.resize(CheckedSize::Multiply(results.size(), Timings{}.size()));
                    for (TreeMember &m : fresh)
                        std::visit([&](const auto &c)
                                   {
                            const auto values = MeasureSetup(c.sizing, {}, c.solidBoxes, refinement, assembly, 0, solids);
                            std::copy(values.begin(), values.end(), packed.begin() + values.size() * m.slot); }, m.state); });
                MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<double>{packed.data(), packed.size()}, group.control.comm);
                MPI::LocalStage(group.control, [&]
                                {
                    for (TreeMember &m : fresh)
                        if (m.request.profile && m.mpi.rank == 0)
                        {
                            Timings values;
                            std::copy_n(packed.begin() + values.size() * m.slot, values.size(), values.begin());
                            ReportSetup(values);
                        } });
            }
        };
    }

    std::vector<StaticMeshBatch::Result> StaticMeshBatch::Build(
        const std::shared_ptr<Runtime::CommunicationContext> &context, const std::vector<Slot> &inputs)
    {
        DNDS_check_throw_info(context, "Cartesian ingress requires a control communicator");
        const MPIInfo control(context->Communicator());
        Construction batch(control, context, inputs);
        if (inputs.empty())
            return {};
        batch.Import();
        const auto start = Clock::now();
        batch.Refine();
        const auto refined = Clock::now();
        auto spaces = batch.Spaces(false);
        const auto assembled = Clock::now();
        batch.Finish(spaces);
        batch.Report(std::chrono::duration<double>(refined - start).count(), std::chrono::duration<double>(assembled - refined).count(),
                     std::chrono::duration<double>(Clock::now() - assembled).count());
        return std::move(batch.results);
    }

    template <int dim>
    StaticMesh<dim> BuildStaticMesh(const CartesianInput::CartesianMeshSettings &settings,
                                    const std::shared_ptr<Runtime::CommunicationContext> &context,
                                    Diagnostics::SetupProgress progress, bool profile, const SourceMotion &motion, real minimumPassiveCap)
    {
        auto result = StaticMeshBatch::Build(context, {StaticMeshBatch::Input{dim, settings, context, progress, profile, motion, minimumPassiveCap}});
        return std::get<StaticMesh<dim>>(std::move(*result.front()));
    }

    template <int dim>
    CartesianCellSpace<dim> UpdateAnalyticalSizing(const CartesianCellSpace<dim> &current,
                                                   const CartesianInput::CartesianMeshSettings &settings,
                                                   const PreparedMeshSizing *passive, const SourceMotion &motion, bool solverPlacement)
    {
        const auto &mesh = current.Mesh();
        const auto &old = mesh.Topology();
        const auto &context = old.Context();
        SizeField<dim> field;
        SizeUpdateSettings adaptation;
        std::vector<SolidBodyCertificate> bodies;
        std::string controls;
        context->LocalStage([&]
                            {
            current.ValidateFor(mesh);
            settings.Validate(dim);
            const auto ordering = settings.ordering == "morton" ? DyadicTree::SfcOrdering::Morton : DyadicTree::SfcOrdering::Hilbert;
            DNDS_check_throw_info(settings.wall.file.empty() && settings.side == mesh.Root().side &&
                                      unsigned(settings.height) == old.Topology().Height() && ordering == old.Codec().Ordering(),
                                  "analytical adaptation requires a compatible tree and analytic sizes");
            for (int axis = 0; axis < dim; ++axis)
            {
                DNDS_check_throw_info(mesh.Root().origin[axis] == settings.origin[axis] &&
                                          mesh.Periodic().enabled[axis] == settings.periodicAxes[axis],
                                      "analytical adaptation cannot change the root or periodic axes");
                for (int row = 0; row < dim; ++row)
                    DNDS_check_throw_info(mesh.Root().axes[row][axis] == settings.axes[row][axis],
                                          "analytical adaptation cannot rotate the root");
                if (!settings.periodicAxes[axis])
                    for (int side : {2 * axis, 2 * axis + 1})
                        DNDS_check_throw_info(mesh.BoundaryZones()[side] == settings.boundaryZones[side],
                                              "analytical adaptation cannot relabel the root");
            }
            ConfigureSizing<dim>(settings, field, adaptation, bodies);
            controls = nlohmann::ordered_json(settings).dump(); });
        Setup::AgreeControl(context, controls);
        // This is an update of distributed leaves. Permit coarsening on
        // retreat and keep ownership unless an SFC cut becomes overloaded.
        DyadicTree::LeafFaceContacts<dim> contacts;
        context->Preflight(bool(passive) == !settings.meshSizeSources.empty(), "missing or unexpected cached material sizing source");
        auto tree = old;
        if (passive)
        {
            auto excluded = [&](const auto &box)
            {
                if (settings.excludeSolidInteriorFromSizing)
                    for (const auto &body : bodies)
                        if (SolidDetail::Query(body, box) == RegionBoxRelation::Inside)
                            return true;
                return false;
            };
            tree = PrepareDistributedSizeUpdate<dim>(old, mesh.Root(), passive->Contributions(motion), settings.baseSize,
                                                     1, adaptation, nullptr, {}, nullptr, {}, mesh.Periodic(), field, false, excluded);
        }
        else
            tree = PrepareSizeUpdate<dim>(old, mesh.Root(), field, 1, adaptation, {}, nullptr,
                                          {}, {}, nullptr, mesh.Periodic(), &contacts);
        const auto count = tree.OwnedCount();
        bool redistribute = false;
        if (solverPlacement)
        {
            const auto total = MPI::AllreduceValue<MPI::Reduction::Sum>(count, context->Communicator());
            const auto peak = MPI::AllreduceValue<MPI::Reduction::Max>(count, context->Communicator());
            redistribute = peak > 1.1 * double(total) / tree.Size() + 1;
        }
        if (redistribute)
        {
            const auto cuts = tree.WeightedCuts(std::vector<double>(size_t(count), 1));
            tree = tree.Repartition(cuts);
            contacts = {};
        }
        int changed = tree.OwnedCount() != old.OwnedCount();
        for (index i = 0; !changed && i < tree.OwnedCount(); ++i)
            changed = !(old.OwnedNode(i) == tree.OwnedNode(i));
        if (!MPI::AllreduceValue<MPI::Reduction::Max>(changed, context->Communicator()))
            return current;
        return CartesianCellSpace<dim>::Build(CartesianTreeMesh<dim>::Build(std::move(tree), mesh.Root(), nullptr,
                                                                            mesh.BoundaryZones(), mesh.Periodic(),
                                                                            (redistribute || passive) ? nullptr : &contacts));
    }

    template CartesianCellSpace<2> UpdateAnalyticalSizing<2>(const CartesianCellSpace<2> &, const CartesianInput::CartesianMeshSettings &, const PreparedMeshSizing *, const SourceMotion &, bool);
    template CartesianCellSpace<3> UpdateAnalyticalSizing<3>(const CartesianCellSpace<3> &, const CartesianInput::CartesianMeshSettings &, const PreparedMeshSizing *, const SourceMotion &, bool);
    template StaticMesh<2> BuildStaticMesh<2>(const CartesianInput::CartesianMeshSettings &, const std::shared_ptr<Runtime::CommunicationContext> &, Diagnostics::SetupProgress, bool, const SourceMotion &, real);
    template StaticMesh<3> BuildStaticMesh<3>(const CartesianInput::CartesianMeshSettings &, const std::shared_ptr<Runtime::CommunicationContext> &, Diagnostics::SetupProgress, bool, const SourceMotion &, real);
}
