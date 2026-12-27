#include "StaticMeshBatch.hpp"
#include "StaticTreeSizing.hpp"
#include "CartesianSolidBatch.hpp"
#include "CartesianSpaceBatch.hpp"
#include "Geom/DyadicTree/ConstructionBatch.hpp"
#include "Geom/Setup/PreparationBatch.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "MaterialSizing.hpp"
#include "StationaryWallRefinement.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"
#include "CartesianArchiveBatch.hpp"
#include "Geom/Cartesian/PreparedCartesianWall.hpp"
#include "Geom/Cartesian/PreparedWallSizing.hpp"
#include "Geom/IO/BoundaryCGNS.hpp"
#include "LogicalSymmetryPlane.hpp"
#include "Geom/Setup/RecordBatch.hpp"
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

    DNDS_LOCAL_OPERATOR static BoundaryCGNSOptions WallOptions(int dim, const CartesianInput::CartesianWallSettings &settings,
                                                               std::optional<BoundarySymmetry> symmetry)
    {
        Geom::BoundaryCGNSOptions options;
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
        }
        return options;
    }

    BoundaryFileInput WallFile(int dim, const CartesianInput::CartesianWallSettings &settings,
                               const std::shared_ptr<Runtime::CommunicationContext> &context,
                               std::optional<BoundarySymmetry> symmetry)
    {
        auto options = WallOptions(dim, settings, std::move(symmetry));
        constexpr auto suffix = ".dnds.h5";
        const bool archive = settings.file.size() >= 8 && settings.file.compare(settings.file.size() - 8, 8, suffix) == 0;
        return {context, settings.file, std::move(options), archive};
    }

    BoundaryGeometry ReadCartesianWallSource(int dim, const CartesianInput::CartesianWallSettings &settings,
                                             const std::shared_ptr<Runtime::CommunicationContext> &context,
                                             std::optional<BoundarySymmetry> symmetry)
    {
        std::vector<std::optional<BoundaryFileInput>> requests;
        MPI::LocalStage(MPIInfo(context->Communicator()), [&]
                        { requests.emplace_back(WallFile(dim, settings, context, std::move(symmetry))); });
        auto walls = ReadBoundaryFiles(context, requests);
        return std::move(walls.front().value());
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

        CartesianArchiveBatch::Slot ReadStaticArchive(const Ingress::Input &request)
        {
            auto stage = request.progress.Stage("mesh/read-cartesian-archive");
            auto input = std::make_shared<Serializer::SerializerH5>(MPIInfo(request.context->Communicator()));
            input->OpenFile(request.settings.archive, true);
            auto rows = CartesianArchiveBatch::Read(request.dimension, request.context, input,
                                                    Serializer::ArrayGlobalOffset_EvenSplit, StaticBalance(request.settings));
            input->CloseFile();
            return rows;
        }

        /// Archives define the root frame. This transformation is local
        /// even when the archived frame differs from the configured one.
        DNDS_LOCAL_OPERATOR std::optional<BoundarySymmetry> WallPlane(
            int dimension, const CartesianInput::CartesianMeshSettings &settings, const CartesianArchiveBatch::Slot &archive)
        {
            if (settings.wall.symmetrySide < 0)
                return {};
            if (!archive)
                return LogicalSymmetryPlane::FromSettings(settings, dimension).AsBoundarySymmetry();
            auto frame = settings;
            std::visit([&](const auto &tree)
                       {
                const auto &rows = tree.rows;
                DNDS_check_throw_info(dimension == std::decay_t<decltype(tree)>::dimension, "Cartesian archive dimension mismatch");
                frame.side = rows.root.side;
                for (int axis = 0; axis < dimension; ++axis)
                {
                    frame.origin[axis] = rows.root.origin[axis];
                    frame.periodicAxes[axis] = rows.periodic.enabled[axis];
                    for (int column = 0; column < dimension; ++column)
                        frame.axes[axis][column] = rows.root.axes[axis][column];
                } }, *archive);
            return LogicalSymmetryPlane::FromSettings(frame, dimension).AsBoundarySymmetry();
        }

        /// Local cache construction is independent of the construction
        /// controller, its communication context and its progress callbacks.
        struct ImportCache
        {
            DNDS_LOCAL_OPERATOR static void CacheWall(const BoundaryGeometry &source,
                                                      const CartesianInput::CartesianMeshSettings &settings, StaticTreeSizing::Imports &imports, std::vector<WallBodyZones> &wallZones)
            {
                for (const auto &input : settings.wall.bodies)
                {
                    wallZones.push_back({input.id, input.zone, {}});
                    const real cap = input.size > 0 ? input.size : settings.wallResolution;
                    if (cap > 0)
                        imports.rules.emplace(input.id, WallSizeRule{input.id, cap, input.band});
                }
                if (!imports.seed && imports.rules.empty())
                    return;
                imports.wall = std::cref(source);
                imports.facets.resize(size_t(source.Size()));
                OMP::ForSetupRows(0, source.Size(), [&](index row)
                                  {
                    const auto body=source.Primitive(row).bodyId;
                    if(body<0 || (!imports.seed && !imports.rules.count(body))) return;
                    const auto face=source.PredicateGeometry(row);
                    auto &facet=imports.facets[row].emplace(ElementsGeometry::PreparedSimplex::Prepare(
                        ElementsGeometry::P1GeometryView(face.Type(),face.Coordinates().data(),face.Coordinates().cols())));
                    DNDS_check_throw_info(facet.ValidateGeometry()==ElementsGeometry::QueryStatus::Inside,"invalid wall sizing facet"); });
            }
            template <int dim>
            DNDS_LOCAL_OPERATOR static void AcceptWall(const CartesianWallBatch::Result &result, bool seed,
                                                       const DyadicTree::DistributedDyadicTree<dim> &tree, StaticTreeSizing::Imports &imports, std::vector<SolidBodyCertificate> &bodies)
            {
                const auto &wall = std::get<PreparedCartesianWall<dim>>(*result);
                if (seed)
                {
                    auto inside = wall.InsideBodies().Read();
                    for (index i = 0; i < tree.OwnedCount(); ++i)
                    {
                        if (!inside.View()[i].size())
                            continue;
                        const auto interval = tree.Codec().Interval(tree.OwnedNode(i));
                        auto &spans = imports.spans;
                        if (!spans.empty() && spans.back()[1] == interval.begin)
                            spans.back()[1] = interval.end;
                        else
                            spans.push_back({interval.begin, interval.end});
                    }
                    imports.seed = false;
                    return;
                }
                auto imported = wall.Certificates();
                bodies.insert(bodies.end(), std::make_move_iterator(imported.begin()), std::make_move_iterator(imported.end()));
            }
            DNDS_LOCAL_OPERATOR static void CachePassive(StaticTreeSizing::Imports &imports,
                                                         const PreparedMeshSizing &passive, const std::vector<SourcePose> &poses,
                                                         const CartesianInput::CartesianMeshSettings &settings, real minimum)
            {
                imports.material = true;
                imports.contributions = passive.PosedContributions(poses);
                for (const auto &item : imports.contributions)
                {
                    const auto &source = settings.meshSizeSources.at(size_t(item.source));
                    DNDS_check_throw_info(item.cap >= minimum,
                                          "inadmissible cap on " + source.file + " persistent cell " + std::to_string(item.persistentCell) +
                                              " required depth " + std::to_string(std::ceil(std::log2(settings.side / item.cap))));
                }
            }
        };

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
            StaticTreeSizing::Imports imports;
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
                imports.background = settings.baseSize;
                imports.contact = settings.wallResolution;
                imports.exclude = settings.excludeSolidInteriorFromSizing;
                imports.seed = Seed();
                imports.budget = batch;
                guards.maximumHoleVolumeFraction = settings.maximumHoleVolumeFraction;
                guards.minimumActiveVolumeFraction = settings.minimumActiveVolumeFraction;
                for (const auto &point : settings.requiredFluidProbes)
                    guards.requiredFluidProbes.emplace_back(point[0], point[1], point[2]);
                const auto ordering = settings.ordering == "morton" ? DyadicTree::SfcOrdering::Morton : DyadicTree::SfcOrdering::Hilbert;
                tree.emplace(DyadicTree::ConstructionBatch::Root<dim>(context, unsigned(settings.height), ordering));
                stage.emplace(progress.Stage("mesh/tree-initialize"));
            }

            void RequestWall(CartesianWallBatch::Slot &slot, const CartesianSpaceBatch::Result &result, bool seed)
            {
                const auto &space = std::get<CartesianCellSpace<dim>>(*result);
                slot.emplace(CartesianWallBatch::Input<dim>{space, *boundary, wallZones, seed ? std::vector<tPoint>{} : guards.requiredFluidProbes, {batch, 1}});
            }
            void SetSize(StaticTreeSizing::Slot &slot)
            {
                slot.emplace(StaticTreeSizing::Input<dim>{*tree, root, field, adaptation, periodic, imports, bodies, contacts, sizing});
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
            Members fresh, archives, seeded, imports, walls, passive, repairs;
            std::vector<Ingress::Result> results;
            bool hasFresh = false, hasSeed = false, hasPassive = false, profile = false, hasWalls = false,
                 hasImports = false, hasArchives = false, hasRepairs = false;

            Construction(const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
                         const std::vector<Ingress::Slot> &inputs) : group(control, context, inputs)
            {
                std::array<int, 8> live{};
                MPI::LocalStage(control, [&]
                                {
                    results.resize(inputs.size());
                    for (TreeMember &m : group.members)
                    {
                        const auto &s = m.request.settings;
                        if (s.wallRefinement.maximumLevel >= 0) repairs.emplace_back(m);
                        if (!s.wall.file.empty()) imports.emplace_back(m);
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
                    live[1] = !passive.empty(); live[3]=!walls.empty(); live[4]=!imports.empty();
                    live[5]=!archives.empty(); live[6]=!repairs.empty(); live[7]=!fresh.empty(); });
                MPI::AllreduceInPlace<MPI::Reduction::Max>(live, control.comm);
                hasSeed = live[0];
                hasPassive = live[1];
                profile = live[2];
                hasWalls = live[3];
                hasImports = live[4];
                hasArchives = live[5];
                hasRepairs = live[6];
                hasFresh = live[7];
            }

            void Import(std::vector<CartesianArchiveBatch::Slot> &images)
            {
                if (hasArchives)
                {
                    Setup::PrepareGroups(group.control, archives, [&](TreeMember &m)
                                         { images[m.slot] = ReadStaticArchive(m.request); }, "Cartesian archive import failed");
                }
                MPI::LocalStage(group.control, [&]
                                {
                    for (TreeMember &m : fresh)
                        std::visit([](auto &c) { c.Initialize(); }, m.state); });
                if (!hasImports)
                    return;
                std::vector<std::optional<BoundaryFileInput>> files;
                std::vector<std::optional<PreparedBoundaryQueries::Input>> sources;
                std::vector<Diagnostics::SetupProgress::Scope> stages;
                MPI::LocalStage(group.control, [&]
                                {
                    files.resize(results.size());
                    sources.resize(results.size());
                    for (TreeMember &m : imports)
                    {
                        stages.emplace_back(m.request.progress.Stage("mesh/read-boundary"));
                        auto plane = WallPlane(m.request.dimension, m.request.settings, images[m.slot]);
                        files[m.slot] = WallFile(m.request.dimension, m.request.settings.wall, m.request.context, std::move(plane));
                    } });
                auto walls = ReadBoundaryFiles(group.context, files);
                MPI::LocalStage(group.control, [&]
                                {
                    for (TreeMember &m : imports)
                        sources[m.slot].emplace(PreparedBoundaryQueries::Input{std::move(walls[m.slot].value()),
                            m.request.context, {size_t(m.request.settings.wall.maximumRequestsPerRound)}});
                    stages.clear(); });
                auto prepared = PreparedBoundaryQueries::PrepareBatch(group.context, sources);
                MPI::LocalStage(group.control, [&]
                                {
                    for(TreeMember &m:imports)
                    {
                        auto &boundary=prepared[m.slot].value();
                        std::visit([&](auto &c){
                            c.boundary.emplace(std::move(boundary));
                            if(!images[m.slot]) ImportCache::CacheWall(c.boundary->Source(),c.settings,c.imports,c.wallZones);
                        },m.state);
                    } });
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

            auto SpaceInputs(const Members &members)
            {
                std::vector<CartesianSpaceBatch::FreshSlot> slots;
                MPI::LocalStage(group.control, [&]
                                {
                    slots.resize(results.size());
                    for (TreeMember &m : members)
                        std::visit([&](auto &c) { c.SetSpace(slots[m.slot]); }, m.state); });
                return slots;
            }

            static void ReleaseContacts(const Members &members)
            {
                for (TreeMember &m : members)
                    std::visit([](auto &c)
                               { c.contacts = {}; }, m.state);
            }

            void Classify(const std::vector<CartesianSpaceBatch::Result> &spaces, bool seed)
            {
                const auto &members = seed ? seeded : walls;
                std::vector<CartesianWallBatch::Slot> slots;
                std::vector<Diagnostics::SetupProgress::Scope> stages;
                MPI::LocalStage(group.control, [&]
                                {
                    slots.resize(results.size());
                    for(TreeMember &m:members)
                    {
                        if(!seed) stages.emplace_back(m.request.progress.Stage("mesh/tree-wall"));
                        std::visit([&](auto &c){c.RequestWall(slots[m.slot],spaces[m.slot],seed);},m.state);
                    } });
                auto classified = CartesianWallBatch::Build(group.context, std::move(slots));
                MPI::LocalStage(group.control, [&]
                                {
                    for(TreeMember &m:members)
                        std::visit([&](auto &c){ImportCache::AcceptWall(classified[m.slot],seed,*c.tree,c.imports,c.bodies);},m.state); });
            }

            void Refine()
            {
                if (!hasFresh)
                    return;
                if (hasSeed)
                {
                    Size(seeded, "contact");
                    auto inputs = SpaceInputs(seeded);
                    auto seeds = CartesianSpaceBatch::BuildFresh(group.context, inputs);
                    ReleaseContacts(seeded);
                    Classify(seeds, true);
                }
                Size(fresh, "base");
                if (hasPassive)
                {
                    std::vector<std::optional<PreparedMeshSizing::Input>> sources;
                    MPI::LocalStage(group.control, [&]
                                    {
                        sources.resize(results.size());
                        for(TreeMember &m:passive)
                        {
                            std::visit([](auto &c){c.volumeStage.emplace(c.progress.Stage("mesh/volume-sizing"));},m.state);
                            sources[m.slot].emplace(PreparedMeshSizing::Input{m.request.dimension,m.request.settings,m.request.context});
                        } });
                    auto prepared = PreparedMeshSizing::PrepareBatch(group.context, sources);
                    MPI::LocalStage(group.control, [&]
                                    {
                        for(TreeMember &m:passive) std::visit([&](auto &c){
                            c.passive=std::move(prepared[m.slot]);
                            const auto poses=c.passive->ResolvePoses(c.request.motion);
                            ImportCache::CachePassive(c.imports,*c.passive,poses,c.settings,
                                std::max({c.request.minimumPassiveCap,c.adaptation.minimumSide,std::ldexp(c.root.side,-c.settings.maximumLevel)}));
                        },m.state); });
                    Size(passive, "passive");
                }
            }

            void Finish(CartesianArchiveBatch::Output &prepared)
            {
                auto &spaces = prepared.spaces;
                // Saved masks are authoritative, including the generation
                // and physical subface zones. Configured archives may also
                // require the newly imported wall for later IBM queries.
                MPI::LocalStage(group.control, [&]
                                {
                    for (size_t i = 0; i < prepared.masks.size(); ++i)
                        if (prepared.masks[i])
                            std::visit([&](auto &space) {
                                constexpr int dim = std::is_same_v<std::decay_t<decltype(space)>, CartesianCellSpace<2>> ? 2 : 3;
                                auto &solid = std::get<CartesianSolidMask<dim>>(*prepared.masks[i]);
                                std::shared_ptr<const PreparedBoundaryQueries> wall;
                                if (const auto &member = group.slots[i])
                                {
                                    auto &source = std::get<Candidate<dim>>(member->state).boundary;
                                    if (source) wall = std::make_shared<const PreparedBoundaryQueries>(std::move(*source));
                                }
                                results[i].emplace(StaticMesh<dim>{std::move(space), std::move(solid), std::move(wall), {}});
                            }, *spaces[i]); });
                if (hasFresh)
                {
                    if (hasWalls)
                        Classify(spaces, false);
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
                }
                if (!hasRepairs)
                    return;
                std::vector<StationaryRefinementBatch::Slot> requests;
                MPI::LocalStage(group.control, [&]
                                {
                    requests.resize(results.size());
                    for (TreeMember &m : repairs)
                        std::visit([&](auto &mesh) {
                            constexpr int dim = std::is_same_v<std::decay_t<decltype(mesh)>, StaticMesh<2>> ? 2 : 3;
                            requests[m.slot].emplace(StationaryRefinementBatch::Input<dim>{mesh, m.request.settings, m.request.progress});
                        }, *results[m.slot]); });
                StationaryRefinementBatch::Run(group.context, requests);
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

    struct StaticMeshBatch::Round::State
    {
        const MPIInfo control;
        Construction batch;
        CartesianArchiveBatch::Round assembly;
        double refinement = 0, submission = 0;

        State(const std::shared_ptr<Runtime::CommunicationContext> &context, const std::vector<Slot> &inputs)
            : control(context->Communicator()), batch(control, context, inputs) {}
    };

    StaticMeshBatch::Round::Round() = default;
    StaticMeshBatch::Round::~Round() = default;

    void StaticMeshBatch::Round::Submit(const std::shared_ptr<Runtime::CommunicationContext> &context,
                                        const std::vector<Slot> &inputs, std::vector<CartesianArchiveBatch::Slot> embedded)
    {
        DNDS_check_throw_info(context && !_state, "invalid Cartesian ingress submission");
        _state = std::make_unique<State>(context, inputs);
        auto &batch = _state->batch;
        MPI::LocalStage(_state->control, [&]
                        {
            if (embedded.empty()) embedded.resize(inputs.size());
            DNDS_check_throw_info(embedded.size() == inputs.size(), "invalid Cartesian checkpoint slots");
            for (size_t i = 0; i < inputs.size(); ++i)
                DNDS_check_throw_info(!inputs[i] || !embedded[i], "conflicting Cartesian ingress sources"); });
        batch.Import(embedded);
        const auto start = Clock::now();
        batch.Refine();
        const auto refined = Clock::now();
        auto destinations = batch.SpaceInputs(batch.fresh);
        _state->assembly.Submit(context, std::move(embedded), std::move(destinations));
        Construction::ReleaseContacts(batch.fresh);
        _state->refinement = std::chrono::duration<double>(refined - start).count();
        _state->submission = std::chrono::duration<double>(Clock::now() - refined).count();
    }

    std::vector<StaticMeshBatch::Result> StaticMeshBatch::Round::Wait()
    {
        DNDS_check_throw_info(_state, "no Cartesian ingress to finish");
        auto state = std::move(_state);
        auto &batch = state->batch;
        const auto start = Clock::now();
        auto spaces = state->assembly.Wait();
        const auto assembled = Clock::now();
        batch.Finish(spaces);
        batch.Report(state->refinement, state->submission + std::chrono::duration<double>(assembled - start).count(),
                     std::chrono::duration<double>(Clock::now() - assembled).count());
        return std::move(batch.results);
    }

    std::vector<StaticMeshBatch::Result> StaticMeshBatch::Build(
        const std::shared_ptr<Runtime::CommunicationContext> &context, const std::vector<Slot> &inputs)
    {
        Round round;
        round.Submit(context, inputs);
        return round.Wait();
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
