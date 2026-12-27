#include "Geom/Setup/PreparationBatch.hpp"
#include <cstdlib>
#include "BackgroundConstruction.hpp"
#include "TreeOversetRuntime.hpp"
#include "MaterialMotion.hpp"
#include "Cauchy/Core/DomainPlacement.hpp"
#include "Cauchy/Core/DomainMesh.hpp"
#include "Cauchy/Core/Simulation.hpp"
#include "Geom/Cartesian/StaticMesh.hpp"
#include "Geom/Cartesian/MaterialSizing.hpp"
#include "Geom/TreeOverset/NativeMigration.hpp"
#include <algorithm>

namespace DNDS::Cauchy
{
    namespace CT = Geom::Cartesian;
    namespace DT = Geom::DyadicTree;

    CartesianMeshSettings InitialBackgroundSizing(const SimulationConfig &config, index bg, real time)
    {
        const auto &mesh = config.Domains().at(bg).settings.mesh;
        auto cart = PosedBackgroundSizing(config, time).value_or(mesh.cartesian);
        cart.meshSizeSources.clear();
        if (mesh.dimension == 3 && config.TreeOverset()->foregroundPolicy == "B" && cart.balance == "face")
            cart.balance = "faceEdge";
        return cart;
    }

    BackgroundOrdering::BackgroundOrdering(const DomainPlacement &placement, index bg)
        : ranks(placement.Group(bg).ranks)
    {
        std::vector<int> position(placement.Size(), -1);
        for (size_t i = 0; i < ranks.size(); ++i)
            position[ranks[i]] = int(i);
        for (int r = 0; r < placement.Size(); ++r)
            if (position[r] < 0)
            {
                position[r] = int(ranks.size());
                ranks.push_back(r);
            }
        MPI_Comm ordered = MPI_COMM_NULL;
        MPI_Comm_split(placement.Control(), 0, position[placement.Rank()], &ordered);
        context = Runtime::CommunicationContext::Adopt(ordered);
    }

    Geom::Cartesian::SourceMotion ForegroundSourceMotion(const SimulationConfig &config, real begin, real end)
    {
        return [&config, begin, end](const std::string &name, real radius)
        {
            for (const auto &body : config.TreeOverset()->foreground)
                if (body.domain == name)
                    for (const auto &d : config.Domains())
                        if (d.placement.name == name)
                            return MaterialMotion(d.settings.motion, d.settings.mesh.dimension, begin, end, radius);
            DNDS_check_throw_info(false, "unknown passive foreground motion " + name);
            return CT::SourcePose{};
        };
    }

    namespace
    {
        template <int dim>
        std::optional<PreparedDomainGeometry> Sized(const SimulationConfig &config, const DomainPlacement &placement, index bg)
        {
            using Tree = DT::DistributedDyadicTree<dim>;
            using Geom::Setup::PreparationFailures;
            const auto &group = *config.TreeOverset();
            const auto &cart = config.Domains().at(bg).settings.mesh.cartesian;
            const auto initial = InitialBackgroundSizing(config, bg, 0);
            const auto context = BackgroundOrdering(placement, bg).context;
            const bool member = placement.DomainRank(bg) >= 0;
            auto size = ResolveOversetSizing(config, 0, 1);
            const auto ordering = cart.ordering == "morton" ? DT::SfcOrdering::Morton : DT::SfcOrdering::Hilbert;
            Runtime::Array<uint32_t> keys(Runtime::RowLayout::Dense(0, dim + 1));
            CT::CartesianRoot<dim> root;
            CT::PeriodicAxes<dim> periodic;
            std::array<int32_t, 2 * dim> zones{};
            root.side = initial.side;
            for (int i = 0; i < dim; ++i)
            {
                root.origin[i] = initial.origin[i];
                periodic.enabled[i] = initial.periodicAxes[i];
                for (int j = 0; j < dim; ++j)
                    root.axes[i][j] = initial.axes[i][j];
                for (int s : {2 * i, 2 * i + 1})
                    zones[s] = periodic.enabled[i] ? 0 : initial.boundaryZones[s];
            }
            // A partition-only run needs the same base grid and foreground
            // inputs as regular startup. Keep one slot per fitted size source
            // plus the BG, even on ranks outside the background prefix.
            const MPIInfo control(context->Communicator());
            const size_t bodies = size ? size->foreground.size() : 0;
            std::optional<DomainConfig> background;
            std::vector<DomainSetupTimings> timings(bodies + 1);
            std::vector<std::optional<DomainMeshInput>> inputs(bodies + 1);
            std::vector<CT::MeshSizeSource> sources(bodies);
            MPI::LocalStage(control, [&]
                            {
                if (member)
                {
                    background.emplace(config.Domains().at(bg)).settings.mesh.cartesian = initial;
                    inputs.back().emplace(DomainMeshInput{*background, placement.Context(bg), timings.back(), {}});
                }
                for (size_t b = 0; b < bodies; ++b)
                {
                    const auto &body = group.foreground[b];
                    const auto &domains = config.Domains();
                    const auto found = std::find_if(domains.begin(), domains.end(), [&](const auto &d)
                                                   { return d.placement.name == body.domain; });
                    DNDS_check_throw_info(found != domains.end(), "unknown sizing foreground");
                    const index id = found - domains.begin();
                    if (placement.DomainRank(id) < 0) continue;
                    inputs[b].emplace(DomainMeshInput{*found, placement.Context(id), timings[b], {}});
                    auto &spec = sources[b];
                    spec.multiplier = body.sizeMultiplier;
                    spec.padding = Geom::ElementsGeometry::NonnegativeSumUpper(body.sizePadding,
                        group.motionInterval > 0 ? body.displacement : 0);
                    if (group.motionInterval > 0)
                        spec.pose = MaterialMotion(found->settings.motion, dim, 0, 0, 0).pose;
                } });
            auto prepared = ReadDomainGeometries(context, inputs);
            std::vector<ssp<Geom::UnstructuredMesh>> meshes;
            MPI::LocalStage(control, [&]
                            {
                if (member)
                    prepared.back()->VisitSource([&](const auto &base) {
                        if constexpr (std::is_same_v<std::decay_t<decltype(base)>, CartesianDomainSource<dim>>)
                        {
                            DNDS_check_throw_info(base.solid.Faces().NumActiveOwned() == base.space.Cells().NumOwned(),
                                                  "sized background requires initially fluid cells");
                            keys = base.space.Mesh().Topology().OwnedKeys();
                        }
                        else DNDS_check_throw_info(false, "unexpected background geometry");
                    });
                meshes.resize(bodies);
                for (size_t b = 0; b < bodies; ++b)
                    if (prepared[b]) meshes[b] = prepared[b]->UnstructuredOwner();
                prepared.clear(); });
            auto tree = Tree::FromOwnedArray(context, cart.height, ordering, std::move(keys));
            if (size)
            {
                if (!cart.meshSizeSources.empty())
                {
                    std::vector<std::optional<CT::PreparedMeshSizing::Input>> passive(1);
                    if (member)
                        passive.front().emplace(CT::PreparedMeshSizing::Input{dim, cart, placement.Context(bg)});
                    auto fields = CT::PreparedMeshSizing::PrepareBatch(context, passive);
                    MPI::LocalStage(control, [&]
                                    {
                        if (member)
                            size->owned = fields.front()->LocalContributions(ForegroundSourceMotion(config, 0, group.motionInterval)); });
                }
                std::vector<std::optional<CT::MaterialSizeInput>> sizing(bodies);
                MPI::LocalStage(control, [&]
                                {
                    for(size_t b=0;b<bodies;++b)
                        if(meshes[b] && !size->foreground[b].cellField.empty())
                        {
                            const auto &body=group.foreground[b];
                            sizing[b].emplace(CT::MaterialSizeInput{*meshes[b],body.sizeField,body.averageMinPasses});
                        } });
                auto fields = CT::PrepareMaterialSizes(context, sizing);
                MPI::LocalStage(MPIInfo(context->Communicator()), [&]
                                {
                    for (size_t b = 0; b < bodies; ++b)
                    {
                        if (!meshes[b]) continue;
                        sources[b].cellSize = fields[b].get();
                        const auto start = size->owned.size();
                        CT::AppendLocalSizeContributions(size->owned, *meshes[b], sources[b]);
                        for (size_t i = start; i < size->owned.size(); ++i)
                        {
                            size->owned[i].requireContained = true;
                            size->owned[i].source = int(b);
                        }
                    } });
                sizing.clear();
                sources.clear();
                fields.clear();
                meshes.clear();
                auto &options = size->settings;
                options.allowCoarsening = false;
                options.redistributeRefinement = true;
                options.construction.eligibleRanks = int(placement.Group(bg).ranks.size());
                options.balanceMode = CT::StaticBalance(initial);
                CT::DistributedSizeUpdateCounters measured;
                tree = CT::PrepareDistributedSizeUpdate<dim>(tree, root, size->owned, size->backgroundCap, size->version,
                                                             options, &measured, {}, nullptr, {}, periodic, std::get<CT::SizeField<dim>>(size->field));
                if (std::getenv("DNDS_CAUCHY_PROFILE_CARTESIAN_SETUP"))
                    CT::ReportConstruction("fitted", cart, measured.tree, tree.Rank());
            }
            std::optional<PreparedDomainGeometry> result;
            context->Preflight(member || !tree.OwnedCount(), "sized tree has leaves outside the BG");
            PreparationFailures finalFailure;
            if (member)
                try
                {
                    auto finalTree = Tree::FromOwnedArray(placement.Context(bg), cart.height, ordering, tree.OwnedKeys());
                    auto space = CT::CartesianCellSpace<dim>::Build(CT::CartesianTreeMesh<dim>::Build(std::move(finalTree), root, nullptr, zones, periodic));
                    result.emplace(space, CT::CartesianSolidMask<dim>::Prepare(space, {}));
                }
                catch (...)
                {
                    finalFailure.Record();
                }
            finalFailure.Agree(context, "failed to restore sized tree domain order");
            return result;
        }
    }
    std::optional<PreparedDomainGeometry> BuildSizedBackground(const SimulationConfig &config, const DomainPlacement &placement, index background)
    {
        return config.Domains()[background].settings.mesh.dimension == 2 ? Sized<2>(config, placement, background) : Sized<3>(config, placement, background);
    }
}
