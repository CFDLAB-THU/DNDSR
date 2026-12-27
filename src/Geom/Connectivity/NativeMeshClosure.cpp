#include "Geom/Connectivity/NativeMeshClosure.hpp"
#include "Geom/Connectivity/AdjacencyRegistry.hpp"
#include "Geom/Setup/GhostRows.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "Geom/Transition/NativeMeshAssembler.hpp"

namespace DNDS::Geom
{
    namespace
    {
        using Registry = AdjacencyRegistry;
        struct Closure : Setup::MeshMember
        {
            const NativeOwnedMeshData &source;
            bool includeNodeData;
            Registry registry;
            std::optional<MeshAdjacency> cone, support;
            std::optional<MeshAdjacencyRead> inverseRead;
            std::optional<CompiledGhostTree> tree;
            std::vector<Setup::GhostRows> routes;
            std::optional<NativeCellClosure> result;
            template <class T>
            using Columns = std::vector<Setup::PartitionColumn<T>>;
            std::tuple<Columns<ElemInfo>, Columns<NodePeriodicBits>, Columns<real>, Columns<index>> payloads;

            explicit Closure(const CellClosureInput &in)
                : MeshMember(in.mpi), source(in.source), includeNodeData(in.includeNodeData), registry(in.mpi) {}

            DNDS_LOCAL_OPERATOR std::string Describe()
            {
                const auto &cells = source.spaces.at(EntityKind::Cell), &nodes = source.spaces.at(EntityKind::Node);
                const auto &cones = source.relations[size_t(MeshRelation::CellNodes)];
                DNDS_check_throw_info(!cells.NumGhost() && !nodes.NumGhost() && source.cellInfo && cones,
                                      "construction closure requires authoritative owned cell/node inputs");
                DNDS_check_throw_info(!source.periodic || source.cellNodesPbi,
                                      "periodic construction closure requires incidence images");
                cone.emplace(Adj::Cell2Node, cells, nodes, *cones);
                registry.Register(cone->Read());
                const auto &neighbors = source.relations[size_t(MeshRelation::CellCells)];
                const auto &stars = source.relations[size_t(MeshRelation::NodeCells)];
                std::string description = source.periodic ? "periodic/" : "regular/";
                if (includeNodeData)
                    description += "nodes/";
                if (source.cellCellsComplete && neighbors)
                {
                    support.emplace(Adj::Cell2Cell, cells, cells, *neighbors);
                    return description + "neighbors";
                }
                if (stars)
                {
                    support.emplace(Adj::Node2Cell, nodes, cells, *stars);
                    return description + "stars";
                }
                inverseRead.emplace(cone->Read());
                return description + "inverse";
            }

            DNDS_LOCAL_OPERATOR void Compile(std::optional<MeshAdjacency> inverse)
            {
                if (inverseRead)
                    support.emplace(std::move(inverse.value()));
                registry.Register(support->Read());
                GhostSpec spec;
                if (support->Kind() == Adj::Cell2Cell)
                {
                    // Isolated cells still require all of their remote nodes.
                    spec = GhostSpec{{{EntityKind::Cell, {Adj::Cell2Node}, EntityKind::Node},
                                      {EntityKind::Cell, {Adj::Cell2Cell}, EntityKind::Cell},
                                      {EntityKind::Cell, {Adj::Cell2Cell, Adj::Cell2Node}, EntityKind::Node}}};
                }
                else
                    spec = GhostSpec{{{EntityKind::Cell, {Adj::Cell2Node, support->Kind()}, EntityKind::Cell},
                                      {EntityKind::Cell, {Adj::Cell2Node, support->Kind(), Adj::Cell2Node}, EntityKind::Node}}};
                tree.emplace(CompiledGhostTree::compile(spec));
            }

            template <class T>
            void Append(Runtime::ArrayPair<T> &pair, const Runtime::Array<T> &values)
            {
                routes.at(size_t(EntityKind::Cell)).Append(pair, values, payloads);
            }

            DNDS_LOCAL_OPERATOR void PrepareColumns()
            {
                Append(result->cellInfo, *source.cellInfo);
                if (source.periodic)
                    Append(result->cellNodesPbi.emplace(), *source.cellNodesPbi);
                if (includeNodeData)
                {
                    const auto &nodes = routes.at(size_t(EntityKind::Node));
                    nodes.Append(result->coordinates.emplace(), source.coords.value(), payloads);
                    nodes.Append(result->nodeIds.emplace(), source.ids.at(EntityKind::Node), payloads);
                }
            }
        };
    }

    std::vector<std::optional<NativeCellClosure>> BuildNativeCellClosures(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<std::optional<CellClosureInput>> &inputs)
    {
        Setup::MeshGroup<Closure> batch(control, context, inputs);
        std::vector<std::optional<Registry::InverseInput>> requests;
        int needsInverse = 0;
        MPI::LocalStage(control, [&]
                        {
            requests.resize(inputs.size());
            for(Closure &mesh : batch.members)
                if(mesh.inverseRead)
                {
                    needsInverse=1;
                    requests[mesh.slot].emplace(Registry::InverseInput{*mesh.inverseRead,mesh.mpi});
                } });
        std::vector<std::optional<MeshAdjacency>> inverses;
        if (MPI::AllreduceValue<MPI::Reduction::Max>(needsInverse, control.comm))
            inverses = Registry::InverseBatch(control, batch.Context(), requests);
        std::vector<std::optional<Registry::TraversalInput>> traversals;
        MPI::LocalStage(control, [&]
                        {
            traversals.resize(inputs.size());
            for(Closure &mesh : batch.members)
            {
                mesh.Compile(mesh.inverseRead ? std::move(inverses.at(mesh.slot)) : std::nullopt);
                traversals[mesh.slot].emplace(Registry::TraversalInput{mesh.registry,*mesh.tree});
            } });
        const auto discovered = Registry::EvaluateBatch(control, batch.Context(), traversals);
        std::vector<std::optional<Registry::PublicationInput>> publications;
        const std::vector<AdjacencyDescriptor> select{Adj::Cell2Node};
        MPI::LocalStage(control, [&]
                        {
            publications.resize(inputs.size());
            for(Closure &mesh : batch.members)
                publications[mesh.slot].emplace(Registry::PublicationInput{mesh.registry,
                    discovered[mesh.slot],std::cref(select),std::ref(mesh.routes)}); });
        auto prepared = Registry::PublishBatch(control, batch.context, publications);
        MPI::LocalStage(control, [&]
                        {
            for(Closure &mesh : batch.members)
                mesh.result.emplace(NativeCellClosure{std::move(prepared[mesh.slot].relations.at(Adj::Cell2Node)),{},{},{},{}});
            prepared.clear(); });
        using Payloads = Setup::PayloadRound<ElemInfo, NodePeriodicBits, real, index>;
        using Companions = Setup::MeshPhase<&Closure::PrepareColumns, Payloads>;
        Setup::RunMeshPhases<Companions>(batch);
        std::vector<std::optional<NativeCellClosure>> result;
        MPI::LocalStage(control, [&]
                        {
            result.resize(inputs.size());
            for(Closure &mesh : batch.members)
                result[mesh.slot]=std::move(mesh.result); });
        return result;
    }

    NativeCellClosure BuildNativeCellClosure(const NativeOwnedMeshData &source, const MPIInfo &mpi)
    {
        auto result = BuildNativeCellClosures(mpi, source.communication, {CellClosureInput{source, mpi}});
        return std::move(*result.front());
    }

    NativeCellClosure BuildNativeCellClosure(const UnstructuredMeshState &source, const MPIInfo &mpi)
    {
        return BuildNativeCellClosure(NativeMeshAssembler::CaptureOwned(source, mpi), mpi);
    }
}
