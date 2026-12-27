#include "Geom/Unstructured/UnstructuredMeshHelpers.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "Geom/Refinement/OwnedRefinement.hpp"
#include "Geom/Unstructured/OwnedPartition.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"

namespace DNDS::Geom
{
    namespace
    {
        struct Derivation : Setup::MeshMember
        {
            MeshDerivationInput &input;
            explicit Derivation(MeshDerivationInput &in) : MeshMember(in.mpi), input(in) {}
            DNDS_LOCAL_OPERATOR std::string Describe() const
            {
                DNDS_check_throw_info((input.elevation == 0 || input.elevation == 1) && input.bisect >= 0 && input.bisect <= 4,
                                      "native mesh setup requires elevation 0/1 and bisection count 0..4");
                return std::to_string(input.elevation) + "/" + std::to_string(input.bisect);
            }
            DNDS_LOCAL_OPERATOR bool NeedsElevation(int round) const
            {
                if (input.bisect <= round && !(input.elevation && !round))
                    return false;
                DNDS_check_throw_info(input.owned.cellInfo, "elevation requires cell types");
                auto info = input.owned.cellInfo->Read();
                for (size_t row = 0; row < input.owned.cellInfo->RowCount(); ++row)
                    if (Elem::Element{info.View()(row, 0).getElemType()}.GetOrder() != 2)
                        return true;
                return false;
            }
        };

        struct Preparation : Setup::MeshMember
        {
            SolverMeshInput &input;
            std::optional<Diagnostics::SetupProgress::Scope> stage;
            explicit Preparation(SolverMeshInput &in) : MeshMember(in.mpi), input(in) {}

            DNDS_LOCAL_OPERATOR std::string Describe() const
            {
                const auto &o = input.options;
                DNDS_check_throw_info(o.ghostLayers > 0 && (o.reorderCells == 0 || o.reorderCells == 1),
                                      "invalid solver preparation reorder or ghost depth");
                const auto &context = input.owned.communication;
                std::string description = context && !context->ChecksCollectivePreflight() ? "local" : "checked";
                for (int value : {o.reorderCells, o.reorderParts, int(o.buildSerialOut),
                                  o.reorderPartsInner, o.ghostLayers, int(o.buildEdges), int(o.coreFirst)})
                    description += "/" + std::to_string(value);
                return description;
            }

            DNDS_LOCAL_OPERATOR NativeMeshAssembler::Input Ghosts(NativeOwnedMeshData owned)
            {
                auto recipe = DefaultNativeMeshGhostSpec(owned, input.options.ghostLayers, true);
                if (owned.ghostSpec)
                    recipe.chains.insert(recipe.chains.end(), owned.ghostSpec->chains.begin(), owned.ghostSpec->chains.end());
                owned.ghostSpec = recipe;
                stage.emplace(input.options.progress.Stage("mesh/ghost"));
                return {mpi, std::move(owned), 0, std::move(recipe)};
            }
        };
    }

    std::vector<std::optional<NativeOwnedMeshData>> DeriveAndPartitionNativeMeshesOwned(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        std::vector<std::optional<MeshDerivationInput>> inputs)
    {
        Setup::MeshGroup<Derivation> batch(control, context, inputs);
        if (inputs.empty())
            return {};
        int rounds = 0;
        {
            std::vector<std::optional<OwnedPartitionInput>> requests;
            MPI::LocalStage(control, [&]
                            {
                requests.resize(inputs.size());
                for(Derivation &m : batch.members)
                {
                    auto &in=m.input;
                    const auto &o=in.partition;
                    NativePartitionOptions policy{o.metisType,o.metisUfactor,o.metisSeed,
                        o.edgeWeightMethod,std::max(o.metisNcuts,1),1};
                    requests[m.slot].emplace(OwnedPartitionInput{in.owned,in.mpi,policy});
                    rounds=std::max({rounds,in.bisect,in.elevation});
                } });
            auto results = PartitionNativeMeshesOwned(control, batch.Context(), requests);
            MPI::LocalStage(control, [&]
                            {
                for(Derivation &m : batch.members)
                    m.input.owned=std::move(results[m.slot]->owned); });
        }
        rounds = MPI::AllreduceValue<MPI::Reduction::Max>(rounds, control.comm);
        const NativeMeshBuildOptions build{1, true};
        for (int i = 0; i < rounds; ++i)
        {
            auto elevate = batch.Maxima([&](const auto &m)
                                        { return int(m.NeedsElevation(i)); });
            // Bisection consumes the elevated cones of this round. Neither
            // phase publishes before all participating groups have succeeded.
            for (bool elevation : {true, false})
            {
                RefinementInputs requests;
                int any = 0;
                MPI::LocalStage(control, [&]
                                {
                    requests.resize(inputs.size());
                    for (Derivation &m : batch.members)
                        if (elevation ? bool(elevate[m.slot]) : i < m.input.bisect)
                        {
                            requests[m.slot].emplace(OwnedRefinementInput{m.input.owned, m.mpi, build, elevation});
                            any = 1;
                        } });
                if (!MPI::AllreduceValue<MPI::Reduction::Max>(any, control.comm))
                    continue;
                auto results = elevation ? ElevateOwnedBatch(control, batch.Context(), requests)
                                         : BisectOwnedBatch(control, batch.Context(), requests);
                MPI::LocalStage(control, [&]
                                {
                    for (Derivation &m : batch.members)
                        if (results[m.slot])
                            m.input.owned = std::move(results[m.slot]->owned); });
            }
        }
        std::vector<std::optional<NativeOwnedMeshData>> results;
        MPI::LocalStage(control, [&]
                        {
            results.resize(inputs.size());
            for(Derivation &m : batch.members) results[m.slot].emplace(std::move(m.input.owned)); });
        return results;
    }

    NativeOwnedMeshData DeriveAndPartitionNativeMeshOwned(
        NativeOwnedMeshData owned, const MPIInfo &mpi, const PartitionOptions &options, int elevation, int bisect)
    {
        const auto context = owned.communication;
        std::vector<std::optional<MeshDerivationInput>> inputs(1);
        inputs[0].emplace(MeshDerivationInput{mpi, std::move(owned), options, elevation, bisect});
        auto results = DeriveAndPartitionNativeMeshesOwned(mpi, context, std::move(inputs));
        return std::move(results.front().value());
    }

    std::vector<std::shared_ptr<const UnstructuredMeshState>> PrepareNativeMeshesForSolverOwned(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        std::vector<std::optional<SolverMeshInput>> inputs)
    {
        Setup::MeshGroup<Preparation> batch(control, context, inputs);
        if (inputs.empty())
            return {};
        using Move = NativeMeshTransition;
        std::vector<std::optional<Move::OrderInput>> requests;
        int reorder = 0;
        MPI::LocalStage(control, [&]
                        {
            requests.resize(inputs.size());
            for(Preparation &mesh : batch.members)
            {
                auto &in=mesh.input;
                const auto &o=in.options;
                if(!o.reorderCells) continue;
                reorder=1;
                mesh.stage.emplace(o.progress.Stage("mesh/reorder"));
                requests[mesh.slot].emplace(Move::OrderInput{in.owned,in.mpi,o.reorderParts,o.reorderPartsInner,o.coreFirst});
            } });
        if (MPI::AllreduceValue<MPI::Reduction::Max>(reorder, control.comm))
        {
            auto ordered = Move::ReorderOwnedCellsBatch(control, batch.Context(), requests);
            MPI::LocalStage(control, [&]
                            {
                for(Preparation &mesh : batch.members)
                    if(auto &result=ordered[mesh.slot])
                        mesh.input.owned=std::move(result->owned); });
        }
        std::vector<std::optional<NativeMeshTopology::Input>> topology;
        MPI::LocalStage(control, [&]
                        {
            topology.resize(inputs.size());
            for(Preparation &mesh : batch.members)
            {
                auto &in=mesh.input;
                mesh.stage.emplace(in.options.progress.Stage("mesh/topology"));
                topology[mesh.slot].emplace(NativeMeshTopology::Input{in.mpi,std::move(in.owned),true,in.options.buildEdges,{}});
            } });
        auto constructed = NativeMeshTopology::BuildBatch(control, batch.Context(), std::move(topology));
        std::vector<std::optional<NativeMeshAssembler::Input>> ghosts;
        MPI::LocalStage(control, [&]
                        {
            ghosts.resize(inputs.size());
            for(Preparation &mesh : batch.members)
                ghosts[mesh.slot].emplace(mesh.Ghosts(std::move(constructed[mesh.slot].value()))); });
        return NativeMeshAssembler::BuildBatch(control, batch.context, std::move(ghosts));
    }

    std::shared_ptr<const UnstructuredMeshState> PrepareNativeMeshForSolverOwned(
        NativeOwnedMeshData owned, const MPIInfo &mpi, const PrepareMeshOptions &opts)
    {
        const auto context = owned.communication;
        std::vector<std::optional<SolverMeshInput>> slots(1);
        slots.front().emplace(SolverMeshInput{mpi, std::move(owned), opts});
        auto results = PrepareNativeMeshesForSolverOwned(mpi, context, std::move(slots));
        return std::move(results.front());
    }
}
