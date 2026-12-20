#include "NativeMigration.hpp"
#include <numeric>

namespace DNDS::Geom::TreeOverset
{
    std::vector<int> NativeDomainRanks(const std::shared_ptr<Runtime::CommunicationContext> &coupling,
                                       uint64_t bodyId, const std::shared_ptr<UnstructuredMesh> &source)
    {
        Setup::AgreeControl(coupling, std::array<uint64_t, 1>{bodyId});
        const MPIInfo mpi(coupling->Communicator());
        std::array<uint64_t, 2> membership{};
        std::vector<int> translated;
        coupling->LocalStage([&]
                             {
            if (!source) return;
            const auto domain = source->getMPI();
            membership = {uint64_t(domain.rank + 1), uint64_t(domain.size)};
            std::vector<int> ranks(size_t(domain.size));
            std::iota(ranks.begin(), ranks.end(), 0);
            translated.resize(size_t(domain.size));
            MPI_Group a = MPI_GROUP_NULL, b = MPI_GROUP_NULL;
            const int first = MPI_Comm_group(domain.comm, &a), second = MPI_Comm_group(mpi.comm, &b);
            const int status = first == MPI_SUCCESS && second == MPI_SUCCESS ?
                MPI_Group_translate_ranks(a, domain.size, ranks.data(), b, translated.data()) : MPI_ERR_GROUP;
            if (a != MPI_GROUP_NULL) MPI_Group_free(&a);
            if (b != MPI_GROUP_NULL) MPI_Group_free(&b);
            DNDS_check_throw_info(status == MPI_SUCCESS &&
                std::none_of(translated.begin(), translated.end(), [](int rank) { return rank == MPI_UNDEFINED; }),
                "FG communicator must be a coupling subgroup"); });
        const auto members = Setup::GatherRankMetadata(coupling, membership);
        std::vector<int> canonical;
        coupling->LocalStage([&]
                             {
            size_t count = 0;
            for (const auto &member : members) count += member[0] != 0;
            canonical.assign(count, -1);
            for (int rank = 0; rank < mpi.size; ++rank)
                if (members[size_t(rank)][0])
                {
                    const auto local = members[size_t(rank)][0] - 1;
                    DNDS_check_throw_info(members[size_t(rank)][1] == count && local < count && canonical[size_t(local)] == -1,
                                          "FG communicator has missing or inconsistent members");
                    canonical[size_t(local)] = rank;
                }
            DNDS_check_throw_info(!source || canonical == translated, "FG communicator rank translation differs"); });
        return canonical;
    }

    NativeMigrationResult PrepareNativeMigration(
        const std::shared_ptr<Runtime::CommunicationContext> &coupling, uint64_t bodyId,
        std::shared_ptr<UnstructuredMesh> source, const NativeFieldBundle &fields,
        const std::vector<int> &targets, const std::function<void(const char *)> &checkpoint, int ghostLayers)
    {
        DNDS_check_throw_info(coupling, "native overset migration requires a coupling context");
        const MPIInfo mpi(coupling->Communicator());
        Setup::AgreeControl(coupling, std::array<uint64_t, 2>{bodyId, uint64_t(ghostLayers)});
        NativeMigrationResult result;
        result.domainToCoupling = NativeDomainRanks(coupling, bodyId, source);
        coupling->LocalStage([&]
                             {
            DNDS_check_throw_info(ghostLayers > 0, "native migration needs at least one ghost layer");
            result.source = source;
            if (!source)
            {
                DNDS_check_throw_info(fields.Size() == 0 && targets.empty(), "nonmember supplied native fields/targets");
                return;
            }
            DNDS_check_throw_info(targets.size() == size_t(source->NumCell()), "native cell target extent mismatch"); });
        ReorderInput input;
        std::optional<MeshTransitionHandle> handle;
        std::vector<CompanionEntry> registrations;
        uint64_t moved = 0;
        coupling->LocalStage([&]
                             {
            std::vector<int> inverse(size_t(mpi.size), -1);
            for (size_t local = 0; local < result.domainToCoupling.size(); ++local)
                inverse[size_t(result.domainToCoupling[local])] = int(local);
            if (!source) return;
            std::vector<MPI_int> targetDomain;
            targetDomain.reserve(targets.size());
            for (int rank : targets)
            {
                DNDS_check_throw_info(rank >= 0 && rank < mpi.size && inverse[size_t(rank)] >= 0,
                                      "partition target is outside the existing FG communicator");
                targetDomain.push_back(inverse[size_t(rank)]);
                moved += rank != mpi.rank;
            }
            result.fields = fields.Fork(*source);
            registrations = result.fields.Register();
            input.explicitMaps.push_back({EntityKind::Cell, std::move(targetDomain)});
            handle.emplace(source); });
        RunForegroundDomain(coupling, bool(source), [&]
                            {
                                auto prepared = PreparedMeshTransition::Prepare(*handle, input, registrations, checkpoint, ghostLayers);
                                prepared.Publish(); // private handle + forked field slots only
                                result.mesh = handle->Get(); }, "native FG preparation failed on another domain member");
        result.movedCells = MPI::AllreduceValue<MPI::Reduction::Sum>(moved, mpi.comm);
        return result;
    }
}
