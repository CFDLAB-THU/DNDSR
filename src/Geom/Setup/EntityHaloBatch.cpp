#include "EntityHaloBatch.hpp"
#include "DNDS/MPI/ControlRanks.hpp"

namespace DNDS::Geom::Setup
{
    Runtime::RowTransferPlan EntityHaloBatch::Route(
        const std::shared_ptr<Runtime::CommunicationContext> &control, std::vector<Input> &inputs, bool optionalSlots)
    {
        const MPIInfo mpi(control->Communicator());
        AgreeControl(control, std::array<uint64_t, 1>{inputs.size()});
        // Domain rank plus one, membership size, packed source offset,
        // owned count, logical field width and missing context flag.
        // Never gather an entity list.
        using Metadata = std::array<index, 6>;
        static_assert(sizeof(Metadata) == 6 * sizeof(index));
        std::vector<Metadata> local, all;
        index total = 0;
        control->LocalStage([&]
                            {
            DNDS_check_throw_info(!inputs.empty() && inputs.size() <= size_t(INT_MAX / 6), "invalid halo group count");
            local.resize(inputs.size());
            all.resize(inputs.size() * size_t(mpi.size));
            for(size_t i = 0; i < inputs.size(); ++i)
                if (const auto &s = inputs[i]; s.space)
                {
                    const MPIInfo domain(s.domain);
                    if (const auto &owner = s.space->Communication())
                    {
                        int relation = MPI_UNEQUAL;
                        DNDS_check_throw_info(MPI_Comm_compare(owner->Communicator(), s.domain, &relation) == MPI_SUCCESS &&
                                                  (relation == MPI_IDENT || relation == MPI_CONGRUENT),
                                              "entity halo communicator differs from the attached numbering");
                    }
                    const auto count = s.space->NumOwned();
                    DNDS_check_throw_info(count >= 0 && count <= INT64_MAX - total, "entity halo extent overflow");
                    local[i] = {domain.rank+1, domain.size, total, count, index(s.columns), !s.space->Communication()};
                    total += count;
                } });
        const int n = int(6 * inputs.size());
        DNDS_check_throw_info(MPI_Allgather(local.data(), n, DNDS_MPI_INDEX, all.data(), n, DNDS_MPI_INDEX,
                                            mpi.comm) == MPI_SUCCESS,
                              "entity halo membership exchange failed");
        std::vector<Runtime::RowRequest> requests;
        control->LocalStage([&]
                            {
            for (size_t i = 0; i < inputs.size(); ++i)
            {
                const auto member = [&](int peer) -> const Metadata & { return all[size_t(peer)*inputs.size()+i]; };
                int count = 0;
                for(int peer = 0; peer < mpi.size; ++peer)
                    count += member(peer)[0] != 0;
                if (!count && optionalSlots) continue;
                DNDS_check_throw_info(count > 0, "entity halo slot has no owner group");
                std::vector<int> expected(count, -1);
                size_t columns = 0;
                for (int peer = 0; peer < mpi.size; ++peer)
                {
                    const auto &m = member(peer);
                    if (!m[0]) continue;
                    DNDS_check_throw_info(m[1] == count && m[0] > 0 && m[0] <= count && expected[m[0]-1] == -1,
                                          "inconsistent halo group membership");
                    expected[m[0]-1] = peer;
                    inputs[i].needsContext |= m[5] != 0;
                    if (m[4])
                    {
                        DNDS_check_throw_info(!columns || columns == size_t(m[4]), "inconsistent entity field width");
                        columns = size_t(m[4]);
                    }
                }
                auto &slot = inputs[i];
                if (!slot.space) continue;
                slot.columns = columns;
                const auto actual = MPI::ControlRanks(slot.domain, count, mpi.comm);
                DNDS_check_throw_info(actual == expected, "entity halo domain rank translation differs");
                const auto numbering = slot.space->ReadNumbering();
                auto request = [&](index global)
                {
                    const auto [rank, owner] = numbering.OwnerRow(global);
                    const int peer = actual.at(rank);
                    const auto &metadata = member(peer);
                    DNDS_check_throw_info(owner >= 0 && owner < metadata[3], "invalid ghost owner row");
                    requests.push_back({peer, metadata[2]+owner, index(requests.size())});
                };
                if (slot.requested)
                    for (index global : *slot.requested) request(global);
                else
                    for (index j = slot.space->NumOwned(); j < slot.space->NumLocal(); ++j)
                        request(numbering.LocalToGlobal(j));
            } });
        return Runtime::RowTransferPlan(control, total, index(requests.size()), requests);
    }

    Runtime::RowTransferPlan EntityHaloBatch::Compile(
        const std::shared_ptr<Runtime::CommunicationContext> &control, const std::vector<Space> &sets)
    {
        DNDS_check_throw_info(control, "missing entity halo context");
        std::vector<Input> inputs;
        MPI::LocalStage(MPIInfo(control->Communicator()), [&]
                        {
            inputs.reserve(sets.size());
            for (const auto &slot : sets)
            {
                if (slot.space) slot.space->Validate();
                DNDS_check_throw_info(bool(slot.space) == (slot.domain != MPI_COMM_NULL), "incomplete halo membership");
                inputs.push_back({slot.space, slot.domain, 1});
            } });
        return Route(control, inputs, true);
    }

    EntityHaloBatch::LookupOperation EntityHaloBatch::BeginLookup(
        const std::shared_ptr<Runtime::CommunicationContext> &control, const std::vector<IndexLookup> &sets)
    {
        DNDS_check_throw_info(control, "missing lookup batch communicator");
        std::vector<Input> inputs;
        control->LocalStage([&]
                            {
            inputs.reserve(sets.size());
            for (const auto &slot : sets)
            {
                if (slot.space)
                {
                    slot.space->Validate();
                    DNDS_check_throw_info(slot.domain != MPI_COMM_NULL && slot.values && slot.requested &&
                        slot.values->size() == size_t(slot.space->NumOwned()), "invalid entity lookup input");
                }
                inputs.push_back({slot.space, slot.domain, 1, false, slot.requested});
            } });
        const auto route = Route(control, inputs, true);
        Runtime::Array<index> source;
        control->LocalStage([&]
                            {
            source = Runtime::Array<index>(Runtime::RowLayout::Dense(route.SourceRows(), 1));
            auto write = source.Write();
            index row = 0;
            for (const auto &slot : sets)
                if (slot.space)
                    for (auto value : *slot.values) write.View()(row++, 0) = value; });
        const Runtime::PayloadPlan payload(route, source.Layout(), Runtime::ElementSchema::Arithmetic<index>());
        LookupOperation result;
        control->LocalStage([&]
                            { result._replies = Runtime::Array<index>(payload.DestinationLayout()); });
        Runtime::TransferOptions options;
        options.mode = Runtime::TransferMode::Transient;
        options.channel = "entity-index-lookup";
        result._operation = payload.Bind(source, result._replies, Runtime::TransferTransport::Direct, options).Begin();
        return result;
    }
}
