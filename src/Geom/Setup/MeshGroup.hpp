#pragma once

#include "DNDS/MPI/ControlRanks.hpp"
#include "DNDS/MPI/GroupDescriptions.hpp"
#include "Geom/Setup/MeshPhases.hpp"
#include "DNDS/Core/CheckedSize.hpp"
#include "DNDS/Runtime/Communication/CommunicationContext.hpp"
#include <functional>
#include <memory>

namespace DNDS::Geom::Setup
{
    /// One participating mesh. Peer numbers in local results always name
    /// the mesh communicator, even when control ranks are permuted.
    struct MeshMember
    {
        size_t slot = 0;
        MPIInfo mpi;
        std::vector<int> controlRanks;
        std::vector<int> memberRanks;
        explicit MeshMember(MPIInfo group) : mpi(group) {}
    };

    /// Ordered membership shared by a typed sequence. Slot positions stay
    /// fixed on all control ranks. Only local members allocate builder state.
    /// Inputs and the supplied control communicator outlive this group.
    template <class Lane>
    struct MeshGroup
    {
        const MPIInfo &control;
        std::shared_ptr<Runtime::CommunicationContext> context;
        std::vector<std::unique_ptr<Lane>> slots;
        /// A dense traversal of the present slots. Each entry refers to the
        /// stable lane owned by slots, including members with no local rows.
        std::vector<std::reference_wrapper<Lane>> members;

        template <class Inputs>
        MeshGroup(const MPIInfo &control, std::shared_ptr<Runtime::CommunicationContext> context,
                  Inputs &inputs) : control(control), context(std::move(context))
        {
            const int n = inputs.size() <= size_t(INT_MAX) ? int(inputs.size()) : -1;
            const int policy = this->context ? (this->context->ChecksCollectivePreflight() ? 2 : 1) : 0;
            std::array<int, 4> extent{n, -n, policy, -policy};
            MPI::AllreduceInPlace<MPI::Reduction::Min>(extent, control.comm);
            DNDS_check_throw_info(extent[0] >= 0 && extent[0] == -extent[1], "mesh slot counts differ");
            DNDS_check_throw_info(extent[2] == -extent[3], "mesh batch context or preflight policy differs between ranks");
            std::vector<MPI::GroupDescription> descriptions;
            MPI::LocalStage(control, [&]
                            {
                if (this->context)
                {
                    int order = MPI_UNEQUAL;
                    DNDS_check_throw_info(MPI_Comm_compare(this->context->Communicator(), control.comm, &order) == MPI_SUCCESS &&
                                              (order == MPI_IDENT || order == MPI_CONGRUENT), "invalid mesh batch context");
                }
                slots.resize(inputs.size());
                descriptions.resize(inputs.size());
                for (size_t i = 0; i < inputs.size(); ++i)
                    if (inputs[i])
                    {
                        slots[i] = std::make_unique<Lane>(*inputs[i]);
                        auto &lane = *slots[i];
                        lane.slot = i;
                        DNDS_check_throw_info(lane.mpi.comm != MPI_COMM_NULL, "mesh member has a null communicator");
                        const MPIInfo actual(lane.mpi.comm);
                        DNDS_check_throw_info(actual.size == lane.mpi.size && actual.rank == lane.mpi.rank,
                                              "mesh communicator metadata mismatch");
                        lane.controlRanks = MPI::ControlRanks(lane.mpi.comm, lane.mpi.size, control.comm);
                        lane.memberRanks.assign(size_t(control.size), -1);
                        for (int r = 0; r < lane.mpi.size; ++r)
                            lane.memberRanks.at(lane.controlRanks[r]) = r;
                        // A cardinality and a unique leader do not establish
                        // that everyone supplied the same ordered membership.
                        std::string description;
                        for (int rank : lane.controlRanks)
                            description += std::to_string(rank) + ",";
                        descriptions[i] = {lane.mpi.size, lane.mpi.rank == 0, description + "/" + lane.Describe()};
                        members.emplace_back(lane);
                    } });
            MPI::AgreeGroupDescriptions(control, descriptions);
        }

        const std::shared_ptr<Runtime::CommunicationContext> &Context()
        {
            if (!context)
                context = Runtime::CommunicationContext::Duplicate(control.comm);
            return context;
        }

        /// Maximum for each logical mesh, without a collective per membership.
        template <class Read>
        std::vector<int> Maxima(Read read) const
        {
            std::vector<int> result;
            MPI::LocalStage(control, [&]
                            {
                result.resize(slots.size());
                for (Lane &member : members)
                    result[member.slot] = read(member); });
            if (!result.empty())
                MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<int>{result.data(), result.size()}, control.comm);
            return result;
        }
    };
}
