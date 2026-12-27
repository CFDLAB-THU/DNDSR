#pragma once

#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "DNDS/Core/OptionalRef.hpp"
#include "DNDS/Core/PointerAnnotations.hpp"
#include "DNDS/MPI/MPI.hpp"
#include <climits>

namespace DNDS::CFV::Detail
{
    // Only owned-cell scalars cross the controller. Pack the four
    // counters and rank histogram into the same integer sum. The winning
    // original cell ID depends on the maximum condition number.
    class InverseSummaries
    {
        using Summary = ReconstructionInverseDiagnostics;
        static constexpr size_t width = 4 + std::tuple_size_v<decltype(Summary::rankCounts)>;
        std::vector<OptionalRef<Summary>> _local;
        std::vector<index> _counts, _winners;
        std::vector<real> _conditions;

    public:
        void Prepare(size_t size)
        {
            DNDS_check_throw_info(size <= size_t(INT_MAX) / width, "too many VR inverse diagnostic slots");
            _local.resize(size);
            _counts.resize(size * width);
            _winners.resize(size, INT64_MAX);
            _conditions.resize(size);
        }
        void Add(size_t slot, Summary &summary)
        {
            _local[slot].Emplace(summary);
            auto *counts = _counts.data() + slot * width;
            counts[0] = summary.cells;
            counts[1] = summary.filteredCells;
            counts[2] = summary.discardedModes;
            counts[3] = summary.rankZeroCells;
            std::copy(summary.rankCounts.begin(), summary.rankCounts.end(), counts + 4);
            _conditions[slot] = summary.maxCondition;
        }
        /// The batch retains the prepared scalar buffers and diagnostic
        /// destinations. Posting allocates nothing. A live round cannot move
        /// or detach from its batch. The first wait joins both reductions.
        class Round
        {
            InverseSummaries &_batch;
            DNDS_RAW_POINTER(abi, "MPI communicator borrowed through completion")
            MPI_Comm _comm;
            DNDS_RAW_POINTER(abi, "MPI requests joined before reading either buffer")
            std::array<MPI_Request, 2> _requests{MPI_REQUEST_NULL, MPI_REQUEST_NULL};

        public:
            Round(InverseSummaries &batch, DNDS_RAW_POINTER(abi, "MPI control communicator") MPI_Comm comm)
                : _batch(batch), _comm(batch._local.empty() ? MPI_COMM_NULL : comm)
            {
                if (_comm == MPI_COMM_NULL)
                    return;
                if (MPI_Iallreduce(MPI_IN_PLACE, batch._counts.data(), int(batch._counts.size()), DNDS_MPI_INDEX,
                                   MPI_SUM, comm, &_requests[0]) != MPI_SUCCESS ||
                    MPI_Iallreduce(MPI_IN_PLACE, batch._conditions.data(), int(batch._conditions.size()), DNDS_MPI_REAL,
                                   MPI_MAX, comm, &_requests[1]) != MPI_SUCCESS)
                    MPI::Abort(comm, "failed to submit VR inverse diagnostics");
            }
            Round(const Round &) = delete;
            Round &operator=(const Round &) = delete;
            ~Round() { Wait(); }
            void Wait() noexcept
            {
                if (_comm == MPI_COMM_NULL)
                    return;
                if (MPI_Waitall(2, _requests.data(), MPI_STATUSES_IGNORE) != MPI_SUCCESS)
                    MPI::Abort(_comm, "failed to complete VR inverse diagnostics");
                _batch.Publish(_comm);
                _comm = MPI_COMM_NULL;
            }
        };

        /// Single-mesh compatibility uses exactly the same reductions.
        void Reduce(DNDS_RAW_POINTER(abi, "MPI controller for one standalone plan") MPI_Comm comm)
        {
            Round(*this, comm).Wait();
        }

    private:
        void Publish(DNDS_RAW_POINTER(abi, "MPI controller for the dependent tie break") MPI_Comm comm) noexcept
        {
            for (size_t i = 0; i < _local.size(); ++i)
                if (const auto s = _local[i]; s && s->maxCondition == _conditions[i] && s->maxConditionCell != UnInitIndex)
                    _winners[i] = s->maxConditionCell;
            if (MPI_Allreduce(MPI_IN_PLACE, _winners.data(), int(_winners.size()), DNDS_MPI_INDEX, MPI_MIN, comm) != MPI_SUCCESS)
                MPI::Abort(comm, "failed to select VR diagnostic cell IDs");
            for (size_t i = 0; i < _local.size(); ++i)
                if (auto s = _local[i])
                {
                    const auto *counts = _counts.data() + i * width;
                    *s = {counts[0], counts[1], counts[2], counts[3], _conditions[i], _winners[i] == INT64_MAX ? UnInitIndex : _winners[i], {}};
                    std::copy_n(counts + 4, s->rankCounts.size(), s->rankCounts.begin());
                }
        }
    };
}
