#pragma once

#include "DNDS/Core/PointerAnnotations.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include <climits>
#include <vector>

namespace DNDS::Geom::Setup
{
    /// All entity families of one mesh. Counts are peer-major. The tail
    /// of totals holds one off-rank flag per family. No request or borrowed
    /// MPI handle is carried by the local result.
    template <int width>
    struct PartitionCounts
    {
        static_assert(width > 0);
        std::vector<index> totals, inclusive, incoming;

        void Prepare(int size)
        {
            DNDS_check_throw_info(size > 0 && size < INT_MAX / width, "partition count exceeds MPI range");
            totals.assign(size_t(size + 1) * width, 0);
        }
        void Add(int family, int rank, int target)
        {
            const size_t peers = totals.size() - width;
            ++totals.at(size_t(target) * width + family);
            if (rank != target)
                totals[peers + family] = 1;
        }
        void Seal()
        {
            inclusive.assign(totals.begin(), totals.end() - width);
            incoming = inclusive;
        }
        bool LocalOnly(int family) const { return totals[inclusive.size() + family] == 0; }

        /// Own only requests. The batch pins each member and its three
        /// disjoint in-place buffers until Wait. No allocation, validation or
        /// throwing code is allowed between the first post and the last.
        class Round
        {
            DNDS_RAW_POINTER(abi, "MPI control communicator")
            MPI_Comm _control;
            DNDS_RAW_POINTER(abi, "MPI request array consumed by Waitall")
            std::vector<MPI_Request> _requests;

        public:
            Round(const MPIInfo &control, size_t groups) : _control(control.comm)
            {
                MPI::LocalStage(control, [&]
                                {
                    DNDS_check_throw_info(groups <= size_t(INT_MAX / 3), "too many partition groups");
                    _requests.reserve(3 * groups); });
            }
            Round(const Round &) = delete;
            Round &operator=(const Round &) = delete;
            Round(Round &&) noexcept = default;
            ~Round() { Wait(); }
            void Post(DNDS_RAW_POINTER(abi, "MPI communicator for the count round") MPI_Comm group, PartitionCounts &rows) noexcept
            {
                if (rows.totals.empty())
                    return;
                if (_requests.capacity() - _requests.size() < 3)
                    MPI::Abort(_control, "partition counts exceed reserved request capacity");
                if (MPI_Iallreduce(MPI_IN_PLACE, rows.totals.data(), int(rows.totals.size()), DNDS_MPI_INDEX,
                                   MPI_SUM, group, &_requests.emplace_back(MPI_REQUEST_NULL)) != MPI_SUCCESS ||
                    MPI_Iscan(MPI_IN_PLACE, rows.inclusive.data(), int(rows.inclusive.size()), DNDS_MPI_INDEX,
                              MPI_SUM, group, &_requests.emplace_back(MPI_REQUEST_NULL)) != MPI_SUCCESS ||
                    MPI_Ialltoall(MPI_IN_PLACE, 0, DNDS_MPI_INDEX, rows.incoming.data(), width, DNDS_MPI_INDEX,
                                  group, &_requests.emplace_back(MPI_REQUEST_NULL)) != MPI_SUCCESS)
                    MPI::Abort(_control, "failed to post partition counts");
            }
            void Wait() noexcept
            {
                if (!_requests.empty() &&
                    MPI_Waitall(int(_requests.size()), _requests.data(), MPI_STATUSES_IGNORE) != MPI_SUCCESS)
                    MPI::Abort(_control, "failed to complete partition counts");
                _requests.clear();
            }
        };
    };
}
