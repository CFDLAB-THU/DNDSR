#pragma once

#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/Core/CheckedSize.hpp"
#include "DNDS/Core/PointerAnnotations.hpp"
#include <climits>

namespace DNDS::Geom::WallSearchDetail
{
    /// Member-only gathers for replicated patches or bounded BVH directories.
    /// Every mesh owns its in-place receive buffers in mesh rank order. They
    /// stay at stable addresses through Wait. Post all groups before waiting.
    /// No allocation or throwing work occurs between posts.
    class GatherRound
    {
        DNDS_RAW_POINTER(abi, "MPI communicator for fatal gather errors")
        MPI_Comm _control;
        DNDS_RAW_POINTER(abi, "MPI gather requests consumed by Waitall")
        std::vector<MPI_Request> _requests;

        DNDS_RAW_POINTER(abi, "MPI output slot for an in-place gather")
        MPI_Request &Request() noexcept
        {
            if (_requests.size() == _requests.capacity())
                MPI::Abort(_control, "wall gathers exceed reserved request capacity");
            return _requests.emplace_back(MPI_REQUEST_NULL);
        }

    public:
        GatherRound(const MPIInfo &control, size_t groups, size_t columns) : _control(control.comm)
        {
            MPI::LocalStage(control, [&]
                            {
                const size_t count = CheckedSize::Multiply(groups, columns);
                DNDS_check_throw_info(count <= size_t(INT_MAX), "too many wall gather requests");
                _requests.reserve(count); });
        }
        GatherRound(const GatherRound &) = delete;
        GatherRound &operator=(const GatherRound &) = delete;
        ~GatherRound() { Wait(); }

        void PostCounts(const MPIInfo &group, std::vector<int> &counts) noexcept
        {
            if (MPI_Iallgather(MPI_IN_PLACE, 0, MPI_INT, counts.data(), 1, MPI_INT, group.comm, &Request()) != MPI_SUCCESS)
                MPI::Abort(_control, "failed to post wall counts");
        }

        /// One rank-major row per member, prefilled at the local rank.
        /// The caller validates the agreed width and receive extent before posting.
        template <class T>
        void PostFixed(const MPIInfo &group, std::vector<T> &values, int width,
                       DNDS_RAW_POINTER(abi, "MPI wire type for the wall directory") MPI_Datatype scalar) noexcept
        {
            if (MPI_Iallgather(MPI_IN_PLACE, 0, scalar, values.data(), width, scalar, group.comm, &Request()) != MPI_SUCCESS)
                MPI::Abort(_control, "failed to post wall directory");
        }

        /// Counts and starts are in units of the specified scalar MPI type.
        template <class T>
        void Post(const MPIInfo &group, std::vector<T> &values, DNDS_RAW_POINTER(abi, "MPI wire type for the wall payload") MPI_Datatype scalar,
                  const std::vector<int> &counts, const std::vector<int> &starts) noexcept
        {
            if (!values.empty() && MPI_Iallgatherv(MPI_IN_PLACE, 0, scalar, values.data(), counts.data(), starts.data(),
                                                   scalar, group.comm, &Request()) != MPI_SUCCESS)
                MPI::Abort(_control, "failed to post wall payload");
        }

        void Wait() noexcept
        {
            if (!_requests.empty() && MPI_Waitall(int(_requests.size()), _requests.data(), MPI_STATUSES_IGNORE) != MPI_SUCCESS)
                MPI::Abort(_control, "failed to complete wall gather");
            _requests.clear();
        }
    };
}
