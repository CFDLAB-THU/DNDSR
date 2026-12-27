#pragma once

#include "DNDS/Runtime/Communication/CommunicationContext.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "DNDS/Core/PointerAnnotations.hpp"
#include <algorithm>
#include <climits>
#include <exception>
#include <vector>

namespace DNDS::Runtime
{
    /// Duplicate previously admitted, ordered intracommunicators for a
    /// checked protocol. The caller agrees membership, rank order and source
    /// namespace per slot before posting. Prepare belongs in that admission
    /// stage. Skip absent slots. Members with zero rows still post.
    ///
    /// Each round posts all independent parents before waiting. Open MPI
    /// 5.0.9 can hang or fail MPI_Waitall when several MPI_Comm_idup calls
    /// overlap on the same parent communicator. Preserve a separate result
    /// per slot, serializing only successive copies of the exact same handle.
    /// Source handles must remain valid through Wait. Completed duplicates
    /// that are not adopted remain owned by this batch.
    class PreparedContextBatch
    {
        DNDS_RAW_POINTER(abi, "failure communicator for the complete round")
        MPI_Comm _control;
        DNDS_RAW_POINTER(abi, "MPI request array for Waitall")
        std::vector<MPI_Request> _requests;
        DNDS_RAW_POINTER(abi, "destination slots retained through MPI_Comm_idup")
        std::vector<MPI_Comm> _copies;
        struct Copy
        {
            DNDS_RAW_POINTER(abi, "source handle for the next duplication round")
            MPI_Comm parent;
            size_t slot;
        };
        DNDS_RAW_POINTER(abi, "outstanding MPI parent handles")
        std::vector<MPI_Comm> _active;
        std::vector<Copy> _pending;
        size_t _next = 0;
        size_t _completed = 0;
        int _posted = 0;

        // Keep a fixed request slot for every active parent. Congruent
        // communicators with different handles have independent contexts.
        bool TryPost(Copy copy) noexcept
        {
            const auto end = _active.begin() + _posted;
            if (std::find(_active.begin(), end, copy.parent) != end)
                return false;
            if (MPI_Comm_idup(copy.parent, &_copies[copy.slot], &_requests[_posted]) != MPI_SUCCESS)
                MPI::Abort(_control, "failed to post communicator duplication");
            _active[_posted++] = copy.parent;
            return true;
        }

    public:
        explicit PreparedContextBatch(DNDS_RAW_POINTER(abi, "MPI abort context") MPI_Comm control) : _control(control) {}
        PreparedContextBatch(const PreparedContextBatch &) = delete;
        PreparedContextBatch &operator=(const PreparedContextBatch &) = delete;
        ~PreparedContextBatch()
        {
            if (std::uncaught_exceptions())
                MPI::AbortIfSolverFailure("solver unwinding before communicator batch cleanup");
            Wait();
            for (auto &copy : _copies)
                if (copy != MPI_COMM_NULL)
                    MPI_Comm_free(&copy);
        }

        void Prepare(size_t count)
        {
            DNDS_check_throw_info(_copies.empty() && count <= size_t(INT_MAX), "invalid context batch extent");
            _copies.resize(count, MPI_COMM_NULL);
            _requests.resize(count, MPI_REQUEST_NULL);
            _active.resize(count, MPI_COMM_NULL);
            _pending.reserve(count);
        }

        /// Check a local source against the admitted placement, including
        /// nonmembership. Use the admitted namespace itself for the post.
        static void CheckMember(DNDS_RAW_POINTER(abi, "admitted communicator") MPI_Comm expected,
                                DNDS_RAW_POINTER(abi, "communicator to compare") MPI_Comm actual)
        {
            if (expected == actual)
                return;
            int order = MPI_UNEQUAL;
            DNDS_check_throw_info(expected != MPI_COMM_NULL && actual != MPI_COMM_NULL &&
                                      MPI_Comm_compare(expected, actual, &order) == MPI_SUCCESS &&
                                      (order == MPI_IDENT || order == MPI_CONGRUENT),
                                  "context source differs from the admitted membership or rank order");
        }

        /// Visit admitted slots in ascending order, skipping absent members.
        void Post(size_t slot, DNDS_RAW_POINTER(abi, "communicator to duplicate") MPI_Comm group) noexcept
        {
            if (group == MPI_COMM_NULL)
                return;
            if (slot >= _copies.size() || slot < _next)
                MPI::Abort(_control, "invalid communicator duplication slot");
            _next = slot + 1;
            if (!TryPost({group, slot}))
                _pending.push_back({group, slot});
        }

        /// Borrow a result of an earlier Wait as a source in this batch.
        /// The batch retains both handles through the new Wait. Never read a
        /// pending destination, an absent slot or a result already taken.
        void PostFromCompleted(size_t slot, size_t source) noexcept
        {
            if (source >= _completed || _copies[source] == MPI_COMM_NULL)
                MPI::Abort(_control, "communicator duplication needs a completed source");
            Post(slot, _copies[source]);
        }

        void Wait() noexcept
        {
            while (_posted)
            {
                if (MPI_Waitall(_posted, _requests.data(), MPI_STATUSES_IGNORE) != MPI_SUCCESS)
                    MPI::Abort(_control, "failed to complete communicator duplication");
                _posted = 0;
                // In-place stable filtering keeps the agreed parent order.
                // No allocation or policy vote can separate the posts.
                size_t remaining = 0;
                for (const auto copy : _pending)
                    if (!TryPost(copy))
                        _pending[remaining++] = copy;
                _pending.resize(remaining);
            }
            _completed = _next;
        }

        /// Local ownership handoff only after the whole round completes.
        std::shared_ptr<CommunicationContext> Take(size_t slot)
        {
            DNDS_check_throw_info(!_posted, "context duplication is not complete");
            return CommunicationContext::AdoptPreparedChecked(_copies.at(slot));
        }
    };
}
