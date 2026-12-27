#pragma once

#ifdef DNDS_COMMUNICATION_AUDIT
#    include "DNDS/Diagnostics/Timeline.hpp"

namespace DNDS::Diagnostics::CommunicationAudit
{
    enum class Owner
    {
        Unmarked,
        Local,
        Controller
    };
    enum class Activity
    {
        Direct,
        Callback,
        Progress
    };
    /// Thread-independent identity. Names must have static lifetime.
    struct Origin
    {
        Owner owner{};
        const char *name = nullptr;
        std::uint64_t id = 0;
        Activity activity{};
    };

    /// Capture at submission. A PMPI interposer can inspect the same value
    /// without allocating, invoking MPI or changing the operation's outcome.
    Origin Current() noexcept;
    /// Per-process direct entry count for coverage checks, excluding resumes.
    std::uint64_t LocalEntries() noexcept;

    /// One ID per attempted provider operation, independent of the originating
    /// scope. An unmarked caller stays unmarked throughout submission.
    struct NCCLSubmission
    {
        Origin origin;
        std::int64_t id;
        NCCLSubmission() noexcept;
    };
    struct NCCLCounts
    {
        std::uint64_t local, controller, unmarked;
    };
    NCCLCounts NCCLSubmissions() noexcept;

    class Scope
    {
        Origin _previous;
        TimelineScope _timeline;

    public:
        /// Calling a controller helper from local code cannot grant authority.
        Scope(Owner owner, const char *name) noexcept;
        /// A previously submitted callback retains its origin, even if the
        /// current thread happens to be draining an unrelated operation.
        Scope(Origin submitted, Activity activity) noexcept;
        ~Scope();
        Scope(const Scope &) = delete;
        Scope &operator=(const Scope &) = delete;
    };
}
#endif
