#include "DNDS/Diagnostics/Timeline.hpp"
#include "DNDS/Diagnostics/CommunicationAudit.hpp"
#ifdef DNDS_COMMUNICATION_AUDIT
#    include <atomic>
#endif
#include <cstdlib>
#ifdef DNDS_USE_CALIPER
#    include <caliper/cali.h>
#    include <caliper/Caliper.h>
#endif

namespace DNDS
{
    TimelineScope::TimelineScope(const char *name, std::int64_t payload) noexcept
    {
#ifdef DNDS_USE_CALIPER
        static const bool enabled = []
        {
            const auto *value = std::getenv("DNDS_TIMELINE");
            return value && value[0] == '1' && value[1] == '\0';
        }();
        _active = enabled;
        if (_active)
        {
            _name = name;
            // Per-region typed context avoids confusing a step number with an
            // iteration number in a nested report. Attribute lookup is cached
            // by Caliper; identifiers remain valid through process lifetime.
            if (payload >= 0)
            {
                _attribute = cali_create_attribute(name, CALI_TYPE_INT,
                                                   CALI_ATTR_ASVALUE | CALI_ATTR_SCOPE_THREAD);
                auto caliper = cali::Caliper::instance();
                caliper.begin(caliper.get_attribute(_attribute),
                              cali::Variant(CALI_TYPE_INT, &payload, sizeof(payload)));
            }
            cali_begin_region(name);
        }
#else
        (void)name;
        (void)payload;
#endif
    }
    TimelineScope::~TimelineScope()
    {
#ifdef DNDS_USE_CALIPER
        if (_active)
        {
            cali_end_region(_name);
            if (_attribute != CALI_INV_ID)
                cali_end(_attribute);
        }
#endif
    }
}

#ifdef DNDS_COMMUNICATION_AUDIT
namespace DNDS::Diagnostics::CommunicationAudit
{
    namespace
    {
        thread_local Origin active;
        std::atomic<std::uint64_t> nextId{1}, localEntries{0};
        std::atomic<std::uint64_t> localNCCL{0}, controllerNCCL{0}, unmarkedNCCL{0};

        Origin Enter(Owner owner, const char *name) noexcept
        {
            if (owner == Owner::Controller && active.owner == Owner::Local)
                return active;
            if (owner == Owner::Local)
                localEntries.fetch_add(1, std::memory_order_relaxed);
            return {owner, name, nextId.fetch_add(1, std::memory_order_relaxed)};
        }
    }

    Origin Current() noexcept { return active; }
    std::uint64_t LocalEntries() noexcept { return localEntries.load(std::memory_order_relaxed); }

    NCCLSubmission::NCCLSubmission() noexcept
        : origin(Current()), id(std::int64_t(nextId.fetch_add(1, std::memory_order_relaxed)))
    {
        const bool local = origin.owner == Owner::Local, controller = origin.owner == Owner::Controller;
        (local ? localNCCL : controller ? controllerNCCL
                                        : unmarkedNCCL)
            .fetch_add(1, std::memory_order_relaxed);
        const TimelineScope submit(local        ? "Communication/NCCL/Submit/Local"
                                   : controller ? "Communication/NCCL/Submit/Controller"
                                                : "Communication/NCCL/Submit/Unmarked",
                                   id);
    }
    NCCLCounts NCCLSubmissions() noexcept
    {
        return {localNCCL.load(std::memory_order_relaxed), controllerNCCL.load(std::memory_order_relaxed),
                unmarkedNCCL.load(std::memory_order_relaxed)};
    }

    Scope::Scope(Owner owner, const char *name) noexcept
        : Scope(Enter(owner, name), Activity::Direct) {}
    Scope::Scope(Origin submitted, Activity activity) noexcept
        : _previous(active),
          _timeline(activity == Activity::Progress   ? "Communication/Progress"
                    : activity == Activity::Callback ? "Communication/Callback"
                                                     : submitted.name,
                    std::int64_t(submitted.id))
    {
        active = submitted;
        active.activity = activity;
    }
    Scope::~Scope() { active = _previous; }
}
#endif
