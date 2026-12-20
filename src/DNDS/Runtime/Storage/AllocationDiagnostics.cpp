#include "DNDS/Runtime/Storage/AllocationReport.hpp"
#include "DNDS/Core/CheckedSize.hpp"
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <forward_list>
#include <mutex>
#include <unordered_map>
#if defined(__unix__) || defined(__APPLE__)
#    include <unistd.h>
#endif

namespace DNDS::Runtime
{
    namespace
    {
        struct TrackedAllocation
        {
            AllocationRecord record;
            std::function<AllocationActivity()> activity;
        };
        struct Registry
        {
            std::atomic<bool> enabled{false};
            std::atomic<bool> captureStacks{false};
            std::mutex mutex;
            std::unordered_map<uint64_t, TrackedAllocation> records;
            // Stable references for the program lifetime, independent of Enable().
            const AllocationSite empty{};
            std::forward_list<AllocationSite> sites;
            size_t live = 0, peak = 0;
        };
        Registry &GetRegistry()
        {
            // Process-lifetime diagnostic metadata avoids static teardown order
            // dependencies with late Array owners. No payload is retained here.
            static Registry *registry = new Registry;
            return *registry;
        }
    }

    AllocationSite::AllocationSite(const char *source, const char *caller, int number)
        : file(source ? source : ""), function(caller ? caller : ""), line(number)
    {
    }

    const AllocationSite &AllocationSite::Empty() { return GetRegistry().empty; }

    const AllocationSite &Detail::RetainAllocationSite(const char *source, const char *caller, int line)
    {
        auto &registry = GetRegistry();
        std::lock_guard<std::mutex> lock(registry.mutex);
        return registry.sites.emplace_front(source, caller, line);
    }

#if defined(__unix__) || defined(__APPLE__)
    long Detail::AllocationProcessId() noexcept { return ::getpid(); }
#endif

    void AllocationDiagnostics::Enable(bool enabled)
    {
        auto &registry = GetRegistry();
        std::lock_guard<std::mutex> lock(registry.mutex);
        if (!enabled)
        {
            registry.records.clear();
            registry.live = registry.peak = 0;
            registry.captureStacks.store(false, std::memory_order_relaxed);
        }
        else if (const auto *value = std::getenv("DNDS_RUNTIME_ALLOCATION_STACKS"))
            registry.captureStacks.store(std::strcmp(value, "1") == 0, std::memory_order_relaxed);
        registry.enabled.store(enabled, std::memory_order_release);
    }
    void AllocationDiagnostics::CaptureStacks(bool enabled)
    {
        GetRegistry().captureStacks.store(enabled, std::memory_order_release);
    }
    bool AllocationDiagnostics::Enabled() noexcept
    {
        return GetRegistry().enabled.load(std::memory_order_acquire);
    }
    void Detail::TrackAllocation(uint64_t identity, size_t bytes, Device device,
                                 bool external, bool streamOrdered, bool pinnedHost,
                                 std::function<AllocationActivity()> activity)
    {
        auto &registry = GetRegistry();
        if (!registry.enabled.load(std::memory_order_acquire))
            return;
        std::lock_guard<std::mutex> lock(registry.mutex);
        if (!registry.enabled.load(std::memory_order_relaxed))
            return;
        AllocationRecord record;
        record.identity = identity;
        record.bytes = bytes;
        record.device = device;
        record.externalProvider = external;
        record.streamOrderedMemory = streamOrdered;
        record.pinnedHostMemory = pinnedHost;
        if (registry.captureStacks.load(std::memory_order_acquire))
            record.creationStack = DNDS::getTraceString();
        const auto live = CheckedSize::Add(registry.live, bytes);
        const auto inserted = registry.records.emplace(identity, TrackedAllocation{std::move(record), std::move(activity)}).second;
        if (inserted)
        {
            registry.live = live;
            registry.peak = std::max(registry.peak, live);
        }
    }
    void Detail::ForgetAllocation(uint64_t identity) noexcept
    {
        auto &registry = GetRegistry();
        if (!registry.enabled.load(std::memory_order_acquire))
            return;
        std::lock_guard<std::mutex> lock(registry.mutex);
        const auto found = registry.records.find(identity);
        if (found != registry.records.end())
        {
            registry.live -= found->second.record.bytes;
            registry.records.erase(found);
        }
    }
    void Detail::NameAllocation(uint64_t identity, const std::string &name, const AllocationSite &site)
    {
        auto &registry = GetRegistry();
        if (!registry.enabled.load(std::memory_order_acquire))
            return;
        std::lock_guard<std::mutex> lock(registry.mutex);
        const auto found = registry.records.find(identity);
        if (found == registry.records.end())
            return;
        ApplyAllocationName(found->second.record, name, site);
    }
    AllocationSnapshot AllocationDiagnostics::Snapshot()
    {
        auto &registry = GetRegistry();
        std::vector<TrackedAllocation> copied;
        AllocationSnapshot result;
        {
            std::lock_guard<std::mutex> lock(registry.mutex);
            result.liveBytes = registry.live;
            result.peakBytes = registry.peak;
            copied.reserve(registry.records.size());
            for (const auto &entry : registry.records)
                copied.push_back(entry.second);
        }
        // Do not hold registry and allocation mutexes together. A snapshot is a
        // local observation; concurrent allocation/activity changes may follow it.
        result.allocations.reserve(copied.size());
        for (auto &entry : copied)
        {
            if (entry.activity)
                entry.record.activity = entry.activity();
            if (entry.record.pinnedHostMemory)
                result.pinnedHostBytes = CheckedSize::Add(result.pinnedHostBytes, entry.record.bytes);
            result.allocations.push_back(std::move(entry.record));
        }
        Detail::SortAllocations(result.allocations);
        return result;
    }
}
