#include "DNDS/Runtime/Storage/AllocationReport.hpp"
#include <algorithm>

namespace DNDS::Runtime
{
    void Detail::ApplyAllocationName(AllocationRecord &record, const std::string &name, const AllocationSite &site)
    {
        auto &names = record.names;
        if (!name.empty() && std::find(names.begin(), names.end(), name) == names.end())
            names.push_back(name);
        if (record.file.empty() && !site.file.empty())
        {
            record.file = site.file;
            record.function = site.function;
            record.line = site.line;
        }
    }

    void Detail::SortAllocations(std::vector<AllocationRecord> &records)
    {
        std::sort(records.begin(), records.end(), [](const auto &a, const auto &b)
                  { return a.bytes != b.bytes ? a.bytes > b.bytes : a.identity < b.identity; });
    }

    void AllocationSnapshot::Dump(std::ostream &output) const
    {
        output << "Runtime allocation ownership: live_bytes=" << liveBytes << " peak_bytes=" << peakBytes
               << " pinned_host_bytes=" << pinnedHostBytes;
#if defined(__unix__) || defined(__APPLE__)
        output << " pid=" << Detail::AllocationProcessId();
#endif
        output << '\n';
        for (const auto &entry : allocations)
        {
            output << entry.identity << ' ' << (entry.device.space == MemorySpace::SYCL ? "sycl:" : entry.device.space == MemorySpace::CUDA ? "cuda:"
                                                                                                                                            : "host:")
                   << entry.device.ordinal << " bytes=" << entry.bytes
                   << " provider=" << (entry.externalProvider ? "external" : "native")
                   << " stream_ordered=" << entry.streamOrderedMemory
                   << " pinned_host=" << entry.pinnedHostMemory
                   << " pending_reads=" << entry.activity.pendingReaders
                   << " pending_writes=" << entry.activity.pendingWriters;
            for (const auto &name : entry.names)
                output << " name=" << name;
            if (!entry.file.empty())
                output << " site=" << entry.file << ':' << entry.line << ' ' << entry.function;
            output << '\n';
            if (!entry.creationStack.empty())
                output << "allocation_stack identity=" << entry.identity << '\n'
                       << entry.creationStack << "end_allocation_stack\n";
        }
    }
}
