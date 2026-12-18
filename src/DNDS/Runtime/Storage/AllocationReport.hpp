#pragma once

#include "DNDS/Runtime/Storage/AllocationDiagnostics.hpp"

namespace DNDS::Runtime::Detail
{
    void ApplyAllocationName(AllocationRecord &record, const std::string &name, const AllocationSite &site);
    void SortAllocations(std::vector<AllocationRecord> &records);
#if defined(__unix__) || defined(__APPLE__)
    long AllocationProcessId() noexcept;
#endif
}
