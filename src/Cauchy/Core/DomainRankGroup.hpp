#pragma once

#include <string>
#include <vector>

namespace DNDS::Cauchy
{
    struct DomainRankGroup
    {
        std::string name;
        /// Simulation-rank IDs in domain-rank order. Preserve this order even
        /// for noncontiguous or reversed groups.
        std::vector<int> ranks;
    };

    /// Local validation only. The caller still compares the ordered description
    /// and agrees on success collectively before creating member communicators.
    bool ValidDomainRankGroups(const std::vector<DomainRankGroup> &groups, int size);
    /// Position within the ordered group, or -1 for a nonmember.
    int RankInGroup(const DomainRankGroup &group, int rank);
}
