#include "Cauchy/Core/DomainRankGroup.hpp"
#include <algorithm>
#include <set>

namespace DNDS::Cauchy
{
    bool ValidDomainRankGroups(const std::vector<DomainRankGroup> &groups, int size)
    {
        bool valid = !groups.empty();
        std::set<std::string> names;
        for (const auto &group : groups)
        {
            valid &= !group.name.empty() && names.insert(group.name).second && !group.ranks.empty();
            std::set<int> seen;
            for (auto rank : group.ranks)
                valid &= rank >= 0 && rank < size && seen.insert(rank).second;
        }
        return valid;
    }

    int RankInGroup(const DomainRankGroup &group, int rank)
    {
        const auto &ranks = group.ranks;
        const auto found = std::find(ranks.begin(), ranks.end(), rank);
        return found == ranks.end() ? -1 : int(found - ranks.begin());
    }
}
