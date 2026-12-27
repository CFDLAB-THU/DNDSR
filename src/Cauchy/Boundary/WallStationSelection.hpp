#pragma once

#include "DNDS/Core/Defines.hpp"
#include <algorithm>
#include <vector>

namespace DNDS::Cauchy::WallModel
{
    struct StationSelectionScratch
    {
        std::vector<real> logHeight;
        std::vector<int> chosen;
    };

    // Match the historical sparse mixed closure: keep the near-wall
    // stations, then prefer real adjacent pairs in uncovered log-height
    // intervals. A singleton remains usable by the equilibrium closure.
    template <class Station>
    inline void SelectStations(std::vector<Station> &stations, int budget, StationSelectionScratch &scratch)
    {
        DNDS_check_throw_info(budget >= 0 && stations.size() <= size_t(INT32_MAX), "invalid wall-station budget or range");
        const int n = int(stations.size());
        if (budget == 0 || n <= budget)
            return;
        auto &logHeight = scratch.logHeight;
        logHeight.resize(n);
        for (int i = 0; i < n; ++i)
            logHeight[i] = std::log(stations[i].height);
        auto &chosen = scratch.chosen;
        chosen.clear();
        chosen.reserve(size_t(budget));
        const auto has = [&](int i)
        { return std::binary_search(chosen.begin(), chosen.end(), i); };
        const auto insert = [&](int i)
        {
            const auto where = std::lower_bound(chosen.begin(), chosen.end(), i);
            if (where == chosen.end() || *where != i)
                chosen.insert(where, i);
        };
        for (int i = 0; i < std::min(3, budget); ++i)
            chosen.push_back(i);
        const auto distance = [&](real h)
        {
            real gap = std::numeric_limits<real>::infinity();
            for (int i : chosen)
                gap = std::min(gap, std::abs(h - logHeight[i]));
            return gap;
        };
        const auto pair = [&](int i)
        { return i + 1 < n && stations[i + 1].depth - stations[i].depth == 1; };
        while (int(chosen.size()) < budget)
        {
            int best = -1;
            real gap = -1;
            for (int i = 0; i + 1 < n; ++i)
            {
                const int needed = 2 - int(has(i)) - int(has(i + 1));
                if (!pair(i) || !needed || int(chosen.size()) + needed > budget)
                    continue;
                const real d = distance(.5 * (logHeight[i] + logHeight[i + 1]));
                if (d > gap)
                {
                    gap = d;
                    best = i;
                }
            }
            if (best >= 0)
            {
                insert(best);
                insert(best + 1);
                continue;
            }
            for (int i = 0; i < n; ++i)
                if (!has(i) && distance(logHeight[i]) > gap)
                {
                    gap = distance(logHeight[i]);
                    best = i;
                }
            insert(best);
        }
        if (budget >= 2 && std::none_of(chosen.begin(), chosen.end(), [&](int i)
                                        { return pair(i) && has(i + 1); }))
            for (int i = 0; i + 1 < n; ++i)
                if (pair(i))
                {
                    chosen.erase(std::remove_if(chosen.begin(), chosen.end(), [&](int j)
                                                { return j == i || j == i + 1; }),
                                 chosen.end());
                    while (int(chosen.size()) > budget - 2)
                        chosen.pop_back();
                    insert(i);
                    insert(i + 1);
                    break;
                }
        int write = 0;
        for (int i : chosen)
            stations[write++] = stations[i];
        stations.resize(write);
    }

    template <class Station>
    inline void SelectStations(std::vector<Station> &stations, int budget)
    {
        StationSelectionScratch scratch;
        SelectStations(stations, budget, scratch);
    }

}
