#pragma once
#include "DNDS/Core/Types.hpp"
#include <vector>

namespace DNDS::Cauchy
{
    class FiniteVolume;

    /// Setup-only, in material order. Keep just enough host geometry for
    /// compacting rows once directed donor addresses have been resolved.
    struct RankLinearGeometry
    {
        struct Measure
        {
            index auxiliary = -1;
            real flux = 0, aggregation = 0;
        };
        std::vector<uint8_t> active;
        std::vector<Measure> samples;
        std::vector<real> length;
        std::vector<std::vector<real>> conductance;

        explicit RankLinearGeometry(const FiniteVolume &volume);
    };
}
