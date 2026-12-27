#pragma once

#include "Cauchy/Physics/FlowState.hpp"

#include <vector>

namespace DNDS::Cauchy
{
    /// Surface-integrated boundary flux and tangential/viscous force for one
    /// boundary zone. Uses Cauchy/Euler's negative outward RHS flux sign.
    struct BoundaryFluxIntegral
    {
        int zone = 0;
        real area = 0;
        std::vector<real> flux;
        Vector3 tangentialForce{};
    };

    /// Communication layout follows the local zone order. Zone identifiers
    /// stay in the prepared descriptor and never enter a numerical sum.
    inline std::vector<real> PackBoundaryIntegrals(const std::vector<BoundaryFluxIntegral> &zones)
    {
        std::vector<real> sums;
        for (const auto &entry : zones)
        {
            sums.push_back(entry.area);
            sums.insert(sums.end(), entry.flux.begin(), entry.flux.end());
            for (int d = 0; d < 3; ++d)
                sums.push_back(entry.tangentialForce[d]);
        }
        return sums;
    }
    inline void UnpackBoundaryIntegrals(std::vector<BoundaryFluxIntegral> &zones, const real *sums)
    {
        for (auto &entry : zones)
        {
            entry.area = *sums++;
            for (auto &value : entry.flux)
                value = *sums++;
            for (int d = 0; d < 3; ++d)
                entry.tangentialForce[d] = *sums++;
        }
    }
}
