#pragma once

#include "Geom/Geometry/Geometric.hpp"
#include <functional>
#include <map>

namespace DNDS::CFV
{
    enum class ImmersedLaw : uint8_t
    {
        NoSlip,
        Isothermal,
        Slip
    };

    struct ImmersedCondition
    {
        ImmersedLaw law = ImmersedLaw::NoSlip;
        real gasConstantTimesTemperature = 0;
    };

    struct ImmersedSample
    {
        Geom::tPoint point, normal;
    };

    /// Preparation-only bridge. All repeated work uses immutable sparse rows.
    /// Projections are local in the prepared wall envelope of an owned leaf.
    struct ImmersedConstraints
    {
        std::map<int, ImmersedCondition> zones;
        real multiplier = 1, absoluteCutoff = 1e-13;
        /// Zero selects ACM [u,v,w,p], otherwise [rho,mx,my,mz,E].
        real gamma = 0;
        std::function<ImmersedSample(int, const Geom::tPoint &, const Geom::tPoint &, real)> project;
    };
}
