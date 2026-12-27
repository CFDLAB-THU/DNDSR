#pragma once

#include "ImmersedColumns.hpp"
#include "Geom/Geometry/Geometric.hpp"

namespace DNDS::Cauchy
{
    struct ImmersedColumnSite
    {
        Geom::tPoint point, normal;
        real weight;
        index body, primitive;
        int zone;
        bool selected;
    };

    std::vector<ImmersedColumnSite> OwnedColumnSites(const FiniteVolume &);
    ImmersedFluxProjection PrepareFluxProjection(const FiniteVolume &, const std::vector<ImmersedColumnSite> &);
}
