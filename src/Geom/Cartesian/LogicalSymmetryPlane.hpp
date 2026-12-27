#pragma once

#include "CartesianMeshSettings.hpp"
#include "Geom/Boundary/BoundaryGeometry.hpp"
#include "Geom/Elements/Geometry/P1BoundaryQueries.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace DNDS::Geom::Cartesian
{
    /// Setup geometry for a logical half domain. Source facet coordinates and
    /// integration weights must remain unchanged; Snap is for predicates only.
    struct LogicalSymmetryPlane
    {
        enum class FacetSide
        {
            Inside,
            Outside,
            Spanning,
            AllSeam
        };
        tPoint point = tPoint::Zero(), inward = tPoint::Zero();
        real tolerance = 0;
        unsigned rayAxis = 0;
        int rayDirection = 1;
        int side = -1;

        static LogicalSymmetryPlane FromSettings(const CartesianInput::CartesianMeshSettings &settings, int dim)
        {
            const int side = settings.wall.symmetrySide;
            DNDS_check_throw_info((dim == 2 || dim == 3) && side >= 0 && side < 2 * dim &&
                                      !settings.periodicAxes[side / 2] && std::isfinite(settings.wall.symmetryTolerance) &&
                                      settings.wall.symmetryTolerance >= 0,
                                  "invalid logical symmetry plane");
            LogicalSymmetryPlane plane;
            plane.side = side;
            for (int i = 0; i < 3; ++i)
            {
                plane.point[i] = settings.origin[i];
                plane.inward[i] = settings.axes[i][side / 2] * (side % 2 ? -1 : 1);
            }
            if (side % 2)
                plane.point -= settings.side * plane.inward;
            const real scale = std::max({real(1), plane.point.cwiseAbs().maxCoeff(), std::abs(settings.side)});
            plane.tolerance = settings.wall.symmetryTolerance > 0 ? settings.wall.symmetryTolerance : 64 * std::numeric_limits<real>::epsilon() * scale;
            for (unsigned axis = 1; axis < unsigned(dim); ++axis)
                if (std::abs(plane.inward[axis]) > std::abs(plane.inward[plane.rayAxis]))
                    plane.rayAxis = axis;
            plane.rayDirection = plane.inward[plane.rayAxis] < 0 ? -1 : 1;
            return plane;
        }
        BoundarySymmetry AsBoundarySymmetry() const
        {
            BoundarySymmetry result;
            result.side = side;
            result.point = point;
            result.inward = inward;
            result.tolerance = tolerance;
            return result;
        }
        real Distance(const tPoint &x) const { return inward.dot(x - point); }
        tPoint Reflect(const tPoint &x) const { return x - 2 * Distance(x) * inward; }
        tPoint Snap(const tPoint &x) const
        {
            const real d = Distance(x);
            return std::abs(d) <= tolerance ? tPoint(x - d * inward) : x;
        }
        FacetSide Select(const tSmallCoords &nodes, real *maximumSeamOffset = nullptr) const
        {
            bool inside = false, outside = false;
            for (index i = 0; i < nodes.cols(); ++i)
            {
                const real d = Distance(nodes.col(i));
                DNDS_check_throw_info(std::isfinite(d), "nonfinite logical symmetry facet coordinate");
                inside |= d > tolerance;
                outside |= d < -tolerance;
                if (maximumSeamOffset && std::abs(d) <= tolerance)
                    *maximumSeamOffset = std::max(*maximumSeamOffset, std::abs(d));
            }
            return inside && outside ? FacetSide::Spanning : inside ? FacetSide::Inside
                                                         : outside  ? FacetSide::Outside
                                                                    : FacetSide::AllSeam;
        }
    };
}
