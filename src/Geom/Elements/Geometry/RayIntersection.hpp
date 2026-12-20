#pragma once

#include "Geom/Geometry/Geometric.hpp"
#include <optional>

namespace DNDS::Geom::ElementsGeometry
{
    /// Parameter of a closed triangle hit by o+t*d. The caller supplies the
    /// admissible parameter interval. Tangent/coplanar rays do not cross.
    inline std::optional<real> RayTriangle(const tPoint &origin, const tPoint &direction,
                                           const tPoint &a, const tPoint &b, const tPoint &c,
                                           real lower, real upper)
    {
        const tPoint ab = b - a, ac = c - a, n = ab.cross(ac);
        const real denominator = direction.dot(n);
        constexpr real tolerance = 64 * std::numeric_limits<real>::epsilon();
        if (std::abs(denominator) <= tolerance * n.norm() * direction.norm())
            return {};
        const tPoint oa = origin - a;
        const tPoint cross = oa.cross(direction);
        const real u = -cross.dot(ac) / denominator, v = cross.dot(ab) / denominator;
        if (u < -tolerance || v < -tolerance || u + v > 1 + tolerance)
            return {};
        const real t = -oa.dot(n) / denominator;
        return t >= lower && t <= upper ? std::optional<real>(t) : std::nullopt;
    }

    /// First outward crossing of a linear triangle or the four-triangle
    /// center fan of a warped quad. Face winding may differ on the two ranks.
    inline std::optional<real> RayFaceExit(const tPoint &origin, const tPoint &direction,
                                           const tPoint &inside, const std::array<tPoint, 4> &vertices,
                                           int count, real lower)
    {
        DNDS_check_throw_info(count == 3 || count == 4, "wall ray requires a triangle or quadrilateral");
        // The two diagonal midpoints make the quad center invariant under
        // cyclic rotation or reversal, including its floating-point ordering.
        const tPoint center = count == 4 ? tPoint(.25 * ((vertices[0] + vertices[2]) + (vertices[1] + vertices[3]))) : vertices[2];
        std::optional<real> first;
        for (int i = 0; i < (count == 3 ? 1 : 4); ++i)
        {
            const auto &a = vertices[i], &b = vertices[(i + 1) % count];
            const tPoint normal = (b - a).cross(center - a);
            if ((a - inside).dot(normal) * direction.dot(normal) <= 0)
                continue;
            if (auto t = RayTriangle(origin, direction, a, b, center, lower, first.value_or(std::numeric_limits<real>::infinity())))
                first = t;
        }
        return first;
    }
}
