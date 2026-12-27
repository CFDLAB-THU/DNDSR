#pragma once

#include "Geom/Geometry/Geometric.hpp"
#include "DNDS/Core/Span.hpp"

namespace DNDS::Geom::Cartesian
{
    /// A rectangular part of a Cartesian subface (a segment in 2D).
    /// Tangents are unit vectors. The two spans are half lengths.
    struct WallFootprint
    {
        tPoint center, normal;
        std::array<tPoint, 2> tangent;
        std::array<real, 2> span;
        int dimension;

        /// Clip the facet to the extrusion of the footprint along the
        /// physical normal. Work relative to the rectangle center. Multiplying
        /// the edge inequalities by the incidence cosine avoids division at
        /// grazing incidence. Return physical length/area, including projection.
        real Overlap(SpanView<const tPoint> nodes, const tPoint &n, tPoint &witness) const
        {
            const real cosine = -normal.dot(n);
            if (cosine <= 64 * std::numeric_limits<real>::epsilon())
                return 0;
            DNDS_check_throw_info((dimension == 2 && nodes.size() == 2) ||
                                      (dimension == 3 && (nodes.size() == 3 || nodes.size() == 4)),
                                  "expected a wall segment or convex triangle/quad");
            int count = int(nodes.size());
            std::array<tPoint, 8> a, b;
            for (int j = 0; j < count; ++j)
                a[j] = nodes[j] - center;
            for (int d = 0; d < dimension - 1; ++d)
            {
                const tPoint axis = cosine * tangent[d] + n.dot(tangent[d]) * normal;
                for (int sign : {-1, 1})
                {
                    const auto distance = [&](const tPoint &x)
                    { return cosine * span[d] - sign * axis.dot(x); };
                    if (dimension == 2)
                    {
                        const real x = distance(a[0]), y = distance(a[1]);
                        if (x < 0 && y < 0)
                            return 0;
                        if (x < 0 || y < 0)
                            a[x < 0 ? 0 : 1] = (a[0] + (x / (x - y)) * (a[1] - a[0])).eval();
                        continue;
                    }
                    int length = 0;
                    const auto append = [&](const tPoint &p)
                    {
                        DNDS_check_throw_info(length < int(b.size()), "nonconvex wall patch exceeds clipping capacity");
                        b[length++] = p;
                    };
                    int prev = count - 1;
                    real x = distance(a[prev]);
                    for (int j = 0; j < count; ++j)
                    {
                        const real y = distance(a[j]);
                        if ((x < 0 && y > 0) || (x > 0 && y < 0))
                            append(a[prev] + (x / (x - y)) * (a[j] - a[prev]));
                        if (y >= 0)
                            append(a[j]);
                        x = y;
                        prev = j;
                    }
                    if (length < 3)
                        return 0;
                    count = length;
                    std::copy_n(b.begin(), count, a.begin());
                }
            }
            witness.setZero();
            for (int j = 0; j < count; ++j)
                witness += a[j];
            witness = center + witness / count;
            if (dimension == 2)
                return (a[1] - a[0]).norm();
            real twice = 0;
            for (int j = 2; j < count; ++j)
                twice += n.dot((a[j - 1] - a[0]).cross(a[j] - a[0]));
            return .5 * std::abs(twice);
        }
    };

    struct WallOverlap
    {
        index site;
        int rank;
        real area;
    };
}
