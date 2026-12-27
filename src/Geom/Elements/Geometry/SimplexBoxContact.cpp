#include "SimplexBoxContact.hpp"
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Intersections_3/Iso_cuboid_3_Triangle_3.h>
#include <CGAL/Intersections_3/Iso_cuboid_3_Tetrahedron_3.h>
#include <map>

namespace DNDS::Geom::ElementsGeometry::Detail
{
    namespace
    {
        using Kernel = CGAL::Exact_predicates_inexact_constructions_kernel;
        Kernel::Point_3 Point(const tPoint &p)
        {
            return {p[0], p[1], p[2]};
        }
    }
    QueryStatus SimplexBoxContact::ClassifyTetrahedron(const tPoint &x) const
    {
        const auto &v = vertices;
        const auto side = Kernel::Tetrahedron_3(Point(v[0]), Point(v[1]), Point(v[2]), Point(v[3])).bounded_side(Point(x));
        if (side == CGAL::ON_BOUNDARY)
            return QueryStatus::Boundary;
        return side == CGAL::ON_BOUNDED_SIDE ? QueryStatus::Inside : QueryStatus::Outside;
    }
    bool SimplexBoxContact::Intersects(const QueryBox &box, bool tetrahedron) const
    {
        const Kernel::Iso_cuboid_3 cube(Point(box.lower), Point(box.upper));
        const auto a = Point(vertices[0]), b = Point(vertices[1]), c = Point(vertices[2]);
        if (tetrahedron)
            return CGAL::do_intersect(Kernel::Tetrahedron_3(a, b, c, Point(vertices[3])), cube);
        return CGAL::do_intersect(Kernel::Triangle_3(a, b, c), cube);
    }

    bool SimplexBoxContact::IntersectsPlanarFace(const QueryBox &box, unsigned nodes, size_t &tests) const
    {
        ++tests;
        if (Intersects(box, false))
            return true;
        if (nodes == 3)
            return false;
        // The convex planar Quad4 admission permits either exact diagonal.
        ++tests;
        return CGAL::do_intersect(Kernel::Triangle_3(Point(vertices[0]), Point(vertices[2]), Point(vertices[3])),
                                  Kernel::Iso_cuboid_3(Point(box.lower), Point(box.upper)));
    }

    QueryStatus SimplexBoxContact::InteriorCover(const std::vector<const SimplexBoxContact *> &cells, const QueryBox &box)
    {
        const Kernel::Iso_cuboid_3 cube(Point(box.lower), Point(box.upper));
        // All inputs have positive orientation. Across any surface the
        // multiplicity changes by its signed incidence. If no uncancelled
        // triangle touches the closed box, this multiplicity is constant
        // almost everywhere on an open neighborhood of the box. A single
        // containing tetrahedron gives positive multiplicity arbitrarily
        // close to the witness, even at a vertex. Closedness gives coverage.
        using Vertex = std::array<real, 3>;
        using Triangle = std::array<Vertex, 3>;
        std::map<Triangle, index> jumps;
        bool inside = false;
        for (const auto *cell : cells)
        {
            const auto &v = cell->vertices;
            if (!inside)
                inside = cell->ClassifyTetrahedron(box.lower) != QueryStatus::Outside;
            for (int omit = 0; omit < 4; ++omit)
            {
                Triangle key;
                int sign = omit % 2 ? -1 : 1;
                int n = 0;
                for (int j = 0; j < 4; ++j)
                    if (j != omit)
                    {
                        key[n] = {v[j][0], v[j][1], v[j][2]};
                        for (int k = n++; k > 0 && key[k] < key[k - 1]; --k)
                        {
                            std::swap(key[k], key[k - 1]);
                            sign = -sign;
                        }
                    }
                jumps[key] += sign;
            }
        }
        if (!inside)
            return QueryStatus::Outside;
        for (const auto &[key, count] : jumps)
        {
            if (!count)
                continue;
            const auto point = [](const Vertex &v)
            { return Kernel::Point_3(v[0], v[1], v[2]); };
            if (CGAL::do_intersect(Kernel::Triangle_3(point(key[0]), point(key[1]), point(key[2])), cube))
                return QueryStatus::Uncertain;
        }
        return QueryStatus::Covered;
    }
}
