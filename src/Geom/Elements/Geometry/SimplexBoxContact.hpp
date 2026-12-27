#pragma once

#include "P1Queries.hpp"

namespace DNDS::Geom::ElementsGeometry::Detail
{
    /// Nondegenerate input in represented world coordinates. Never round
    /// a posed vertex into this predicate. Only the boolean result is used.
    struct SimplexBoxContact
    {
        std::array<tPoint, 4> vertices;
        QueryStatus ClassifyTetrahedron(const tPoint &x) const;
        bool Intersects(const QueryBox &box, bool tetrahedron) const;
        bool IntersectsPlanarFace(const QueryBox &box, unsigned nodes, size_t &tests) const;
        static QueryStatus InteriorCover(const std::vector<const SimplexBoxContact *> &cells, const QueryBox &box);
    };
}
