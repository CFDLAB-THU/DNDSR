#pragma once

#include "Geom/Elements/Geometry/P1BoundaryQueries.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace DNDS::Geom
{
    /// Local nearest-feature search after box discovery. Keep every exact tie
    /// for callers that need the incident wall star or a stable label tie-break.
    class NearestCandidates
    {
        struct Entry
        {
            index row;
            real lower;
        };
        ElementsGeometry::GeometryPoint _point;
        ElementsGeometry::QueryBox _query;
        real _radius, _upper;
        std::vector<Entry> _rows;

    public:
        using Witness = ElementsGeometry::BoundaryClosestWitness;
        using Matches = std::vector<std::pair<size_t, Witness>>;

        NearestCandidates(const ElementsGeometry::GeometryPoint &point, real radius)
            : _point(point), _query(point.Bounds()), _radius(radius),
              _upper(std::nextafter(radius * radius, std::numeric_limits<real>::infinity()))
        {
            DNDS_check_throw_info(std::isfinite(radius) && radius >= 0, "invalid nearest query radius");
        }

        void Add(index row, const ElementsGeometry::PreparedBoundarySimplex &simplex)
        {
            const real lower = simplex.SquaredDistanceLower(_query);
            if (lower <= _upper)
                _rows.push_back({row, lower});
        }

        template <typename Lookup>
        Matches Closest(Lookup &&simplex, uint64_t &tests)
        {
            Matches ties;
            if (_rows.empty())
                return ties;
            // One likely winner usually suffices to exclude all other
            // candidates. No complete distance ordering is needed.
            const auto first = std::min_element(_rows.begin(), _rows.end(), [](auto a, auto b)
                                                { return a.lower < b.lower; });
            std::iter_swap(_rows.begin(), first);
            real upper = _upper;
            for (const auto &entry : _rows)
            {
                if (entry.lower > upper)
                    continue;
                ++tests;
                auto hit = simplex(entry.row).ClosestPoint(_point);
                if (!hit.WithinDistance(_radius))
                    continue;
                const int comparison = ties.empty() ? -1 : hit.CompareDistance(ties.front().second);
                if (comparison < 0)
                {
                    ties.clear();
                    upper = hit.SquaredDistance().upper;
                }
                if (comparison <= 0)
                    ties.emplace_back(size_t(entry.row), std::move(hit));
            }
            return ties;
        }
    };
}
