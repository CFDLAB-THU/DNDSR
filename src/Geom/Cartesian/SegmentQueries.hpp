#pragma once

#include "RootQueryGeometry.hpp"

namespace DNDS::Geom::Cartesian
{
    /// Segment clipped to an actual leaf in root axes. Split-plane ties on
    /// parallel axes belong to the half-open upper child. Isolated point
    /// contacts have no length and do not add a station.
    struct SegmentInterval
    {
        real begin = 0, end = 1;
        bool Clip(real origin, real direction, real lower, real upper)
        {
            if (direction == 0)
                return lower <= origin && origin < upper;
            real a = (lower - origin) / direction, b = (upper - origin) / direction;
            if (b < a)
                std::swap(a, b);
            begin = std::max(begin, a);
            end = std::min(end, b);
            return begin < end;
        }
    };

    template <int dim>
    class SegmentQuery
    {
        const RootQueryGeometry<dim> &_root;
        tPoint _a, _delta;
        DyadicTree::LatticeBox<dim> _box;

    public:
        SegmentQuery(const RootQueryGeometry<dim> &root, const tPoint &start, const tPoint &end) : _root(root)
        {
            const auto bounds = root.LatticeEnclosure({start.cwiseMin(end), start.cwiseMax(end)});
            DNDS_check_throw_info(bounds && start.allFinite() && end.allFinite() && (end - start).squaredNorm() > 0,
                                  "invalid segment or empty Cartesian root intersection");
            _box = *bounds;
            const auto local = [&](const tPoint &x) -> tPoint
            {
                return root.NormalizedPoint(ElementsGeometry::GeometryPoint::FromCoordinates(x)).Rounded();
            };
            _a = local(start);
            _delta = local(end) - _a;
        }
        const auto &Box() const { return _box; }
        std::optional<SegmentInterval> Intersection(const DyadicTree::DyadicNodeKey<dim> &key) const
        {
            const auto cell = _root.NormalizedCellBounds(key);
            SegmentInterval interval;
            for (int i = 0; i < dim; ++i)
                if (!interval.Clip(_a[i], _delta[i], cell.lower[i], cell.upper[i]))
                    return {};
            return interval;
        }
        bool operator()(const DyadicTree::DyadicNodeKey<dim> &key) const { return bool(Intersection(key)); }
    };
}
