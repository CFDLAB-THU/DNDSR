#pragma once

#include "Geom/Cartesian/CartesianGeometry.hpp"
#include "Geom/DyadicTree/DistributedDyadicTree.hpp"
#include "Geom/Elements/Geometry/P1Queries.hpp"
#include <optional>

namespace DNDS::Geom::Cartesian
{
    /// Conservative bridge between represented world coordinates and exact
    /// dyadic lattice boxes. Inverse-by-transpose is not sufficient: a supplied
    /// floating rotation is only approximately orthonormal. Exact affine
    /// interval arithmetic accounts for that discrepancy and endpoint rounding.
    template <int dim>
    class RootQueryGeometry
    {
        Cartesian::CartesianRoot<dim> _root;
        DyadicTree::DyadicTopology<dim> _topology;
        tGPoint _axes = tGPoint::Identity(), _scale = tGPoint::Identity();
        tPoint _origin = tPoint::Zero();
        std::optional<ElementsGeometry::AffinePreimageMap> _axisPreimage, _scalePreimage;
        bool _unitFrame = false;
        bool _exactLattice = false;

    public:
        RootQueryGeometry(Cartesian::CartesianRoot<dim> root, unsigned height) : _root(root), _topology(height)
        {
            root.Validate();
            for (int axis = 0; axis < dim; ++axis)
            {
                _origin[axis] = root.origin[axis];
                _scale(axis, axis) = root.side;
                for (int row = 0; row < dim; ++row)
                    _axes(row, axis) = root.axes[row][axis];
            }
            _unitFrame = root.side == 1 && (_origin.array() == 0).all() &&
                         (_axes.array() == tGPoint::Identity().array()).all();
            if (!_unitFrame)
            {
                _axisPreimage.emplace(_axes, _origin);
                _scalePreimage.emplace(_scale, tPoint::Zero());
            }
            // With a binary half-lattice unit and aligned origin the integer
            // coordinates of all vertices and centers fit exactly in FP64.
            // General affine queries still require the rational fallback.
            const real halfUnit = std::ldexp(root.side, -int(height) - 1);
            int exponent = 0;
            _exactLattice = (_axes.array() == tGPoint::Identity().array()).all() &&
                            std::frexp(root.side, &exponent) == .5 && std::isnormal(halfUnit);
            for (int d = 0; d < dim && _exactLattice; ++d)
            {
                const real offset = _origin[d] / halfUnit;
                _exactLattice = std::abs(offset) <= 0x1p52 && offset == std::trunc(offset) &&
                                offset * halfUnit == _origin[d] && std::isfinite(_origin[d] + root.side);
            }
        }
        static ElementsGeometry::QueryBox Expand(ElementsGeometry::QueryBox box, real radius)
        {
            box = box.Expanded(radius);
            if constexpr (dim == 2)
                box.lower[2] = box.upper[2] = 0;
            return box;
        }
        static bool Intersects(const ElementsGeometry::QueryBox &a, const ElementsGeometry::QueryBox &b)
        {
            return (a.lower.array() <= b.upper.array()).all() && (b.lower.array() <= a.upper.array()).all();
        }
        ElementsGeometry::GeometryPoint WorldPoint(const ElementsGeometry::GeometryPoint &normalized) const
        {
            if (_unitFrame)
                return normalized;
            return normalized.AffineImage(_scale, tPoint::Zero()).AffineImage(_axes, _origin);
        }
        bool IsUnitFrame() const { return _unitFrame; }
        bool HasExactLattice() const { return _exactLattice; }
        ElementsGeometry::GeometryPoint NormalizedPoint(const ElementsGeometry::GeometryPoint &world) const
        {
            if (_unitFrame)
                return world;
            return _scalePreimage->Point(_axisPreimage->Point(world));
        }
        ElementsGeometry::QueryBox NormalizedBounds(const ElementsGeometry::QueryBox &world) const
        {
            return _unitFrame ? world : _scalePreimage->Bounds(_axisPreimage->Bounds(world));
        }
        ElementsGeometry::QueryBox NormalizedCellBounds(const DyadicTree::DyadicNodeKey<dim> &key) const
        {
            _topology.Validate(key);
            ElementsGeometry::QueryBox result;
            const real scale = real(1) / real(_topology.LatticeSize());
            for (int axis = 0; axis < dim; ++axis)
            {
                result.lower[axis] = real(key.anchor[axis]) * scale;
                result.upper[axis] = real(uint64_t(key.anchor[axis]) + _topology.Side(key)) * scale;
            }
            return result;
        }
        ElementsGeometry::QueryBox CellBounds(const DyadicTree::DyadicNodeKey<dim> &key) const
        {
            // These lattice coordinates are exactly representable binary
            // values. An identity root requires no rational affine evaluation.
            const auto normalized = NormalizedCellBounds(key);
            if (_unitFrame)
                return normalized;
            if (_exactLattice)
                return {normalized.lower * _root.side + _origin, normalized.upper * _root.side + _origin};
            return ElementsGeometry::AffineImageBounds(
                ElementsGeometry::AffineImageBounds(normalized, _scale, tPoint::Zero()), _axes, _origin);
        }
        /// True distance of the represented affine cells, not distance of
        /// their enclosing world AABBs or their rounded query neighborhoods.
        bool WithinDistance(const DyadicTree::DyadicNodeKey<dim> &a,
                            const DyadicTree::DyadicNodeKey<dim> &b, real radius) const
        {
            return ElementsGeometry::AffineBoxesWithinDistance(
                NormalizedCellBounds(a), NormalizedCellBounds(b), _axes, _root.side, dim, radius);
        }
        std::optional<DyadicTree::LatticeBox<dim>> LatticeEnclosure(const ElementsGeometry::QueryBox &world,
                                                                    bool requireContained = false) const
        {
            world.Validate();
            if constexpr (dim == 2)
                DNDS_check_throw_info(world.lower[2] == 0 && world.upper[2] == 0, "2D tree queries require the XY plane");
            return NormalizedLatticeEnclosure(NormalizedBounds(world), requireContained);
        }
        /// Use the same outward bounds for discovery and continuous pruning.
        std::optional<DyadicTree::LatticeBox<dim>> NormalizedLatticeEnclosure(
            const ElementsGeometry::QueryBox &normalized, bool requireContained = false) const
        {
            normalized.Validate();
            if constexpr (dim == 2)
                DNDS_check_throw_info(normalized.lower[2] == 0 && normalized.upper[2] == 0, "2D tree queries require the XY plane");
            DyadicTree::LatticeBox<dim> result;
            for (int axis = 0; axis < dim; ++axis)
            {
                if (requireContained)
                    DNDS_check_throw_info(normalized.lower[axis] >= 0 && normalized.upper[axis] <= 1,
                                          "complete material support envelope must fit inside the BG root");
                if (normalized.upper[axis] < 0 || normalized.lower[axis] > 1)
                    return std::nullopt;
                // The lattice size is a power of two <= 2^31. Scaling clamped
                // finite bounds is exact; outward integer endpoints preserve
                // closed contacts and may add harmless false candidates.
                result.lower[axis] = uint64_t(std::floor(std::max(real(0), normalized.lower[axis]) * real(_topology.LatticeSize())));
                result.upper[axis] = uint64_t(std::ceil(std::min(real(1), normalized.upper[axis]) * real(_topology.LatticeSize())));
            }
            return result;
        }
        /// The normalized dyadic center and half span are exactly representable.
        /// Preserve the reference affine image through the exact world transform.
        ElementsGeometry::GeometryPoint ExactFacePoint(const FaceKey<dim> &face, const tPoint &reference) const
        {
            const ReferencePatch<dim> patch(face, _topology.Height());
            tPoint center = tPoint::Zero();
            tGPoint transform = tGPoint::Zero();
            int tangent = 0;
            for (unsigned axis = 0; axis < 3; ++axis)
            {
                DNDS_check_throw_info(axis < dim - 1 ? std::abs(reference[axis]) <= 1 : reference[axis] == 0,
                                      "point outside Cartesian integration face");
                if (axis >= dim)
                    continue;
                center[axis] = patch.center[axis];
                if (axis != patch.normal)
                    transform(axis, tangent++) = patch.half;
            }
            return WorldPoint(ElementsGeometry::GeometryPoint::FromCoordinates(reference).AffineImage(transform, center));
        }
        /// Affine image of an interior reference point in (-1,1)^dim.
        ElementsGeometry::GeometryPoint InteriorPoint(const DyadicTree::DyadicNodeKey<dim> &key, const tPoint &reference) const
        {
            _topology.Validate(key);
            tPoint center = tPoint::Zero();
            tGPoint scale = tGPoint::Zero();
            const real unit = real(1) / real(_topology.LatticeSize());
            for (int d = 0; d < dim; ++d)
            {
                DNDS_check_throw_info(std::abs(reference[d]) < 1, "Cartesian integration site must be interior");
                scale(d, d) = .5 * real(_topology.Side(key)) * unit;
                center[d] = real(key.anchor[d]) * unit + scale(d, d);
            }
            return WorldPoint(ElementsGeometry::GeometryPoint::FromCoordinates(reference).AffineImage(scale, center));
        }
        ElementsGeometry::GeometryPoint ExactSample(const DyadicTree::DyadicNodeKey<dim> &key, unsigned sample) const
        {
            _topology.Validate(key);
            DNDS_check_throw_info(sample <= (1u << dim), "invalid BG stack sample");
            tPoint normalized = tPoint::Zero();
            const real scale = real(1) / real(_topology.LatticeSize());
            for (int axis = 0; axis < dim; ++axis)
                normalized[axis] = (real(key.anchor[axis]) + real(_topology.Side(key)) *
                                                                 (sample == (1u << dim) ? .5 : real((sample >> axis) & 1u))) *
                                   scale;
            if (_exactLattice)
                return ElementsGeometry::GeometryPoint::FromCoordinates(normalized * _root.side + _origin);
            return WorldPoint(ElementsGeometry::GeometryPoint::FromCoordinates(normalized));
        }
        /// Numerical export; only the unit frame is guaranteed exactly
        /// representable. Predicate/interpolation callers use ExactSample for
        /// other roots or explicitly propagate the coordinate-export error.
        tPoint Sample(const DyadicTree::DyadicNodeKey<dim> &key, unsigned sample) const
        {
            _topology.Validate(key);
            DNDS_check_throw_info(sample <= (1u << dim), "invalid BG stack sample");
            Cartesian::Point<dim> point;
            const real scale = real(1) / real(_topology.LatticeSize());
            for (int axis = 0; axis < dim; ++axis)
                point[axis] = (real(key.anchor[axis]) + real(_topology.Side(key)) *
                                                            (sample == (1u << dim) ? .5 : real((sample >> axis) & 1u))) *
                              scale;
            const auto world = _root.World(point);
            tPoint result = tPoint::Zero();
            for (int axis = 0; axis < dim; ++axis)
                result[axis] = world[axis];
            return result;
        }
    };
}
