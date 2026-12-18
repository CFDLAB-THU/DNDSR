#include "AnalyticRegion.hpp"
#include <cmath>
#include <cstring>
#include <sstream>
#include <locale>

namespace DNDS::Geom
{
    namespace Q = ElementsGeometry;
    namespace
    {
        void ValidateDimension(int dimension)
        {
            DNDS_check_throw_info(dimension == 2 || dimension == 3, "analytic region dimension must be 2 or 3");
        }
        void ValidatePositive(real value)
        {
            DNDS_check_throw_info(std::isfinite(value) && value > 0, "analytic region length must be positive and finite");
        }
        bool Disjoint(const Q::QueryBox &a, const Q::QueryBox &b)
        {
            return (a.upper.array() < b.lower.array()).any() || (b.upper.array() < a.lower.array()).any();
        }
        bool Contained(const Q::QueryBox &inner, const Q::QueryBox &outer)
        {
            return (inner.lower.array() >= outer.lower.array()).all() && (inner.upper.array() <= outer.upper.array()).all();
        }
    }

    AnalyticRegion::AnalyticRegion(Kind kind, int dimension, real radius,
                                   Q::QueryBox localBounds, AnalyticFrame frame)
        : _kind(kind), _dimension(dimension), _radius(radius), _frame(std::move(frame)), _localBounds(std::move(localBounds))
    {
        ValidateDimension(dimension);
        _localBounds.Validate();
        DNDS_check_throw_info(_frame.origin.allFinite() && _frame.axes.allFinite(), "nonfinite analytic frame");
        DNDS_check_throw_info((_frame.axes.transpose() * _frame.axes - tGPoint::Identity()).cwiseAbs().maxCoeff() <= 1e-12,
                              "analytic frame axes must be orthonormal");
        if (dimension == 2)
            DNDS_check_throw_info(_frame.origin[2] == 0 && _frame.axes(2, 0) == 0 && _frame.axes(2, 1) == 0 &&
                                      _frame.axes(0, 2) == 0 && _frame.axes(1, 2) == 0 && _frame.axes(2, 2) == 1 &&
                                      _localBounds.lower[2] == 0 && _localBounds.upper[2] == 0,
                                  "2D analytic geometry must stay in the XY plane");
        _bounds = Q::AffineImageBounds(_localBounds, _frame.axes, _frame.origin);
        _bounds.Validate();
        _identityAxes = (_frame.axes.array() == tGPoint::Identity().array()).all();
        _zeroOrigin = (_frame.origin.array() == 0).all();
    }

    AnalyticRegion AnalyticRegion::Box(int dimension, const tPoint &halfExtents, AnalyticFrame frame)
    {
        ValidateDimension(dimension);
        DNDS_check_throw_info(halfExtents.allFinite(), "nonfinite box half extents");
        for (int axis = 0; axis < dimension; ++axis)
            ValidatePositive(halfExtents[axis]);
        if (dimension == 2)
            DNDS_check_throw_info(halfExtents[2] == 0, "2D box third half extent must be zero");
        return AnalyticRegion(Kind::Box, dimension, 0, {-halfExtents, halfExtents}, std::move(frame));
    }

    AnalyticRegion AnalyticRegion::Sphere(int dimension, const tPoint &center, real radius)
    {
        ValidateDimension(dimension);
        ValidatePositive(radius);
        tPoint extents = tPoint::Zero();
        for (int axis = 0; axis < dimension; ++axis)
            extents[axis] = radius;
        AnalyticFrame frame;
        frame.origin = center;
        return AnalyticRegion(Kind::Sphere, dimension, radius, {-extents, extents}, std::move(frame));
    }

    AnalyticRegion AnalyticRegion::Cylinder(int dimension, real radius, real halfLength, AnalyticFrame frame)
    {
        ValidateDimension(dimension);
        ValidatePositive(radius);
        ValidatePositive(halfLength);
        tPoint extents = tPoint::Zero();
        for (int axis = 0; axis < dimension; ++axis)
            extents[axis] = axis == dimension - 1 ? halfLength : radius;
        return AnalyticRegion(Kind::Cylinder, dimension, radius, {-extents, extents}, std::move(frame));
    }

    std::string AnalyticRegion::Definition() const
    {
        std::ostringstream result;
        result.imbue(std::locale::classic());
        result << "Geom.AnalyticRegion.v1:" << int(_kind) << ':' << _dimension;
        const auto append = [&](real value)
        {
            if (value == 0)
                value = 0;
            uint64_t bits = 0;
            static_assert(sizeof(bits) == sizeof(value));
            std::memcpy(&bits, &value, sizeof(bits));
            result << ':' << std::hex << bits;
        };
        append(_radius);
        for (int axis = 0; axis < 3; ++axis)
        {
            append(_frame.origin[axis]);
            append(_localBounds.lower[axis]);
            append(_localBounds.upper[axis]);
            for (int row = 0; row < 3; ++row)
                append(_frame.axes(row, axis));
        }
        return result.str();
    }

    RegionBoxRelation AnalyticRegion::Classify(const Q::QueryBox &query) const
    {
        query.Validate();
        if (_dimension == 2)
            DNDS_check_throw_info(query.lower[2] == 0 && query.upper[2] == 0, "2D region query must stay in the XY plane");
        if (Disjoint(query, _bounds))
            return RegionBoxRelation::Outside;
        // Exact represented affine inversion plus outward endpoint conversion.
        // The enclosure can be wider than the preimage: ambiguity is retained.
        const auto local = _identityAxes
                               ? (_zeroOrigin ? query : Q::AffineImageBounds(query, tGPoint::Identity(), -_frame.origin))
                               : Q::AffinePreimageBounds(query, _frame.axes, _frame.origin);
        local.Validate();
        if (Disjoint(local, _localBounds))
            return RegionBoxRelation::Outside;
        if (_kind == Kind::Box || (_kind == Kind::Cylinder && _dimension == 2))
            return Contained(local, _localBounds) ? RegionBoxRelation::Inside : RegionBoxRelation::Uncertain;

        auto radial = local;
        const int radialDimension = _kind == Kind::Sphere ? _dimension : _dimension - 1;
        for (int axis = radialDimension; axis < 3; ++axis)
            radial.lower[axis] = radial.upper[axis] = 0;
        const auto radialRelation = Q::CenteredBallBox(radial, radialDimension, _radius);
        if (radialRelation == Q::QueryStatus::Outside)
            return RegionBoxRelation::Outside;
        if (radialRelation == Q::QueryStatus::Covered &&
            (_kind == Kind::Sphere || Contained(local, _localBounds)))
            return RegionBoxRelation::Inside;
        return RegionBoxRelation::Uncertain;
    }
}
