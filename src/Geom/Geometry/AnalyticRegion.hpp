#pragma once

#include "Geom/Elements/Geometry/P1Queries.hpp"

namespace DNDS::Geom
{
    /// Initialization input; validated and copied by AnalyticRegion factories.
    /// The represented affine map, not an inverse-by-transpose approximation,
    /// defines posed geometry. Its axes must be numerically orthonormal.
    struct AnalyticFrame
    {
        tPoint origin = tPoint::Zero();
        tGPoint axes = tGPoint::Identity();
    };

    enum class RegionBoxRelation
    {
        Inside,
        Outside,
        Uncertain
    };

    /// Immutable value geometry, independent of sizing, trees and solvers.
    /// Inside certifies the whole closed query; Outside certifies disjointness.
    /// Uncertain includes actual intersections and conservative affine-box
    /// ambiguities. It must never authorize removing an entire query cell.
    class AnalyticRegion
    {
        enum class Kind
        {
            Box,
            Sphere,
            Cylinder
        };
        Kind _kind;
        int _dimension;
        real _radius;
        AnalyticFrame _frame;
        ElementsGeometry::QueryBox _localBounds, _bounds;
        bool _identityAxes = false, _zeroOrigin = false;

        AnalyticRegion(Kind kind, int dimension, real radius,
                       ElementsGeometry::QueryBox localBounds, AnalyticFrame frame);

    public:
        /// A centered box with positive half extents in each active dimension.
        /// In 2D the third half extent is zero and the frame preserves XY.
        static AnalyticRegion Box(int dimension, const tPoint &halfExtents, AnalyticFrame frame = {});
        /// A sphere in 3D and disk in 2D. Sphere orientation is immaterial, so
        /// the factory takes only a world center and radius.
        static AnalyticRegion Sphere(int dimension, const tPoint &center, real radius);
        /// Local last axis is axial. 3D: circular capped cylinder. 2D: its
        /// rectangular axial section, x in [-radius,radius], y in [-halfLength,halfLength].
        static AnalyticRegion Cylinder(int dimension, real radius, real halfLength, AnalyticFrame frame = {});

        int Dimension() const { return _dimension; }
        /// Exact finite control description for collective agreement, not a
        /// lossy hash. Signed zero has one canonical spelling.
        std::string Definition() const;
        const ElementsGeometry::QueryBox &Bounds() const { return _bounds; }
        RegionBoxRelation Classify(const ElementsGeometry::QueryBox &query) const;
    };
}
