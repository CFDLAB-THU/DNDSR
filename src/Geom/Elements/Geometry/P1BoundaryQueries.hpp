#pragma once

#include "P1Queries.hpp"

namespace DNDS::Geom::ElementsGeometry
{
    struct BoundaryQueryCapabilities
    {
        bool closestPoint = false;
        int parityDimension = 0;
    };

    /// Boundary operations extend the same Elements registry used by P1
    /// volume queries. A line's nearest point may be embedded in 3D; its
    /// parity operation represents a boundary only in the XY plane.
    template <Elem::ElemType type>
    struct BoundaryGeometryQueryTraits
    {
        using Element = Elem::ElementTraits<type>;
        static constexpr BoundaryQueryCapabilities Capabilities()
        {
            return {Element::order == 1 && (type == Elem::Line2 || type == Elem::Tri3),
                    type == Elem::Line2 ? 2 : type == Elem::Tri3 ? 3
                                                                 : 0};
        }
    };
    BoundaryQueryCapabilities BoundaryCapabilities(Elem::ElemType type);

    enum class BoundarySegmentContact : uint8_t
    {
        None,
        Start,
        End,
        Interior,
        Overlap
    };

    struct BoundaryRayContribution
    {
        /// Exact contact of the UNPERTURBED origin with this closed simplex.
        /// A caller must handle this before interpreting the parity sum.
        bool originOnSurface = false;
        /// One crossing of the positive-axis ray with a formally perturbed
        /// transverse origin. False when originOnSurface is true.
        bool crosses = false;
    };

    /// An immutable exact closest witness. Distances refer to the represented
    /// simplex and exact query point; source-to-representation error remains
    /// the boundary owner's separate contract. Intervals are outward bounds,
    /// not tie tests. CompareDistance resolves even overlapping intervals.
    class BoundaryClosestWitness
    {
        struct Data;
        std::shared_ptr<const Data> _data;
        explicit BoundaryClosestWitness(std::shared_ptr<const Data> data) : _data(std::move(data)) {}
        friend class PreparedBoundarySimplex;

    public:
        GeometryPoint Point() const;
        ScalarInterval SquaredDistance() const;
        ScalarInterval Distance() const;
        /// -1, 0 or +1 by exact squared distance. Equality leaves body/patch/
        /// primitive identity tie-breaking to the caller. Queries may differ.
        int CompareDistance(const BoundaryClosestWitness &other) const;
        /// Exact closed-radius test; no inference from rounded intervals.
        /// Nonfinite or negative radii reject.
        bool WithinDistance(real radius) const;
        /// Feature dimension: 0 at a vertex, 1 on an open edge, 2 in the
        /// triangle interior. Unused barycentric entries are zero.
        int FeatureDimension() const;
        int Nodes() const;
        std::array<ScalarInterval, 3> BarycentricWeights() const;
    };

    /// Owns exact coordinates once, independent of the input read lifetime.
    /// Nondegenerate Line2/Tri3 only; P2 and implicit Quad4 triangulation are
    /// refused. No closedness, nesting, sign or complete-search claim follows
    /// from one primitive. The caller supplies complete selected-wall support.
    class PreparedBoundarySimplex
    {
        struct Data;
        std::shared_ptr<const Data> _data;
        explicit PreparedBoundarySimplex(std::shared_ptr<const Data> data) : _data(std::move(data)) {}

    public:
        static PreparedBoundarySimplex Prepare(const P1GeometryView &face);
        Elem::ElemType Type() const;
        QueryBox Bounds() const;
        /// Exact signed side of the oriented supporting plane (right side
        /// of a directed Line2 in XY). Positive is exterior for outward input.
        int OrientedSide(const GeometryPoint &point) const;
        /// Exact finite visibility test. A positive-length coplanar contact
        /// remains distinct from an isolated touch at either endpoint.
        BoundarySegmentContact Segment(const GeometryPoint &from, const GeometryPoint &to) const;
        /// Certified lower bound for squared distance, also for an interval
        /// enclosing an exact query. Zero is always a valid filter fallback.
        real SquaredDistanceLower(const QueryBox &query) const;
        BoundaryClosestWitness ClosestPoint(const GeometryPoint &point) const;
        BoundaryClosestWitness ClosestPoint(const tPoint &point) const
        {
            return ClosestPoint(GeometryPoint::FromCoordinates(point));
        }
        /// Line2 requires dimension=2 and all geometry/query z=0. Tri3
        /// requires dimension=3. axis must be less than dimension.
        /// In 2D, the other coordinate is shifted by formal +epsilon. In 3D,
        /// coordinates (axis+1)%3 and (axis+2)%3 are shifted by +epsilon and
        /// +epsilon^2. Exact lexicographic signs select shared-edge/vertex
        /// ownership without numerical displacement or random retries. The
        /// same axis must be used for every primitive in one parity sum.
        BoundaryRayContribution RayParity(const GeometryPoint &point, int dimension, unsigned axis = 0, int direction = 1) const;
        BoundaryRayContribution RayParity(const tPoint &point, int dimension, unsigned axis = 0, int direction = 1) const
        {
            return RayParity(GeometryPoint::FromCoordinates(point), dimension, axis, direction);
        }
    };
}
