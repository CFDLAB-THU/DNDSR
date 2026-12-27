#pragma once

#include "Geom/Elements/Elements.hpp"
#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace DNDS::Geom::ElementsGeometry
{
    /// Diagnostic build identity; neither backend changes the exact predicates.
    const char *ExactArithmeticBackend();
    struct ScalarInterval
    {
        real lower = 0, upper = 0;
        bool Contains(real value) const { return lower <= value && value <= upper; }
    };

    struct QueryBox
    {
        tPoint lower = tPoint::Zero(), upper = tPoint::Zero();
        void Validate() const;
        QueryBox Expanded(real radius) const;
        /// Outward upper diameter of the represented closed box. The result
        /// may be infinity for extreme bounds; no finite-radius guarantee is
        /// made when squared-distance intervals overflow.
        real DiameterUpper() const;
        /// Sufficient test only. Fall back to exact support tests on false.
        bool CertifiedInsideBall(const tPoint &center, real radius) const;
    };

    struct PointApproximation
    {
        tPoint value = tPoint::Zero();
        real errorUpper = 0;
    };

    /// An exact represented point, independent of an element or pose lifetime.
    /// This keeps a facial centroid or quadrature point on its represented
    /// geometry through distributed routing. Conversion to numerical sampling
    /// coordinates has an explicit Euclidean error bound.
    class GeometryPoint
    {
        struct Data;
        std::shared_ptr<const Data> _data;
        explicit GeometryPoint(std::shared_ptr<const Data> data) : _data(std::move(data)) {}
        friend class P1GeometryView;
        friend class RigidPose;
        friend class PosedGeometryView;
        friend class PreparedSimplex;
        friend class MappedP1Geometry;
        friend class PreparedP1Volume;
        friend class PreparedBoundarySimplex;
        friend class BoundaryClosestWitness;
        friend class AffinePreimageMap;

    public:
        static GeometryPoint FromCoordinates(const tPoint &point);
        /// Canonical rational text is a variable-sized setup payload. The
        /// receiver applies a configured byte cap before parsing, never silently
        /// rounding or truncating a coordinate. Noncanonical encodings reject.
        static GeometryPoint FromCanonicalEncoding(const std::string &encoded, size_t maximumBytes = 65536);
        std::string CanonicalEncoding() const;
        QueryBox Bounds() const;
        /// Numerical coordinates for callers that do not use an error bound.
        tPoint Rounded() const;
        PointApproximation Approximate() const;
        bool InBox(const QueryBox &box) const;
        GeometryPoint AffineImage(const tGPoint &matrix, const tPoint &offset) const;
        GeometryPoint AffinePreimage(const tGPoint &matrix, const tPoint &offset) const;
    };

    /// Immutable exact inverse for repeated point and conservative box queries.
    class AffinePreimageMap
    {
        struct Data;
        std::shared_ptr<const Data> _data;

    public:
        AffinePreimageMap(const tGPoint &matrix, const tPoint &offset);
        GeometryPoint Point(const GeometryPoint &world) const;
        QueryBox Bounds(const QueryBox &world) const;
    };

    /// Bounds for the exact affine map represented by these coefficients.
    /// No orthogonality or inverse-by-transpose assumption is made.
    QueryBox AffineImageBounds(const QueryBox &box, const tGPoint &matrix, const tPoint &offset);
    QueryBox AffinePreimageBounds(const QueryBox &box, const tGPoint &matrix, const tPoint &offset);
    real NonnegativeSumUpper(real a, real b);
    /// Closed physical distance test between two axis-aligned parameter boxes
    /// mapped by the same full-rank axes and positive uniform scale. Origin
    /// cancels. Arithmetic refers to the represented input coefficients.
    bool AffineBoxesWithinDistance(const QueryBox &a, const QueryBox &b,
                                   const tGPoint &axes, real scale, int dimension, real radius);

    enum class QueryStatus
    {
        Inside,
        Boundary,
        Outside,
        Intersects,
        Covered,
        Uncertain,
        Unsupported,
        Degenerate,
        Inverted
    };

    /// Exact relation of a closed axis-aligned box to the centered ball in
    /// dimension 1..3. Unused coordinates must be zero. Covered includes
    /// tangency; Outside is strict disjointness; Intersects is a partial cut.
    /// Comparisons use the existing exact backend and do not square in fp64.
    QueryStatus CenteredBallBox(const QueryBox &box, int dimension, real radius);

    enum class P1Backend : uint8_t
    {
        Unsupported,
        Direct,
        Planar,
        Mapped
    };

    struct GeometryCapabilities
    {
        bool firstOrder = false;
        bool bounds = false, pointCell = false, cellBox = false, clipCellBox = false;
        int dimension = 0, nodes = 0;
        P1Backend preparation = P1Backend::Unsupported;
    };

    /// Capabilities extend the existing Elements registry. Quad4 predicates
    /// require a planar strictly convex geometry; warped quads and other
    /// mapped P1 volumes have a separate certified preparation path.
    template <Elem::ElemType type>
    struct GeometryQueryTraits
    {
        using Element = Elem::ElementTraits<type>;
        static constexpr bool firstOrder = Element::order == 1;
        static constexpr bool simplex = type == Elem::Line2 || type == Elem::Tri3 || type == Elem::Tet4;
        static constexpr bool predicates = simplex || type == Elem::Quad4;
        static constexpr bool mapped = type == Elem::Hex8 || type == Elem::Prism6 || type == Elem::Pyramid5;
        static constexpr P1Backend preparation = simplex ? P1Backend::Direct : type == Elem::Quad4 ? P1Backend::Planar
                                                                           : mapped                ? P1Backend::Mapped
                                                                                                   : P1Backend::Unsupported;
        static constexpr GeometryCapabilities Capabilities()
        {
            return {firstOrder, firstOrder, predicates, predicates, predicates, Element::dim, Element::numNodes, preparation};
        }
    };

    GeometryCapabilities Capabilities(Elem::ElemType type);

    struct PointCellResult
    {
        QueryStatus status = QueryStatus::Uncertain;
        /// Convenient numerical representative; use referenceBounds when
        /// propagating error. A contained bilinear inverse may be irrational.
        tPoint reference = tPoint::Zero();
        std::array<ScalarInterval, 3> referenceBounds{};
        std::array<ScalarInterval, 8> weights{};
        int count = 0;
        unsigned inverseIterations = 0;
        size_t exclusionBoxes = 0;
        bool Contained() const { return status == QueryStatus::Inside || status == QueryStatus::Boundary; }
    };

    struct ClipResult
    {
        QueryStatus status = QueryStatus::Uncertain;
        ScalarInterval measure{};
        int dimension = 0;
        bool HasContact() const { return status == QueryStatus::Intersects || status == QueryStatus::Covered; }
    };

    /// Borrowed column-major [3,node] CPU coordinates. Real predicates refer to
    /// these exact binary input coordinates. Caller retains their read scope.
    /// P2 and unknown types are rejected at construction, never demoted to P1.
    class P1GeometryView
    {
        Elem::ElemType _type;
        const real *_coordinates;
        index _nodes;

    public:
        P1GeometryView(Elem::ElemType type, const real *coordinates, index nodes);
        Elem::ElemType Type() const { return _type; }
        Eigen::Map<const tSmallCoords> Coordinates() const { return {_coordinates, 3, _nodes}; }
        GeometryCapabilities GetCapabilities() const { return Capabilities(_type); }
        QueryBox Bounds() const;
        /// Outward enclosure of the maximum distance between input nodes.
        ScalarInterval Diameter() const;
        /// Conservative sweep for any admitted displacement of every material
        /// point by at most radius. Does not infer a bound from endpoint poses.
        QueryBox SweptBounds(real radius) const { return Bounds().Expanded(radius); }
        tPoint ReferenceMap(const tPoint &reference) const;
        GeometryPoint NodeAverage() const;
        /// Exact reference map for Line2, Tri3 and Quad4 facial samples. The
        /// supplied reference coordinates must lie in the closed reference
        /// face. Quadrature weights/integration error belong to the consumer.
        GeometryPoint FacePoint(const tPoint &reference) const;
        tGPoint Jacobian(const tPoint &reference) const;
        QueryStatus ValidateGeometry() const;
        PointCellResult PointCell(const tPoint &point) const;
        PointCellResult PointCell(const GeometryPoint &point) const;
        ClipResult ClipCellBox(const QueryBox &box) const;
        QueryStatus CellBox(const QueryBox &box) const { return ClipCellBox(box).status; }
    };

    struct BilinearFaceCertificate
    {
        QueryStatus status = QueryStatus::Uncertain;
        /// Maximum pointwise deviation from a uniform reference-patch center
        /// fan. This bounds Hausdorff distance, not inner/outer inclusion.
        ScalarInterval parameterDeviation{};
        /// Lower bound over the whole face of its oriented area Jacobian
        /// projected onto the unit normal at the reference center.
        ScalarInterval minimumProjectedJacobian{};
    };

    /// Exact Quad4 coefficient calculation. Projection positivity is checked
    /// over the whole bilinear face, not inferred from arbitrary samples.
    /// A level l uses 2^l by 2^l patches and four fan triangles per patch.
    BilinearFaceCertificate CertifyBilinearFace(const P1GeometryView &face, unsigned level);

    /// Length of Line2 or area of a spatial Tri3, with exact squared arithmetic
    /// and outward conversion. This does not use the XY volume-cell contract
    /// of Tri3; all three physical coordinates participate in surface area.
    ScalarInterval SurfaceSimplexMeasure(const P1GeometryView &face);

    /// Exact oriented boundary integral about one represented origin. In 2D,
    /// accepts XY Line2; in 3D, spatial Tri3. Sum gives signed enclosed measure
    /// only when the caller has established a closed, consistently oriented
    /// boundary. No closedness, inside/outside or non-self-intersection claim
    /// is inferred from a nonzero integral. Storage is constant per component.
    class OrientedBoundaryMeasure
    {
        struct Data;
        std::unique_ptr<Data> _data;

    public:
        explicit OrientedBoundaryMeasure(int dimension, const tPoint &origin = tPoint::Zero());
        ~OrientedBoundaryMeasure();
        OrientedBoundaryMeasure(OrientedBoundaryMeasure &&) noexcept;
        OrientedBoundaryMeasure &operator=(OrientedBoundaryMeasure &&) noexcept;
        void Add(const P1GeometryView &face);
        int Sign() const;
        ScalarInterval Measure() const;
        ScalarInterval AbsoluteMeasure() const;
    };

    /// Exact rigid path in the represented real coefficients. q(lambda) is
    /// linear in [q0,q1]; R(q) is the rational Cayley rotation. Placement uses
    /// R(q(lambda))*R(q0)^T about center plus lambda*translation. No libm sine
    /// accuracy or endpoint-only motion bound is assumed. Dimension 2 uses q_z.
    struct RigidCayleyPath
    {
        int dimension = 3;
        tPoint center = tPoint::Zero(), q0 = tPoint::Zero(), q1 = tPoint::Zero();
        tPoint translation = tPoint::Zero();

        void Validate() const;
        /// Uniform forward AND inverse displacement on the reference ball:
        /// 2*|q1-q0|*radius + |translation|, enclosed outward.
        real DisplacementUpper(real radius) const;
        bool ReferenceBallContains(const tPoint &point, real radius) const;
        QueryBox PointBounds(const tPoint &referencePoint, real lambda) const;
        QueryBox InversePointBounds(const tPoint &worldPoint, real lambda) const;
        QueryBox CellBounds(const P1GeometryView &referenceCell, real lambda) const;
        /// Inverse transformation and barycentric tests use exact rationals.
        /// The returned reference coordinates belong to the original cell.
        PointCellResult PointCell(const P1GeometryView &referenceCell, const tPoint &worldPoint, real lambda) const;
    };

    struct UnionCoverResult;
    class PosedGeometryView;

    /// Immutable exact isometry, prepared once per body/time. Material nodes
    /// remain in their original frame; copying or composing a pose never rounds
    /// their positions. Bounds alone are rounded outward for spatial routing.
    class RigidPose
    {
        struct Data;
        std::shared_ptr<const Data> _data;
        explicit RigidPose(std::shared_ptr<const Data> data);
        friend class PosedGeometryView;
        friend class PreparedSimplex;
        friend UnionCoverResult CertifySimplexUnionBox(const std::vector<PosedGeometryView> &,
                                                       const QueryBox &, int, size_t);

    public:
        RigidPose();
        static RigidPose At(const RigidCayleyPath &path, real lambda);
        /// Absolute x -> R x + offset. Quaternion components are (w,x,y,z).
        /// Normalize in rational arithmetic, including half turns.
        static RigidPose FromQuaternion(const std::array<real, 4> &orientation, const tPoint &offset);
        /// Result applies this pose, then the supplied world-frame motion.
        RigidPose Then(const RigidPose &after) const;
        bool IsIdentity() const;
        bool PreservesXY() const;
        /// Numerical vector transform. Exact point predicates retain the
        /// represented pose, including its translation, through Apply().
        tGPoint Rotation() const;
        /// Canonical exact coefficients for agreement/restart, never a hash.
        std::string CanonicalEncoding() const;
        QueryBox PointBounds(const tPoint &referencePoint) const;
        QueryBox InversePointBounds(const tPoint &worldPoint) const;
        QueryBox ReferencePointFrom(const RigidPose &source, const tPoint &sourcePoint) const;
        bool PointInBall(const tPoint &referencePoint, const tPoint &worldCenter, real radius) const;
        GeometryPoint Apply(const GeometryPoint &point) const;
        GeometryPoint Inverse(const GeometryPoint &point) const;
    };

    /// Borrowed material geometry plus an owned immutable pose. Point-cell
    /// weights refer to the original element, including after many updates.
    class PosedGeometryView
    {
        P1GeometryView _reference;
        RigidPose _pose;
        friend UnionCoverResult CertifySimplexUnionBox(const std::vector<PosedGeometryView> &,
                                                       const QueryBox &, int, size_t);

    public:
        PosedGeometryView(P1GeometryView reference, RigidPose pose) : _reference(reference), _pose(std::move(pose)) {}
        const P1GeometryView &Reference() const { return _reference; }
        const RigidPose &Pose() const { return _pose; }
        QueryStatus ValidateGeometry() const { return _reference.ValidateGeometry(); }
        QueryBox Bounds() const;
        PointCellResult PointCell(const tPoint &worldPoint) const;
        PointCellResult PointCell(const GeometryPoint &worldPoint) const;
        /// Exact mean of material nodes, then the exact pose. This is the
        /// geometric centroid for a simplex and a placement anchor otherwise.
        GeometryPoint NodeAverage() const { return _pose.Apply(_reference.NodeAverage()); }
        /// Outward floating-point enclosure of the posed node mean.
        QueryBox NodeAverageBounds() const;
        PointCellResult PointCellFrom(const RigidPose &source, const tPoint &sourcePoint) const;
        ClipResult ClipCellBox(const QueryBox &worldBox) const;
    };

    /// Immutable exact geometry for repeated CPU affine-simplex or planar
    /// convex Quad4 queries at one pose. The historical name is retained.
    /// Owns its coordinates and halfspaces; no borrowed input or mutable cache
    /// survives construction. Query-specific clipped pieces remain temporary.
    class PreparedSimplex
    {
    public:
        /// Single-threaded batch scratch. A pose and a represented material
        /// vertex uniquely determine the exact world point and its enclosure.
        class VertexCache
        {
            friend class PreparedSimplex;
            struct Data;
            std::unique_ptr<Data> _data;

        public:
            VertexCache();
            ~VertexCache();
        };

    private:
        friend class PlanarCoverIndex;
        struct Data;
        std::shared_ptr<const Data> _data;
        PreparedSimplex(P1GeometryView reference, const RigidPose *pose, VertexCache *cache = nullptr);
        friend UnionCoverResult CertifySimplexUnionBox(const std::vector<PreparedSimplex> &,
                                                       const QueryBox &, int, size_t);

    public:
        static PreparedSimplex Prepare(P1GeometryView reference) { return PreparedSimplex(reference, nullptr); }
        static PreparedSimplex Prepare(const PosedGeometryView &geometry) { return PreparedSimplex(geometry.Reference(), &geometry.Pose()); }
        static PreparedSimplex Prepare(const PosedGeometryView &geometry, VertexCache &cache)
        {
            return PreparedSimplex(geometry.Reference(), &geometry.Pose(), &cache);
        }
        QueryStatus ValidateGeometry() const;
        QueryBox Bounds() const;
        /// Same status as PointCell, without requiring interpolation weights.
        QueryStatus ClassifyPoint(const GeometryPoint &point) const;
        /// Closed contact as in ClipCellBox(box).HasContact(), without the measure.
        bool HasBoxContact(const QueryBox &box) const;
        PointCellResult PointCell(const tPoint &point) const;
        PointCellResult PointCell(const GeometryPoint &point) const;
        ClipResult ClipCellBox(const QueryBox &box) const;
        std::shared_ptr<const void> Publication() const { return _data; }
    };

    /// Local acceleration for repeated positive-area XY box queries on selected
    /// subsets of the same prepared Tri3/Quad4 table. Opposite full edges
    /// cancel only when both rows occur in the individual query. Uncertain
    /// delegates to CertifySimplexUnionBox, including for unsupported cells.
    class PlanarCoverIndex
    {
        struct Data;
        std::unique_ptr<Data> _data;

    public:
        explicit PlanarCoverIndex(const std::vector<std::optional<PreparedSimplex>> &cells);
        ~PlanarCoverIndex();
        QueryStatus Classify(const std::vector<size_t> &rows, const QueryBox &box);
    };

    struct UnionCoverResult
    {
        QueryStatus status = QueryStatus::Uncertain;
        size_t processedCells = 0, peakPieces = 0;
        size_t boxPairTests = 0, overlapTests = 0;
        size_t separationTests = 0, planeSeparatedPairs = 0;
        size_t materialFramePairs = 0;
        size_t boxPlaneClips = 0, wholeContainedCells = 0;
        bool partitionCertificate = false;
    };

    /// Exact local union certificate. Clipped measures are additive only after
    /// checking zero-volume pair intersections. Overlapping support falls back
    /// to convex subtraction. No rounded measure sum is a coverage witness.
    /// 2D requires Tri3 and an XY box; 3D requires Tet4.
    /// A resource cap returns Uncertain; it never truncates into a hole vote.
    UnionCoverResult CertifySimplexUnionBox(const std::vector<P1GeometryView> &cells,
                                            const QueryBox &box, int dimension, size_t maxPieces = 4096);
    UnionCoverResult CertifySimplexUnionBox(const std::vector<PosedGeometryView> &cells,
                                            const QueryBox &box, int dimension, size_t maxPieces = 4096);
    UnionCoverResult CertifySimplexUnionBox(const std::vector<PreparedSimplex> &cells,
                                            const QueryBox &box, int dimension, size_t maxPieces = 4096);

    /// Enclose FE interpolation plus supplied source and representation error.
    /// cellInterpolationError bounds the difference between the FE field and
    /// the intended continuous field; it cannot be inferred from real arithmetic.
    /// Optional nominal uses only the represented nodal values and midpoints
    /// of weight enclosures. Supplied error allowances never change its value.
    ScalarInterval InterpolateScalar(const PointCellResult &location,
                                     const real *values, const real *nodeErrors,
                                     int count, real cellInterpolationError, real *nominal = nullptr);
}
