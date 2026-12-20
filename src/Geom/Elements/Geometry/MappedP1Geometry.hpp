#pragma once

#include "P1Queries.hpp"

namespace DNDS::Geom::ElementsGeometry
{
    struct MappedExclusionSettings
    {
        size_t maximumBoxes = 256;
        unsigned maximumDepth = 60;
    };

    struct MappedExclusionResult
    {
        QueryStatus status = QueryStatus::Uncertain;
        size_t visitedBoxes = 0, peakPendingBoxes = 0;
        unsigned deepestBox = 0;
        size_t pointTests = 0;
    };

    struct MappedP1Certificate
    {
        QueryStatus status = QueryStatus::Unsupported;
        /// Bound on ||A^-1 J(x)-I||_infinity over the whole reference cell.
        /// A is one exact reference Jacobian, not a sampled validity oracle.
        ScalarInterval relativeJacobianDeviation{};
        ScalarInterval referenceJacobianDeterminant{};
        real jacobianDeterminantLower = 0;
        real inverseLipschitzUpper = 0;
        unsigned jacobianVertices = 0;
    };

    /// Owning exact original Hex8/Prism6/Pyramid5 map. This certificate proves
    /// global injectivity and a positive volume Jacobian in a declared
    /// near-affine regime. Uncertain means the sufficient condition failed,
    /// not that a corner-sampled geometry was accepted or necessarily folded.
    /// Point certificates use exact residual bounds; unresolved queries stay
    /// uncertain. Clipping and inner-volume union adapters remain separate.
    class MappedP1Geometry
    {
        struct Data;
        std::shared_ptr<const Data> _data;
        explicit MappedP1Geometry(std::shared_ptr<const Data> data) : _data(std::move(data)) {}

    public:
        static MappedP1Geometry Prepare(const P1GeometryView &cell,
                                        real maximumRelativeJacobianDeviation = .95);
        const MappedP1Certificate &Certificate() const;
        Elem::ElemType Type() const;
        QueryBox Bounds() const;
        /// Registry reference coordinates. Pyramid apex (0,0,1) is handled
        /// exactly without an epsilon-shifted denominator.
        GeometryPoint ReferencePoint(const tPoint &reference) const;
        PointCellResult PointCell(const GeometryPoint &point, unsigned maximumIterations = 16,
                                  real maximumReferenceRadius = 1e-12) const;
        /// Sufficient outside certificates from exact multi-affine chart
        /// enclosures. Exhausted depth/work remains Uncertain; no positive
        /// contact is inferred. Uses a bounded local DFS, not a volume BVH or
        /// any traversal of the background's finest logical lattice.
        MappedExclusionResult ExcludePoint(const GeometryPoint &point, MappedExclusionSettings settings = {}) const;
        MappedExclusionResult ExcludeBox(const QueryBox &box, MappedExclusionSettings settings = {}) const;
        PointCellResult PointCell(const GeometryPoint &point, MappedExclusionSettings settings) const
        {
            auto result = PointCell(point);
            if (result.status == QueryStatus::Uncertain)
            {
                const auto excluded = ExcludePoint(point, settings);
                result.exclusionBoxes = excluded.visitedBoxes;
                if (excluded.status == QueryStatus::Outside)
                    result.status = QueryStatus::Outside;
            }
            return result;
        }
        /// Conservative image of a parameter box. Hex: [-1,1]^3. Prism:
        /// x,y in [0,1], z in [-1,1]; the box encloses its x+y<=1 subset.
        /// Pyramid: collapsed u,v in [-1,1], z in [0,1], corresponding to
        /// registry coordinates ((1-z)u,(1-z)v,z). All are multi-affine charts.
        QueryBox ParameterImageBounds(const QueryBox &parameters) const;
        std::shared_ptr<const void> Publication() const { return _data; }
    };
}
