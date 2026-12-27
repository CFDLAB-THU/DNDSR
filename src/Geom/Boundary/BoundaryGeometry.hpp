#pragma once

#include "Geom/Spatial/ElementGeometry.hpp"
#include "DNDS/Runtime/Array/Array.hpp"
#include <memory>
#include <optional>
#include <cmath>
#include <string>
#include <vector>

namespace DNDS::Runtime
{
    class CommunicationContext;
    class RowTransferPlan;
}

namespace DNDS::Geom
{
    struct UnstructuredMesh;

    /// Small owning value. The native cone can reference noncontiguous nodes.
    struct BoundarySimplex
    {
        using Points = Eigen::Matrix<real, 3, Eigen::Dynamic, Eigen::ColMajor, 3, 3>;
        Points points;
        Elem::ElemType Type() const { return points.cols() == 2 ? Elem::Line2 : Elem::Tri3; }
        const Points &Coordinates() const & { return points; }
        Points Coordinates() && { return std::move(points); }
    };

    enum class BoundaryLabelKind
    {
        Base,
        Zone,
        Section,
        BoundaryCondition
    };

    /// IDs are the lexicographic order of escaped source paths. They are stable
    /// across rank counts and reader placement for the same source catalog.
    struct BoundaryLabel
    {
        index id = -1, parent = -1;
        BoundaryLabelKind kind = BoundaryLabelKind::Base;
        std::string name, path;
        int base = 0, zone = 0, section = 0, boundaryCondition = 0;
        int cgnsBoundaryType = 0;
    };

    /// Exactly one of id or nameOrPath must be supplied. A short name must
    /// identify one label uniquely; a full path is unambiguous.
    struct BoundarySelector
    {
        index id = -1;
        std::string nameOrPath;
    };

    struct BoundaryWallSelection
    {
        index bodyId = -1;
        std::string name;
        std::vector<BoundarySelector> patches;
    };

    /// Provenance for a validated logical half wall. Coordinates of the
    /// published physical source remain unchanged.
    struct BoundarySymmetry
    {
        int side = -1;
        tPoint point = tPoint::Zero(), inward = tPoint::Zero();
        real tolerance = 0, maximumSeamOffset = 0;
        bool selfIntersectionChecked = false;
        real Distance(const tPoint &x) const { return inward.dot(x - point); }
        tPoint Snap(const tPoint &x) const
        {
            const real d = Distance(x);
            return std::abs(d) <= tolerance ? tPoint(x - d * inward) : x;
        }
    };

    struct BoundaryBody
    {
        index id = -1;
        std::string name;
        std::vector<index> selectedLabels;
        index primitives = 0, components = 0;
        tPoint lower = tPoint::Zero(), upper = tPoint::Zero();
        /// Upward bound on the sum of absolute component signed measures
        /// (area in 2D, volume in 3D), a sanity diagnostic, not a nested-body
        /// volume classifier. Component orientation uses the exact sum.
        real componentMeasure = 0, maximumRepresentationError = 0;
        /// +1/-1 if all components share that signed orientation, otherwise 0.
        /// Reversing normals never changes the bounded-interior convention.
        int orientation = 0;
        /// Closed embedded single component with convex incident solid cones.
        /// Certified during CGNS topology validation before distribution.
        bool convex = false;
    };

    struct BoundaryPrimitive
    {
        index id, sourceElement, sectionLabel, boundaryLabel, bodyId;
        Elem::ElemType sourceType;
        index piece;
    };

    namespace Detail
    {
        struct BoundaryGeometryData;
        struct BoundaryGeometryBuilder;
    }

    /// Immutable owned-only boundary geometry, independent of a volume mesh.
    /// Each row is Line2 (2D) or Tri3 (3D), with xyz coordinates preserved.
    /// Patch and body identities are distinct; bodyId == -1 is unselected.
    /// Read leases freeze shared Runtime storage for this snapshot's lifetime.
    class BoundaryGeometry
    {
        std::shared_ptr<const Detail::BoundaryGeometryData> _data;
        explicit BoundaryGeometry(std::shared_ptr<const Detail::BoundaryGeometryData> data) : _data(std::move(data)) {}
        friend struct Detail::BoundaryGeometryBuilder;

    public:
        /// Collectively publish owned Line2/Tri3 patches as one nearest-query
        /// union (body 0). Coordinates are xyz rows of width 6/9. Generated
        /// primitive IDs follow owned rank prefixes; they are publication IDs,
        /// not persistent identities across repartition. No closed-surface or
        /// inside/outside assertion is made, even when the patches form a shell.
        static BoundaryGeometry FromOwnedPatchUnion(
            int dimension, Runtime::Array<real> coordinates,
            std::shared_ptr<Runtime::CommunicationContext> context,
            const std::vector<std::pair<index, index>> &sourcePieces = {});
        /// Same coordinate layout as FromOwnedPatchUnion. Each row belongs
        /// to one group in [0, groups). A query names its group by body ID.
        /// Empty groups and locally absent sources are valid.
        static BoundaryGeometry FromOwnedPatchGroups(
            int dimension, Runtime::Array<real> coordinates,
            std::shared_ptr<Runtime::CommunicationContext> context,
            size_t groups, const std::vector<index> &groupIds);
        bool SupportsClassification() const;
        int PhysicalDimension() const;
        index Size() const;
        index GlobalPrimitiveCount() const;
        index GlobalSourceElementCount() const;
        const std::vector<BoundaryLabel> &Labels() const;
        const std::vector<BoundaryBody> &Bodies() const;
        const std::optional<BoundarySymmetry> &Symmetry() const;
        bool SelfIntersectionChecked() const;
        BoundaryPrimitive Primitive(index row) const;
        BoundarySimplex Geometry(index row) const;
        /// Predicate-only coordinates with seam vertices logically snapped.
        BoundarySimplex PredicateGeometry(index row) const;
        const UnstructuredMesh &Mesh() const;
        const Runtime::Array<index> &CellLabels() const;
        /// Uniform parametric discrepancy from the source element: Quad4 fan
        /// approximation plus center rounding; zero for unsplit Line2/Tri3.
        real RepresentationError(index row) const;
        const Runtime::Array<index> &Records() const;
        /// Pack only the requested simplices even for a repeated source row.
        Runtime::Array<real> ExchangeCoordinates(const Runtime::RowTransferPlan &route) const;
        const Runtime::Array<real> &RepresentationErrors() const;
        /// Serial ingress has no distributed ownership scope, even at one
        /// rank. Distributed ingress retains the communicator that assigned
        /// these owned rows. Copies share the immutable publication identity.
        bool IsDistributed() const;
        std::shared_ptr<const void> Publication() const;
        std::shared_ptr<Runtime::CommunicationContext> DistributionContext() const;
        /// Setup-only local communicator comparison; never a collective.
        /// Reject serial/replicated input and a different rank set or ordering.
        /// Retained query callbacks compare publication identities instead of
        /// calling MPI repeatedly through this validation boundary.
        void ValidateDistributedFor(const Runtime::CommunicationContext &context) const;
    };
}
