#pragma once

#include "Geom/Spatial/ElementGeometry.hpp"
#include "DNDS/Runtime/Array/Array.hpp"
#include <memory>
#include <string>
#include <vector>

namespace DNDS::Runtime
{
    class CommunicationContext;
}

namespace DNDS::Geom
{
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
            std::shared_ptr<Runtime::CommunicationContext> context);
        bool SupportsClassification() const;
        int PhysicalDimension() const;
        index Size() const;
        index GlobalPrimitiveCount() const;
        index GlobalSourceElementCount() const;
        const std::vector<BoundaryLabel> &Labels() const;
        const std::vector<BoundaryBody> &Bodies() const;
        BoundaryPrimitive Primitive(index row) const;
        /// Borrowed view: retain this snapshot through use. No nearest-point,
        /// sign, or inside/outside query is implied by this accessor.
        ElementGeometryView Geometry(index row) const;
        /// Uniform parametric discrepancy from the source element: Quad4 fan
        /// approximation plus center rounding; zero for unsplit Line2/Tri3.
        real RepresentationError(index row) const;
        const Runtime::Array<index> &Records() const;
        const Runtime::Array<real> &Coordinates() const;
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
