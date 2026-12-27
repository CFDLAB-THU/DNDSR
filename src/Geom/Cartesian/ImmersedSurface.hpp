#pragma once

#include "CartesianMeshSettings.hpp"
#include "CartesianSolid.hpp"
#include "Geom/Spatial/ElementGeometry.hpp"

namespace DNDS::Geom
{
    class PreparedBoundaryQueries;
    struct BoundaryPrimitive;
}

namespace DNDS::Geom::Cartesian
{
    /// Physical point, unit normal into fluid and optional quadrature measure.
    struct WallIntercept
    {
        tPoint point = tPoint::Zero(), normal = tPoint::Zero();
        real weight = 0;
        /// Optional bounded visibility certificate on a fixed imported wall.
        /// Consumed only during host stencil construction.
        std::function<bool(const tPoint &)> visible;
        index primitive = -1, patch = -1;
        /// Stable within a body. Owner and row refer to the current physical
        /// quadrature partition, independent of the winning fluid receiver.
        index site = -1;
        int ownerRank = -1;
        index ownerRow = -1;
    };

    /// Display connectivity for a physical quadrature site. A curved patch
    /// keeps its own quadrature weight, independent of its chordal measure.
    struct PhysicalWallCell
    {
        index body = -1, primitive = -1, site = -1, patch = -1, parent = -1, source = -1;
        int zone = 0, nodeCount = 0;
        std::array<tPoint, 4> nodes{};
        std::array<index, 4> nodeIds{};

        static PhysicalWallCell Imported(const BoundaryPrimitive &id, int zone,
                                         const tSmallCoords &coordinates, const RigidPose &pose);
    };

    /// One closed material surface. Moving surfaces must be convex.
    /// Distributed setup and queries are matching host collectives. No fluid
    /// state or time-integration policy belongs to this geometry publication.
    class ImmersedSurface
    {
        friend class ImmersedClassification;
        struct Data;
        std::shared_ptr<const Data> _data;
        explicit ImmersedSurface(std::shared_ptr<const Data> data) : _data(std::move(data)) {}

    public:
        static ImmersedSurface Prepare(int dim, const std::shared_ptr<Runtime::CommunicationContext> &context,
                                       const CartesianInput::CartesianMeshSettings &settings,
                                       std::shared_ptr<const PreparedBoundaryQueries> imported = {}, bool stationary = false);
        /// One ordered analytic catalog or a single imported surface. Agreement
        /// precedes any imported-wall provider call on this communicator.
        static std::vector<ImmersedSurface> PrepareCatalog(int dim, const std::shared_ptr<Runtime::CommunicationContext> &context,
                                                           const CartesianInput::CartesianMeshSettings &settings,
                                                           std::shared_ptr<const PreparedBoundaryQueries> imported = {}, bool stationary = false);
        bool Analytic() const;
        /// Purely local operations on analytic bodies, for callers admitting
        /// an entire catalog in one checked phase.
        template <int dim>
        std::vector<uint8_t> ClassifyAnalytic(const CartesianCellSpace<dim> &space, const RigidPose &pose) const;
        std::vector<WallIntercept> ProjectAnalytic(const RigidPose &pose, const std::vector<tPoint> &points,
                                                   const std::vector<real> &ranges) const;
        int Dimension() const;
        index Body() const;
        int Zone() const;
        int SymmetrySide() const;
        /// Native, rank-independent fingerprint of the selected material
        /// shape. Used to reject changed input on a same-tree restart.
        uint64_t Fingerprint() const;
        real RadiusAbout(const tPoint &center) const;
        /// Bound relative to the posed body, independent of its rotation pivot.
        std::pair<tPoint, real> BoundingBall(const RigidPose &pose) const;
        /// Zero on the wall and inside. Uses the represented point in the
        /// inverse pose. No tolerance band is added to the material surface.
        std::vector<uint8_t> Fluid(const RigidPose &pose, const std::vector<tPoint> &points) const;
        std::vector<WallIntercept> Project(const RigidPose &pose, const std::vector<tPoint> &points,
                                           const std::vector<real> &ranges) const;
        std::vector<WallIntercept> Quadrature(const RigidPose &pose) const;
        /// Iterate the fixed analytic angular rule without gathering remote
        /// geometry. The visitor can retain just the patches in its support.
        void VisitAngularPatches(const RigidPose &pose,
                                 const std::function<void(const PhysicalWallCell &, const tPoint &, int)> &visit) const;
        /// Only materialized on request, in local Quadrature order.
        std::vector<PhysicalWallCell> OutputCells(const RigidPose &pose) const;
        template <int dim>
        std::vector<uint8_t> Classify(const CartesianCellSpace<dim> &space, const RigidPose &pose) const;
        template <int dim>
        CartesianSolidMask<dim> Mask(const CartesianCellSpace<dim> &space, const std::vector<uint8_t> &fluid,
                                     uint64_t generation) const;
    };
}
