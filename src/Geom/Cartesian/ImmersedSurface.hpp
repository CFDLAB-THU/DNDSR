#pragma once

#include "CartesianMeshSettings.hpp"
#include "CartesianSolid.hpp"
#include "Geom/Spatial/ElementGeometry.hpp"

namespace DNDS::Geom::Cartesian
{
    /// Physical point, unit normal into fluid and optional quadrature measure.
    struct WallIntercept
    {
        tPoint point = tPoint::Zero(), normal = tPoint::Zero();
        real weight = 0;
    };

    /// One convex closed material surface on a stationary Cartesian tree.
    /// Distributed setup and queries are matching host collectives. No fluid
    /// state or time-integration policy belongs to this geometry publication.
    class ImmersedSurface
    {
        struct Data;
        std::shared_ptr<const Data> _data;
        explicit ImmersedSurface(std::shared_ptr<const Data> data) : _data(std::move(data)) {}

    public:
        static ImmersedSurface Prepare(int dim, const std::shared_ptr<Runtime::CommunicationContext> &context,
                                       const CartesianInput::CartesianMeshSettings &settings);
        int Dimension() const;
        index Body() const;
        int Zone() const;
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
        template <int dim>
        std::vector<uint8_t> Classify(const CartesianCellSpace<dim> &space, const RigidPose &pose) const;
        template <int dim>
        CartesianSolidMask<dim> Mask(const CartesianCellSpace<dim> &space, const std::vector<uint8_t> &fluid,
                                     uint64_t generation) const;
    };
}
