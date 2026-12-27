#pragma once

#include "Geom/Unstructured/UnstructuredMesh.hpp"

namespace DNDS::Geom::TreeOverset
{
    /// Explicit ingress, in unposed mesh coordinates. An archive is a keyed
    /// sidecar, independent of the source and destination MPI partitions.
    struct WallDistanceInput
    {
        std::string domain;
        std::vector<int> competition, noSlip;
        std::string archive;
        bool read = false;
        real uncertainty = 0;
        WallSearchOptions search;
        int execution = 0;
    };

    struct MaterialWallInput
    {
        UnstructuredMesh &mesh;
        WallDistanceInput settings;
        /// Supply vectors for a detached numerical mesh using the same
        /// node exchange that validates the competition field.
        bool includeNumericalGhost = false;
    };

    struct MaterialWallDistance
    {
        /// Distance and absolute error, optionally followed by the same
        /// pair for the numerical wall set. No infinite values are encoded.
        Runtime::Array<real> nodal;
        /// Owned vectors in the mesh frame for unstructured RANS consumers.
        Runtime::Array<real> numerical;
        Runtime::Array<real> numericalGhost;
        /// Nonmembers and wall-free bodies supply nullopt in their slot.
        /// Point queries, BVH pulls and node validation share the control
        /// communicator. Bounded BVH prefix gathers keep member rank order.
        /// Explicit sidecars retain the file group membership.
        static std::vector<std::optional<MaterialWallDistance>> PrepareBatch(
            const std::shared_ptr<Runtime::CommunicationContext> &control, int dimension,
            std::vector<std::optional<MaterialWallInput>> inputs);
        static MaterialWallDistance Prepare(UnstructuredMesh &mesh, int dimension, WallDistanceInput input);
    };
}
