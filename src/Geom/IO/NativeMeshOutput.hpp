#pragma once

#include "Geom/Unstructured/UnstructuredMeshState.hpp"

namespace DNDS::Geom
{
    /// Owned output-only buffers. Periodic node images stay with their node's
    /// owner and pointSourceRows maps them to original local point-field rows.
    /// This is not a mesh workspace: no topology or legacy arrays are cloned.
    struct NativeMeshOutput
    {
    private:
        struct Member;

    public:
        Runtime::Array<real> coordinates;
        std::vector<index> pointSourceRows, connectivity, offsets;
        std::vector<uint8_t> types;
        index nodeOffset = 0, cellOffset = 0, globalNodes = 0, globalCells = 0, globalConnectivity = 0;
        /// Standalone volume layout on mpi.comm. Drive the same sparse point
        /// request and label rounds as BuildBatch with a single participating
        /// mesh. Preserve the source communicator's preflight policy.
        static NativeMeshOutput Build(const UnstructuredMeshState &source, const MPIInfo &mpi);

        struct Input
        {
            const UnstructuredMeshState &source;
            MPIInfo mpi;
            bool boundary = false;
        };
        /// Build volume or physical-boundary VTK layouts together. A boundary
        /// uses the same owner, cone and image ordering as ExtractBoundary,
        /// with pointSourceRows addressing the *original* volume nodes.
        /// Empty slots mark nonmembers. The control communicator alone carries
        /// metadata and sparse setup records, even for reversed memberships.
        static std::vector<std::optional<NativeMeshOutput>> BuildBatch(
            const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
            const std::vector<std::optional<Input>> &inputs);
    };
}
