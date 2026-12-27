#pragma once

#include "Geom/Refinement/NativeMeshRefinement.hpp"

namespace DNDS::Geom
{
    class NativeMeshExtraction
    {
        struct Member;

    public:
        struct BoundaryCones
        {
            std::vector<std::vector<index>> nodes;
            std::vector<std::vector<NodePeriodicBits>> images;
            std::vector<size_t> boundaries;
        };
        /// Local physical rows, ordered as in extraction. Cones use current
        /// global node IDs. The caller pins the same state and read view.
        static BoundaryCones PhysicalBoundary(const UnstructuredMeshState &, const UnstructuredMeshView &);

        /// Extract external boundary elements into an independent mesh. Periodic
        /// seam main/donor rows are omitted; tangential node images are retained.
        /// Used nodes remain on their source owner and are compacted there.
        /// Mapped physical face order takes precedence over boundary row order.
        /// The new namespace retains Node->Node and Cell->Bnd persistent-ID
        /// ancestry, including the compact old-to-boundary node correspondence.
        /// The result has no boundary elements of its own; dimension-one primary
        /// curves are supported; zero-dimensional output is unsupported. Nodes
        /// used only by omitted periodic rows are compacted away. The source is
        /// read directly through its immutable host publication: only referenced
        /// face and node rows are staged, never the complete owned mesh state.
        /// Null communication inherits the source preparation policy. An explicit
        /// override must be agreed by every rank at a drained setup boundary.
        /// Disabled safety agreement retains local checks and aborts on failure.
        static NativeMeshDerivedResult ExtractBoundary(const UnstructuredMeshState &source, const MPIInfo &mpi,
                                                       NativeMeshBuildOptions options = {});

        struct Input
        {
            const UnstructuredMeshState &source;
            MPIInfo mpi;
            NativeMeshBuildOptions options{};
        };

        /// Ordered source slots on the control communicator. Members supply
        /// the mesh communicator even on empty owners. Nonmembers supply
        /// nullopt and receive nullopt. Each result has independent identity.
        static std::vector<std::optional<NativeMeshDerivedResult>> ExtractBoundaryBatch(
            const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
            const std::vector<std::optional<Input>> &inputs);
    };

    /// ConstructBndMesh with a single publication decision across all mesh
    /// memberships. All source and destination facades must be distinct since
    /// each source also receives a node-to-boundary cache. Serialize setup and
    /// read acquisition through Apply. Existing source reads remain valid.
    struct BoundaryExtractionBatch
    {
        struct Input
        {
            UnstructuredMesh &source;
            UnstructuredMesh &destination;
        };

        static void Apply(const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
                          const std::vector<std::optional<Input>> &inputs);

    private:
        struct Publication;
    };
}
