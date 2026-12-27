#pragma once

#include "Geom/Unstructured/OwnedMeshData.hpp"

namespace DNDS::Geom
{
    /// Explicit default selected by a construction frontend. Includes the
    /// boundary-node-boundary ring; this is policy, not an inferred traversal.
    GhostSpec DefaultNativeMeshGhostSpec(const NativeOwnedMeshData &owned, int cellLayers = 1,
                                         bool completeOwnedNodeStars = true);

    /// Completed-operation convenience for callers requesting a mesh state.
    /// Zero preserves a retained recipe, or selects the one-ring default when
    /// absent. A positive depth overrides standard Cell2Cell prefixes only;
    /// custom paths remain intact. Owned builders do not invoke this operation.
    std::shared_ptr<const UnstructuredMeshState> AssembleNativeMesh(
        const MPIInfo &mpi, NativeOwnedMeshData owned, int cellLayers = 0);

    /// Final ghost materialization from authoritative owned global rows.
    /// The caller supplies the exact requested recipe on every rank. This class
    /// does not invent boundary rings, node stars or other coverage policy.
    class NativeMeshAssembler
    {
        struct Assembly;

    public:
        enum class CaptureScope
        {
            Full,
            Primary ///< Cell and boundary node cones, primary IDs, and their companions.
        };

        /// Local phase. Pins the input and detaches the owned rows from
        /// the old ghost schedule. The coordinator must compare the complete
        /// inventory on the mesh membership before distributed consumption.
        static NativeOwnedMeshData CaptureLocal(const UnstructuredMeshState &source, const MPIInfo &mpi,
                                                std::string &inventory, CaptureScope scope = CaptureScope::Full);
        /// One-mesh driver for capture and inventory agreement.
        static NativeOwnedMeshData CaptureOwned(const UnstructuredMeshState &source, const MPIInfo &mpi,
                                                CaptureScope scope = CaptureScope::Full);
        static std::shared_ptr<const UnstructuredMeshState> Build(const MPIInfo &mpi, NativeOwnedMeshData owned,
                                                                  const GhostSpec &specification);
        /// Each present slot consumes detached owned data only. An explicit
        /// recipe is used verbatim. Otherwise expand the retained or default
        /// recipe to the requested cell depth as in AssembleNativeMesh.
        struct Input
        {
            MPIInfo mpi;
            NativeOwnedMeshData owned;
            int cellLayers = 0;
            std::optional<GhostSpec> recipe;
        };
        static std::vector<std::shared_ptr<const UnstructuredMeshState>> BuildBatch(
            const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
            std::vector<std::optional<Input>> inputs);
    };
}
