#pragma once

#include "Geom/Unstructured/NativeMeshPreparation.hpp"

namespace DNDS::Geom
{
    struct OwnedPartitionInput
    {
        const NativeOwnedMeshData &source;
        MPIInfo mpi;
        NativePartitionOptions options;
    };

    /// Coordinate independent cell cuts and the resulting owned row moves.
    /// The METIS reader path is rank-local. Only the ParMETIS provider
    /// enters an active subset of a mesh communicator.
    std::vector<std::optional<NativeOwnedMeshTransitionResult>> PartitionNativeMeshesOwned(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<std::optional<OwnedPartitionInput>> &inputs);
}
