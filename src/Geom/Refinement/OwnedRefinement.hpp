#pragma once

#include "Geom/Refinement/NativeMeshRefinement.hpp"

namespace DNDS::Geom
{
    /// One participating source for a refinement round. The controller
    /// retains it through construction. Absent groups supply nullopt.
    struct OwnedRefinementInput
    {
        const NativeOwnedMeshData &source;
        MPIInfo mpi;
        NativeMeshBuildOptions options;
        bool preserveCellIds = false; ///< Elevation only. Children have fresh IDs.
    };

    using RefinementInputs = std::vector<std::optional<OwnedRefinementInput>>;
    using RefinementResults = std::vector<std::optional<NativeOwnedMeshDerivedResult>>;

    /// All participating ranks provide the same ordered slots, including
    /// empty owners. Both operations return owned, global-index relations.
    RefinementResults ElevateOwnedBatch(const MPIInfo &control,
                                        const std::shared_ptr<Runtime::CommunicationContext> &context,
                                        const RefinementInputs &inputs);
    RefinementResults BisectOwnedBatch(const MPIInfo &control,
                                       const std::shared_ptr<Runtime::CommunicationContext> &context,
                                       const RefinementInputs &inputs);
}
