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

    /// New sibling families in node, cell and boundary order. Mesh rank
    /// order determines offsets even on a permuted control subgroup.
    struct RefinedSpaces
    {
        EntitySpace nodes, cells, boundaries;
        /// New order on each rank is original vertices followed by owned
        /// spans. Source numbering leases are held through local generation.
        index Vertex(int peer, index local) const { return (*nodes._global)(peer, local); }
        index Span(const EntitySpace &original, int peer, index local) const
        {
            return Vertex(peer, CheckedSize::Add(original._global->RLengths().at(peer), local));
        }

        struct Counts
        {
            MPIInfo mpi;
            index nodes, cells, boundaries;
        };
        static std::vector<std::optional<RefinedSpaces>> Build(
            const MPIInfo &control, const std::vector<std::optional<Counts>> &inputs);
    };
}
