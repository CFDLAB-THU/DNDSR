#pragma once

#include "Geom/Unstructured/UnstructuredMesh.hpp"

namespace DNDS::Geom
{
    /// Fresh unstructured nodal vectors. The caller keeps each distinct mesh
    /// stable through publication. Nonmembers leave a slot empty, while members
    /// with no local rows participate. The predicate is rank-local, synchronous
    /// and called in owned boundary order with a mesh read held.
    struct WallDistanceBatch
    {
        struct Input
        {
            UnstructuredMesh &mesh;
            std::function<bool(t_index)> isWall;
            UnstructuredMesh::WallDistOptions options;
        };

        /// The default replicated search keeps member rank order. Each phase
        /// posts all required gathers before waiting. Point queries share the
        /// prepared service by dimension. Distributed BVH shares bounded
        /// descent and primitive pulls. All paths share one reverse
        /// wall-mark transfer and one forward vector transfer on control.
        static void Build(const std::shared_ptr<Runtime::CommunicationContext> &control,
                          const std::vector<std::optional<Input>> &inputs);
    };
}
