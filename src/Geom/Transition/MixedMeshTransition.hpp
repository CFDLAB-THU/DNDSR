#pragma once

#include "Geom/Transition/MeshTransition.hpp"
#include "Geom/Cartesian/CartesianRecut.hpp"

namespace DNDS::Geom
{
    /// Controller for a pure change of ownership on an admitted set of
    /// meshes. Each slot is either a native transition or an SFC recut.
    /// Nonmembers omit both requests. The caller pins the input handles
    /// until publication and keeps the old epoch on any rejection.
    struct MixedMeshTransition
    {
        std::optional<PreparedMeshTransition::Batch> unstructured;
        std::vector<std::optional<Cartesian::CartesianRecut::Result>> trees;

        /// Begin leaf traffic before the independent native remap. After
        /// the new spaces are known, check all compact and native parent
        /// routes in one round. No source publication is modified here.
        static MixedMeshTransition PrepareBatch(
            const std::shared_ptr<Runtime::CommunicationContext> &control,
            const std::vector<std::optional<PreparedMeshTransition::Request>> &meshes,
            const std::vector<std::shared_ptr<Runtime::CommunicationContext>> &meshDomains,
            const std::vector<std::optional<Cartesian::CartesianRecut::Input>> &inputs);
    };
}
