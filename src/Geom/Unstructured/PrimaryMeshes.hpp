#pragma once

#include "Geom/Unstructured/NativeMeshBuilder.hpp"

namespace DNDS::Geom
{
    struct PrimaryMeshInput
    {
        NativeMeshInput mesh;
        NativeMeshBuildOptions options;
    };

    /// Construct owned topology for a common list of independent meshes.
    /// A nonmember supplies an empty slot. Empty owners supply real inputs.
    /// The temporary node closure never becomes part of the returned spaces.
    std::vector<std::optional<NativeOwnedMeshData>> BuildPrimaryMeshes(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        std::vector<std::optional<PrimaryMeshInput>> inputs);
}
