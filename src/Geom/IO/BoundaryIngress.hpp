#pragma once

#include "Geom/IO/BoundaryCGNS.hpp"
#include "Geom/Unstructured/OwnedMeshData.hpp"

namespace DNDS::Geom
{
    struct BoundaryFileInput
    {
        std::shared_ptr<Runtime::CommunicationContext> context;
        std::string path;
        BoundaryCGNSOptions options;
        bool archive = false;
    };

    /// One control-wide setup. Nonmembers supply nullopt; empty owners still
    /// participate. File providers finish before grouped topology and placement.
    std::vector<std::optional<BoundaryGeometry>> ReadBoundaryFiles(
        const std::shared_ptr<Runtime::CommunicationContext> &control,
        const std::vector<std::optional<BoundaryFileInput>> &inputs);

    /// A detached, validated wall image. Capture all images before any
    /// file provider runs. Read leases keep native input storage alive.
    struct BoundaryArchiveImage
    {
        NativeOwnedMeshData owned;
        Runtime::Array<index> labels;
        std::string metadata;
        std::shared_ptr<Runtime::CommunicationContext> context;

        static std::vector<std::optional<BoundaryArchiveImage>> Capture(
            const MPIInfo &control, const std::vector<std::optional<BoundaryGeometry>> &walls);
        void Write(const std::string &path) const;
    };
}
