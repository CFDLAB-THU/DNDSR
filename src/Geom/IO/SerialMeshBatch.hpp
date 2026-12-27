#pragma once

#include "Geom/IO/NativeMeshCGNS.hpp"
#include <variant>

namespace DNDS::Geom
{
    struct CGNSFileInput
    {
        std::string path;
        t_FBCName_2_ID boundaryId;
        CGNSZPolicy zPolicy = CGNSZPolicy::Automatic;
    };

    struct SerialMeshInput
    {
        MPIInfo mpi;
        int dimension;
        int readerRank;
        NativeMeshBuildOptions options;
        std::optional<NativePeriodicImportOptions> periodic;
        NativeSerialDistribution distribution;
        std::variant<CGNSFileInput, NativeSerialMeshData> source;
    };

    /// Each designated reader reads its file or supplies its own serial
    /// data. Only layout, counts and identity metadata travel to the control
    /// group. Even distribution uses common sparse payload rounds. Both
    /// placements enter the same grouped primary topology construction.
    std::vector<std::optional<NativeOwnedMeshData>> ReadSerialMeshesOwned(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        std::vector<std::optional<SerialMeshInput>> inputs);
}
