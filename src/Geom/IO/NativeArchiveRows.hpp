#pragma once

#include "Geom/Unstructured/OwnedMeshData.hpp"
#include "DNDS/Core/OptionalRef.hpp"
#include "DNDS/Serializer/SerializerBase.hpp"

namespace DNDS::Geom
{
    /// Detached file rows. Entity numbering and derived incidence are pending.
    /// Keep the member communicator alive until all slots have been restored.
    struct NativeArchiveRows
    {
        MPIInfo mpi;
        NativeOwnedMeshData owned;
        std::map<EntityKind, index> totals;
    };

    /// Collective file providers. An adaptive read may request a subsequent
    /// graph cut if the archive was written on a different number of ranks.
    NativeArchiveRows ReadNativeArchiveRows(const MPIInfo &mpi, Serializer::SerializerBaseSSP serializer,
                                            const std::string &name, Serializer::ArrayGlobalOffset partition,
                                            OptionalRef<bool> repartitionOnRankChange = {});
    NativeArchiveRows ReadCompatibleArchiveRows(const MPIInfo &mpi, Serializer::SerializerBaseSSP serializer,
                                                const std::string &name, Serializer::ArrayGlobalOffset partition,
                                                OptionalRef<bool> repartitionOnRankChange = {});

    /// One-slot adapter used by existing open-serializer readers.
    NativeOwnedMeshData RestoreNativeArchive(NativeArchiveRows input);

    /// Publish sibling numbering, validate persistent identity and derive
    /// primary incidence across all memberships after closing the files.
    std::vector<std::optional<NativeOwnedMeshData>> RestoreNativeArchiveRows(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        std::vector<std::optional<NativeArchiveRows>> inputs);
}
