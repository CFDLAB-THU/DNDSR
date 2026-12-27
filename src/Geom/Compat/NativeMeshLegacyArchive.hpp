#pragma once
#include "Geom/Transition/NativeMeshAssembler.hpp"
#include "DNDS/Serializer/SerializerBase.hpp"

namespace DNDS::Geom
{
    /// Owned-only schema selection/decoding; no intermediate readable mesh.
    /// A non-null flag opts shared native archives into an even read if the
    /// writer rank count changed. It is set on this path so the caller can
    /// recut the distributed mesh. Default and per-rank reads stay strict.
    NativeOwnedMeshData ReadCompatibleNativeMeshArchiveOwned(
        const MPIInfo &mpi, Serializer::SerializerBaseSSP serializer, const std::string &name,
        Serializer::ArrayGlobalOffset partition = Serializer::ArrayGlobalOffset_Unknown,
        bool *repartitionOnRankChange = nullptr);
    /// Decode native full archives or legacy primary archives after exact
    /// collectively agreed schema selection. The serializer is already open.
    /// Schema selection, codec acceptance and file-read recovery remain
    /// coordinated even when compute-transfer preflight is disabled. The file
    /// contains no execution-policy setting; new maps use default-on contexts.
    std::shared_ptr<const UnstructuredMeshState> ReadCompatibleNativeMeshArchive(
        const MPIInfo &mpi, Serializer::SerializerBaseSSP serializer, const std::string &name,
        Serializer::ArrayGlobalOffset partition = Serializer::ArrayGlobalOffset_Unknown,
        int ghostLayers = 1);

    /// One-way legacy primary archive import. Decode owned legacy array wire
    /// records directly into Runtime storage; saved ghosts/maps are ignored.
    /// Original IDs survive; a fresh namespace is created once on import.
    class NativeMeshLegacyArchive
    {
    public:
        static NativeOwnedMeshData ReadOwned(const MPIInfo &mpi, Serializer::SerializerBaseSSP serializer,
                                             const std::string &name,
                                             Serializer::ArrayGlobalOffset partition = Serializer::ArrayGlobalOffset_Unknown);
        static std::shared_ptr<const UnstructuredMeshState> Read(const MPIInfo &mpi, Serializer::SerializerBaseSSP serializer,
                                                                 const std::string &name,
                                                                 Serializer::ArrayGlobalOffset partition = Serializer::ArrayGlobalOffset_Unknown,
                                                                 int ghostLayers = 1);
    };
}
