#pragma once

#include "Geom/Transition/NativeMeshAssembler.hpp"
#include "DNDS/Serializer/SerializerFactory.hpp"

namespace DNDS::Geom
{
    /// Defaults for partitioned mesh files, independent of solution output.
    inline Serializer::SerializerFactory DefaultPartitionedMeshWriter()
    {
        return {};
    }

    /// Decode authoritative owned arrays and saved coverage policy without
    /// materializing ghosts. Primary archives derive inverse and boundary
    /// incidence from the saved cones before redistribution. Faces and edges
    /// may be constructed later by solver preparation.
    /// File/schema/codec acceptance stays coordinated independently of optional
    /// compute-transfer preflight. Loading creates fresh default-on contexts;
    /// execution policy is not persisted in the file.
    /// A non-null flag opts shared native archives into an even read if the
    /// writer rank count changed. It is set on this path so the caller can
    /// recut the distributed mesh. Default and per-rank reads stay strict.
    NativeOwnedMeshData ReadNativeMeshArchiveOwned(
        const MPIInfo &mpi, Serializer::SerializerBaseSSP serializer, const std::string &name,
        Serializer::ArrayGlobalOffset partition = Serializer::ArrayGlobalOffset_Unknown,
        bool *repartitionOnRankChange = nullptr);
    /// Collective owned-row checkpoint, including every published family,
    /// named definition, periodic companion and persistent identity. The source
    /// remains read-protected. Finish asynchronous producers before calling;
    /// every rank uses the same serializer mode, name and call sequence. POD
    /// values use the existing Runtime homogeneous-ABI codec, not a portable
    /// cross-platform encoding. External solver fields are saved separately.
    void WriteNativeMeshArchive(const UnstructuredMeshState &source, const MPIInfo &mpi,
                                Serializer::SerializerBaseSSP serializer, const std::string &name);

    /// Write an already captured owned mesh on the writer communicator.
    void WriteNativeMeshArchive(const NativeOwnedMeshData &owned, const MPIInfo &mpi,
                                Serializer::SerializerBaseSSP serializer, const std::string &name);

    /// Read directly into native owned arrays and rebuild sparse ghost closure.
    /// Unknown restores saved rank partitions; EvenSplit reads each entity
    /// family's contiguous even partition, including with a different MPI size.
    /// Per-rank JSON supports matching partitions only. Arbitrary overlapping or
    /// permuted read windows are rejected: topology globals require exhaustive,
    /// rank-ordered ownership. Use a subsequent native transition to repartition.
    /// All ranks participate, including empty ones. No legacy mesh is created.
    /// Metadata v2 preserves the full declared GhostSpec; v1 selects the default.
    /// Positive ghostLayers explicitly overrides standard Cell2Cell prefixes
    /// while preserving other saved custom paths. It must match on all ranks.
    std::shared_ptr<const UnstructuredMeshState> ReadNativeMeshArchive(
        const MPIInfo &mpi, Serializer::SerializerBaseSSP serializer, const std::string &name,
        Serializer::ArrayGlobalOffset partition = Serializer::ArrayGlobalOffset_Unknown, int ghostLayers = 1);
}
