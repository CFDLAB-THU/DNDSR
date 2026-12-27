/** @file Mesh_Helpers.hpp
 *  @brief Unified mesh helpers: read, prepare, build boundary, serialize.
 *
 *  Thin wrappers that compose the canonical mesh assembly pipeline from
 *  lower-level UnstructuredMesh / UnstructuredMeshSerialRW methods.
 *  Mirror the Python helpers in DNDSR.Geom.utils.
 *
 *  See docs/dev/mesh_helpers_design.md for the design document.
 */
#pragma once

#include "DNDS/MPI/Failure.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "Geom/Unstructured/NativeMeshPreparation.hpp"
#include "Geom/IO/NativeMeshCGNS.hpp"
#include "Geom/IO/NativeMeshOpenFOAM.hpp"
#include "Geom/Refinement/NativeMeshRefinement.hpp"
#include "Geom/IO/NativeMeshArchive.hpp"
#include "Geom/Connectivity/NativeMeshTopology.hpp"
#include "Geom/Transition/NativeMeshAssembler.hpp"
#include "Geom/Compat/NativeMeshLegacyArchive.hpp"
#include "Geom/Transition/FieldTransfer.hpp"
#include "DNDS/Serializer/SerializerFactory.hpp"
#include "DNDS/Diagnostics/SetupProgress.hpp"

#include <functional>
#include <fstream>
#include <string>

namespace DNDS::Geom
{

    /// Options for the face-complete solver preparation stage.
    struct PrepareMeshOptions
    {
        int reorderCells = 0;       ///< 0 = natural, 1 = reorder
        int reorderParts = 1;       ///< nParts for ReorderLocalCells
        bool buildSerialOut = true; ///< build serial output arrays
        int reorderPartsInner = 1;  ///< nested local partitioning
        int ghostLayers = 1;        ///< explicit final cell-ring depth
        bool buildEdges = false;    ///< additionally construct 3D edges
        Diagnostics::SetupProgress progress;
        bool coreFirst = false; ///< Keep the complete owned node-star core in one physical run.
    };

    struct MeshDerivationInput
    {
        MPIInfo mpi;
        NativeOwnedMeshData owned;
        PartitionOptions partition;
        int elevation = 0, bisect = 0;
    };

    /// Partition before order derivation. Elevation retains the parent cell
    /// identity and existing O2 input. Bisection uses rank-prefix child IDs.
    /// Distributed archives already contain the requested derived cells.
    std::vector<std::optional<NativeOwnedMeshData>> DeriveAndPartitionNativeMeshesOwned(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        std::vector<std::optional<MeshDerivationInput>> inputs);

    NativeOwnedMeshData DeriveAndPartitionNativeMeshOwned(
        NativeOwnedMeshData owned, const MPIInfo &mpi,
        const PartitionOptions &partOpts, int elevation, int bisect);

    struct SolverMeshInput
    {
        MPIInfo mpi;
        NativeOwnedMeshData owned;
        PrepareMeshOptions options;
    };

    /// One owned-only pipeline over the common control communicator. Inputs
    /// are aligned by mesh slot. Nonmembers have an empty input and receive
    /// a null state. Each present slot keeps its own ghost and worker policy.
    std::vector<std::shared_ptr<const UnstructuredMeshState>> PrepareNativeMeshesForSolverOwned(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        std::vector<std::optional<SolverMeshInput>> inputs);

    std::shared_ptr<const UnstructuredMeshState> PrepareNativeMeshForSolverOwned(
        NativeOwnedMeshData owned, const MPIInfo &mpi, const PrepareMeshOptions &opts);

    /// Read and partition without publishing an intermediate primary state.
    inline NativeOwnedMeshData ReadAndDeriveNativeMeshFromCGNSOwned(
        const MPIInfo &mpi, int dimension, const std::string &meshFile,
        const PartitionOptions &partOpts, const t_FBCName_2_ID &nameMapper,
        std::optional<NativePeriodicImportOptions> periodic = {},
        int elevation = 0, int bisect = 0, int readerRank = 0,
        MeshAuditOptions audit = {}, std::shared_ptr<Runtime::CommunicationContext> communication = {},
        Diagnostics::SetupProgress progress = {});
    inline NativeOwnedMeshData ReadAndDeriveNativeMeshFromOpenFOAMOwned(
        const MPIInfo &mpi, const std::string &meshFile, const PartitionOptions &partOpts,
        const std::map<std::string, std::string> &nameMapping,
        const t_FBCName_2_ID &nameMapper, std::optional<NativePeriodicImportOptions> periodic = {},
        int elevation = 0, int bisect = 0, int readerRank = 0,
        MeshAuditOptions audit = {}, std::shared_ptr<Runtime::CommunicationContext> communication = {});

    inline std::shared_ptr<const UnstructuredMeshState> DeriveAndPartitionNativeMesh(
        NativeOwnedMeshData owned, const MPIInfo &mpi,
        const PartitionOptions &partOpts, int elevation, int bisect, bool deferNewFacesUntilPreparation = false)
    {
        owned = DeriveAndPartitionNativeMeshOwned(std::move(owned), mpi, partOpts, elevation, bisect);
        if (!elevation && !bisect && !deferNewFacesUntilPreparation)
            owned = NativeMeshTopology::Build(std::move(owned), mpi);
        GhostSpec recipe;
        owned.LocalStage(mpi, [&]
                         { recipe = DefaultNativeMeshGhostSpec(owned, 1, true); });
        return NativeMeshAssembler::Build(mpi, std::move(owned), recipe);
    }

    /// Completed-state compatibility entry; construction after capture is owned
    /// through partition/refinement and invokes the assembler only at return.
    inline std::shared_ptr<const UnstructuredMeshState> DeriveAndPartitionNativeMesh(
        std::shared_ptr<const UnstructuredMeshState> state, const MPIInfo &mpi,
        const PartitionOptions &partOpts, int elevation, int bisect, bool deferNewFacesUntilPreparation = false)
    {
        return DeriveAndPartitionNativeMesh(NativeMeshAssembler::CaptureOwned(*state, mpi), mpi,
                                            partOpts, elevation, bisect, deferNewFacesUntilPreparation);
    }

    inline ssp<UnstructuredMesh> ReadNativeMeshFromCGNS(
        const MPIInfo &mpi, int dimension, const std::string &meshFile,
        const PartitionOptions &partOpts, const t_FBCName_2_ID &nameMapper,
        std::optional<NativePeriodicImportOptions> periodic = {},
        int elevation = 0, int bisect = 0, int readerRank = 0, bool deferNewFacesUntilPreparation = false,
        MeshAuditOptions audit = {})
    {
        // Source setup historically partitions the reader's serial graph with
        // METIS for both KWAY and RB. An even split selects ParMETIS instead
        // and changes the partition despite identical user options.
        const auto distribution = NativeSerialDistribution::ReaderOwned;
        auto owned = ReadNativeCGNSOwned(mpi, meshFile, dimension, nameMapper, readerRank, {1, true, audit}, periodic, distribution);
        return UnstructuredMesh::FromNative(mpi, DeriveAndPartitionNativeMesh(std::move(owned), mpi, partOpts, elevation, bisect,
                                                                              deferNewFacesUntilPreparation));
    }

    inline NativeOwnedMeshData ReadAndDeriveNativeMeshFromCGNSOwned(
        const MPIInfo &mpi, int dimension, const std::string &meshFile,
        const PartitionOptions &partOpts, const t_FBCName_2_ID &nameMapper,
        std::optional<NativePeriodicImportOptions> periodic, int elevation, int bisect,
        int readerRank, MeshAuditOptions audit, std::shared_ptr<Runtime::CommunicationContext> communication,
        Diagnostics::SetupProgress progress)
    {
        if (periodic)
            periodic->progress = progress;
        NativeOwnedMeshData owned;
        {
            auto stage = progress.Stage("mesh/read");
            owned = ReadNativeCGNSOwned(mpi, meshFile, dimension, nameMapper, readerRank,
                                        {1, true, audit, std::move(communication)}, periodic, NativeSerialDistribution::ReaderOwned);
        }
        {
            auto stage = progress.Stage("mesh/partition");
            owned = DeriveAndPartitionNativeMeshOwned(std::move(owned), mpi, partOpts, elevation, bisect);
        }
        return owned;
    }

    inline NativeOwnedMeshData ReadAndDeriveNativeMeshFromOpenFOAMOwned(
        const MPIInfo &mpi, const std::string &meshFile, const PartitionOptions &partOpts,
        const std::map<std::string, std::string> &nameMapping,
        const t_FBCName_2_ID &nameMapper, std::optional<NativePeriodicImportOptions> periodic,
        int elevation, int bisect, int readerRank, MeshAuditOptions audit, std::shared_ptr<Runtime::CommunicationContext> communication)
    {
        auto owned = ReadNativeOpenFOAMOwned(mpi, meshFile, nameMapping, nameMapper, readerRank,
                                             {1, true, audit, std::move(communication)}, periodic, NativeSerialDistribution::ReaderOwned);
        return DeriveAndPartitionNativeMeshOwned(std::move(owned), mpi, partOpts, elevation, bisect);
    }

    inline ssp<UnstructuredMesh> ReadNativeMeshFromOpenFOAM(
        const MPIInfo &mpi, const std::string &meshFile, const PartitionOptions &partOpts,
        const std::map<std::string, std::string> &nameMapping,
        const t_FBCName_2_ID &nameMapper, std::optional<NativePeriodicImportOptions> periodic = {},
        int elevation = 0, int bisect = 0, int readerRank = 0, bool deferNewFacesUntilPreparation = false,
        MeshAuditOptions audit = {})
    {
        const auto distribution = NativeSerialDistribution::ReaderOwned;
        auto owned = ReadNativeOpenFOAMOwned(mpi, meshFile, nameMapping, nameMapper, readerRank, {1, true, audit}, periodic, distribution);
        return UnstructuredMesh::FromNative(mpi, DeriveAndPartitionNativeMesh(std::move(owned), mpi, partOpts, elevation, bisect,
                                                                              deferNewFacesUntilPreparation));
    }

    struct MeshArchiveInput
    {
        MPIInfo mpi;
        Serializer::SerializerFactory factory;
        std::string inputPath;
        bool repartition = false;
        PartitionOptions partition{};
        int ghostLayers = 1;
        bool requireVolume = false, adaptivePartition = false;
    };

    /// File access stays on the writer groups. Build primary incidence,
    /// graph support and requested placement across all restored slots.
    std::vector<std::optional<NativeOwnedMeshData>> ReadMeshArchivesOwned(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        std::vector<std::optional<MeshArchiveInput>> inputs);

    /// Existing standalone readers use the same phases with one slot.
    inline NativeOwnedMeshData ReadNativeMeshFromArchiveOwned(
        const MPIInfo &mpi, Serializer::SerializerFactory factory, const std::string &inputPath,
        bool repartition = false, const PartitionOptions &partOpts = {}, int ghostLayers = 1, bool requireVolume = false, bool adaptivePartition = false)
    {
        std::vector<std::optional<MeshArchiveInput>> inputs;
        MPI::LocalStage(mpi, [&]
                        { inputs.emplace_back(MeshArchiveInput{mpi, std::move(factory), inputPath, repartition, partOpts, ghostLayers, requireVolume, adaptivePartition}); });
        auto result = ReadMeshArchivesOwned(mpi, {}, std::move(inputs));
        return std::move(result.front().value());
    }

    /// Open and publish the archive, including its requested ghost closure.
    inline ssp<UnstructuredMesh> ReadNativeMeshFromArchive(
        const MPIInfo &mpi, Serializer::SerializerFactory factory, const std::string &inputPath,
        bool repartition = false, const PartitionOptions &partOpts = {}, int ghostLayers = 1)
    {
        auto owned = ReadNativeMeshFromArchiveOwned(mpi, std::move(factory), inputPath, repartition, partOpts, ghostLayers);
        if (repartition && owned.dimension > 1 && !owned.requirements.faces)
        {
            owned = NativeMeshTopology::Build(std::move(owned), mpi);
            FieldTransferDetail::LocalStage(mpi, [&]
                                            { owned.ghostSpec = ExtendNativeMeshGhostSpecForTopology(owned, true, false, ghostLayers); });
        }
        return UnstructuredMesh::FromNative(mpi, AssembleNativeMesh(mpi, std::move(owned), ghostLayers));
    }

    // -----------------------------------------------------------------------
    // BuildGhostPrimary: explicit completed primary operation
    // -----------------------------------------------------------------------

    /** @brief Finalize primary closure for an already readable native mesh.
     *
     *  Compatibility entry for callers requesting an immediate read state.
     *  Owned construction pipelines call the assembler only at their end.
     *
     *  @param nGhostLayers  Number of cell2cell hops for ghost cells (default 1).
     */
    inline void BuildGhostPrimary(UnstructuredMesh &mesh, int nGhostLayers = 1)
    {
        mesh.PrepareNativeTopology(false, false, nGhostLayers);
    }

    // -----------------------------------------------------------------------
    // ReadMeshFromCGNS
    // -----------------------------------------------------------------------

    /** @brief Read a CGNS mesh, partition, and optionally elevate/bisect.
     *
     *  After this call the mesh is distributed with ghost cells and local
     *  indices, but NOT solver-ready (no faces, no ghost N2CB).
     *
     *  @param mesh         Fresh UnstructuredMesh (constructed with mpi, dim).
     *  @param reader       UnstructuredMeshSerialRW bound to @p mesh.
     *  @param meshFile     Path to the CGNS file.
     *  @param partOpts     Metis partition options.
     *  @param periodicTol  Tolerance for periodic boundary deduplication.
     *  @param elevation    0 = none, 1 = O1->O2.
     *  @param bisect       Number of bisection passes (0..4).
     *  @param nameMapper   Optional callback mapping BC names to IDs
     *                      (for the CGNS reader).  If nullptr, the reader's
     *                      default AutoAppendName2ID is used.
     */
    inline void ReadMeshFromCGNS(
        ssp<UnstructuredMesh> &mesh,
        ssp<UnstructuredMeshSerialRW> &reader,
        const std::string &meshFile,
        const PartitionOptions &partOpts = {},
        real periodicTol = 1e-9,
        int elevation = 0,
        int bisect = 0,
        std::function<t_index(const std::string &)> nameMapper = nullptr)
    {
        const auto mpi = mesh->getMPI();
        const int dimension = mesh->getDim();
        int readerRank = 0;
        FieldTransferDetail::LocalStage(mpi, [&]
                                        {
            DNDS_check_throw_info(reader && reader->mesh.get() == mesh.get(), "native CGNS helper requires the bound reader");
            readerRank = reader->mRank; });
        NativePeriodicImportOptions periodic{mesh->PeriodicMetadata(), periodicTol};
        AutoAppendName2ID generatedNames;
        const t_FBCName_2_ID names = nameMapper ? nameMapper : t_FBCName_2_ID([&](const std::string &name)
                                                                              { return generatedNames(name); });
        auto prepared = ReadNativeMeshFromCGNS(mpi, dimension, meshFile, partOpts, names,
                                               periodic, elevation, bisect, readerRank, true);
        mesh = std::move(prepared);
        reader = make_ssp<UnstructuredMeshSerialRW>(mesh, readerRank);
    }

    // -----------------------------------------------------------------------
    // ReadMeshFromH5
    // -----------------------------------------------------------------------

    /** @brief Read a mesh from DNDSR H5 with even-split + ParMetis repartition.
     *
     *  Works with any number of MPI ranks regardless of how the file was written.
     */
    inline void ReadMeshFromH5(
        UnstructuredMesh &mesh,
        Serializer::SerializerFactory factory,
        const std::string &h5Path,
        const PartitionOptions &partOpts = {})
    {
        auto result = ReadNativeMeshFromArchive(mesh.getMPI(), std::move(factory), h5Path, true, partOpts);
        mesh.ReplaceNativeForSetup(result->CurrentNativeState());
    }

    /** @brief Read a pre-partitioned mesh from H5 (exact np match required).
     *
     *  Uses ReadSerialize (no repartitioning).  The file must have been written
     *  with the same number of MPI ranks.
     */
    inline void ReadMeshFromH5Parallel(
        UnstructuredMesh &mesh,
        Serializer::SerializerFactory factory,
        const std::string &h5Path)
    {
        auto result = ReadNativeMeshFromArchive(mesh.getMPI(), std::move(factory), h5Path, false);
        mesh.ReplaceNativeForSetup(result->CurrentNativeState());
    }

    // -----------------------------------------------------------------------
    // PrepareMesh
    // -----------------------------------------------------------------------

    /** @brief Prepare a distributed mesh for solver use.
     *
     *  Steps: cell reorder, face interpolation, ghost N2CB, optional serial output.
     *  Does NOT include: elevation smoothing, wall distance, coord transforms,
     *  periodic nodes, VTK connectivity, boundary mesh.
     *  Those remain solver / caller responsibility.
     *
     *  @param mesh     Distributed mesh (output of ReadMeshFromCGNS / ReadMeshFromH5).
     *  @param reader   The reader bound to @p mesh.
     *  @param opts     Options controlling reordering and serial output.
     */
    inline void PrepareMesh(
        UnstructuredMesh &mesh,
        UnstructuredMeshSerialRW &reader,
        const PrepareMeshOptions &opts = {})
    {
        const auto mpi = mesh.getMPI();
        const auto communication = mesh.PreparationCommunication();
        const bool checks = !communication || communication->ChecksCollectivePreflight();
        Runtime::CommunicationDetail::AgreePolicy(mpi.comm, checks);
        FieldTransferDetail::LocalStage(mpi, communication, [&]
                                        { DNDS_check_throw_info(mesh.HasNativeState() && reader.mesh.get() == &mesh &&
                                                                    (opts.reorderCells == 0 || opts.reorderCells == 1),
                                                                "native preparation requires the bound output adapter and supported reorder option"); });
        mesh.CheckCollectiveMutationAvailable(checks);
        auto prepared = PrepareNativeMeshForSolverOwned(
            NativeMeshAssembler::CaptureOwned(*mesh.CurrentNativeState(), mpi), mpi, opts);
        mesh.ReplaceNativeForSetup(std::move(prepared));
        if (opts.buildSerialOut)
            reader.BuildSerialOut();
    }

    // -----------------------------------------------------------------------
    // BuildBndMesh
    // -----------------------------------------------------------------------

    /** @brief Extract the boundary surface mesh from a solver-ready volume mesh.
     *
     *  @param mesh       The volume mesh (must have faces built).
     *  @param meshBnd    Output boundary mesh (constructed with dim-1).
     *  @param readerBnd  Reader bound to @p meshBnd.
     *  @param buildSerialOut  Whether to build serial output for the bnd mesh.
     */
    inline void BuildBndMesh(
        UnstructuredMesh &mesh,
        UnstructuredMesh &meshBnd,
        UnstructuredMeshSerialRW &readerBnd,
        bool buildSerialOut = true)
    {
        FieldTransferDetail::LocalStage(mesh.getMPI(), [&]
                                        { DNDS_check_throw_info(mesh.HasNativeState() && readerBnd.mesh.get() == &meshBnd,
                                                                "native boundary helper requires native input and bound output adapter"); });
        int expected = buildSerialOut;
        MPI_Bcast(&expected, 1, MPI_INT, 0, mesh.getMPI().comm);
        FieldTransferDetail::LocalStage(mesh.getMPI(), [&]
                                        { DNDS_check_throw_info(expected == int(buildSerialOut), "native boundary output options differ across ranks"); });
        mesh.ConstructBndMesh(meshBnd);
        if (buildSerialOut)
            readerBnd.BuildSerialOut();
    }

    // -----------------------------------------------------------------------
    // SerializeMesh
    // -----------------------------------------------------------------------

    /** @brief Write primary mesh data for matching or redistributed restart.
     *
     *  Rejects nonnative input collectively before creating files or directories.
     *  Store node cones and their companions. Derived topology is rebuilt from
     *  the cones when loading. Redistribution uses the collective H5 serializer.
     */
    inline void SerializeMesh(
        UnstructuredMesh &mesh,
        const std::string &outputPath,
        Serializer::SerializerFactory factory = DefaultPartitionedMeshWriter())
    {
        auto &mpi = mesh.getMPI();
        FieldTransferDetail::LocalStage(mpi, [&]
                                        { DNDS_check_throw_info(mesh.HasNativeState(), "native serialization helper requires native mesh input"); });
        auto [pathMod, pathPart] = factory.ModifyFilePath(outputPath, mpi, "part_%d", false);
        Serializer::SerializerBaseSSP serializerP = factory.BuildSerializer(mpi);

        auto owned = NativeMeshAssembler::CaptureOwned(*mesh.CurrentNativeState(), mpi,
                                                       NativeMeshAssembler::CaptureScope::Primary);
        serializerP->OpenFile(pathMod, false);
        WriteNativeMeshArchive(owned, mpi, serializerP, "meshPart");
        serializerP->CloseFile();
    }

    // -----------------------------------------------------------------------
    // MeshH5Path (naming convention)
    // -----------------------------------------------------------------------

    /** @brief Build the conventional H5 filename for a partitioned mesh.
     *
     *  Convention: ``{base}_part_{mpiSize}[_elevated][_bisectN]``
     *  (The caller / SerializerFactory appends the actual extension.)
     */
    inline std::string MeshH5Path(
        const std::string &base, int mpiSize,
        int elevation = 0, int bisect = 0)
    {
        using namespace std::literals;
        std::string name = base + "_part_" + std::to_string(mpiSize);
        if (elevation == 1)
            name += "_elevated";
        if (bisect > 0)
            name += "_bisect" + std::to_string(bisect);
        return name;
    }

} // namespace DNDS::Geom
