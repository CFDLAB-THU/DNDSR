#pragma once

#include "Cauchy/IO/CheckpointLoadMode.hpp"
#include "Geom/Unstructured/UnstructuredMeshFwd.hpp"
#include "DNDS/Runtime/Array/Array.hpp"
#include "DNDS/Serializer/SerializerBase.hpp"
#include <nlohmann/json.hpp>

namespace DNDS::Geom
{
    struct NativeOwnedMeshData;
}

namespace DNDS::Cauchy
{
    class Domain;
    class EquationSystem;
    class FiniteVolume;
    class DomainGeometryArchive;
}

/// Archive metadata helpers. Owned-cell envelopes validate restart identity;
/// scientific field payloads are transferred by StateArchive without flattening.
namespace DNDS::Cauchy::CheckpointMetadata
{
    using Json = nlohmann::ordered_json;
    struct MeshEnvelope
    {
        Runtime::Array<index> topology;
        Runtime::Array<real> coordinates;
        Runtime::Array<real> periodicTransforms;
        std::array<uint64_t, 2> localHashes{};
        std::array<index, 3> globalCounts{};
        std::shared_ptr<const DomainGeometryArchive> archive;
        std::string algorithm = "cell-id-fnv1a64-mix-v1";
        std::optional<Runtime::Array<index>> pressureComponents, activity;
        std::optional<Runtime::Array<index>> leafIds, leafActivity;
    };

    /// Normalize inactive historical fields only; retain physical distinctions.
    nlohmann::json CompatibleEquationMetadata(Json value);
    /// Invariants needed to interpret stored conservative fields, independent
    /// of the selected closure/transport controls of a fresh solve.
    nlohmann::json EquationStateIdentity(Json value);
    bool ConfigurationSelected(const Json &saved, const Json &current, bool exactInternal = false);
    /// Agree a common file path before any rank opens a collective reader.
    void AgreePath(const MPIInfo &mpi, const std::string &path);
    void AgreeLoadMode(const MPIInfo &mpi, CheckpointLoadMode mode);
    nlohmann::json CompatibleConfig(Json config, CheckpointLoadMode mode = CheckpointLoadMode::Resume);
    Json EquationMetadata(const EquationSystem &equation);
    Json FrameMetadata(const FiniteVolume &fv, real time);
    bool CompatibleFrame(const Json &metadata, const FiniteVolume &fv, real time, bool meansOnly);
    index StoredRows(const Serializer::SerializerBaseSSP &serializer, const std::string &name);
    std::optional<Runtime::Array<index>> OversetActivity(const FiniteVolume &fv, bool fullLeaves = false);
    Runtime::Array<index> CellIds(const Domain &domain, bool fullLeaves = false);
    MeshEnvelope DescribeMesh(const Domain &domain, bool legacyRows = false);
    Json MeshHashes(const MeshEnvelope &envelope, const std::array<uint64_t, 2> &hashes);
    Json GlobalMeshHashes(const MeshEnvelope &envelope, const MPIInfo &mpi);
    bool SameRows(const Runtime::Array<real> &left, const Runtime::Array<real> &right);
    std::string RowDifference(const Runtime::Array<real> &left, const Runtime::Array<real> &right,
                              const Runtime::Array<index> &ids);
    std::string TopologyDifference(const Runtime::Array<index> &left, const Runtime::Array<index> &right,
                                   const Runtime::Array<index> &ids, bool legacyFaceImage);
}
