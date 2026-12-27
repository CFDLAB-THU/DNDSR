#include "NativeArchiveRows.hpp"
#include "Geom/Unstructured/UnstructuredMeshHelpers.hpp"
#include "Geom/Unstructured/PrimaryMeshes.hpp"
#include "Geom/Unstructured/OwnedPartition.hpp"
#include "Geom/Setup/OwnedSpaces.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "Geom/Setup/PreparationBatch.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"

namespace DNDS::Geom
{
    namespace
    {
        struct FileMember : Setup::MeshMember
        {
            MeshArchiveInput &input;
            explicit FileMember(MeshArchiveInput &in) : MeshMember(in.mpi), input(in) {}
            DNDS_LOCAL_OPERATOR std::string Describe() const
            {
                const auto &[group, factory, inputPath, repartition, partOpts, ghostLayers, requireVolume, adaptivePartition] = input;
                std::string signature;
                const Serializer::HDF5Compression compression{factory.hdfDeflateLevel, factory.hdfBitshuffleLZ4, factory.hdfCompression, factory.hdfCompressionLevel};
                DNDS_check_throw_info(ghostLayers >= 1 && (factory.type == "JSON" || factory.type == "H5") &&
                                          compression.Valid() && factory.hdfChunkSize >= 0 &&
                                          (!compression.Enabled() || (factory.type == "H5" && factory.hdfChunkSize > 0)) &&
                                          factory.jsonBinaryDeflateLevel >= 0 && factory.jsonBinaryDeflateLevel <= 9,
                                      "native archive serializer configuration invalid");
                signature = nlohmann::json{{"path", inputPath}, {"type", factory.type}, {"filter", compression.filter}, {"level", compression.level}, {"chunk", factory.hdfChunkSize}, {"collectiveData", factory.hdfCollOnData}, {"collectiveMeta", factory.hdfCollOnMeta}, {"jsonDeflate", factory.jsonBinaryDeflateLevel}, {"codec", factory.jsonUseCodecOnUInt8}, {"repartition", repartition}, {"ghostLayers", ghostLayers}, {"requireVolume", requireVolume}, {"adaptivePartition", adaptivePartition}, {"partitionType", partOpts.metisType}, {"ufactor", partOpts.metisUfactor}, {"seed", partOpts.metisSeed}, {"weight", partOpts.edgeWeightMethod}, {"cuts", partOpts.metisNcuts}}.dump();
                DNDS_check_throw_info(signature.size() <= size_t(INT_MAX), "native archive configuration too large");
                return signature;
            }

            NativeArchiveRows Read()
            {
                auto &[group, factory, inputPath, repartition, partOpts, ghostLayers, requireVolume, adaptivePartition] = input;
                Serializer::SerializerBaseSSP serializer;
                std::string path;
                FieldTransferDetail::LocalStage(mpi, [&]
                                                {
            path = std::get<0>(input.factory.ModifyFilePath(input.inputPath, mpi, "part_%d", true));
            std::ifstream probe(path, std::ios::binary);
            DNDS_check_throw_info(probe.good(), "native archive input file is not readable"); });
                // HDF5 serializer construction duplicates a communicator.
                serializer = factory.BuildSerializer(mpi);
                struct CloseArchive
                {
                    Serializer::SerializerBaseSSP serializer;
                    bool opened = false, json = false;
                    ~CloseArchive()
                    {
                        if (opened || json)
                            try
                            {
                                serializer->CloseFile();
                            }
                            catch (...)
                            {
                                MPI::AbortIfSolverFailure("native mesh derivation failed");
                            }
                    }
                } close{serializer, false, factory.type == "JSON"};
                // JSON opens/parses one independent file per rank. Agree on parse
                // success before any rank enters the schema collectives: otherwise a
                // rank-local malformed file can strand peers in schema Bcast while a
                // coordinated caller proceeds to its failure/cleanup agreement.
                // HDF5 OpenFile may itself be collective and must not be wrapped in a
                // recoverable local-stage guard. Solver catches still terminate.
                if (factory.type == "JSON")
                    FieldTransferDetail::LocalStage(mpi, [&]
                                                    { serializer->OpenFile(path, true); });
                else
                    serializer->OpenFile(path, true);
                close.opened = true;
                if (requireVolume && !serializer->IsPerRank())
                    DNDS_check_throw_info(!serializer->ListCurrentPath().count("wall"), "bare wall archive is not a solver volume");
                const auto partition = repartition && !serializer->IsPerRank() ? Serializer::ArrayGlobalOffset_EvenSplit : Serializer::ArrayGlobalOffset_Unknown;
                auto rows = ReadCompatibleArchiveRows(mpi, serializer, "meshPart", partition, adaptivePartition ? OptionalRef(repartition) : OptionalRef<bool>{});
                serializer->CloseFile();
                close.opened = close.json = false;
                return rows;
            }
        };

        /// A full archive already carries inverse incidence. A primary or
        /// legacy archive supplies only the cones. Its builder prepares its
        /// identity, so we only reduce ID maxima here for the full archives.
        DNDS_LOCAL_OPERATOR MeshIdentityInput FullIdentity(NativeArchiveRows &rows)
        {
            MeshIdentityInput identity{rows.mpi, std::move(rows.owned.identity), {}};
            for (const auto &[kind, ids] : rows.owned.ids)
            {
                auto values = ids.Read();
                index maximum = -1;
                for (size_t row = 0; row < ids.RowCount(); ++row)
                {
                    const auto value = values.View()(row, 0);
                    DNDS_check_throw_info(value >= 0 && value < INT64_MAX, "native archive persistent ID is invalid or exhausted");
                    maximum = std::max(maximum, value);
                }
                identity.maxima.emplace(kind, maximum);
            }
            return identity;
        }

        DNDS_LOCAL_OPERATOR PrimaryMeshInput Cones(NativeArchiveRows &rows)
        {
            auto &owned = rows.owned;
            const auto &cellNodes = owned.relations[size_t(MeshRelation::CellNodes)];
            const auto &boundaryNodes = owned.relations[size_t(MeshRelation::BoundaryNodes)];
            const auto relationCount = std::count_if(owned.relations.begin(), owned.relations.end(),
                                                     [](const auto &relation)
                                                     { return relation.has_value(); });
            DNDS_check_throw_info(owned.spaces.size() == 3 && relationCount == 2 && cellNodes && boundaryNodes &&
                                      owned.namedRelations.empty() && owned.coords && owned.cellInfo && owned.bndInfo,
                                  "native primary archive must contain only cell and boundary node cones and their companions");
            NativeMeshInput input{rows.mpi, owned.dimension, owned.spaces.at(EntityKind::Cell),
                                  owned.spaces.at(EntityKind::Node), owned.spaces.at(EntityKind::Bnd),
                                  *cellNodes, *boundaryNodes, *owned.coords, *owned.cellInfo,
                                  *owned.bndInfo, std::move(owned.ids)};
            input.identity = std::move(owned.identity);
            input.provenance = std::move(owned.provenance);
            input.periodic = owned.periodic;
            input.periodicInfo = owned.periodicInfo;
            input.cellNodesPbi = std::move(owned.cellNodesPbi);
            input.boundaryNodesPbi = std::move(owned.bndNodesPbi);
            return {std::move(input), {1, true}};
        }
    }

    std::vector<std::optional<NativeOwnedMeshData>> RestoreNativeArchiveRows(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        std::vector<std::optional<NativeArchiveRows>> inputs)
    {
        std::vector<std::optional<OwnedSpaces::Inventory>> counts;
        std::vector<std::optional<PrimaryMeshInput>> primary;
        std::vector<std::optional<MeshIdentityInput>> identities;
        std::vector<std::optional<NativeOwnedMeshData>> results;
        std::array<int, 2> kinds{};
        MPI::LocalStage(control, [&]
                        {
            counts.resize(inputs.size());
            results.resize(inputs.size());
            for (size_t i = 0; i < inputs.size(); ++i)
                if (const auto &in = inputs[i])
                {
                    auto &inventory = counts[i].emplace(OwnedSpaces::Inventory{in->mpi, {}});
                    for (const auto &[kind, ids] : in->owned.ids)
                        inventory.rows.emplace(kind, CheckedSize::Cast<index>(ids.RowCount()));
                    kinds[in->owned.relations[size_t(MeshRelation::BoundaryCells)] ? 1 : 0] = 1;
                } });
        MPI::AllreduceInPlace<MPI::Reduction::Max>(kinds, control.comm);
        if (!kinds[0] && !kinds[1])
            return results;
        auto spaces = OwnedSpaces::BuildFamilies(control, counts);
        MPI::LocalStage(control, [&]
                        {
            if (kinds[0]) primary.resize(inputs.size());
            if (kinds[1]) identities.resize(inputs.size());
            for (size_t i = 0; i < inputs.size(); ++i)
                if (auto &in = inputs[i])
                {
                    auto &owned = in->owned;
                    owned.spaces = std::move(spaces[i]);
                    for (const auto &[kind, total] : in->totals)
                        DNDS_check_throw_info(owned.spaces.at(kind).NumGlobal() == total, "native archive family global row count mismatch");
                    if (owned.relations[size_t(MeshRelation::BoundaryCells)])
                        identities[i].emplace(FullIdentity(*in));
                    else
                        primary[i].emplace(Cones(*in));
                } });
        if (kinds[0])
            results = BuildPrimaryMeshes(control, context, std::move(primary));
        std::vector<MeshIdentity> namespaces;
        if (kinds[1])
            namespaces = PrepareMeshIdentities(control, std::move(identities));
        MPI::LocalStage(control, [&]
                        {
            for (size_t i = 0; i < inputs.size(); ++i)
                if (auto &in = inputs[i])
                {
                    if (auto &out = results[i])
                    {
                        out->nodeWallDist = std::move(in->owned.nodeWallDist);
                        out->requirements.wallDistance = out->nodeWallDist.has_value();
                    }
                    else
                    {
                        in->owned.identity = std::move(namespaces.at(i));
                        results[i].emplace(std::move(in->owned));
                    }
                } });
        return results;
    }

    NativeOwnedMeshData RestoreNativeArchive(NativeArchiveRows input)
    {
        const auto mpi = input.mpi;
        std::vector<std::optional<NativeArchiveRows>> rows;
        MPI::LocalStage(mpi, [&]
                        { rows.emplace_back(std::move(input)); });
        auto results = RestoreNativeArchiveRows(mpi, {}, std::move(rows));
        return std::move(results.front().value());
    }

    std::vector<std::optional<NativeOwnedMeshData>> ReadMeshArchivesOwned(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        std::vector<std::optional<MeshArchiveInput>> inputs)
    {
        Setup::MeshGroup<FileMember> batch(control, context, inputs);
        std::vector<std::optional<NativeArchiveRows>> rows;
        MPI::LocalStage(control, [&]
                        { rows.resize(inputs.size()); });
        Setup::PrepareGroups(control, batch.members, [&](FileMember &member)
                             { rows[member.slot].emplace(member.Read()); }, "another group rejected the mesh archive");
        auto result = RestoreNativeArchiveRows(control, context, std::move(rows));
        std::vector<std::optional<OwnedPartitionInput>> cuts;
        int recut = 0;
        MPI::LocalStage(control, [&]
                        {
            cuts.resize(inputs.size());
            for (const FileMember &member : batch.members)
                if (member.input.repartition)
                {
                    const auto &p = member.input.partition;
                    NativePartitionOptions options{p.metisType, p.metisUfactor, p.metisSeed, p.edgeWeightMethod,
                                                    p.metisNcuts, member.input.ghostLayers};
                    cuts[member.slot].emplace(OwnedPartitionInput{*result[member.slot], member.mpi, options});
                    recut = 1;
                } });
        if (MPI::AllreduceValue<MPI::Reduction::Max>(recut, control.comm))
        {
            auto moved = PartitionNativeMeshesOwned(control, context, cuts);
            MPI::LocalStage(control, [&]
                            {
                for (const FileMember &member : batch.members)
                    if (auto &entry = moved[member.slot])
                        result[member.slot] = std::move(entry->owned); });
        }
        return result;
    }
}
