#include "BoundaryIngress.hpp"
#include "Geom/Boundary/BoundaryGeometryData.hpp"
#include "Geom/Setup/OwnedSpaces.hpp"
#include "Geom/Unstructured/PrimaryMeshes.hpp"
#include "Geom/Unstructured/OwnedPartition.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "Geom/Transition/NativeMeshTransition.hpp"
#include "Geom/Transition/NativeMeshAssembler.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "Geom/Setup/MeshRecords.hpp"
#include "Geom/Setup/PartitionRows.hpp"
#include "Geom/Setup/PreparationBatch.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "DNDS/Core/Permutation.hpp"
#include "DNDS/Runtime/Communication/CommunicationPolicies.hpp"
#include <numeric>
#include <set>

namespace DNDS::Geom
{
    namespace
    {
        MPIInfo InputMPI(const BoundaryFileInput &input)
        {
            DNDS_check_throw_info(input.context, "boundary input requires a member context");
            return MPIInfo(input.context->Communicator());
        }
        struct WallLane : Setup::MeshMember
        {
            const BoundaryFileInput &input;
            std::shared_ptr<Detail::BoundaryGeometryData> data;
            Detail::NativeWallInput raw;
            std::optional<Detail::WallArchiveInput> archive;
            std::optional<NativeOwnedMeshData> owned;
            std::optional<NativeOwnedMeshTransitionResult> moved;
            ReorderInput reorder;
            Runtime::Array<index> labels;
            std::tuple<std::vector<Setup::PartitionColumn<index>>> payloads;
            std::optional<BoundaryGeometry> wall;
            std::vector<Setup::MeshRecord> outgoing, received;
            std::vector<index> totals;
            real seam = 0;

            explicit WallLane(const BoundaryFileInput &value) : MeshMember(InputMPI(value)), input(value) {}
            DNDS_LOCAL_OPERATOR std::string Describe() const
            {
                return std::string(input.archive ? "archive/" : "cgns/") + Detail::WallDescription(mpi, input.path, input.options);
            }
            DNDS_LOCAL_OPERATOR void Labels()
            {
                if (!moved)
                    return;
                const auto &map = moved->transfers.at(EntityKind::Cell);
                if (map.isLocalOnly)
                {
                    DNDS::ValidatePermutation(map.localOld2New, data->cellLabels.RowCount(), "invalid wall label permutation");
                    labels = Runtime::Array<index>(data->cellLabels.Layout());
                    auto in = data->cellLabels.Read();
                    auto out = labels.Write();
                    for (index i = 0; i < data->cellLabels.RowCount(); ++i)
                        for (index j = 0; j < in.View().RowSize(i); ++j)
                            out.View()(map.localOld2New[size_t(i)], j) = in.View()(i, j);
                }
                else
                    std::get<0>(payloads).push_back({data->cellLabels, labels, map.pushStart, map.pushIndex, moved->incoming.at(EntityKind::Cell), {}});
            }
            DNDS_LOCAL_OPERATOR void FinishLabels()
            {
                if (moved)
                {
                    data->cellLabels = std::move(labels);
                    owned = std::move(moved->owned);
                }
            }
            DNDS_LOCAL_OPERATOR void PrepareValidation()
            {
                totals.assign(data->bodies.size(), 0);
                std::map<index, index> selection;
                for (size_t i = 0; i < data->bodies.size(); ++i)
                    for (auto label : data->bodies[i].selectedLabels)
                    {
                        auto entry = selection.emplace(label, index(i));
                        DNDS_check_throw_info(entry.second || entry.first->second == index(i), "ambiguous archived wall selection");
                    }
                struct Side
                {
                    real lower, upper, seam;
                };
                std::map<index, Side> sides;
                if (data->symmetry)
                {
                    const auto labels = wall->CellLabels().Read();
                    for (index cell = 0; cell < wall->Mesh().NumCell(); ++cell)
                    {
                        tSmallCoords coordinates;
                        wall->Mesh().GetCoordsOnCell(cell, coordinates);
                        Side side{std::numeric_limits<real>::infinity(), -std::numeric_limits<real>::infinity(), 0};
                        for (index node = 0; node < coordinates.cols(); ++node)
                        {
                            const auto d = data->symmetry->Distance(coordinates.col(node));
                            DNDS_check_throw_info(std::isfinite(d), "nonfinite archived wall symmetry distance");
                            side.lower = std::min(side.lower, d);
                            side.upper = std::max(side.upper, d);
                            if (std::abs(d) <= data->symmetry->tolerance)
                                side.seam = std::max(side.seam, std::abs(d));
                        }
                        DNDS_check_throw_info(sides.emplace(labels.View()(cell, 1), side).second, "duplicate archived source primitive identity");
                    }
                }
                for (index row = 0; row < wall->Size(); ++row)
                {
                    const auto record = wall->Primitive(row);
                    index body = -1;
                    for (index start : {record.sectionLabel, record.boundaryLabel})
                        for (index label = start; label >= 0; label = data->labels.at(size_t(label)).parent)
                        {
                            auto it = selection.find(label);
                            if (it == selection.end())
                                continue;
                            DNDS_check_throw_info(body < 0 || body == it->second, "overlapping archived wall selections");
                            body = it->second;
                        }
                    if (body >= 0 && data->symmetry)
                    {
                        DNDS_check_throw_info(record.sourceType != Elem::Quad4, "archived symmetry requires original BAR2 or TRI3 facets");
                        const auto side = sides.at(record.id - record.piece);
                        const real tolerance = data->symmetry->tolerance;
                        DNDS_check_throw_info(!(side.lower < -tolerance && side.upper > tolerance) &&
                                                  (side.lower < -tolerance || side.upper > tolerance),
                                              "archived wall facet crosses or lies on the logical symmetry seam");
                        if (side.upper <= tolerance)
                            body = -1;
                        else
                            seam = std::max(seam, side.seam);
                    }
                    DNDS_check_throw_info(record.bodyId == (body < 0 ? -1 : data->bodies.at(size_t(body)).id), "archive cell selection differs from metadata");
                    if (body >= 0)
                        ++totals[size_t(body)];
                    outgoing.push_back({int(record.id % mpi.size), record.id, 0});
                }
            }
            DNDS_LOCAL_OPERATOR void FinishValidation()
            {
                std::set<index> unique;
                for (const auto &record : received)
                    DNDS_check_throw_info(unique.insert(record.key).second, "duplicate distributed wall primitive ID");
            }
        };
    }

    static BoundaryGeometry ReadOne(MPIInfo mpi, BoundaryFileInput input)
    {
        // Validate on the caller's original communicator even when the
        // supplied context has disabled numerical preflight or is invalid.
        MPI::LocalStage(mpi, [&]
                        {
            if (input.context)
            {
                int order = MPI_UNEQUAL;
                DNDS_check_throw_info(MPI_Comm_compare(mpi.comm, input.context->Communicator(), &order) == MPI_SUCCESS &&
                                      (order == MPI_IDENT || order == MPI_CONGRUENT), "wall communicator membership or order differs");
            } });
        std::vector<Runtime::CommunicationPolicies::Setting> request(1);
        request[0] = {input.context, true, input.context ? MPI_COMM_NULL : mpi.comm};
        auto context = Runtime::CommunicationPolicies::Prepare(mpi, request).front();
        input.context = context;
        auto result = ReadBoundaryFiles(context, {std::move(input)});
        return std::move(result.front().value());
    }

    BoundaryGeometry ReadBoundaryCGNS(MPIInfo mpi, const std::string &path, BoundaryCGNSOptions options,
                                      std::shared_ptr<Runtime::CommunicationContext> communication)
    {
        return ReadOne(mpi, {std::move(communication), path, std::move(options), false});
    }

    BoundaryGeometry ReadBoundaryArchive(MPIInfo mpi, const std::string &path, BoundaryCGNSOptions options,
                                         std::shared_ptr<Runtime::CommunicationContext> communication)
    {
        return ReadOne(mpi, {std::move(communication), path, std::move(options), true});
    }

    std::vector<std::optional<BoundaryGeometry>> ReadBoundaryFiles(
        const std::shared_ptr<Runtime::CommunicationContext> &controlContext,
        const std::vector<std::optional<BoundaryFileInput>> &inputs)
    {
        DNDS_check_throw_info(controlContext, "boundary ingress requires a control context");
        const MPIInfo control(controlContext->Communicator());
        Setup::MeshGroup<WallLane> batch(control, controlContext, inputs);
        if (inputs.empty())
            return {};
        std::vector<Runtime::CommunicationPolicies::Setting> settings(inputs.size());
        for (WallLane &lane : batch.members)
            settings[lane.slot] = {lane.input.context, true};
        auto contexts = Runtime::CommunicationPolicies::Prepare(control, settings);
        MPI::LocalStage(control, [&]
                        {
            for (WallLane &lane : batch.members)
                if (!lane.input.archive)
                {
                    lane.data = std::make_shared<Detail::BoundaryGeometryData>();
                    lane.data->distribution = contexts[lane.slot];
                    if (lane.mpi.rank == lane.input.options.readerRank)
                        lane.raw = Detail::ReadWallSource(lane.input.path, lane.input.options, lane.data);
                } });
        Setup::PrepareGroups(control, batch.members, [&](WallLane &lane)
                             {
            if (lane.input.archive)
            {
                lane.archive.emplace(Detail::ReadWallArchiveRows(lane.mpi, lane.input.path, lane.input.options, contexts[lane.slot]));
                lane.data = lane.archive->data;
            } }, "boundary file ingress failed on another group");

        std::vector<MPI::GroupDescription> descriptions(inputs.size());
        MPI::LocalStage(control, [&]
                        {
            for (WallLane &lane : batch.members)
                if (!lane.input.archive)
                    descriptions[lane.slot] = {lane.mpi.size, lane.mpi.rank == lane.input.options.readerRank,
                                               lane.mpi.rank == lane.input.options.readerRank ? Detail::WallMetadata(*lane.data) : std::string{}}; });
        const auto metadata = MPI::PublishGroupDescriptions(control, descriptions);
        MPI::LocalStage(control, [&]
                        {
            for (WallLane &lane : batch.members)
                if (!lane.input.archive && lane.mpi.rank != lane.input.options.readerRank)
                    Detail::DecodeWallMetadata(metadata[lane.slot], *lane.data, lane.input.options); });

        std::vector<std::optional<NativeArchiveRows>> archives(inputs.size());
        std::vector<std::optional<OwnedSpaces::Counts>> counts(inputs.size());
        MPI::LocalStage(control, [&]
                        {
            for (WallLane &lane : batch.members)
                if (lane.archive) archives[lane.slot] = std::move(lane.archive->rows);
                else counts[lane.slot].emplace(OwnedSpaces::Counts{lane.mpi, index(lane.raw.points.size()), index(lane.raw.cells.size()), 0}); });
        auto restored = RestoreNativeArchiveRows(control, controlContext, std::move(archives));
        auto spaces = OwnedSpaces::Build(control, counts);
        std::vector<std::optional<PrimaryMeshInput>> primary(inputs.size());
        MPI::LocalStage(control, [&]
                        {
            for (WallLane &lane : batch.members)
            {
                if (lane.archive)
                {
                    lane.owned = std::move(restored[lane.slot]);
                    const auto &owned = *lane.owned;
                    DNDS_check_throw_info(owned.dimension == lane.data->dimension - 1 && !owned.periodic &&
                                              owned.spaces.at(EntityKind::Cell).NumGlobal() == lane.data->globalSourceElements &&
                                              owned.identity.meshNamespace == lane.archive->meshNamespace,
                                          "wall archive mesh namespace differs from wall metadata");
                    Detail::CheckWallLabels(owned, lane.data->cellLabels);
                    continue;
                }
                auto &s = *spaces[lane.slot];
                auto native = Detail::PackWallInput(lane.data, lane.raw, lane.mpi, s.cells, s.nodes, s.boundaries);
                lane.raw = {};
                NativeMeshBuildOptions options; options.communication = lane.data->distribution;
                primary[lane.slot].emplace(PrimaryMeshInput{std::move(native), options});
            } });
        auto built = BuildPrimaryMeshes(control, controlContext, std::move(primary));
        std::vector<std::optional<OwnedPartitionInput>> cuts(inputs.size());
        std::vector<std::optional<NativeMeshTransition::CapturedInput>> moves(inputs.size());
        MPI::LocalStage(control, [&]
                        {
            for (WallLane &lane : batch.members)
            {
                if (!lane.archive) lane.owned = std::move(built[lane.slot]);
                const auto placement = lane.archive ? (lane.archive->recut ? BoundaryDistribution::Metis : BoundaryDistribution::ReaderOwned) : lane.input.options.distribution;
                if (lane.mpi.size == 1 || placement == BoundaryDistribution::ReaderOwned) continue;
                if (placement == BoundaryDistribution::Metis)
                {
                    NativePartitionOptions options; options.checkContiguity = true;
                    cuts[lane.slot].emplace(OwnedPartitionInput{*lane.owned, lane.mpi, options});
                }
                else
                {
                    std::vector<MPI_int> targets;
                    if (lane.data->cellLabels.RowCount())
                        for (int rank = 0; rank < lane.mpi.size; ++rank)
                            targets.insert(targets.end(), size_t(lane.data->globalSourceElements / lane.mpi.size + (rank < lane.data->globalSourceElements % lane.mpi.size)), rank);
                    lane.reorder.explicitMaps.push_back({EntityKind::Cell, std::move(targets)});
                    lane.reorder.follows = {{EntityKind::Node, EntityKind::Cell, Adj::Node2Cell}, {EntityKind::Bnd, EntityKind::Cell, Adj::Bnd2Cell}};
                    moves[lane.slot].emplace(NativeMeshTransition::CapturedInput{*lane.owned, lane.mpi, lane.reorder});
                }
            } });
        auto cutResults = PartitionNativeMeshesOwned(control, controlContext, cuts);
        auto moveResults = NativeMeshTransition::MoveCaptured(control, controlContext, moves);
        MPI::LocalStage(control, [&]
                        {
            for (WallLane &lane : batch.members)
                lane.moved = cutResults[lane.slot] ? std::move(cutResults[lane.slot]) : std::move(moveResults[lane.slot]); });
        using LabelPhase = Setup::MeshPhase<&WallLane::Labels, Setup::PayloadRound<index>, &WallLane::FinishLabels>;
        Setup::RunMeshPhases<LabelPhase>(batch);
        std::vector<std::optional<NativeMeshAssembler::Input>> assemblies(inputs.size());
        MPI::LocalStage(control, [&]
                        {
            for (WallLane &lane : batch.members)
            {
                GhostSpec spec; spec.chains.push_back({EntityKind::Cell, {Adj::Cell2Node}, EntityKind::Node});
                assemblies[lane.slot].emplace(NativeMeshAssembler::Input{lane.mpi, std::move(*lane.owned), 0, spec});
            } });
        auto states = NativeMeshAssembler::BuildBatch(control, controlContext, std::move(assemblies));
        MPI::LocalStage(control, [&]
                        {
            for (WallLane &lane : batch.members)
            {
                lane.data->mesh = UnstructuredMesh::FromNative(lane.mpi, std::move(states[lane.slot]));
                lane.wall.emplace(Detail::BoundaryGeometryBuilder::Publish(lane.data));
            } });
        using Validation = Setup::MeshPhase<&WallLane::PrepareValidation, Setup::MeshRecords<WallLane>, &WallLane::FinishValidation>;
        Setup::RunMeshPhases<Validation>(batch);
        // One packed reduction per scalar type for all memberships.
        std::vector<index> sums;
        std::vector<real> seams(inputs.size(), 0);
        std::vector<size_t> offsets(inputs.size() + 1, 0);
        // Body counts may differ between groups, so publish their widths first.
        const auto widths = batch.Maxima([](const WallLane &lane)
                                         { return CheckedSize::Cast<int>(CheckedSize::Add(lane.data->bodies.size(), size_t(1))); });
        MPI::LocalStage(control, [&]
                        {
        for (size_t i = 0; i < widths.size(); ++i) offsets[i + 1] = CheckedSize::Add(offsets[i], size_t(widths[i]));
        DNDS_check_throw_info(offsets.back() <= size_t(INT_MAX), "too many wall bodies in batch");
        sums.resize(offsets.back());
        for (const WallLane &lane : batch.members)
        {
            sums[offsets[lane.slot]] = lane.wall->Size();
            std::copy(lane.totals.begin(), lane.totals.end(), sums.begin() + offsets[lane.slot] + 1);
            seams[lane.slot] = lane.seam;
        } });
        if (!sums.empty())
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<index>{sums.data(), sums.size()}, control.comm);
        if (!seams.empty())
            MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<real>{seams.data(), seams.size()}, control.comm);
        std::vector<std::optional<BoundaryGeometry>> result(inputs.size());
        MPI::LocalStage(control, [&]
                        {
            for (WallLane &lane : batch.members)
            {
                DNDS_check_throw_info(sums[offsets[lane.slot]] == lane.data->globalPrimitives, "wall archive primitive count mismatch");
                for (size_t i = 0; i < lane.data->bodies.size(); ++i)
                    DNDS_check_throw_info(sums[offsets[lane.slot] + 1 + i] == lane.data->bodies[i].primitives, "archive body primitive count differs from metadata");
                if (lane.data->symmetry)
                    DNDS_check_throw_info(seams[lane.slot] == lane.data->symmetry->maximumSeamOffset, "archived symmetry seam provenance differs from source coordinates");
                result[lane.slot] = std::move(lane.wall);
            } });
        return result;
    }
}
