#include "Cauchy/Core/DomainInitialization.hpp"
#include "Cauchy/Core/FieldTransferRound.hpp"
#include "Cauchy/Core/PackedSums.hpp"
#include "Cauchy/Implicit/ACMPressureGauge.hpp"
#include "Cauchy/Implicit/NonlinearNormSum.hpp"
#include "Cauchy/IO/CheckpointBatch.hpp"
#include "Cauchy/IO/TemporalStatistics.hpp"
#include "Geom/Setup/IdRowBatch.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "Geom/Setup/PartitionOrder.hpp"
#include "Geom/Setup/PreparationBatch.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "Cauchy/Core/Domain.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "Cauchy/IO/StateArchive.hpp"
#include "DNDS/Runtime/Array/ArrayIO.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include <limits>
#include <set>

#include "Cauchy/IO/CheckpointMetadata.hpp"
#include "Cauchy/Implicit/NonlinearOperators.hpp"

namespace DNDS::Cauchy
{
    using namespace CheckpointMetadata;
    void Domain::ReadCheckpoint(const std::string &path, const Json &resolved, CheckpointLoadMode mode)
    {
        const MPIInfo mpi(_problem.finiteVolume.Metrics().Communicator());
        AgreePath(mpi, path);
        AgreeLoadMode(mpi, mode);
        bool internal = false;
        if (mode == CheckpointLoadMode::Resume)
        {
            auto serializer = std::make_shared<Serializer::SerializerH5>(mpi);
            serializer->OpenFile(path, true);
            internal = serializer->ListCurrentPath().count("cauchy_internal_format");
            serializer->CloseFile();
        }
        auto checkpoint = PrepareCheckpointRead(path, resolved, mode);
        auto active = internal ? PrepareInternalCheckpointRead(path, resolved) : nullptr;
        ReserveCheckpointRead(*checkpoint);
        CommitCheckpointRead(*checkpoint);
        if (active)
            CommitInternalCheckpointRead(*active);
    }

    std::unique_ptr<IO::DomainCheckpointRead> Domain::PrepareCheckpointRead(const std::string &path, const Json &resolved, CheckpointLoadMode mode)
    {
        auto inputs = CheckpointBatch::Read(Discretization().Metrics().Communication()->WithPreflight(true),
                                            *_execution.Context().Rank(), {this}, {path}, resolved, mode);
        return std::move(inputs.front());
    }

    /// A file shard and its unpublished targets. The controller visits file
    /// providers in group order and joins all ID spaces together. Other methods consume
    /// local data only, including ranks on which this domain owns zero cells.
    struct CheckpointBatch::Reader : Geom::Setup::MeshMember
    {
        Domain &domain;
        DomainProblem &problem;
        DomainState &state;
        const FiniteVolume &fv;
        const bool validateCoordinates;
        std::unique_ptr<IO::DomainCheckpointRead> checkpoint;
        int version = 0, meshEnvelope = 0;
        std::string config, name;
        real time = 0, lastDt = 0, historyDt = 0;
        index step = 0;
        std::set<std::string> entries;
        Json metadata;
        bool freshMeans = false, legacyDense = false;
        Runtime::Array<index> ids, targetIds, targetLeafIds;
        std::optional<Runtime::Array<index>> topology, pressure, activity, archivedLeafIds, archivedLeafActivity;
        std::optional<Runtime::Array<real>> coordinates, transforms, flow, reconstruction, statistics, limitedVRHistory, history;
        std::optional<StateArchive> stateArchive, reconstructionArchive, historyArchive;
        MeshEnvelope envelope;
        std::optional<Runtime::RowTransferPlan> route, leafRoute;

        struct Input
        {
            Domain &domain;
            const std::string &path;
        };
        const std::string &file;
        explicit Reader(const Input &input)
            : MeshMember(MPIInfo(input.domain.Communicator())), domain(input.domain), problem(domain._problem), state(domain._state),
              fv(problem.finiteVolume), validateCoordinates(fv.Settings().restartCheckCoordinates),
              checkpoint(std::make_unique<IO::DomainCheckpointRead>()), file(input.path)
        {
            checkpoint->trialClaim = domain._trialSlot.Acquire();
        }

        DNDS_LOCAL_OPERATOR std::string Describe() const
        {
            // Include all rank-selected branches that can alter file reads
            // or introduce an optional subgroup provider.
            return Json::array({problem.name, file, validateCoordinates, bool(domain._statistics),
                                fv.Settings().statistics.resetOnRestart, fv.Settings().statistics.boundary,
                                fv.Metrics().IsCartesian(), bool(state.timeStepper), bool(state.pressureGauge)})
                .dump();
        }

        void ReadFile(bool meansOnly)
        {
            auto serializer = std::make_shared<Serializer::SerializerH5>(mpi);
            serializer->OpenFile(file, true);
            serializer->ReadInt("cauchy_format", version);
            serializer->ReadString("resolved_config", config);
            serializer->ReadString("domain_name", name);
            serializer->ReadReal("accepted_time", time);
            serializer->ReadIndex("accepted_step", step);
            DNDS_check_throw_info(version >= 2 && version <= 6, "unsupported Cauchy checkpoint format");
            const auto rowCount = StoredRows(serializer, "cell_ids");
            const auto range = EvenSplitRange(mpi.rank, mpi.size, rowCount);
            const Serializer::ArrayGlobalOffset shard{range.second - range.first, range.first};
            ids = Runtime::ReadArray<index, Runtime::FixedRows<1>>(serializer, "cell_ids", mpi, shard);
            if (version < 6)
            {
                topology.emplace(Runtime::ReadArray<index>(serializer, "mesh_topology", mpi, shard));
                if (validateCoordinates)
                {
                    coordinates.emplace(Runtime::ReadArray<real>(serializer, "mesh_coordinates", mpi, shard));
                    transforms.emplace(Runtime::ReadArray<real>(serializer, "periodic_transforms", mpi, {1, 0}));
                }
            }
            if (version < 5)
                flow.emplace(Runtime::ReadArray<real, Runtime::FixedRows<5>>(serializer, "flow", mpi, shard));
            if (version >= 4)
            {
                std::string serialized;
                serializer->ReadString("metadata_json", serialized);
                metadata = Json::parse(serialized, nullptr, false);
            }
            entries = serializer->ListCurrentPath();
            if (domain._statistics && !meansOnly && !fv.Settings().statistics.resetOnRestart)
            {
                DNDS_check_throw_info(metadata.contains("statistics") == bool(entries.count("statistics")),
                                      "incomplete statistics checkpoint");
                if (metadata.contains("statistics"))
                {
                    const auto &stats = metadata.at("statistics");
                    DNDS_check_throw_info(step >= 0 && stats.at("lastStep").get<uint64_t>() <= uint64_t(step) &&
                                              stats.at("volume").at("lastTime").get<real>() <= time &&
                                              stats.at("boundary").at("lastTime").get<real>() <= time,
                                          "statistics exceed the accepted checkpoint clock");
                    statistics.emplace(Runtime::ReadArray<real>(serializer, "statistics", mpi, shard));
                }
            }
            if (entries.count("pressure_components"))
                pressure.emplace(Runtime::ReadArray<index, Runtime::FixedRows<4>>(serializer, "pressure_components", mpi, shard));
            if (entries.count("overset_activity"))
                activity.emplace(Runtime::ReadArray<index>(serializer, "overset_activity", mpi, shard));
            DNDS_check_throw_info(bool(entries.count("overset_leaf_ids")) == bool(entries.count("overset_leaf_activity")),
                                  "incomplete overset leaf history");
            if (entries.count("overset_leaf_ids"))
            {
                const auto total = StoredRows(serializer, "overset_leaf_ids");
                const auto range = EvenSplitRange(mpi.rank, mpi.size, total);
                const Serializer::ArrayGlobalOffset leafShard{range.second - range.first, range.first};
                archivedLeafIds.emplace(Runtime::ReadArray<index, Runtime::FixedRows<1>>(serializer, "overset_leaf_ids", mpi, leafShard));
                archivedLeafActivity.emplace(Runtime::ReadArray<index>(serializer, "overset_leaf_activity", mpi, leafShard));
            }
            if (!meansOnly && entries.count("last_accepted_dt"))
                serializer->ReadReal("last_accepted_dt", lastDt);
            if (!meansOnly && entries.count("reconstruction_guess"))
                reconstruction.emplace(Runtime::ReadArray<real>(serializer, "reconstruction_guess", mpi, shard));
            if (!meansOnly && entries.count("limited_vr_history"))
                limitedVRHistory.emplace(Runtime::ReadArray<real>(serializer, "limited_vr_history", mpi, shard));
            if (!meansOnly && version >= 4 && metadata.is_object() && metadata.value("history", false))
            {
                serializer->ReadReal("history_dt", historyDt);
                if (version < 5)
                    history.emplace(Runtime::ReadArray<real, Runtime::FixedRows<5>>(serializer, "history_flow", mpi, shard));
            }
            if (version >= 5)
            {
                std::string statePrefix = "state_field_";
                const Json *storage = &metadata.at("state_storage");
                if (meansOnly && entries.count("cauchy_internal_format"))
                {
                    int internalFormat = 0;
                    serializer->ReadInt("cauchy_internal_format", internalFormat);
                    MPI::LocalStage(mpi, [&]
                                    {
                        DNDS_check_throw_info(internalFormat == 1 && metadata.value("restart_scope", std::string{}) == "exact_internal",
                                              "unsupported Cauchy internal means checkpoint");
                        const auto &cursor = metadata.at("time_state");
                        // A transient trial belongs to an unaccepted stage. Keep
                        // its accepted means at the stored clock. A steady trial
                        // has the same physical clock as the accepted state.
                        if (!cursor.at("pending_steady").get<bool>())
                            return;
                        DNDS_check_throw_info(cursor.at("start_time").get<real>() == time,
                                              "steady checkpoint trial clock differs from the accepted clock");
                        const auto &payloads = cursor.at("payloads");
                        DNDS_check_throw_info(payloads.is_array(), "invalid steady checkpoint payload list");
                        index trial = -1;
                        for (index i = 0; i < index(payloads.size()); ++i)
                            if (payloads.at(i).at("name") == "trial")
                            {
                                DNDS_check_throw_info(trial == -1, "duplicate steady checkpoint trial means");
                                trial = i;
                            }
                        DNDS_check_throw_info(trial >= 0, "steady checkpoint is missing trial means");
                        statePrefix = "internal_time_" + std::to_string(trial) + "_field_";
                        storage = &payloads.at(trial).at("storage"); });
                }
                stateArchive.emplace(StateArchive::Read(serializer, statePrefix, *storage, mpi, shard));
                if (!meansOnly && metadata.contains("reconstruction_storage"))
                    reconstructionArchive.emplace(StateArchive::Read(serializer, "reconstruction_field_", metadata.at("reconstruction_storage"), mpi, shard));
                if (!meansOnly && metadata.value("history", false))
                    historyArchive.emplace(StateArchive::Read(serializer, "history_field_", metadata.at("state_storage"), mpi, shard));
            }
            serializer->CloseFile();
        }

        DNDS_LOCAL_OPERATOR void Validate(const std::string &path, const Json &resolved, CheckpointLoadMode mode)
        {
            const bool meansOnly = mode == CheckpointLoadMode::MeansOnly;
            // Older BDF2 files carry the last physical dt with their history.
            // Other old files leave it unknown (zero): the first resumed step has
            // no growth cap, then its actual accepted dt establishes the reference.
            if (!entries.count("last_accepted_dt") && (history || historyArchive))
                lastDt = historyDt;
            DNDS_check_throw_info(std::isfinite(lastDt) && lastDt >= 0, "invalid stored last accepted timestep");
            if (std::isfinite(time) && time >= 0 && lastDt > time)
                DNDS_check_throw_info(lastDt - time <= 1024 * std::numeric_limits<real>::epsilon() * std::max(lastDt, time),
                                      "stored last accepted timestep exceeds the physical clock");
            if (entries.count("last_accepted_dt") && (history || historyArchive))
                DNDS_check_throw_info(lastDt == historyDt, "stored last accepted timestep conflicts with BDF history");
            auto storedConfig = Json::parse(config, nullptr, false);
            // Before the first step a mean-only snapshot is initial data. Its
            // producer has never applied a nonlinear update policy. The consumer
            // initializes its own method (including both DITR stages) from it.
            const bool initialMeansOnly = step == 0 && time == 0 && lastDt == 0 &&
                                          !entries.count("cauchy_internal_format") && !history && !historyArchive &&
                                          !reconstruction && !reconstructionArchive && !limitedVRHistory;
            const bool latestIterate = metadata.is_object() && metadata.value("restart_scope", std::string{}) == "latest_iterate";
            freshMeans = meansOnly || initialMeansOnly || latestIterate;
            const bool exactInternal = !meansOnly && entries.count("cauchy_internal_format");
            const bool configured = !storedConfig.is_discarded() && ConfigurationSelected(storedConfig, resolved, exactInternal);
            int valid = name == problem.name && configured && std::isfinite(time) && time >= 0 && step >= 0 &&
                        (stateArchive ? stateArchive->Compatible(state.trial) && stateArchive->fields[0].RowCount() == ids.RowCount()
                                      : flow && state.trial.ComponentNumber() == 5 && state.trial.PhysicalFieldNumber() == 1 &&
                                            flow->RowCount() == ids.RowCount() && flow->Layout().Width() == 5);
            valid = valid && (version < 4 || (metadata.is_object() && metadata.value("schema_version", 0) == 1 &&
                                              (exactInternal || !resolved.contains("domains") ? CompatibleEquationMetadata(metadata.value("flow", Json())) == CompatibleEquationMetadata(EquationMetadata(problem.equation))
                                                                                              : EquationStateIdentity(metadata.value("flow", Json())) == EquationStateIdentity(EquationMetadata(problem.equation))) &&
                                              (freshMeans || !metadata.contains("update_policy") || metadata.at("update_policy") == domain.UpdatePolicyMetadata())));
            valid = valid && CompatibleFrame(metadata, fv, std::isfinite(time) ? time : 0, meansOnly);
            valid = valid && (!limitedVRHistory || ((reconstruction || reconstructionArchive) && limitedVRHistory->RowCount() == ids.RowCount() &&
                                                    !limitedVRHistory->Layout().IsVariable() && (limitedVRHistory->Layout().Width() == 2 || limitedVRHistory->Layout().Width() == 3)));
            valid = valid && (meansOnly || version < 4 || (metadata.is_object() && metadata.value("limited_vr_history", false) == bool(limitedVRHistory) && (!limitedVRHistory || metadata.value("limited_vr_history_schema", 0) == 1)));
            if (!valid)
            {
                const auto differences = storedConfig.is_discarded() ? nlohmann::json() : nlohmann::json::diff(CompatibleConfig(storedConfig, mode), CompatibleConfig(resolved, mode));
                const auto message = "Cauchy restart config/equation schema mismatch for domain '" + problem.name +
                                     "' in checkpoint '" + path + "'; normalized config differences: " + differences.dump();
                // File providers have closed. The enclosing control stage
                // owns fatal reporting and collective library rejection.
                DNDS_check_throw_info(false, message);
            }
            meshEnvelope = version >= 4 ? metadata.value("mesh_envelope", 1) : 1;
            DNDS_check_throw_info(version == 6 ? meshEnvelope == 3 : (meshEnvelope == 1 || meshEnvelope == 2), "unsupported Cauchy mesh envelope");
            targetIds = CellIds(domain);
            const bool cartesian = fv.Metrics().IsCartesian();
            const auto rowFormat = metadata.is_object() ? metadata.value("cartesian_field_rows", std::string{}) : std::string{};
            DNDS_check_throw_info(!cartesian || rowFormat.empty() || rowFormat == "compact_morton_v1",
                                  "unsupported Cartesian checkpoint field row format");
            // Earlier Cartesian archives contain one numerical row per leaf. The
            // validated full-tree envelope below binds Morton starts to leaf keys;
            // select represented rows while requiring every target to exist.
            legacyDense = cartesian && rowFormat.empty();
            DNDS_check_throw_info((!activity || activity->RowCount() == ids.RowCount()) &&
                                      (!topology || topology->RowCount() == ids.RowCount()) &&
                                      (!coordinates || coordinates->RowCount() == ids.RowCount()) &&
                                      (!statistics || statistics->RowCount() == ids.RowCount()) &&
                                      (!archivedLeafIds || archivedLeafActivity->RowCount() == archivedLeafIds->RowCount()),
                                  "checkpoint variable records differ from their persistent-ID rows");
            DNDS_check_throw_info(!pressure || state.pressureComponents, "restart has an unexpected pressure graph");
            if (activity && cartesian)
            {
                DNDS_check_throw_info(archivedLeafIds || legacyDense, "compact checkpoint lacks overset leaf history");
                targetLeafIds = CellIds(domain, true);
            }
            envelope = DescribeMesh(domain, version < 6);
            checkpoint->time = time;
            checkpoint->lastDt = lastDt;
            checkpoint->epoch.acceptedStep = uint64_t(step);
        }

        DNDS_LOCAL_OPERATOR void ValidateHashes(const std::array<uint64_t, 2> &hashes) const
        {
            if (version < 6)
                return;
            const auto &stored = metadata.at("mesh_hashes");
            const auto current = MeshHashes(envelope, hashes);
            for (const auto key : {"nodes", "cells", "boundaries"})
                DNDS_check_throw_info(stored.at(key) == current.at(key), std::string("restart mesh count differs: ") + key);
            DNDS_check_throw_info(stored.at("algorithm") == current.at("algorithm") &&
                                      stored.at("topology") == current.at("topology"),
                                  "restart mesh topology hash differs");
            DNDS_check_throw_info(!validateCoordinates || stored.at("coordinates") == current.at("coordinates"),
                                  "restart mesh coordinate hash differs");
        }

        /// Request distinct ID spaces for active solution rows and the full
        /// leaf bijection. Legacy dense files can have surplus solution rows.
        void DescribeRoutes(std::vector<std::optional<Geom::Setup::IdRowInput>> &requests) const
        {
            const auto context = fv.Metrics().Communication();
            requests.at(2 * slot).emplace(Geom::Setup::IdRowInput{context, ids, targetIds, !legacyDense});
            if (activity && fv.Metrics().IsCartesian())
                requests.at(2 * slot + 1).emplace(Geom::Setup::IdRowInput{context, archivedLeafIds ? *archivedLeafIds : ids, targetLeafIds, true});
        }

        Geom::Setup::PartitionOrder cells, leaves;
        std::tuple<std::vector<Geom::Setup::PartitionColumn<index>>, std::vector<Geom::Setup::PartitionColumn<real>>> payloads;
        Runtime::Array<index> mappedTopology, mappedActivity, mappedLeaves;
        Runtime::Array<real> mappedCoordinates, mappedStatistics;

        DNDS_LOCAL_OPERATOR void PrepareRows()
        {
            if (domain._statistics)
            {
                domain._statistics->Drain();
                checkpoint->statistics = domain._statistics->Fresh();
            }
            if (!statistics && !activity && !topology)
                return;
            cells.Assign(*route);
            if (statistics)
                std::get<1>(payloads).push_back(cells.Column(*statistics, mappedStatistics));
            if (activity)
            {
                std::get<0>(payloads).push_back(cells.Column(*activity, mappedActivity));
                if (fv.Metrics().IsCartesian())
                {
                    leaves.Assign(*leafRoute);
                    std::get<0>(payloads).push_back(leaves.Column(archivedLeafActivity ? *archivedLeafActivity : *activity, mappedLeaves));
                }
            }
            if (topology)
                std::get<0>(payloads).push_back(cells.Column(*topology, mappedTopology));
            if (coordinates)
                std::get<1>(payloads).push_back(cells.Column(*coordinates, mappedCoordinates));
        }

        DNDS_LOCAL_OPERATOR void ValidateRows()
        {
            if (statistics)
                checkpoint->statistics->RestoreLocal(metadata.at("statistics"), mappedStatistics);
            const auto verify = [&](const Runtime::Array<index> &mapped, bool fullLeaves)
            {
                const auto current = OversetActivity(fv, fullLeaves);
                DNDS_check_throw_info(bool(current) == bool(activity), "restart changes overset participation");
                if (!current)
                    return;
                DNDS_check_throw_info(current->RowCount() == mapped.RowCount(), "restart changes overset row count");
                const auto left = current->Read(), right = mapped.Read();
                for (index i = 0; i < mapped.RowCount(); ++i)
                {
                    const auto a = left.BorrowRow(i), b = right.BorrowRow(i);
                    DNDS_check_throw_info(a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin()),
                                          fullLeaves ? "restart changes full-leaf activity, roles, or age"
                                                     : "restart changes active cells or effective boundary roles");
                }
            };
            verify(mappedActivity, false);
            if (activity && fv.Metrics().IsCartesian())
                verify(mappedLeaves, true);
            if (topology)
            {
                const auto difference = TopologyDifference(mappedTopology, envelope.topology, targetIds, meshEnvelope == 1);
                DNDS_check_throw_info(difference.empty(), "restart persistent-cell topology mismatch: " + difference);
            }
            if (coordinates)
            {
                const auto difference = RowDifference(mappedCoordinates, envelope.coordinates, targetIds);
                DNDS_check_throw_info(difference.empty() && SameRows(*transforms, envelope.periodicTransforms),
                                      "restart mesh geometry mismatch: " + difference);
            }
        }

        std::optional<EquationDofs> previous;
        std::optional<StateArchive::Ingress> means, modal, prior;
        std::optional<Runtime::Array<real>> limiterMirror;

        /// Incompatibility of an optional warm guess is a cold start across
        /// that membership only. Do not suppress any other domain's guess.
        DNDS_LOCAL_OPERATOR bool CompatibleWarm()
        {
            if (!fv.PolynomialReconstruction())
                return false;
            auto &guess = checkpoint->equationGuess.emplace(
                EquationDofOperations::NewVector(fv.ReconstructionGuess(*state.reconstruction)));
            if (fv.LimitedVRHistory(*state.reconstruction) && !limitedVRHistory)
                return false;
            if (version >= 4 && metadata.value("reconstruction", Json()) != fv.ReconstructionMetadata())
                return false;
            if (stateArchive)
                return reconstructionArchive && reconstructionArchive->Compatible(guess);
            if (!reconstruction)
                return false;
            const auto width = guess.CoupledField().Owned().Layout().Width();
            for (index i = 0; i < reconstruction->RowCount(); ++i)
                if (reconstruction->RowSize(i) != width)
                    return false;
            return true;
        }

        /// Historical flow5 has one coupled table. Older warm archives may
        /// encode a uniform field using ragged rows. Widths are checked above.
        static StateArchive Legacy(const EquationDofs &destination, const Runtime::Array<real> &source)
        {
            const auto width = destination.CoupledField().Owned().Layout().Width();
            if (!source.Layout().IsVariable())
                return {DescribeEquationStorage(destination), {source}};
            Runtime::Array<real> dense(Runtime::RowLayout::Dense(source.RowCount(), width));
            {
                auto input = source.Read();
                auto output = dense.Write();
                for (index i = 0; i < source.RowCount(); ++i)
                    for (index j = 0; j < width; ++j)
                        output.View()(i, j) = input.View()(i, j);
            }
            return {DescribeEquationStorage(destination), {dense}};
        }

        DNDS_LOCAL_OPERATOR void PrepareFields(std::vector<Runtime::FixedBindingBatch::Request> &fields, bool warm)
        {
            const auto add = [&](const std::string &key, const auto &source, const auto &destination)
            {
                Runtime::TransferOptions options;
                options.mode = Runtime::TransferMode::Transient;
                options.channel = "Cauchy/checkpoint/" + key;
                fields.emplace_back(*route, source, destination, Runtime::TransferTransport::Direct, std::move(options));
            };
            const auto equation = [&](const std::string &key, std::optional<StateArchive::Ingress> &ingress,
                                      const StateArchive &archive, EquationDofs &destination)
            {
                ingress.emplace(archive, destination, *route, domain._execution.ComputeStream().Context());
                for (size_t i = 0; i < archive.fields.size(); ++i)
                    add(key + "/" + std::to_string(i), archive.fields[i], ingress->Target(i));
            };
            if (!stateArchive)
                stateArchive.emplace(Legacy(state.trial, *flow));
            equation("means", means, *stateArchive, state.trial);
            if (state.pressureComponents)
            {
                auto &mapped = checkpoint->pressureComponents.emplace(state.pressureComponents->Layout());
                if (pressure)
                    add("pressure", *pressure, mapped);
            }
            if (warm)
            {
                auto &guess = *checkpoint->equationGuess;
                if (version < 5)
                    reconstructionArchive.emplace(Legacy(guess, *reconstruction));
                equation("warm", modal, *reconstructionArchive, guess);
                if (fv.LimitedVRHistory(*state.reconstruction))
                {
                    auto &mapped = checkpoint->limitedVRHistory.emplace(
                        Runtime::RowLayout::Dense(fv.Metrics().NumCell(), limitedVRHistory->Layout().Width()), state.trial.Device());
                    if (mapped.GetDevice() != Runtime::Device::Host())
                        limiterMirror.emplace(mapped.Layout());
                    add("limiter", *limitedVRHistory, limiterMirror ? *limiterMirror : mapped);
                }
            }
            if (!state.timeStepper)
                return;
            auto &stepper = checkpoint->stepper;
            stepper = state.timeStepper->Fresh();
            const bool retain = version < 5 ? bool(history) : !domain._sourceStrang && bool(historyArchive);
            if (retain && metadata.value("time_method", std::string{}) == stepper->Method() && stepper->Method() == "bdf2")
            {
                DNDS_check_throw_info(std::isfinite(historyDt) && historyDt > 0, "invalid equation restart history timestep");
                previous.emplace(EquationDofOperations::NewVector(state.trial));
                if (version < 5)
                    historyArchive.emplace(Legacy(*previous, *history));
                equation("history", prior, *historyArchive, *previous);
            }
        }

        void CheckPressureComponents()
        {
            if (!state.pressureComponents)
                return;
            auto &mapped = *checkpoint->pressureComponents;
            const auto left = state.pressureComponents->Read();
            if (pressure)
            {
                const auto right = mapped.Read();
                for (index i = 0; i < mapped.RowCount(); ++i)
                {
                    real target;
                    std::memcpy(&target, &right.View()(i, 3), sizeof(target));
                    DNDS_check_throw_info(left.View()(i, 0) < 0 || left.View()(i, 2) || std::isfinite(target),
                                          "nonfinite checkpoint pressure component target");
                    for (int j = 0; j < 3; ++j)
                        DNDS_check_throw_info(left.View()(i, j) == right.View()(i, j), "restart changes pressure component membership or reference");
                }
                return;
            }
            // Legacy surface archives store a scalar only on the anchor.
            DNDS_check_throw_info(!activity, "overset checkpoint lacks its pressure graph");
            auto right = mapped.Write();
            for (index i = 0; i < mapped.RowCount(); ++i)
            {
                for (int j = 0; j < 3; ++j)
                    right.View()(i, j) = left.View()(i, j);
                const real value = metadata.value("acm_pressure_mean", std::numeric_limits<real>::quiet_NaN());
                std::memcpy(&right.View()(i, 3), &value, sizeof(value));
            }
        }

        bool shift = false, observe = false;

        DNDS_LOCAL_OPERATOR void PrepareGauge(bool meansOnly)
        {
            if (version < 5)
                return;
            const auto gauge = metadata.find("acm_pressure_mean");
            if (!state.pressureGauge)
            {
                DNDS_check_throw_info(gauge == metadata.end() || (state.pressureComponents && !pressure),
                                      "checkpoint specifies a pressure gauge on an anchored equation");
                return;
            }
            const auto requested = fv.Settings().equation.acmPressureMean;
            DNDS_check_throw_info(freshMeans || !fv.HasInterfaces() || gauge != metadata.end(),
                                  "connected ACM checkpoint lacks the anchor domain pressure datum");
            if (meansOnly || (freshMeans && !fv.HasInterfaces()) || gauge == metadata.end())
            {
                if (freshMeans && requested)
                    checkpoint->pressureGauge = *requested;
                else
                    observe = true;
            }
            else
            {
                DNDS_check_throw_info(gauge->is_number() && std::isfinite(gauge->get<real>()), "invalid checkpoint pressure gauge");
                checkpoint->pressureGauge = gauge->get<real>();
                DNDS_check_throw_info(!requested || *requested == *checkpoint->pressureGauge, "checkpoint pressure gauge differs from the configured target");
            }
            shift = freshMeans && requested && !fv.HasInterfaces();
            observe |= shift;
        }

        DNDS_LOCAL_OPERATOR void FinishFields(Runtime::ExecutionContext context)
        {
            means->Finish();
            CheckPressureComponents();
            if (modal)
                modal->Finish();
            if (limiterMirror)
                checkpoint->limitedVRHistory->CopyFrom(*limiterMirror, context).Wait();
            if (prior)
                prior->Finish();
        }

        /// Consume the completed component integral. A missing shift leaves
        /// every numerical row intact. The controller orders any correction
        /// ahead of the local admissibility test on the same compute lane.
        DNDS_LOCAL_OPERATOR std::optional<real> PressureOffset(const std::vector<real> &values)
        {
            DNDS_check_throw_info(observe && values.size() == 2 && values[1] > 0 &&
                                      std::isfinite(values[0] / values[1]),
                                  "invalid global pressure gauge integral");
            const auto mean = values[0] / values[1];
            if (shift)
                return *checkpoint->pressureGauge - mean;
            checkpoint->pressureGauge = mean;
            return {};
        }

        DNDS_LOCAL_OPERATOR void ValidateStates() const
        {
            DNDS_check_throw_info(domain.LocalAdmissible(state.trial), "Cauchy restart contains inadmissible equation states");
            if (previous)
                DNDS_check_throw_info(domain.LocalAdmissible(*previous), "inadmissible equation restart history");
        }
    };

    CheckpointBatch::Records CheckpointBatch::Read(const std::shared_ptr<Runtime::CommunicationContext> &control, RankExecution &rank,
                                                   const std::vector<Domain *> &domains, const std::vector<std::string> &paths,
                                                   const Json &resolved, CheckpointLoadMode mode)
    {
        const MPIInfo mpi(control->Communicator());
        const auto count = domains.size();
        // A standalone staged read may bypass the manifest. Its load policy
        // must agree before any optional HDF5 dataset is opened.
        AgreeLoadMode(mpi, mode);
        std::vector<std::optional<Reader::Input>> inputs;
        const bool meansOnly = mode == CheckpointLoadMode::MeansOnly;
        MPI::LocalStage(mpi, [&]
                        {
            DNDS_check_throw_info(control->ChecksCollectivePreflight() && count && paths.size() == count, "invalid restart control or slot count");
            rank.Engine().Synchronize();
            inputs.resize(count);
            for (size_t i = 0; i < count; ++i)
                if (auto *domain = domains[i])
                {
                    DNDS_check_throw_info(domain->_execution.Context().Rank().get() == &rank, "restart slots must share one execution engine");
                    DNDS_check_throw_info(!paths[i].empty() && paths[i].find('\0') == std::string::npos, "invalid checkpoint path");
                    inputs[i].emplace(Reader::Input{*domain, paths[i]});
                } });
        Geom::Setup::MeshGroup<Reader> batch(mpi, control, inputs);

        // File providers own their internal group protocols. Drain every
        // scheduled membership after rejection.
        Geom::Setup::PrepareGroups(mpi, batch.members, [&](Reader &r)
                                   { r.ReadFile(meansOnly); }, "another domain rejected its checkpoint file");
        std::vector<uint64_t> hashes;
        // Nonmembers contribute zero. A failed warm check is local to its
        // own slot. Pressure slots carry the expected member count, and the
        // final entries select midpoint preparation and reduction backend
        // on every control rank, including ranks with no local domains.
        const auto middleSlot = 2 * count;
        std::vector<int> policy;
        MPI::LocalStage(mpi, [&]
                        {
            hashes.resize(2 * count);
            policy.resize(middleSlot + 2);
            for (Reader &r : batch.members)
            {
                const auto i = r.slot;
                r.Validate(paths[i], resolved, mode);
                hashes[2 * i] = r.envelope.localHashes[0];
                hashes[2 * i + 1] = r.envelope.localHashes[1];
                policy[i] = !r.CompatibleWarm();
                r.PrepareGauge(meansOnly);
                policy[count + i] = r.observe ? r.mpi.size : 0;
                if (r.state.timeStepper)
                    policy[middleSlot] |= DomainInitialization::RequiresMiddle(*r.state.timeStepper, r.fv.Settings());
                policy.back() |= r.fv.Settings().execution.nonlinearReduction == "nccl";
            } }, "another domain rejected its checkpoint schema");
        MPI::AllreduceInPlace<MPI::Reduction::BitXor>(MPI::ContiguousView<uint64_t>{hashes.data(), hashes.size()}, mpi.comm);
        MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<int>{policy.data(), policy.size()}, mpi.comm);
        std::vector<std::optional<Geom::Setup::IdRowInput>> directories;
        MPI::LocalStage(mpi, [&]
                        {
            directories.resize(2 * count);
            for (const Reader &r : batch.members)
            {
                r.ValidateHashes({hashes[2 * r.slot], hashes[2 * r.slot + 1]});
                r.DescribeRoutes(directories);
            } });
        auto routes = Geom::Setup::BuildIdRows(mpi, control, directories);
        for (Reader &r : batch.members)
        {
            r.route = std::move(routes[2 * r.slot]);
            r.leafRoute = std::move(routes[2 * r.slot + 1]);
        }

        // Activity, face statistics and old mesh records have variable width.
        // Reuse the grouped geometry exchange with the exact ID permutation.
        using Rows = Geom::Setup::MeshPhase<&Reader::PrepareRows, Geom::Setup::PayloadRound<index, real>, &Reader::ValidateRows>;
        Geom::Setup::RunMeshPhases<Rows>(batch);

        // Keep uniform tables direct. Every binding, including warm fields,
        // limiter metadata and BDF2 history, is admitted before any send.
        Runtime::FixedBindingBatch::Requests requests;
        MPI::LocalStage(mpi, [&]
                        {
            requests.resize(count);
            for (Reader &r : batch.members)
                r.PrepareFields(requests[r.slot], !policy[r.slot]); });
        {
            const auto bindings = Runtime::FixedBindingBatch::Prepare(mpi, requests);
            ExchangeFieldRound(*control, rank, bindings);
        }

        std::optional<PackedSums> sums;
        const bool gauges = std::any_of(policy.begin() + count, policy.begin() + middleSlot, [](int n)
                                        { return n > 0; });
        if (gauges)
        {
            NumericalParticipants participants(control, batch.members.empty() ? std::nullopt : std::optional(rank.Device()), policy.back());
            if (participants.Participates())
            {
                std::vector<PackedSums::Slot> slots;
                for (size_t i = 0; i < count; ++i)
                    slots.push_back({2, std::max(1, policy[count + i])});
                sums.emplace(participants, rank.Device(), std::move(slots));
            }
        }
        // Only the controller retains the observation and its component
        // slot across the reduction. The reader never receives a binding.
        struct Gauge
        {
            NonlinearOperators operators;
            std::shared_ptr<LocalNorm> integral;
            std::function<std::vector<real>()> observe;
        };
        std::vector<std::optional<Gauge>> gaugesBySlot;
        std::vector<PackedSums::Contribution> contributions;
        Runtime::LocalCompute compute{rank.Engine(), rank.Compute()};
        MPI::LocalStage(mpi, [&]
                        {
            gaugesBySlot.resize(count);
            for (Reader &r : batch.members)
            {
                r.FinishFields(compute.Context());
                if (!r.modal && r.checkpoint->equationGuess)
                    EquationDofOperations::Fill(rank.Engine(), rank.Compute(), *r.checkpoint->equationGuess, 0);
                if (!r.observe) continue;
                auto &g = gaugesBySlot[r.slot].emplace(Gauge{
                    NonlinearOperators(r.fv.Metrics(), *r.problem.admissibility, compute.Context()),
                    std::make_shared<LocalNorm>(2, rank.Device()), {}});
                g.observe = g.operators.SubmitLocalPressure(compute, r.state.trial, g.integral);
                contributions.push_back({r.slot, g.integral->Local()});
            } });
        if (gauges)
            PackedSums::CombineBatch(*control, sums ? &*sums : nullptr, rank, contributions);
        Records result;
        std::vector<DomainInitialization::Input> stages;
        MPI::LocalStage(mpi, [&]
                        {
            result.resize(count);
            for (Reader &r : batch.members)
            {
                if (auto &g = gaugesBySlot[r.slot])
                {
                    DNDS_check_throw_info(sums, "missing restart pressure reduction");
                    g->integral->Publish(sums->Read(r.slot));
                    if (auto offset = r.PressureOffset(g->observe()))
                        NonlinearOperatorDetail::SubmitPressureOffset(rank.Engine(), rank.Compute(), r.state.trial,
                                                                      *offset, r.fv.Metrics());
                }
                r.ValidateStates();
                auto &input = *r.checkpoint;
                if (r.previous)
                    input.stepper->RestoreHistory(*r.previous, r.historyDt);
                if (input.stepper && DomainInitialization::RequiresMiddle(*input.stepper, r.fv.Settings()))
                    stages.push_back({r.slot, r.domain, {}, nullptr,
                                      DomainInitialization::DetachedMiddle{*input.stepper, input.middle}});
            } }, "another domain rejected its checkpoint values");

        // Join the setup controller only after all means and history have
        // been admitted. The candidate owns both the stepper and its binding.
        if (policy[middleSlot])
            DomainInitialization::BindImplicit(control, rank, stages, count);
        for (Reader &r : batch.members)
            result[r.slot] = std::move(r.checkpoint);
        return result;
    }

    std::vector<std::optional<Domain::CheckpointCandidate>> CheckpointBatch::Prepare(
        const std::shared_ptr<Runtime::CommunicationContext> &control, RankExecution &rank,
        const std::vector<Domain *> &domains, const std::vector<std::string> &paths,
        const Json &resolved, CheckpointLoadMode mode)
    {
        auto inputs = Read(control, rank, domains, paths, resolved, mode);
        std::vector<std::optional<Domain::CheckpointCandidate>> checkpoints;
        control->LocalStage([&]
                            {
            checkpoints.resize(inputs.size());
            for (size_t i = 0; i < domains.size(); ++i)
                if (domains[i])
                    checkpoints[i].emplace(Wrap(*domains[i], std::move(inputs[i]))); });
        return checkpoints;
    }
}
