#include "Cauchy/IO/TemporalStatistics.hpp"
#include "Cauchy/IO/OutputStaging.hpp"
#include "Cauchy/Core/Domain.hpp"
#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/IO/CheckpointBatch.hpp"
#include "DNDS/MPI/GroupDescriptions.hpp"
#include "Cauchy/IO/StateArchive.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"

#include "Cauchy/IO/CheckpointMetadata.hpp"
#include "Cauchy/IO/DomainGeometryArchive.hpp"

namespace DNDS::Cauchy
{
    using namespace CheckpointMetadata;
    // Exact mid-iteration snapshots are a standalone domain protocol.
    // Complete geometry setup before a background writer can overlap it.
    static std::shared_ptr<const DomainGeometryArchive> CaptureInternalArchive(const Domain &domain, const MPIInfo &mpi)
    {
        const auto &fv = domain.Discretization();
        // A regridded Cartesian tree cannot be recovered from the initial
        // size specification. Its full leaf geometry is accepted state.
        // Material meshes retain the optional full-mesh policy.
        const auto &geometry = fv.PreparedGeometry();
        const bool needed = geometry.IsCartesian();
        const int count = MPI::AllreduceValue<MPI::Reduction::Sum>(int(needed || fv.Settings().checkpointFullMesh), mpi.comm);
        DNDS_check_throw_info(count == 0 || count == mpi.size, "checkpoint mesh storage option differs between ranks");
        if (!count)
            return {};
        return std::make_shared<DomainGeometryArchive>(DomainGeometryArchive::Capture(fv.PreparedGeometry()));
    }
    void Domain::WriteCheckpoint(const std::string &path, const Json &resolved, bool includeReconstruction,
                                 const Json &outputController) const
    {
        const auto prepared = PrepareCheckpoint(_problem.finiteVolume.Metrics().Communication(),
                                                {includeReconstruction, false});
        prepared.Write(path, resolved, outputController);
    }
    PreparedCheckpoint Domain::PrepareCheckpoint(std::shared_ptr<Runtime::CommunicationContext> communication,
                                                 CheckpointPreparation options) const
    {
        OutputStaging staging;
        return CaptureCheckpoint(std::move(communication), options, staging);
    }
    /// A single local pass pins candidate states and computes member metadata.
    /// These candidates are private until every slot has been admitted.
    struct CheckpointBatch::Preparation
    {
        struct Slot
        {
            const Domain &domain;
            DomainStateSnapshot snapshot;
            std::shared_ptr<Runtime::CommunicationContext> communication;
            MeshEnvelope envelope;
            Json metadata;
        };
        std::vector<std::optional<Slot>> slots;
        std::vector<MPI::GroupDescription> sections;
        std::vector<uint64_t> hashes;

        void Resize(size_t count)
        {
            slots.resize(count);
            sections.resize(count);
            hashes.resize(2 * count);
        }

        void Collect(size_t id, const Domain &domain, DomainStateSnapshot snapshot,
                     std::shared_ptr<Runtime::CommunicationContext> communication,
                     bool requested, bool latestIterate = false)
        {
            const auto &fv = domain.Discretization();
            const auto &geometry = fv.PreparedGeometry();
            const MPIInfo mpi(fv.Metrics().Communicator());
            DNDS_check_throw_info(communication, "checkpoint preparation needs a retained I/O context");
            int relation = MPI_UNEQUAL;
            DNDS_check_throw_info(MPI_Comm_compare(mpi.comm, communication->Communicator(), &relation) == MPI_SUCCESS &&
                                      (relation == MPI_IDENT || relation == MPI_CONGRUENT),
                                  "checkpoint I/O communicator must preserve domain membership and rank order");
            const bool includeReconstruction = requested && bool(fv.PolynomialReconstruction());
            DNDS_check_throw_info(!includeReconstruction || snapshot.Reconstruction(),
                                  "accepted reconstruction unavailable during a trial without exactReconstructionRollback");
            const bool history = bool(snapshot.PreviousState());
            const bool limitedVRHistory = bool(snapshot.LimitedVRHistory());
            Json metadata{{"schema_version", 1}, {"mesh_envelope", 3}, {"flow", EquationMetadata(domain.Equation())}, {"reconstruction", fv.ReconstructionMetadata()}, {"time_method", snapshot.TimeMethod()}, {"history", history}, {"limited_vr_history", limitedVRHistory}, {"limited_vr_history_schema", 1}, {"frame", FrameMetadata(fv, snapshot.Time())}};
            metadata["restart_scope"] = latestIterate ? "latest_iterate" : "accepted_step";
            metadata["geometry_kind"] = geometry.IsCartesian() ? "cartesian" : "unstructured";
            if (geometry.IsCartesian())
                metadata["cartesian_field_rows"] = "compact_morton_v1";
            if (auto gauge = snapshot.PressureGauge())
                metadata["acm_pressure_mean"] = *gauge;
            metadata["update_policy"] = snapshot.UpdatePolicy();
            if (!latestIterate)
                metadata["nonlinear_state"] = snapshot.NonlinearState();
            metadata["state_storage"] = DescribeEquationStorage(snapshot.Means());
            if (includeReconstruction)
                metadata["reconstruction_storage"] = DescribeEquationStorage(*snapshot.Reconstruction());
            metadata["source_integration"] = snapshot.SourceStrang() ? "strang" : "coupled";

            auto envelope = DescribeMesh(domain);
            envelope.activity = OversetActivity(fv);
            if (geometry.IsCartesian() && envelope.activity)
            {
                envelope.leafIds = CellIds(domain, true);
                envelope.leafActivity = OversetActivity(fv, true);
            }
            envelope.pressureComponents = domain._state.pressureComponents;
            hashes[2 * id] = envelope.localHashes[0];
            hashes[2 * id + 1] = envelope.localHashes[1];

            std::string inventory;
            if (geometry.IsCartesian() || fv.Settings().checkpointFullMesh)
                envelope.archive = std::make_shared<DomainGeometryArchive>(
                    DomainGeometryArchive::CaptureLocal(geometry, inventory));

            // The inventory covers the material schema or the complete
            // Cartesian tree metadata and solid generation. Local counts,
            // mesh hashes and diagnostic values may differ between owners.
            const Json schema = Json::array({snapshot.Name(), snapshot.Time(), snapshot.Epoch().acceptedStep,
                                             metadata.at("restart_scope"), metadata.at("geometry_kind"), metadata.at("time_method"),
                                             metadata.at("state_storage"), includeReconstruction ? metadata.at("reconstruction_storage") : Json(),
                                             history ? DescribeEquationStorage(*snapshot.PreviousState()) : Json(), limitedVRHistory,
                                             bool(domain._statistics) && !latestIterate, bool(envelope.pressureComponents),
                                             bool(envelope.activity), bool(envelope.leafActivity), bool(envelope.archive),
                                             envelope.algorithm, envelope.globalCounts});
            sections[id] = {mpi.size, mpi.rank == 0, schema.dump() + inventory};
            slots[id].emplace(Slot{domain, std::move(snapshot), std::move(communication), std::move(envelope), std::move(metadata)});
        }

        Images Finish(const MPIInfo &control, OutputStaging &staging, bool detach, bool latestIterate = false)
        {
            MPI::AgreeGroupDescriptions(control, sections);
            MPI::AllreduceInPlace<MPI::Reduction::BitXor>(
                MPI::ContiguousView<uint64_t>{hashes.data(), hashes.size()}, control.comm);

            Images images;
            MPI::LocalStage(control, [&]
                            {
                images.resize(slots.size());
                for (size_t id = 0; id < slots.size(); ++id)
                    if (slots[id])
                    {
                        auto &slot = *slots[id];
                        slot.metadata["mesh_hashes"] = MeshHashes(slot.envelope, {hashes[2 * id], hashes[2 * id + 1]});
                        images[id].emplace(Stage(slot, staging, detach, latestIterate));
                    } });
            return images;
        }

        static PreparedCheckpoint Stage(Slot &slot, OutputStaging &staging, bool detach, bool latestIterate)
        {
            const auto &domain = slot.domain;
            const auto &geometry = domain.Discretization().PreparedGeometry();
            const bool detached = detach || slot.snapshot.Means().Device() != Runtime::Device::Host();
            PreparedCheckpoint result(std::move(slot.snapshot), std::move(slot.metadata), CellIds(domain),
                                      std::move(slot.envelope), std::move(slot.communication), detached, {},
                                      domain._execution.ComputeStream().Context(), staging);
            if (domain._statistics && !latestIterate)
            {
                auto stats = domain._statistics->Archive();
                result.AttachStatistics(std::move(stats.first), std::move(stats.second));
            }
            if (!latestIterate && geometry.IsCartesian())
                geometry.VisitSource([&](const auto &source)
                                     {
                    using Source = std::decay_t<decltype(source)>;
                    if constexpr (!std::is_same_v<Source, ssp<Geom::UnstructuredMesh>>)
                    {
                        const auto activeRead = (geometry.Activity() ? *geometry.Activity() : source.solid.Faces()).AcquireRead();
                        const auto active = activeRead.HostView();
                        std::vector<index> rows;
                        for (index cell = 0; cell < source.numbering->Cells().NumOwned(); ++cell)
                            if (active.IsActive(source.numbering->CellToLeaf(cell))) rows.push_back(cell);
                        if (index(rows.size()) != source.numbering->Cells().NumOwned())
                            result.SelectRows(rows);
                    } });
            return result;
        }
    };

    CheckpointBatch::Images CheckpointBatch::Capture(const Simulation &simulation, CheckpointPreparation options,
                                                     OutputStaging &staging, const Contexts &io)
    {
        const auto &placement = simulation.Placement();
        const MPIInfo control(placement.Control());
        Preparation batch;
        MPI::LocalStage(control, [&]
                        {
            const size_t count = size_t(placement.DomainNumber());
            DNDS_check_throw_info(io.empty() || (options.detached && io.size() == count),
                                  "background checkpoint requires detached images and one I/O slot per domain");
            batch.Resize(count);
            for (auto id : placement.LocalDomains())
            {
                const auto &domain = simulation.GetDomain(id);
                batch.Collect(id, domain, domain.CaptureStateSnapshot(options.includeReconstruction),
                              io.empty() ? domain.Discretization().Metrics().Communication() : io[id],
                              options.includeReconstruction);
            } });
        return batch.Finish(control, staging, options.detached);
    }

    PreparedCheckpoint Domain::CaptureCheckpoint(std::shared_ptr<Runtime::CommunicationContext> communication,
                                                 CheckpointPreparation options, OutputStaging &staging, bool latestIterate) const
    {
        const MPIInfo mpi(_problem.finiteVolume.Metrics().Communicator());
        CheckpointBatch::Preparation batch;
        MPI::LocalStage(mpi, [&]
                        {
            batch.Resize(1);
            batch.Collect(0, *this, DomainStateSnapshot(*this, options.includeReconstruction, latestIterate),
                          std::move(communication), options.includeReconstruction, latestIterate); });
        auto images = batch.Finish(mpi, staging, options.detached, latestIterate);
        return std::move(*images.front());
    }

    void Domain::WriteInternalCheckpoint(const std::string &path, const Json &resolved,
                                         const NonlinearSolveState &state,
                                         const Json &outputController) const
    {
        OutputStaging staging;
        const bool exact = resolved.value("output", OutputSettings{}).implicit.exactCheckpoint;
        CaptureInternalCheckpoint(_problem.finiteVolume.Metrics().Communication(), state, false, exact, staging).Write(path, resolved, outputController);
    }

    PreparedCheckpoint Domain::CaptureInternalCheckpoint(std::shared_ptr<Runtime::CommunicationContext> communication,
                                                         const NonlinearSolveState &state, bool detach, bool exact, OutputStaging &staging) const
    {
        const MPIInfo mpi(_problem.finiteVolume.Metrics().Communicator());
        DNDS_check_throw_info(_stepClaim && _state.timeStepper && _state.trialEpoch.trial && state.stage >= 0 && state.iteration >= 0,
                              "internal checkpoint needs an active implicit trial");
        if (!exact)
            return CaptureCheckpoint(std::move(communication), {false, detach}, staging, true);
        const bool polynomial = bool(_problem.finiteVolume.PolynomialReconstruction());
        auto acceptedSnapshot = CaptureStateSnapshot(polynomial);
        // A Strang half-step or a modeled wall can change the initial field.
        // A rank without wall rows must make the same archive decision.
        const bool separateInitial = MPI::AllreduceValue<MPI::Reduction::Max>(int(_state.separateInitial), mpi.comm) != 0;
        std::optional<EquationTimeStepper::ActiveCheckpoint> active;
        MPI::LocalStage(mpi, [&]
                        {
            DNDS_check_throw_info(!polynomial || _state.restoreReconstruction,
                                  "exact internal checkpoint has no active reconstruction");
            active.emplace(_state.timeStepper->CaptureActive(_state.trial,
                {separateInitial, !acceptedSnapshot.PreviousState(), state.terminal})); });
        // Method-owned snapshot copies use queued algebra, just like stepping.
        // Observe them before the host-only serializer acquires the payloads.
        _execution.Synchronize();
        const bool ditr = _state.timeStepper->Method() == "ditr";
        MPI::LocalStage(mpi, [&]
                        { DNDS_check_throw_info(!ditr || (_coupledMiddle && _coupledMiddle->state),
                                                "DITR internal checkpoint lacks its midpoint reconstruction"); });
        const bool acceptedHistory = bool(acceptedSnapshot.PreviousState());
        const bool acceptedLimitedVR = polynomial && bool(acceptedSnapshot.LimitedVRHistory());
        const bool endpointLimitedVR = polynomial && bool(_problem.finiteVolume.LimitedVRHistory(*_state.reconstruction));
        const bool middleLimitedVR = polynomial && ditr && bool(_problem.finiteVolume.LimitedVRHistory(*_coupledMiddle->state));
        Json timePayloads = Json::array();
        for (index i = 0; i < index(active->fields.size()); ++i)
            timePayloads.push_back({{"name", active->names[size_t(i)]},
                                    {"storage", DescribeEquationStorage(active->fields[size_t(i)])}});
        Json timeState{{"schema_version", active->schemaVersion},
                       {"method", active->method},
                       {"pending_dt", active->pendingDt},
                       {"start_time", active->startTime},
                       {"initial_from_accepted", !separateInitial},
                       {"pending_steady", active->pendingSteady},
                       {"stages_active", active->stagesActive},
                       {"stage_prepared", active->stagePrepared},
                       {"next_stage", active->nextStage},
                       {"equation", {{"inverse_dt", active->equation.inverseDt}, {"rhs_scale", active->equation.rhsScale}, {"time", active->equation.time}}},
                       {"bdf_history", active->bdfHistory},
                       {"bdf_previous_dt", active->bdfPreviousDt},
                       {"ditr_time", active->ditrTime},
                       {"ditr_dt", active->ditrDt},
                       {"payloads", std::move(timePayloads)}};
        if (active->ditrSettings)
            timeState["ditr_settings"] = {
                {"fraction", active->ditrSettings->fraction},
                {"theta", active->ditrSettings->theta},
                {"variant", active->ditrSettings->variant == ODE::DITRVariant::U2R1 ? "U2R1" : "U2R2"}};
        const Json trialEpoch{{"accepted_step", _state.trialEpoch.acceptedStep},
                              {"trial", _state.trialEpoch.trial},
                              {"stage", _state.trialEpoch.stage},
                              {"coupled_stage", _state.trialEpoch.coupledStage},
                              {"coupling_iteration", _state.trialEpoch.couplingIteration}};
        Json metadata{{"schema_version", 1},
                      {"mesh_envelope", 3},
                      {"flow", EquationMetadata(_problem.equation)},
                      {"reconstruction", _problem.finiteVolume.ReconstructionMetadata()},
                      {"polynomial_reconstruction", polynomial},
                      {"time_method", _state.timeStepper->Method()},
                      {"history", acceptedHistory},
                      {"limited_vr_history", acceptedLimitedVR},
                      {"limited_vr_history_schema", 1},
                      {"frame", FrameMetadata(_problem.finiteVolume, acceptedSnapshot.Time())},
                      {"restart_scope", "exact_internal"},
                      {"update_policy", acceptedSnapshot.UpdatePolicy()},
                      {"nonlinear_state", state.ToJson()},
                      {"terminal_dirk_rate_saved", state.terminal},
                      {"trial_epoch", trialEpoch},
                      {"trial_dt", _state.trialDt},
                      {"progress_time", _state.progressTime},
                      {"time_state", timeState},
                      {"state_storage", DescribeEquationStorage(acceptedSnapshot.Means())},
                      {"endpoint_limited_vr_history", endpointLimitedVR},
                      {"middle_limited_vr_history", middleLimitedVR},
                      {"source_integration", _sourceStrang ? "strang" : "coupled"}};
        if (acceptedSnapshot.Reconstruction())
            metadata["reconstruction_storage"] = DescribeEquationStorage(*acceptedSnapshot.Reconstruction());
        metadata["geometry_kind"] = _problem.finiteVolume.PreparedGeometry().IsCartesian() ? "cartesian" : "unstructured";
        if (_problem.finiteVolume.PreparedGeometry().IsCartesian())
            metadata["cartesian_field_rows"] = "compact_morton_v1";
        if (auto gauge = acceptedSnapshot.PressureGauge())
            metadata["acm_pressure_mean"] = *gauge;
        const auto context = _execution.ComputeStream().Context();
        detach |= acceptedSnapshot.Means().Device() != Runtime::Device::Host();
        PreparedCheckpoint::InternalFields internal;
        auto archive = CaptureInternalArchive(*this, mpi);
        MeshEnvelope envelope;
        MPI::LocalStage(mpi, [&]
                        { envelope = DescribeMesh(*this); });
        metadata["mesh_hashes"] = GlobalMeshHashes(envelope, mpi);
        std::optional<PreparedCheckpoint> result;
        MPI::LocalStage(mpi, [&]
                        {
            const auto addField = [&](std::string key, const EquationDofs &field)
            {
                internal.equations.emplace_back(std::move(key), field.NumericAlias());
            };
            const auto addArray = [&](std::string key, const Runtime::Array<real> &field)
            {
                internal.arrays.emplace_back(std::move(key), field);
            };
            // CaptureActive already cloned the time integrator's fields.
            internal.ownedEquations = active->fields.size();
            for (size_t i = 0; i < active->fields.size(); ++i)
                internal.equations.emplace_back("internal_time_" + std::to_string(i) + "_field_", std::move(active->fields[i]));
            if (ditr)
                for (int stage = 0; stage < 2; ++stage)
                    if (const auto &derivative = _execution.coupledSourceDerivative[stage])
                        addArray("internal_source_derivative_" + std::to_string(stage), *derivative);
            if (polynomial)
            {
                const auto addReconstruction = [&](const auto &reconstruction, const std::string &role)
                {
                    const auto prefix = "internal_" + role;
                    const auto &warm = _problem.finiteVolume.ReconstructionGuess(reconstruction);
                    const auto &final = _problem.finiteVolume.FluxReconstruction(reconstruction, *_execution.workspace);
                    metadata[role + "warm_storage"] = DescribeEquationStorage(warm);
                    addField(prefix + "warm_field_", warm);
                    metadata[role + "final_from_warm"] = &warm == &final;
                    if (&warm != &final)
                    {
                        metadata[role + "final_storage"] = DescribeEquationStorage(final);
                        addField(prefix + "final_field_", final);
                    }
                    if (const auto history = _problem.finiteVolume.LimitedVRHistory(reconstruction))
                        addArray(prefix + "limited_vr_history", *history);
                };
                addReconstruction(*_state.reconstruction, "endpoint_");
                if (ditr) addReconstruction(*_coupledMiddle->state, "middle_");
            }
            auto ids = CellIds(*this);
            envelope.activity=OversetActivity(_problem.finiteVolume);
            if (_problem.finiteVolume.PreparedGeometry().IsCartesian() && envelope.activity)
            {
                envelope.leafIds = CellIds(*this, true);
                envelope.leafActivity = OversetActivity(_problem.finiteVolume, true);
            }
            envelope.pressureComponents=_state.pressureComponents;
            envelope.archive = std::move(archive);
            result.emplace(PreparedCheckpoint(std::move(acceptedSnapshot), std::move(metadata), std::move(ids),
                           std::move(envelope), std::move(communication), detach, std::move(internal), context, staging));
            if (_statistics)
            {
                auto stats = _statistics->Archive();
                result->AttachStatistics(std::move(stats.first), std::move(stats.second));
            } });
        return std::move(*result);
    }
}
