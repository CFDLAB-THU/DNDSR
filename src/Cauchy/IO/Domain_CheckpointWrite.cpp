#include "Cauchy/IO/TemporalStatistics.hpp"
#include "Cauchy/IO/OutputStaging.hpp"
#include "Cauchy/Core/Domain.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "Cauchy/IO/StateArchive.hpp"
#include "DNDS/Runtime/Array/ArrayIO.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/Runtime/Communication/IdRowTransfer.hpp"
#include <limits>
#include <set>

#include "Cauchy/IO/CheckpointMetadata.hpp"
#include "Cauchy/IO/DomainGeometryArchive.hpp"

namespace DNDS::Cauchy
{
    using namespace CheckpointMetadata;
    // CaptureOwned builds entity maps on the mesh communicator. Complete this
    // optional setup on the controller before a background writer can overlap it.
    static std::shared_ptr<const DomainGeometryArchive> CaptureArchive(const Domain &domain, const MPIInfo &mpi)
    {
        const auto &fv = domain.Discretization();
        // A regridded background cannot be recovered from the initial
        // size specification. Its compact tree is accepted state. Material
        // meshes retain the ordinary optional full-mesh policy.
        const auto &geometry = fv.PreparedGeometry();
        const bool needed = geometry.IsCartesian() && bool(geometry.Activity());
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
    PreparedCheckpoint Domain::CaptureCheckpoint(std::shared_ptr<Runtime::CommunicationContext> communication,
                                                 CheckpointPreparation options, OutputStaging &staging, bool latestIterate) const
    {
        const MPIInfo mpi(_problem.finiteVolume.Metrics().Communicator());
        const bool includeReconstruction = options.includeReconstruction && bool(_problem.finiteVolume.PolynomialReconstruction());
        MPI::LocalStage(mpi, [&]
                        {
            DNDS_check_throw_info(communication, "checkpoint preparation needs a retained I/O context");
            int relation = MPI_UNEQUAL;
            DNDS_check_throw_info(MPI_Comm_compare(mpi.comm, communication->Communicator(), &relation) == MPI_SUCCESS &&
                                      (relation == MPI_IDENT || relation == MPI_CONGRUENT),
                                  "checkpoint I/O communicator must preserve domain membership and rank order"); });
        DomainStateSnapshot snapshot(*this, includeReconstruction, latestIterate);
        DNDS_check_throw_info(!includeReconstruction || snapshot.Reconstruction(), "accepted reconstruction unavailable during a trial without exactReconstructionRollback");
        const bool detached = options.detached || snapshot.Means().Device() != Runtime::Device::Host();
        const bool history = bool(snapshot.PreviousState());
        const bool limitedVRHistory = bool(snapshot.LimitedVRHistory());
        int flags[]{int(includeReconstruction), -int(includeReconstruction), int(history), -int(history), int(limitedVRHistory), -int(limitedVRHistory)};
        MPI::AllreduceInPlace<MPI::Reduction::Min>(
            MPI::ContiguousView<int>{flags, 6}, mpi.comm);
        DNDS_check_throw_info(flags[0] == -flags[1] && flags[2] == -flags[3] && flags[4] == -flags[5], "checkpoint optional sections differ between ranks");
        Json metadata{{"schema_version", 1}, {"mesh_envelope", 3}, {"flow", EquationMetadata(_problem.equation)}, {"reconstruction", _problem.finiteVolume.ReconstructionMetadata()}, {"time_method", snapshot.TimeMethod()}, {"history", history}, {"limited_vr_history", limitedVRHistory}, {"limited_vr_history_schema", 1}, {"frame", FrameMetadata(_problem.finiteVolume, snapshot.Time())}};
        metadata["restart_scope"] = latestIterate ? "latest_iterate" : "accepted_step";
        metadata["geometry_kind"] = _problem.finiteVolume.PreparedGeometry().IsCartesian() ? "cartesian" : "unstructured";
        if (auto gauge = snapshot.PressureGauge())
            metadata["acm_pressure_mean"] = *gauge;
        metadata["update_policy"] = snapshot.UpdatePolicy();
        if (!latestIterate)
            metadata["nonlinear_state"] = snapshot.NonlinearState();
        metadata["state_storage"] = DescribeEquationStorage(snapshot.Means());
        if (includeReconstruction)
            metadata["reconstruction_storage"] = DescribeEquationStorage(*snapshot.Reconstruction());
        metadata["source_integration"] = snapshot.SourceStrang() ? "strang" : "coupled";
        auto archive = CaptureArchive(*this, mpi);
        std::optional<PreparedCheckpoint> result;
        MPI::LocalStage(mpi, [&]
                        {
            auto ids = CellIds(*this);
            auto envelope = DescribeMesh(*this);
            envelope.activity=OversetActivity(_problem.finiteVolume);
            envelope.pressureComponents=_state.pressureComponents;
            envelope.archive = std::move(archive);
            result.emplace(PreparedCheckpoint(std::move(snapshot), std::move(metadata), std::move(ids),
                           std::move(envelope), std::move(communication), detached, {}, _execution.ComputeStream().Context(), staging));
            if (_statistics && !latestIterate)
            {
                auto stats = _statistics->Archive();
                result->AttachStatistics(std::move(stats.first), std::move(stats.second));
            } });
        return std::move(*result);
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
        if (auto gauge = acceptedSnapshot.PressureGauge())
            metadata["acm_pressure_mean"] = *gauge;
        const auto context = _execution.ComputeStream().Context();
        detach |= acceptedSnapshot.Means().Device() != Runtime::Device::Host();
        PreparedCheckpoint::InternalFields internal;
        auto archive = CaptureArchive(*this, mpi);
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
            auto envelope = DescribeMesh(*this);
            envelope.activity=OversetActivity(_problem.finiteVolume);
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
