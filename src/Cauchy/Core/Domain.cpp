#include "Cauchy/IO/OutputStaging.hpp"
#include "Cauchy/Core/Domain.hpp"
#include "Cauchy/Core/HistoryBatch.hpp"
#include "Cauchy/Core/NumericalFailure.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "Cauchy/Core/StageCoordinator.hpp"
#include "Cauchy/Core/StepResult.hpp"
#include "Cauchy/Core/OperatorSchedule.hpp"
#include "Cauchy/State/CPU/FieldKernels.hpp"
#include "Cauchy/State/CPU/StatePropertiesKernels.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "Cauchy/Physics/PointProperties.hpp"
#include "Cauchy/Input/StateInput.hpp"
#include "Cauchy/Operators/Source/ChemicalSource.hpp"
#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"
#include "Cauchy/Core/ImmersedExecution.hpp"
#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/Discretization/SpatialBatch.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    Domain::Domain(std::string name, ssp<Geom::UnstructuredMesh> mesh, const DomainSettings &settings, const TimeSettings &time,
                   Diagnostics::SetupProgress progress)
        : Domain(std::move(name), PrepareUnstructuredDomainGeometry(mesh, mesh ? mesh->getMPI().comm : MPI_COMM_NULL, settings.implicit.collectiveChecks),
                 settings, time, std::move(progress)) {}
    DNDS_LOCAL_OPERATOR bool Domain::LocalAdmissible(const EquationDofs &state) const
    {
        DNDS_assert(_problem.admissibility);
        if (!_execution.meanCheck)
            _execution.meanCheck.emplace(_problem.finiteVolume.Metrics(), *_problem.admissibility, _execution.ComputeStream().Context());
        return bool(_execution.meanCheck->Evaluate({_execution.Engine(), _execution.ComputeStream()}, state));
    }

    bool Domain::RefreshDerived(DerivedFields &fields, bool onlyIfStale) const
    {
        fields.ValidateFor(_problem.finiteVolume.Metrics());
        const auto &workers = _execution.ChemicalWorkers();
        return workers ? RefreshDerivedFields(_state.accepted, _problem.equation, fields, workers->Acquire(), onlyIfStale)
                       : RefreshDerivedFields(_state.accepted, _problem.equation, fields, onlyIfStale);
    }
    DNDS_LOCAL_OPERATOR int Domain::StepAdmission(real dt) const
    {
        if (_state.internalResume)
            return _state.timeStepper && (_steady || dt == _state.trialDt);
        if (_statistics && !_problem.finiteVolume.PreparedGeometry().IsCurrent())
            return -1;
        if (!std::isfinite(dt) || dt <= 0 || (!_steady && (!std::isfinite(_state.time + dt) || _state.time + dt <= _state.time)))
            return 0;
        return LocalAdmissible(_state.accepted) ? 1 : -2;
    }

    void Domain::InvalidateAcceptedObservation()
    {
        _acceptedFlux.reset();
        _problem.finiteVolume.InvalidateSpatialObservation(*_execution.workspace);
    }

    void Domain::BeginTrial(real dt)
    {
        InvalidateAcceptedObservation();
        _state.separateInitial = _sourceStrang || _problem.finiteVolume.HasRANSWallFunctionTargets();
        // Owned read scopes may coexist with a retained accepted-state reader.
        // Observe the admitted compute prefix and queue both copies on that lane.
        // Trial initialization is an explicit publication boundary before the
        // method may take immediate reconstruction/history reservations.
        {
            _execution.ComputeStream().Record().WaitHost();
            EquationDofOperations::Copy(_execution.Engine(), _execution.ComputeStream(), _state.trial, _state.accepted);
            // Establish the constraints on the new trial before taking any
            // immutable time-history or rate bindings. A fresh checkpoint may
            // have been written with a different wall-function setup.
            _problem.finiteVolume.ApplyRANSWallFunction(_execution.Engine(), _execution.ComputeStream(),
                                                        _state.trial, _state.time);
            EquationDofOperations::Copy(_execution.Engine(), _execution.ComputeStream(), _state.initial, _state.trial);
            _execution.ComputeStream().Record().WaitHost();
        }
        _lastFallbacks = 0;
        _lastAlpha = _lastBeta = 1;
        _lastAlphaCells = _lastBetaCells = 0;
        _lastCharacteristicFallbacks = 0;
        _state.trialEpoch = _state.epoch;
        _state.trialDt = _steady ? 0 : dt;
        _state.trialEpoch.trial = ++_state.nextTrial;
        // Both time drivers use the same whole-step rollback policy.
        PreserveReconstructionGuess();
        if (_sourceStrang)
        {
            ChemicalHalfStep(_state.accepted, _state.trial, .5 * dt);
            {
                EquationDofOperations::Copy(_execution.Engine(), _execution.ComputeStream(), _state.initial, _state.trial);
                _execution.ComputeStream().Record().WaitHost();
            }
            // Euler's physical split does not reuse multistep transport
            // history across source jumps. Accepted split history is empty.
            if (_state.timeStepper)
                _state.timeStepper->ResetHistory();
        }
    }
    void Domain::ChemicalHalfStep(const EquationDofs &input, EquationDofs &output, real dt)
    {
        {
            _execution.ComputeStream().Record().WaitHost();
            const auto &workers = _execution.ChemicalWorkers();
            DNDS_check_throw_info(_problem.equation.HasMixture() && workers, "chemical source step requires its explicit mixture worker");
            AdvanceChemicalSource(_problem.finiteVolume.Metrics(), _problem.equation, input, output, *workers, dt, _reactorControls);
        }
    }
    StepResult Domain::FinishChemicalStep()
    {
        if (!_sourceStrang)
            return {};
        // The transport method has finished using its initial state. Reuse
        // that allocation as a distinct source output, then copy into trial.
        ChemicalHalfStep(_state.trial, _state.initial, .5 * _state.trialDt);
        {
            EquationDofOperations::Copy(_execution.Engine(), _execution.ComputeStream(), _state.trial, _state.initial);
            _execution.ComputeStream().Record().WaitHost();
        }
        if (!LocalAdmissible(_state.trial))
            return StepResult::Rejected("chemical source candidate is inadmissible");
        return {};
    }
    void Domain::InheritAcceptedControls(const Domain &source)
    {
        _state.epoch = _state.trialEpoch = source._state.epoch;
        _state.time = _state.trialTime = source._state.time;
        _state.nextTrial = source._state.nextTrial;
        _state.lastAcceptedDt = source._state.lastAcceptedDt;
        _progressObserver = source._progressObserver;
        _stateBoundsHistoryInterval = source._stateBoundsHistoryInterval;
        _boundaryFluxHistoryInterval = source._boundaryFluxHistoryInterval;
        _boundaryFluxZones = source._boundaryFluxZones;
        _reportReconstructionPositivity = source._reportReconstructionPositivity;
        _quiescentObserver = source._quiescentObserver;
        _lastImplicit = source._lastImplicit;
        PublishImplicitSettings(source._implicitControls);
    }

    int Domain::GroupNumber() const
    {
        return _state.timeStepper ? _state.timeStepper->GroupNumber() : 3;
    }
    BoundaryInputs Domain::RetainInterfaceInput(const BoundaryInputs &input, int coupledStage) const
    {
        if (coupledStage >= 0 && _state.stageGroup && _state.stageGroup->coupledStages == 2)
            return _problem.finiteVolume.FreezeBoundaryInputs(input, _execution.ComputeStream());
        return input;
    }
    void Domain::BindInterfaceInputs(const BoundaryInputs &input, int coupledStage)
    {
        PrepareInterfaceReceiver(coupledStage)(RetainInterfaceInput(input, coupledStage));
    }
    OptionalRef<EquationDofs> Domain::BeginTrialState(real dt)
    {
        // An exact restart already owns the restored trial. Keep ownership
        // continuously, including between groups and after PrepareStep.
        auto claim = _state.internalResume ? _stepClaim : _trialSlot.Acquire();
        DNDS_check_throw_info(claim && !_state.coordinatedPrepared, "domain step already in progress");
        OptionalRef<EquationDofs> result;
        _execution.Context().ClearEvaluationDependency();
        if (_state.internalResume)
        {
            DNDS_check_throw_info((_steady || dt == _state.trialDt) && _state.timeStepper,
                                  "exact internal resume requires its stored physical dt");
            _state.coordinatedStage = _state.timeStepper->ActiveGroup().stage;
        }
        else
        {
            BeginTrial(dt);
            _problem.finiteVolume.BeginLimitedVRStage(*_state.reconstruction);
            _state.coordinatedStage = 0;
            if (_state.timeStepper)
                if (auto *rate = _state.timeStepper->PrepareBeginStep(_state.initial, _state.trial, _state.time, dt, _steady))
                    result.Emplace(*rate);
        }
        _lastImplicit.clear();
        _lastCoupledIterations = 0;
        _lastCoupledTargetRatio = 0;
        _state.coordinatedPrepared = false;
        _state.stageGroup.reset();
        for (auto &input : _execution.interfaces->coupled)
            input.reset();
        _stepClaim = std::move(claim);
        return result;
    }
    InterfaceDonorPublication
    Domain::PublishCoupledInterfaceDonor(int coupledStage, bool reconstructed) const
    {
        DNDS_check_throw_info(_state.stageGroup && _state.stageGroup->coupledStages == 2 &&
                                  (coupledStage == 0 || coupledStage == 1) &&
                                  _coupledMiddle,
                              "invalid coupled interface publication");
        const auto &state = _state.timeStepper->GroupState(
            *_state.stageGroup, _state.trial, coupledStage);
        auto &reconstruction = coupledStage == 0 ? *_coupledMiddle->state
                                                 : *_state.reconstruction;
        return _problem.finiteVolume.PublishInterfaceDonor(
            state, reconstruction, *_execution.workspace, reconstructed);
    }
    void Domain::ActivateCoupledInterface(int coupledStage)
    {
        DNDS_check_throw_info(coupledStage == 0 || coupledStage == 1,
                              "invalid coupled interface activation");
        const auto &input =
            _execution.interfaces->coupled[size_t(coupledStage)];
        if (_problem.finiteVolume.HasInterfaces())
            DNDS_check_throw_info(input,
                                  "coupled stage has no frozen interface packet");
        if (!input)
            return;
        BindInterfaceInputs(*input);
        if (coupledStage == 0 && _coupledMiddle &&
            _coupledMiddle->bindBoundary)
            _coupledMiddle->bindBoundary(*input);
    }
    DomainStageGroup Domain::DescribeStage()
    {
        _execution.Context().ClearEvaluationDependency();
        DNDS_check_throw_info(
            _stepClaim && _state.coordinatedStage < GroupNumber() &&
                !_state.coordinatedPrepared && !_state.trialReady,
            "domain group is out of order");
        _state.coordinatedPrepared = true;
        DomainStageGroup group;
        group.stage = _state.coordinatedStage;
        _state.trialEpoch.stage = group.stage;
        _state.trialEpoch.coupledStage = 0;
        if (_state.timeStepper)
        {
            _state.stageGroup.emplace(
                _state.internalResume ? _state.timeStepper->ActiveGroup()
                                      : _state.timeStepper->PrepareGroup(_state.trial));
            const auto &prepared = *_state.stageGroup;
            group.coupledStages = prepared.coupledStages;
            group.implicit = prepared.implicit;
            group.times = prepared.times;
        }
        else
        {
            static constexpr real times[]{0, 1, .5};
            group.times[0] = _state.time + times[group.stage] * _state.trialDt;
        }
        return group;
    }

    void Domain::SeedStage(const DomainStageGroup &group)
    {
        if (group.coupledStages == 2)
            SeedMiddle(_state.internalResume);
        if (!_state.internalResume)
        {
            // Single-stage guesses and explicit stages need the wall targets
            // at their evaluation time. The initial trial is already projected
            // at the start time. DITR seeds both coupled guesses at that time
            // and projects each correction at its own stage time.
            if (group.coupledStages == 1 && group.times[0] != _state.time)
                _problem.finiteVolume.ApplyRANSWallFunction(_execution.Engine(), _execution.ComputeStream(),
                                                            _state.trial, group.times[0]);
            const auto *op = _immersed && _immersed->alternate ? &*_immersed->alternate : nullptr;
            if (op)
                op->volume.BeginLimitedVRStage(*op->reconstruction);
            if (!op || group.coupledStages == 2)
                _problem.finiteVolume.BeginLimitedVRStage(*_state.reconstruction);
            if (!op && group.coupledStages == 2)
                _problem.finiteVolume.BeginLimitedVRStage(*_coupledMiddle->state);
        }
    }

    std::optional<NonlinearSession> Domain::PrepareGroupSolve()
    {
        DNDS_check_throw_info(_state.coordinatedPrepared,
                              "domain group was not prepared");
        if (!_state.stageGroup || !_state.stageGroup->implicit)
            return std::nullopt;
        if (_state.stageGroup->coupledStages == 2)
            return CreateCoupledNonlinearSession(_state.internalResume);
        const auto equation = _state.timeStepper->PrepareEquation(
            *_state.stageGroup, _state.trial, 0);
        const auto &coefficients = equation.coefficients;
        _state.progressTime = coefficients.time;
        SetTimeStage(_state.stageGroup->stage);
        auto control = ProgressControl();
        control.resume = _state.internalResume;
        // Each completed stage already holds the maximum over its predecessors.
        // BeginStep clears the reports for a new attempt, and internal resume
        // restores this same reference from the saved nonlinear cursor.
        if (!control.resume && _implicitControls.residualReference == "stepRunningMaximum" && !_lastImplicit.empty())
            control.precedingStageResidualMax = _lastImplicit.back().referenceResidual;
        if (auto rate = _state.timeStepper->ImplicitStageRate(*_state.stageGroup, _state.trial))
            control.quiescent = [this, rate, observer = std::move(control.quiescent)](const NonlinearSolveState &cursor)
            {
                if (cursor.terminal)
                {
                    const auto *op = _immersed && _immersed->alternate ? &*_immersed->alternate : nullptr;
                    const auto residual = op ? op->volume.LastSpatialResidual(*op->workspace) : _problem.finiteVolume.LastSpatialResidual(*_execution.workspace);
                    DNDS_check_throw_info(residual, "terminal DIRK observation lacks its finest spatial residual");
                    StageSolver(_state.stageGroup->stage).StoreSpatialRate(*residual, *rate);
                }
                if (observer)
                    observer(cursor);
            };
        return _execution.multigrid
                   ? _execution.multigrid->PrepareSolve(
                         *_execution.nonlinearSetup, equation.resOther,
                         coefficients.inverseDt, coefficients.rhsScale,
                         coefficients.time, _state.stageGroup->stage,
                         std::move(control))
                   : StageSolver(_state.stageGroup->stage).PrepareSolve(*_execution.nonlinearSetup, equation.state, equation.resOther, coefficients.inverseDt, coefficients.rhsScale, coefficients.time, _state.stageGroup->stage, std::move(control));
    }

    StepResult Domain::FinishGroupSolve(NonlinearSession &session)
    {
        DNDS_check_throw_info(_state.stageGroup && session.Complete(),
                              "domain nonlinear group is incomplete");
        _state.timeStepper->ValidateGroup(*_state.stageGroup, _state.trial);
        if (_state.stageGroup->coupledStages == 2)
        {
            _lastCoupledIterations = session.Report().iterations;
            _lastCoupledTargetRatio = session.Report().residualTargetRatio;
        }
        if (!RecordImplicitStage(session.Report()))
        {
            // Failure-only diagnostics survive the common stage-group entry.
            // Numerical rejection leaves accepted state/history untouched;
            // reporting requires no extra reduction or exception recovery.
            const auto &last = session.Report();
            const Json details{
                {"method", _state.timeStepper->Method()}, {"steady", _steady}, {"stage", _state.stageGroup->stage}, {"dt", _steady ? 0 : _state.trialDt}, {"coupled_iterations", _lastCoupledIterations}, {"coupled_target_ratio", _lastCoupledTargetRatio}, {"last_solve_converged", last.converged}, {"nonlinear_iterations", last.iterations}, {"linear_iterations", last.linearIterations}, {"pseudo_cfl", last.pseudoCFL}, {"initial_residual", last.initialResidual}, {"reference_residual", last.referenceResidual}, {"residual_target_ratio", last.residualTargetRatio}, {"last_residual", last.residual}, {"vr_sweeps", last.reconstructionIterations}, {"vr_relative_update", last.reconstructionRelativeUpdate}};
            return StepResult::Rejected(
                "implicit stage group reached its correction cap; accepted state/history unchanged; " + details.dump());
        }
        return {};
    }

    StepResult Domain::FinishStageState()
    {
        DNDS_check_throw_info(_state.coordinatedPrepared, "no prepared domain group to complete");
        // The coordinator has published any DIRK rate, including its
        // immersed extension. CompleteGroup still checks both bindings.
        if (_state.timeStepper)
            _state.timeStepper->CompleteGroup(*_state.stageGroup, _state.trial, [](auto &, auto &, real, int) {});
        _state.coordinatedPrepared = false;
        _state.internalResume = false;
        _state.stageGroup.reset();
        if (++_state.coordinatedStage == GroupNumber())
        {
            if (auto chem = FinishChemicalStep(); !chem)
                return chem;
            const real candidateTime = _steady ? _state.time : _state.time + _state.trialDt;
            if (_problem.finiteVolume.HasRANSWallFunctionTargets())
                _problem.finiteVolume.ApplyRANSWallFunction(_execution.Engine(), _execution.ComputeStream(),
                                                            _state.trial, candidateTime);
            if (!LocalAdmissible(_state.trial))
                return StepResult::Rejected("coordinated candidate is inadmissible");
            _state.trialTime = candidateTime;
            _state.trialReady = true;
        }
        return {};
    }
    void Domain::CommitReserved(EquationDofs::WriteScope &destination, EquationDofs::ReadScope &source)
    {
        // Simulation reserved every domain's destination/source and agreed
        // readiness globally before entering this publication. No state-field
        // allocation occurs here; backend launch/descriptor bookkeeping may.
        EquationDofOperations::CopyReserved(_execution.Engine(), _execution.ComputeStream(),
                                            _state.accepted, _state.trial, destination, source);
        _state.time = _state.trialTime;
        _state.epoch = _state.trialEpoch;
        ++_state.epoch.acceptedStep;
        _state.epoch.stage = 0;
        _state.epoch.coupledStage = 0;
        _state.trialReady = _state.restoreReconstruction = false;
        if (_state.timeStepper)
        {
            _state.timeStepper->Commit();
            if (_sourceStrang)
                _state.timeStepper->ResetHistory();
        }
        _state.lastAcceptedDt = _state.trialDt;
        PublishFluxOrigin(true);
        _stepClaim.reset();
    }
    const EquationDofs &Domain::Residual()
    {
        return StageCoordinator::ResidualSingle(*this);
    }
    void Domain::PrepareStateBounds()
    {
        if (!_execution.stateDiagnostics)
            _execution.stateDiagnostics.emplace(_problem.finiteVolume.Metrics(), _problem.equation,
                                                _execution.ComputeStream().Context(), _execution.ChemicalWorkers());
        _execution.stateDiagnostics->PrepareBounds();
    }
    void Domain::SampleHistory(HistorySample &row, bool bounds, OptionalRef<const DomainSettings> profile)
    {
        auto &exec = _execution;
        exec.ComputeStream().Record().WaitHost();
        row.member = true;
        auto &state = _state.accepted;
        const auto &fv = Discretization();
        const auto rhs = fv.LastSpatialResidual(*exec.workspace);
        if (!exec.stateDiagnostics)
            exec.stateDiagnostics.emplace(fv.Metrics(), _problem.equation, exec.ComputeStream().Context(),
                                          exec.ChemicalWorkers());
        auto &v = row.diagnostics;
        v = exec.stateDiagnostics->Evaluate({exec.Engine(), exec.ComputeStream()}, state, rhs ? *rhs : state);
        row.residualAvailable = bool(rhs);
        v[8] = fv.LastReconstructionIterations(*exec.workspace);
        v[9] = fv.LastReconstructionUpdate(*exec.workspace);
        if (bounds)
            row.bounds = LocalStateBounds(false);
        if (profile)
        {
            if (!exec.flowError)
                exec.flowError.emplace(fv, exec.ComputeStream().Context());
            const auto partial = exec.flowError->Local(exec.Engine(), exec.ComputeStream(), state,
                                                       profile->initialProfile, profile->initialPrimitive, Time());
            // Only density is requested by the history schema.
            for (int k = 0; k < 3; ++k)
                v[10 + k] = partial.errors[k][0];
            row.volume = partial.volume;
        }
    }

    std::vector<real> Domain::LocalStateBounds(bool trial)
    {
        if (trial && _immersed && _immersed->alternate && _state.stageGroup && _state.stageGroup->coupledStages == 1)
        {
            const auto &fv = _immersed->alternate->volume;
            StateDiagnostics diagnostics(fv.Metrics(), _problem.equation, _execution.ComputeStream().Context(),
                                         _execution.ChemicalWorkers());
            diagnostics.PrepareBounds();
            return diagnostics.LocalBounds({_execution.Engine(), _execution.ComputeStream()}, _state.trial);
        }
        PrepareStateBounds();
        return _execution.stateDiagnostics->LocalBounds({_execution.Engine(), _execution.ComputeStream()}, trial ? _state.trial : _state.accepted);
    }

    std::vector<real> Domain::MeasureStateBounds(bool trial)
    {
        return HistoryBatch::BoundsSingle(*this, trial);
    }
    std::vector<BoundaryFluxIntegral> Domain::LocalBoundaryFluxes(const std::vector<int> &zones)
    {
        if (zones.empty())
            return {};
        _execution.ComputeStream().Record().WaitHost();
        if (_immersed && _immersed->alternate && _state.stageGroup && _state.stageGroup->coupledStages == 1)
            return _immersed->alternate->volume.LocalBoundaryFluxIntegrals(*_immersed->alternate->workspace, zones, _execution.ComputeStream());
        return _problem.finiteVolume.LocalBoundaryFluxIntegrals(*_execution.workspace, zones, _execution.ComputeStream());
    }

    std::vector<BoundaryFluxIntegral> Domain::MeasureBoundaryFluxes(const std::vector<int> &zones)
    {
        return HistoryBatch::FluxesSingle(*this, zones);
    }

    std::array<real, 14> Domain::Diagnostics(const DomainSettings &settings, const std::vector<int> &forceZones)
    {
        return HistoryBatch::Single(*this, settings, forceZones);
    }
    void Domain::WriteVisualization(const std::string &prefix, int hdfDeflateLevel)
    {
        PrepareVisualization(hdfDeflateLevel).Write(prefix, _problem.finiteVolume.Metrics().Communication());
    }
    PreparedVisualization Domain::PrepareVisualization(int hdfDeflateLevel)
    {
        PrepareEndpointOutput();
        OutputStaging staging;
        return HistoryBatch::CaptureSingle(*this, hdfDeflateLevel, staging, false);
    }
    bool Domain::EndpointTraceCurrent() const
    {
        const auto &work = *_execution.workspace;
        const auto &reconstruction = *_state.reconstruction;
        if (!work.boundaryMomentumCurrent || !work.rhsState ||
            !work.rhsState->Current(_state.trial, work.incoming, _state.time))
            return false;
        for (index f = 0; f < _state.accepted.PhysicalFieldNumber(); ++f)
            if (_fluxMeanEpochs[f] != _state.accepted.PhysicalField(f).Owned().MutationEpoch())
                return false;
        if (!_observedWarmEpochs.empty())
        {
            if (!reconstruction.coefficients || reconstruction.FinalizedCurrent())
                return false;
            const auto &warm = reconstruction.WarmValues();
            for (index f = 0; f < warm.PhysicalFieldNumber(); ++f)
                if (_observedWarmEpochs[size_t(f)] != warm.PhysicalField(f).Owned().MutationEpoch())
                    return false;
            return true;
        }
        return !reconstruction.coefficients ||
               (reconstruction.FinalizedCurrent() && work.rhsCoefficients &&
                work.rhsCoefficients->Current(reconstruction.FinalizedValues()) &&
                (!work.rhsUnlimitedViscousCoefficients ||
                 work.rhsUnlimitedViscousCoefficients->Current(reconstruction.WarmValues())));
    }

    void Domain::PrepareEndpointOutput()
    {
        if (!_stepClaim && _execution.workspace->captureBoundaryFlux)
            EnsureEndpointFlux();
    }

    void Domain::EnsureEndpointFlux(bool forceOnly)
    {
        auto &work = *_execution.workspace;
        if (!forceOnly && !work.captureBoundaryFlux)
            return;
        HistoryBatch::PrepareSingle(*this);
    }

    void Domain::PublishEndpointFlux()
    {
        PublishFluxOrigin(false);
        if (!_state.reconstruction->FinalizedCurrent())
        {
            const auto &warm = _state.reconstruction->WarmValues();
            for (index f = 0; f < warm.PhysicalFieldNumber(); ++f)
                _observedWarmEpochs.push_back(warm.PhysicalField(f).Owned().MutationEpoch());
        }
    }

    void Domain::PublishFluxOrigin(bool fromTrial)
    {
        _observedWarmEpochs.clear();
        if (fromTrial)
            _acceptedFlux = VisualizationFluxOrigin(true);
        else if (auto time = _problem.finiteVolume.LastBoundaryFluxTime(*_execution.workspace))
            _acceptedFlux = BoundaryFluxOrigin{_state.epoch, -1, *time};
        // Momentum-only and physical wall observations use the same epochs
        // even when no full boundary-flux array is allocated.
        for (index f = 0; f < _state.accepted.PhysicalFieldNumber(); ++f)
            _fluxMeanEpochs[f] = _state.accepted.PhysicalField(f).Owned().MutationEpoch();
    }
    std::optional<BoundaryFluxOrigin> Domain::VisualizationFluxOrigin(bool internal) const
    {
        const auto time = _problem.finiteVolume.LastBoundaryFluxTime(*_execution.workspace);
        if (!time || internal != bool(_stepClaim))
            return {};
        if (internal)
        {
            index iteration = -1;
            if (_state.timeStepper)
                iteration = _state.timeStepper->Method() == "ditr" ? _state.coupledNonlinear->iteration
                                                                   : _execution.implicit->State().iteration;
            return BoundaryFluxOrigin{_state.trialEpoch, iteration, *time};
        }
        if (!_acceptedFlux || _acceptedFlux->epoch.trial != _state.epoch.trial ||
            _acceptedFlux->evaluationTime != *time || *time != _state.time || !EndpointTraceCurrent())
            return {};
        return _acceptedFlux;
    }
    void Domain::WriteInternalVisualization(const std::string &prefix, int hdfDeflateLevel)
    {
        OutputStaging staging;
        CaptureInternalVisualization(hdfDeflateLevel, staging).Write(prefix, _problem.finiteVolume.Metrics().Communication());
    }
    PreparedVisualization Domain::CaptureInternalVisualization(int hdfDeflateLevel, OutputStaging &staging)
    {
        return HistoryBatch::CaptureSingle(*this, hdfDeflateLevel, staging, true);
    }
    DomainStateSnapshot Domain::CaptureStateSnapshot(
        bool includeReconstruction) const
    {
        return DomainStateSnapshot(*this, includeReconstruction);
    }
}
