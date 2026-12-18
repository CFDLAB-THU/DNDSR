#include "Cauchy/IO/OutputStaging.hpp"
#include "Cauchy/Core/Domain.hpp"
#include "Cauchy/Core/NumericalFailure.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "Cauchy/Core/StepResult.hpp"
#include "Cauchy/Core/OperatorSchedule.hpp"
#include "Cauchy/State/CPU/FieldKernels.hpp"
#include "Cauchy/State/CPU/StatePropertiesKernels.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "Cauchy/Physics/PointProperties.hpp"
#include "Cauchy/Input/StateInput.hpp"
#include "Cauchy/Operators/Source/ChemicalSource.hpp"
#include "Cauchy/Implicit/NonlinearOperators.hpp"
#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"
#include "Cauchy/Core/ImmersedExecution.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    namespace
    {
        DomainSettings SpatialSettings(const DomainSettings &settings, const TimeSettings &time)
        {
            time.ValidateSourceIntegration();
            auto result = settings;
            if (time.sourceSplitting == "strang" && settings.equation.source == "chemical")
                result.equation.source = "none";
            return result;
        }
        PhysicsResources ResolveEquation(const std::string &name, const DomainSettings &settings, const PreparedDomainGeometry &geometry)
        {
            const MPIInfo mpi(geometry.Communicator());
            std::optional<PhysicsResources> setup;
            MPI::LocalStage(mpi, [&]
                            {
                geometry.Validate();
                ResolvedExecutionPlan::Resolve({{name, {0}}, settings});
                // Each numerical OMP worker needs an exclusive thermochemical
                // context. Ordered engine lanes reuse this bounded team rather
                // than cloning again for every engine thread or point.
                setup.emplace(PhysicsResources::Resolve(settings.equation, OMP::DistributedThreads()));
                index width = 0;
                for (const auto &block : setup->equation.Schema().blocks) width += index(block.components.size());
                settings.implicit.ValidateComponents(width);
                setup->equation.Schema().ResolveComponents(settings.implicit.ResolveResidualComponents(setup->equation.IsACM()));
                for (const auto &term : settings.implicit.convergenceConditions)
                    setup->equation.Schema().ResolveComponents(term.components); });
            return std::move(*setup);
        }
        ResolvedPhysicalInputs ResolveInputs(const DomainSettings &settings, const PhysicsResources &setup, const MPIInfo &mpi)
        {
            std::optional<ResolvedPhysicalInputs> result;
            MPI::LocalStage(mpi, [&]
                            {
                settings.execution.ValidateMPIThreadSupport(MPI::GetMPIThreadLevel());
                result = ResolvePhysicalStateInputs(settings, setup.equation, setup.workers); });
            return std::move(*result);
        }
    }
    Domain::Domain(std::string name, ssp<Geom::UnstructuredMesh> mesh, const DomainSettings &settings, const TimeSettings &time,
                   Diagnostics::SetupProgress progress)
        : Domain(std::move(name), PrepareUnstructuredDomainGeometry(mesh, mesh ? mesh->getMPI().comm : MPI_COMM_NULL, settings.implicit.collectiveChecks),
                 settings, time, std::move(progress)) {}
    Domain::Domain(std::string name, PreparedDomainGeometry geometry, const DomainSettings &settings, const TimeSettings &time,
                   Diagnostics::SetupProgress progress)
        : Domain(name, geometry, settings, time, ResolveEquation(name, settings, geometry), std::move(progress)) {}
    Domain::Domain(std::string name, PreparedDomainGeometry geometry, const DomainSettings &settings, const TimeSettings &time, PhysicsResources setup,
                   Diagnostics::SetupProgress progress)
        : Domain(name, geometry, ResolveInputs(settings, setup, MPIInfo(geometry.Communicator())), time, setup, std::move(progress)) {}
    Domain::Domain(std::string name, PreparedDomainGeometry geometry, const ResolvedPhysicalInputs &inputs, const TimeSettings &time, PhysicsResources setup,
                   Diagnostics::SetupProgress progress)
        : _problem(std::move(name), std::move(geometry), inputs.settings, time,
                   std::move(setup.equation), progress),
          _state(_problem, inputs.settings, setup.workers,
                 inputs.initialConservative, progress),
          _execution(_problem, _state, inputs.settings.execution,
                     std::move(setup.workers), progress),
          _timeSettings(time)
    {
        auto setupStage = progress.Stage("implicit/setup");
        // All spatial operators, including coarse FAS and approximate
        // Jacobians, see the same source-free transport profile when splitting.
        // Physical config/material metadata still describe the chemical PDE.
        const auto settings = SpatialSettings(inputs.settings, time);
        _sourceStrang = time.sourceSplitting == "strang" && inputs.settings.equation.source == "chemical";
        _state.exactReconstructionRollback = time.exactReconstructionRollback;
        _reactorControls = time.reactor;
        _positivity = settings.numerics.positivity;
        _state.accepted.RequireSchema(_problem.equation.Schema());
        _fluxMeanEpochs.resize(_state.accepted.PhysicalFieldNumber());
        DNDS_check_throw_info(_problem.finiteVolume.Metrics().Dimension() == settings.mesh.dimension, "Cauchy config/mesh dimension differs");
        _problem.admissibility.emplace(_problem.finiteVolume.PrepareAdmissibility(_execution.ChemicalWorkers()));
        // A frozen interface trace supplies pressure during the local solve.
        // Simulation validates the reference across domains before the first exchange.
        if (_problem.equation.IsACM() && !settings.connectedPressure && !_problem.finiteVolume.HasPressureBoundary() && !_problem.finiteVolume.HasInterfaces())
        {
            auto &engine = _execution.Engine();
            const auto &lane = _execution.ComputeStream();
            const NonlinearOperators operators(_problem.finiteVolume.Metrics(), *_problem.admissibility, lane.Context(), _problem.finiteVolume.Reductions());
            const auto requested = settings.equation.acmPressureMean;
            _state.pressureGauge = std::make_shared<real>(requested ? *requested : operators.PressureMean(engine, lane, _state.accepted));
            if (requested)
            {
                operators.ProjectPressureMean(engine, lane, _state.accepted, *requested);
                EquationDofOperations::Copy(engine, lane, _state.trial, _state.accepted);
            }
        }
        if (_problem.finiteVolume.HasRANSWallFunctionTargets())
            _problem.finiteVolume.ApplyRANSWallFunction(_execution.Engine(), _execution.ComputeStream(),
                                                        _state.accepted, _state.time);
        DNDS_check_throw_info(Admissible(_state.accepted), "Cauchy initial means violate density or minimum-temperature internal-energy bounds");
        ConfigureTimeStep(time, settings.implicit.positivity.compressionPower);
        InitializeImplicit(settings, time);
        InitializeStatistics();
    }
    bool Domain::Admissible(const EquationDofs &state) const
    {
        try
        {
            DNDS_assert(_problem.admissibility);
            int valid = 0;
            _problem.finiteVolume.Reductions().LocalStage([&]
                                                          {
                if (!_execution.meanCheck)
                    _execution.meanCheck.emplace(_problem.finiteVolume.Metrics(), *_problem.admissibility,
                                                 _execution.ComputeStream().Context());
                valid = bool(_execution.meanCheck->Evaluate(_execution.Engine(), _execution.ComputeStream(), state)); });
            return _problem.finiteVolume.Reductions().Value<Runtime::Reduction::Min>(valid);
        }
        catch (...)
        {
            MPI::AbortIfSolverFailure("Cauchy domain operation failed");
            throw;
        }
    }
    bool Domain::RefreshDerived(DerivedFields &fields, bool onlyIfStale) const
    {
        fields.ValidateFor(_problem.finiteVolume.Metrics());
        const auto &workers = _execution.ChemicalWorkers();
        return workers ? RefreshDerivedFields(_state.accepted, _problem.equation, fields, workers->Acquire(), onlyIfStale)
                       : RefreshDerivedFields(_state.accepted, _problem.equation, fields, onlyIfStale);
    }
    real Domain::StableStep(real cfl) const
    {
        AuxiliaryInputs inputs;
        if (_execution.interfaces->active)
            inputs.boundary.Emplace(*_execution.interfaces->active);
        if (!_execution.timeAuxiliary)
        {
            AuxiliaryRequest request;
            request.meanThermodynamics = request.cellSpectralSum = true;
            std::optional<AuxiliaryValues> prepared;
            _problem.finiteVolume.Reductions().LocalStage([&]
                                                          { prepared.emplace(_problem.finiteVolume.BuildAuxiliaryValues(request)); });
            std::vector<R::TransferBinding> halos;
            for (index iField = 0; iField < _state.accepted.PhysicalFieldNumber(); ++iField)
            {
                auto input = _state.accepted.PhysicalField(iField);
                halos.push_back(_problem.finiteVolume.BindHalo(input));
            }
            _execution.timeMeanHalo = std::move(halos);
            _execution.timeAuxiliary = std::move(prepared);
        }
        if (_problem.equation.HasRANS() && _problem.equation.RANS().ComponentNumber() == 2)
        {
            auto state = _state.accepted.NumericAlias();
            if (!_execution.timeMeanGradients)
                _execution.timeMeanGradients.emplace(_problem.finiteVolume.BuildMeanGradients(state));
            _problem.finiteVolume.PrepareAuxValues(state, *_execution.timeAuxiliary, *_execution.timeMeanGradients,
                                                   _execution.Engine(), _execution.ComputeStream(), _execution.CommunicationStream(), _state.time,
                                                   _execution.ChemicalWorkers(), inputs);
        }
        else
        {
            OperatorSchedule schedule(_execution.Engine(), _execution.ComputeStream(), _execution.CommunicationStream(),
                                      _problem.finiteVolume.Settings().execution.overlap);
            auto transfers = schedule.BeginAfterCompute(_execution.timeMeanHalo);
            auto preparation = _problem.finiteVolume.BeginAuxValues(_state.accepted, *_execution.timeAuxiliary,
                                                                    _state.time, _execution.ChemicalWorkers(), inputs);
            if (schedule.RunsCoreSeparately())
                preparation.Apply(_execution.Engine(), _execution.ComputeStream(), CFV::ReconstructionRegion::Core);
            schedule.Await(transfers);
            preparation.Apply(_execution.Engine(), _execution.ComputeStream(), schedule.DependentRegion());
            schedule.Join();
            preparation.Finish(*_execution.timeAuxiliary);
        }
        real local = 0;
        _problem.finiteVolume.Reductions().LocalStage([&]
                                                      {
            _problem.finiteVolume.ValidateAuxValues(_state.accepted, *_execution.timeAuxiliary, _state.time);
            DNDS_check_throw_info(_execution.timeAuxiliary->cellSpectralSum, "CFL selection requires cell spectral sums");
            if (!_execution.timeStages)
                _execution.timeStages.emplace(_problem.finiteVolume.Metrics(), _execution.ComputeStream().Context());
            local = _execution.timeStages->MinimumStableStep(_execution.Engine(), _execution.ComputeStream(),
                _execution.timeAuxiliary->cellSpectralSum->Owned(), cfl); });
        return _problem.finiteVolume.Reductions().Value<Runtime::Reduction::Min>(local);
    }
    void Domain::BeginTrial(real dt)
    {
        int valid = std::isfinite(dt) && dt > 0 && (_steady || (std::isfinite(_state.time + dt) && _state.time + dt > _state.time));
        if (_statistics && !_problem.finiteVolume.PreparedGeometry().IsCurrent())
            valid = -1;
        valid = _problem.finiteVolume.Reductions().Value<Runtime::Reduction::Min>(valid);
        DNDS_check_throw_info(valid >= 0, "statistics require a fixed mesh and hole mask");
        DNDS_check_throw_info(valid, "invalid Cauchy physical timestep");
        real min = dt, max = dt;
        min = _problem.finiteVolume.Reductions().Value<Runtime::Reduction::Min>(min);
        max = _problem.finiteVolume.Reductions().Value<Runtime::Reduction::Max>(max);
        DNDS_check_throw_info(min == max, "Cauchy timestep differs between domain ranks");
        DNDS_check_throw_info(Admissible(_state.accepted), "accepted Cauchy mean is inadmissible");
        _acceptedFlux.reset();
        _problem.finiteVolume.InvalidateSpatialObservation(*_execution.workspace);
        _state.separateInitial = _sourceStrang || _problem.finiteVolume.HasRANSWallFunctionTargets();
        // Owned read scopes may coexist with a retained accepted-state reader.
        // Drain earlier engine work, then queue both copies on the same lane.
        // Trial initialization is an explicit publication boundary before the
        // method may take immediate reconstruction/history reservations.
        _problem.finiteVolume.Reductions().LocalStage([&]
                                                      {
            _execution.Synchronize();
            EquationDofOperations::Copy(_execution.Engine(), _execution.ComputeStream(), _state.trial, _state.accepted);
            // Establish the constraints on the new trial before taking any
            // immutable time-history or rate bindings. A fresh checkpoint may
            // have been written with a different wall-function setup.
            _problem.finiteVolume.ApplyRANSWallFunction(_execution.Engine(), _execution.ComputeStream(),
                                                        _state.trial, _state.time);
            EquationDofOperations::Copy(_execution.Engine(), _execution.ComputeStream(), _state.initial, _state.trial);
            _execution.Synchronize(); });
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
            _problem.finiteVolume.Reductions().LocalStage([&]
                                                          { EquationDofOperations::Copy(_execution.Engine(), _execution.ComputeStream(), _state.initial, _state.trial);
                              _execution.Synchronize(); });
            // Euler's physical split does not reuse multistep transport
            // history across source jumps. Accepted split history is empty.
            if (_state.timeStepper)
                _state.timeStepper->ResetHistory();
        }
    }
    void Domain::ChemicalHalfStep(const EquationDofs &input, EquationDofs &output, real dt)
    {
        _problem.finiteVolume.Reductions().LocalStage([&]
                                                      {
            _execution.Synchronize();
            const auto &workers = _execution.ChemicalWorkers();
            DNDS_check_throw_info(_problem.equation.HasMixture() && workers, "chemical source step requires its explicit mixture worker");
            AdvanceChemicalSource(_problem.finiteVolume.Metrics(), _problem.equation, input, output, *workers, dt, _reactorControls); });
    }
    StepResult Domain::FinishChemicalStep()
    {
        if (!_sourceStrang)
            return {};
        // The transport method has finished using its initial state. Reuse
        // that allocation as a distinct source output, then copy into trial.
        ChemicalHalfStep(_state.trial, _state.initial, .5 * _state.trialDt);
        _problem.finiteVolume.Reductions().LocalStage([&]
                                                      { EquationDofOperations::Copy(_execution.Engine(), _execution.ComputeStream(), _state.trial, _state.initial);
                          _execution.Synchronize(); });
        if (!Admissible(_state.trial))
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
        UpdateImplicitSettings(source._implicitControls);
    }

    StepResult Domain::PrepareStep(real dt)
    {
        DNDS_check_throw_info(!_problem.finiteVolume.PreparedGeometry().Immersed(),
                              "immersed wall motion must advance through Simulation");
        DNDS_check_throw_info(!_problem.finiteVolume.HasInterfaces(),
                              "interface domains must advance through their Simulation");
        if (auto start = BeginStep(dt); !start)
            return start;
        while (HasNextGroup())
        {
            PrepareGroup();
            if (auto session = PrepareGroupSolve())
            {
                SolveNonlinear(*session);
                if (auto result = FinishGroupSolve(*session); !result)
                    return result;
            }
            else if (auto result = ApplyExplicitGroup(); !result)
                return result;
            if (auto result = CompleteGroup(); !result)
                return result;
        }
        return {};
    }
    int Domain::GroupNumber() const
    {
        return _state.timeStepper ? _state.timeStepper->GroupNumber() : 3;
    }
    void Domain::BindInterfaceInputs(const BoundaryInputs &input, int coupledStage)
    {
        PrepareInterfaceReceiver(coupledStage)(input);
    }
    StepResult Domain::BeginStep(real dt)
    {
        // An exact restart already owns the restored trial. Keep ownership
        // continuously, including between groups and after PrepareStep.
        auto claim = _state.internalResume ? _stepClaim : _trialSlot.Acquire();
        DNDS_check_throw_info(claim && !_state.coordinatedPrepared, "domain step already in progress");
        StepResult result;
        _execution.Context().ClearEvaluationDependency();
        if (_state.internalResume)
        {
            int valid = _steady || dt == _state.trialDt;
            valid = _problem.finiteVolume.Reductions().Value<Runtime::Reduction::Min>(valid);
            DNDS_check_throw_info(valid && _state.timeStepper,
                                  "exact internal resume requires its stored physical dt");
            _state.coordinatedStage = _state.timeStepper->ActiveGroup().stage;
        }
        else
        {
            BeginTrial(dt);
            _problem.finiteVolume.BeginLimitedVRStage(*_state.reconstruction);
            _state.coordinatedStage = 0;
            if (_state.timeStepper)
                _state.timeStepper->BeginStep(
                    _state.initial, _state.trial, _state.time, dt,
                    [this, &result](auto &state, auto &rate, real time, int stage)
                    {
                        EvaluateImplicitRate(state, rate, *_execution.workspace, time, stage);
                        // DITR retains the initial rate as a term in both
                        // implicit equations. DIRK checks its explicit stage
                        // through the ordinary CompleteGroup rate callback.
                        // Mapped rates already passed this check on the
                        // original equation set, before any transfer.
                        if (_algebraicRateComponent >= 0 && !_immersed)
                            result = ValidateAlgebraicRate(rate, "initial state");
                    },
                    _steady);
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
    void Domain::PrepareCoupledInterface(int coupledStage, bool reconstructed)
    {
        DNDS_check_throw_info(_state.stageGroup && _state.stageGroup->coupledStages == 2 &&
                                  (coupledStage == 0 || coupledStage == 1) &&
                                  _coupledMiddle,
                              "invalid coupled interface preparation");
        if (reconstructed)
            ActivateCoupledInterface(coupledStage);
        auto &state = _state.timeStepper->GroupState(
            *_state.stageGroup, _state.trial, coupledStage);
        auto &reconstruction = coupledStage == 0 ? *_coupledMiddle->state
                                                 : *_state.reconstruction;
        _problem.finiteVolume.Execute(
            state, reconstruction, *_execution.workspace,
            _execution.Context(),
            reconstructed
                ? FiniteVolumeEvaluation::Reconstruction(
                      _state.stageGroup->times[size_t(coupledStage)])
                : FiniteVolumeEvaluation::Sampling());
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
    DomainStageGroup Domain::PrepareGroup()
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
            PrepareGroupOperators(_state.internalResume);
        }
        else
        {
            static constexpr real times[]{0, 1, .5};
            group.times[0] = _state.time + times[group.stage] * _state.trialDt;
        }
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
        return group;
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

    StepResult Domain::ApplyExplicitGroup()
    {
        DNDS_check_throw_info(_state.coordinatedPrepared &&
                                  (!_state.stageGroup || !_state.stageGroup->implicit),
                              "domain group is not explicit");
        if (_state.stageGroup)
            return {}; // The DIRK method prepared this explicit stage's state.
        static constexpr real history[]{0, .75, 1. / 3};
        static constexpr real weight[]{1, .25, 2. / 3}, times[]{0, 1, .5};
        const int stage = _state.coordinatedStage;
        return UpdateStage(_state.trialDt, history[stage], weight[stage],
                           _state.time + times[stage] * _state.trialDt);
    }

    StepResult Domain::CompleteGroup()
    {
        StepResult result;
        DNDS_check_throw_info(_state.coordinatedPrepared,
                              "no prepared domain group to complete");
        // The coupled stopping check already measured both rates in a fresh
        // converged DITR solve. A resumed terminal cursor or an explicitly
        // accepted cap must verify the immutable rates before publication.
        if (_algebraicRateComponent >= 0 && _state.stageGroup->coupledStages == 2 &&
            (_state.internalResume || !_lastImplicit.back().converged))
            for (int stage = 0; stage < 2; ++stage)
            {
                const auto &rate = _state.timeStepper->CompletedCoupledRate(*_state.stageGroup, stage);
                if (auto checked = ValidateAlgebraicRate(rate, stage == 0 ? "DITR midpoint" : "DITR endpoint", stage); !checked)
                    return checked;
            }
        if (_state.timeStepper)
            _state.timeStepper->CompleteGroup(
                *_state.stageGroup, _state.trial,
                [this, &result](auto &state, auto &rate, real time, int stage)
                {
                    // Implicit stages already saved the terminal observed rate. Only the
                    // explicit first stage needs its first spatial evaluation here.
                    if (!_state.stageGroup->implicit)
                        EvaluateImplicitRate(state, rate, *_execution.workspace, time, stage);
                    if (_algebraicRateComponent >= 0 && (!_immersed || _state.stageGroup->implicit))
                        result = ValidateAlgebraicRate(rate, stage == 0 ? "explicit initial stage" : "completed implicit stage", stage);
                    if (_immersed && _state.stageGroup->implicit && result)
                        _immersed->stages.at(stage).Extend(state.CoupledField().Owned(), &rate.CoupledField().Owned());
                });
        if (!result)
            return result;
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
            if (!Admissible(_state.trial))
                return StepResult::Rejected("coordinated candidate is inadmissible");
            _state.trialTime = candidateTime;
            _state.trialReady = true;
        }
        return {};
    }
    void Domain::CommitStep()
    {
        _problem.finiteVolume.Reductions().LocalStage([&]
                                                      { DNDS_check_throw_info(_state.trialReady && (!_state.timeStepper || _state.timeStepper->HasPendingTrial()), "no prepared Cauchy candidate"); });
        auto epoch = _state.trialEpoch;
        ++epoch.acceptedStep;
        epoch.stage = 0;
        epoch.coupledStage = 0;
        const real previousTime = _state.time;
        PublishTrial(_state.trialTime, epoch);
        if (_state.timeStepper)
        {
            _state.timeStepper->Commit();
            if (_sourceStrang)
                _state.timeStepper->ResetHistory();
        }
        _state.lastAcceptedDt = _state.trialDt;
        PublishFluxOrigin(true);
        _stepClaim.reset();
        if (_statistics)
            _problem.finiteVolume.Reductions().LocalStage([&]
                                                          { RecordStatistics(previousTime); });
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
    void Domain::PublishTrial(real time, StateEpoch epoch)
    {
        // Agree local immediate-access availability before any accepted values
        // change. A retained debug/Python view must not allow a partial commit
        // on only the other ranks. Keep this lease through the actual copy.
        std::optional<EquationDofs::WriteScope> destination;
        std::optional<EquationDofs::ReadScope> source;
        _execution.Synchronize();
        try
        {
            _problem.finiteVolume.Reductions().LocalStage([&]
                                                          { destination.emplace(_state.accepted.WriteOwned(_execution.ComputeStream().Context()));
                              source.emplace(_state.trial.ReadOwned(_execution.ComputeStream().Context())); });
        }
        catch (...)
        {
            MPI::AbortIfSolverFailure("Cauchy domain operation failed");
            // Successful ranks acquired but never used their destination.
            // Cancel before unwinding; a normal exceptional write destructor
            // deliberately poisons possibly partial writes.
            if (destination)
                destination->CancelUnmodified();
            throw;
        }
        EquationDofOperations::CopyReserved(_execution.Engine(), _execution.ComputeStream(),
                                            _state.accepted, _state.trial, *destination, *source);
        _state.time = time;
        _state.epoch = epoch;
        _state.trialReady = false;
        _state.restoreReconstruction = false;
    }
    const EquationDofs &Domain::Residual()
    {
        const auto claim = _trialSlot.Acquire();
        DNDS_check_throw_info(Admissible(_state.accepted), "accepted Cauchy mean is inadmissible");
        _acceptedFlux.reset();
        _problem.finiteVolume.InvalidateSpatialObservation(*_execution.workspace);
        _problem.finiteVolume.Reductions().LocalStage([&]
                                                      {
            _execution.Synchronize();
            EquationDofOperations::Copy(_execution.Engine(), _execution.ComputeStream(), _state.trial, _state.accepted);
            _execution.Synchronize(); });
        _problem.finiteVolume.Execute(_state.trial, *_state.reconstruction, *_execution.workspace, _execution.Context(),
                                      FiniteVolumeEvaluation::Spatial(_state.residual, _state.time));
        _lastFallbacks = _problem.finiteVolume.LastFaceFallbacks(*_execution.workspace);
        _lastCharacteristicFallbacks = _problem.finiteVolume.LastCharacteristicFallbacks(*_execution.workspace);
        PublishFluxOrigin(false);
        return _state.residual;
    }
    void Domain::PrepareStateBounds()
    {
        if (!_execution.stateDiagnostics)
            _execution.stateDiagnostics.emplace(_problem.finiteVolume.Metrics(), _problem.equation,
                                                _execution.ComputeStream().Context(), _execution.ChemicalWorkers(), _problem.finiteVolume.Reductions());
        _execution.stateDiagnostics->PrepareBounds();
    }
    std::vector<real> Domain::MeasureStateBounds(bool trial)
    {
        if (trial && _immersed && _immersed->alternate && _state.stageGroup && _state.stageGroup->coupledStages == 1)
        {
            const auto &fv = _immersed->alternate->volume;
            StateDiagnostics diagnostics(fv.Metrics(), _problem.equation, _execution.ComputeStream().Context(),
                                         _execution.ChemicalWorkers(), fv.Reductions());
            diagnostics.PrepareBounds();
            return diagnostics.MeasureBounds(_execution.Engine(), _execution.ComputeStream(), _state.trial);
        }
        PrepareStateBounds();
        return _execution.stateDiagnostics->MeasureBounds(_execution.Engine(), _execution.ComputeStream(), trial ? _state.trial : _state.accepted);
    }

    std::vector<BoundaryFluxIntegral> Domain::MeasureBoundaryFluxes(const std::vector<int> &zones)
    {
        if (zones.empty())
            return {};
        _execution.Synchronize();
        if (_immersed && _immersed->alternate && _state.stageGroup && _state.stageGroup->coupledStages == 1)
            return _immersed->alternate->volume.LastBoundaryFluxIntegrals(*_immersed->alternate->workspace, zones, _execution.ComputeStream());
        return _problem.finiteVolume.LastBoundaryFluxIntegrals(*_execution.workspace, zones, _execution.ComputeStream());
    }

    std::array<real, 14> Domain::Diagnostics(const DomainSettings &settings, const std::vector<int> &forceZones)
    {
        _execution.Synchronize();
        const auto rhs = _problem.finiteVolume.LastSpatialResidual(*_execution.workspace);
        std::array<real, 14> result{};
        _problem.finiteVolume.Reductions().LocalStage([&]
                                                      {
            if (!_execution.stateDiagnostics)
                _execution.stateDiagnostics.emplace(_problem.finiteVolume.Metrics(), _problem.equation,
                    _execution.ComputeStream().Context(), _execution.ChemicalWorkers(), _problem.finiteVolume.Reductions());
            result = _execution.stateDiagnostics->Evaluate(_execution.Engine(), _execution.ComputeStream(),
                _state.accepted, rhs ? *rhs : _state.accepted); });
        _problem.finiteVolume.Reductions().Reduce<Runtime::Reduction::Sum>(
            SpanView<real>{result.data(), 2});
        _problem.finiteVolume.Reductions().Reduce<Runtime::Reduction::Min>(
            SpanView<real>{result.data() + 2, 2});
        result[4] = _problem.finiteVolume.Reductions().Value<Runtime::Reduction::Sum>(result[4]);
        if (_problem.equation.IsACM())
        {
            _problem.finiteVolume.Reductions().Reduce<Runtime::Reduction::Sum>(SpanView<real>{result.data() + 10, 2});
            result[10] = std::sqrt(result[10] / result[0]);
            result[11] /= result[0];
        }
        else
            result[13] = _problem.finiteVolume.Reductions().Value<Runtime::Reduction::Min>(result[13]);
        // Report the volume-integrated L2 defect, matching Euler's res0
        // convention rather than a volume-averaged residual.
        const bool available = _problem.finiteVolume.Reductions().Value<Runtime::Reduction::Min>(int(bool(rhs))) != 0;
        result[4] = available ? std::sqrt(result[4]) : std::numeric_limits<real>::quiet_NaN();
        const auto &geometry = _problem.finiteVolume.PreparedGeometry();
        const auto &wall = geometry.Immersed();
        Vector3 force{};
        auto other = forceZones;
        if (wall)
            other.erase(std::remove_if(other.begin(), other.end(), [&](int zone)
                                       { return wall->HasZone(zone); }),
                        other.end());
        if (available && !other.empty())
            force = _problem.finiteVolume.LastBoundaryForce(*_execution.workspace, other, _execution.ComputeStream());
        if (wall)
            for (const auto &body : wall->bodies)
                if (std::find(forceZones.begin(), forceZones.end(), body.surface.Zone()) != forceZones.end())
                {
                    // Integrate only the requested physical zones. Cartesian
                    // boundary fluxes live on the surrogate full faces.
                    const auto loads = wall->Measure(geometry, _state.accepted.CoupledField().Owned(), _state.time, body.surface.Body());
                    for (int d = 0; d < 3; ++d)
                        force[d] += loads.pressureForce[d] + loads.viscousForce[d];
                }
        for (int d = 0; d < 3; ++d)
            result[5 + d] = force[d];
        result[8] = _problem.finiteVolume.LastReconstructionIterations(*_execution.workspace);
        result[9] = _problem.finiteVolume.LastReconstructionUpdate(*_execution.workspace);
        if (!_problem.equation.IsACM() && !_problem.equation.HasMixture() && !_problem.equation.HasRANS() && settings.initialProfile.kind == "isentropicVortex")
        {
            _problem.finiteVolume.Reductions().LocalStage([&]
                                                          {
                if (!_execution.flowError)
                    _execution.flowError.emplace(_problem.finiteVolume, _execution.ComputeStream().Context()); });
            const auto error = _execution.flowError->Evaluate(_execution.Engine(), _execution.ComputeStream(),
                                                              _state.accepted, settings.initialProfile, settings.initialPrimitive, _state.time);
            for (int i = 0; i < 3; ++i)
                result[10 + i] = error[i][0];
        }
        return result;
    }
    void Domain::WriteVisualization(const std::string &prefix, int hdfDeflateLevel)
    {
        PrepareVisualization(hdfDeflateLevel).Write(prefix, _problem.finiteVolume.Metrics().Communication());
    }
    PreparedVisualization Domain::PrepareVisualization(int hdfDeflateLevel)
    {
        OutputStaging staging;
        return CaptureVisualization(hdfDeflateLevel, staging);
    }
    void Domain::PublishFluxOrigin(bool fromTrial)
    {
        if (fromTrial)
            _acceptedFlux = VisualizationFluxOrigin(true);
        else if (auto time = _problem.finiteVolume.LastBoundaryFluxTime(*_execution.workspace))
            _acceptedFlux = BoundaryFluxOrigin{_state.epoch, -1, *time};
        if (!_acceptedFlux)
            return;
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
        if (!_acceptedFlux || _acceptedFlux->epoch.trial != _state.epoch.trial || _acceptedFlux->evaluationTime != *time)
            return {};
        for (index f = 0; f < _state.accepted.PhysicalFieldNumber(); ++f)
            if (_fluxMeanEpochs[f] != _state.accepted.PhysicalField(f).Owned().MutationEpoch())
                return {};
        return _acceptedFlux;
    }
    PreparedVisualization Domain::CaptureVisualization(int hdfDeflateLevel, OutputStaging &staging)
    {
        auto prepared = _problem.finiteVolume.PackVisualization(_state.accepted, *_state.reconstruction, *_execution.workspace, _state.time,
                                                                hdfDeflateLevel, _execution.ChemicalWorkers(), _execution.Engine(),
                                                                _execution.ComputeStream(), staging, VisualizationFluxOrigin(false));
        if (_statistics && _problem.finiteVolume.Settings().statistics.includeInVisualization)
            MPI::LocalStage(MPIInfo(Communicator()), [&]
                            { prepared.AttachStatistics(*ReadStatistics()); });
        return prepared;
    }
    void Domain::WriteInternalVisualization(const std::string &prefix, int hdfDeflateLevel)
    {
        OutputStaging staging;
        CaptureInternalVisualization(hdfDeflateLevel, staging).Write(prefix, _problem.finiteVolume.Metrics().Communication());
    }
    PreparedVisualization Domain::CaptureInternalVisualization(int hdfDeflateLevel, OutputStaging &staging)
    {
        _problem.finiteVolume.Reductions().LocalStage([&]
                                                      { DNDS_check_throw_info(_stepClaim && _state.timeStepper && _state.trialEpoch.trial &&
                                                                                  (!_problem.finiteVolume.PolynomialReconstruction() || _state.restoreReconstruction) &&
                                                                                  std::isfinite(_state.progressTime),
                                                                              "Cauchy internal visualization has no active implicit trial"); });
        return _problem.finiteVolume.PackVisualization(_state.trial, *_state.reconstruction, *_execution.workspace, _state.progressTime,
                                                       hdfDeflateLevel, _execution.ChemicalWorkers(), _execution.Engine(),
                                                       _execution.ComputeStream(), staging, VisualizationFluxOrigin(true));
    }
    DomainStateSnapshot Domain::CaptureStateSnapshot(
        bool includeReconstruction) const
    {
        return DomainStateSnapshot(*this, includeReconstruction);
    }
}
