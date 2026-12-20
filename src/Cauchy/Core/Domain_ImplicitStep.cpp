#include "Cauchy/Core/Domain.hpp"
#include "Cauchy/Core/ImmersedExecution.hpp"
#include "Cauchy/Core/NumericalFailure.hpp"
#include "Cauchy/State/CPU/FieldKernels.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "Cauchy/Core/StepResult.hpp"
#include "Cauchy/Implicit/NonlinearIteration.hpp"
#include "Cauchy/Implicit/IterationChecks.hpp"
#include "Cauchy/Implicit/RankLinearSystem.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    void Domain::SetTimeStage(int stage)
    {
        const bool coupled = _state.timeStepper && _state.timeStepper->Method() == "ditr";
        _state.trialEpoch.stage = coupled ? 0 : stage;
        _state.trialEpoch.coupledStage = coupled ? stage : 0;
    }
    NonlinearSolveControl Domain::ProgressControl()
    {
        NonlinearSolveControl control;
        if (_progressObserver)
            control.progress = [observer = _progressObserver](const NonlinearProgress &progress)
            { observer(progress); };
        if (_stateBoundsHistoryInterval > 0)
            control.measureStateBounds = [this](index iteration, bool terminal)
            {
                if (_stateBoundsHistoryInterval > 0 && (terminal || (iteration > 0 && iteration % _stateBoundsHistoryInterval == 0)))
                    return MeasureStateBounds(true);
                return std::vector<real>{};
            };
        if (!_boundaryFluxZones.empty())
            control.measureBoundaryFluxes = [this](index iteration, bool terminal)
            {
                if (_boundaryFluxHistoryInterval > 0 && (terminal || (iteration > 0 && iteration % _boundaryFluxHistoryInterval == 0)))
                    return MeasureBoundaryFluxes(_boundaryFluxZones);
                return std::vector<BoundaryFluxIntegral>{};
            };
        if (_positivity && _reportReconstructionPositivity)
            control.measureReconstructionPositivity = [this]
            { return _problem.finiteVolume.PositivityReconstructionStats(*_execution.workspace); };
        if (_quiescentObserver)
            control.quiescent = [observer = _quiescentObserver](const NonlinearSolveState &state)
            { observer(state); };
        return control;
    }
    Json Domain::UpdatePolicyMetadata() const
    {
        if (!_execution.nonlinearSetup)
            return {{"name", "explicit"},
                    {"coupled_stages", 0},
                    {"residual_observation", "none"},
                    {"method_stopping_residual", false}};
        return _execution.nonlinearSetup->policy->Descriptor().Metadata();
    }
    void Domain::InitializeImplicit(const DomainSettings &settings, const TimeSettings &time)
    {
        _steady = time.steady;
        _coupledReconstructionTolerance = settings.implicit.requireConvergedReconstruction &&
                                                  settings.numerics.reconstruction == "variational"
                                              ? settings.numerics.reconstructionTolerance
                                              : 0;
        _rejectUnconvergedStages = settings.implicit.rejectUnconvergedStages;
        if (time.method == "ssprk3" && !_steady)
        {
            DNDS_check_throw_info(!_problem.equation.IsACM(), "SSPRK3 requires invertible physical accumulation");
            DNDS_check_throw_info(!settings.implicit.multigrid.levels, "polynomial FAS requires an implicit time method");
            return;
        }
        const MPIInfo mpi(_problem.finiteVolume.Metrics().Communicator());
        MPI::LocalStage(mpi, [&]
                        { time.ditr.Validate();
                          _implicitControls = time.method == "ditr" ? time.ditr.ResolveControls(settings.implicit) : settings.implicit;
                          if (!_steady && time.method != "bdf1" && time.method != "bdf2" &&
                              _problem.equation.Schema().AccumulationKind() == PhysicalAccumulationKind::ConstantDensityVelocityPressure)
                              _algebraicRateComponent = _problem.equation.Schema().ResolveComponents({"p"}).front();
                          _ditrComponents = _problem.equation.Schema().ResolveComponents(settings.implicit.residualComponents);
                          const bool ditr = time.method == "ditr";
                          if (ditr)
                              for (auto &slot : _execution.coupledSourceDerivative)
                                  slot = _problem.finiteVolume.BuildSourceDerivative(_state.trial);
                          if (ditr && _algebraicRateComponent >= 0)
                          {
                              const ODE::DITRCoefficients coefficients(time.ditr.fraction, time.ditr.variant == "U2R1" ? ODE::DITRVariant::U2R1 : ODE::DITRVariant::U2R2);
                              DNDS_check_throw_info(coefficients.AlgebraicReciprocalCondition(time.ditr.theta) > 64 * std::numeric_limits<real>::epsilon(),
                                                    "DITR coupled algebraic equations are numerically singular at the requested fraction/theta");
                          }
                          _execution.nonlinearSetup = std::make_unique<NonlinearSolveSetup>(
                              _implicitControls, _problem.equation.Schema(), mpi.rank,
                              _implicitControls.updatePolicy,
                              UpdatePolicyRequirements{
                                  ditr ? 2 : 1,
                                  ditr ? NonlinearDetail::ResidualObservation::AfterUpdate
                                       : NonlinearDetail::ResidualObservation::BeforeUpdate,
                                  ditr}); });
        _execution.coupledFactory = [this, settings, mpi](EquationDofs &middle)
        {
            const auto *op = _immersed && _immersed->alternate ? &*_immersed->alternate : nullptr;
            const auto reconstruction = op ? op->reconstruction : _problem.finiteVolume.BuildReconstructionState(middle);
            // DITR can share scratch across sequential visits to the same
            // support. A distinct middle mask owns its reconstruction,
            // solver and workspace for the duration of the coupled solve.
            const auto workspace = _execution.workspace;
            const auto solver = op ? op->solver : std::make_shared<NonlinearSolver>(_problem.finiteVolume, middle, reconstruction, workspace, _execution.Context(), settings, Algebra::ComponentSelection(middle.ComponentNumber(), _ditrComponents), _state.pressureGauge);
            std::shared_ptr<PolynomialMultigrid> multigrid;
            if (settings.implicit.multigrid.levels)
                multigrid = std::make_shared<PolynomialMultigrid>(
                    _problem.finiteVolume, middle, *solver, _execution.Context(), settings);
            return DomainCoupledStageOperator{
                [this, solver](auto &state, auto &rate, real time, int stage, index iteration)
                {
                    SetTimeStage(stage);
                    solver->SubmitCoupledRate(state, rate, time, _execution.StageDerivative(0), stage, iteration)();
                },
                [this, solver, multigrid](const auto &equation, const auto &rate, real cfl)
                {
                    const auto &c = equation.coefficients;
                    _state.progressTime = c.time;
                    SetTimeStage(equation.coupledStage);
                    NonlinearSolveControl correction{1, cfl};
                    correction.queuedPublication = true;
                    correction.iterationOrdinal = _state.coupledNonlinear->iteration + 1;
                    return multigrid ? multigrid->ApplyCycle(equation.resOther, c.inverseDt, c.rhsScale, c.time, equation.coupledStage, cfl, std::cref(rate), _execution.StageDerivative(0))
                                     : solver->CorrectOnce(equation.state, equation.resOther, c.inverseDt, c.rhsScale, c.time,
                                                           equation.coupledStage, correction, std::cref(rate), _execution.StageDerivative(0));
                },
                [solver]
                { return solver->ReconstructionStats(); },
                multigrid ? multigrid->PrepareBoundaryInputBinding()
                          : std::function<void(const BoundaryInputs &)>{},
                reconstruction,
                [solver](const ImplicitSettings &updated)
                { solver->UpdateImplicitSettings(updated); },
                solver};
        };
        MPI::LocalStage(mpi, [&]
                        {
            const auto local = [mpi, checks = settings.implicit.collectiveChecks](const auto &run)
            {
                if (checks)
                    MPI::LocalStage(mpi, run);
                else
                    run();
            };
            const ODE::DITRSettings ditr{time.ditr.fraction, time.ditr.theta,
                                         time.ditr.variant == "U2R1" ? ODE::DITRVariant::U2R1 : ODE::DITRVariant::U2R2};
            // Pressure is an algebraic constraint on the current fluid
            // support. A finite defect from a checked earlier support has
            // no physical history to transfer to this stage.
            const bool stageConstraint = _problem.equation.IsACM() && (settings.immersedWall.enabled || settings.movingOverset);
            const auto history = stageConstraint ? ODE::RateHistory::DifferentialOnly : ODE::RateHistory::Full;
            _state.timeStepper = std::make_unique<EquationTimeStepper>(_state.trial, _steady ? "bdf1" : time.method,
                                                                        local, ditr, QueuedEquationOperations(_execution.Context().ComputeStream()), history); });
        _execution.implicit = std::make_unique<NonlinearSolver>(
            _problem.finiteVolume, _state.trial, _state.reconstruction, _execution.workspace,
            _execution.Context(), settings,
            Algebra::ComponentSelection(_state.trial.ComponentNumber(), _ditrComponents), _state.pressureGauge);
        if (settings.implicit.multigrid.levels)
            _execution.multigrid = std::make_unique<PolynomialMultigrid>(
                _problem.finiteVolume, _state.trial, *_execution.implicit, _execution.Context(), settings);
    }
    void Domain::UpdateImplicitSettings(const ImplicitSettings &settings)
    {
        _implicitControls.iterations = settings.iterations;
        _implicitControls.minIterations = settings.minIterations;
        _implicitControls.pseudoCFL = settings.pseudoCFL;
        _implicitControls.maxPseudoCFL = settings.maxPseudoCFL;
        _implicitControls.pseudoGrowth = settings.pseudoGrowth;
        _implicitControls.pseudoGrowthStart = settings.pseudoGrowthStart;
        _implicitControls.relaxation = settings.relaxation;
        _implicitControls.ransRelaxation = settings.ransRelaxation;
        _implicitControls.relativeTolerance = settings.relativeTolerance;
        _implicitControls.absoluteTolerance = settings.absoluteTolerance;
        _implicitControls.linear.iterations = settings.linear.iterations;
        _implicitControls.linear.relativeTolerance = settings.linear.relativeTolerance;
        _implicitControls.linear.absoluteTolerance = settings.linear.absoluteTolerance;
        if (_execution.nonlinearSetup)
            _execution.nonlinearSetup->settings = _implicitControls;
        if (_execution.implicit)
            _execution.implicit->UpdateImplicitSettings(_implicitControls);
        if (_coupledMiddle && _coupledMiddle->updateSettings)
            _coupledMiddle->updateSettings(_implicitControls);
    }

    void Domain::EvaluateImplicitRate(EquationDofs &state, EquationDofs &rate, FiniteVolume::Workspace &workspace, real time, int stage)
    {
        SetTimeStage(stage);
        DNDS_check_throw_info(_execution.implicit && _execution.workspace.get() == &workspace,
                              "implicit equation rate belongs to another workspace");
        if (_immersed)
        {
            // DITR Begin and the explicit DIRK first stage both need the
            // accepted-mesh rate, checked before remapping and extension.
            DNDS_check_throw_info(time == _state.time, "unexpected immersed initial rate clock");
            _execution.Synchronize();
            auto &owned = rate.CoupledField().Owned();
            const auto read = _immersed->initialRate.Read();
            auto write = owned.Write();
            for (index i = 0; i < owned.RowCount(); ++i)
                for (int j = 0; j < 4; ++j)
                    write.View()(i, j) = read.View()(i, j);
            return;
        }
        _execution.implicit->EvaluateRate(state, rate, time, _execution.StageDerivative(1));
    }
    bool Domain::RecordImplicitStage(NonlinearIterationReport report)
    {
        _lastAlphaCells += report.incrementLimited;
        _lastAlpha = std::min(_lastAlpha, report.minimumIncrementAlpha);
        const bool converged = report.converged;
        _lastImplicit.push_back(std::move(report));
        // A cap is an iteration-control decision, not a numerical failure.
        // Preserve the actual convergence flag even when Euler-style policy
        // accepts the final iterate. Invalid corrections/states still throw.
        return converged || !_rejectUnconvergedStages;
    }
    real Domain::AlgebraicRateRMS(const EquationDofs &rate, int stage) const
    {
        const auto values = StageSolver(stage).SubmitGlobalRateNorm(rate, 2)();
        std::array<real, 2> sums{values.at(_algebraicRateComponent), values.back()};
        DNDS_check_throw_info(sums[1] > 0 && std::isfinite(sums[1]), "invalid domain volume for algebraic rate check");
        return std::sqrt(sums[0] / sums[1]);
    }
    real Domain::AlgebraicRateRatio(real rms, int stage) const
    {
        if (stage < 0 || _lastImplicit.empty())
            return _implicitControls.AlgebraicRateRatio(rms);
        // An independent endpoint refresh must reuse the observed reference.
        const int slot = _timeSettings.method == "ditr" ? stage : 0;
        return _implicitControls.AlgebraicRateRatio(rms, _lastImplicit.back().algebraicRateMaxima.at(slot));
    }
    bool Domain::AcceptsCappedRate() const
    {
        // An explicit absolute admission limit remains a separate safeguard.
        return !_rejectUnconvergedStages && !_implicitControls.algebraicRateTolerance &&
               !_lastImplicit.empty() && _lastImplicit.back().iterations >= _implicitControls.iterations;
    }
    StepResult Domain::ValidateAlgebraicRate(const EquationDofs &rate, const char *point, int stage) const
    {
        const real rms = AlgebraicRateRMS(rate, stage);
        const auto ratio = AlgebraicRateRatio(rms, stage);
        if (ratio <= 1 || (stage >= 0 && AcceptsCappedRate()))
            return {};
        return StepResult::Rejected(std::string("inconsistent discrete algebraic constraint at ") + point +
                                    ": " + Json{{"rms", rms}, {"ratio", ratio}}.dump());
    }
    void Domain::PreserveReconstructionGuess()
    {
        if (!_problem.finiteVolume.PolynomialReconstruction())
            return;
        if (!_state.exactReconstructionRollback)
        {
            if (_state.restoreReconstruction)
                _problem.finiteVolume.ResetReconstruction(*_state.reconstruction, *_execution.workspace, _execution.ComputeStream());
            _state.restoreReconstruction = true;
            return;
        }
        _problem.finiteVolume.Reductions().LocalStage([&]
                                                      {
            if (_state.restoreReconstruction)
                _problem.finiteVolume.RestoreReconstructionGuess(*_state.reconstruction, *_state.reconstructionBackup,
                                               _state.limitedVRBackup
                                                   ? OptionalRef<const Runtime::Array<real>>(*_state.limitedVRBackup)
                                                   : OptionalRef<const Runtime::Array<real>>{}, _execution.ComputeStream());
            else
            {
                const auto &guess = _problem.finiteVolume.ReconstructionGuess(*_state.reconstruction);
                if (!_state.reconstructionBackup)
                {
                    _state.reconstructionBackup.emplace(EquationDofOperations::NewVector(guess));
                    _state.reconstructionBackup->Fields().SetName(_problem.name + "/reconstructionBackup", DNDS_ALLOCATION_SITE());
                }
                QueuedEquationOperations(_execution.ComputeStream()).Copy(*_state.reconstructionBackup, guess);
                if (const auto history = _problem.finiteVolume.LimitedVRHistory(*_state.reconstruction))
                {
                    if (!_state.limitedVRBackup)
                    {
                        _state.limitedVRBackup.emplace(history->Layout(), history->GetDevice());
                        _state.limitedVRBackup->SetName(_problem.name + "/limitedVRBackup", DNDS_ALLOCATION_SITE());
                    }
                    _state.limitedVRBackup->CopyFrom(*history, _execution.ComputeStream().Context()).Wait();
                }
                _execution.Synchronize();
                _state.restoreReconstruction = true;
            } });
    }
    void Domain::PrepareGroupOperators(bool resume)
    {
        if (_immersed)
            PrepareImmersedStage();
        if (!_state.stageGroup || _state.stageGroup->coupledStages != 2)
            return;
        auto &middle = _state.timeStepper->GroupState(
            *_state.stageGroup, _state.trial, 0);
        const auto owner = middle.PhysicalField(0).Owned().SharedStorage();
        if (!_coupledMiddle || _execution.coupledMiddleOwner != owner)
        {
            _coupledMiddle = _execution.coupledFactory(middle);
            _execution.coupledMiddleOwner = owner;
            _execution.coupledPreparedTrial =
                std::numeric_limits<uint64_t>::max();
        }
        if (!resume &&
            _execution.coupledPreparedTrial != _state.trialEpoch.trial)
        {
            if (_problem.finiteVolume.PolynomialReconstruction())
                _problem.finiteVolume.CopyReconstructionState(*_coupledMiddle->state, *_state.reconstruction, _execution.ComputeStream());
            // Begin copied the initial rate to both method stages. Seed the
            // midpoint with the derivative produced by that same evaluation.
            if (auto middleDerivative = _execution.StageDerivative(0))
                middleDerivative->CopyFrom(*_execution.StageDerivative(1), _execution.ComputeStream().Context()).Wait();
            _execution.coupledPreparedTrial = _state.trialEpoch.trial;
        }
    }
    NonlinearSession Domain::CreateCoupledNonlinearSession(bool resume)
    {
        PrepareGroupOperators(resume);
        auto &endpoint = _state.trial;
        const MPIInfo mpi(_problem.finiteVolume.Metrics().Communicator());
        MPI::LocalStage(mpi, [&]
                        {
            if (!_execution.coupledResidual)
                _execution.coupledResidual.emplace(EquationDofOperations::NewVector(endpoint)); });
        const auto &settings = _implicitControls;
        NonlinearIterationReport initial;
        initial.residual.resize(size_t(endpoint.ComponentNumber()));
        auto coupledControl = ProgressControl();
        coupledControl.state = _state.coupledNonlinear;
        coupledControl.resume = resume;
        if (!resume)
        {
            ++_state.coupledNonlinear->attempt;
            _coupledAlgebraicRateRMS = {};
            _state.coupledNonlinear->convergenceComponents = settings.residualComponents;
        }
        else
            DNDS_check_throw_info(_state.coupledNonlinear->convergenceComponents == settings.residualComponents,
                                  "restored DITR convergence components differ");
        DNDS_check_throw_info(_execution.nonlinearSetup,
                              "DITR update policy was not resolved");
        using Observation = std::function<std::vector<real>()>;
        const auto pending = std::make_shared<std::array<Observation, 4>>();
        const auto endpointPublication = std::make_shared<std::function<void()>>();
        const auto prepare = [this](int coupledStage)
        {
            SetTimeStage(coupledStage);
            ActivateCoupledInterface(coupledStage);
            auto equation = _state.timeStepper->PrepareEquation(*_state.stageGroup, _state.trial, coupledStage);
            _state.progressTime = equation.coefficients.time;
            return equation;
        };
        const auto control = [this](const NonlinearIterationReport &iteration)
        {
            NonlinearSolveControl correction{1, iteration.pseudoCFL};
            correction.queuedPublication = true;
            correction.iterationOrdinal = _state.coupledNonlinear->iteration + 1;
            return correction;
        };
        const auto finish = [this, endpointPublication](int coupledStage, NonlinearIterationReport &iteration, bool applyCorrection)
        {
            const index ordinal = applyCorrection ? _state.coupledNonlinear->iteration + 1 : iteration.iterations;
            std::vector<CFV::ImmersedValue> extension;
            _state.timeStepper->CompleteEquation(
                *_state.stageGroup, _state.trial,
                [this, endpointPublication, &extension, ordinal](EquationDofs &state, EquationDofs &rate, real time,
                                                                 int stage)
                {
                    if (stage == 0)
                        _coupledMiddle->evaluate(state, rate, time, stage, ordinal);
                    else
                    {
                        SetTimeStage(stage);
                        DNDS_check_throw_info(!*endpointPublication, "unobserved DITR endpoint rate");
                        *endpointPublication = _execution.implicit->SubmitCoupledRate(state, rate, time, _execution.StageDerivative(1), stage, ordinal);
                    }
                    if (_immersed && _immersed->stages.at(stage).extension)
                    {
                        if (*endpointPublication)
                            std::exchange(*endpointPublication, {})();
                        _execution.Synchronize();
                        extension = _immersed->stages[stage].Extend(state.CoupledField().Owned(), &rate.CoupledField().Owned());
                    }
                });
            // The interpolation equation also consumes endpoint means
            // on rows that have retired by t_{n+1}. Publish these only
            // after the evaluator has released its immutable input.
            if (_immersed && coupledStage == 1)
                _immersed->stages[1].WriteMeans(_state.trial.CoupledField().Owned(), extension);
        };
        return NonlinearSession::Prepare(
            *_execution.nonlinearSetup, 0,
            {std::move(coupledControl), std::move(initial), _coupledReconstructionTolerance, [this, pending]
             { auto *middle = _immersed && _immersed->middleResidual ? &*_immersed->middleResidual : nullptr;
               _state.timeStepper->AssembleStoppingResidual(*_state.stageGroup, _state.trial,
                                                            *_execution.coupledResidual, middle);
               if (middle)
                   (*pending)[3] = StageSolver(0).SubmitGlobalRateNorm(*middle, _implicitControls.normOrder);
               (*pending)[0] = _execution.implicit->SubmitGlobalRateNorm(*_execution.coupledResidual, _implicitControls.normOrder);
               if (_algebraicRateComponent >= 0)
                   for (int stage = 0; stage < 2; ++stage)
                   {
                       const auto &rate = _state.timeStepper->CompletedCoupledRate(*_state.stageGroup, stage);
                       (*pending)[stage + 1] = StageSolver(stage).SubmitGlobalRateNorm(rate, 2, stage + 1);
                   } },
             [this, pending, endpointPublication](auto &norms)
             {
            _execution.implicit->ObservePendingChecks();
            if (*endpointPublication) std::exchange(*endpointPublication, {})();
            auto sum = std::exchange((*pending)[0], {})();
            if ((*pending)[3])
            {
                // Each equation has a different set of independent rows.
                // Require both defects to satisfy the convergence controls.
                const auto middle = std::exchange((*pending)[3], {})();
                for (size_t j = 0; j < norms.size(); ++j)
                    sum[j] = std::max(sum[j], middle[j]);
            }
            if (_algebraicRateComponent >= 0)
                for (int stage = 0; stage < 2; ++stage)
                {
                    const auto components = std::exchange((*pending)[stage + 1], {})();
                    const real volume = components.back();
                    DNDS_check_throw_info(std::isfinite(volume) && volume > 0, "invalid DITR stage volume");
                    _coupledAlgebraicRateRMS[stage] = std::sqrt(components.at(_algebraicRateComponent) / volume);
                }
            for (index j = 0; j < index(norms.size()); ++j)
                norms[j] = _implicitControls.normOrder == 1 ? sum[j] : std::sqrt(sum[j]); },
             [this]
             {
            const auto a = _coupledMiddle->reconstruction();
            const auto b = _execution.implicit->ReconstructionStats();
            return std::make_pair(std::max(a.first, b.first), std::max(a.second, b.second)); },
             [this, prepare, control, finish](int coupledStage, auto &iteration, bool applyCorrection)
             {
                 const auto equation = prepare(coupledStage);
                 if (applyCorrection)
                 {
                     const auto &c = equation.coefficients;
                     const auto rate = _state.timeStepper->CachedRate(*_state.stageGroup);
                     DNDS_check_throw_info(rate, "DITR update requires its method rate");
                     NonlinearIterationReport work;
                     if (coupledStage == 0)
                         work = _coupledMiddle->correct(equation, *rate, iteration.pseudoCFL);
                     else if (_execution.multigrid)
                         work = _execution.multigrid->ApplyCycle(equation.resOther, c.inverseDt, c.rhsScale, c.time,
                                                                 coupledStage, iteration.pseudoCFL, rate, _execution.StageDerivative(1));
                     else
                         work = _execution.implicit->CorrectOnce(equation.state, equation.resOther, c.inverseDt, c.rhsScale, c.time,
                                                                 coupledStage, control(iteration), rate, _execution.StageDerivative(1));
                     NonlinearDetail::AccumulateWork(iteration, work);
                 }
                 finish(coupledStage, iteration, applyCorrection);
             },
             {},
             _algebraicRateComponent < 0 ? std::function<std::array<real, 2>()>{} : [this]
                 { return _coupledAlgebraicRateRMS; },
             {},
             [this, prepare, control](int coupledStage, auto &iteration, bool correcting)
             {
                 const auto equation = prepare(coupledStage);
                 const auto &c = equation.coefficients;
                 const auto rate = _state.timeStepper->CachedRate(*_state.stageGroup);
                 DNDS_check_throw_info(rate, "DITR rank correction requires its method rate");
                 auto &solver = coupledStage == 0 ? *_coupledMiddle->solver : *_execution.implicit;
                 return solver.PrepareRankCorrection(equation.state, equation.resOther, c.inverseDt, c.rhsScale, c.time,
                                                     coupledStage, control(iteration), *rate, _execution.StageDerivative(coupledStage),
                                                     iteration, correcting);
             },
             finish});
    }
}
