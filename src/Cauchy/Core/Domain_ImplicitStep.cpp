#include "Cauchy/Config/ImplicitSchedule.hpp"
#include "Cauchy/Core/DomainInitialization.hpp"
#include "Cauchy/Core/Domain.hpp"
#include "Cauchy/Discretization/SpatialBatch.hpp"
#include "Cauchy/Discretization/SpatialPreparation.hpp"
#include "Cauchy/Implicit/NonlinearPreparation.hpp"
#include "Cauchy/Core/ImmersedExecution.hpp"
#include "Cauchy/Core/ImmersedStageRate.hpp"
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
                    return LocalStateBounds(true);
                return std::vector<real>{};
            };
        if (!_boundaryFluxZones.empty())
            control.measureBoundaryFluxes = [this](index iteration, bool terminal)
            {
                if (_boundaryFluxHistoryInterval > 0 && (terminal || (iteration > 0 && iteration % _boundaryFluxHistoryInterval == 0)))
                    return LocalBoundaryFluxes(_boundaryFluxZones);
                return std::vector<BoundaryFluxIntegral>{};
            };
        if (_positivity && _reportReconstructionPositivity)
            control.measureReconstructionPositivity = [this]
            { return _problem.finiteVolume.LocalPositivityStats(*_execution.workspace); };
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
    void Domain::PrepareImplicit(const DomainSettings &settings, const TimeSettings &time, int groupRank)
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
        time.ditr.Validate();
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
            _implicitControls, _problem.equation.Schema(), groupRank,
            _implicitControls.updatePolicy,
            UpdatePolicyRequirements{
                ditr ? 2 : 1,
                ditr ? NonlinearDetail::ResidualObservation::AfterUpdate
                     : NonlinearDetail::ResidualObservation::BeforeUpdate,
                ditr});
        {
            // The ODE driver checks local bindings. Peers agree at the
            // enclosing stage boundary, never inside a method callback.
            const auto local = [](const auto &run)
            { run(); };
            const ODE::DITRSettings ditr{time.ditr.fraction, time.ditr.theta,
                                         time.ditr.variant == "U2R1" ? ODE::DITRVariant::U2R1 : ODE::DITRVariant::U2R2};
            // Pressure is an algebraic constraint on the current fluid
            // support. A finite defect from a checked earlier support has
            // no physical history to transfer to this stage.
            const bool stageConstraint = _problem.equation.IsACM() && (settings.immersedWall.enabled || settings.movingOverset);
            const auto history = stageConstraint ? ODE::RateHistory::DifferentialOnly : ODE::RateHistory::Full;
            _state.timeStepper = std::make_unique<EquationTimeStepper>(_state.trial, _steady ? "bdf1" : time.method,
                                                                       local, ditr, QueuedEquationOperations(_execution.Context().ComputeStream()), history);
        }
    }
    void DomainInitialization::BindImplicit(
        const std::shared_ptr<R::CommunicationContext> &control, RankExecution &rank, const std::vector<Input> &local,
        size_t count, OptionalRef<const std::vector<std::optional<DomainSettings>>> migration)
    {
        const MPIInfo mpi(control->Communicator());
        const auto start = MPI_Wtime();
        std::vector<Diagnostics::SetupProgress::Scope> stages;
        std::vector<std::optional<SpatialPreparation::Reconstruction>> middle;
        std::vector<std::optional<NonlinearPreparation::Input>> requests;
        auto settings = [&](const Input &input) -> const DomainSettings &
        {
            return migration ? migration->at(input.slot).value() : input.domain.Discretization().Settings();
        };
        // The two temporal slots share FV scratch but own different means
        // and halo bindings. A moving IBM builds its stage-specific midpoint
        // only when the sweep geometry becomes available.
        MPI::LocalStage(mpi, [&]
                        {
            middle.resize(count);
            requests.resize(2*count);
            for(const auto &input:local)
            {
                auto &d=input.domain;
                const auto &s=settings(input);
                stages.emplace_back(input.progress.Stage("implicit/setup"));
                if(migration)
                    d.PrepareImplicit(s,d._timeSettings,MPIInfo(d.Communicator()).rank);
                auto *stepper=input.restore ? &input.restore->stepper : d._state.timeStepper.get();
                if(!stepper) continue;
                if(RequiresMiddle(*stepper,s))
                {
                    auto &state=stepper->InitializeIntermediate(d._state.trial);
                    middle[input.slot].emplace(SpatialPreparation::Reconstruction{d.Discretization(),state});
                }
            } }, "initial implicit state failed on another rank");
        auto rec = SpatialPreparation::Reconstruct(mpi, middle);
        MPI::LocalStage(mpi, [&]
                        {
            for(const auto &input:local)
            {
                auto &d=input.domain;
                if(!d._state.timeStepper) continue;
                const auto index=input.slot;
                const auto append=[&](size_t slot,EquationDofs &state,const auto &binding)
                {
                    requests[slot].emplace(NonlinearPreparation::Input{
                        d.Discretization(),state,binding,d._execution.workspace,d._execution.Context(),settings(input),
                        Algebra::ComponentSelection(state.ComponentNumber(),d._ditrComponents),d._state.pressureGauge});
                };
                if(!input.restore) append(2*index,d._state.trial,d._state.reconstruction);
                if(middle[index]) append(2*index+1,middle[index]->state,rec[index]);
            } }, "implicit operator inputs failed on another rank");
        auto built = NonlinearPreparation::Build(control, rank, requests);
        auto hierarchies = NonlinearPreparation::BuildHierarchies(control, rank, requests, built);
        std::vector<std::optional<DomainCoupledStageOperator>> midpoints;
        MPI::LocalStage(mpi, [&]
                        {
            midpoints.resize(count);
            for (const auto &input : local)
                if (const auto i = input.slot; middle[i])
                {
                    std::shared_ptr<PolynomialMultigrid> hierarchy(std::move(hierarchies[2 * i + 1]));
                    if (input.restore)
                    {
                        // A detached checkpoint midpoint can be rebuilt long
                        // after this simulation accepted new linear limits.
                        const auto &live = input.domain._implicitControls;
                        built[2 * i + 1]->UpdateImplicitSettings(live);
                        if (hierarchy)
                            hierarchy->UpdateLinearLimits(live);
                    }
                    midpoints[i].emplace(DomainCoupledStageOperator{
                        middle[i]->state.PhysicalField(0).Owned().SharedStorage(),
                        hierarchy ? hierarchy->PrepareBoundaryInputBinding() : std::function<void(const BoundaryInputs &)>{},
                        std::move(rec[i]), std::move(built[2 * i + 1]), std::move(hierarchy)});
                } }, "DITR midpoint binding failed on another rank");
        // Only moves remain. A restored midpoint belongs to its detached
        // stepper, and never replaces the active endpoint or midpoint.
        for (const auto &input : local)
        {
            const auto i = input.slot;
            auto &domain = input.domain;
            if (built[2 * i])
            {
                domain._execution.implicit = std::move(built[2 * i]);
                domain._execution.multigrid = std::move(hierarchies[2 * i]);
            }
            if (midpoints[i])
                (input.restore ? input.restore->destination : domain._coupledMiddle) = std::move(midpoints[i]);
        }
        const auto share = local.empty() ? 0 : (MPI_Wtime() - start) / local.size();
        for (const auto &input : local)
            if (input.seconds)
                *input.seconds += share;
    }
    void Domain::UpdateImplicitSettings(const ImplicitSettings &settings)
    {
        const auto &owner = _problem.finiteVolume.Settings();
        const bool sharedCap = owner.rankLocalLinear || (owner.coordinatedLinear && _implicitControls.multigrid.levels);
        DNDS_check_throw_info(((!owner.rankLocalLinear && !owner.coordinatedLinear) || SameLinearLimits(_implicitControls.linear, settings.linear)) &&
                                  (!sharedCap || _implicitControls.iterations == settings.iterations),
                              "managed solver limits must be applied through the simulation");
        auto candidate = _implicitControls;
        CopyLiveImplicitControls(candidate, settings);
        candidate.ValidateLiveControls();
        PublishImplicitSettings(candidate);
    }

    void Domain::PublishImplicitSettings(const ImplicitSettings &settings)
    {
        CopyLiveImplicitControls(_implicitControls, settings);
        if (_execution.nonlinearSetup)
            _execution.nonlinearSetup->settings = _implicitControls;
        if (_execution.implicit)
            _execution.implicit->UpdateImplicitSettings(_implicitControls);
        if (_execution.multigrid)
            _execution.multigrid->UpdateLinearLimits(_implicitControls);
        if (_coupledMiddle)
        {
            _coupledMiddle->solver->UpdateImplicitSettings(_implicitControls);
            if (_coupledMiddle->multigrid)
                _coupledMiddle->multigrid->UpdateLinearLimits(_implicitControls);
        }
    }

    void Domain::CopyImmersedInitialRate(EquationDofs &rate, real time)
    {
        // The accepted rate was checked on its old support before remapping.
        DNDS_check_throw_info(_immersed && time == _state.time, "unexpected immersed initial rate clock");
        _execution.ComputeStream().Record().WaitHost();
        auto &owned = rate.CoupledField().Owned();
        const auto read = _immersed->initialRate.Read();
        auto write = owned.Write();
        for (index i = 0; i < owned.RowCount(); ++i)
            for (int j = 0; j < 4; ++j)
                write.View()(i, j) = read.View()(i, j);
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
    StepResult Domain::CheckRateRMS(real rms, const char *point, int stage) const
    {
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
        {
            if (_state.restoreReconstruction)
                _problem.finiteVolume.RestoreLocalReconstructionGuess(*_state.reconstruction, *_state.reconstructionBackup,
                                                                      _state.limitedVRBackup
                                                                          ? OptionalRef<const Runtime::Array<real>>(*_state.limitedVRBackup)
                                                                          : OptionalRef<const Runtime::Array<real>>{},
                                                                      _execution.ComputeStream());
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
                _execution.ComputeStream().Record().WaitHost();
                _state.restoreReconstruction = true;
            }
        }
    }
    bool DomainInitialization::RequiresMiddle(const EquationTimeStepper &stepper, const DomainSettings &settings)
    {
        return stepper.CoupledStageNumber() == 2 && !(settings.immersedWall.enabled && !settings.immersedWall.Stationary());
    }

    DomainCoupledStageOperator DomainInitialization::BuildMiddle(Domain &domain, EquationDofs &middle, const DomainSettings &settings)
    {
        auto &execution = domain._execution;
        const auto &fv = domain.Discretization();
        const auto *alternate = domain._immersed && domain._immersed->alternate ? &*domain._immersed->alternate : nullptr;
        // Sequential equal-support stages can share scratch. A distinct IBM
        // midpoint has its own numerical support and reconstruction.
        auto reconstruction = alternate ? alternate->reconstruction : fv.BuildReconstructionState(middle);
        auto solver = alternate ? alternate->solver : std::make_shared<NonlinearSolver>(fv, middle, reconstruction, execution.workspace, execution.Context(), settings, Algebra::ComponentSelection(middle.ComponentNumber(), domain._ditrComponents), domain._state.pressureGauge);
        std::shared_ptr<PolynomialMultigrid> hierarchy;
        if (settings.implicit.multigrid.levels)
            hierarchy = std::make_shared<PolynomialMultigrid>(fv, middle, *solver, execution.Context(), settings);
        if (!alternate)
            solver->UpdateImplicitSettings(domain._implicitControls);
        if (hierarchy)
            hierarchy->UpdateLinearLimits(domain._implicitControls);
        return DomainCoupledStageOperator{middle.PhysicalField(0).Owned().SharedStorage(),
                                          hierarchy ? hierarchy->PrepareBoundaryInputBinding() : std::function<void(const BoundaryInputs &)>{},
                                          std::move(reconstruction), std::move(solver), std::move(hierarchy)};
    }

    void DomainInitialization::BindMovingStage(Domain &domain)
    {
        auto &state = domain._state;
        if (!state.stageGroup)
            return;
        if (domain._immersed)
            BindImmersed(domain);
        if (state.stageGroup->coupledStages != 2)
            return;
        auto &middle = state.timeStepper->GroupState(*state.stageGroup, state.trial, 0);
        // A moving wall can leave every sampled mask and the tree unchanged.
        // In that case there is no replacement geometry or ImmersedExecution.
        // Bind the ordinary midpoint once and reuse it until support changes.
        const auto &settings = domain.Discretization().Settings();
        if (!domain._coupledMiddle)
        {
            domain._coupledMiddle = BuildMiddle(domain, middle, settings);
            domain._execution.coupledPreparedTrial = std::numeric_limits<uint64_t>::max();
        }
    }

    void DomainInitialization::CheckStage(Domain &domain)
    {
        auto &state = domain._state;
        if (!state.stageGroup || state.stageGroup->coupledStages != 2)
            return;
        auto &middle = state.timeStepper->GroupState(*state.stageGroup, state.trial, 0);
        DNDS_check_throw_info(domain._coupledMiddle && domain._coupledMiddle->owner == middle.PhysicalField(0).Owned().SharedStorage(),
                              "time group refers to an unbound DITR midpoint");
    }

    void Domain::SeedMiddle(bool resume)
    {
        DNDS_check_throw_info(_coupledMiddle, "DITR midpoint is not bound");
        if (!resume &&
            _execution.coupledPreparedTrial != _state.trialEpoch.trial)
        {
            if (_problem.finiteVolume.PolynomialReconstruction())
                _problem.finiteVolume.CopyReconstructionState(*_coupledMiddle->state, *_state.reconstruction, _execution.ComputeStream(), false);
            // Begin copied the initial rate to both method stages. Seed the
            // midpoint with the derivative produced by that same evaluation.
            if (auto middleDerivative = _execution.StageDerivative(0))
                middleDerivative->CopyFrom(*_execution.StageDerivative(1), _execution.ComputeStream().Context()).Wait();
            _execution.coupledPreparedTrial = _state.trialEpoch.trial;
        }
    }
    NonlinearSession Domain::CreateCoupledNonlinearSession(bool resume)
    {
        DNDS_check_throw_info(_coupledMiddle, "DITR session requires a prepared midpoint");
        auto &endpoint = _state.trial;
        if (!_execution.coupledResidual)
            _execution.coupledResidual.emplace(EquationDofOperations::NewVector(endpoint));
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
        const auto lease = std::make_shared<SpatialLease>();
        const auto ordinal = std::make_shared<index>(0);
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
        const auto finish = [this, ordinal](int stage, NonlinearIterationReport &iteration, bool applyCorrection)
        {
            *ordinal = applyCorrection ? _state.coupledNonlinear->iteration + 1 : iteration.iterations;
            SetTimeStage(stage);
        };
        const auto rateInput = [this, lease, ordinal](int stage)
        {
            auto &solver = stage == 0 ? *_coupledMiddle->solver : *_execution.implicit;
            auto &state = _state.timeStepper->GroupState(*_state.stageGroup, _state.trial, stage);
            return solver.SpatialRows(*lease, state, _state.stageGroup->times[stage], _execution.StageDerivative(stage), stage, *ordinal);
        };
        const auto stageRate = [this, lease](int stage)
        {
            auto &solver = stage == 0 ? *_coupledMiddle->solver : *_execution.implicit;
            OptionalRef<const ImmersedStage> extension;
            if (_immersed && _immersed->stages.at(stage).extension)
                extension.Emplace(_immersed->stages.at(stage));
            return CoupledStageRate{stage, _state, _execution, solver, *lease, extension};
        };
        return NonlinearSession::Prepare(
            *_execution.nonlinearSetup, 0,
            {std::move(coupledControl), std::move(initial), _coupledReconstructionTolerance, {}, [this, pending](auto &norms)
             {
            _execution.implicit->ObservePendingChecks();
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
            const auto a = _coupledMiddle->solver->ReconstructionStats();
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
                     auto &solver = coupledStage == 0 ? *_coupledMiddle->solver : *_execution.implicit;
                     auto *hierarchy = coupledStage == 0 ? _coupledMiddle->multigrid.get() : _execution.multigrid.get();
                     const auto derivative = _execution.StageDerivative(coupledStage);
                     const auto work = hierarchy ? hierarchy->ApplyCycle(equation.resOther, c.inverseDt, c.rhsScale, c.time, coupledStage, iteration.pseudoCFL, rate, derivative) : solver.CorrectOnce(equation.state, equation.resOther, c.inverseDt, c.rhsScale, c.time, coupledStage, control(iteration), rate, derivative);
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
                 auto *hierarchy = coupledStage == 0 ? _coupledMiddle->multigrid.get() : _execution.multigrid.get();
                 if (hierarchy)
                     return hierarchy->PrepareVisit(equation.resOther, c.inverseDt, c.rhsScale, c.time, coupledStage,
                                                    *rate, _execution.StageDerivative(coupledStage), iteration, correcting);
                 return solver.PrepareGroupCorrection(equation.state, equation.resOther, c.inverseDt, c.rhsScale, c.time,
                                                      coupledStage, control(iteration), std::cref(*rate), _execution.StageDerivative(coupledStage),
                                                      iteration, correcting);
             },
             finish,
             {},
             [this, pending](LocalNormSlots &slots)
             { auto *middle = _immersed && _immersed->middleResidual ? &*_immersed->middleResidual : nullptr;
               _state.timeStepper->AssembleStoppingResidual(*_state.stageGroup, _state.trial,
                                                            *_execution.coupledResidual, middle);
               if (middle)
                   (*pending)[3] = StageSolver(0).ProduceRateNorm(*middle, _implicitControls.normOrder, slots[3], 3);
               (*pending)[0] = _execution.implicit->ProduceRateNorm(*_execution.coupledResidual, _implicitControls.normOrder, slots[0]);
               if (_algebraicRateComponent >= 0)
                   for (int stage = 0; stage < 2; ++stage)
                   {
                       const auto &rate = _state.timeStepper->CompletedCoupledRate(*_state.stageGroup, stage);
                       (*pending)[stage + 1] = StageSolver(stage).ProduceRateNorm(rate, 2, slots[stage + 1], stage + 1);
                   } },
             rateInput,
             stageRate});
    }
}
