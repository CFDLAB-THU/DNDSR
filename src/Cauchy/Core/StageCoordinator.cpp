#include "Cauchy/Core/DomainInitialization.hpp"
#include "DNDS/Diagnostics/CommunicationAudit.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "Cauchy/Core/StageCoordinator.hpp"
#include "Cauchy/Core/HistoryBatch.hpp"
#include "Cauchy/Core/ImmersedExecution.hpp"
#include "Cauchy/Core/ImmersedStageRate.hpp"
#include "Cauchy/Implicit/NonlinearSolve.hpp"
#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;

    namespace
    {
        template <class Finish>
        void CompleteCoupledRate(const CoupledStageRate &request, Finish finish)
        {
            auto &state = request.state;
            state.timeStepper->CompleteEquation(*state.stageGroup, state.trial,
                                                [&](EquationDofs &means, EquationDofs &rate, real time, int stage)
                                                {
                DNDS_check_throw_info(stage == request.stage, "DITR rate stage mismatch");
                request.solver.FinishSpatialRows(request.lease, means, time, rate);
                finish(means, rate); });
        }
    }

    void CoupledStageRate::PublishLocal() const
    {
        DNDS_check_throw_info(!extension, "immersed rate requires donor exchange");
        CompleteCoupledRate(*this, [](EquationDofs &, EquationDofs &) {});
    }

    void CoupledStageRate::PublishExtended() const
    {
        DNDS_check_throw_info(extension && extension->extension, "missing immersed stage extension");
        std::vector<CFV::ImmersedValue> values;
        CompleteCoupledRate(*this, [&](EquationDofs &means, EquationDofs &rate)
                            {
            // The method must not advance its cursor while either donor
            // table or the dependent momentum fit is outstanding.
            execution.Synchronize();
            values = extension->Extend(means.CoupledField().Owned(), std::ref(rate.CoupledField().Owned())); });
        // CompleteEquation verifies the state was unchanged by the rate
        // evaluator. Only the endpoint publishes the extended means.
        if (stage == 1)
            extension->WriteMeans(state.trial.CoupledField().Owned(), values);
    }

    void StageCoordinator::RequireStandaloneStep(const Domain &domain)
    {
        const auto &fv = domain.Discretization();
        DNDS_check_throw_info(!fv.PreparedGeometry().Immersed(), "immersed wall motion must advance through Simulation");
        DNDS_check_throw_info(!fv.HasInterfaces(), "interface domains must advance through their Simulation");
        const auto &settings = fv.Settings();
        DNDS_check_throw_info(!settings.coordinatedLinear && !settings.rankLocalLinear,
                              "managed implicit domains must advance through their Simulation");
    }

    StageCoordinator::StageCoordinator(Domain &d)
        : _single(d), _control(d.Discretization().Reductions()), _comm(d.Communicator()),
          _ssprk(!d._state.timeStepper)
    {
        RequireStandaloneStep(d);
        _standalone.emplace(*d._execution.Context().Rank(), d.Discretization(),
                            d._state.trial.ComponentNumber(), d._timeSettings);
    }

    StageCoordinator::StageCoordinator(const Slots &domains, const std::unique_ptr<SpatialBatch> &spatial,
                                       const NumericalReductions &control, MPI_Comm comm, int root,
                                       const TimeSettings &time)
        : _domains(domains), _batch(spatial), _control(control), _comm(comm), _root(root),
          _ssprk(!time.steady && time.method == "ssprk3")
    {
        DNDS_check_throw_info(!domains.empty() && spatial, "missing physical stage batch");
    }

    StepResult StageCoordinator::Agree(StepResult local, const char *phase) const
    {
        const int accepted = _control.Value<R::Reduction::Min>(int(local.accepted));
        if (!accepted && local)
            return StepResult::Rejected(std::string("another rank rejected ") + phase);
        return local;
    }

    bool StageCoordinator::Pending() const
    {
        const auto first = At(0);
        int more = first && first->HasNextGroup();
        if (!_single)
            MPI_Bcast(&more, 1, MPI_INT, _root, _comm);
        return more;
    }

    DomainStageGroup StageCoordinator::PrepareGroup()
    {
        std::vector<DomainStageGroup> prepared(Size());
        Visit([&](size_t i, Domain &d)
              { prepared[i] = d.DescribeStage(); });
        auto group = prepared.front();
        if (!_single)
        {
            int shape[]{group.stage, group.coupledStages, int(group.implicit)};
            MPI_Bcast(shape, 3, MPI_INT, _root, _comm);
            MPI_Bcast(group.times.data(), 2, MPI_DOUBLE, _root, _comm);
            group = {shape[0], shape[1], shape[2] != 0, group.times};
        }
        Visit([&](size_t i, Domain &)
              {
            const auto &local = prepared[i];
            DNDS_check_throw_info(local.stage == group.stage && local.coupledStages == group.coupledStages &&
                                      local.implicit == group.implicit && local.times == group.times,
                                  "domain time-group descriptions differ"); });
        // Only the full-membership moving IBM tree can change stage
        // support. Its provider can bind new halos and a new solver.
        if (auto tree = At(0); Size() == 1 && tree)
        {
            const auto &wall = tree->Discretization().Settings().immersedWall;
            if (wall.enabled && !wall.Stationary())
                DomainInitialization::BindMovingStage(*tree);
        }
        // A DITR midpoint can copy a finalized polynomial. Its local
        // validation must finish for every slot before the next exchange.
        Spatial().AdmitLocal([&]
                             { Visit([&](size_t i, Domain &d)
                                     {
                                         DomainInitialization::CheckStage(d);
                                         d.SeedStage(prepared[i]); }); },
                             "another rank could not seed its stage");
        return group;
    }

    StepResult StageCoordinator::Begin(real dt)
    {
        if (_single)
        {
            real limits[]{dt, -dt};
            _control.Reduce<R::Reduction::Min>(SpanView<real>{limits, 2});
            DNDS_check_throw_info(limits[0] == -limits[1], "Cauchy timestep differs between domain ranks");
        }
        int valid = 1;
        Visit([&](size_t, Domain &d)
              { valid = std::min(valid, d.StepAdmission(dt)); });
        valid = _control.Value<R::Reduction::Min>(valid);
        DNDS_check_throw_info(valid != -2, "accepted Cauchy mean is inadmissible");
        DNDS_check_throw_info(valid >= 0, "statistics require a fixed mesh and hole mask");
        DNDS_check_throw_info(valid, "invalid Cauchy physical timestep or internal resume");
        Rates rates(Size());
        // Exact rollback can restore a warm guess on just a subset of
        // domains. Only the controller can agree the result on all ranks.
        Spatial().AdmitLocal([&]
                             { Visit([&](size_t i, Domain &d)
                                     { rates[i] = d.BeginTrialState(dt); }); },
                             "another rank could not prepare its trial");
        if (!Spatial().DITR())
            return {};
        EvaluateRates(rates, true);
        if (auto status = CheckRates(rates, RatePoint::Initial); !status)
            return status;
        Visit([&](size_t i, Domain &d)
              {
            if (rates[i])
                d._state.timeStepper->PublishInitialRate(d._state.trial); });
        return {};
    }

    void StageCoordinator::EvaluateRates(const Rates &rates, bool initial)
    {
        // Mapped IBM has a checked old-support rate. Exact resume already
        // owns the initial rate. Neither may repeat a spatial evaluation.
        std::vector<SpatialLease> holds(Size());
        std::vector<SpatialResidual> rows;
        Visit([&](size_t i, Domain &d)
              {
            if (!rates[i]) return;
            d.SetTimeStage(initial ? 1 : d._state.stageGroup->stage);
            const real time = initial ? d._state.time : d._state.stageGroup->times[0];
            if (d._immersed)
                d.CopyImmersedInitialRate(*rates[i], time);
            else
                rows.push_back(d._execution.implicit->SpatialRows(holds[i], d._state.trial, time, d._execution.StageDerivative(1))); });
        if (!_control.Value<R::Reduction::Max>(int(!rows.empty())))
            return;
        Spatial().EvaluateResiduals(rows);
        Visit([&](size_t i, Domain &d)
              {
            if (!rates[i] || d._immersed) return;
            const real time = initial ? d._state.time : d._state.stageGroup->times[0];
            d._execution.implicit->FinishSpatialRows(holds[i],d._state.trial,time,*rates[i]); });
    }

    StepResult StageCoordinator::CheckBeforeTransfer(EquationDofs &rate)
    {
        DNDS_check_throw_info(Size() == 1 && At(0) && Spatial().HasAlgebraicRates(),
                              "immersed rate admission requires one ACM domain");
        return CheckRates({std::ref(rate)}, RatePoint::BeforeTransfer);
    }

    StepResult StageCoordinator::CheckRates(const Rates &rates, RatePoint point)
    {
        if (!Spatial().HasAlgebraicRates())
            return {};
        struct Check
        {
            Domain &domain;
            int stage;
            const char *point;
            std::function<std::vector<real>()> read;
        };
        std::vector<LocalNormSlots> slots;
        std::vector<Check> checks;
        Visit([&](size_t i, Domain &d)
              {
            auto &parts = slots.emplace_back();
            if (d._algebraicRateComponent < 0)
                return;
            const auto add = [&](const EquationDofs &rate, int stage, const char *point)
            {
                const int slot = Spatial().DITR() ? std::max(0,stage) : 0;
                checks.push_back({d, stage, point, d.StageSolver(stage).ProduceRateNorm(rate, 2, parts[slot],slot)});
            };
            if (point == RatePoint::BeforeTransfer)
                add(*rates[i], -1, "accepted state before immersed transfer");
            else if (point == RatePoint::Initial)
            {
                if (rates[i] && !d._immersed)
                    add(*rates[i], -1, "initial state");
            }
            else if (rates[i])
            {
                if (!d._immersed || d._state.stageGroup->implicit)
                    add(*rates[i], d._state.stageGroup->stage, d._state.stageGroup->stage ? "completed implicit stage" : "explicit initial stage");
            }
            else if (Spatial().DITR() && (d._state.internalResume || !d._lastImplicit.back().converged))
            {
                for (int stage=0;stage<2;++stage)
                    add(d._state.timeStepper->CompletedCoupledRate(*d._state.stageGroup,stage),stage,
                        stage ? "DITR endpoint" : "DITR midpoint");
            } });
        if (!_control.Value<R::Reduction::Max>(int(!checks.empty())))
            return {};
        Spatial().CombineRateChecks(slots);
        StepResult outcome;
        for (const auto &check : checks)
        {
            const auto values = check.read();
            const real volume = values.back();
            DNDS_check_throw_info(volume > 0 && std::isfinite(volume), "invalid algebraic rate volume");
            const auto rms = std::sqrt(values.at(check.domain._algebraicRateComponent) / volume);
            auto local = check.domain.CheckRateRMS(rms, check.point, check.stage);
            if (!local && outcome)
                outcome = std::move(local);
        }
        return Agree(std::move(outcome), "algebraic rate validation");
    }

    StepResult StageCoordinator::Explicit()
    try
    {
        if (!_ssprk)
            return {}; // The explicit DIRK rate belongs to Complete.
        static constexpr real history[]{0, .75, 1. / 3}, weight[]{1, .25, 2. / 3}, times[]{0, 1, .5};
        std::vector<ExplicitResidual> inputs;
        std::vector<ExplicitStageCoefficients> coefficients(Size());
        Visit([&](size_t i, Domain &d)
              {
            const int stage = d._state.coordinatedStage;
            DNDS_check_throw_info(d._state.coordinatedPrepared && stage >= 0 && stage < 3, "SSPRK stage out of order");
            coefficients[i] = {d._state.trialDt,history[stage],weight[stage]};
            const real time = d._state.time + times[stage]*d._state.trialDt;
            inputs.push_back({{d.Discretization(),d._state.trial,*d._state.reconstruction,*d._execution.workspace,time},d._state.residual,d._execution.Context()}); });
        Spatial().EvaluateExplicit(inputs);
        std::vector<index> sums(Size() * 3);
        std::vector<real> minima(Size() * 4, 1);
        Visit([&](size_t i, Domain &d)
              {
            const auto local=d.MeasureExplicit(coefficients[i]);
            sums[3*i] = local.faceFallbacks;
            sums[3*i+1] = local.reconstructedLimited;
            sums[3*i+2] = local.blend.limited;
            minima[4*i] = local.beta;
            minima[4*i+1] = local.blend.alpha;
            minima[4*i+2] = local.blend.safe[0];
            minima[4*i+3] = local.blend.safe[1]; });
        {
#ifdef DNDS_COMMUNICATION_AUDIT
            const Diagnostics::CommunicationAudit::Scope audit(Diagnostics::CommunicationAudit::Owner::Controller, "Cauchy/SSPRK/Combine");
#endif
            _control.Reduce<R::Reduction::Sum>(SpanView<index>{sums.data(), index(sums.size())});
            _control.Reduce<R::Reduction::Min>(SpanView<real>{minima.data(), index(minima.size())});
        }
        StepResult outcome;
        Visit([&](size_t i, Domain &d)
              {
            const ExplicitBlendStatistics blend{minima[4*i+1],sums[3*i+2],{int(minima[4*i+2]),int(minima[4*i+3])}};
            const real time=d._state.time+times[d._state.coordinatedStage]*d._state.trialDt;
            auto local=d.ApplyExplicit(coefficients[i],time,{blend,sums[3*i],sums[3*i+1],minima[4*i]});
            if (!local) outcome=std::move(local); });
        return Agree(std::move(outcome), "explicit group update");
    }
    catch (...)
    {
        // Peers may already be combining the stage. Never add another
        // agreement here or rely on domain-local code to terminate them.
        MPI::AbortIfSolverFailure("explicit stage failed");
        throw;
    }

    StepResult StageCoordinator::Complete(bool implicit)
    {
        if (!_ssprk)
        {
            Rates rates(Size());
            Visit([&](size_t i, Domain &d)
                  {
                auto &s=d._state;
                DNDS_check_throw_info(s.coordinatedPrepared && s.stageGroup, "missing active time group");
                if (auto *rate = s.timeStepper->GroupRate(*s.stageGroup,s.trial))
                    rates[i].Emplace(*rate); });
            if (!implicit)
                EvaluateRates(rates, false);
            if (auto status = CheckRates(rates, RatePoint::Completed); !status)
                return status;
            // GroupRate names the method-owned DIRK rate, and is null for
            // DITR and BDF. Preserve the original check of the unextended
            // rate before filling history for subsequent DIRK stages.
            if (implicit && Size() == 1 && rates.front() && At(0)->_immersed)
            {
                auto &domain = *At(0);
                const auto &stage = domain._immersed->stages.at(domain._state.stageGroup->stage);
                if (stage.extension)
                    // StoreSpatialRate already joined the terminal producer.
                    stage.Extend(domain._state.trial.CoupledField().Owned(), std::ref(rates.front()->CoupledField().Owned()));
            }
        }
        StepResult outcome;
        Visit([&](size_t, Domain &d)
              {
            if (auto result=d.FinishStageState(); !result) outcome=std::move(result); });
        return Agree(std::move(outcome), "time-group completion");
    }

    StepResult StageCoordinator::PrepareStandalone(real dt, const PolicyAdapter &adapt)
    {
        DNDS_check_throw_info(_single, "expected standalone stage controller");
        uint64_t trial = 0;
        return Run(dt, trial, [](const DomainStageGroup &) {}, [&](auto &sessions, const DomainStageGroup &)
                   {
                       NonlinearSolveGroup group;
                       group.spatial.Emplace(Spatial());
                       group.domains.emplace_back(*sessions.front());
                       if (adapt) group.policy=adapt(sessions.front()->Policy().Descriptor());
                       SolveNonlinearGroup(group);
                       return false; });
    }

    void StageCoordinator::CommitStandalone(Domain &domain)
    {
        RequireStandaloneStep(domain);
        const auto &control = domain.Discretization().Reductions();
        const real previous = domain.Time();
        {
            std::optional<Domain::CandidateReservation> reservation;
            control.LocalStage([&]
                               { reservation.emplace(domain.ReserveCandidate()); });
            domain.CommitCandidate(*reservation);
        }
        if (domain._statistics)
            HistoryBatch::RecordStatistics(domain, previous);
    }

    const EquationDofs &StageCoordinator::ResidualSingle(Domain &domain)
    {
        auto &execution = domain._execution;
        auto &state = domain._state;
        const auto &fv = domain.Discretization();
        const auto &control = fv.Reductions();
        Runtime::SessionAccess::Lease claim;
        control.LocalStage([&]
                           {
            claim = domain._trialSlot.Acquire();
            DNDS_check_throw_info(domain.LocalAdmissible(state.accepted), "accepted Cauchy mean is inadmissible"); }, "another rank rejected the idle residual");
        domain.InvalidateAcceptedObservation();
        control.LocalStage([&]
                           {
            EquationDofOperations::Copy(execution.Engine(), execution.ComputeStream(), state.trial, state.accepted);
            execution.ComputeStream().Record().WaitHost(); });
        fv.Execute(state.trial, *state.reconstruction, *execution.workspace, execution.Context(),
                   FiniteVolumeEvaluation::Spatial(state.residual, state.time));
        domain._lastFallbacks = fv.LastFaceFallbacks(*execution.workspace);
        domain._lastCharacteristicFallbacks = fv.LastCharacteristicFallbacks(*execution.workspace);
        domain.PublishFluxOrigin(false);
        return state.residual;
    }

    void Domain::CommitStep() { StageCoordinator::CommitStandalone(*this); }

    StepResult Domain::PrepareStep(real dt)
    {
        return StageCoordinator(*this).PrepareStandalone(dt);
    }
    StepResult Domain::BeginStep(real dt) { return StageCoordinator(*this).Begin(dt); }
    DomainStageGroup Domain::PrepareGroup() { return StageCoordinator(*this).PrepareGroup(); }
    StepResult Domain::ApplyExplicitGroup() { return StageCoordinator(*this).Explicit(); }
    StepResult Domain::CompleteGroup()
    {
        return StageCoordinator(*this).Complete(_state.stageGroup && _state.stageGroup->implicit);
    }
}
