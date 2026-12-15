#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Core/ConnectedPressureGauge.hpp"
#include "Cauchy/Geometry/TreeOversetRuntime.hpp"
#include "Cauchy/Implicit/RankLinearSystem.hpp"
#include "DNDS/Diagnostics/Timeline.hpp"
#include "Cauchy/Interface/InterfaceCoupling.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/MPI/Failure.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>

namespace DNDS::Cauchy
{
    namespace
    {
        /// Shared completion/publication gate for one globally ordered
        /// interface value round. Every local domain imports the same event;
        /// the first dependent consumer publishes once, later consumers only
        /// bind their receiver packet.
        class CoordinatedInterfaceRefresh
        {
            std::mutex _mutex;
            InterfaceCoupling::RefreshOperation _operation;
            Runtime::StreamEvent _completion;

        public:
            explicit CoordinatedInterfaceRefresh(
                InterfaceCoupling::RefreshOperation operation)
                : _operation(std::move(operation)),
                  _completion(_operation.CompletionEvent()) {}
            Runtime::StreamEvent CompletionEvent() const
            {
                return _completion;
            }
            void Complete()
            {
                std::lock_guard<std::mutex> lock(_mutex);
                if (!_operation.Finished())
                    _operation.PublishReady();
            }
            /// Controller-side policy boundary, including ranks with no local
            /// receiver domain. Those ranks have no FV consumer to drive this
            /// event, but must retire their accepted interface transfers too.
            void Finish()
            {
                CompletionEvent().WaitHost();
                Complete();
            }
            std::optional<BoundaryInputs> Inputs(index domain)
            {
                std::lock_guard<std::mutex> lock(_mutex);
                return _operation.Inputs(domain);
            }
            std::optional<BoundaryInputs> PendingInputs(index domain)
            {
                std::lock_guard<std::mutex> lock(_mutex);
                return _operation.PendingInputs(domain);
            }
        };
    }
    StepResult Simulation::Advance(real dt,
                                   std::optional<real> acceptedTime)
    {
        const TimelineScope timeline("Cauchy/Step", std::int64_t(_step));
        DNDS_check_throw_info(!_awaitingOversetRestart && !_awaitingImmersedRestart, "read accepted moving geometry fields before stepping");
        real limits[2]{dt, -dt};
        int valid = std::isfinite(dt) && dt > 0;
        valid = _controlReductions.Value<Runtime::Reduction::Min>(valid);
        DNDS_check_throw_info(valid, "invalid coordinated Cauchy timestep");
        _controlReductions.Reduce<Runtime::Reduction::Min>(
            SpanView<real>{limits, 2});
        DNDS_check_throw_info(limits[0] == -limits[1], "simulation ranks requested different timesteps");
        const bool movingOverset = _tree && _config.TreeOverset()->motionInterval > 0;
        int targetFlags[2]{int(acceptedTime.has_value()), -int(acceptedTime.has_value())};
        _controlReductions.Reduce<Runtime::Reduction::Min>(
            SpanView<int>{targetFlags, 2});
        DNDS_check_throw_info(targetFlags[0] == -targetFlags[1], "simulation ranks disagree on exact accepted-time snapping");
        real acceptedTarget = acceptedTime.value_or(0);
        if (acceptedTime)
        {
            real targets[2]{acceptedTarget, -acceptedTarget};
            _controlReductions.Reduce<Runtime::Reduction::Min>(
                SpanView<real>{targets, 2});
            DNDS_check_throw_info(targets[0] == -targets[1] && std::isfinite(acceptedTarget) && acceptedTarget > _time,
                                  "simulation ranks requested different or invalid exact accepted times");
            const real expected = _time + dt;
            const real tolerance = 8 * std::numeric_limits<real>::epsilon() *
                                   std::max({real(1), std::abs(expected), std::abs(acceptedTarget)});
            DNDS_check_throw_info(std::abs(expected - acceptedTarget) <= tolerance,
                                  "exact accepted time is inconsistent with the requested timestep");
        }
        // Check all externally supplied clock values before an endpoint
        // can consume a pending reassembly or advance the BG lifetime.
        if (movingOverset)
        {
            DNDS_check_throw_info(std::isfinite(dt) && dt > 0 && dt <= _config.TreeOverset()->motionInterval + 32 * std::numeric_limits<real>::epsilon() * std::max(real(1), std::abs(_time)),
                                  "invalid step or step larger than the overset interval");
            const real remaining = PreparePhysicalInterval();
            DNDS_check_throw_info(dt <= remaining + 32 * std::numeric_limits<real>::epsilon() * std::max(real(1), std::abs(_time)),
                                  "physical step exceeds the admitted overset interval");
        }
        std::optional<ImmersedTrial> immersed;
        if (_config.Domains().front().settings.immersedWall.enabled)
        {
            immersed.emplace(*this, dt, acceptedTime.value_or(_time + dt));
            if (!immersed->admission)
                return immersed->admission;
        }
        // A one-domain simulation is the degenerate coordinated case. Keep one
        // accepted-step transaction and one stage cursor regardless of rank
        // placement; standalone Domain::Advance remains a debugging oracle.
        {
            uint64_t trialIdentifier = 0;
            const auto localPhase = [&](const auto &action, const std::string &name)
            {
                // Numerical rejection is a normal result, already agreed on
                // each domain. Unexpected exceptions abort before this control
                // agreement; they must never masquerade as a rejected step.
                int ready = 1;
                std::string error;
                for (index iDomain = 0; iDomain < index(_domains.size()); ++iDomain)
                    if (_domains[iDomain])
                    {
                        if constexpr (std::is_same_v<decltype(action(iDomain, *_domains[iDomain])), StepResult>)
                        {
                            auto result = action(iDomain, *_domains[iDomain]);
                            if (!result)
                            {
                                ready = 0;
                                error = std::move(result.reason);
                            }
                        }
                        else
                            action(iDomain, *_domains[iDomain]);
                    }
                ready = _controlReductions.Value<Runtime::Reduction::Min>(ready);
                return ready ? StepResult{} : StepResult::Rejected("coordinated " + name + " rejected; accepted states unchanged: " + error);
            };
            const auto ports = [&](bool prepared, int coupledStage)
            {
                std::vector<InterfaceDomainInput> inputs(_domains.size());
                for (index iDomain = 0; iDomain < index(_domains.size()); ++iDomain)
                    if (auto &domain = _domains[iDomain])
                        inputs[iDomain] = {
                            domain->PublishInterfaceDonor(coupledStage, prepared)};
                return inputs;
            };
            const auto refresh = [&](real time, int stage, bool prepared,
                                     bool acceptedSnapshot = false,
                                     int coupledStage = 0,
                                     std::optional<index> nonlinearIteration = {})
            {
                StateEpoch epoch;
                epoch.acceptedStep = _step + uint64_t(acceptedSnapshot);
                epoch.trial = trialIdentifier;
                epoch.stage = stage;
                epoch.coupledStage = coupledStage;
                epoch.couplingIteration = nonlinearIteration
                                              ? uint64_t(*nonlinearIteration)
                                              : uint64_t(prepared);
                const bool rematched = movingOverset && !_interfaces->HasVolumeTime(coupledStage, time);
                if (rematched)
                {
                    const real start = MPI_Wtime();
                    _interfaces->SetVolumeRoutes(_config, _tree->Routes(_config, _placement, time), time, coupledStage);
                    _overset.stageRoutesSeconds += MPI_Wtime() - start;
                    ++_overset.stageRoutes;
                }
                _interfaces->Refresh(ports(prepared, coupledStage), time, epoch);
                if (rematched && _pressureGauge && _pressureGauge->Enabled())
                    _pressureGauge->ValidateStage(_config, _domains, _interfaces->DonorRows(coupledStage));
                localPhase([&](index iDomain, Domain &domain)
                           {
                    if (const auto input = _interfaces->Inputs(iDomain))
                        domain.BindInterfaceInputs(*input, coupledStage); }, "interface binding");
            };
            const auto beginNonlinearRefresh =
                [&](real stageTime, int stage, int coupledStage,
                    index iteration)
            {
                DNDS_check_throw_info(
                    _interfaces &&
                        _interfaces->RefreshEveryNonlinearIteration(),
                    "nonlinear interface refresh requested for a frozen cadence");
                localPhase(
                    [&](index, Domain &domain)
                    {
                        domain.PrepareInterface(coupledStage, true, stageTime);
                    },
                    "nonlinear interface donor reconstruction");
                StateEpoch epoch;
                epoch.acceptedStep = _step;
                epoch.trial = trialIdentifier;
                epoch.stage = stage;
                epoch.coupledStage = coupledStage;
                epoch.couplingIteration = uint64_t(iteration);
                auto publication =
                    std::make_shared<CoordinatedInterfaceRefresh>(
                        _interfaces->BeginValueRefresh(
                            ports(true, coupledStage), stageTime, epoch));
                const auto completion = publication->CompletionEvent();
                for (index iDomain = 0; iDomain < index(_domains.size());
                     ++iDomain)
                    if (auto &domain = _domains[size_t(iDomain)])
                    {
                        if (!domain->Discretization().HasInterfaces())
                            continue;
                        auto receiver = domain->PrepareInterfaceReceiver(coupledStage);
                        QueuedEvaluationDependency dependency;
                        dependency.completion = completion;
                        dependency.owner = publication;
                        if (auto packet = publication->PendingInputs(iDomain))
                            dependency.incoming = std::make_shared<const BoundaryInputs>(std::move(*packet));
                        dependency.publish =
                            [publication, receiver = std::move(receiver), iDomain]
                        {
                            publication->Complete();
                            if (const auto input = publication->Inputs(iDomain))
                                receiver(*input);
                        };
                        domain->SetEvaluationDependency(
                            std::move(dependency));
                    }
                return publication;
            };
            const auto solveGroup = [&](auto &sessions,
                                        const DomainStageGroup &description)
            {
                const TimelineScope stageTimeline("Cauchy/Stage", description.stage);
                if (movingOverset && _rankLinear)
                {
                    const real start = MPI_Wtime();
                    auto graph = std::make_unique<RankLinearSystem>(_config, _placement, _interfaces->DonorRows(0), description.times[0]);
                    if (description.coupledStages == 2)
                        graph->SetEndpoint(_config, _interfaces->DonorRows(1), description.times[1]);
                    _rankLinear = std::move(graph);
                    _overset.stageGraphSeconds += MPI_Wtime() - start;
                    _overset.stageGraphs += description.coupledStages;
                }
                NonlinearSolveGroup group;
                group.rankLinear = _rankLinear.get();
                group.communication = _placement.ControlContext();
                group.reductions = &_controlReductions;
                group.policy = _updatePolicy;
                group.ditrConfirmations = _config.Time().ditr.confirmations;
                group.collectiveChecks = _nonlinearCollectiveChecks;
                if (_stopAfterCorrection)
                    group.stopAfterCorrection = [&]
                    {
                        const bool beforeUpdate = _updatePolicy->Descriptor().observation == NonlinearDetail::ResidualObservation::BeforeUpdate;
                        return _stopAfterCorrection(description.stage, group.Iteration() + index(beforeUpdate));
                    };
                for (auto &session : sessions)
                    if (session)
                        group.domains.emplace_back(*session);
                std::shared_ptr<CoordinatedInterfaceRefresh> publication;
                group.refreshInterfaces = [&](int coupledStage, index iteration)
                {
                    if (!_interfaces ||
                        !_interfaces->RefreshEveryNonlinearIteration())
                        return;
                    publication = beginNonlinearRefresh(
                        description.times[size_t(coupledStage)],
                        description.stage, coupledStage,
                        iteration);
                };
                group.finishInterfaces = [&]
                {
                    for (auto &domain : _domains)
                        if (domain)
                            domain->DrainEvaluationDependency();
                    if (publication)
                        publication->Finish();
                    publication.reset();
                };
                if (_pressureGauge)
                    group.projectPressure = [&]
                    {
                        for (int stage = 0; stage < description.coupledStages; ++stage)
                            _pressureGauge->ProjectStage(stage);
                    };
                group.afterPublication = [&](index iteration, bool)
                {
                    if (_pendingRedistribution && iteration >= _pendingRedistribution->afterIteration)
                        ApplyPendingRedistribution(sessions);
                };
                // Exactly one dispatch. The selected policy owns its entire
                // nonlinear loop and orders interface/domain sweeps itself.
                struct ActiveSessionsGuard
                {
                    std::vector<std::optional<NonlinearSession>> *&slot;
                    ActiveSessionsGuard(std::vector<std::optional<NonlinearSession>> *&s,
                                        std::vector<std::optional<NonlinearSession>> &target) : slot(s)
                    {
                        slot = &target;
                    }
                    ~ActiveSessionsGuard() { slot = nullptr; }
                } activeGuard(_activeSessions, sessions);
                SolveNonlinearGroup(group);
                return group.Interrupted();
            };
            std::vector<std::optional<Domain::CandidateReservation>> candidates(_domains.size());
            const auto prepareAndCommit = [&]() -> StepResult
            {
                if (auto start = localPhase([&](index, Domain &domain)
                                            {
                    auto &control = domain;
                    control.Discretization().Reductions().LocalStage([&]
                    {
                        control.RequireAcceptedClock(_time, _step);
                    });
                    return control.BeginStep(dt); }, "step preparation");
                    !start)
                    return start;
                if (Local(0))
                    trialIdentifier = _domains[0]->TrialIdentifier();
                MPI_Bcast(&trialIdentifier, 1, MPI_UINT64_T, _placement.SimulationRank(0, 0), _placement.Control());
                int more = Local(0) ? int(_domains[0]->HasNextGroup()) : 0;
                MPI_Bcast(&more, 1, MPI_INT, _placement.SimulationRank(0, 0),
                          _placement.Control());
                while (more)
                {
                    std::vector<std::optional<DomainStageGroup>> prepared(_domains.size());
                    localPhase([&](index iDomain, Domain &domain)
                               { prepared[size_t(iDomain)] = domain.PrepareGroup(); },
                               "time-group preparation");
                    int shape[3]{};
                    std::array<real, 2> times{};
                    if (Local(0))
                    {
                        const auto &group = *prepared[0];
                        shape[0] = group.stage;
                        shape[1] = group.coupledStages;
                        shape[2] = int(group.implicit);
                        times = group.times;
                    }
                    MPI_Bcast(shape, 3, MPI_INT, _placement.SimulationRank(0, 0),
                              _placement.Control());
                    MPI_Bcast(times.data(), 2, MPI_DOUBLE,
                              _placement.SimulationRank(0, 0), _placement.Control());
                    const DomainStageGroup group{shape[0], shape[1], shape[2] != 0, times};
                    localPhase([&](index iDomain, Domain &)
                               {
                        const auto &local = *prepared[size_t(iDomain)];
                        DNDS_check_throw_info(
                            local.stage == group.stage &&
                                local.coupledStages == group.coupledStages &&
                                local.implicit == group.implicit &&
                                local.times == group.times,
                            "domain time-group descriptions differ"); },
                               "time-group agreement");
                    // This loop prepares independent frozen stage packets.
                    // Nonlinear update ordering belongs to the chosen policy.
                    if (_interfaces)
                        for (int slot = 0; slot < group.coupledStages; ++slot)
                        {
                            const real time = group.times[size_t(slot)];
                            localPhase([&](index, Domain &domain)
                                       { domain.PrepareInterface(slot, false, time); },
                                       "interface predictor halos");
                            refresh(time, group.stage, false, false, slot);
                            const int sweeps = group.implicit ? 1 : InitialTraceSweeps();
                            for (int sweep = 0; sweep < sweeps; ++sweep)
                            {
                                localPhase([&](index, Domain &domain)
                                           { domain.PrepareInterface(slot, true, time); },
                                           "interface donor reconstruction");
                                refresh(time, group.stage, true, false, slot);
                            }
                        }

                    if (group.implicit)
                    {
                        std::vector<std::optional<NonlinearSession>> sessions(_domains.size());
                        localPhase([&](index iDomain, Domain &domain)
                                   {
                            sessions[size_t(iDomain)] = domain.PrepareGroupSolve();
                            DNDS_check_throw_info(sessions[size_t(iDomain)],
                                                  "implicit group has no solve record"); },
                                   "nonlinear group preparation");
                        if (solveGroup(sessions, group))
                            return StepResult::Interrupted();
                        if (auto result = localPhase(
                                [&](index iDomain, Domain &domain)
                                { return domain.FinishGroupSolve(*sessions[size_t(iDomain)]); },
                                "nonlinear group completion");
                            !result)
                            return result;
                    }
                    else if (auto result = localPhase(
                                 [](index, Domain &domain)
                                 { return domain.ApplyExplicitGroup(); },
                                 "explicit group update");
                             !result)
                        return result;
                    if (auto result = localPhase(
                            [](index, Domain &domain)
                            { return domain.CompleteGroup(); },
                            "time-group completion");
                        !result)
                        return result;
                    more = Local(0) ? int(_domains[0]->HasNextGroup()) : 0;
                    MPI_Bcast(&more, 1, MPI_INT, _placement.SimulationRank(0, 0),
                              _placement.Control());
                }
                if (_interfaces)
                {
                    localPhase([](index, Domain &domain)
                               {
                                   // An idle residual must read the accepted
                                   // endpoint packet, never the previous
                                   // nonlinear evaluation's queued input.
                                   domain._execution.Context().ClearEvaluationDependency();
                                   domain.PrepareInterface(0, false, 0); }, "accepted-time predictor halos");
                    // The accepted packet must use the exact controller
                    // clock. A rounded (_time + dt) can differ by an ulp.
                    const real endpoint = _config.Time().steady ? _time : acceptedTime.value_or(_time + dt);
                    refresh(endpoint, 0, false, true);
                    // DITR evaluates its initial rate during BeginStep,
                    // before the first per-group packet refresh.
                    if (movingOverset || (_tree && _config.Time().method == "ditr"))
                        for (int sweep = 0; sweep < InitialTraceSweeps(); ++sweep)
                        {
                            localPhase([&](index, Domain &domain)
                                       { domain.PrepareInterface(0, true, endpoint); },
                                       "accepted overset traces");
                            refresh(endpoint, 0, true, true);
                        }
                    if (movingOverset && _config.TreeOverset()->initialRate.checkEndpoint)
                        if (auto result = CheckOversetEndpoint(endpoint); !result)
                            return result;
                }
                // Only local lease acquisition belongs in this control-stage
                // catch. Domain solves above contain MPI and must not be caught
                // and followed by an unrelated control reduction on local failure.
                try
                {
                    _controlReductions.LocalStage([&]
                                                  {
                    for (index iDomain = 0; iDomain < index(_domains.size()); ++iDomain)
                        if (auto &domain = _domains[iDomain])
                            candidates[iDomain].emplace(domain->ReserveCandidate()); });
                }
                catch (...)
                {
                    MPI::AbortIfSolverFailure("Cauchy coordinated state reservation failed");
                    candidates.clear();
                    for (auto &domain : _domains)
                        if (domain)
                            domain->DiscardStep();
                    if (_interfaces)
                    {
                        _interfaces->Discard();
                        for (index iDomain = 0; iDomain < index(_domains.size()); ++iDomain)
                            if (_domains[iDomain])
                                if (const auto input = _interfaces->Inputs(iDomain))
                                    _domains[iDomain]->BindInterfaceInputs(*input);
                    }
                    throw;
                }
                for (index iDomain = 0; iDomain < index(_domains.size()); ++iDomain)
                    if (_domains[iDomain])
                        _domains[iDomain]->CommitCandidate(*candidates[iDomain]);
                if (_interfaces)
                    _interfaces->Commit();
                return {};
            };
            const auto result = prepareAndCommit();
            if (!result)
            {
                for (index iDomain = 0; iDomain < index(_domains.size()); ++iDomain)
                {
                    candidates[iDomain].reset();
                    if (_domains[iDomain])
                    {
                        _domains[iDomain]->_execution.Context().ClearEvaluationDependency();
                        _domains[iDomain]->DiscardStep();
                    }
                }
                if (_interfaces)
                {
                    _interfaces->Discard();
                    // Restore only ready accepted packets. No donor search,
                    // payload transfer or physical recomputation is needed.
                    for (index iDomain = 0; iDomain < index(_domains.size()); ++iDomain)
                        if (_domains[iDomain])
                            if (const auto input = _interfaces->Inputs(iDomain))
                                _domains[iDomain]->BindInterfaceInputs(*input);
                }
                return result;
            }
            const real previousTime = _time;
            if (!_config.Time().steady)
            {
                _time = acceptedTime.value_or(_time + dt);
                for (auto &domain : _domains)
                    if (domain)
                        domain->SnapAcceptedTime(_time);
            }
            ++_step;
            if (immersed)
                immersed->Commit();
            if (_config.Output().statistics.enabled)
            {
                candidates.clear();
                _controlReductions.LocalStage([&]
                                              {
                    for (auto &domain : _domains)
                        if (domain)
                            domain->RecordStatistics(previousTime); });
            }
            return {};
        }
    }
}
