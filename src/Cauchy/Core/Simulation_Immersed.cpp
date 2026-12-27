#include "Cauchy/Core/DomainInitialization.hpp"
#include "Cauchy/Core/StageCoordinator.hpp"
#include "Cauchy/Core/HistoryBatch.hpp"
#include "Cauchy/Discretization/ImmersedLoadBatch.hpp"
#include "Simulation.hpp"
#include "ImmersedExecution.hpp"
#include "CFV/Plans/DistributedInterfaceSamplingPlan.hpp"
#include "Cauchy/Interface/InterfaceCoupling.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"
#include "Cauchy/Discretization/ImmersedObservations.hpp"
#include "Cauchy/Discretization/ImmersedColumns.hpp"
#include "Cauchy/Discretization/SpatialPreparation.hpp"
#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/IO/PreparedImmersedWall.hpp"

namespace DNDS::Cauchy
{
    namespace
    {
        /// Pin a cold observation through consumption. The accepted and trial
        /// pulls are bound at setup to distinct sources, with shared receive
        /// scratch. Keep cold results separate from the trial publication.
        struct ObservationStations
        {
            Runtime::SessionAccess::Lease workspaceLease, stateLease;
            OptionalRef<const ImmersedColumnFields> fields;

            enum class Source
            {
                Accepted,
                Trial
            };
            ObservationStations(const DomainExecutionContext &context, FiniteVolume::Workspace &work,
                                FiniteVolume::ReconstructionState &reconstruction,
                                const Runtime::Array<real> &owned, bool spatial, Source source)
            {
                const auto &columns = work.immersedColumns;
                if (!columns || (!spatial && columns->Polynomial()))
                    return;
                if (spatial)
                {
                    fields.Emplace(columns->local);
                    return;
                }
                const MPIInfo control(work.owner->metrics.Communicator());
                OptionalRef<const Runtime::TransferBinding> pull;
                MPI::LocalStage(control, [&]
                                {
                    workspaceLease = work.session.Acquire();
                    stateLease = reconstruction.session.Acquire();
                    const auto &stage = reconstruction.stationMeans.value();
                    const auto &observer = columns->observation.value();
                    pull.Emplace(source == Source::Accepted ? observer.accepted.value() : stage.pull.value());
                    DNDS_check_throw_info(pull->Matches(work.owner->immersedColumns->route, owned, stage.samples),
                                          "immersed observation source changed after setup"); });
                auto &observer = *columns->observation;
                auto &engine = context.Engine();
                const auto &compute = context.ComputeStream();
                const auto import = [&](const Runtime::TransferBinding &binding)
                {
                    auto exchange = binding.SubmitAfter(engine, context.CommunicationStream(), compute.Record());
                    exchange.EnqueueWait(compute);
                };
                import(*pull);
                observer.fields.MatchReady({engine, compute}, reconstruction.stationMeans->samples, false);
                if (observer.results)
                    import(*observer.results);
                compute.Record().WaitHost();
                fields.Emplace(observer.fields);
            }
        };
    }

    Simulation::ImmersedTrial::ImmersedTrial(Simulation &simulation, real dt, real end)
        : _simulation(simulation)
    {
        _previous = simulation.BeginImmersedTrial(dt, end, _update, admission);
    }

    Simulation::ImmersedTrial::~ImmersedTrial()
    {
        if (_previous)
            _simulation._domains.front() = std::move(_previous);
    }

    void Simulation::ImmersedTrial::Commit()
    {
        auto &domain = _simulation.GetDomain(0);
        if (domain._immersed)
        {
            if (domain._immersed->alternate)
            {
                domain._coupledMiddle.reset();
            }
            domain._immersed.reset();
        }
        _simulation._immersedUpdate = _update;
        _previous.reset();
    }

    std::unique_ptr<Domain> Simulation::BeginImmersedTrial(real dt, real end, ImmersedUpdate &update, StepResult &admission)
    {
        auto &old = GetDomain(0);
        const auto &geometry = old.Discretization().PreparedGeometry();
        const auto &wall = geometry.Immersed();
        _placement.ControlContext()->LocalStage([&]
                                                {
            old.RequireAcceptedClock(_time, _step);
            DNDS_check_throw_info(wall && !old._stepClaim && !old._state.internalResume && !_activeSessions &&
                                  !_pendingRedistribution && !_stopAfterCorrection, "immersed update requires an idle complete implicit step");
            old._execution.Synchronize(); });
        const auto &config = _config.Domains().front();
        const auto &fv = old.Discretization();
        // Evaluate once on the accepted mesh. Keep separate bindings so a
        // rejected step leaves even the accepted spatial observation intact.
        std::optional<EquationDofs> donor, residual;
        std::shared_ptr<FiniteVolume::ReconstructionState> reconstruction;
        std::shared_ptr<FiniteVolume::Workspace> workspace;
        auto &exec = old._execution;
        const auto prepare = [&]
        {
            if (donor)
                return;
            donor.emplace(EquationDofOperations::NewVector(old.Dofs()));
            residual.emplace(EquationDofOperations::NewVector(old.Dofs()));
            EquationDofOperations::Copy(exec.Engine(), exec.ComputeStream(), *donor, old.Dofs());
            exec.Synchronize();
            reconstruction = fv.BuildReconstructionState(*donor);
            workspace = fv.BuildWorkspace(*donor, old.ChemicalWorkers());
            fv.Execute(*donor, *reconstruction, *workspace, exec.Context(), FiniteVolumeEvaluation::Spatial(*residual, _time));
            exec.Synchronize();
        };
        const auto oldRate = [&]
        {
            prepare();
            auto rate = EquationDofOperations::NewVector(old.Dofs());
            exec.implicit->StoreSpatialRate(*residual, rate);
            StageCoordinator stages(_domains, _spatialBatch, _controlReductions,
                                    _placement.Control(), _placement.SimulationRank(0, 0), _config.Time());
            admission = stages.CheckBeforeTransfer(rate);
            return rate.CoupledField().Owned();
        };
        const auto sample = [&](const Geom::DistributedDonorPointRoute &route)
        {
            const auto publication = fv.PublishInterfaceDonor(*donor, *reconstruction, *workspace, true);
            const auto plan = CFV::DistributedInterfaceSamplingPlan::Local(fv.Metrics(), std::nullopt, route);
            auto work = plan.BuildWorkspace(4);
            plan.EvaluateDonors(exec.Engine(), exec.ComputeStream(), publication.SamplingInputs(0), work);
            exec.Synchronize();
            return work.donorValues;
        };
        auto change = wall->Prepare(geometry, config.settings, old.Dofs().CoupledField().Owned(),
                                    oldRate, {prepare, sample}, _time, dt, end, _config.Time(), update);
        if (!change || !admission)
            return {};

        auto next = std::make_unique<Domain>(config.placement.name, std::move(change->geometry), config.settings, _config.Time(), Diagnostics::SetupProgress{}, _rank);
        next->InheritAcceptedControls(old);
        if (old._state.pressureGauge)
        {
            DNDS_check_throw_info(next->_state.pressureGauge, "immersed update changed the pressure reference type");
            *next->_state.pressureGauge = *old._state.pressureGauge;
        }
        auto &execution = next->_execution;
        execution.Synchronize();
        _placement.ControlContext()->LocalStage([&]
                                                {
            auto &owned = next->Dofs().CoupledField().Owned();
            const auto read = change->history.Read();
            auto write = owned.Write();
            for (index row = 0; row < owned.RowCount(); ++row)
                for (int j = 0; j < 4; ++j)
                    write.View()(row, j) = read.View()(row, j);
            if (change->initialRate)
            {
                next->_immersed = std::make_shared<ImmersedExecution>();
                next->_immersed->initialRate = std::move(*change->initialRate);
                next->_immersed->stages = std::move(change->stages);
            } });
        _controlReductions.LocalStage([&]
                                      { DNDS_check_throw_info(next->LocalAdmissible(next->Dofs()), "inadmissible immersed history"); }, "inadmissible immersed history on a peer");
        EquationDofOperations::Copy(execution.Engine(), execution.ComputeStream(), next->_state.trial, next->Dofs());
        execution.Synchronize();
        next.swap(_domains.front());
        return next;
    }

    void DomainInitialization::BindImmersed(Domain &domain)
    {
        const auto &group = *domain._state.stageGroup;
        if (group.coupledStages == 2 && domain._immersed->alternate)
            return;
        domain._immersed->alternate.reset();
        if (!group.implicit)
            return;
        const int stage = group.coupledStages == 2 ? 0 : group.stage;
        const auto &binding = domain._immersed->stages.at(stage);
        if (!binding.geometry)
            return;
        auto &state = domain._state.timeStepper->GroupState(group, domain._state.trial, 0);
        const auto &settings = domain._problem.finiteVolume.Settings();
        auto fv = domain._problem.finiteVolume.WithImmersedStage(*binding.geometry);
        auto prepared = SpatialPreparation::Build(MPIInfo(fv.Metrics().Communicator()),
                                                  {SpatialPreparation::Input{fv, state, domain._execution.ChemicalWorkers(),
                                                                             FiniteVolume::WorkspaceOptions{FiniteVolume::RHSKernelPolicy::Auto, true, true}}});
        auto &workspace = prepared.front().workspace;
        auto &reconstruction = prepared.front().reconstruction;
        auto solver = std::make_shared<NonlinearSolver>(fv, state, reconstruction, workspace,
                                                        domain._execution.Context(), settings,
                                                        Algebra::ComponentSelection(state.ComponentNumber(), domain._ditrComponents),
                                                        domain._state.pressureGauge);
        solver->UpdateImplicitSettings(domain._implicitControls);
        domain._immersed->alternate.emplace(ImmersedExecution::Operator{stage, std::move(fv), std::move(workspace),
                                                                        std::move(reconstruction), std::move(solver)});
        if (group.coupledStages == 2)
            domain._immersed->middleResidual.emplace(EquationDofOperations::NewVector(state));
    }

    NonlinearSolver &Domain::StageSolver(int stage) const
    {
        if (_immersed && _immersed->alternate && _immersed->alternate->stage == stage)
            return *_immersed->alternate->solver;
        return *_execution.implicit;
    }

    ImmersedLoads Simulation::MeasureImmersedLoads(std::optional<index> body)
    {
        DNDS_check_throw_info(_config.Domains().front().settings.immersedWall.enabled && !_awaitingImmersedRestart,
                              "immersed loads require an initialized immersed simulation");
        auto &domain = GetDomain(0);
        _placement.ControlContext()->LocalStage([&]
                                                {
            domain.RequireAcceptedClock(_time, _step);
            DNDS_check_throw_info(!domain._stepClaim && !_activeSessions, "immersed loads require a quiescent accepted state");
            domain._execution.Synchronize(); });
        return HistoryBatch::ObserveImmersed(domain, {body}).front();
    }

    // No numerical storage is retained. A new FV evaluation invalidates this
    // summary, even if its observation clock and accepted means are identical.
    struct FiniteVolume::Workspace::LoadObservation
    {
        std::vector<std::optional<index>> bodies;
        std::vector<ImmersedLoads> loads;
        ArrayPublication means;
        real time;
        bool reconstructed;

        LoadObservation(const std::vector<std::optional<index>> &requested, const R::Array<real> &state, real t, bool spatial)
            : bodies(requested), means(state), time(t), reconstructed(spatial)
        {
        }
    };

    std::vector<ImmersedLoads> HistoryBatch::ObserveImmersed(Domain &domain, const std::vector<std::optional<index>> &bodies,
                                                             OptionalRef<std::vector<ImmersedSiteObservation>> rows)
    {
        const auto &fv = domain.Discretization();
        const ImmersedLoadBatch batch(fv.Metrics().Communication(), bodies, rows);
        const auto &geometry = fv.PreparedGeometry();
        DNDS_check_throw_info(geometry.Immersed(), "physical observation requires an immersed domain");
        const bool projected = !fv.Settings().immersedWall.Reconstructed();
        auto &work = *domain._execution.workspace;
        const auto &mean = domain.Dofs().CoupledField();
        const auto &owned = mean.Owned();
        auto &reconstruction = *domain._state.reconstruction;
        // The terminal implicit observation uses the trial rows subsequently
        // copied into the accepted state. Check both ends of that publication.
        // Explicit updates, a restart or external writes can invalidate it.
        const bool prepared = !projected && !domain._stepClaim && work.boundaryMomentumCurrent &&
                              domain._fluxMeanEpochs.front() == owned.MutationEpoch() && work.rhsState &&
                              work.rhsState->Current(domain._state.trial, work.incoming, domain._state.time) &&
                              (!fv.PolynomialReconstruction() ||
                               (reconstruction.FinalizedCurrent() && work.rhsCoefficients &&
                                work.rhsCoefficients->Current(reconstruction.FinalizedValues())));
        // Versions advance on completion. Never answer through a live writer.
        // A single stale rank must switch every rank to the same station route.
        const bool readable = owned.Storage().IsReadyForRead() &&
                              (!fv.PolynomialReconstruction() ||
                               (reconstruction.WarmValues().PhysicalField(0).Owned().Storage().IsReadyForRead() &&
                                reconstruction.FinalizedValues().PhysicalField(0).Owned().Storage().IsReadyForRead()));
        auto &cache = work.physicalLoads;
        const bool hit = readable && !rows && cache && cache->time == domain._state.time &&
                         cache->means.Current(owned) &&
                         std::all_of(bodies.begin(), bodies.end(), [&](auto id)
                                     { return std::find(cache->bodies.begin(), cache->bodies.end(), id) != cache->bodies.end(); });
        // The all-rank readiness decision selects one of the two cache
        // predicates, so a cold rank cannot take a different donor path.
        int conditions[]{readable ? int(prepared) : -1, int(hit && !cache->reconstructed), int(hit && cache->reconstructed)};
        fv.Reductions().Reduce<Runtime::Reduction::Min>(SpanView<int>{conditions, 3});
        const int spatial = conditions[0];
        DNDS_check_throw_info(spatial >= 0, "immersed loads require completed accepted state and reconstruction writes");
        if (conditions[1 + spatial])
        {
            std::vector<ImmersedLoads> result;
            for (const auto id : bodies)
                result.push_back(cache->loads.at(std::find(cache->bodies.begin(), cache->bodies.end(), id) - cache->bodies.begin()));
            return result;
        }

        std::shared_ptr<FiniteVolume::Workspace::LoadObservation> next;
        CFV::DonorInputs inputs(mean);
        fv.Metrics().Communication()->LocalStage([&]
                                                 {
            next = std::make_shared<FiniteVolume::Workspace::LoadObservation>(bodies, owned, domain._state.time, bool(spatial));
            if (spatial)
                inputs = fv.PublishInterfaceDonor(domain._state.trial, reconstruction, work, true).SamplingInputs(0); });

        const ObservationStations columns(domain._execution.Context(), work, reconstruction, owned, spatial, ObservationStations::Source::Accepted);
        next->loads = projected ? batch.Projected(*geometry.Immersed(), geometry, owned, domain._state.time)
                                : batch.Reconstructed(ImmersedObservations::Of(fv), fv, inputs, columns.fields,
                                                      domain._execution.ComputeStream().Context());
        cache = std::move(next);
        return cache->loads;
    }

    PreparedImmersedWall Domain::CaptureImmersedWall(bool internal, index sequence)
    {
        return HistoryBatch::CaptureImmersedWall(*this, internal, sequence);
    }

    PreparedImmersedWall HistoryBatch::CaptureImmersedWall(Domain &domain, bool internal, index sequence)
    {
        const FiniteVolume *fv = &domain._problem.finiteVolume;
        const EquationDofs *state = &domain._state.accepted;
        real time = domain._state.time;
        ImmersedObservationMetadata metadata;
        metadata.internal = internal;
        metadata.sequence = sequence;
        metadata.acceptedStep = domain._state.epoch.acceptedStep;
        metadata.trial = internal ? domain._state.trialEpoch.trial : domain._state.epoch.trial;
        if (internal)
        {
            DNDS_check_throw_info(domain._stepClaim && domain._state.timeStepper && domain._state.stageGroup,
                                  "internal physical wall output needs an active implicit stage");
            const auto &group = *domain._state.stageGroup;
            const int coupled = group.coupledStages == 2 ? 1 : 0;
            metadata.stage = group.stage;
            metadata.coupledStage = group.coupledStages == 2 ? coupled : -1;
            // A moving DIRK stage may use a different mask and solver.
            // Read the same cursor as the internal snapshot manifest.
            const auto &solve = group.coupledStages == 2 ? *domain._state.coupledNonlinear : domain.StageSolver(group.stage).State();
            metadata.attempt = solve.attempt;
            // Match the completed correction in the internal snapshot key.
            metadata.iteration = group.coupledStages == 2 || solve.terminal ? solve.iteration : solve.iteration + 1;
            state = &domain._state.timeStepper->GroupState(group, domain._state.trial, coupled);
            time = group.times[size_t(coupled)];
            if (domain._immersed && domain._immersed->alternate && group.coupledStages != 2 &&
                domain._immersed->alternate->stage == group.stage)
                fv = &domain._immersed->alternate->volume;
        }
        const auto &geometry = fv->PreparedGeometry();
        DNDS_check_throw_info(geometry.Immersed(), "physical wall capture requires an immersed domain");
        const auto &wall = *geometry.Immersed();
        const auto context = fv->Metrics().Communication();
        std::vector<ImmersedSiteObservation> rows;
        if (!internal)
        {
            // Keep each reduced body result for an accompanying force
            // history row. Only the detached output retains the site rows.
            std::vector<std::optional<index>> bodies;
            for (const auto &body : wall.bodies)
                bodies.emplace_back(body.surface.Body());
            ObserveImmersed(domain, bodies, std::ref(rows));
        }
        else
        {
            if (!fv->Settings().immersedWall.Reconstructed())
                wall.Measure(geometry, state->CoupledField().Owned(), time, {}, std::ref(rows));
            else
            {
                auto *work = domain._execution.workspace.get();
                auto *reconstruction = domain._state.reconstruction.get();
                if (domain._immersed && domain._immersed->alternate && fv == &domain._immersed->alternate->volume)
                {
                    work = domain._immersed->alternate->workspace.get();
                    reconstruction = domain._immersed->alternate->reconstruction.get();
                }
                const auto &mean = state->CoupledField();
                const bool prepared = work->boundaryMomentumCurrent && work->rhsState &&
                                      work->rhsState->Current(*state, work->incoming, time) &&
                                      (!fv->PolynomialReconstruction() ||
                                       (reconstruction->FinalizedCurrent() && work->rhsCoefficients &&
                                        work->rhsCoefficients->Current(reconstruction->FinalizedValues())));
                const int spatial = fv->Reductions().Value<Runtime::Reduction::Min>(int(prepared));
                CFV::DonorInputs inputs(mean);
                if (spatial)
                    context->LocalStage([&]
                                        { inputs = fv->PublishInterfaceDonor(*state, *reconstruction, *work, true).SamplingInputs(0); });
                const ObservationStations columns(domain._execution.Context(), *work, *reconstruction, mean.Owned(), spatial, ObservationStations::Source::Trial);
                ImmersedObservations::Of(*fv).Measure(*fv, inputs, {}, columns.fields,
                                                      domain._execution.ComputeStream().Context(), std::ref(rows));
            }
        }
        const auto stages = wall.At(time, context);
        std::vector<Geom::Cartesian::PhysicalWallCell> cells;
        if (wall.stationary)
            cells = wall.stationary->OutputCells();
        else
            for (size_t b = 0; b < wall.bodies.size(); ++b)
            {
                auto part = wall.bodies[b].surface.OutputCells(stages[b].pose);
                cells.insert(cells.end(), part.begin(), part.end());
            }
        return PreparedImmersedWall::Capture(context, std::move(cells), rows, time, geometry.Dimension(), fv->Equation().IsACM(), metadata);
    }
}
