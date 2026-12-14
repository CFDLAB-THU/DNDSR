#include "Simulation.hpp"
#include "ImmersedExecution.hpp"
#include "CFV/Plans/DistributedInterfaceSamplingPlan.hpp"
#include "Cauchy/Interface/InterfaceCoupling.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"

namespace DNDS::Cauchy
{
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
                domain._execution.coupledMiddleOwner.reset();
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
            admission = old.ValidateAlgebraicRate(rate, "accepted state before immersed transfer");
            return rate.CoupledField().Owned();
        };
        const auto sample = [&](const Geom::DistributedDonorPointRoute &route)
        {
            prepare();
            const auto publication = fv.PublishInterfaceDonor(*donor, *reconstruction, *workspace, true);
            const CFV::DistributedInterfaceSamplingPlan plan(fv.Metrics(), std::nullopt, route);
            auto work = plan.BuildWorkspace(4);
            Runtime::Array<real> samples(Runtime::RowLayout::Dense(route.Size(), 4));
            plan.EvaluateCoupled(publication.SamplingInputs(0), work, samples);
            return samples;
        };
        auto change = wall->Prepare(geometry, config.settings, old.Dofs().CoupledField().Owned(),
                                    oldRate, sample, _time, dt, end, _config.Time(), update);
        if (!change || !admission)
            return {};

        auto next = std::make_unique<Domain>(config.placement.name, std::move(change->geometry), config.settings, _config.Time());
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
        DNDS_check_throw_info(next->Admissible(next->Dofs()), "inadmissible immersed history");
        EquationDofOperations::Copy(execution.Engine(), execution.ComputeStream(), next->_state.trial, next->Dofs());
        execution.Synchronize();
        next.swap(_domains.front());
        return next;
    }

    void Domain::PrepareImmersedStage()
    {
        const auto &group = *_state.stageGroup;
        // The controller and the coupled-session constructor can both
        // request this same DITR group. Keep its bound middle operator.
        if (group.coupledStages == 2 && _immersed->alternate)
            return;
        _immersed->alternate.reset();
        if (!group.implicit)
            return;
        const int stage = group.coupledStages == 2 ? 0 : group.stage;
        const auto &binding = _immersed->stages.at(stage);
        if (!binding.geometry)
            return;
        auto &state = _state.timeStepper->GroupState(group, _state.trial, 0);
        const auto &settings = _problem.finiteVolume.Settings();
        auto fv = _problem.finiteVolume.WithImmersedStage(*binding.geometry);
        auto workspace = fv.BuildWorkspace(state, _execution.ChemicalWorkers(),
                                           FiniteVolume::WorkspaceOptions{FiniteVolume::RHSKernelPolicy::Auto, true, true});
        auto reconstruction = fv.BuildReconstructionState(state);
        auto solver = std::make_shared<NonlinearSolver>(fv, state, reconstruction, workspace,
                                                        _execution.Context(), settings,
                                                        Algebra::ComponentSelection(state.ComponentNumber(), _ditrComponents),
                                                        _state.pressureGauge);
        solver->UpdateImplicitSettings(_implicitControls);
        _immersed->alternate.emplace(ImmersedExecution::Operator{stage, std::move(fv), std::move(workspace),
                                                                 std::move(reconstruction), std::move(solver)});
        if (group.coupledStages == 2)
            _immersed->middleResidual.emplace(EquationDofOperations::NewVector(state));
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
        const auto &geometry = domain.Discretization().PreparedGeometry();
        return geometry.Immersed()->Measure(geometry, domain.Dofs().CoupledField().Owned(), _time, body);
    }
}
