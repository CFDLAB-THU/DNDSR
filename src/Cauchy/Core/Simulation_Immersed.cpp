#include "Simulation.hpp"
#include "Cauchy/Discretization/ImmersedWall.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"

namespace DNDS::Cauchy
{
    Simulation::ImmersedTrial::ImmersedTrial(Simulation &simulation, real end)
        : _simulation(simulation)
    {
        _previous = simulation.BeginImmersedTrial(end, _update);
    }

    Simulation::ImmersedTrial::~ImmersedTrial()
    {
        if (_previous)
            _simulation._domains.front() = std::move(_previous);
    }

    void Simulation::ImmersedTrial::Commit()
    {
        _simulation._immersedUpdate = _update;
        _previous.reset();
    }

    std::unique_ptr<Domain> Simulation::BeginImmersedTrial(real end, ImmersedUpdate &update)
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
        const auto &input = old.Dofs().CoupledField().Owned();
        auto change = wall->Prepare(geometry, input, _time, end, _config.Time(), update);
        if (!change)
            return {};

        const auto &config = _config.Domains().front();
        auto next = std::make_unique<Domain>(config.placement.name, std::move(change->geometry), config.settings, _config.Time());
        next->InheritAcceptedControls(old);
        if (old._state.pressureGauge)
        {
            DNDS_check_throw_info(next->_state.pressureGauge, "immersed update changed the pressure reference type");
            *next->_state.pressureGauge = *old._state.pressureGauge;
        }
        // Restrict all reads of the accepted field to surviving independent
        // rows. Fresh means were fitted collectively at the OLD pose.
        auto &execution = next->_execution;
        execution.Synchronize();
        _placement.ControlContext()->LocalStage([&]
                                                {
            const auto &target = next->Discretization().PreparedGeometry();
            target.VisitSource([&](const auto &source)
            {
                if constexpr (!std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
                {
                    const auto &flags = source.solid.Activity().Flags();
                    const auto read = input.Read();
                    auto write = next->Dofs().CoupledField().Owned().Write();
                    size_t i = 0;
                    for (index row = 0; row < index(flags.size()); ++row)
                    {
                        if (!flags[row]) continue;
                        if (i < change->fresh.size() && row == change->fresh[i])
                        {
                            const auto &v = change->history.at(i++);
                            for (int d = 0; d < 3; ++d) write.View()(row, d) = v.velocity[d];
                            write.View()(row, 3) = v.pressure;
                        }
                        else
                            for (int d = 0; d < 4; ++d) write.View()(row, d) = read.View()(row, d);
                    }
                    DNDS_check_throw_info(i == change->fresh.size(), "unassigned immersed history");
                }
            }); });
        DNDS_check_throw_info(next->Admissible(next->Dofs()), "inadmissible immersed history");
        EquationDofOperations::Copy(execution.Engine(), execution.ComputeStream(), next->_state.trial, next->Dofs());
        execution.Synchronize();
        next.swap(_domains.front());
        return next;
    }

    ImmersedLoads Simulation::MeasureImmersedLoads()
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
        return geometry.Immersed()->Measure(geometry, domain.Dofs().CoupledField().Owned(), _time);
    }
}
