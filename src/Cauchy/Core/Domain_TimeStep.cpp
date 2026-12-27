#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Discretization/SpatialBatch.hpp"
#include "Cauchy/Discretization/SpatialPreparation.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"

namespace DNDS::Cauchy
{
    /// Gather local operands before entering either spatial layer. The
    /// communicator and rank lanes come from Simulation. A standalone Domain
    /// supplies one slot and runs the same selection against its own group.
    class PhysicalStepCoordinator
    {
        SpatialBatch &_spatial;
        const NumericalReductions &_control;

        /// A rank may have no domains or a ready cache while a peer has
        /// just rebuilt its mesh. Admit cold slots together. All members
        /// of a selected slot rebuild, including those with zero local rows.
        template <class DomainType, class NeedsSetup>
        std::vector<size_t> ColdSlots(const std::vector<DomainType *> &domains, NeedsSetup &&needsSetup) const
        {
            std::vector<int> cold(domains.size());
            for (size_t i = 0; i < domains.size(); ++i)
                cold[i] = domains[i] && needsSetup(*domains[i]);
            _control.Reduce<Runtime::Reduction::Max>(SpanView<int>{cold.data(), index(cold.size())});
            std::vector<size_t> slots;
            for (size_t i = 0; i < cold.size(); ++i)
                if (cold[i])
                    slots.push_back(i);
            return slots;
        }

        void PrepareSpectral(const std::vector<const Domain *> &domains) const
        {
            const auto slots = ColdSlots(domains, [](const Domain &d)
                                         { return !d._execution.timeAuxiliary; });
            if (slots.empty())
                return;
            struct Pending
            {
                EquationDofs state;
                AuxiliaryValues values;
                std::optional<MeanGradients> gradients;
            };
            const MPIInfo control(_spatial.ControlCommunicator());
            std::vector<std::optional<Pending>> pending(slots.size());
            std::vector<std::vector<SpatialPreparation::Halo>> halos(slots.size());
            MPI::LocalStage(control, [&]
                            {
                AuxiliaryRequest request;
                request.meanThermodynamics = request.cellSpectralSum = true;
                for (size_t k = 0; k < slots.size(); ++k)
                    if (const auto *d = domains[slots[k]])
                    {
                        const auto &fv = d->Discretization();
                        auto &row = pending[k].emplace(Pending{d->_state.accepted.NumericAlias(), fv.BuildAuxiliaryValues(request), {}});
                        if (SpatialPreparation::UsesMeanGradientHalo(fv))
                            SpatialPreparation::CollectMeanHalos(fv, row.state, row.gradients.emplace(), halos[k]);
                        else
                            for (index i = 0; i < row.state.PhysicalFieldNumber(); ++i)
                                halos[k].push_back({fv, row.state.PhysicalField(i)});
                    } });
            auto bindings = SpatialPreparation::BindHalos(control, halos);
            MPI::LocalStage(control, [&]
                            {
                for (size_t k = 0; k < slots.size(); ++k)
                    if (pending[k] && pending[k]->gradients)
                        SpatialPreparation::InstallMeanHalos(*pending[k]->gradients, std::move(bindings[k])); });
            for (size_t k = 0; k < slots.size(); ++k)
                if (auto &row = pending[k])
                {
                    const auto &execution = domains[slots[k]]->_execution;
                    execution.timeMeanGradients = std::move(row->gradients);
                    if (execution.timeMeanGradients)
                        execution.timeMeanHalo.clear();
                    else
                        execution.timeMeanHalo = std::move(bindings[k]);
                    execution.timeAuxiliary.emplace(std::move(row->values));
                }
        }

        static SpectralInput SpectralRows(const Domain &d)
        {
            const auto &fv = d.Discretization();
            const auto &execution = d._execution;
            auto state = d._state.accepted.NumericAlias();
            AuxiliaryInputs inputs;
            if (execution.interfaces->active)
                inputs.boundary.Emplace(*execution.interfaces->active);
            return {fv, std::move(state), *execution.timeAuxiliary, std::cref(execution.timeMeanHalo),
                    execution.timeMeanGradients ? OptionalRef<MeanGradients>(*execution.timeMeanGradients) : nullptr,
                    execution.ChemicalWorkers(), inputs, d._state.time};
        }

        static TimeStageOperators &Operators(const Domain &d)
        {
            auto &ops = d._execution.timeStages;
            if (!ops)
                ops.emplace(d.Discretization().Metrics(), d._execution.ComputeStream().Context());
            return *ops;
        }

        void PrepareMeans(const std::vector<Domain *> &domains) const
        {
            const auto slots = ColdSlots(domains, [](const Domain &d)
                                         { return !d._steady && d._timePP.enabled && !d._execution.timePPWorkspace; });
            if (slots.empty())
                return;
            const MPIInfo control(_spatial.ControlCommunicator());
            std::vector<std::optional<SpatialPreparation::Input>> inputs(slots.size());
            std::vector<std::optional<EquationDofs>> residuals(slots.size());
            MPI::LocalStage(control, [&]
                            {
                for (size_t k = 0; k < slots.size(); ++k)
                    if (auto *d = domains[slots[k]])
                    {
                        DNDS_check_throw_info(!d->_steady && d->_timePP.enabled, "inconsistent physical timestep positivity settings");
                        inputs[k].emplace(SpatialPreparation::Input{d->Discretization(), d->_state.accepted, d->_execution.ChemicalWorkers()});
                        residuals[k].emplace(EquationDofOperations::NewVector(d->_state.accepted));
                    } });
            auto work = SpatialPreparation::BuildMeanWorkspaces(control, inputs);
            MPI::LocalStage(control, [&]
                            {
                for (size_t k = 0; k < slots.size(); ++k)
                    if (auto *d = domains[slots[k]]; d && d->_execution.interfaces->active)
                        d->Discretization().SetBoundaryInputs(*work[k], *d->_execution.interfaces->active); });
            for (size_t k = 0; k < slots.size(); ++k)
                if (auto *d = domains[slots[k]])
                {
                    d->_execution.timePPResidual.emplace(std::move(*residuals[k]));
                    d->_execution.timePPWorkspace = std::move(work[k]);
                }
        }

    public:
        PhysicalStepCoordinator(SpatialBatch &spatial, const NumericalReductions &control)
            : _spatial(spatial), _control(control) {}

        real Stable(const std::vector<const Domain *> &domains, real cfl, real maximum)
        try
        {
            PrepareSpectral(domains);
            std::vector<SpectralInput> inputs;
            inputs.reserve(domains.size());
            for (const auto *d : domains)
                if (d)
                    inputs.push_back(SpectralRows(*d));
            _spatial.PrepareSpectral(inputs);
            for (const auto *d : domains)
                if (d)
                {
                    const auto &e = d->_execution;
                    d->Discretization().ValidateAuxValues(d->_state.accepted, *e.timeAuxiliary, d->_state.time);
                    DNDS_check_throw_info(e.timeAuxiliary->cellSpectralSum, "CFL selection requires cell spectral sums");
                    maximum = std::min(maximum, Operators(*d).MinimumStableStep({e.Engine(), e.ComputeStream()},
                                                                                e.timeAuxiliary->cellSpectralSum->Owned(), cfl));
                }
            return _control.Value<Runtime::Reduction::Min>(maximum);
        }
        catch (...)
        {
            MPI::AbortIfSolverFailure("physical-step selection failed");
            throw;
        }

        real Limit(const std::vector<Domain *> &domains, real requestedDt, std::vector<PhysicalStepLimit> &result)
        {
            result.assign(domains.size(), PhysicalStepLimit{requestedDt});
            PrepareMeans(domains);
            std::vector<MeanResidual> rows;
            for (auto *d : domains)
                if (d && !d->_steady && d->_timePP.enabled)
                    rows.push_back({d->Discretization(), d->_state.accepted, *d->_execution.timePPResidual,
                                    *d->_execution.timePPWorkspace, d->_state.time});
            _spatial.EvaluateMeans(rows);

            std::vector<index> counts(domains.size());
            std::vector<real> bounds(domains.size() * 2, 1);
            std::fill(bounds.begin() + domains.size(), bounds.end(), requestedDt);
            for (size_t i = 0; i < domains.size(); ++i)
                if (auto *d = domains[i]; d && !d->_steady && d->_timePP.enabled)
                {
                    auto &e = d->_execution;
                    const auto local = Operators(*d).LimitPhysicalStep({e.Engine(), e.ComputeStream()}, d->_state.accepted,
                                                                       *e.timePPResidual, *d->_problem.admissibility, requestedDt, d->_timePP.relax, d->_timePP.scale, d->_timeCompressionPower);
                    counts[i] = local.limitedCells;
                    bounds[i] = local.minimumAlpha;
                    // Use the last accepted step. A rejected proposal must
                    // never become the reference for growth control.
                    const real last = d->_state.lastAcceptedDt;
                    if (last > 0 && requestedDt / last > d->_timePP.increaseLimit)
                        bounds[i + domains.size()] = last * d->_timePP.increaseLimit;
                }
            _control.Reduce<Runtime::Reduction::Min>(SpanView<real>{bounds.data(), index(bounds.size())});
            _control.Reduce<Runtime::Reduction::Sum>(SpanView<index>{counts.data(), index(counts.size())});
            real selected = requestedDt;
            for (size_t i = 0; i < domains.size(); ++i)
            {
                auto &r = result[i];
                r.minimumAlpha = bounds[i];
                r.limitedCells = counts[i];
                if (r.limitedCells)
                    r.dt *= r.minimumAlpha;
                if (const auto cap = bounds[i + domains.size()]; r.dt > cap)
                {
                    r.dt = cap;
                    r.growthLimited = true;
                }
                DNDS_check_throw_info(std::isfinite(r.dt) && r.dt > 0, "physical timestep limiter produced an invalid step");
                if (auto *d = domains[i])
                    DNDS_check_throw_info(std::isfinite(d->_state.time + r.dt) && d->_state.time + r.dt > d->_state.time,
                                          "physical timestep limiter produced an unrepresentable step");
                selected = std::min(selected, r.dt);
            }
            return selected;
        }
    };

    real Simulation::SelectPhysicalStep(const TimeSettings &time, std::vector<PhysicalStepLimit> &reports)
    {
        if (_resumedTrialDt)
        {
            reports.assign(_domains.size(), PhysicalStepLimit{*_resumedTrialDt});
            return *_resumedTrialDt;
        }
        real dt = std::min(time.dt, PreparePhysicalInterval());
        std::vector<Domain *> slots;
        slots.reserve(_domains.size());
        for (const auto &domain : _domains)
            slots.push_back(domain.get());
        PhysicalStepCoordinator coordinator(*_spatialBatch, _controlReductions);
        if (time.cfl > 0)
            dt = coordinator.Stable(std::vector<const Domain *>(slots.begin(), slots.end()), time.cfl, dt);
        if (time.positivity.enabled)
            dt = coordinator.Limit(slots, dt, reports);
        else
            reports.assign(_domains.size(), PhysicalStepLimit{});
        return dt;
    }

    real Domain::StableStep(real cfl) const
    {
        SpatialBatch spatial(*_execution.Context().Rank(), Discretization());
        return PhysicalStepCoordinator(spatial, Discretization().Reductions()).Stable({this}, cfl, std::numeric_limits<real>::max());
    }

    PhysicalStepLimit Domain::LimitPhysicalStep(real requestedDt)
    {
        const auto &control = Discretization().Reductions();
        real agreement[]{requestedDt, -requestedDt, std::isfinite(requestedDt) && requestedDt > 0 ? 1. : 0.};
        control.Reduce<Runtime::Reduction::Min>(SpanView<real>{agreement, 3});
        DNDS_check_throw_info(agreement[2] == 1, "invalid requested physical timestep");
        DNDS_check_throw_info(agreement[0] == -agreement[1], "requested physical timestep differs between domain ranks");
        if (_steady || !_timePP.enabled)
            return {requestedDt};
        SpatialBatch spatial(*_execution.Context().Rank(), Discretization());
        std::vector<PhysicalStepLimit> reports;
        PhysicalStepCoordinator(spatial, control).Limit({this}, requestedDt, reports);
        return reports.front();
    }
}
