#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Discretization/SpatialBatch.hpp"
#include "Cauchy/Core/ConnectedPressureGauge.hpp"
#include "Cauchy/Implicit/NonlinearSolver.hpp"
#include "Solver/StateGMRES.hpp"

namespace DNDS::Cauchy
{
    namespace
    {
        using Vector = Eigen::VectorXd;
        using Velocities = Eigen::Matrix<real, Eigen::Dynamic, 3>;
        // The pressure Krylov space is the concatenation of local live rows.
        // Its operator uses Cauchy's normal FV and interface evaluation below.
        struct PressureOperations
        {
            Vector NewVector(const Vector &p) const { return Vector(p.size()); }
            void CheckCompatible(const Vector &a, const Vector &b) const
            {
                DNDS_check_throw_info(a.size() == b.size(), "inconsistent pressure workspace");
            }
            void RequireDistinct(const Vector &a, const Vector &b) const
            {
                DNDS_check_throw_info(&a != &b, "aliased pressure workspace");
            }
            void Fill(Vector &x, real v) const { x.setConstant(v); }
            void Scale(Vector &x, real a) const { x *= a; }
            void Axpy(Vector &y, real a, const Vector &x) const { y += a * x; }
            void Copy(Vector &y, const Vector &x) const { y = x; }
            void CopyGuess(Vector &y, const Vector &x) const { y = x; }
            void LinearCombination(Vector &y, real a, const Vector &x, real b, const Vector &z) const { y = a * x + b * z; }
        };

        struct ProbeRate
        {
            Vector continuity;
            Velocities momentum;
            real rms = 0, ratio = 0;
            explicit ProbeRate(index n) : continuity(n), momentum(n, 3) {}
        };
    }

    /// Every probe uses the same spatial and resident sum tables as the
    /// nonlinear stages. Keep tentative domains and the accepted domains
    /// separate until the overset transfer is validated.
    std::vector<real> Simulation::EvaluateOversetContinuity(const std::vector<std::unique_ptr<Domain>> &domains,
                                                            const std::vector<EquationDofs *> &rates, real time)
    {
        const auto &local = _placement.LocalDomains();
        std::vector<SpatialLease> holds(domains.size());
        std::vector<SpatialResidual> rows;
        for (auto i : local)
        {
            auto &d = *domains.at(i);
            DNDS_check_throw_info(rates.at(i) && d._execution.implicit, "missing overset rate storage");
            rows.push_back(d._execution.implicit->SpatialRows(holds[i], d._state.trial, time, {}));
        }
        _spatialBatch->EvaluateResiduals(rows);
        std::vector<LocalNormSlots> slots;
        std::vector<std::function<std::vector<real>()>> readers;
        for (auto i : local)
        {
            auto &d = *domains[i];
            auto &solver = *d._execution.implicit;
            solver.FinishSpatialRows(holds[i], d._state.trial, time, *rates[i]);
            readers.push_back(solver.ProduceRateNorm(*rates[i], 2, slots.emplace_back()[0]));
        }
        _spatialBatch->CombineRateChecks(slots);
        std::vector<real> values(domains.size());
        size_t offset = 0;
        for (auto i : local)
        {
            const auto norm = readers.at(offset++)();
            DNDS_check_throw_info(norm.back() > 0 && std::isfinite(norm.at(3)) && norm[3] >= 0, "invalid ACM continuity norm");
            values[i] = std::sqrt(norm[3] / norm.back());
        }
        return values;
    }

    StepResult Simulation::CheckOversetEndpoint(real time)
    {
        // The endpoint packet has just been reconstructed from scratch.
        // The last nonlinear stopping check used its own iterated traces.
        real maxima[3]{};
        std::vector<EquationDofs *> outputs(_domains.size());
        for (auto d : _placement.LocalDomains())
            outputs[d] = &_domains[d]->_state.residual;
        const auto samples = EvaluateOversetContinuity(_domains, outputs, time);
        for (auto d : _placement.LocalDomains())
        {
            auto &domain = *_domains[d];
            const auto rms = samples[d];
            const real ratio = domain.AlgebraicRateRatio(rms, 1);
            maxima[0] = std::max(maxima[0], ratio);
            maxima[1] = std::max(maxima[1], rms);
            if (!domain.AcceptsCappedRate())
                maxima[2] = std::max(maxima[2], ratio);
        }
        _controlReductions.Reduce<Runtime::Reduction::Max>(SpanView<real>{maxima, 3});
        _overset.endpointContinuityRatio = maxima[0];
        _overset.endpointContinuityRMS = maxima[1];
        ++_overset.endpointChecks;
        if (maxima[2] <= 1)
            return {};
        return StepResult::Rejected("inconsistent discrete algebraic constraint at refreshed endpoint: " +
                                    Json{{"ratio", maxima[2]}}.dump());
    }

    void Simulation::CheckOversetInitialRate(std::vector<std::unique_ptr<Domain>> &domains,
                                             ConnectedPressureGauge &gauge,
                                             const std::function<void(bool)> &refresh,
                                             OversetInitialRateReport &report)
    {
        const auto &policy = _config.TreeOverset()->initialRate;
        const auto control = _placement.Control();
        const auto &context = _placement.ControlContext();
        const auto &local = _placement.LocalDomains();
        std::vector<std::vector<index>> cells(domains.size());
        std::vector<std::optional<EquationDofs>> rates(domains.size());
        std::vector<real> volumes;
        context->LocalStage([&]
                            {
            for (auto d:local)
            {
                auto &domain=*domains[d];
                DNDS_check_throw_info(domain._execution.implicit &&
                                      domain._problem.equation.Schema().AccumulationKind()==PhysicalAccumulationKind::ConstantDensityVelocityPressure &&
                                      domain.Dofs().LocateBlock("flow").componentNumber==4,
                                      "overset consistency requires implicit ACM");
                auto geometry=domain.Discretization().Metrics().AcquireRead();
                geometry.VisitCells([&](const auto &view)
                {
                    for (index row=0;row<index(domain.Dofs().Space().OwnedRows());++row)
                        if (view.IsActive(row))
                        {
                            cells[d].push_back(row);
                            volumes.push_back(view.GetCellVol(row));
                        }
                });
                rates[d].emplace(EquationDofOperations::NewVector(domain.Dofs()));
            } });
        const index n = index(volumes.size());
        std::vector<EquationDofs *> outputs(domains.size());
        for (auto d : local)
            outputs[d] = &*rates[d];
        const auto measure = [&]()
        {
            const auto samples = EvaluateOversetContinuity(domains, outputs, _time);
            ProbeRate result(n);
            index i = 0;
            for (auto d : local)
            {
                auto &domain = *domains[d];
                auto &rate = *rates[d];
                const real rms = samples[d];
                result.rms = std::max(result.rms, rms);
                result.ratio = std::max(result.ratio, domain.AlgebraicRateRatio(rms, -1));
                const auto read = rate.PhysicalField(0).Owned().Read();
                for (index row : cells[d])
                {
                    for (int j = 0; j < 3; ++j)
                        result.momentum(i, j) = read.View()(row, j);
                    result.continuity[i++] = read.View()(row, 3);
                }
            }
            real maxima[]{result.rms, result.ratio};
            MPI_Allreduce(MPI_IN_PLACE, maxima, 2, MPI_DOUBLE, MPI_MAX, control);
            result.rms = maxima[0];
            result.ratio = maxima[1];
            ++report.evaluations;
            return result;
        };
        const auto original = measure();
        report.before = report.after = original.rms;
        if (original.ratio <= 1)
            return;
        if (policy.mode != "check")
            for (const auto &domain : _config.Domains())
                DNDS_check_throw_info(domain.settings.numerics.reconstruction == "gradient",
                                      "differenced ACM startup requires a history-independent direct gradient");

        // Every trial starts at the same untouched mapped means. Free
        // components are projected before the first trace publication.
        const auto evaluate = [&](const Vector &dp, const Velocities *du)
        {
            index i = 0;
            for (auto d : local)
            {
                auto &domain = *domains[d];
                const auto old = domain.Dofs().PhysicalField(0).Owned().Read();
                auto out = domain._state.trial.PhysicalField(0).Owned().Write();
                for (index row : cells[d])
                {
                    for (int j = 0; j < 3; ++j)
                        out.View()(row, j) = old.View()(row, j) + (du ? (*du)(i, j) : 0);
                    out.View()(row, 3) = old.View()(row, 3) + dp[i++];
                }
            }
            gauge.ProjectProbe();
            refresh(false);
            for (int sweep = 0; sweep < InitialTraceSweeps(); ++sweep)
                refresh(true);
            return measure();
        };
        const auto admissible = [&](const ProbeRate &rate)
        {
            index i = 0;
            real peaks[3]{};
            for (auto d : local)
            {
                const auto &domain = *domains[d];
                const auto old = domain.Dofs().PhysicalField(0).Owned().Read();
                const auto trial = domain._state.trial.PhysicalField(0).Owned().Read();
                for (index row : cells[d])
                {
                    for (int j = 0; j < 4; ++j)
                        peaks[j == 3] = std::max(peaks[j == 3], std::abs(trial.View()(row, j) - old.View()(row, j)));
                    ++i;
                }
            }
            peaks[2] = i ? (rate.momentum - original.momentum).cwiseAbs().maxCoeff() : 0;
            MPI_Allreduce(MPI_IN_PLACE, peaks, 3, MPI_DOUBLE, MPI_MAX, control);
            report.velocityChange = peaks[0];
            report.pressureChange = peaks[1];
            report.momentumRateChange = peaks[2];
            return peaks[0] <= policy.maxVelocity && peaks[1] <= policy.maxPressure && peaks[2] <= policy.maxMomentumRate;
        };
        const auto attempt = [&](bool coupled)
        {
            if (coupled)
                report.coupledAttempted = true;
            else
                report.pressureAttempted = true;
            const auto residual = [&](const Vector &pressure)
            {
                auto frozen = evaluate(pressure, nullptr);
                if (!coupled)
                    return frozen;
                // F_h already includes the signed pressure gradient divided
                // by cell volume. No momentum equation is driven to steady state.
                const Velocities du = policy.velocityScale * (frozen.momentum - original.momentum);
                return evaluate(pressure, &du);
            };
            Vector increment = Vector::Zero(n);
            Vector diagonal(n);
            const auto volume = Eigen::Map<const Vector>(volumes.data(), n);
            for (index i = 0; i < n; ++i)
            {
                const real h = std::pow(volume[i], real(1) / _config.Domains().front().settings.mesh.dimension);
                diagonal[i] = h * h / (h + (coupled ? policy.velocityScale : 0));
            }
            const auto products = [&](const Vector &x, const std::vector<const Vector *> &probes)
            {
                std::vector<real> dots(probes.size());
                for (size_t j = 0; j < dots.size(); ++j)
                    dots[j] = (x.array() * probes[j]->array() * volume.array()).sum();
                MPI_Allreduce(MPI_IN_PLACE, dots.data(), int(dots.size()), MPI_DOUBLE, MPI_SUM, control);
                return dots;
            };
            Linear::StateGMRES<Vector, PressureOperations> solver(increment, policy.subspace);
            Linear::KrylovSettings settings;
            settings.maxIterations = policy.krylovIterations;
            settings.relativeTolerance = .005;
            settings.absoluteTolerance = 1.e-14;
            auto base = original;
            for (int outer = 0; outer < policy.outerIterations; ++outer)
            {
                const auto action = [&](Vector &direction, Vector &out)
                {
                    const auto norm = MPI::AllreduceValue<MPI::Reduction::Max>(n ? direction.cwiseAbs().maxCoeff() : real(0), control);
                    if (!norm)
                    {
                        out.setZero();
                        return;
                    }
                    const real eps = 1.e-6 / norm;
                    const auto trial = residual(increment + eps * direction);
                    out = (trial.continuity - base.continuity) / eps;
                };
                const Vector rhs = -base.continuity;
                const auto solve = solver.Solve(rhs, action, [&](const Vector &x, Vector &y)
                                                { y = x.cwiseProduct(diagonal); }, products, settings);
                report.iterations += int(solve.iterations);
                if (!solve.usable)
                    return false;
                bool improved = false;
                for (real fraction = 1; fraction >= real(1) / 16; fraction *= .5)
                {
                    const Vector candidate = increment + fraction * solver.Solution();
                    auto trial = residual(candidate);
                    report.after = trial.rms;
                    if (!admissible(trial) || !(trial.ratio < base.ratio))
                        continue;
                    if (trial.ratio <= 1)
                        return true;
                    base = std::move(trial);
                    increment = candidate;
                    improved = true;
                    break;
                }
                if (!improved)
                    return false;
            }
            return false;
        };
        const bool passed = ((policy.mode == "pressure" || policy.mode == "pressureThenCoupled") && attempt(false)) ||
                            ((policy.mode == "coupled" || policy.mode == "pressureThenCoupled") && attempt(true));
        DNDS_check_throw_info(passed, ("overset initial ACM rate rejected, candidate unpublished " + Json{
                                                                                                         {"mode", policy.mode}, {"rmsBefore", report.before}, {"rmsAfter", report.after}, {"du", report.velocityChange}, {"dp", report.pressureChange}, {"dF", report.momentumRateChange}, {"evaluations", report.evaluations}}
                                                                                                         .dump()));
        for (auto d : local)
        {
            auto &domain = *domains[d];
            auto &execution = domain._execution;
            EquationDofOperations::Copy(execution.Engine(), execution.ComputeStream(), domain._state.accepted, domain._state.trial);
            execution.Synchronize();
        }
    }
}
