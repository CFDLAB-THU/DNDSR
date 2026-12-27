#include "Cauchy/Implicit/CartesianPseudoTimeScale.hpp"
#include "CartesianTreeCellFixture.hpp"
#include "Cauchy/Implicit/NonlinearSolver.hpp"
#include "Cauchy/State/EquationTimeStepper.hpp"
#include <cstdint>
#include <iostream>

namespace
{
    namespace T = CartesianTreeCellTest;
    namespace C = DNDS::Cauchy;
    using T::I;
    using T::Matrix;
    using T::Point;
    constexpr double Tau = .37, Density = 1.3, Internal = 2.7, Pressure = .7;
    const Point WallVelocity(0, -.17, .09), Slip(0, .42, -.23);

    double GlobalMin(double value)
    {
        MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
        return value;
    }
    double GlobalMax(double value)
    {
        MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        return value;
    }
    void SameBits(const Matrix &actual, const Matrix &expected)
    {
        REQUIRE(actual.rows() == expected.rows());
        REQUIRE(actual.cols() == expected.cols());
        for (I row = 0; row < actual.rows(); ++row)
            for (I col = 0; col < actual.cols(); ++col)
                CHECK(std::memcmp(&actual(row, col), &expected(row, col), sizeof(double)) == 0);
    }
    C::DomainSettings SourceTimeSettings(const T::Geometry &g, bool acm, bool enabled, int backend)
    {
        auto settings = T::Settings(g, acm);
        const bool device = backend == 2 && T::TestDevice() != T::R::Device::Host();
        settings.execution.device = device ? "cuda" : "cpu";
        settings.execution.deviceOrdinal = device ? T::TestDevice().ordinal : 0;
        settings.execution.hostThreads = 0;
        settings.execution.layout = device ? "aos" : backend == 2 ? "aosoa32"
                                                                  : "aos";
        settings.numerics.positivity = false;
        settings.numerics.faceFallback = false;
        settings.bodyForcing.enabled = enabled;
        settings.bodyForcing.relaxationTime = Tau;
        for (int d = 0; d < 3; ++d)
            settings.bodyForcing.wallVelocity[size_t(d)] = WallVelocity[d];
        settings.implicit.diagonal = "block";
        settings.implicit.jacobianAction = "assembled";
        settings.implicit.iterations = 80;
        settings.implicit.minIterations = 0;
        settings.implicit.relativeTolerance = 1e-11;
        settings.implicit.absoluteTolerance = 1e-12;
        settings.implicit.residualComponents.clear();
        settings.implicit.pseudoCFL = settings.implicit.maxPseudoCFL = 1000;
        settings.implicit.relaxation = 1;
        settings.implicit.linear.method = "gmres";
        settings.implicit.linear.preconditioner = "jacobi";
        settings.implicit.linear.iterations = 50;
        settings.implicit.linear.subspace = 24;
        settings.implicit.linear.relativeTolerance = 1e-12;
        settings.implicit.linear.absoluteTolerance = 1e-14;
        settings.implicit.positivity.rhsFPPMode = "none";
        if (acm)
            settings.equation.acmPressureMean = Pressure;
        return settings;
    }
    C::FiniteVolume Place(const C::PreparedDomainGeometry &source, const C::DomainSettings &settings,
                          const T::R::ExecutionStream &lane)
    {
        C::FiniteVolume result(source, settings, C::EquationSystem::Resolve(settings.equation));
        return lane.Context().device == T::R::Device::Host() ? result : result.Placed(lane.Context().device, lane.Context());
    }
    Matrix Uniform(const T::Geometry &g, bool acm, double internal = Internal)
    {
        const I width = acm ? 4 : 5;
        Matrix result(g.physical.owned, width);
        const Point velocity = WallVelocity + Slip;
        for (I cell = 0; cell < result.rows(); ++cell)
            if (g.active[size_t(cell)])
            {
                if (acm)
                {
                    result.block<1, 3>(cell, 0) = velocity.transpose();
                    result(cell, 3) = Pressure;
                }
                else
                {
                    result(cell, 0) = Density;
                    result.block<1, 3>(cell, 1) = Density * velocity.transpose();
                    result(cell, 4) = internal + .5 * Density * velocity.squaredNorm();
                }
            }
            else
                for (I j = 0; j < width; ++j)
                {
                    // Distinguish held bytes from a newly generated NaN/zero.
                    const uint64_t bits = j == 1 ? UINT64_C(0x8000000000000000) : UINT64_C(0x7ff8000000000031) + uint64_t(j);
                    std::memcpy(&result(cell, j), &bits, sizeof(double));
                }
        return result;
    }
    void Upload(C::EquationDofs &field, const Matrix &values, const T::R::ExecutionStream &lane)
    {
        T::Upload(field.CoupledField().Owned(), values, lane.Context());
        T::Upload(field.CoupledField().Ghost(), Matrix::Constant(field.CoupledField().Ghost().RowCount(), values.cols(), T::Poison), lane.Context());
    }
    Eigen::VectorXd Source(const Eigen::VectorXd &u, bool acm)
    {
        Eigen::VectorXd result = Eigen::VectorXd::Zero(u.size());
        if (acm)
            result.head<3>() = (WallVelocity - u.head<3>()) / Tau;
        else
        {
            result.segment<3>(1) = (u[0] * WallVelocity - u.segment<3>(1)) / Tau;
            result[4] = u.segment<3>(1).dot(result.segment<3>(1)) / u[0];
        }
        return result;
    }
    void CheckSourceOnly(const T::Geometry &g, const Matrix &means, const Matrix &residual, bool acm)
    {
        Matrix expected = Matrix::Zero(residual.rows(), residual.cols());
        for (I row = 0; row < expected.rows(); ++row)
            if (g.active[size_t(row)])
                expected.row(row) = (T::Volume(g, row) * Source(means.row(row).transpose(), acm)).transpose();
        T::Check(residual, expected, 3e-10);
    }
    template <int dim>
    std::vector<uint8_t> Band(const T::Fixture<dim> &fixture, T::Solid solid, int axis)
    {
        const auto &g = fixture.geometry;
        const auto bounds = T::Fixture<dim>::Bounds(fixture.space, solid, axis);
        std::vector<uint8_t> result(size_t(g.physical.owned), 0);
        for (I cell = 0; cell < g.physical.owned; ++cell)
        {
            if (!g.active[size_t(cell)] || solid == T::Solid::None)
                continue;
            Point extent = Point::Zero();
            for (int a = 0; a < dim; ++a)
                extent += .5 * g.physical.side[size_t(cell)] * g.physical.axes.col(a).cwiseAbs();
            bool intersects = true;
            for (int a = 0; a < dim; ++a)
                intersects = intersects && g.physical.centers[size_t(cell)][a] - extent[a] <= bounds.second[a] &&
                             g.physical.centers[size_t(cell)][a] + extent[a] >= bounds.first[a];
            result[size_t(cell)] = intersects;
        }
        return T::CompactOwned(g, result);
    }
    struct Spectrum
    {
        Matrix faces, cells, inverse;
        double step = 0;
    };
    Spectrum SpectralRun(const C::PreparedDomainGeometry &source, const T::Geometry &g, bool acm, bool enabled, int backend)
    {
        const auto settings = SourceTimeSettings(g, acm, enabled, backend);
        C::DomainExecutionContext execution(settings.execution);
        auto &engine = execution.Engine();
        const auto &lane = execution.ComputeStream();
        auto plan = Place(source, settings, lane);
        auto state = T::Field(plan, backend), rhs = C::EquationDofOperations::NewVector(state);
        Upload(state, T::Means(g, acm), lane);
        auto reconstruction = plan.BuildReconstructionState(state);
        auto workspace = plan.BuildWorkspace(state);
        C::AuxiliaryRequest request;
        request.meanThermodynamics = request.faceSpectralRadius = request.cellSpectralSum = true;
        auto auxiliary = plan.BuildAuxiliaryValues(request);
        plan.Execute(state, *reconstruction, *workspace, execution, C::FiniteVolumeEvaluation::Spatial(rhs, 0, std::ref(auxiliary)));
        engine.Synchronize();
        Spectrum result;
        result.faces = T::Read(*auxiliary.faceSpectralRadius);
        result.cells = T::Read(auxiliary.cellSpectralSum->Owned());
        result.step = plan.StableStep(state, auxiliary, .71);
        T::R::Array<double> inverse(T::R::RowLayout::Dense(g.physical.owned, 1), lane.Context().device);
        C::NonlinearOperators operators(plan.Metrics(), plan.PrepareAdmissibility(), lane.Context(), T::C::PreparePseudoTimeScale(plan, lane.Context()));
        operators.PreparePseudoTime({engine, lane}, state, rhs, auxiliary.cellSpectralSum->Owned(), inverse, {},
                                    {1.7, 0, .9, 2, false, false});
        engine.Synchronize();
        result.inverse = T::Read(inverse);
        double step = std::numeric_limits<double>::max();
        for (I cell = 0; cell < g.physical.owned; ++cell)
            if (g.active[size_t(cell)])
            {
                REQUIRE(result.cells(cell, 0) > 0);
                step = std::min(step, .71 * T::Volume(g, cell) / result.cells(cell, 0));
                CHECK(result.inverse(cell, 0) == doctest::Approx(result.cells(cell, 0) / (1.7 * T::Volume(g, cell))).epsilon(3e-12));
            }
            else
            {
                CHECK(result.cells(cell, 0) == 0);
                CHECK(result.inverse(cell, 0) == 0);
            }
        step = GlobalMin(step);
        CHECK(result.step == doctest::Approx(step).epsilon(3e-12));
        return result;
    }
    template <int dim>
    void Spectra()
    {
        for (int scenario = 0; scenario < 3; ++scenario)
        {
            const auto solid = scenario == 2 ? T::Solid::All : T::Solid::Low;
            T::Fixture<dim> fixture(scenario == 0, solid, dim - 1, scenario == 0, false, scenario ? 0 : 2,
                                    dim == 2 ? T::D::SfcOrdering::Hilbert : T::D::SfcOrdering::Morton);
            const auto g = T::CompactGeometry(fixture.geometry);
            const auto band = Band(fixture, solid, dim - 1);
            if (scenario == 0)
            {
                CHECK(T::Global(std::count(band.begin(), band.end(), uint8_t(1))) > 0);
                CHECK(T::Global(T::ActiveCount(g) - std::count(band.begin(), band.end(), uint8_t(1))) > 0);
            }
            const C::PreparedDomainGeometry source(fixture.space, fixture.mask);
            for (bool acm : {false, true})
                for (int backend : {0, 2})
                {
                    INFO("spectral dim=", dim, ", scenario=", scenario, ", ACM=", acm, ", backend=", backend);
                    const auto off = SpectralRun(source, g, acm, false, backend), on = SpectralRun(source, g, acm, true, backend);
                    SameBits(on.faces, off.faces);
                    Matrix expected = Matrix::Zero(g.physical.owned, 1), inverse = expected;
                    for (I row = 0; row < expected.rows(); ++row)
                    {
                        expected(row, 0) = band[size_t(row)] ? T::Volume(g, row) / Tau : 0;
                        inverse(row, 0) = band[size_t(row)] ? 1 / (1.7 * Tau) : 0;
                        if (!band[size_t(row)])
                            CHECK(std::memcmp(&on.cells(row, 0), &off.cells(row, 0), sizeof(double)) == 0);
                    }
                    T::Check(on.cells - off.cells, expected, 3e-12);
                    T::Check(on.inverse - off.inverse, inverse, 3e-12);
                    CHECK(on.step <= off.step);
                }
        }
    }

    struct Error
    {
        double velocity = 0, thermal = 0;
        I maximumIterations = 0;
    };
    double Amplification(const std::string &method, double z)
    {
        return method == "fe" ? 1 - z : method == "bdf1" ? 1 / (1 + z)
                                                         : (1 - .5 * z) / (1 + .5 * z);
    }
    double ThermalDrift(const std::string &method, double z, int steps)
    {
        const double q = Amplification(method, z), changed = 1 - std::pow(q, 2 * steps);
        return Density * Slip.squaredNorm() * changed *
               (method == "fe" ? -z / (2 * (2 - z)) : method == "bdf1" ? z / (2 * (2 + z))
                                                                       : -z * z / 8);
    }
    Error CheckState(const T::Geometry &g, const Matrix &actual, const Matrix &initial, bool acm,
                     const std::string &method, int steps, double dt)
    {
        const double q = std::pow(Amplification(method, dt / Tau), steps);
        const Point velocity = WallVelocity + q * Slip;
        const Point exact = WallVelocity + std::exp(-steps * dt / Tau) * Slip;
        const double thermal = Internal + ThermalDrift(method, dt / Tau, steps);
        Error error;
        for (I cell = 0; cell < actual.rows(); ++cell)
            if (g.active[size_t(cell)])
            {
                const Point computed = acm ? Point(actual.block<1, 3>(cell, 0).transpose()) : Point(actual.block<1, 3>(cell, 1).transpose() / actual(cell, 0));
                for (int d = 0; d < 3; ++d)
                    CHECK(computed[d] == doctest::Approx(velocity[d]).epsilon(3e-9).scale(1));
                error.velocity = std::max(error.velocity, (computed - exact).norm());
                if (acm)
                    CHECK(actual(cell, 3) == doctest::Approx(Pressure).epsilon(3e-9).scale(1));
                else
                {
                    CHECK(actual(cell, 0) == doctest::Approx(Density).epsilon(3e-10));
                    const double value = actual(cell, 4) - .5 * actual(cell, 0) * computed.squaredNorm();
                    CHECK(value == doctest::Approx(thermal).epsilon(3e-9).scale(1));
                    error.thermal = std::max(error.thermal, std::abs(value - Internal));
                }
            }
            else
                for (I j = 0; j < actual.cols(); ++j)
                    CHECK(std::memcmp(&actual(cell, j), &initial(cell, j), sizeof(double)) == 0);
        error.velocity = GlobalMax(error.velocity);
        error.thermal = GlobalMax(error.thermal);
        return error;
    }
    template <int dim>
    Error Advance(const T::Fixture<dim> &fixture, bool acm, const std::string &method, int steps, int backend, bool lifecycle = false)
    {
        INFO("time dim=", dim, ", ACM=", acm, ", method=", method, ", steps=", steps, ", backend=", backend);
        const auto g = T::CompactGeometry(fixture.geometry);
        auto settings = SourceTimeSettings(g, acm, true, backend);
        settings.implicit.sourceJacobianMode = method == "trapz" ? "rhsQuadrature" : "center";
        C::DomainExecutionContext execution(settings.execution);
        auto &engine = execution.Engine();
        const auto &lane = execution.ComputeStream();
        auto plan = Place(C::PreparedDomainGeometry(fixture.space, fixture.mask), settings, lane);
        auto trial = T::Field(plan, backend), accepted = C::EquationDofOperations::NewVector(trial), rhs = C::EquationDofOperations::NewVector(trial);
        const auto initial = Uniform(g, acm);
        Upload(accepted, initial, lane);
        Upload(trial, initial, lane);
        auto reconstruction = plan.BuildReconstructionState(trial);
        auto workspace = plan.BuildWorkspace(trial);
        plan.Execute(trial, *reconstruction, *workspace, execution, C::FiniteVolumeEvaluation::Spatial(rhs, 0));
        engine.Synchronize();
        CheckSourceOnly(g, initial, T::Read(rhs.CoupledField().Owned()), acm);
        const auto band = Band(fixture, T::Solid::Low, 0);
        CHECK(T::Global(std::count(band.begin(), band.end(), uint8_t(1))) == T::Global(T::ActiveCount(g)));
        REQUIRE(T::Global(T::ActiveCount(g)) > 0);
        const C::QueuedEquationOperations operations(lane);
        C::TimeStageOperators stages(plan.Metrics(), lane.Context());
        std::unique_ptr<C::NonlinearSolver> solver;
        std::unique_ptr<C::EquationTimeStepper> stepper;
        if (method != "fe")
        {
            solver = std::make_unique<C::NonlinearSolver>(plan, trial, reconstruction, workspace, execution, settings,
                                                          DNDS::Algebra::ComponentSelection(trial.ComponentNumber(), std::vector<I>{}),
                                                          acm ? std::make_shared<const double>(Pressure) : std::shared_ptr<const double>{});
            stepper = std::make_unique<C::EquationTimeStepper>(trial, method, C::EquationTimeStepper::LocalStage{},
                                                               DNDS::ODE::DITRSettings{}, operations);
        }
        const auto evaluate = [&](auto &state, auto &rate, double time, int)
        {
            solver->EvaluateRate(state, rate, time);
            if (acm)
            {
                const auto norm = solver->SubmitGlobalRateNorm(rate, 2)();
                REQUIRE(norm.back() > 0);
                CHECK(std::sqrt(norm.at(3) / norm.back()) < 3e-10);
            }
        };
        const double dt = Tau / steps;
        Error result;
        I maximumIterations = 0;
        for (int step = 0; step < steps; ++step)
        {
            const double time = step * dt;
            if (method == "fe")
            {
                operations.Copy(trial, accepted);
                plan.Execute(trial, *reconstruction, *workspace, execution, C::FiniteVolumeEvaluation::Spatial(rhs, time));
                stages.UpdateFlow({engine, lane}, accepted, rhs, trial, {}, 1, {dt, 0, 1});
            }
            else
            {
                if (lifecycle && step == 1)
                {
                    const auto before = T::Read(accepted.CoupledField().Owned());
                    const double previousDt = stepper->PreviousDt();
                    stepper->BeginStep(accepted, trial, time, 2 * dt, evaluate);
                    const auto abandoned = stepper->PrepareGroup(trial);
                    stepper->Discard();
                    CHECK_THROWS(stepper->ValidateGroup(abandoned, trial));
                    engine.Synchronize();
                    SameBits(T::Read(accepted.CoupledField().Owned()), before);
                    CHECK(stepper->PreviousDt() == previousDt);
                }
                stepper->BeginStep(accepted, trial, time, dt, evaluate);
                for (int stage = 0; stage < stepper->GroupNumber(); ++stage)
                {
                    const auto prepared = stepper->PrepareGroup(trial);
                    if (lifecycle && step == 1 && prepared.implicit)
                    {
                        const auto checkpoint = stepper->CaptureActive(trial, {true, true, false});
                        engine.Synchronize();
                        auto restored = stepper->Fresh();
                        restored->RestoreActive(checkpoint, trial);
                        stepper = std::move(restored);
                    }
                    const auto group = stepper->ActiveGroup();
                    if (group.implicit)
                    {
                        const auto equation = stepper->PrepareEquation(group, trial, 0);
                        const auto &c = equation.coefficients;
                        const auto report = solver->Solve(equation.state, equation.resOther, c.inverseDt, c.rhsScale, c.time, group.stage);
                        REQUIRE(report.converged);
                        CHECK(report.iterations < settings.implicit.iterations);
                        maximumIterations = std::max(maximumIterations, report.iterations);
                    }
                    stepper->CompleteGroup(group, trial, evaluate);
                }
            }
            operations.Copy(accepted, trial);
            if (stepper)
                stepper->Commit();
            engine.Synchronize();
            result = CheckState(g, T::Read(accepted.CoupledField().Owned()), initial, acm, method, step + 1, dt);
        }
        result.maximumIterations = I(GlobalMax(double(maximumIterations)));
        if (DNDS::MPIInfo(MPI_COMM_WORLD).rank == 0)
            std::cout << "CartesianSourceTime " << C::Json{{"dimension", dim}, {"acm", acm}, {"method", method}, {"backend", lane.Context().device == T::R::Device::Host() ? "cpu" : "cuda"}, {"layout_variant", backend}, {"steps", steps}, {"dt_over_tau", dt / Tau}, {"velocity_error", result.velocity}, {"thermal_error", result.thermal}, {"maximum_nonlinear_iterations", result.maximumIterations}, {"slip_kinetic_over_internal", .5 * Density * Slip.squaredNorm() / Internal}, {"lifecycle", lifecycle}}.dump() << '\n';
        return result;
    }
    void Refinement()
    {
        T::Fixture<2> fixture(false, T::Solid::Low, 0, false, false, 1);
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        if (mpi.size > 1)
            CHECK(T::Global(fixture.geometry.ownedHoleGhostActive) > 0);
        if (mpi.size > 2)
            CHECK(T::Global(I(T::ActiveCount(fixture.geometry) == 0)) > 0);
        for (int backend : {0, 2})
            for (const std::string method : {"fe", "bdf1", "trapz"})
            {
                std::array<Error, 3> errors;
                for (int refinement = 0; refinement < 3; ++refinement)
                    errors[size_t(refinement)] = Advance(fixture, false, method, 8 << refinement, backend);
                for (int refinement = 1; refinement < 3; ++refinement)
                    for (bool thermal : {false, true})
                    {
                        const double coarse = thermal ? errors[size_t(refinement - 1)].thermal : errors[size_t(refinement - 1)].velocity;
                        const double fine = thermal ? errors[size_t(refinement)].thermal : errors[size_t(refinement)].velocity;
                        REQUIRE(fine > 1e-10);
                        const double ratio = coarse / fine;
                        CHECK(ratio > (method == "trapz" ? 3.7 : 1.8));
                        CHECK(ratio < (method == "trapz" ? 4.3 : 2.2));
                    }
                CHECK(errors.back().thermal / Internal < 1e-3);
            }
    }
    template <int dim>
    void Representative()
    {
        T::Fixture<dim> fixture(false, T::Solid::Low, 0, false, false, 1, T::D::SfcOrdering::Hilbert);
        for (bool acm : {false, true})
            for (const std::string method : {"bdf1", "trapz"})
                for (int backend : {0, 2})
                    (void)Advance(fixture, acm, method, 4, backend);
    }
    void ThermalRetry()
    {
        T::Fixture<2> fixture(false, T::Solid::Low, 0, false, false, 1);
        const auto g = T::CompactGeometry(fixture.geometry);
        for (int backend : {0, 2})
        {
            const auto settings = SourceTimeSettings(g, false, true, backend);
            C::DomainExecutionContext execution(settings.execution);
            auto &engine = execution.Engine();
            const auto &lane = execution.ComputeStream();
            auto plan = Place(C::PreparedDomainGeometry(fixture.space, fixture.mask), settings, lane);
            auto initial = T::Field(plan, backend), trial = C::EquationDofOperations::NewVector(initial), rhs = C::EquationDofOperations::NewVector(initial);
            auto low = C::EquationDofOperations::NewVector(initial);
            const auto baseline = Uniform(g, false, .02);
            Upload(initial, baseline, lane);
            Upload(trial, baseline, lane);
            auto reconstruction = plan.BuildReconstructionState(trial);
            auto workspace = plan.BuildWorkspace(trial);
            plan.Execute(trial, *reconstruction, *workspace, execution, C::FiniteVolumeEvaluation::Spatial(rhs, 0));
            C::QueuedEquationOperations(lane).Copy(low, rhs);
            C::TimeStageOperators stages(plan.Metrics(), lane.Context());
            const auto blend = stages.MeasureBlend({engine, lane}, initial, trial, rhs, low, plan.ThermalConstraints(), {Tau, 0, 1});
            CHECK((blend.safe[0] == 0 || T::ActiveCount(g) == 0));
            CHECK((blend.safe[1] == 0 || T::ActiveCount(g) == 0));
            const auto limited = stages.LimitPhysicalStep({engine, lane}, initial, rhs, plan.PrepareAdmissibility(), Tau, .9, 1, 2);
            CHECK(T::Global(limited.limitedCells) > 0);
            CHECK(GlobalMin(limited.minimumAlpha) > 0);
            CHECK(GlobalMin(limited.minimumAlpha) < 1);
            stages.UpdateFlow({engine, lane}, initial, rhs, trial, {}, 1, {Tau, 0, 1});
            engine.Synchronize();
            const auto rejected = T::Read(trial.CoupledField().Owned());
            for (I cell = 0; cell < g.physical.owned; ++cell)
                if (g.active[size_t(cell)])
                {
                    const Point velocity = rejected.block<1, 3>(cell, 1).transpose() / rejected(cell, 0);
                    CHECK(rejected(cell, 4) - .5 * rejected(cell, 0) * velocity.squaredNorm() < 0);
                }
            SameBits(T::Read(initial.CoupledField().Owned()), baseline);
            C::NonlinearOperators operators(plan.Metrics(), plan.PrepareAdmissibility(), lane.Context());
            if (T::ActiveCount(g))
                CHECK_THROWS(operators.ValidateMeans({engine, lane}, trial));
            else
                CHECK_NOTHROW(operators.ValidateMeans({engine, lane}, trial));
            // A caller-owned retry uses the same operator and accepted input;
            // fixed dt is not secretly clipped by source setup or UpdateFlow.
            C::QueuedEquationOperations(lane).Copy(trial, initial);
            stages.UpdateFlow({engine, lane}, initial, rhs, trial, {}, 1, {.05 * Tau, 0, 1});
            engine.Synchronize();
            CHECK_NOTHROW(operators.ValidateMeans({engine, lane}, trial));
            T::CheckHoleCopy(g, trial.CoupledField().Owned(), baseline);
        }
    }
}

TEST_CASE("Cartesian source rates augment only the common cell CFL and pseudo-time spectra")
{
    Spectra<2>();
    Spectra<3>();
}
TEST_CASE("Shared Cartesian FE BE and trapezoid steps converge to the mechanical source ODE")
{
    Refinement();
}
TEST_CASE("Shared implicit source steps preserve ACM pressure and three dimensional hole states")
{
    Representative<2>();
    Representative<3>();
}
TEST_CASE("Shared source time histories discard retry and restore prepared stages")
{
    T::Fixture<2> fixture(false, T::Solid::Low, 0, false, false, 1);
    for (int backend : {0, 2})
        for (const std::string method : {"bdf1", "trapz"})
            (void)Advance(fixture, false, method, 2, backend, true);
}
TEST_CASE("Source thermal forecasts and explicit low endpoints require a caller owned retry")
{
    ThermalRetry();
}
