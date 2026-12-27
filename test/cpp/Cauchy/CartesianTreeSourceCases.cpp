#include "CartesianTreeModalFixture.hpp"
#include "Cauchy/Physics/BodyForcing.hpp"
#include "Cauchy/Implicit/LinearProblem.hpp"
#include <type_traits>

namespace
{
    namespace T = CartesianTreeModalTest;
    using T::I;
    using T::Matrix;
    using T::Point;
    constexpr double RelaxationTime = .37, ResidualScale = .63;
    const Point WallVelocity(.31, -.17, .09);

    Eigen::VectorXd Source(const Eigen::VectorXd &u, bool acm, double rate)
    {
        Eigen::VectorXd result = Eigen::VectorXd::Zero(u.size());
        if (rate == 0)
            return result;
        if (acm)
            result.head<3>() = rate * (WallVelocity - u.head<3>());
        else
        {
            result.segment<3>(1) = rate * (u[0] * WallVelocity - u.segment<3>(1));
            result[4] = u.segment<3>(1).dot(result.segment<3>(1)) / u[0];
        }
        return result;
    }
    Matrix Derivative(const Eigen::VectorXd &u, bool acm, double rate)
    {
        Matrix result = Matrix::Zero(u.size(), u.size());
        if (rate == 0)
            return result;
        if (acm)
            result.topLeftCorner<3, 3>() = -rate * Eigen::Matrix3d::Identity();
        else
        {
            const Point velocity = u.segment<3>(1) / u[0];
            result.block<3, 1>(1, 0) = rate * WallVelocity;
            result.block<3, 3>(1, 1) = -rate * Eigen::Matrix3d::Identity();
            result(4, 0) = rate * velocity.squaredNorm();
            result.block<1, 3>(4, 1) = rate * (WallVelocity - 2 * velocity).transpose();
        }
        return result;
    }
    template <int dim>
    std::vector<uint8_t> Band(const T::Fixture<dim> &fixture, T::Solid kind, int axis)
    {
        const auto &g = fixture.geometry;
        std::vector<uint8_t> result(size_t(g.physical.owned), 0);
        const auto bounds = T::Fixture<dim>::Bounds(fixture.space, kind, axis);
        for (I cell = 0; cell < g.physical.owned; ++cell)
        {
            if (!g.active[size_t(cell)] || kind == T::Solid::None)
                continue;
            Point extent = Point::Zero();
            for (int a = 0; a < dim; ++a)
                extent += .5 * g.physical.side[size_t(cell)] * g.physical.axes.col(a).cwiseAbs();
            const Point lower = g.physical.centers[size_t(cell)] - extent, upper = g.physical.centers[size_t(cell)] + extent;
            bool intersects = true;
            for (int a = 0; a < dim; ++a)
                intersects = intersects && lower[a] <= bounds.second[a] && upper[a] >= bounds.first[a];
            // Analytic axis-aligned solid boxes: an active intersecting cell
            // is precisely the uncertain/forcing band. No Geom mask record or
            // source-side cell selection is used by this oracle.
            result[size_t(cell)] = intersects;
        }
        return T::CompactOwned(g, result);
    }
    T::C::DomainSettings Settings(const T::Geometry &g, bool acm, int path, bool enabled, bool record)
    {
        T::C::DomainSettings settings;
        if (path == 3)
        {
            T::Mode mode;
            mode.degree = 3;
            mode.sweeps = 0;
            mode.viscous = true;
            settings = T::Settings(g, acm, mode);
        }
        else if (path == 1)
        {
            CartesianTreeP1Test::Mode mode;
            mode.gradient = "greenGauss";
            settings = CartesianTreeP1Test::P1Settings(g, acm, mode);
        }
        else
            settings = CartesianTreeCauchyTest::Settings(g, acm);
        settings.bodyForcing.enabled = enabled;
        settings.bodyForcing.relaxationTime = RelaxationTime;
        for (int d = 0; d < 3; ++d)
            settings.bodyForcing.wallVelocity[size_t(d)] = WallVelocity[d];
        settings.numerics.positivity = !acm;
        settings.numerics.faceFallback = false;
        settings.implicit.sourceJacobianMode = record && enabled ? "rhsQuadrature" : "center";
        return settings;
    }
    Matrix Means(const T::Geometry &g, bool acm)
    {
        return T::InitialMeans(g, T::Analytic(g, 3, acm), T::Seed::Analytic);
    }
    Matrix Probe(const T::Geometry &g, I width)
    {
        Matrix result(g.physical.owned, width);
        for (I row = 0; row < result.rows(); ++row)
            for (I col = 0; col < width; ++col)
                result(row, col) = .13 * (col + 1) + .07 * g.physical.centers[size_t(row)][0] - .03 * g.physical.centers[size_t(row)][1];
        return result;
    }
    Matrix CanonicalDiagonal(const T::C::LinearProblemContext &matrix)
    {
        const auto values = T::Read(matrix.Diagonal());
        const I width = matrix.Components();
        Matrix result = Matrix::Zero(values.rows(), width * width);
        for (I row = 0; row < values.rows(); ++row)
            for (I i = 0; i < width; ++i)
                for (I j = 0; j < width; ++j)
                    result(row, i * width + j) = matrix.DiagonalMode() == T::C::DiagonalStorage::Entries ? (i == j ? values(row, i) : 0) : values(row, matrix.RowMajorBlocks() ? i * width + j : j * width + i);
        return result;
    }
    struct Record
    {
        Matrix residual, low, derivative, diagonal, action;
    };
    Record Run(const T::C::PreparedDomainGeometry &source, const T::Geometry &g, T::C::DomainSettings settings,
               bool acm, int path, int backend, int matrixStyle = -1, bool zeroPolynomial = false,
               bool roe = false, bool selected = false, bool native = false)
    {
        const bool cuda = backend == 2 && T::TestDevice() != T::R::Device::Host();
        INFO("body force dim=", g.physical.dim, ", ACM=", acm, ", path=", path, ", backend=", backend,
             ", enabled=", settings.bodyForcing.enabled, ", Jacobian=", settings.implicit.sourceJacobianMode, ", matrix=", matrixStyle,
             ", Roe=", roe, ", selected=", selected, ", native AMG storage=", native);
        REQUIRE((!native || matrixStyle == 1));
        if (roe)
        {
            settings.numerics.flux = "Roe";
            settings.numerics.riemann.useStencil = false;
        }
        settings.execution.device = cuda ? "cuda" : "cpu";
        settings.execution.deviceOrdinal = cuda ? T::TestDevice().ordinal : 0;
        settings.execution.hostThreads = backend == 1 ? 1 : 0;
        settings.execution.overlap = backend != 1;
        settings.execution.layout = cuda ? "aos" : backend == 1 ? "soa"
                                               : backend == 2   ? "aosoa32"
                                                                : "aos";
        T::C::DomainExecutionContext execution(settings.execution);
        auto &engine = execution.Engine();
        const auto &lane = execution.ComputeStream();
        T::C::FiniteVolume plan(source, settings, T::C::EquationSystem::Resolve(settings.equation));
        if (cuda)
            plan = plan.Placed(T::TestDevice(), lane.Context());
        const I width = acm ? 4 : 5, owned = g.physical.owned;
        auto state = T::Field(plan, backend), output = T::C::EquationDofOperations::NewVector(state);
        auto reconstruction = plan.BuildReconstructionState(state);
        auto workspace = plan.BuildWorkspace(state);
        if (roe)
            REQUIRE(plan.HasRoeJacobianKernel(*workspace));
        const auto means = Means(g, acm);
        T::Upload(state.CoupledField().Owned(), means, lane.Context());
        T::Upload(state.CoupledField().Ghost(), Matrix::Constant(plan.Metrics().Cells().NumGhost(), width, T::Poison), lane.Context());
        if (path == 3)
        {
            auto input = T::C::EquationDofOperations::NewVector(plan.ReconstructionGuess(*reconstruction));
            auto coefficients = T::InitialCoefficients(g, T::Analytic(g, 3, acm), T::Seed::Analytic);
            if (zeroPolynomial)
                coefficients = T::PoisonHoles(g, Matrix::Zero(coefficients.rows(), coefficients.cols()));
            T::Upload(input.CoupledField().Owned(), coefficients, lane.Context());
            plan.RestoreReconstructionGuess(*reconstruction, input, {}, lane);
        }
        T::C::AuxiliaryRequest request;
        request.meanThermodynamics = request.faceSpectralRadius = true;
        auto auxiliary = plan.BuildAuxiliaryValues(request);
        auto derivative = plan.BuildSourceDerivative(state);
        CHECK(bool(derivative) == (settings.bodyForcing.enabled && settings.implicit.sourceJacobianMode == "rhsQuadrature"));
        if (derivative)
            T::Upload(*derivative, Matrix::Constant(owned, width * width, T::Poison), lane.Context());
        T::Upload(output.CoupledField().Owned(), Matrix::Constant(owned, width, T::Sentinel), lane.Context());
        auto evaluation = T::C::FiniteVolumeEvaluation::Spatial(output, .12, std::ref(auxiliary));
        if (derivative)
            evaluation.sourceDerivative.Emplace(*derivative);
        plan.Execute(state, *reconstruction, *workspace, execution, evaluation);
        engine.Synchronize();
        Record record;
        record.residual = T::Read(output.CoupledField().Owned());
        if (!acm)
            record.low = T::Read(plan.LowOrderResidual(*workspace).CoupledField().Owned());
        if (derivative)
            record.derivative = T::Read(*derivative);
        for (I row = 0; row < owned; ++row)
        {
            for (I col = 0; col < width; ++col)
            {
                CHECK(std::isfinite(record.residual(row, col)));
                if (!g.active[size_t(row)])
                {
                    CHECK(record.residual(row, col) == 0);
                    if (!acm)
                        CHECK(record.low(row, col) == 0);
                }
            }
            if (derivative)
                for (I col = 0; col < width * width; ++col)
                {
                    CHECK(std::isfinite(record.derivative(row, col)));
                    if (!g.active[size_t(row)])
                        CHECK(record.derivative(row, col) == 0);
                }
        }
        if (matrixStyle >= 0)
        {
            const bool full = matrixStyle != 2, evaluated = matrixStyle == 3, rowMajor = matrixStyle == 1;
            T::C::LinearMatrixOptions options;
            options.rowMajorBlocks = rowMajor;
            options.indices = rowMajor ? T::C::LinearIndexStorage::Int32 : T::C::LinearIndexStorage::Int64;
            options.amgxNativeStorage = native;
            auto matrix = plan.BuildLinearProblem(state, full ? T::C::DiagonalStorage::Block : T::C::DiagonalStorage::Entries,
                                                  evaluated ? T::C::OffDiagonalStorage::DirectEvaluated : T::C::OffDiagonalStorage::Assembled, options);
            T::R::Array<double> inverseTau(T::R::RowLayout::Dense(owned, 1), lane.Context().device);
            T::Upload(inverseTau, T::PoisonHoles(g, Matrix::Constant(owned, 1, .29)), lane.Context());
            T::C::FiniteVolume::JacobianContext context{*reconstruction, *workspace, lane};
            if (derivative)
                context.sourceDerivative.Emplace(*derivative);
            T::C::JacobianPreparation controls{1.1, ResidualScale, roe};
            if (selected)
                controls.updateComponents = {0, 1, 4};
            plan.PrepareJacobian(state, auxiliary, inverseTau, *matrix, controls, .12, {}, context);
            record.diagonal = CanonicalDiagonal(*matrix);
            auto probe = T::C::EquationDofOperations::NewVector(state), action = T::C::EquationDofOperations::NewVector(state);
            T::Upload(probe.CoupledField().Owned(), Probe(g, width), lane.Context());
            T::Upload(probe.CoupledField().Ghost(), Matrix::Constant(plan.Metrics().Cells().NumGhost(), width, T::Poison), lane.Context());
            auto halo = plan.BindHalo(probe.CoupledField());
            halo.Begin(lane.Context()).Wait();
            matrix->SubmitApply(engine, lane, probe, action);
            matrix->CheckQueuedActions(engine, lane);
            engine.Synchronize();
            record.action = T::Read(action.CoupledField().Owned());
            for (I row = 0; row < owned; ++row)
                if (!g.active[size_t(row)])
                {
                    CHECK(matrix->Columns()[size_t(row)].empty());
                    for (I i = 0; i < width; ++i)
                        for (I j = 0; j < width; ++j)
                            CHECK(record.diagonal(row, i * width + j) == (i == j ? 1 : 0));
                }
        }
        if (backend == 0)
        {
            // Immediate public replay checks additive semantics independently
            // of the queued spatial controller, including inactive rows.
            auto face = T::C::EquationDofOperations::NewVector(state), increment = T::C::EquationDofOperations::NewVector(state);
            plan.EvaluateFlux(state, face, *reconstruction, *workspace, DNDS::CFV::ReconstructionRegion::All, .12);
            plan.AddSource(state, face, *reconstruction, *workspace, .12);
            T::Check(T::Read(face.CoupledField().Owned()), record.residual, 3e-10);
            T::Upload(increment.CoupledField().Owned(), Matrix::Constant(owned, width, T::Sentinel), lane.Context());
            plan.AddSource(state, increment, *reconstruction, *workspace, .12);
            const auto once = T::Read(increment.CoupledField().Owned());
            plan.AddSource(state, increment, *reconstruction, *workspace, .12);
            T::Check(T::Read(increment.CoupledField().Owned()), 2 * once - Matrix::Constant(owned, width, T::Sentinel), 3e-12);
            for (I row = 0; row < owned; ++row)
                if (!g.active[size_t(row)])
                    for (I col = 0; col < width; ++col)
                        CHECK(once(row, col) == T::Sentinel);
        }
        T::CheckHoleCopy(g, state.CoupledField().Owned(), means);
        return record;
    }

    void CheckDifference(const Record &off, const Record &on, const T::Geometry &g,
                         const std::vector<uint8_t> &band, bool acm, int matrixStyle = -1, bool selected = false)
    {
        const auto means = Means(g, acm);
        const I width = means.cols();
        Matrix forcing = Matrix::Zero(g.physical.owned, width), derivative = Matrix::Zero(g.physical.owned, width * width);
        Matrix action = Matrix::Zero(g.physical.owned, width);
        const auto probe = Probe(g, width);
        for (I row = 0; row < g.physical.owned; ++row)
        {
            if (!band[size_t(row)])
                continue;
            REQUIRE(g.active[size_t(row)]);
            forcing.row(row) = (T::Volume(g, row) * Source(means.row(row).transpose(), acm, 1 / RelaxationTime)).transpose();
            Matrix block = -T::Volume(g, row) * Derivative(means.row(row).transpose(), acm, 1 / RelaxationTime);
            for (I i = 0; i < width; ++i)
                for (I j = 0; j < width; ++j)
                    derivative(row, i * width + j) = block(i, j);
            if (selected)
                for (I i = 0; i < width; ++i)
                    for (I j = 0; j < width; ++j)
                        if ((i != 0 && i != 1 && i != 4) || (j != 0 && j != 1 && j != 4))
                            block(i, j) = 0;
            if (matrixStyle == 2)
                block = block.diagonal().eval().asDiagonal();
            action.row(row) = (ResidualScale * block * probe.row(row).transpose()).transpose();
        }
        T::Check(on.residual - off.residual, forcing, 3e-10);
        if (!acm)
            T::Check(on.low - off.low, forcing, 3e-10);
        if (on.derivative.cols())
            T::Check(on.derivative, derivative, 5e-12);
        if (matrixStyle >= 0)
        {
            Matrix diagonal = derivative;
            if (matrixStyle == 2 || selected)
                for (I row = 0; row < diagonal.rows(); ++row)
                    for (I i = 0; i < width; ++i)
                        for (I j = 0; j < width; ++j)
                            if ((matrixStyle == 2 && i != j) ||
                                (selected && ((i != 0 && i != 1 && i != 4) || (j != 0 && j != 1 && j != 4))))
                                diagonal(row, i * width + j) = 0;
            T::Check(on.diagonal - off.diagonal, ResidualScale * diagonal, 3e-9);
            T::Check(on.action - off.action, action, 3e-9);
        }
    }
    template <int dim>
    void Residuals()
    {
        T::Fixture<dim> fixture(true, T::Solid::Low, dim - 1, true, false, 2,
                                dim == 2 ? T::D::SfcOrdering::Morton : T::D::SfcOrdering::Hilbert);
        const auto g = T::CompactGeometry(fixture.geometry);
        T::CheckTwoActiveSizes(fixture);
        const auto band = Band(fixture, T::Solid::Low, dim - 1);
        CHECK(T::Global(std::count(band.begin(), band.end(), uint8_t(1))) > 0);
        CHECK(T::Global(T::ActiveCount(g) - std::count(band.begin(), band.end(), uint8_t(1))) > 0);
        const T::C::PreparedDomainGeometry source(fixture.space, fixture.mask);
        for (bool acm : {false, true})
            for (int path : {0, 1, 3})
                for (int backend : {0, 1, 2})
                {
                    const auto off = Run(source, g, Settings(g, acm, path, false, false), acm, path, backend);
                    const auto on = Run(source, g, Settings(g, acm, path, true, true), acm, path, backend);
                    CheckDifference(off, on, g, band, acm);
                    if (path == 3 && backend == 2)
                    {
                        const auto flatOff = Run(source, g, Settings(g, acm, path, false, false), acm, path, backend, -1, true);
                        const auto flatOn = Run(source, g, Settings(g, acm, path, true, true), acm, path, backend, -1, true);
                        CheckDifference(flatOff, flatOn, g, band, acm);
                        T::Check(on.residual - off.residual, flatOn.residual - flatOff.residual, 3e-10);
                    }
                }
    }
    template <int dim>
    void Jacobians()
    {
        T::Fixture<dim> fixture(true, T::Solid::Low, 0, false, false, 2,
                                dim == 2 ? T::D::SfcOrdering::Hilbert : T::D::SfcOrdering::Morton);
        CHECK(T::Global(fixture.geometry.parentOneWalls) > 0);
        CHECK(T::Global(fixture.geometry.splitWalls) > 0);
        const auto g = T::CompactGeometry(fixture.geometry);
        const auto band = Band(fixture, T::Solid::Low, 0);
        const T::C::PreparedDomainGeometry source(fixture.space, fixture.mask);
        for (bool acm : {false, true})
            for (int variant = 0; variant < (acm ? 2 : 4); ++variant)
            {
                const int path = variant % 2 ? 3 : 0;
                const bool record = variant % 2;
                const int matrixStyle = variant;
                for (int backend : {0, 2})
                {
                    const auto off = Run(source, g, Settings(g, acm, path, false, false), acm, path, backend, matrixStyle);
                    const auto on = Run(source, g, Settings(g, acm, path, true, record), acm, path, backend, matrixStyle);
                    CheckDifference(off, on, g, band, acm, matrixStyle);
                    if (matrixStyle == 1)
                    {
                        const auto nativeOff = Run(source, g, Settings(g, acm, path, false, false), acm, path, backend,
                                                   matrixStyle, false, false, false, true);
                        const auto nativeOn = Run(source, g, Settings(g, acm, path, true, record), acm, path, backend,
                                                  matrixStyle, false, false, false, true);
                        CheckDifference(nativeOff, nativeOn, g, band, acm, matrixStyle);
                        // Compare complete actions as well as source differences:
                        // an identical off-diagonal packing error must not cancel.
                        T::Check(nativeOff.diagonal, off.diagonal, 3e-11);
                        T::Check(nativeOff.action, off.action, 3e-11);
                        T::Check(nativeOn.diagonal, on.diagonal, 3e-11);
                        T::Check(nativeOn.action, on.action, 3e-11);
                        T::Check(nativeOn.derivative, on.derivative, 3e-12);
                    }
                }
            }
        if constexpr (dim == 2)
            for (int matrixStyle : {0, 3})
                for (int backend : {0, 2})
                {
                    const bool selected = matrixStyle == 3;
                    const auto off = Run(source, g, Settings(g, false, 0, false, false), false, 0, backend,
                                         matrixStyle, false, true, selected);
                    const auto on = Run(source, g, Settings(g, false, 0, true, selected), false, 0, backend,
                                        matrixStyle, false, true, selected);
                    CheckDifference(off, on, g, band, false, matrixStyle, selected);
                    if (matrixStyle == 0)
                    {
                        const auto nativeOff = Run(source, g, Settings(g, false, 0, false, false), false, 0, backend,
                                                   1, false, true, false, true);
                        const auto nativeOn = Run(source, g, Settings(g, false, 0, true, false), false, 0, backend,
                                                  1, false, true, false, true);
                        CheckDifference(nativeOff, nativeOn, g, band, false, 1);
                        T::Check(nativeOff.diagonal, off.diagonal, 3e-11);
                        T::Check(nativeOff.action, off.action, 3e-11);
                        T::Check(nativeOn.diagonal, on.diagonal, 3e-11);
                        T::Check(nativeOn.action, on.action, 3e-11);
                    }
                }
    }
    template <int dim>
    void EmptyAndOwnership()
    {
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        for (int scenario = 0; scenario < 3; ++scenario)
        {
            const auto kind = scenario == 0 ? T::Solid::Low : scenario == 1 ? T::Solid::None
                                                                            : T::Solid::All;
            T::Fixture<dim> fixture(false, kind, 0, false, false, scenario ? 0 : 2);
            const auto g = T::CompactGeometry(fixture.geometry);
            const auto band = Band(fixture, kind, 0);
            if (mpi.size > 1)
            {
                if (!scenario)
                    CHECK(T::Global(g.ownedHoleGhostActive) > 0);
                else
                    CHECK(T::Global(fixture.geometry.physical.owned == 0) > 0);
            }
            const bool acm = scenario == 1;
            const T::C::PreparedDomainGeometry source(fixture.space, fixture.mask);
            const auto off = Run(source, g, Settings(g, acm, 3, false, false), acm, 3, 2, 1);
            const auto on = Run(source, g, Settings(g, acm, 3, true, true), acm, 3, 2, 1);
            CheckDifference(off, on, g, band, acm, 1);
        }
    }
}

TEST_CASE("Cartesian cell-mean forcing is additive and independent of P0 P1 P3 reconstructed volume samples")
{
    Residuals<2>();
    Residuals<3>();
}
TEST_CASE("Cartesian forcing center and paired source derivatives have exact sign cross terms and matrix action")
{
    Jacobians<2>();
    Jacobians<3>();
}
TEST_CASE("Cartesian forcing skips holes before source physics and supports empty ranks and ghost active neighbors")
{
    EmptyAndOwnership<2>();
    EmptyAndOwnership<3>();
}
TEST_CASE("Mechanical source closure distinguishes continuous thermal conservation from FE BE and trapezoid drift")
{
    T::C::BodyForcingSettings settings;
    settings.enabled = true;
    settings.relaxationTime = RelaxationTime;
    for (int d = 0; d < 3; ++d)
        settings.wallVelocity[size_t(d)] = WallVelocity[d];
    const auto law = settings.KernelParameters();
    constexpr double rho = 1.3, internal = 2.7;
    const Point slip(.42, -.23, .18), velocity = WallVelocity + slip;
    Eigen::VectorXd initial(5);
    initial << rho, rho * velocity[0], rho * velocity[1], rho * velocity[2], internal + .5 * rho * velocity.squaredNorm();
    Eigen::VectorXd value(5);
    law.Evaluate<false>(initial.data(), value.data());
    T::Check(value, Source(initial, false, 1 / RelaxationTime), 3e-14);
    CHECK(value[0] == 0);
    CHECK(value[4] - velocity.dot(value.segment<3>(1)) == doctest::Approx(0).epsilon(3e-14).scale(1));
    // These are point-source consistency checks, not acceptance of a Domain
    // integrator. Evaluate the production law at analytically known theta-
    // method velocities; finite-step work differs from the kinetic increment.
    for (const double z : {.1, .4, 1.2})
        for (const double theta : {0., .5, 1.})
        {
            const double q = (1 - (1 - theta) * z) / (1 + theta * z);
            const Point nextVelocity = WallVelocity + q * slip;
            Eigen::VectorXd next = initial, nextSource(5);
            next.segment<3>(1) = rho * nextVelocity;
            law.Evaluate<false>(next.data(), nextSource.data());
            const double dt = z * RelaxationTime;
            next[4] = initial[4] + dt * ((1 - theta) * value[4] + theta * nextSource[4]);
            T::Check(next.segment<3>(1), initial.segment<3>(1) + dt * ((1 - theta) * value.segment<3>(1) + theta * nextSource.segment<3>(1)), 3e-14);
            const double drift = theta == 0 ? -.5 * rho * z * z * slip.squaredNorm() : theta == 1 ? .5 * rho * z * z * slip.squaredNorm() / ((1 + z) * (1 + z))
                                                                                                  : -.25 * rho * z * z * z * slip.squaredNorm() / ((1 + .5 * z) * (1 + .5 * z));
            CHECK(next[4] - .5 * rho * nextVelocity.squaredNorm() - internal == doctest::Approx(drift).epsilon(3e-12).scale(1));
        }
    Matrix matrix = Matrix::Zero(5, 5);
    std::array<double, 25> derivative{};
    law.Derivative<false>(initial.data(), derivative.data(), 5);
    for (int row = 0; row < 5; ++row)
        for (int col = 0; col < 5; ++col)
            matrix(row, col) = derivative[size_t(row * 5 + col)];
    T::Check(matrix, Derivative(initial, false, 1 / RelaxationTime), 3e-14);
    for (int column = 0; column < 5; ++column)
    {
        const double epsilon = 1e-6;
        Eigen::VectorXd plus = initial, minus = initial, a(5), b(5);
        plus[column] += epsilon;
        minus[column] -= epsilon;
        law.Evaluate<false>(plus.data(), a.data());
        law.Evaluate<false>(minus.data(), b.data());
        T::Check((a - b) / (2 * epsilon), matrix.col(column), 3e-9);
    }
    settings.enabled = false;
    const auto disabled = settings.KernelParameters();
    initial.setConstant(T::Poison);
    disabled.Evaluate<false>(initial.data(), value.data());
    T::Check(value, Eigen::VectorXd::Zero(5), 3e-14);
    derivative.fill(T::Poison);
    disabled.Derivative<false>(initial.data(), derivative.data(), 5);
    for (const auto entry : derivative)
        CHECK(entry == 0);
}
TEST_CASE("Body forcing configuration is explicit Cartesian-only and rejects invalid or missing contracts")
{
    T::Fixture<2> fixture(false, T::Solid::None);
    auto settings = Settings(fixture.geometry, false, 0, true, true);
    const T::C::PreparedDomainGeometry source(fixture.space, fixture.mask);
    // Direct prepared geometry is authoritative; mesh.kind retains its legacy
    // default here because no factory is asked to create another mesh.
    CHECK_NOTHROW(T::C::FiniteVolume(source, settings, T::C::EquationSystem::Resolve(settings.equation)));
    const T::C::Json encoded(settings.bodyForcing);
    CHECK(T::C::Json(encoded.get<T::C::BodyForcingSettings>()) == encoded);
    settings.mesh.kind = "cartesian";
    const T::C::Json input{{"defaults", settings}};
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    const auto resolved = T::C::SimulationConfig::Resolve(input, mpi.size);
    CHECK(T::C::Json(resolved.Domains()[0].settings.bodyForcing) == encoded);
    CHECK(T::C::SimulationConfig::InputSchema()["properties"]["defaults"]["properties"].contains("bodyForcing"));
    for (const auto &value : std::vector<std::pair<std::string, T::C::Json>>{
             {"/defaults/bodyForcing/relaxationTime", 0}, {"/defaults/bodyForcing/relaxationTime", -1}, {"/defaults/bodyForcing/wallVelocity", T::C::Json::array({0, 0})}, {"/defaults/mesh/kind", "unstructured"}})
    {
        auto malformed = input;
        malformed[T::C::Json::json_pointer(value.first)] = value.second;
        CHECK_THROWS(T::C::SimulationConfig::Resolve(malformed, mpi.size));
    }
    for (const double bad : {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::denorm_min()})
    {
        auto invalid = settings;
        invalid.bodyForcing.relaxationTime = bad;
        CHECK_THROWS(invalid.bodyForcing.Validate());
        CHECK_THROWS(T::C::FiniteVolume(source, invalid, T::C::EquationSystem::Resolve(invalid.equation)));
    }
    auto invalid = settings;
    invalid.bodyForcing.wallVelocity[2] = T::Poison;
    CHECK_THROWS(invalid.bodyForcing.Validate());
    CHECK_THROWS(T::C::FiniteVolume(source, invalid, T::C::EquationSystem::Resolve(invalid.equation)));
    invalid = settings;
    if (mpi.rank == 0)
        invalid.bodyForcing.relaxationTime = 0;
    CHECK_THROWS(T::C::FiniteVolume(source, invalid, T::C::EquationSystem::Resolve(invalid.equation)));
    CHECK_NOTHROW(T::C::FiniteVolume(source, settings, T::C::EquationSystem::Resolve(settings.equation)));
    static_assert(!std::is_default_constructible_v<DNDS::Geom::Cartesian::CartesianSolidMask<2>>);
    const auto mesh = T::ActiveBoxes(fixture);
    CHECK_THROWS(T::C::FiniteVolume(mesh, settings, T::C::EquationSystem::Resolve(settings.equation)));
    settings.bodyForcing.enabled = false;
    settings.implicit.sourceJacobianMode = "center";
    CHECK_NOTHROW(T::C::FiniteVolume(mesh, settings, T::C::EquationSystem::Resolve(settings.equation)));
    CHECK_NOTHROW(T::C::FiniteVolume(source, settings, T::C::EquationSystem::Resolve(settings.equation)));
    settings.bodyForcing.relaxationTime = -1;
    CHECK_THROWS(settings.bodyForcing.Validate());
}
