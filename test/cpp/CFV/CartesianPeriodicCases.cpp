#include "CartesianPeriodicNumerics.hpp"
#include "CFV/Plans/CartesianPointBasisView.hpp"

namespace
{
    namespace N = CartesianPeriodicNumerics;
    namespace T = N::T;
    namespace F = N::F;
    namespace S = N::S;
    namespace R = N::R;
    using N::I;
    using N::Matrix;
    template <int dim>
    void Cache(const T::Fixture<dim> &fixture, const F::VariationalReconstructionPlan &plan, int degree)
    {
        const auto meshRead = fixture.space.Mesh().AcquireRead();
        const auto mesh = meshRead.HostView();
        const auto basis = plan.AcquireBasisRead();
        const auto metricRead = plan.Metrics().AcquireRead();
        const auto axes = T::Axes(fixture.space.Mesh().Root());
        I sides[2]{};
        metricRead.VisitTyped([&](const auto &metric)
                              {
            using View = std::decay_t<decltype(metric)>;
            if constexpr (!std::is_same_v<View, F::FiniteVolumeHostView>)
                for (I face = 0; face < mesh.localFaces; ++face)
                    for (unsigned side = 0; side < 2; ++side)
                    {
                        const I cell = mesh.FaceCells(face)[side];
                        if (cell < 0 || cell >= mesh.ownedCells) continue;
                        ++sides[side];
                        const I begin = metric.FaceQuadratureBegin(face), end = metric.FaceQuadratureEnd(face);
                        for (const I q : {I(-1), begin, end - 1})
                        {
                            N::Point point = q < 0 ? metric.GetFaceCent(face) : metric.GetFacePoint(q);
                            // Metric points start in parent zero. The oracle
                            // independently subtracts one root period for the
                            // lower material image, including self faces.
                            const auto patch = mesh.IntegrationFaceKey(face);
                            if (patch.anchor[patch.axis] == 0 && side == 1)
                                point -= fixture.space.Mesh().Root().side * axes.col(patch.axis);
                            const auto center = T::Center(fixture.space.Mesh().Root(), mesh.CellKey(cell));
                            const double half = .5 * std::ldexp(fixture.space.Mesh().Root().side, -int(mesh.CellKey(cell).level));
                            const auto expected = N::PhysicalBasis(dim, degree, axes.transpose() * (point - center) / half, half, axes);
                            F::Math::SmallMatrix scratch;
                            const auto value = basis.FaceBasis(face, int(side), q, degree, scratch);
                            REQUIRE(value.derivatives == expected.rows()); REQUIRE(value.modes == expected.cols());
                            for (I d = 0; d < expected.rows(); ++d)
                                for (I m = 0; m < expected.cols(); ++m)
                                    CHECK(value(int(d), int(m)) == doctest::Approx(expected(d, m)).epsilon(3e-10).scale(1));
                            if (q >= 0)
                            {
                                const auto table = plan.GetCachedFaceBasis(face, int(side), int(q - begin));
                                REQUIRE(table.rows() == expected.rows());
                                REQUIRE(table.cols() == expected.cols());
                                for (I d = 0; d < table.rows(); ++d)
                                    for (I m = 0; m < table.cols(); ++m)
                                        CHECK(table(d, m) == doctest::Approx(expected(d, m)).epsilon(3e-10).scale(1));
                            }
                        }
                    } });
        CHECK(T::Global(sides[0]) > 0);
        CHECK(T::Global(sides[1]) > 0);
        uint64_t bytes = 0;
        for (const auto &table : plan.StorageReport().tables)
            if (table.name == "Cartesian/referenceFaceBasis")
                bytes += table.payloadBytes;
        const I points = dim == 2 ? 4 : 16, classes = dim == 2 ? 12 : 30;
        const I derivatives = plan.NRecDOF() + 1;
        CHECK(bytes == uint64_t(points * classes * derivatives * plan.NRecDOF()) * sizeof(double));
    }
    template <int dim>
    void Reconstruction(T::D::SfcOrdering order, unsigned level, bool adaptive, bool rotated, int degree, bool filtered)
    {
        T::Fixture<dim> fixture(order, level, adaptive, rotated);
        const auto geometry = N::MakeGeometry(fixture);
        const auto means = N::Means(geometry), coefficients = N::Coefficients(geometry, degree);
        for (bool cached : {false, true})
        {
            auto settings = N::Settings(degree, cached);
            if (filtered)
            {
                // A predefined absolute cutoff exercises ROOT-basis filtering
                // of the independently assembled effective self operator.
                settings.svdAbsoluteTolerance = 2.;
                settings.svdTolerance = .08;
            }
            F::FiniteVolumeMetricOptions options;
            options.integrationOrder = settings.intOrder;
            const auto metrics = F::FiniteVolumePlan::ConstructMetrics(T::G::MeshFacade(fixture.space), options);
            const auto host = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings);
            Cache(fixture, host, degree);
            const auto resident = S::TestDevice() == R::Device::Host() ? metrics : metrics.Placed(S::TestDevice(), S::Context());
            const auto plan = S::TestDevice() == R::Device::Host() ? host : host.Place(S::TestDevice(), S::Context(), {}, &resident);
            I oracleDiscarded = 0;
            const auto operators = N::Operators(geometry, settings, &oracleDiscarded);
            if (filtered)
            {
                I localDiscarded = 0;
                for (I cell = 0; cell < metrics.NumCell(); ++cell)
                    localDiscarded += host.NRecDOF() - host.GetCellInverseDiagnostics(cell).rank;
                const I expectedDiscarded = T::Global(oracleDiscarded);
                CHECK(expectedDiscarded > 0);
                CHECK(T::Global(localDiscarded) == expectedDiscarded);
                CHECK(host.GetInverseDiagnostics().discardedModes == expectedDiscarded);
            }
            const auto expected = S::Linear(geometry.expanded, operators, means, coefficients);
            auto mean = resident.BuildField(N::Q::Components), input = plan.BuildCoefficients(N::Q::Components);
            auto output = plan.BuildCoefficients(N::Q::Components), rhs = plan.BuildCoefficients(N::Q::Components);
            S::Upload(mean, means.topRows(geometry.materialCells));
            S::Upload(input, coefficients.topRows(geometry.materialCells));
            const auto boundary = plan.BuildBoundaryValues(N::Q::Components);
            REQUIRE(boundary.values.RowCount() == 0);
            plan.ApplyLinearOperator(input, output);
            N::Check(output.Owned(), expected.action);
            plan.BuildRightHandSide(mean, boundary, rhs);
            N::Check(rhs.Owned(), expected.rhs);
            plan.ApplyLocalPreconditioner(input, output);
            N::Check(output.Owned(), expected.inverse);
            plan.ComputeResidual(rhs, input, output);
            N::Check(output.Owned(), expected.rhs - expected.action);
            auto work = plan.BuildWorkspace(N::Q::Components);
            plan.DoReconstructionIterTo(mean, input, work, boundary);
            N::Check(work.temporary.Owned(), S::Sweep(geometry.expanded, operators, settings, means, coefficients));
            plan.DoReconstructionIterTo(mean, input, work, boundary, F::ReconstructionRegion::Core);
            plan.DoReconstructionIterTo(mean, input, work, boundary, F::ReconstructionRegion::HaloDependent);
            N::Check(work.temporary.Owned(), S::Sweep(geometry.expanded, operators, settings, means, coefficients));
            const auto inverseHost = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, {false, false, false, true, false});
            const auto inverse = S::TestDevice() == R::Device::Host() ? inverseHost : inverseHost.Place(S::TestDevice(), S::Context(), {}, &resident);
            inverse.ApplyLocalPreconditioner(input, output);
            N::Check(output.Owned(), expected.inverse);
            const auto rawHost = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, {false, false, true, false, false});
            const auto raw = S::TestDevice() == R::Device::Host() ? rawHost : rawHost.Place(S::TestDevice(), S::Context(), {}, &resident);
            raw.ApplyLinearOperator(input, output);
            N::Check(output.Owned(), expected.action);
            if (!filtered)
                for (int degreePart = degree; degreePart >= 1; --degreePart)
                {
                    const Eigen::VectorXd indicator = Eigen::VectorXd::Ones(geometry.expanded.physical.owned);
                    const auto limited = S::WBAP(geometry.expanded, settings, coefficients, degreePart, {}, {}, indicator);
                    plan.DoLimiterWBAP_3OrderTo(input, work, degreePart);
                    N::Check(work.temporary.Owned(), limited, 2e-8);
                }
        }
    }
    template <int dim>
    void Gradients()
    {
        for (const unsigned level : {0u, 1u})
        {
            T::Fixture<dim> fixture(T::D::SfcOrdering::Hilbert, level, level != 0, true);
            const auto geometry = N::MakeGeometry(fixture);
            const auto means = N::Means(geometry);
            const auto metrics = F::FiniteVolumePlan::ConstructMetrics(T::G::MeshFacade(fixture.space));
            const auto resident = S::TestDevice() == R::Device::Host() ? metrics : metrics.Placed(S::TestDevice(), S::Context());
            for (const auto method : {F::GradientMethod::GreenGauss, F::GradientMethod::LeastSquares, F::GradientMethod::GGMP})
            {
                const auto host = F::GradientPlan::Prepare(metrics, method);
                const auto plan = S::TestDevice() == R::Device::Host() ? host : host.Placed(resident, S::Context());
                auto mean = resident.BuildField(N::Q::Components), gradient = resident.BuildField(N::Q::Components * dim);
                S::Upload(mean, means.topRows(geometry.materialCells));
                auto boundary = plan.BuildBoundaryValues(N::Q::Components);
                auto workspace = plan.BuildWorkspace(N::Q::Components, {}, true);
                R::EagerEngine engine;
                const auto stream = S::Stream(engine);
                plan.Evaluate(engine, stream, mean, boundary, gradient, workspace);
                engine.Synchronize();
                plan.CheckStatus(workspace);
                const auto operators = S::P::Assemble(geometry.expanded.physical, method);
                const auto expected = S::P::Evaluate(geometry.expanded.physical, operators, means, N::Q::Components, false);
                N::Check(gradient.Owned(), expected, 4e-10);
            }
        }
    }
}

TEST_CASE("Cartesian periodic raw inverse sweep cache and modal limiter match independent image quadrature")
{
    for (const auto order : {T::D::SfcOrdering::Morton, T::D::SfcOrdering::Hilbert})
        for (int degree = 1; degree <= 3; ++degree)
        {
            Reconstruction<2>(order, 0, false, false, degree, false);
            Reconstruction<3>(order, 0, false, true, degree, false);
            Reconstruction<2>(order, 1, true, true, degree, false);
            Reconstruction<3>(order, 1, true, false, degree, false);
        }
    Reconstruction<2>(T::D::SfcOrdering::Morton, 0, false, true, 3, true);
    Reconstruction<3>(T::D::SfcOrdering::Hilbert, 0, false, false, 3, true);
}
TEST_CASE("Cartesian P3 periodic Jacobi panels preserve component order, split execution and failed commits")
{
    using Kernel = F::ReconstructionDeviceKernel;
    T::Fixture<2> fixture(T::D::SfcOrdering::Hilbert, 2, false, true);
    const auto geometry = N::MakeGeometry(fixture);
    const auto settings = N::Settings(3);
    F::FiniteVolumeMetricOptions options;
    options.integrationOrder = settings.intOrder;
    const auto metrics = F::FiniteVolumePlan::ConstructMetrics(T::G::MeshFacade(fixture.space), options);
    const auto host = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings);
    const auto device = S::TestDevice();
    const auto resident = device == R::Device::Host() ? metrics : metrics.Placed(device, S::Context());
    const auto plan = device == R::Device::Host() ? host : host.Place(device, S::Context(), {}, &resident);
    const auto means = N::Means(geometry), coefficients = N::Coefficients(geometry, 3);
    const auto oracle = S::Sweep(geometry.expanded, N::Operators(geometry, settings), settings, means, coefficients);
    for (int width : {4, 5})
    {
        const auto expand = [width](const Matrix &base, int modes) -> Matrix
        {
            Matrix result(base.rows(), modes * width);
            for (int c = 0; c < width; ++c)
                result.middleCols(c * modes, modes) = (1. + .17 * c) * base.middleCols((c % N::Q::Components) * modes, modes);
            return result;
        };
        auto mean = resident.BuildField(width);
        auto input = plan.BuildCoefficients(width);
        auto output = plan.BuildCoefficients(width);
        auto work = plan.BuildWorkspace(width);
        const auto boundary = plan.BuildBoundaryValues(width);
        const Matrix expected = expand(oracle, 9);
        const Matrix old = expand(coefficients.topRows(geometry.materialCells), 9);
        S::Upload(input, old);
        for (const auto kernel : {Kernel::FP64, Kernel::FP64V2SIMT, Kernel::FP64V2MMA})
        {
            if (!plan.SupportsKernel(kernel))
                continue;
            INFO("width=", width, ", kernel=", int(kernel));
            R::EagerEngine engine(2);
            const auto stream = S::Stream(engine);
            S::Upload(mean, expand(means.topRows(geometry.materialCells), 1));
            plan.SubmitReconstructionIterTo(engine, stream, mean, input, work, boundary, F::ReconstructionRegion::Core, kernel);
            plan.SubmitReconstructionIterTo(engine, stream, mean, input, work, boundary, F::ReconstructionRegion::HaloDependent, kernel);
            plan.SubmitCommitReconstruction(engine, stream, output, work);
            engine.Synchronize();
            plan.CheckStatus(work);
            N::Check(output.Owned(), expected);

            S::Upload(mean, Matrix::Constant(geometry.materialCells, width, std::numeric_limits<double>::quiet_NaN()));
            S::Upload(output, old);
            plan.SubmitReconstructionIterTo(engine, stream, mean, input, work, boundary, F::ReconstructionRegion::All, kernel);
            plan.SubmitCommitReconstruction(engine, stream, output, work);
            engine.Synchronize();
            if (metrics.NumCell())
                CHECK_THROWS(plan.CheckStatus(work));
            N::Check(output.Owned(), old.topRows(metrics.NumCell()));
        }
    }
}

TEST_CASE("Cartesian periodic gradient methods use translated donor centers including self images")
{
    Gradients<2>();
    Gradients<3>();
}
