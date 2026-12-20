#include "CartesianTreeP1Fixture.hpp"

namespace CartesianTreeP1Test
{
    Matrix AffineDerivative(int dim, bool acm, int pass)
    {
        Matrix result(acm ? 4 : 5, dim);
        for (I component = 0; component < result.rows(); ++component)
            for (int axis = 0; axis < dim; ++axis)
                result(component, axis) = .013 * (component + 1) * (axis == 1 ? -.7 : axis == 2 ? .4
                                                                                                : 1.) *
                                          (1 + .17 * pass);
        return result;
    }

    Eigen::VectorXd Sample(const Geometry &g, I cell, bool acm, Profile profile, int pass)
    {
        const auto &x = g.physical.centers[size_t(cell)];
        if (profile == Profile::Affine)
        {
            Eigen::VectorXd value(acm ? 4 : 5);
            if (acm)
                value << .2, -.1, .05, 1.1;
            else
                value << 1.2, .22, -.13, .09, 3.1;
            return value + AffineDerivative(g.physical.dim, acm, pass) * x.head(g.physical.dim);
        }
        double rho = 1.1 + .13 * std::sin(3.1 * x[0] + .8 * x[1] + .2 * pass);
        double pressure = 1.2 + .11 * std::cos(2.7 * x[1] - .6 * x[2] - .1 * pass);
        Point velocity{.21 + .14 * std::sin(4 * x[1] + .3 * pass),
                       -.09 + .12 * std::cos(3 * x[0] - .2 * pass), .07 + .08 * std::sin(2 * x[2] + x[0])};
        double variance = 0;
        if (profile == Profile::Couette)
        {
            rho = pressure = 1;
            velocity = .3 * x.dot(g.physical.axes.col(1)) * g.physical.axes.col(0);
            // The root is orthogonal, so the exact second moment in its
            // shear coordinate is h^2/12, including fully rotated 3-D roots.
            variance = .5 * .3 * .3 * std::pow(g.physical.side[size_t(cell)], 2) / 12;
        }
        if (profile == Profile::Jump)
        {
            rho = 1;
            pressure = .01;
            velocity = Point{x[0] < .3 ? -10. : 10., 0, 0};
        }
        if (profile == Profile::Rest)
        {
            rho = pressure = 1;
            velocity.setZero();
        }
        Eigen::VectorXd value(acm ? 4 : 5);
        if (acm)
        {
            value.head<3>() = velocity;
            value[3] = pressure;
        }
        else
        {
            value[0] = rho;
            value.segment<3>(1) = rho * velocity;
            value[4] = pressure / .4 + .5 * rho * velocity.squaredNorm() + variance;
        }
        return value;
    }

    C::DomainSettings P1Settings(const Geometry &g, bool acm, Mode mode)
    {
        auto settings = Settings(g, acm);
        settings.numerics.reconstruction = "gradient";
        settings.numerics.gradient = mode.gradient;
        settings.numerics.p1Limiter = mode.limiter;
        settings.numerics.characteristicLimiter = mode.characteristics;
        settings.numerics.gradientCharacteristics = mode.compact ? C::GradientCharacteristics::MatrixFree : C::GradientCharacteristics::Dense;
        settings.numerics.characteristicFallbackCheck = mode.characteristics;
        settings.numerics.characteristicDiagnostics = mode.characteristics && !mode.compact;
        settings.numerics.positivity = mode.positivity;
        settings.numerics.positivityBetaCutoff = 0;
        settings.numerics.faceFallback = false;
        // ACM differentiates its velocity/pressure variables directly; the
        // legacy primitive conversion is a perfect-gas flow5-only facility.
        settings.numerics.viscousGradient = mode.polynomialViscosity || (acm && mode.viscous) ? "polynomial" : "primitive";
        if (mode.viscous)
        {
            settings.equation.transport = acm ? "Newtonian" : "NewtonianFourier";
            settings.equation.viscosity = .02;
            settings.equation.prandtl = .72;
        }
        if (mode.noSlip)
            for (auto &[zone, boundary] : settings.boundaries)
                if (zone == std::to_string(WallZone))
                {
                    boundary.kind = "noSlipWall";
                    boundary.thermal = "isothermal";
                    boundary.temperature = 1.15;
                }
        return settings;
    }

    Record Run(const C::PreparedDomainGeometry &source, const Geometry &g, C::DomainSettings settings,
               bool acm, int backend, Profile profile, bool meanGradients, bool derivedCache)
    {
        const bool device = backend == 2 && TestDevice() != R::Device::Host();
        INFO("P1 backend=", backend, ", CUDA=", device, ", ACM=", acm,
             ", gradient=", settings.numerics.gradient, ", limiter=", settings.numerics.p1Limiter,
             ", viscous=", settings.equation.transport, ", profile=", int(profile));
        settings.execution.device = device ? "cuda" : "cpu";
        settings.execution.deviceOrdinal = device ? TestDevice().ordinal : 0;
        settings.execution.hostThreads = backend == 1 ? 1 : 0;
        settings.execution.overlap = backend != 1;
        settings.execution.layout = device ? "aos" : backend == 1 ? "soa"
                                                 : backend == 2   ? "aosoa32"
                                                                  : "aos";
        settings.numerics.cfv.cacheDiffBase = backend != 1;
        C::DomainExecutionContext execution(settings.execution);
        auto &engine = execution.Engine();
        const auto &lane = execution.ComputeStream();
        C::FiniteVolume plan(source, settings, C::EquationSystem::Resolve(settings.equation));
        if (device)
            plan = plan.Placed(TestDevice(), lane.Context());
        const I owned = plan.Metrics().NumCell(), local = plan.Metrics().NumCellProc(), width = acm ? 4 : 5;
        REQUIRE(owned == g.physical.owned);
        REQUIRE(I(g.active.size()) >= owned);
        auto state = Field(plan, backend), output = C::EquationDofOperations::NewVector(state);
        auto reconstruction = plan.BuildReconstructionState(state);
        auto workspace = plan.BuildWorkspace(state);
        const auto storage = plan.InspectReconstructionStorage(*reconstruction);
        CHECK_FALSE(storage.polynomialPlan);
        CHECK(storage.coefficientFields == 0);
        CHECK(storage.coefficientTransferBindings == 0);
        CHECK(storage.coefficientOwnedBytes == 0);
        CHECK(storage.coefficientGhostBytes == 0);
        std::optional<C::MeanGradients> gradients;
        C::AuxiliaryRequest request;
        request.meanThermodynamics = true;
        if (derivedCache)
            request.derived = {C::DerivedQuantity::Temperature, C::DerivedQuantity::MolecularViscosity};
        auto auxiliary = plan.BuildAuxiliaryValues(request);
        if (meanGradients)
            gradients.emplace(plan.BuildMeanGradients(state));
        Record result;
        for (int pass = 0; pass < 2; ++pass)
        {
            Matrix values(owned, width);
            for (I row = 0; row < owned; ++row)
                if (g.active[size_t(row)])
                    values.row(row) = Sample(g, row, acm, profile, pass).transpose();
                else
                    values.row(row).setConstant(Poison);
            Upload(state.CoupledField().Owned(), values, lane.Context());
            Upload(state.CoupledField().Ghost(), Matrix::Constant(local - owned, width, Poison), lane.Context());
            Upload(output.CoupledField().Owned(), Matrix::Constant(owned, width, Sentinel), lane.Context());
            if (meanGradients)
            {
                REQUIRE(gradients->fields.size() == 1);
                auto &field = gradients->fields.front();
                Upload(field.Owned(), Matrix::Constant(owned, width * g.physical.dim, Poison), lane.Context());
                Upload(field.Ghost(), Matrix::Constant(local - owned, width * g.physical.dim, Poison), lane.Context());
                plan.PrepareAuxValues(state, auxiliary, *gradients, engine, lane);
                result.gradient.push_back(Read(field.Owned()));
            }
            plan.Execute(state, *reconstruction, *workspace, execution,
                         C::FiniteVolumeEvaluation::Spatial(output, 0, std::ref(auxiliary)));
            engine.Synchronize();
            result.residual.push_back(Read(output.CoupledField().Owned()));
            if (!device && backend == 0 && pass == 0)
            {
                // Replay only the public prepared face operator. The ordinary
                // Execute above owns all mean/gradient/boundary preparation;
                // this also exercises the immediate ACM/generic leaf without
                // reproducing its orchestration in the test.
                Upload(output.CoupledField().Owned(), Matrix::Constant(owned, width, Sentinel), lane.Context());
                plan.EvaluateFlux(state, output, *reconstruction, *workspace,
                                  DNDS::CFV::ReconstructionRegion::All, 0, {},
                                  DNDS::OptionalRef<const C::AuxiliaryValues>(auxiliary));
                Check(Read(output.CoupledField().Owned()), result.residual.back(), 3e-10);
            }
            result.positivity.push_back(plan.PositivityReconstructionStats(*workspace));
            result.characteristicFallbacks.push_back(plan.LastCharacteristicFallbacks(*workspace));
            for (I row = 0; row < owned; ++row)
                for (I component = 0; component < width; ++component)
                {
                    CHECK(std::isfinite(result.residual.back()(row, component)));
                    if (!g.active[size_t(row)])
                        CHECK(result.residual.back()(row, component) == 0);
                }
            if (meanGradients)
                for (I row = 0; row < owned; ++row)
                    for (I column = 0; column < width * g.physical.dim; ++column)
                    {
                        CHECK(std::isfinite(result.gradient.back()(row, column)));
                        if (!g.active[size_t(row)])
                            CHECK(result.gradient.back()(row, column) == 0);
                    }
        }
        return result;
    }

    Geometry StoredGeometry(const C::FiniteVolume &plan, const Geometry &tree)
    {
        Geometry result;
        result.physical.dim = tree.physical.dim;
        result.physical.owned = plan.Metrics().NumCell();
        result.physical.axes = tree.physical.axes;
        result.physical.centers = Centers(plan);
        // Centers includes ghosts, whereas this paired input/mapping describes
        // owned rows. The public execution entry supplies the ghost values.
        result.physical.centers.resize(size_t(result.physical.owned));
        result.active.assign(size_t(result.physical.owned), 1);
        for (const auto &center : result.physical.centers)
        {
            const auto found = std::find_if(tree.physical.centers.begin(), tree.physical.centers.begin() + tree.physical.owned,
                                            [&](const Point &candidate)
                                            { return (candidate - center).norm() < 2e-12; });
            REQUIRE(found != tree.physical.centers.begin() + tree.physical.owned);
            const auto row = size_t(found - tree.physical.centers.begin());
            REQUIRE(tree.active[row]);
            result.physical.side.push_back(tree.physical.side[row]);
        }
        return result;
    }
    void Compare(const Record &a, const Record &b, double tolerance)
    {
        REQUIRE(a.residual.size() == b.residual.size());
        REQUIRE(a.gradient.size() == b.gradient.size());
        for (size_t pass = 0; pass < a.residual.size(); ++pass)
        {
            Check(a.residual[pass], b.residual[pass], tolerance);
            CHECK(a.positivity[pass].first == b.positivity[pass].first);
            CHECK(a.positivity[pass].second == doctest::Approx(b.positivity[pass].second).epsilon(tolerance).scale(1));
            CHECK(a.characteristicFallbacks[pass] == b.characteristicFallbacks[pass]);
        }
        for (size_t pass = 0; pass < a.gradient.size(); ++pass)
            Check(a.gradient[pass], b.gradient[pass], tolerance);
    }
    void CompareActive(const Record &tree, const Record &stored, const Geometry &treeGeometry,
                       const Geometry &storedGeometry, double tolerance)
    {
        Record selected = tree;
        const auto filter = [&](const Matrix &input)
        {
            Matrix output(storedGeometry.physical.owned, input.cols());
            for (I row = 0; row < output.rows(); ++row)
            {
                const auto &center = storedGeometry.physical.centers[size_t(row)];
                const auto found = std::find_if(treeGeometry.physical.centers.begin(), treeGeometry.physical.centers.begin() + treeGeometry.physical.owned,
                                                [&](const Point &candidate)
                                                { return (candidate - center).norm() < 2e-12; });
                REQUIRE(found != treeGeometry.physical.centers.begin() + treeGeometry.physical.owned);
                output.row(row) = input.row(I(found - treeGeometry.physical.centers.begin()));
            }
            return output;
        };
        for (auto &matrix : selected.residual)
            matrix = filter(matrix);
        for (auto &matrix : selected.gradient)
            matrix = filter(matrix);
        Compare(selected, stored, tolerance);
    }

    void CheckAffineGradients(const Record &result, const Geometry &g, bool acm, bool requireTransition)
    {
        I tested = 0, transition = 0;
        for (I row = 0; row < g.physical.owned; ++row)
        {
            const auto &faces = g.physical.cells[size_t(row)];
            if (!g.active[size_t(row)] || std::any_of(faces.begin(), faces.end(), [](const auto &face)
                                                      { return face.other == DNDS::UnInitIndex; }))
                continue;
            ++tested;
            for (const auto &face : faces)
                transition += g.physical.side[size_t(row)] != g.physical.side[size_t(face.other)];
            for (int pass = 0; pass < 2; ++pass)
            {
                const auto expected = AffineDerivative(g.physical.dim, acm, pass);
                for (I component = 0; component < expected.rows(); ++component)
                    for (int axis = 0; axis < g.physical.dim; ++axis)
                        CHECK(result.gradient[size_t(pass)](row, component * g.physical.dim + axis) ==
                              doctest::Approx(expected(component, axis)).epsilon(3e-10).scale(1));
            }
        }
        CHECK(Global(tested) > 0);
        if (requireTransition)
            CHECK(Global(transition) > 0);
    }
    namespace
    {
        bool TwoLayersInside(const Geometry &g, I cell)
        {
            Point origin = Point::Constant(-.6);
            if (g.physical.dim == 2)
                origin[2] = 0;
            const Point coordinate = g.physical.axes.transpose() * (g.physical.centers[size_t(cell)] - origin);
            const double margin = 2 * g.physical.side[size_t(cell)];
            for (int axis = 0; axis < g.physical.dim; ++axis)
                if (!(coordinate[axis] > margin && coordinate[axis] < 1.8 - margin))
                    return false;
            return true;
        }
    }
    void CheckAffineResidual(const Record &result, const Geometry &g, bool acm)
    {
        I tested = 0;
        for (I row = 0; row < g.physical.owned; ++row)
            if (g.active[size_t(row)] && TwoLayersInside(g, row))
            {
                ++tested;
                for (int pass = 0; pass < 2; ++pass)
                {
                    Eigen::VectorXd expected = Eigen::VectorXd::Zero(acm ? 4 : 5);
                    for (const auto &face : g.physical.cells[size_t(row)])
                    {
                        const Eigen::VectorXd atFace = Sample(g, row, acm, Profile::Affine, pass) +
                                                       AffineDerivative(g.physical.dim, acm, pass) * (face.center - g.physical.centers[size_t(row)]).head(g.physical.dim);
                        // Direct P1 promises a center-point face operator. This
                        // independently evaluates the physical flux at that
                        // point, without production reconstruction/metrics.
                        expected -= face.area * Flux(atFace, atFace, face.normal, acm);
                    }
                    for (I component = 0; component < expected.size(); ++component)
                        CHECK(result.residual[size_t(pass)](row, component) == doctest::Approx(expected[component]).epsilon(5e-10).scale(1));
                }
            }
        CHECK(Global(tested) == (g.physical.dim == 2 ? 16 : 64));
    }
    void CheckCouette(const Record &viscous, const Record &inviscid, const Geometry &g, bool acm)
    {
        I tested = 0;
        for (I row = 0; row < g.physical.owned; ++row)
            if (g.active[size_t(row)] && TwoLayersInside(g, row))
            {
                ++tested;
                for (int pass = 0; pass < 2; ++pass)
                    for (I component = 0; component < (acm ? 4 : 5); ++component)
                    {
                        const double expected = !acm && component == 4 ? .02 * .3 * .3 : 0;
                        const double actual = (viscous.residual[size_t(pass)](row, component) - inviscid.residual[size_t(pass)](row, component)) / Volume(g, row);
                        CHECK(actual == doctest::Approx(expected).epsilon(2e-8).scale(1));
                    }
            }
        CHECK(Global(tested) == (g.physical.dim == 2 ? 16 : 64));
    }
}
