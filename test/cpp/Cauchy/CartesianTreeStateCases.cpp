#include "CartesianTreeCellFixture.hpp"

namespace
{
    namespace T = CartesianTreeCellTest;
    template <int dim>
    void StateConsumers()
    {
        for (int scenario = 0; scenario < 3; ++scenario)
        {
            T::Fixture<dim> fixture(scenario == 0, scenario == 2 ? T::Solid::All : scenario == 0 ? T::Solid::Low
                                                                                                 : T::Solid::None,
                                    dim - 1, false, false, scenario == 0 ? 2 : 0);
            const auto g = T::CompactGeometry(fixture.geometry);
            if (!scenario)
                T::CheckTwoActiveSizes(fixture);
            for (bool acm : {false, true})
            {
                INFO("state dimension=", dim, ", scenario=", scenario, ", ACM=", acm);
                const auto settings = T::Settings(g, acm);
                const T::C::FiniteVolume host(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), settings,
                                              T::C::EquationSystem::Resolve(settings.equation));
                // Check the published numbering against the independently
                // classified material leaves, including excluded holes.
                const auto &numbering = host.PreparedGeometry().CartesianNumbering();
                T::I expectedCell = 0;
                for (T::I leaf = 0; leaf < T::I(fixture.geometry.active.size()); ++leaf)
                {
                    const auto cell = numbering.LeafToCell(leaf);
                    if (fixture.geometry.active[size_t(leaf)])
                    {
                        REQUIRE(cell == expectedCell);
                        CHECK(numbering.CellToLeaf(cell) == leaf);
                        ++expectedCell;
                    }
                    else
                        CHECK(cell == DNDS::UnInitIndex);
                }
                CHECK(expectedCell == host.Metrics().NumCellProc());
                {
                    const auto read = host.Metrics().AcquireRead();
                    read.VisitCells([&](const auto &cells)
                                    {
                        cells.ValidateDevice(T::R::Device::Host());
                        CHECK(cells.NumCell() == g.physical.owned);
                        CHECK(cells.NumCellProc() == T::I(g.active.size()));
                        for (T::I cell = 0; cell < cells.NumCellProc(); ++cell)
                        {
                            CHECK(cells.IsActive(cell) == bool(g.active[size_t(cell)]));
                            CHECK(cells.GetCellVol(cell) == doctest::Approx(T::Volume(g, cell)).epsilon(2e-13));
                        } });
                }
                T::Backends(host, [&](const auto &plan, auto &engine, const auto &lane, int layout)
                            {
                    auto state = T::Field(plan, layout), residual = T::C::EquationDofOperations::NewVector(state);
                    const auto values = T::Means(g, acm), rhs = T::Values(g, state.ComponentNumber(), .013);
                    T::Upload(state.CoupledField().Owned(), values, lane.Context());
                    T::Upload(residual.CoupledField().Owned(), rhs, lane.Context());
                    T::C::MeanStateCheck predicate(plan.Metrics(), plan.PrepareAdmissibility(), lane.Context());
                    CHECK(bool(predicate.Evaluate({engine, lane}, state)));
                    CHECK(plan.Admissible(state));
                    // An invalid active row is still rejected; holes are not a
                    // license to omit the complete-equation predicate.
                    auto invalid = values;
                    for (T::I cell = 0; cell < invalid.rows(); ++cell)
                        if (g.active[size_t(cell)]) { invalid(cell, 0) = acm ? T::Poison : -1; break; }
                    T::Upload(state.CoupledField().Owned(), invalid, lane.Context());
                    CHECK(bool(predicate.Evaluate({engine, lane}, state)) == (T::ActiveCount(g) == 0));
                    CHECK(plan.Admissible(state) == (T::Global(T::ActiveCount(g)) == 0));
                    T::Upload(state.CoupledField().Owned(), values, lane.Context());
                    CHECK(bool(predicate.Evaluate({engine, lane}, state)));

                    T::C::StateDiagnostics diagnostics(plan.Metrics(), plan.Equation(), lane.Context());
                    std::vector<double> expected(14, 0);
                    expected[2] = expected[3] = expected[13] = std::numeric_limits<double>::max();
                    if (acm) expected[13] = T::Poison;
                    for (T::I cell = 0; cell < values.rows(); ++cell)
                        if (g.active[size_t(cell)])
                        {
                            const double volume = T::Volume(g, cell);
                            const double density = acm ? 1 : values(cell, 0);
                            const double pressure = acm ? values(cell, 3) : .4 * (values(cell, 4) - .5 * values.row(cell).segment(1, 3).squaredNorm() / density);
                            expected[0] += volume * density;
                            expected[1] += volume * (acm ? .5 * values.row(cell).head(3).squaredNorm() : values(cell, 4));
                            expected[2] = std::min(expected[2], density);
                            expected[3] = std::min(expected[3], pressure);
                            expected[4] += rhs.row(cell).squaredNorm() / volume;
                            if (acm) { expected[10] += rhs(cell, 3) * rhs(cell, 3) / volume; expected[11] += volume * pressure; }
                            else expected[13] = std::min(expected[13], pressure / (density * plan.Equation().Gas().gasConstant));
                        }
                    for (int repeat = 0; repeat < 2; ++repeat)
                    {
                        const auto actual = diagnostics.Evaluate(engine, lane, state, residual);
                        T::CheckVector({actual.begin(), actual.end()}, expected);
                    }
                    std::vector<double> lower(size_t(values.cols()), std::numeric_limits<double>::infinity());
                    std::vector<double> upper(size_t(values.cols()), -std::numeric_limits<double>::infinity());
                    for (T::I cell = 0; cell < values.rows(); ++cell)
                        if (g.active[size_t(cell)])
                            for (T::I col = 0; col < values.cols(); ++col)
                            {
                                lower[size_t(col)] = std::min(lower[size_t(col)], values(cell, col));
                                upper[size_t(col)] = std::max(upper[size_t(col)], values(cell, col));
                            }
                    MPI_Allreduce(MPI_IN_PLACE, lower.data(), int(lower.size()), MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
                    MPI_Allreduce(MPI_IN_PLACE, upper.data(), int(upper.size()), MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                    std::vector<double> bounds;
                    for (size_t col = 0; col < lower.size(); ++col) { bounds.push_back(lower[col]); bounds.push_back(upper[col]); }
                    diagnostics.PrepareBounds();
                    T::CheckVector(diagnostics.MeasureBounds(engine, lane, state), bounds);

                    T::R::Array<double> spectral(T::R::RowLayout::Dense(values.rows(), 1), lane.Context().device);
                    auto sums = T::Values(g, 1, 2.1);
                    T::Upload(spectral, sums, lane.Context());
                    double dt = std::numeric_limits<double>::max();
                    for (T::I cell = 0; cell < values.rows(); ++cell)
                        if (g.active[size_t(cell)]) dt = std::min(dt, .71 * T::Volume(g, cell) / sums(cell, 0));
                    T::C::TimeStageOperators stages(plan.Metrics(), lane.Context());
                    CHECK(stages.MinimumStableStep({engine, lane}, spectral, .71) == doctest::Approx(dt).epsilon(3e-12)); });
            }
        }
    }

    template <int dim>
    void Initialization()
    {
        T::Fixture<dim> fixture(true, T::Solid::Low, dim - 1, true);
        const auto g = T::CompactGeometry(fixture.geometry);
        for (bool acm : {false, true})
        {
            auto settings = T::Settings(g, acm);
            settings.initialField.integrationOrder = 4;
            // Conservative polynomials have exact Cartesian moments under any
            // orthogonal root. This does not reuse production quadrature.
            settings.initialField.exprtkInitializers.push_back({{acm ? "inRegion := 1; UExprtk[0] := .2+x[0]*.03; UExprtk[1] := -.1+x[1]*.02; UExprtk[2] := .05; UExprtk[3] := 1+x[0]^2*.04; 0;" : "inRegion := 1; UExprtk[0] := 1+x[0]*.03; UExprtk[1] := .2+x[1]*.02; UExprtk[2] := -.1; UExprtk[3] := .05; UExprtk[4] := 3+x[0]^2*.04+x[1]^3*.01; 0;"},
                                                                acm ? "primUP" : "cons"});
            const T::C::FiniteVolume plan(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), settings,
                                          T::C::EquationSystem::Resolve(settings.equation));
            const T::I width = acm ? 4 : 5;
            const std::vector<double> baseline = acm ? std::vector<double>{.11, -.04, .02, 1.3} : std::vector<double>{1.1, .22, -.11, .055, 3.2};
            for (int layout = 0; layout < 3; ++layout)
            {
                auto state = T::Field(plan, layout);
                T::Upload(state.CoupledField().Owned(), T::Matrix::Constant(g.physical.owned, width, T::Poison), T::R::ExecutionContext::Host());
                plan.InitializeConservative(state, baseline);
                T::Matrix expected(g.physical.owned, width);
                for (T::I cell = 0; cell < expected.rows(); ++cell)
                    for (T::I col = 0; col < width; ++col)
                        expected(cell, col) = baseline[size_t(col)];
                T::Check(T::Read(state.CoupledField().Owned()), expected);
                plan.InitializeField(state);
                for (T::I cell = 0; cell < expected.rows(); ++cell)
                    if (g.active[size_t(cell)])
                    {
                        const auto &x = g.physical.centers[size_t(cell)];
                        const double variance = g.physical.side[size_t(cell)] * g.physical.side[size_t(cell)] / 12;
                        const double x2 = x[0] * x[0] + variance;
                        const double y3 = x[1] * x[1] * x[1] + 3 * x[1] * variance;
                        if (acm)
                            expected.row(cell) << .2 + .03 * x[0], -.1 + .02 * x[1], .05, 1 + .04 * x2;
                        else
                            expected.row(cell) << 1 + .03 * x[0], .2 + .02 * x[1], -.1, .05, 3 + .04 * x2 + .01 * y3;
                    }
                T::Check(T::Read(state.CoupledField().Owned()), expected);
                // A later override must not inspect poisoned solid backgrounds.
                T::Upload(state.CoupledField().Owned(), T::PoisonHoles(g, expected), T::R::ExecutionContext::Host());
                plan.InitializeField(state);
                T::CheckRows(g, state.CoupledField().Owned(), expected, T::Poison);
            }
        }
    }

    template <int dim>
    void Profiles()
    {
        T::Fixture<dim> fixture(true, T::Solid::Low, dim - 1, true);
        const auto g = T::CompactGeometry(fixture.geometry);
        const auto settings = T::Settings(g, false);
        const T::C::FiniteVolume host(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), settings,
                                      T::C::EquationSystem::Resolve(settings.equation));
        const T::C::FlowState primitive{1.12, .23, -.17, .08, 1.3};
        const auto conservative = [&](double x, double y, bool profile)
        {
            const double v = primitive[2] + (profile ? .13 * std::exp(-(x - 2) * (x - 2) - y * y) : 0);
            Eigen::Matrix<double, 1, 5> result;
            result << primitive[0], primitive[0] * primitive[1], primitive[0] * v, primitive[0] * primitive[3],
                primitive[4] / .4 + .5 * primitive[0] * (primitive[1] * primitive[1] + v * v + primitive[3] * primitive[3]);
            return result;
        };
        auto state = T::Field(host, 0);
        host.InitializeConstant(state, primitive);
        T::Matrix baseline(g.physical.owned, 5);
        for (T::I cell = 0; cell < baseline.rows(); ++cell)
            baseline.row(cell) = conservative(0, 0, false);
        T::Check(T::Read(state.CoupledField().Owned()), baseline);
        T::C::FlowProfileSettings profile;
        profile.kind = "cylinderWake";
        profile.perturbation = .13;
        T::Upload(state.CoupledField().Owned(), T::Matrix::Constant(baseline.rows(), 5, T::Poison), T::R::ExecutionContext::Host());
        host.Initialize(state, profile, primitive);
        // The public profile initializer uses order-six Gauss quadrature.
        // These tensor points and weights are specified independently, as is
        // the conservative cylinder-wake formula above.
        const double a = std::sqrt((3 + 2 * std::sqrt(6. / 5)) / 7), b = std::sqrt((3 - 2 * std::sqrt(6. / 5)) / 7);
        const double wa = (18 - std::sqrt(30.)) / 36, wb = (18 + std::sqrt(30.)) / 36;
        const double points[4]{-a, -b, b, a}, weights[4]{wa, wb, wb, wa};
        auto expected = baseline;
        for (T::I cell = 0; cell < expected.rows(); ++cell)
            if (g.active[size_t(cell)])
            {
                expected.row(cell).setZero();
                for (int ordinal = 0; ordinal < (1 << (2 * dim)); ++ordinal)
                {
                    int code = ordinal;
                    T::Point point = g.physical.centers[size_t(cell)];
                    double weight = 1;
                    for (int axis = 0; axis < dim; ++axis)
                    {
                        const int q = code % 4;
                        code /= 4;
                        point += .5 * g.physical.side[size_t(cell)] * points[q] * g.physical.axes.col(axis);
                        weight *= .5 * weights[q];
                    }
                    expected.row(cell) += weight * conservative(point[0], point[1], true);
                }
            }
        T::Check(T::Read(state.CoupledField().Owned()), expected, 3e-11);
        // Initialization is CPU ingress. Placed consumers validate the exact
        // seeded result without rerunning a separate device initialization.
        T::Backends(host, [&](const auto &plan, auto &engine, const auto &lane, int layout)
                    {
            auto placed = T::Field(plan, layout);
            T::Upload(placed.CoupledField().Owned(), T::PoisonHoles(g, expected), lane.Context());
            T::C::MeanStateCheck check(plan.Metrics(), plan.PrepareAdmissibility(), lane.Context());
            CHECK(bool(check.Evaluate({engine, lane}, placed)));
            auto constant = T::PoisonHoles(g, baseline);
            for (T::I cell = 0; cell < constant.rows(); ++cell)
                if (g.active[size_t(cell)])
                    for (int col = 0; col < 5; ++col) constant(cell, col) += .002 * (col + 1);
            T::Upload(placed.CoupledField().Owned(), constant, lane.Context());
            const auto errors = plan.Error(placed, {}, primitive, 0, lane);
            for (const auto &norm : errors)
                for (int col = 0; col < 5; ++col)
                    CHECK(norm[size_t(col)] == doctest::Approx(.002 * (col + 1)).epsilon(3e-11).scale(1)); });
    }
}

TEST_CASE("Cartesian cell consumers use active arithmetic volumes with neutral empty ranks")
{
    StateConsumers<2>();
    StateConsumers<3>();
}
TEST_CASE("Cartesian FV admission rejects a prescribed trajectory without sampling it")
{
    T::Fixture<2> fixture(true, T::Solid::Low, 1, true);
    auto settings = T::Settings(T::CompactGeometry(fixture.geometry), false);
    auto motion = std::make_shared<T::C::PrescribedTrajectory>();
    int calls = 0;
    motion->revision = 1;
    motion->sample = [&](double)
    {
        ++calls;
        return T::C::RigidKinematics{};
    };
    motion->travelUpper = [](double, double, double)
    { return 0.; };
    settings.motion.trajectory = motion;
    const auto equation = T::C::EquationSystem::Resolve(settings.equation);
    const T::C::PreparedDomainGeometry geometry(fixture.space, fixture.mask);
    CHECK_THROWS(T::C::FiniteVolume(geometry, settings, equation));
    CHECK(calls == 0);
}
TEST_CASE("Cartesian conservative initialization seeds holes and averages active spatial overrides")
{
    Initialization<2>();
    Initialization<3>();
}
TEST_CASE("Cartesian analytic profiles and error norms use active physical quadrature")
{
    Profiles<2>();
    Profiles<3>();
}
