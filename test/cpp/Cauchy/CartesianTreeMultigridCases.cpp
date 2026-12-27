#include "CartesianTreeModalFixture.hpp"
#include "Cauchy/Multigrid/PolynomialMultigrid.hpp"
#include "Cauchy/Multigrid/PolynomialMultigridOperations.hpp"

namespace
{
    namespace T = CartesianTreeModalTest;
    namespace A = DNDS::Algebra;
    using T::I;
    using T::Matrix;

    void SameValues(const Matrix &a, const Matrix &b, double tolerance = 3e-8)
    {
        REQUIRE(a.rows() == b.rows());
        REQUIRE(a.cols() == b.cols());
        for (I row = 0; row < a.rows(); ++row)
            for (I col = 0; col < a.cols(); ++col)
                if (tolerance == 0)
                    CHECK(std::memcmp(&a(row, col), &b(row, col), sizeof(double)) == 0);
                else if (std::isnan(b(row, col)))
                    CHECK(std::isnan(a(row, col)));
                else
                    CHECK(a(row, col) == doctest::Approx(b(row, col)).epsilon(tolerance).scale(1));
    }
    Matrix WithoutHoles(const Matrix &input, const T::Geometry &g)
    {
        Matrix result = input;
        for (I row = 0; row < result.rows(); ++row)
            if (!g.active[size_t(row)])
                result.row(row).setZero();
        return result;
    }

    template <int dim>
    void Algebra()
    {
        for (int scenario = 0; scenario < 3; ++scenario)
        {
            T::Fixture<dim> fixture(scenario == 0, scenario == 2 ? T::Solid::All : scenario == 0 ? T::Solid::Low
                                                                                                 : T::Solid::None,
                                    dim - 1, scenario == 0, false, scenario ? 0 : 2,
                                    scenario == 0 ? T::D::SfcOrdering::Hilbert : T::D::SfcOrdering::Morton);
            const auto g = T::CompactGeometry(fixture.geometry);
            const auto settings = T::Settings(g, false, T::Mode{});
            const T::C::FiniteVolume host(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), settings,
                                          T::C::EquationSystem::Resolve(settings.equation));
            T::Backends(host, [&](const auto &plan, auto &engine, const auto &lane, int backend)
                        {
                auto x = T::Field(plan, backend), y = T::C::EquationDofOperations::NewVector(x), out = T::C::EquationDofOperations::NewVector(x);
                const auto xv = T::Values(g, 5, .13), yv = T::Values(g, 5, -.07);
                const auto upload = [&](auto &field, const Matrix &values)
                {
                    T::Upload(field.CoupledField().Owned(), values, lane.Context());
                    T::Upload(field.CoupledField().Ghost(), Matrix::Constant(plan.Metrics().Cells().NumGhost(), 5, T::Poison), lane.Context());
                };
                upload(x, xv);
                upload(y, yv);
                T::C::PolynomialMultigridOperations operations(lane, plan.Metrics());
                for (const std::vector<I> &selected : {std::vector<I>{}, std::vector<I>{4, 0}})
                {
                    const auto included = [&](I col) { return selected.empty() || std::find(selected.begin(), selected.end(), col) != selected.end(); };
                    upload(out, Matrix::Constant(g.physical.owned, 5, T::Sentinel));
                    operations.LinearCombination(out, .7, x, -.3, y);
                    engine.Synchronize();
                    SameValues(T::Read(out.CoupledField().Owned()), WithoutHoles(.7 * xv - .3 * yv, g), 2e-13);
                    upload(out, xv);
                    operations.ProjectCorrection(out, selected);
                    engine.Synchronize();
                    Matrix expected = WithoutHoles(xv, g);
                    for (I col = 0; col < 5; ++col)
                        if (!included(col)) expected.col(col).setZero();
                    SameValues(T::Read(out.CoupledField().Owned()), expected, 2e-13);
                    upload(out, xv);
                    operations.AddSelected(out, y, selected);
                    engine.Synchronize();
                    expected = xv;
                    for (I row = 0; row < g.physical.owned; ++row)
                        if (g.active[size_t(row)])
                            for (I col = 0; col < 5; ++col)
                                if (included(col)) expected(row, col) += yv(row, col);
                    SameValues(T::Read(out.CoupledField().Owned()), expected, 2e-13);
                    T::CheckHoleCopy(g, out.CoupledField().Owned(), xv);
                    CHECK_NOTHROW(operations.CheckFrozen(out, x, selected));
                    if (!selected.empty())
                    {
                        Matrix changed = expected;
                        for (I row = 0; row < g.physical.owned; ++row)
                            if (!g.active[size_t(row)]) changed.row(row).setConstant(17);
                        upload(out, changed);
                        CHECK_NOTHROW(operations.CheckFrozen(out, x, selected));
                        if (T::ActiveCount(g))
                        {
                            for (I row = 0; row < g.physical.owned; ++row)
                                if (g.active[size_t(row)]) { changed(row, 1) += 1; break; }
                            upload(out, changed);
                            CHECK_THROWS(operations.CheckFrozen(out, x, selected));
                            upload(out, expected);
                            CHECK_NOTHROW(operations.CheckFrozen(out, x, selected));
                        }
                    }
                }
                upload(out, xv);
                operations.Axpy(out, .2, y);
                engine.Synchronize();
                Matrix expected = xv;
                for (I row = 0; row < g.physical.owned; ++row)
                    if (g.active[size_t(row)]) expected.row(row) += .2 * yv.row(row);
                SameValues(T::Read(out.CoupledField().Owned()), expected, 2e-13);
                operations.Copy(out, x);
                engine.Synchronize();
                SameValues(T::Read(out.CoupledField().Owned()), xv, 0);
                T::CheckHoleCopy(g, out.CoupledField().Owned(), xv);

                // Equal extents do not authorize identity transfer. Only a
                // checked level with the exact order and solid publication may
                // register its independent DoF numbering handle.
                const auto lowerSettings = T::C::PolynomialMultigrid::CoarseSettings(settings, 0);
                T::C::FiniteVolume lower(host.PreparedGeometry(), lowerSettings, host.Equation());
                if (lane.Context().device != T::R::Device::Host()) lower = lower.Placed(lane.Context().device, lane.Context());
                auto coarse = T::Field(lower, backend);
                T::Upload(coarse.CoupledField().Owned(), Matrix::Constant(g.physical.owned, 5, T::Sentinel), lane.Context());
                CHECK_THROWS(operations.CopyIdentityRows(x, coarse));
                CHECK_NOTHROW(operations.BindLevel(lower.Metrics()));
                operations.CopyIdentityRows(x, coarse);
                engine.Synchronize();
                SameValues(T::Read(coarse.CoupledField().Owned()), xv, 0);
                operations.CopyActiveIdentityRows(x, coarse);
                engine.Synchronize();
                SameValues(T::Read(coarse.CoupledField().Owned()), WithoutHoles(xv, g), 0);
                // Registration never relaxes ordinary same-space arithmetic.
                CHECK_THROWS(operations.LinearCombination(out, 1, x, 1, coarse));
                auto otherMask = T::Fixture<dim>::BuildMask(fixture.space, T::Solid::None, 0);
                T::C::FiniteVolume foreign(T::C::PreparedDomainGeometry(fixture.space, otherMask),
                                           T::Settings(T::Fixture<dim>::BuildGeometry(fixture.space, T::Solid::None, 0), false, T::Mode{}), host.Equation());
                if (lane.Context().device != T::R::Device::Host()) foreign = foreign.Placed(lane.Context().device, lane.Context());
                CHECK_THROWS(operations.BindLevel(foreign.Metrics()));
                if (scenario == 0 && backend == 0)
                {
                    T::Fixture<dim> reordered(true, T::Solid::Low, dim - 1, true, false, 2, T::D::SfcOrdering::Morton);
                    const T::C::FiniteVolume differentOrder(T::C::PreparedDomainGeometry(reordered.space, reordered.mask),
                                                           T::Settings(reordered.geometry, false, T::Mode{}), host.Equation());
                    CHECK_FALSE(differentOrder.Metrics().Cells().SameOrder(plan.Metrics().Cells()));
                    CHECK_THROWS(operations.BindLevel(differentOrder.Metrics()));
                }
                CHECK_NOTHROW(operations.Copy(out, x));
                engine.Synchronize(); });
        }
    }

    T::C::DomainSettings CycleSettings(const T::Geometry &g, bool acm, bool selected, bool pool)
    {
        T::Mode mode;
        mode.degree = 3;
        mode.sweeps = 2;
        auto settings = T::Settings(g, acm, mode);
        settings.implicit.diagonal = "block";
        settings.implicit.linear.method = "jacobi";
        settings.implicit.linear.iterations = 2;
        settings.implicit.pseudoCFL = settings.implicit.maxPseudoCFL = 2;
        settings.implicit.relaxation = .7;
        settings.implicit.positivity.rhsFPPMode = "none";
        settings.implicit.multigrid.levels = 2;
        settings.implicit.multigrid.cycles = 1;
        settings.implicit.multigrid.preSmooth = settings.implicit.multigrid.postSmooth = settings.implicit.multigrid.coarseSmooth = 1;
        settings.implicit.multigrid.coarseGradientBarth = false;
        settings.implicit.multigrid.coarseGradientPositivity = false;
        settings.implicit.multigrid.scratchPool = pool;
        settings.implicit.multigrid.updateComponents = selected ? std::vector<I>{0, acm ? 3 : 4} : std::vector<I>{};
        settings.implicit.relativeTolerance = 1e-14;
        settings.implicit.absoluteTolerance = 1e-14;
        settings.implicit.minIterations = 1;
        settings.implicit.residualComponents = {};
        if (acm)
        {
            settings.equation.acmPressureMean = .7;
            for (auto &[zone, boundary] : settings.boundaries)
                boundary.kind = "slipWall";
        }
        return settings;
    }

    struct CycleRecord
    {
        Matrix means, forcing, warm, finalized;
        std::vector<double> initialNorm;
        std::vector<I> corrections;
    };
    CycleRecord Cycle(const T::C::PreparedDomainGeometry &source, const T::Geometry &g,
                      T::C::DomainSettings settings, bool acm, int backend)
    {
        const bool cuda = backend == 2 && T::TestDevice() != T::R::Device::Host();
        settings.execution.device = cuda ? "cuda" : "cpu";
        settings.execution.deviceOrdinal = cuda ? T::TestDevice().ordinal : 0;
        settings.execution.hostThreads = backend == 1 ? 1 : 0;
        settings.execution.overlap = backend != 1;
        T::C::DomainExecutionContext execution(settings.execution);
        auto &engine = execution.Engine();
        const auto &lane = execution.ComputeStream();
        T::C::FiniteVolume plan(source, settings, T::C::EquationSystem::Resolve(settings.equation));
        if (cuda)
            plan = plan.Placed(T::TestDevice(), lane.Context());
        auto state = T::Field(plan, backend), forcing = T::C::EquationDofOperations::NewVector(state), value = T::C::EquationDofOperations::NewVector(state);
        const I width = state.ComponentNumber(), owned = g.physical.owned;
        Matrix means = T::Means(g, acm);
        T::Upload(state.CoupledField().Owned(), means, lane.Context());
        T::Upload(state.CoupledField().Ghost(), Matrix::Constant(plan.Metrics().Cells().NumGhost(), width, T::Poison), lane.Context());
        auto reconstruction = plan.BuildReconstructionState(state);
        auto workspace = plan.BuildWorkspace(state);
        const A::ComponentSelection selection(width, state.Schema().ResolveComponents(settings.implicit.ResolveResidualComponents(acm)));
        T::C::NonlinearSolver smoother(plan, state, reconstruction, workspace, execution, settings, selection);
        // The source is the finest equation at a known admissible state. This
        // is a controller fixed-point construction, not an exact PDE oracle.
        constexpr double mass = 40, scale = .2;
        smoother.EvaluateEquation(state, forcing, mass, scale, .1);
        engine.Synchronize();
        const Matrix sourceValues = T::Read(forcing.CoupledField().Owned());
        for (I row = 0; row < owned; ++row)
            for (I col = 0; col < width; ++col)
            {
                CHECK(std::isfinite(sourceValues(row, col)));
                if (!g.active[size_t(row)])
                    CHECK(sourceValues(row, col) == 0);
            }
        means = T::Read(state.CoupledField().Owned());
        const auto &chosen = settings.implicit.multigrid.updateComponents;
        for (I row = 0; row < owned; ++row)
            if (g.active[size_t(row)])
                for (I col = 0; col < width; ++col)
                    if (chosen.empty() || std::find(chosen.begin(), chosen.end(), col) != chosen.end())
                        means(row, col) += .002 * (1 + .13 * col) * std::cos(g.physical.centers[size_t(row)][0] + .3 * col);
        T::Upload(state.CoupledField().Owned(), means, lane.Context());
        auto guess = T::C::EquationDofOperations::NewVector(plan.ReconstructionGuess(*reconstruction));
        Matrix coefficients = T::PoisonHoles(g, Matrix::Zero(owned, guess.ComponentNumber()));
        T::Upload(guess.CoupledField().Owned(), coefficients, lane.Context());
        plan.RestoreReconstructionGuess(*reconstruction, guess, {}, lane);
        smoother.EvaluateEquation(state, value, mass, scale, .1);
        engine.Synchronize();
        const auto initialValue = T::Read(value.CoupledField().Owned());
        std::vector<double> expected(size_t(width), 0);
        for (I row = 0; row < owned; ++row)
            if (g.active[size_t(row)])
                for (I col = 0; col < width; ++col)
                    expected[size_t(col)] += T::Volume(g, row) * std::pow(sourceValues(row, col) - initialValue(row, col), 2);
        MPI_Allreduce(MPI_IN_PLACE, expected.data(), int(width), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        for (auto &entry : expected)
            entry = std::sqrt(entry);
        // Same starting warm polynomial for independent observation and Solve.
        plan.RestoreReconstructionGuess(*reconstruction, guess, {}, lane);
        T::C::PolynomialMultigrid hierarchy(plan, state, smoother, execution, settings);
        CHECK(hierarchy.CoarseLevelCount() == 2);
        const auto report = hierarchy.Solve(forcing, mass, scale, .1);
        engine.Synchronize();
        CHECK(report.multigridCycles == 1);
        CHECK(report.levelCorrections == std::vector<I>{2, 2, 1});
        T::CheckVector(report.initialResidual, expected);
        for (const auto norm : report.residual)
            CHECK(std::isfinite(norm));
        const auto stats = hierarchy.ScratchPoolStatistics();
        if (settings.implicit.multigrid.scratchPool)
        {
            CHECK(stats.first == 4 * (state.CoupledField().Owned().Storage().Bytes() + state.CoupledField().Ghost().Storage().Bytes()));
            CHECK(stats.second == 4);
        }
        else
            CHECK(stats.first == 0);
        const auto final = T::Read(state.CoupledField().Owned());
        T::CheckHoleCopy(g, state.CoupledField().Owned(), means);
        T::CheckHoleCopy(g, plan.ReconstructionGuess(*reconstruction).CoupledField().Owned(), coefficients);
        const auto publication = plan.AcquireFinalizedReconstruction(*reconstruction);
        T::CheckHoleCopy(g, publication.Values().CoupledField().Owned(), coefficients);
        for (I row = 0; row < owned; ++row)
            if (g.active[size_t(row)])
                for (I col = 0; col < width; ++col)
                {
                    CHECK(std::isfinite(final(row, col)));
                    if (!chosen.empty() && std::find(chosen.begin(), chosen.end(), col) == chosen.end())
                        CHECK(std::memcmp(&final(row, col), &means(row, col), sizeof(double)) == 0);
                }
        if (acm)
        {
            REQUIRE(bool(smoother.PressureGauge()));
            double integral[2]{};
            for (I row = 0; row < owned; ++row)
                if (g.active[size_t(row)])
                {
                    integral[0] += T::Volume(g, row) * final(row, 3);
                    integral[1] += T::Volume(g, row);
                }
            MPI_Allreduce(MPI_IN_PLACE, integral, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            CHECK(integral[0] / integral[1] == doctest::Approx(.7).epsilon(2e-11));
        }
        SameValues(T::Read(forcing.CoupledField().Owned()), sourceValues, 0);
        return {final, sourceValues, T::Read(plan.ReconstructionGuess(*reconstruction).CoupledField().Owned()),
                T::Read(publication.Values().CoupledField().Owned()), expected, report.levelCorrections};
    }

    template <int dim>
    void Cycles()
    {
        for (int scenario = 0; scenario < 3; ++scenario)
        {
            const bool acm = scenario == 1;
            T::Fixture<dim> fixture(scenario < 2, scenario == 1 ? T::Solid::None : scenario == 2 ? T::Solid::None
                                                                                                 : T::Solid::Low,
                                    0, scenario < 2, false, scenario == 2 ? 0 : 2,
                                    scenario == 1 ? T::D::SfcOrdering::Hilbert : T::D::SfcOrdering::Morton);
            const auto g = T::CompactGeometry(fixture.geometry);
            const T::C::PreparedDomainGeometry source(fixture.space, fixture.mask);
            for (bool selected : {false, true})
            {
                const auto settings = CycleSettings(g, acm, selected, false);
                const auto reference = Cycle(source, g, settings, acm, 0);
                for (int backend : {1, 2})
                {
                    auto pooled = settings;
                    pooled.implicit.multigrid.scratchPool = true;
                    const auto result = Cycle(source, g, pooled, acm, backend);
                    SameValues(result.means, reference.means);
                    SameValues(result.forcing, reference.forcing);
                    SameValues(result.warm, reference.warm);
                    SameValues(result.finalized, reference.finalized);
                    T::CheckVector(result.initialNorm, reference.initialNorm);
                }
            }
        }
    }

    template <int dim>
    void PairedCycles()
    {
        for (bool acm : {false, true})
        {
            T::Fixture<dim> fixture(false, acm ? T::Solid::None : T::Solid::Low, 0, false, false, 2, T::D::SfcOrdering::Hilbert);
            const auto mesh = T::ActiveBoxes(fixture);
            const auto settings = CycleSettings(fixture.geometry, acm, false, true);
            const T::C::FiniteVolume stored(mesh, settings, T::C::EquationSystem::Resolve(settings.equation));
            const auto other = CartesianTreeP1Test::StoredGeometry(stored, fixture.geometry);
            for (int backend : {0, 2})
            {
                const auto a = Cycle(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), T::CompactGeometry(fixture.geometry), settings, acm, backend);
                const auto b = Cycle(T::C::PreparedDomainGeometry(mesh), other, settings, acm, backend);
                I active = 0;
                for (I row = 0; row < fixture.geometry.physical.owned; ++row)
                    if (fixture.geometry.active[size_t(row)])
                    {
                        REQUIRE(active < other.physical.owned);
                        CHECK((fixture.geometry.physical.centers[size_t(row)] - other.physical.centers[size_t(active)]).norm() < 1e-12);
                        SameValues(a.means.middleRows(active, 1), b.means.middleRows(active, 1));
                        SameValues(a.forcing.middleRows(active, 1), b.forcing.middleRows(active, 1));
                        ++active;
                    }
                CHECK(active == other.physical.owned);
                T::CheckVector(a.initialNorm, b.initialNorm);
            }
        }
    }
}

TEST_CASE("Cartesian pMG public algebra separates activity from selected components and checked level identity")
{
    Algebra<2>();
    Algebra<3>();
}
TEST_CASE("Cartesian P3 P1 P0 FAS cycles retain poisoned holes and active-only norms across CPU CUDA and scratch pools")
{
    Cycles<2>();
    Cycles<3>();
}
TEST_CASE("Cartesian polynomial multigrid pairs real unstructured single-domain gas and ACM controllers")
{
    PairedCycles<2>();
    PairedCycles<3>();
}
