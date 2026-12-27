#include "Cauchy/Implicit/ScalarPressureControl.hpp"
#include "Cauchy/Implicit/CartesianPseudoTimeScale.hpp"
#include "CartesianTreeCellFixture.hpp"

namespace
{
    namespace T = CartesianTreeCellTest;
    template <int dim>
    void Nonlinear()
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
                INFO("nonlinear dimension=", dim, ", scenario=", scenario, ", ACM=", acm);
                const auto settings = T::Settings(g, acm);
                const T::C::FiniteVolume host(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), settings,
                                              T::C::EquationSystem::Resolve(settings.equation));
                T::Backends(host, [&](const auto &plan, auto &engine, const auto &lane, int layout)
                            {
                    auto mean = T::Field(plan, layout);
                    auto rhs = T::C::EquationDofOperations::NewVector(mean), constant = T::C::EquationDofOperations::NewVector(mean);
                    auto output = T::C::EquationDofOperations::NewVector(mean), rate = T::C::EquationDofOperations::NewVector(mean);
                    auto increment = T::C::EquationDofOperations::NewVector(mean), candidate = T::C::EquationDofOperations::NewVector(mean);
                    const T::I width = mean.ComponentNumber(), rows = g.physical.owned;
                    const auto u = T::Means(g, acm), r = T::Values(g, width, .017), b = T::Values(g, width, -.011), d = T::Values(g, width, .0013);
                    T::Upload(mean.CoupledField().Owned(), u, lane.Context());
                    T::Upload(rhs.CoupledField().Owned(), r, lane.Context());
                    T::Upload(constant.CoupledField().Owned(), b, lane.Context());
                    T::Upload(increment.CoupledField().Owned(), d, lane.Context());
                    T::C::NonlinearOperators operators(plan.Metrics(), plan.PrepareAdmissibility(), lane.Context(), T::C::PreparePseudoTimeScale(plan,lane.Context()));
                    CHECK_NOTHROW(operators.ValidateMeans({engine, lane}, mean));
                    std::vector<double> scale(size_t(width + 1), 0);
                    for (T::I cell = 0; cell < rows; ++cell)
                        if (g.active[size_t(cell)])
                        {
                            const double v = T::Volume(g, cell);
                            for (T::I col = 0; col < width; ++col) scale[size_t(col)] += v * std::abs(u(cell, col));
                            scale[size_t(width)] += v;
                        }
                    T::CheckVector(operators.MeasureMeanState({engine, lane}, mean), scale);
                    std::vector<uint8_t> selection(size_t(width), 1);
                    selection[1] = 0;
                    for (int norm : {1, 2})
                    {
                        T::Matrix expected = T::Matrix::Zero(rows, width);
                        std::vector<double> sums(size_t(width + 1 + acm), 0);
                        for (T::I cell = 0; cell < rows; ++cell)
                            if (g.active[size_t(cell)])
                            {
                                const double v = T::Volume(g, cell);
                                for (T::I col = 0; col < width; ++col)
                                {
                                    const double defect = .73 * r(cell, col) + v * (b(cell, col) - (acm && col == 3 ? 0 : .31 * u(cell, col)));
                                    expected(cell, col) = selection[size_t(col)] ? defect : 0;
                                    // Component selection controls published equations;
                                    // the documented diagnostic measures the full defect.
                                    sums[size_t(col)] += norm == 1 ? std::abs(defect) : defect * defect / v;
                                }
                                sums[size_t(width)] += v;
                                if (acm) sums[size_t(width + 1)] += r(cell, 3) * r(cell, 3) / v;
                            }
                        T::Upload(output.CoupledField().Owned(), T::Matrix::Constant(rows, width, T::Sentinel), lane.Context());
                        T::CheckVector(operators.AssembleDefect({engine, lane}, mean, rhs, constant, output, .31, .73,
                                                               {selection.data(), width}, norm, true), sums);
                        T::CheckRows(g, output.CoupledField().Owned(), expected);
                        std::fill(sums.begin(), sums.end(), 0);
                        for (T::I cell = 0; cell < rows; ++cell)
                            if (g.active[size_t(cell)])
                            {
                                const double v = T::Volume(g, cell);
                                for (T::I col = 0; col < width; ++col)
                                {
                                    const double value = r(cell, col) - b(cell, col);
                                    sums[size_t(col)] += v * (norm == 1 ? std::abs(value) : value * value);
                                }
                                sums[size_t(width)] += v;
                                if (acm) sums[size_t(width + 1)] += v * r(cell, 3) * r(cell, 3);
                            }
                        T::CheckVector(operators.MeasureRateNorm({engine, lane}, rhs, norm, std::cref(constant),
                                                               acm ? DNDS::OptionalRef<const T::C::EquationDofs>(rhs) : DNDS::OptionalRef<const T::C::EquationDofs>{}), sums);
                    }
                    T::Matrix expectedRate = T::Matrix::Zero(rows, width), expectedEquation = expectedRate;
                    for (T::I cell = 0; cell < rows; ++cell)
                        if (g.active[size_t(cell)])
                            for (T::I col = 0; col < width; ++col)
                            {
                                expectedRate(cell, col) = r(cell, col) / T::Volume(g, cell);
                                expectedEquation(cell, col) = (acm && col == 3 ? 0 : .31 * u(cell, col)) - .73 * expectedRate(cell, col);
                            }
                    operators.SubmitEquation({engine, lane}, mean, rhs, output, std::ref(rate), .31, .73);
                    engine.Synchronize();
                    T::CheckRows(g, output.CoupledField().Owned(), expectedEquation);
                    T::CheckRows(g, rate.CoupledField().Owned(), expectedRate);
                    operators.SubmitScaleRate({engine, lane}, rhs, output, false);
                    operators.SubmitScaleRate({engine, lane}, output, rate, true);
                    engine.Synchronize();
                    T::CheckRows(g, output.CoupledField().Owned(), expectedRate);
                    T::CheckRows(g, rate.CoupledField().Owned(), r);

                    // A new candidate copies the reference hole bytes, without
                    // evaluating a physical state or increment in those rows.
                    T::Upload(candidate.CoupledField().Owned(), T::Matrix::Constant(rows, width, T::Sentinel), lane.Context());
                    const auto corrected = operators.ApplyCorrection({engine, lane}, mean, increment, candidate,
                                                                      {selection.data(), width}, {.7, .9, 2, false});
                    engine.Synchronize();
                    T::Matrix expectedCandidate = u;
                    for (T::I cell = 0; cell < rows; ++cell)
                        if (g.active[size_t(cell)])
                            for (T::I col = 0; col < width; ++col)
                                if (selection[size_t(col)]) expectedCandidate(cell, col) += .7 * d(cell, col);
                    T::CheckRows(g, candidate.CoupledField().Owned(), expectedCandidate, T::Poison);
                    T::CheckHoleCopy(g, candidate.CoupledField().Owned(), u);
                    CHECK(corrected.alpha.limited == 0);
                    CHECK(corrected.alpha.minimum == 1);

                    T::R::Array<double> spectral(T::R::RowLayout::Dense(rows, 1), lane.Context().device);
                    T::R::Array<double> inverse(spectral.Layout(), lane.Context().device), alpha(spectral.Layout(), lane.Context().device);
                    const auto spectrum = T::Values(g, 1, 3.2);
                    T::Upload(spectral, spectrum, lane.Context());
                    T::Upload(alpha, T::Matrix::Constant(rows, 1, T::Sentinel), lane.Context());
                    T::Upload(output.CoupledField().Owned(), d, lane.Context());
                    // ACM has no thermal positivity policy or deferred RHS
                    // alpha. Its spectral pseudo-time still uses active volume.
                    const auto limited = operators.PreparePseudoTime({engine, lane}, mean, output, spectral, inverse,
                        acm ? DNDS::OptionalRef<T::R::Array<double>>{} : DNDS::OptionalRef<T::R::Array<double>>(alpha),
                        {1.7, 1, .9, 2, !acm, false});
                    // ACM submits without a host reduction observation, even
                    // on an empty owner. Complete the lane before downloading.
                    engine.Synchronize();
                    CHECK(limited.limited == 0);
                    CHECK(limited.minimum == 1);
                    T::Matrix expectedInverse = T::Matrix::Zero(rows, 1);
                    for (T::I cell = 0; cell < rows; ++cell)
                        if (g.active[size_t(cell)]) expectedInverse(cell, 0) = spectrum(cell, 0) / (1.7 * T::Volume(g, cell));
                    T::CheckRows(g, inverse, expectedInverse);
                    if (!acm)
                    {
                        T::CheckRows(g, alpha, T::Matrix::Ones(rows, 1), 1);
                        operators.SubmitAgreedRHSAlpha({engine, lane}, alpha, inverse, output, 1, T::C::AlphaReduction::MinimumAll, false);
                        engine.Synchronize();
                        T::CheckRows(g, inverse, expectedInverse);
                    } });
            }
        }
    }

    template <int dim>
    void Gauge()
    {
        for (int scenario = 0; scenario < 3; ++scenario)
        {
            T::Fixture<dim> fixture(scenario == 0, scenario == 2 ? T::Solid::All : scenario == 0 ? T::Solid::Low
                                                                                                 : T::Solid::None,
                                    dim - 1, false, false, scenario ? 0 : 2);
            const auto g = T::CompactGeometry(fixture.geometry);
            const auto settings = T::Settings(g, true);
            const T::C::FiniteVolume host(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), settings,
                                          T::C::EquationSystem::Resolve(settings.equation));
            double sums[2]{};
            const auto initial = T::Means(g, true);
            for (T::I row = 0; row < initial.rows(); ++row)
                if (g.active[size_t(row)])
                {
                    sums[0] += T::Volume(g, row) * initial(row, 3);
                    sums[1] += T::Volume(g, row);
                }
            MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            T::Backends(host, [&](const auto &plan, auto &engine, const auto &lane, int layout)
                        {
                auto state = T::Field(plan, layout);
                T::C::NonlinearOperators operators(plan.Metrics(), plan.PrepareAdmissibility(), lane.Context());
                T::C::ScalarPressureControl pressure(plan);
                for (bool queued : {false, true})
                {
                    // Finite hole sentinels reveal accidental gauge shifts;
                    // NaNs in the other suites reveal accidental reductions.
                    auto seeded = initial;
                    for (T::I row = 0; row < seeded.rows(); ++row)
                        if (!g.active[size_t(row)]) seeded.row(row).setConstant(T::Sentinel);
                    T::Upload(state.CoupledField().Owned(), seeded, lane.Context());
                    const T::C::NumericalReductions reductions(plan.Metrics().Communication());
                    const auto slot = queued ? std::make_shared<T::C::NonlinearNormSum>(2, reductions,
                        DNDS::MPIInfo(MPI_COMM_WORLD).size, lane, lane) : std::shared_ptr<T::C::NonlinearNormSum>{};
                    if (!sums[1])
                    {
                        CHECK_THROWS(pressure.Mean(operators,engine, lane, state));
                        CHECK_THROWS(pressure.Project(operators,engine, lane, state, -.27, slot));
                        engine.Synchronize();
                        T::Check(T::Read(state.CoupledField().Owned()), seeded);
                        continue;
                    }
                    CHECK(pressure.Mean(operators,engine, lane, state) == doctest::Approx(sums[0] / sums[1]).epsilon(3e-12));
                    pressure.Project(operators,engine, lane, state, -.27, slot);
                    engine.Synchronize();
                    auto expected = initial;
                    for (T::I row = 0; row < expected.rows(); ++row)
                        if (g.active[size_t(row)]) expected(row, 3) += -.27 - sums[0] / sums[1];
                    T::CheckRows(g, state.CoupledField().Owned(), expected, T::Sentinel);
                    CHECK(pressure.Mean(operators,engine, lane, state) == doctest::Approx(-.27).epsilon(3e-12));
                } });
        }
    }

    template <int dim>
    void Stages()
    {
        for (int scenario = 0; scenario < 3; ++scenario)
        {
            T::Fixture<dim> fixture(scenario == 0, scenario == 2 ? T::Solid::All : scenario == 0 ? T::Solid::Low
                                                                                                 : T::Solid::None,
                                    dim - 1, false, false, scenario ? 0 : 2);
            const auto g = T::CompactGeometry(fixture.geometry);
            const auto settings = T::Settings(g, false);
            const T::C::FiniteVolume host(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), settings,
                                          T::C::EquationSystem::Resolve(settings.equation));
            T::Backends(host, [&](const auto &plan, auto &engine, const auto &lane, int layout)
                        {
                auto initial = T::Field(plan, layout), stage = T::C::EquationDofOperations::NewVector(initial);
                auto high = T::C::EquationDofOperations::NewVector(initial), low = T::C::EquationDofOperations::NewVector(initial);
                const auto u = T::Means(g, false), h = T::Values(g, 5, .009), l = T::Values(g, 5, -.003);
                auto seed = u;
                for (T::I cell = 0; cell < seed.rows(); ++cell)
                    if (g.active[size_t(cell)]) seed.row(cell) *= 1.03;
                    else seed.row(cell).setConstant(T::Sentinel);
                T::Upload(initial.CoupledField().Owned(), u, lane.Context());
                T::Upload(high.CoupledField().Owned(), h, lane.Context());
                T::Upload(low.CoupledField().Owned(), l, lane.Context());
                T::C::TimeStageOperators stages(plan.Metrics(), lane.Context());
                const T::C::ExplicitStageCoefficients coefficients{.017, .23, .77};
                for (double alpha : {1., .37})
                {
                    T::Upload(stage.CoupledField().Owned(), seed, lane.Context());
                    if (alpha == 1)
                    {
                        const auto blend = stages.MeasureBlend({engine, lane}, initial, stage, high, low,
                                                                plan.ThermalConstraints(), coefficients);
                        CHECK(blend.alpha == 1);
                        CHECK(blend.limited == 0);
                        CHECK(blend.safe[0] == 1);
                        CHECK(blend.safe[1] == 1);
                    }
                    stages.UpdateFlow({engine, lane}, initial, high, stage,
                                      alpha == 1 ? DNDS::OptionalRef<const T::C::EquationDofs>{} : std::cref(low), alpha, coefficients);
                    auto expected = seed;
                    for (T::I cell = 0; cell < seed.rows(); ++cell)
                        if (g.active[size_t(cell)]) expected.row(cell) = .23 * u.row(cell) + .77 *
                            (seed.row(cell) + .017 * (alpha * h.row(cell) + (1 - alpha) * l.row(cell)) / T::Volume(g, cell));
                    T::CheckRows(g, stage.CoupledField().Owned(), expected, T::Poison);
                    T::CheckHoleCopy(g, stage.CoupledField().Owned(), u);
                }
                const auto limit = stages.LimitPhysicalStep({engine, lane}, initial, high, plan.PrepareAdmissibility(), .017, .9, 1, 2);
                CHECK(limit.dt == .017);
                CHECK(limit.minimumAlpha == 1);
                CHECK(limit.limitedCells == 0);
                // CPU admits flow5 in its generic block path. CUDA's extended
                // path is flow6/7 with RANS; flow5 is covered by UpdateFlow above.
                if (lane.Context().device == T::R::Device::Host())
                {
                    T::Upload(stage.CoupledField().Owned(), seed, lane.Context());
                    stages.UpdateExtended({engine, lane}, initial, high, stage, plan.PrepareAdmissibility().RANS(), coefficients);
                    engine.Synchronize();
                    auto expected = seed;
                    for (T::I cell = 0; cell < seed.rows(); ++cell)
                        if (g.active[size_t(cell)]) expected.row(cell) = .23 * u.row(cell) + .77 * (seed.row(cell) + .017 * h.row(cell) / T::Volume(g, cell));
                    T::CheckRows(g, stage.CoupledField().Owned(), expected, T::Poison);
                    T::CheckHoleCopy(g, stage.CoupledField().Owned(), u);
                } });
        }
    }
}

TEST_CASE("Cartesian nonlinear arithmetic separates component selection from solid activity")
{
    Nonlinear<2>();
    Nonlinear<3>();
}
TEST_CASE("Cartesian ACM gauge projects active volume in both pressure shift routes")
{
    Gauge<2>();
    Gauge<3>();
}
TEST_CASE("Cartesian explicit stages preserve holes and use active cell volumes")
{
    Stages<2>();
    Stages<3>();
}
