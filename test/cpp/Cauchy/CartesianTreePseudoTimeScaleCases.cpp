#include "CartesianTreeCellFixture.hpp"
#include "Cauchy/Implicit/CartesianPseudoTimeScale.hpp"

namespace
{
    namespace T = CartesianTreeCellTest;
    template <int dim>
    void ScaleCase(bool adaptive, T::Solid solid, int passes)
    {
        T::Fixture<dim> fixture(adaptive, solid, dim - 1, true, false);
        auto settings = T::Settings(fixture.geometry, false);
        settings.implicit.nIterCellSmoothScale = passes;
        const T::C::FiniteVolume host(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), settings,
                                      T::C::EquationSystem::Resolve(settings.equation));
        const auto &g = fixture.geometry;
        const auto &physical = g.physical;
        std::vector<double> initial(size_t(physical.owned), 1), expected(size_t(physical.owned), 1);
        auto oracle = host.Metrics().BuildField(1);
        const auto halo = host.Metrics().BindHalo(oracle);
        {
            auto write = oracle.Owned().Write();
            for (T::I cell = 0; cell < physical.owned; ++cell)
            {
                if (g.active[size_t(cell)])
                {
                    double area = 0;
                    for (const auto &face : physical.cells[size_t(cell)])
                        area += face.area;
                    initial[size_t(cell)] = std::pow(physical.side[size_t(cell)], dim) / (area + DNDS::verySmallReal);
                }
                write.View()(cell, 0) = initial[size_t(cell)];
            }
        }
        // Independent scalar recurrence over fixture-built physical patches;
        // it consumes neither the numerical active-face view nor FV measures.
        for (int pass = 0; pass < passes; ++pass)
        {
            halo.Begin().Wait();
            {
                const auto own = oracle.Owned().Read(), ghost = oracle.Ghost().Read();
                for (T::I cell = 0; cell < physical.owned; ++cell)
                {
                    if (!g.active[size_t(cell)])
                        continue;
                    double sum = 0, count = 0;
                    for (const auto &face : physical.cells[size_t(cell)])
                        if (face.other != DNDS::UnInitIndex)
                        {
                            sum += face.other < physical.owned ? own.View()(face.other, 0) : ghost.View()(face.other - physical.owned, 0);
                            ++count;
                        }
                    const double h = own.View()(cell, 0);
                    expected[size_t(cell)] = count ? std::min(h, (sum + count * h) / (2 * count)) : h;
                }
            }
            auto write = oracle.Owned().Write();
            for (T::I cell = 0; cell < physical.owned; ++cell)
                write.View()(cell, 0) = expected[size_t(cell)];
        }
        T::Backends(host, [&](const T::C::FiniteVolume &plan, auto &, const auto &lane, int)
                    {
            CHECK(plan.Metrics().CellSmoothScaleFactors().RowCount() == 0);
            const auto factors = T::C::BuildCartesianPseudoTimeScale(plan.Metrics(), lane.Context());
            CHECK(factors.RowCount() == (passes ? physical.owned : 0));
            if (!passes) return;
            const auto actual = T::Read(factors);
            for (T::I cell = 0; cell < physical.owned; ++cell)
            {
                CHECK(actual(cell, 0) == doctest::Approx(expected[size_t(cell)] / initial[size_t(cell)]).epsilon(2e-13));
                CHECK(actual(cell, 0) > 0);
                CHECK(actual(cell, 0) <= 1 + 2e-14);
            } });
    }
}

TEST_CASE("Cartesian solver pseudo-time scale preserves adaptive min filtering without metric caches")
{
    for (int passes : {0, 1, 15})
        for (auto solid : {T::Solid::None, T::Solid::Low, T::Solid::All})
        {
            ScaleCase<2>(true, solid, passes);
            ScaleCase<3>(true, solid, passes);
        }
}
