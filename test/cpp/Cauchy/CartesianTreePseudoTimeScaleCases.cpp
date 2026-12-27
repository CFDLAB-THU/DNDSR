#include "CartesianTreeCellFixture.hpp"
#include "Cauchy/Core/RankExecution.hpp"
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
        const auto g = T::CompactGeometry(fixture.geometry);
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
            int bindings = 0;
            const auto factors = T::C::BuildCartesianPseudoTimeScale(plan.Metrics(), lane.Context(), [&](DNDS::CFV::FVField &field)
            {
                ++bindings;
                return plan.BindHalo(field);
            });
            CHECK(bindings == (passes ? 2 : 0));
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

TEST_CASE("Cartesian pseudo-time scale batches unequal pass counts, empty owners and inactive slots")
{
    using Input = T::C::PseudoTimeInput;
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    const auto control = T::R::CommunicationContext::Duplicate(mpi.comm);
    const T::Fixture<2> adaptive(true, T::Solid::None), uniform(false, T::Solid::None), holes(true, T::Solid::All);
    auto settings = T::Settings(adaptive.geometry, false);
    const auto equation = T::C::EquationSystem::Resolve(settings.equation);
    const auto build = [&](int passes)
    {
        auto config = settings;
        config.implicit.nIterCellSmoothScale = passes;
        return T::C::FiniteVolume(T::C::PreparedDomainGeometry(adaptive.space, adaptive.mask), config, equation);
    };
    const auto disabled = build(0), oneHost = build(1), fourHost = build(4);
    settings.implicit.nIterCellSmoothScale = 2;
    const T::C::FiniteVolume unstructured(T::C::PreparedDomainGeometry(T::ActiveBoxes(uniform)), settings, equation);
    auto emptySettings = T::Settings(holes.geometry, false);
    emptySettings.implicit.nIterCellSmoothScale = 3;
    const T::C::FiniteVolume emptyHost(T::C::PreparedDomainGeometry(holes.space, holes.mask), emptySettings, equation);
    const auto reference = [&](const T::C::FiniteVolume &plan)
    {
        return T::Read(*T::C::PreparePseudoTimeScale(plan, T::R::ExecutionContext::Host()));
    };
    const auto oneReference = reference(oneHost), fourReference = reference(fourHost);
    T::C::RankExecution rank(T::TestDevice(), T::TestDevice() == T::R::Device::Host() ? 1 : 0, true);
    const auto place = [&](const T::C::FiniteVolume &plan)
    {
        return rank.Device() == T::R::Device::Host() ? plan : plan.Placed(rank.Device(), rank.Compute().Context());
    };
    const auto one = place(oneHost), four = place(fourHost), empty = place(emptyHost);
    std::vector<std::optional<Input>> slots{Input{one}, std::nullopt, Input{disabled}, Input{unstructured}, Input{four}, Input{empty}};
    if (mpi.size > 1)
    {
        auto invalid = slots;
        if (!mpi.rank)
            invalid[4].emplace(Input{one});
        CHECK_THROWS(T::C::PreparePseudoTimeScales(*control, rank, invalid));
        if (!mpi.rank)
            invalid[4].reset();
        CHECK_THROWS(T::C::PreparePseudoTimeScales(*control, rank, invalid));
        if (!mpi.rank)
            invalid.pop_back();
        CHECK_THROWS(T::C::PreparePseudoTimeScales(*control, rank, invalid));
    }
    const auto result = T::C::PreparePseudoTimeScales(*control, rank, slots);
    REQUIRE(result.size() == slots.size());
    REQUIRE(result[0]);
    CHECK_FALSE(result[1]);
    CHECK_FALSE(result[2]);
    CHECK_FALSE(result[3]);
    REQUIRE(result[4]);
    REQUIRE(result[5]);
    CHECK(result[5]->RowCount() == 0);
    T::Check(T::Read(*result[0]), oneReference, 2e-13);
    T::Check(T::Read(*result[4]), fourReference, 2e-13);
    CHECK(T::C::PreparePseudoTimeScales(*control, rank, {}).empty());
    const auto inactive = T::C::PreparePseudoTimeScales(*control, rank, {std::nullopt, Input{disabled}, Input{unstructured}});
    REQUIRE(inactive.size() == 3);
    for (const auto &field : inactive)
        CHECK_FALSE(field);
}

TEST_CASE("Cartesian pseudo-time scale retains control participation outside a reversed subgroup")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    const auto control = T::R::CommunicationContext::Duplicate(mpi.comm);
    const T::Fixture<2> fixture(false, T::Solid::None);
    auto settings = T::Settings(fixture.geometry, false);
    settings.implicit.nIterCellSmoothScale = 3;
    const bool member = mpi.size == 1 || mpi.rank + 1 < mpi.size;
    MPI_Comm group = MPI_COMM_NULL;
    MPI_Comm_split(mpi.comm, member ? 0 : MPI_UNDEFINED, -mpi.rank, &group);
    std::optional<T::C::FiniteVolume> plan;
    std::optional<T::C::PseudoTimeInput> slot;
    if (member)
    {
        const auto context = T::R::CommunicationContext::Adopt(group);
        const auto tree = T::D::DistributedDyadicTree<2>::Uniform(context, 5, 2, T::D::SfcOrdering::Morton);
        const auto mesh = T::T::CartesianTreeMesh<2>::Build(tree, {}, nullptr, {7, 8, 9, 10});
        const auto space = T::T::CartesianCellSpace<2>::Build(mesh);
        const auto mask = T::T::CartesianSolidMask<2>::Prepare(space, {});
        plan.emplace(T::C::PreparedDomainGeometry(space, mask), settings, T::C::EquationSystem::Resolve(settings.equation));
        slot.emplace(T::C::PseudoTimeInput{*plan});
    }
    T::C::RankExecution rank(T::R::Device::Host(), 0, true);
    const auto result = T::C::PreparePseudoTimeScales(*control, rank, {slot, std::nullopt});
    REQUIRE(result.size() == 2);
    REQUIRE(bool(result[0]) == member);
    CHECK_FALSE(result[1]);
    if (member)
        T::Check(T::Read(*result[0]), T::Matrix::Ones(plan->Metrics().NumCell(), 1), 2e-13);
}
