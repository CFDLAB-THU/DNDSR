#include "CartesianTreeFixture.hpp"

namespace
{
    namespace T = CartesianTreeCauchyTest;
    template <int dim>
    void Adaptive()
    {
        for (bool acm : {false, true})
            for (int scenario = 0; scenario < 3; ++scenario)
            {
                INFO("dimension=", dim, ", acm=", acm, ", scenario=", scenario);
                const bool solid = scenario == 1;
                T::Fixture<dim> fixture(true, solid ? T::Solid::Low : T::Solid::None, 0,
                                        scenario == 2, scenario == 2, 2,
                                        scenario == 2 ? T::D::SfcOrdering::Hilbert : T::D::SfcOrdering::Morton, true);
                if (solid)
                {
                    CHECK(T::Global(fixture.geometry.parentOneWalls) > 0);
                    CHECK(T::Global(fixture.geometry.splitWalls) > 0);
                }
                const auto settings = T::Settings(fixture.geometry, acm, false, scenario);
                const auto equation = T::C::EquationSystem::Resolve(settings.equation);
                const T::C::FiniteVolume plan(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), settings, equation);
                T::CheckBoundary(plan, fixture.geometry);
                const auto &g = fixture.geometry.physical;
                const auto cpu = T::Run(plan, g.centers, fixture.geometry.active, acm, scenario, 0, true, true);
                for (int pass = 0; pass < 2; ++pass)
                    T::Check(cpu.residual[size_t(pass)], T::Expected(fixture.geometry, acm, pass));
                const auto other = T::Run(plan, g.centers, fixture.geometry.active, acm, scenario,
                                          T::TestDevice() == T::R::Device::Host() ? 1 : 2, true, true);
                for (int pass = 0; pass < 2; ++pass)
                    T::Check(other.residual[size_t(pass)], cpu.residual[size_t(pass)], 2e-10);
            }
    }

    template <int dim>
    void Ownership()
    {
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        // Morton axis zero is most significant and separates the root halves in
        // contiguous rank intervals. This deliberately supplies a rank with
        // owned solid cells and an active ghost across the physical wall.
        T::Fixture<dim> fixture(false, T::Solid::Low, 0);
        if (mpi.size > 1)
            CHECK(T::Global(fixture.geometry.ownedHoleGhostActive) > 0);
        const T::I ownActive = std::count(fixture.geometry.active.begin(),
                                          fixture.geometry.active.begin() + fixture.geometry.physical.owned, uint8_t(1));
        if (mpi.size > 1)
            CHECK(T::Global(ownActive == 0 && fixture.geometry.physical.owned > 0) > 0);
        for (bool acm : {false, true})
        {
            const auto settings = T::Settings(fixture.geometry, acm, true);
            const auto equation = T::C::EquationSystem::Resolve(settings.equation);
            const T::C::FiniteVolume plan(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), settings, equation);
            T::CheckBoundary(plan, fixture.geometry);
            if (!ownActive)
                CHECK(plan.BoundaryFaces().empty());
            const auto &g = fixture.geometry.physical;
            const auto result = T::Run(plan, g.centers, fixture.geometry.active, acm, 0,
                                       T::TestDevice() == T::R::Device::Host() ? 1 : 2, true, true, true, true);
            for (const auto &rate : result.residual)
                T::Check(rate, T::Matrix::Zero(rate.rows(), rate.cols()));
        }
    }

    template <int dim>
    void Empty()
    {
        for (T::Solid solid : {T::Solid::None, T::Solid::All})
            for (bool acm : {false, true})
            {
                INFO("dimension=", dim, ", solid=", int(solid), ", acm=", acm);
                T::Fixture<dim> fixture(false, solid, 0, false, false, 0);
                const auto settings = T::Settings(fixture.geometry, acm, true);
                const auto equation = T::C::EquationSystem::Resolve(settings.equation);
                const T::C::FiniteVolume plan(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), settings, equation);
                T::CheckBoundary(plan, fixture.geometry);
                if (solid == T::Solid::All)
                    CHECK(plan.BoundaryFaces().empty());
                const auto &g = fixture.geometry.physical;
                const auto result = T::Run(plan, g.centers, fixture.geometry.active, acm, 0,
                                           T::TestDevice() == T::R::Device::Host() ? 0 : 2, true, true, true, true);
                for (const auto &rate : result.residual)
                    T::Check(rate, T::Matrix::Zero(rate.rows(), rate.cols()));
            }
    }
}

TEST_CASE("Cartesian P0 Execute integrates independent adaptive patches and parent-one solid walls")
{
    Adaptive<2>();
    Adaptive<3>();
}

TEST_CASE("Cartesian P0 Execute publishes physical walls only on the active receiver owner")
{
    Ownership<2>();
    Ownership<3>();
}

TEST_CASE("Cartesian P0 Execute supports empty ranks and all-solid trees without reading poisoned means")
{
    Empty<2>();
    Empty<3>();
}
