#include "CartesianTreeModalFixture.hpp"

namespace
{
    namespace M = CartesianTreeModalTest;
    template <int dim>
    void Analytic()
    {
        for (int degree = 1; degree <= 3; ++degree)
        {
            CartesianTreeP1Test::InteriorFixture<dim> fixture(true, true,
                                                              degree % 2 ? M::D::SfcOrdering::Hilbert : M::D::SfcOrdering::Morton);
            const M::C::PreparedDomainGeometry source(fixture.space, fixture.mask);
            for (bool acm : {false, true})
            {
                M::Mode mode;
                mode.degree = degree;
                mode.sweeps = 0;
                mode.viscous = degree > 1;
                // Even a value-only cache request must retain the full
                // Cartesian derivative table for viscous fluxes.
                mode.cacheOrder = degree == 3 ? 0 : 1;
                const M::Analytic polynomial(fixture.geometry, degree, acm);
                const auto cached = M::Run(source, M::CompactGeometry(fixture.geometry), acm, mode, 0, M::Seed::Analytic);
                M::CheckAnalytic(cached, M::CompactGeometry(fixture.geometry), polynomial, mode.viscous);
                auto uncachedMode = mode;
                uncachedMode.cache = false;
                const auto uncached = M::Run(source, M::CompactGeometry(fixture.geometry), acm, uncachedMode, 1, M::Seed::Analytic);
                M::Compare(cached, uncached, true, 3e-10);
                M::CheckAnalytic(uncached, M::CompactGeometry(fixture.geometry), polynomial, mode.viscous);
                if (M::TestDevice() != M::R::Device::Host())
                {
                    const auto gpu = M::Run(source, M::CompactGeometry(fixture.geometry), acm, mode, 2, M::Seed::Analytic);
                    M::Compare(gpu, cached, true, 5e-9);
                    M::CheckAnalytic(gpu, M::CompactGeometry(fixture.geometry), polynomial, mode.viscous);
                }
            }
        }
    }

    template <int dim>
    void Paired()
    {
        for (int degree = 1; degree <= 3; ++degree)
        {
            // Arbitrary rotation is tested for the unfiltered variational
            // operator. Nonlinear modal WBAP comparisons use identical axes;
            // its coordinate-wise modal filtering is not assumed rotation-invariant.
            M::Fixture<dim> fixture(false, degree == 1 ? M::Solid::None : M::Solid::Low,
                                    0, degree == 2, false, 2,
                                    degree == 2 ? M::D::SfcOrdering::Hilbert : M::D::SfcOrdering::Morton);
            const M::C::PreparedDomainGeometry source(fixture.space, fixture.mask), stored(M::ActiveBoxes(fixture));
            for (bool acm : {false, true})
            {
                M::Mode mode;
                mode.degree = degree;
                mode.viscous = degree > 1;
                mode.noSlip = degree == 2;
                mode.limiter = degree == 3;
                mode.characteristic = degree == 3 && !acm;
                const auto settings = M::Settings(fixture.geometry, acm, mode);
                const M::C::FiniteVolume storedPlan(stored, settings, M::C::EquationSystem::Resolve(settings.equation));
                const auto u = CartesianTreeP1Test::StoredGeometry(storedPlan, fixture.geometry);
                // The center-only U comparison descriptor carries no face
                // adjacency. Resolve the real boundary-zone union once from
                // the independent physical fixture and pass it to both plans.
                const auto treeCPU = M::Run(source, M::CompactGeometry(fixture.geometry), settings, acm, mode, 0);
                const auto storedCPU = M::Run(stored, u, settings, acm, mode, 0);
                M::CompareActive(treeCPU, storedCPU, M::CompactGeometry(fixture.geometry), u, 4e-7);
                auto off = mode;
                off.cache = false;
                const auto offSettings = M::Settings(fixture.geometry, acm, off);
                M::Compare(M::Run(stored, u, offSettings, acm, off, 1), storedCPU, true, 5e-9);
                if (M::TestDevice() != M::R::Device::Host())
                {
                    const auto treeGPU = M::Run(source, M::CompactGeometry(fixture.geometry), settings, acm, mode, 2);
                    const auto storedGPU = M::Run(stored, u, settings, acm, mode, 2);
                    M::Compare(treeGPU, treeCPU, true, 2e-7);
                    M::Compare(storedGPU, storedCPU, true, 2e-7);
                    M::CompareActive(treeGPU, storedGPU, M::CompactGeometry(fixture.geometry), u, 4e-7);
                }
            }
        }
    }

    template <int dim>
    void AdaptiveAndNorm()
    {
        for (int scenario = 0; scenario < 3; ++scenario)
        {
            M::Fixture<dim> fixture(true, scenario == 0 ? M::Solid::None : M::Solid::Low, 0,
                                    scenario == 2, scenario == 2, 2,
                                    scenario == 2 ? M::D::SfcOrdering::Hilbert : M::D::SfcOrdering::Morton, true);
            if (scenario == 1)
            {
                CHECK(M::Global(fixture.geometry.parentOneWalls) > 0);
                CHECK(M::Global(fixture.geometry.splitWalls) > 0);
            }
            const M::C::PreparedDomainGeometry source(fixture.space, fixture.mask);
            for (bool acm : {false, true})
            {
                M::Mode mode;
                mode.degree = scenario + 1;
                mode.sweeps = 1;
                mode.viscous = scenario != 0;
                mode.noSlip = scenario == 1;
                mode.limiter = scenario == 2;
                mode.characteristic = scenario == 2 && !acm;
                const auto cpu = M::Run(source, M::CompactGeometry(fixture.geometry), acm, mode, 0, M::Seed::Perturbed);
                CHECK(std::isfinite(cpu.update));
                CHECK(cpu.update > 0);
                auto off = mode;
                off.cache = false;
                const auto worker = M::Run(source, M::CompactGeometry(fixture.geometry), acm, off, 1, M::Seed::Perturbed);
                M::Compare(worker, cpu, true, 2e-8);
                if (M::TestDevice() != M::R::Device::Host())
                    M::Compare(M::Run(source, M::CompactGeometry(fixture.geometry), acm, mode, 2, M::Seed::Perturbed), cpu, true, 2e-7);
            }
        }
    }

    template <int dim>
    void Positivity()
    {
        M::Fixture<dim> fixture(true, M::Solid::Low, 0, false, false, 2, M::D::SfcOrdering::Hilbert);
        const M::C::PreparedDomainGeometry source(fixture.space, fixture.mask);
        for (int degree = 1; degree <= 3; ++degree)
        {
            M::Mode mode;
            mode.degree = degree;
            mode.sweeps = 0;
            mode.cache = degree != 2;
            mode.positivity = true;
            // Keep the legacy immediate public PP API and its supplied output
            // sentinel contract, alongside the managed CPU/CUDA schedule.
            const auto immediate = M::Run(source, M::CompactGeometry(fixture.geometry), false, mode, 0, M::Seed::Positivity, true);
            M::CheckAdmissible(immediate, M::CompactGeometry(fixture.geometry), degree);
            const auto cpu = M::Run(source, M::CompactGeometry(fixture.geometry), false, mode, 1, M::Seed::Positivity);
            M::CheckAdmissible(cpu, M::CompactGeometry(fixture.geometry), degree);
            M::Check(immediate.physicalSamples, cpu.physicalSamples, 2e-9);
            CHECK(immediate.positivity.first == cpu.positivity.first);
            CHECK(immediate.positivity.second == doctest::Approx(cpu.positivity.second).epsilon(2e-9));
            if (M::TestDevice() != M::R::Device::Host())
            {
                const auto gpu = M::Run(source, M::CompactGeometry(fixture.geometry), false, mode, 2, M::Seed::Positivity);
                M::CheckAdmissible(gpu, M::CompactGeometry(fixture.geometry), degree);
                M::Compare(gpu, cpu, true, 2e-8);
            }
        }
    }

    template <int dim>
    void Empty()
    {
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        for (auto solid : {M::Solid::None, M::Solid::All})
        {
            M::Fixture<dim> fixture(false, solid, 0, false, false, 0);
            if (mpi.size > 1)
                CHECK(M::Global(fixture.geometry.physical.owned == 0) > 0);
            const M::C::PreparedDomainGeometry source(fixture.space, fixture.mask);
            for (bool acm : {false, true})
            {
                M::Mode mode;
                mode.degree = 3;
                mode.sweeps = 1;
                mode.viscous = true;
                mode.positivity = !acm;
                const auto cpu = M::Run(source, M::CompactGeometry(fixture.geometry), acm, mode, 0, M::Seed::Rest);
                const auto other = M::Run(source, M::CompactGeometry(fixture.geometry), acm, mode, 2, M::Seed::Rest);
                M::Compare(other, cpu);
                M::Check(cpu.residual, M::Matrix::Zero(cpu.residual.rows(), cpu.residual.cols()), 3e-10);
                CHECK(cpu.positivity.first == 0);
                CHECK(cpu.positivity.second == 1);
                CHECK(cpu.update == 0);
            }
        }
    }

    template <int dim>
    void CacheSize()
    {
        uint64_t reference = 0;
        for (int scenario = 0; scenario < 3; ++scenario)
        {
            M::Fixture<dim> fixture(scenario == 2, scenario == 2 ? M::Solid::Low : M::Solid::None,
                                    0, true, false, scenario == 0 ? 2 : 3, M::D::SfcOrdering::Hilbert);
            M::Mode mode;
            mode.degree = 3;
            const auto settings = M::Settings(fixture.geometry, false, mode);
            const M::C::FiniteVolume plan(M::C::PreparedDomainGeometry(fixture.space, fixture.mask), settings,
                                          M::C::EquationSystem::Resolve(settings.equation));
            const auto bytes = M::CheckCache(plan, M::CompactGeometry(fixture.geometry), 3);
            if (!scenario)
                reference = bytes;
            CHECK(bytes == reference);
            CHECK(bytes > 0);
        }
    }
}

TEST_CASE("Cartesian modal degree one to three evaluates exact physical polynomials and viscous fluxes in 2D")
{
    Analytic<2>();
}
TEST_CASE("Cartesian modal degree one to three evaluates exact physical polynomials and viscous fluxes in 3D")
{
    Analytic<3>();
}
TEST_CASE("Cartesian modal managed reconstruction pairs real unstructured boxes and cache paths in 2D")
{
    Paired<2>();
}
TEST_CASE("Cartesian modal managed reconstruction pairs real unstructured boxes and cache paths in 3D")
{
    Paired<3>();
}
TEST_CASE("Cartesian modal update norms and wall reconstructions exclude poisoned holes")
{
    AdaptiveAndNorm<2>();
    AdaptiveAndNorm<3>();
}
TEST_CASE("Cartesian modal PP preserves inactive output and enforces active face and volume admissibility")
{
    Positivity<2>();
    Positivity<3>();
}
TEST_CASE("Cartesian modal reconstruction supports empty ranks and all-solid neutral reductions")
{
    Empty<2>();
    Empty<3>();
}
TEST_CASE("Cartesian modal face cache bytes do not scale with cells levels or solid masks")
{
    CacheSize<2>();
    CacheSize<3>();
}
