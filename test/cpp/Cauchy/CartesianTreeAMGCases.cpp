#include "CartesianTreeModalFixture.hpp"
#include "DNDS/Algebra/AmgXPreconditioner.hpp"

namespace
{
    namespace M = CartesianTreeModalTest;
    template <int dim>
    void ExecuteAMG()
    {
        M::Fixture<dim> fixture(true, M::Solid::Low, 0, dim == 3, false, 2,
                                dim == 2 ? M::D::SfcOrdering::Morton : M::D::SfcOrdering::Hilbert);
        const M::C::PreparedDomainGeometry source(fixture.space, fixture.mask);
        REQUIRE(M::ActiveCount(fixture.geometry) > 0);
        REQUIRE(M::ActiveCount(fixture.geometry) < fixture.geometry.physical.owned);
        if constexpr (dim == 2)
        {
            REQUIRE(fixture.geometry.parentOneWalls > 0);
            REQUIRE(fixture.geometry.splitWalls > 0);
        }
        for (bool acm : {false, true})
            for (const auto seed : {M::Seed::Rest, M::Seed::Perturbed})
            {
                M::Mode mode;
                mode.degree = dim == 2 ? 2 : 3;
                mode.sweeps = 1;
                auto settings = M::Settings(fixture.geometry, acm, mode);
                settings.numerics.reconstructionSolver.method = "amgx";
                settings.numerics.reconstructionSolver.amgxCycles = 2;
                settings.numerics.reconstructionSolver.amgxStorage = "upload";
                settings.numerics.reconstructionBoundaryFromPolynomial = false;
                const auto uploaded = M::Run(source, fixture.geometry, settings, acm, mode, 2, seed);
                settings.numerics.reconstructionSolver.amgxStorage = "native";
                const auto native = M::Run(source, fixture.geometry, settings, acm, mode, 2, seed);
                M::Compare(native, uploaded, true, 2e-8);
                if (seed == M::Seed::Rest)
                    for (M::I cell = 0; cell < fixture.geometry.physical.owned; ++cell)
                        if (fixture.geometry.active[size_t(cell)])
                        {
                            CHECK(native.residual.row(cell).norm() < 2e-10);
                            CHECK(native.warm.row(cell).norm() < 2e-10);
                        }
            }
    }
}

TEST_CASE("Cartesian public Cauchy Execute selects real AMG below the common modal orchestration")
{
    REQUIRE(DNDS::MPIInfo(MPI_COMM_WORLD).size == 1);
    REQUIRE(DNDS::Algebra::AmgXPreconditioner::Available());
    REQUIRE(M::TestDevice().space == M::R::MemorySpace::CUDA);
    ExecuteAMG<2>();
    ExecuteAMG<3>();
}
