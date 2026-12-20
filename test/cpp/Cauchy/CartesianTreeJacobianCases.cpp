#include "CartesianTreeJacobianFixture.hpp"

namespace
{
    namespace T = CartesianTreeJacobianTest;
    std::vector<T::Point> OwnedCenters(const T::Geometry &g, bool activeOnly)
    {
        std::vector<T::Point> result;
        for (T::I row = 0; row < g.physical.owned; ++row)
            if (!activeOnly || g.active[size_t(row)])
                result.push_back(g.physical.centers[size_t(row)]);
        return result;
    }
    T::Matrix ActiveRows(const T::Matrix &values, const T::Geometry &g)
    {
        T::Matrix result(T::ActiveCount(g), values.cols());
        T::I next = 0;
        for (T::I row = 0; row < values.rows(); ++row)
            if (g.active[size_t(row)])
                result.row(next++) = values.row(row);
        return result;
    }
    template <int dim>
    void Adaptive()
    {
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        for (int scenario = 0; scenario < 4; ++scenario)
        {
            INFO("implicit dimension=", dim, ", adaptive scenario=", scenario);
            const bool adaptive = scenario < 2, rotated = scenario == 1;
            T::Fixture<dim> fixture(adaptive, scenario == 2 ? T::Solid::None : scenario == 3 ? T::Solid::All
                                                                                             : T::Solid::Low,
                                    scenario == 1 ? dim - 1 : 0, rotated, rotated, adaptive ? 2 : 0,
                                    scenario % 2 ? T::D::SfcOrdering::Hilbert : T::D::SfcOrdering::Morton);
            const auto &g = fixture.geometry;
            if (scenario == 0)
            {
                CHECK(T::Global(g.parentOneWalls) > 0);
                CHECK(T::Global(g.splitWalls) > 0);
            }
            if (!adaptive && mpi.size > 1)
                CHECK(T::Global(g.physical.owned == 0) > 0);
            const auto centers = OwnedCenters(g, false);
            const std::vector<uint8_t> active(g.active.begin(), g.active.begin() + g.physical.owned);
            const T::C::PreparedDomainGeometry source(fixture.space, fixture.mask);
            for (bool acm : {false, true})
            {
                const auto settings = T::Settings(g, acm);
                std::map<std::pair<int, int>, T::Record> assembled;
                for (const auto mode : T::Modes(acm))
                {
                    std::optional<T::Record> reference;
                    for (int backend = 0; backend < 3; ++backend)
                    {
                        const auto result = T::Run(source, centers, active, &g, settings, acm, mode, backend);
                        if (mode.full && !mode.rowMajor && mode.physicalBoundary)
                        {
                            const auto key = std::make_pair(backend, 2 * int(mode.roe) + int(mode.selected));
                            if (!mode.evaluated)
                                assembled.emplace(key, result);
                            else
                            {
                                REQUIRE(assembled.count(key) == 1);
                                const auto &stored = assembled.at(key);
                                T::Check(result.diagonal, stored.diagonal, acm ? 2e-7 : 4e-11);
                                T::Check(result.action, stored.action, acm ? 2e-7 : 4e-11);
                                T::Check(result.jacobi, stored.jacobi, acm ? 2e-7 : 4e-11);
                            }
                        }
                        if (!reference)
                            reference = result;
                        else
                        {
                            T::Check(result.diagonal, reference->diagonal, acm ? 2e-7 : 4e-11);
                            T::Check(result.action, reference->action, acm ? 2e-7 : 4e-11);
                            T::Check(result.jacobi, reference->jacobi, acm ? 2e-7 : 4e-11);
                        }
                    }
                }
            }
        }
    }
    template <int dim>
    void Paired()
    {
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        for (bool rotated : {false, true})
        {
            INFO("implicit paired dimension=", dim, ", rotated=", rotated);
            T::Fixture<dim> fixture(false, T::Solid::Low, 0, rotated, false, 2,
                                    rotated ? T::D::SfcOrdering::Hilbert : T::D::SfcOrdering::Morton);
            const auto &g = fixture.geometry;
            if (!rotated && mpi.size > 1)
            {
                CHECK(T::Global(g.ownedHoleGhostActive) > 0);
                CHECK(T::Global(g.physical.owned > 0 && T::ActiveCount(g) == 0) > 0);
            }
            const auto treeCenters = OwnedCenters(g, false), uCenters = OwnedCenters(g, true);
            const std::vector<uint8_t> active(g.active.begin(), g.active.begin() + g.physical.owned), uActive(uCenters.size(), 1);
            const T::C::PreparedDomainGeometry tree(fixture.space, fixture.mask), unstructured(T::ActiveBoxes(fixture));
            for (bool acm : {false, true})
            {
                const auto settings = T::Settings(g, acm);
                for (const auto mode : T::Modes(acm))
                    for (int backend = 0; backend < 3; ++backend)
                    {
                        const auto actual = T::Run(tree, treeCenters, active, &g, settings, acm, mode, backend);
                        const auto expected = T::Run(unstructured, uCenters, uActive, nullptr, settings, acm, mode, backend);
                        const double tolerance = acm ? 2e-7 : 4e-11;
                        T::Check(ActiveRows(actual.diagonal, g), expected.diagonal, tolerance);
                        T::Check(ActiveRows(actual.action, g), expected.action, tolerance);
                        T::Check(ActiveRows(actual.jacobi, g), expected.jacobi, tolerance);
                    }
            }
        }
    }
}

TEST_CASE("Cartesian implicit adaptive solids satisfy scalar flux oracles and Roe operator parity")
{
    Adaptive<2>();
    Adaptive<3>();
}
TEST_CASE("Cartesian implicit matrices pair real unstructured active domains on CPU and CUDA")
{
    Paired<2>();
    Paired<3>();
}
