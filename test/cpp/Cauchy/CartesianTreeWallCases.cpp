#include "CartesianTreeCellFixture.hpp"
#include "Geom/Boundary/PreparedBoundaryQueries.hpp"
#include "Geom/Quadratures/Quadrature.hpp"

namespace
{
    namespace T = CartesianTreeCellTest;
    template <int dim>
    void WallSamples(bool adaptive, bool centerSamples, bool replace, bool halfMax)
    {
        T::Fixture<dim> fixture(adaptive, T::Solid::None);
        DNDS::CFV::FiniteVolumeMetricOptions options;
        options.integrationOrder = options.faceIntegrationOrder = 3;
        auto &wall = options.wallDistance.emplace();
        wall.integrationOrder = 3;
        wall.wallZones = {7, 9}; // lower x and y sides of the represented box
        wall.minimumDistance = 1e-10;
        wall.retainFirstLayer = true;
        wall.centerQuadratureSamples = centerSamples;
        wall.replaceFirstLayerSamples = replace;
        wall.firstLayerMethod = halfMax ? DNDS::CFV::FirstLayerWallDistance::HalfMaxNodal : DNDS::CFV::FirstLayerWallDistance::CellCenter;
        const auto plan = DNDS::CFV::FiniteVolumePlan::ConstructMetrics(fixture.space, fixture.mask, options);
        REQUIRE(plan.WallDistance());
        const auto &g = fixture.geometry.physical;
        const DNDS::Geom::Elem::Quadrature rule(DNDS::Geom::Elem::Element{dim == 2 ? DNDS::Geom::Elem::Quad4 : DNDS::Geom::Elem::Hex8}, 3);
        T::Matrix expected(g.owned, rule.GetNumPoints()), means(g.owned, 1);
        for (T::I cell = 0; cell < g.owned; ++cell)
        {
            std::array<double, 1 << dim> distances{};
            for (unsigned corner = 0; corner < distances.size(); ++corner)
            {
                T::Point point = g.centers[size_t(cell)];
                for (int axis = 0; axis < dim; ++axis)
                    point += ((corner >> axis) & 1u ? .5 : -.5) * g.side[size_t(cell)] * g.axes.col(axis);
                distances[corner] = std::min(std::abs(point[0] + .6), std::abs(point[1] + .6));
            }
            const auto interpolate = [&](const T::Point &reference)
            {
                double value = 0;
                for (unsigned corner = 0; corner < distances.size(); ++corner)
                {
                    double weight = 1;
                    for (int axis = 0; axis < dim; ++axis)
                        weight *= .5 * (1 + ((corner >> axis) & 1u ? 1 : -1) * reference[axis]);
                    value += weight * distances[corner];
                }
                return std::max(wall.minimumDistance, value);
            };
            const bool first = std::any_of(g.cells[size_t(cell)].begin(), g.cells[size_t(cell)].end(), [](const auto &face)
                                           { return face.other == DNDS::UnInitIndex && (face.zone == 7 || face.zone == 9); });
            const double center = interpolate(T::Point::Zero());
            const double layer = halfMax ? std::max(wall.minimumDistance, .5 * *std::max_element(distances.begin(), distances.end())) : center;
            for (int q = 0; q < rule.GetNumPoints(); ++q)
                expected(cell, q) = centerSamples ? center : first && replace ? layer
                                                                              : interpolate(std::get<0>(rule.GetQuadraturePointInfo(q)));
            means(cell, 0) = first && replace ? layer : expected.row(cell).mean();
        }
        for (int backend = 0; backend < 2; ++backend)
        {
            const auto device = backend ? T::TestDevice() : T::R::Device::Host();
            const T::R::ExecutionContext context{device, nullptr};
            const auto samples = plan.WallDistance()->Placed(device, context);
            const auto values = samples.CellValues().To(T::R::Device::Host(), context);
            const auto mean = samples.CellMeans().To(T::R::Device::Host(), context);
            const auto read = values.Read(), meanRead = mean.Read();
            for (T::I cell = 0; cell < g.owned; ++cell)
            {
                CHECK(meanRead.View()(cell, 0) == doctest::Approx(means(cell, 0)).epsilon(2e-12));
                for (int q = 0; q < rule.GetNumPoints(); ++q)
                    CHECK(read.View()(cell * rule.GetNumPoints() + q, 0) == doctest::Approx(expected(cell, q)).epsilon(2e-12));
            }
        }
        // The wall cache has uniform sample addressing, not O(N) prefixes.
        CHECK_THROWS(plan.WallDistance()->CellOffsets());
        CHECK_THROWS(plan.WallDistance()->FaceOffsets());
    }
}

TEST_CASE("Cartesian RANS wall samples preserve nodal interpolation and first-layer policy")
{
    for (bool adaptive : {false, true})
        for (bool center : {false, true})
            for (bool replace : {false, true})
                for (bool half : {false, true})
                {
                    WallSamples<2>(adaptive, center, replace, half);
                    WallSamples<3>(adaptive, center, replace, half);
                }
}

TEST_CASE("Owned open patch union supports distributed nearest queries and rejects classification")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    const auto communication = T::R::CommunicationContext::Duplicate(mpi.comm);
    T::R::Array<double> coordinates(T::R::RowLayout::Dense(mpi.rank == 0 ? 1 : 0, 6));
    if (mpi.rank == 0)
    {
        auto write = coordinates.Write();
        for (int j = 0; j < 6; ++j)
            write.View()(0, j) = 0;
        write.View()(0, 3) = 1;
    }
    const auto surface = T::G::BoundaryGeometry::FromOwnedPatchUnion(2, coordinates, communication);
    CHECK_FALSE(surface.SupportsClassification());
    CHECK(surface.GlobalPrimitiveCount() == 1);
    const auto query = T::G::PreparedBoundaryQueries::Prepare(surface, communication);
    const auto point = T::G::ElementsGeometry::GeometryPoint::FromCoordinates(T::Point(.25, .5, 0));
    const auto closest = query.NearestWithin({{0, point, 1}});
    REQUIRE(closest.size() == 1);
    REQUIRE(closest[0]);
    CHECK(closest[0]->closest.Distance().Contains(.5));
    CHECK_THROWS(query.ClassifyPoints({{0, point, 0}}));
    CHECK_NOTHROW(query.NearestWithin({{0, point, 1}}));
}
