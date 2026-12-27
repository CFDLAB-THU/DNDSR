#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Geom/Boundary/PreparedBoundaryQueries.hpp"
#include "Geom/IO/BoundaryCGNS.hpp"
#include <cgnslib.h>
#include <array>
#include <cmath>
#include <filesystem>
#include <limits>
#include <unistd.h>

namespace G = DNDS::Geom;
namespace Q = DNDS::Geom::ElementsGeometry;
namespace R = DNDS::Runtime;
using I = DNDS::index;

namespace
{
    void CG(int code)
    {
        DNDS_check_throw_info(code == CG_OK, cg_get_error());
    }
    enum class Shape
    {
        Square,
        NestedAndDisconnected,
        Octahedron,
        SeparateBodies
    };
    struct Fixture
    {
        DNDS::MPIInfo mpi;
        std::string path;
        int dimension;
        Fixture(DNDS::MPIInfo communicator, Shape shape, bool reverse = false) : mpi(communicator), dimension(shape == Shape::Octahedron ? 3 : 2)
        {
            long long pid = getpid();
            MPI_Bcast(&pid, 1, MPI_LONG_LONG, 0, mpi.comm);
            path = (std::filesystem::temp_directory_path() /
                    ("dndsr-prepared-boundary-" + std::to_string(pid) + "-" + std::to_string(int(shape)) + "-" + std::to_string(reverse) + ".cgns"))
                       .string();
            R::CommunicationContext::Duplicate(mpi.comm)->LocalStage([&]
                                                                     {
                if (mpi.rank != 0)
                    return;
                std::vector<G::tPoint> points;
                std::vector<cgsize_t> cells;
                const int nodes = dimension;
                auto square = [&](double lower, double upper, double shift)
                {
                    const cgsize_t base = cgsize_t(points.size());
                    points.insert(points.end(), {{lower + shift, lower, 0}, {upper + shift, lower, 0},
                                                 {upper + shift, upper, 0}, {lower + shift, upper, 0}});
                    for (int edge = 0; edge < 4; ++edge)
                    {
                        cells.push_back(base + edge + 1);
                        cells.push_back(base + (edge + 1) % 4 + 1);
                    }
                };
                if (shape == Shape::Octahedron)
                {
                    points = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
                    for (int x : {0, 1})
                        for (int y : {2, 3})
                            for (int z : {4, 5})
                            {
                                std::array<cgsize_t, 3> triangle{cgsize_t(x + 1), cgsize_t(y + 1), cgsize_t(z + 1)};
                                if (((x == 1) + (y == 3) + (z == 5)) % 2)
                                    std::swap(triangle[1], triangle[2]);
                                cells.insert(cells.end(), triangle.begin(), triangle.end());
                            }
                }
                else if (shape == Shape::Square)
                    square(0, 1, 0);
                else if (shape == Shape::SeparateBodies)
                {
                    square(0, 1, 0);
                    square(0, 1, 3);
                }
                else
                {
                    square(-2, 2, 0);
                    square(-1, 1, 0);
                    square(0, 1, 4);
                }
                if (reverse)
                    for (size_t row = 0; row < cells.size(); row += size_t(nodes))
                        std::swap(cells[row], cells[row + 1]);
                int file = -1;
                CG(cg_open(path.c_str(), CG_MODE_WRITE, &file));
                try
                {
                    int base, zone, coordinate, section, bc;
                    CG(cg_base_write(file, "Boundary", dimension - 1, dimension, &base));
                    const cgsize_t sizes[]{cgsize_t(points.size()), cgsize_t(cells.size() / size_t(nodes)), 0};
                    CG(cg_zone_write(file, base, "Closed", sizes, Unstructured, &zone));
                    const char *names[]{"CoordinateX", "CoordinateY", "CoordinateZ"};
                    for (int axis = 0; axis < dimension; ++axis)
                    {
                        std::vector<double> values;
                        for (const auto &point : points)
                            values.push_back(point[axis]);
                        CG(cg_coord_write(file, base, zone, RealDouble, names[axis], values.data(), &coordinate));
                    }
                    CG(cg_section_write(file, base, zone, "Elements", dimension == 2 ? BAR_2 : TRI_3,
                        1, sizes[1], 0, cells.data(), &section));
                    if (shape == Shape::SeparateBodies)
                    {
                        const cgsize_t first[]{1, 4}, second[]{5, 8};
                        CG(cg_boco_write(file, base, zone, "First", BCWall, PointRange, 2, first, &bc));
                        CG(cg_boco_gridlocation_write(file, base, zone, bc, CellCenter));
                        CG(cg_boco_write(file, base, zone, "Second", BCWall, PointRange, 2, second, &bc));
                        CG(cg_boco_gridlocation_write(file, base, zone, bc, CellCenter));
                    }
                    else
                    {
                        const cgsize_t range[]{1, sizes[1]};
                        CG(cg_boco_write(file, base, zone, "Wall", BCWall, PointRange, 2, range, &bc));
                        CG(cg_boco_gridlocation_write(file, base, zone, bc, CellCenter));
                    }
                    CG(cg_close(file));
                    file = -1;
                }
                catch (...)
                {
                    if (file >= 0)
                        cg_close(file);
                    throw;
                } });
        }
        ~Fixture()
        {
            MPI_Barrier(mpi.comm);
            if (mpi.rank == 0)
                std::filesystem::remove(path);
        }
        G::BoundaryCGNSOptions Options(G::BoundaryDistribution distribution) const
        {
            G::BoundaryCGNSOptions result;
            result.physicalDimension = dimension;
            result.readerRank = mpi.size - 1;
            result.distribution = distribution;
            result.walls = {{23, "body", {{-1, "Wall"}}}};
            return result;
        }
    };
    Q::GeometryPoint Point(double x, double y, double z = 0)
    {
        return Q::GeometryPoint::FromCoordinates({x, y, z});
    }
    void CheckBounds(const G::BoundaryQueryCounters &counts, const G::BoundaryQuerySettings &settings)
    {
        CHECK(counts.peakPendingRequests <= settings.maximumRequestsPerRound);
        CHECK(counts.peakReceivedRequests <= settings.maximumRequestsPerRound);
        CHECK(counts.peakPointBytes <= settings.maximumRequestsPerRound * settings.maximumPointBytes);
        CHECK(counts.peakWinnerFetchRows <= settings.maximumRequestsPerRound);
        CHECK(counts.peakServedWinnerRows <= settings.maximumRequestsPerRound);
    }
}

TEST_CASE("Batched boundary workers preserve exact ties, parity and request counts")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    Fixture fixture(mpi, Shape::Square);
    const auto source = G::ReadBoundaryCGNS(mpi, fixture.path, fixture.Options(G::BoundaryDistribution::ReaderOwned));
    for (auto backend : {G::BoundingBoxBackend::Native, G::BoundingBoxBackend::CGAL})
    {
        G::BoundaryQuerySettings settings;
        settings.localIndex = backend;
        const auto prepared = G::PreparedBoundaryQueries::Prepare(source, source.DistributionContext(), settings);
        // All geometric work belongs to the reader. Only the last rank
        // originates queries, including when it has no local geometry.
        const size_t rows = mpi.rank == mpi.size - 1 ? 137 : 0;
        const auto sample = Point(.5, .5);
        G::BoundaryQueryCounters one, many;
        const auto first = prepared.NearestWithin(std::vector<G::BoundaryNearestQuery>(rows ? 1 : 0, {23, sample, 1}), &one);
        const auto hits = prepared.NearestWithin(std::vector<G::BoundaryNearestQuery>(rows, {23, sample, 1}), &many);
        CheckBounds(many, settings);
        CHECK(many.localCandidates == 137 * one.localCandidates);
        CHECK(many.exactPrimitiveTests == 137 * one.exactPrimitiveTests);
        REQUIRE(hits.size() == rows);
        if (rows)
        {
            REQUIRE(first.front());
            for (const auto &hit : hits)
            {
                REQUIRE(hit);
                CHECK(hit->primitive.id == first.front()->primitive.id);
                CHECK(hit->closest.Point().CanonicalEncoding() == "1/2\n0\n0\n");
            }
        }
        const auto sides = prepared.ClassifyPoints(std::vector<G::BoundaryPointQuery>(rows, {23, sample, 0}), &many);
        CheckBounds(many, settings);
        CHECK(sides == std::vector<G::BoundaryPointRelation>(rows, G::BoundaryPointRelation::Inside));
    }
}

TEST_CASE("Prepared boundary bounded collectives retain exact square decisions and nearest ties")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    for (bool reverse : {false, true})
    {
        Fixture fixture(mpi, Shape::Square, reverse);
        for (auto distribution : {G::BoundaryDistribution::Even, G::BoundaryDistribution::ReaderOwned})
        {
            const auto source = G::ReadBoundaryCGNS(mpi, fixture.path, fixture.Options(distribution));
            for (auto backend : {G::BoundingBoxBackend::Native, G::BoundingBoxBackend::CGAL})
            {
                G::BoundaryQuerySettings settings;
                settings.maximumRequestsPerRound = 1;
                settings.localIndex = backend;
                const auto prepared = G::PreparedBoundaryQueries::Prepare(source, source.DistributionContext(), settings);
                CHECK_NOTHROW(prepared.ValidateFor(source));
                CHECK(prepared.Source().Publication() == source.Publication());
                std::vector<G::BoundaryPointQuery> queries;
                std::vector<G::BoundaryPointRelation> expected;
                // Every rank issues work: reader-owned geometry exercises the
                // P-to-one receive bound, including an otherwise empty rank.
                for (unsigned axis = 0; axis < 2; ++axis)
                    for (int direction : {-1, 1})
                        for (const auto &sample : std::vector<std::pair<Q::GeometryPoint, G::BoundaryPointRelation>>{
                                 {Point(.5, .5), G::BoundaryPointRelation::Inside},
                                 {Point(0, .5), G::BoundaryPointRelation::Boundary},
                                 {Point(1, 1), G::BoundaryPointRelation::Boundary},
                                 {Point(2, .5), G::BoundaryPointRelation::Outside},
                                 {Q::GeometryPoint::FromCanonicalEncoding("1/3\n1/3\n0\n"), G::BoundaryPointRelation::Inside}})
                        {
                            queries.push_back({23, sample.first, axis, direction});
                            expected.push_back(sample.second);
                        }
                G::BoundaryQueryCounters counts;
                CHECK(prepared.ClassifyPoints(queries, &counts) == expected);
                CheckBounds(counts, settings);
                CHECK(counts.rounds > 1);
                const auto nearest = prepared.NearestWithin({{23, Point(.5, .5), .5}, {23, Point(.5, .5), std::nextafter(.5, 0.)}, {23, Point(0, 0), 0}, {23, Point(2, .5), 1}, {23, Point(2, .5), .99}}, &counts);
                REQUIRE(nearest.size() == 5);
                REQUIRE(nearest[0]);
                CHECK(nearest[0]->primitive.id == 0);
                CHECK(nearest[0]->closest.Point().CanonicalEncoding() == "1/2\n0\n0\n");
                CHECK(nearest[0]->representationError == 0);
                CHECK_FALSE(nearest[1]);
                REQUIRE(nearest[2]);
                CHECK(nearest[2]->primitive.id == 0);
                CHECK(nearest[2]->closest.WithinDistance(0));
                REQUIRE(nearest[3]);
                CHECK(nearest[3]->closest.Point().CanonicalEncoding() == "1\n1/2\n0\n");
                CHECK_FALSE(nearest[4]);
                CheckBounds(counts, settings);
                CHECK(counts.rounds > 1);
            }
        }
    }
}

TEST_CASE("Prepared boundary even odd handles cavities disconnected components and exact ray vertices")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    for (bool reverse : {false, true})
        for (auto shape : {Shape::NestedAndDisconnected, Shape::Octahedron})
        {
            Fixture fixture(mpi, shape, reverse);
            const auto source = G::ReadBoundaryCGNS(mpi, fixture.path, fixture.Options(G::BoundaryDistribution::Even));
            G::BoundaryQuerySettings settings;
            settings.maximumRequestsPerRound = 3;
            const auto prepared = G::PreparedBoundaryQueries::Prepare(source, source.DistributionContext(), settings);
            std::vector<G::BoundaryPointQuery> queries;
            std::vector<G::BoundaryPointRelation> expected;
            // Only rank zero queries, so geometry and query ownership may be
            // wholly dislocated and all other ranks have no local results.
            if (mpi.rank == 0)
                for (unsigned axis = 0; axis < unsigned(fixture.dimension); ++axis)
                {
                    const auto samples = shape == Shape::Octahedron
                                             ? std::vector<std::pair<Q::GeometryPoint, G::BoundaryPointRelation>>{
                                                   {Point(0, 0, 0), G::BoundaryPointRelation::Inside},
                                                   {Point(.25, .25, 0), G::BoundaryPointRelation::Inside},
                                                   {Point(1, 0, 0), G::BoundaryPointRelation::Boundary},
                                                   {Point(.5, .5, 0), G::BoundaryPointRelation::Boundary},
                                                   {Point(.75, .75, 0), G::BoundaryPointRelation::Outside}}
                                             : std::vector<std::pair<Q::GeometryPoint, G::BoundaryPointRelation>>{{Point(0, 0), G::BoundaryPointRelation::Outside}, {Point(1.5, 0), G::BoundaryPointRelation::Inside}, {Point(1, 0), G::BoundaryPointRelation::Boundary}, {Point(4.5, .5), G::BoundaryPointRelation::Inside}, {Point(3, .5), G::BoundaryPointRelation::Outside}};
                    for (const auto &sample : samples)
                    {
                        queries.push_back({23, sample.first, axis});
                        expected.push_back(sample.second);
                    }
                }
            G::BoundaryQueryCounters counts;
            CHECK(prepared.ClassifyPoints(queries, &counts) == expected);
            CheckBounds(counts, settings);
            std::vector<G::BoundaryNearestQuery> nearestQueries;
            if (mpi.rank == 0 && shape == Shape::Octahedron)
                nearestQueries = {{23, Point(2, 0, 0), 1}, {23, Point(.5, .5, 0), 0}, {23, Point(0, 0, 0), .5}};
            const auto nearest = prepared.NearestWithin(nearestQueries, &counts);
            if (!nearestQueries.empty())
            {
                REQUIRE(nearest.size() == 3);
                REQUIRE(nearest[0]);
                CHECK(nearest[0]->closest.Point().CanonicalEncoding() == "1\n0\n0\n");
                CHECK(nearest[0]->closest.FeatureDimension() == 0);
                REQUIRE(nearest[1]);
                CHECK(nearest[1]->closest.FeatureDimension() == 1);
                CHECK_FALSE(nearest[2]);
            }
            else
                CHECK(nearest.empty());
            CheckBounds(counts, settings);
        }
}

TEST_CASE("Prepared boundary validates ownership payload and phase collectively and can retry")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    Fixture fixture(mpi, Shape::Square);
    const auto options = fixture.Options(G::BoundaryDistribution::ReaderOwned);
    const auto source = G::ReadBoundaryCGNS(mpi, fixture.path, options);
    const auto context = source.DistributionContext();
    G::BoundaryQuerySettings settings;
    settings.maximumRequestsPerRound = 1;
    settings.maximumPointBytes = 32;
    const auto prepared = G::PreparedBoundaryQueries::Prepare(source, context, settings);
    std::vector<G::BoundaryPointQuery> bad;
    if (mpi.rank == 0)
        bad.push_back({99, Point(.5, .5), 0});
    G::BoundaryQueryCounters unchanged;
    unchanged.rounds = 123;
    CHECK_THROWS(prepared.ClassifyPoints(bad, &unchanged));
    CHECK(unchanged.rounds == 123);
    if (mpi.rank == 0)
        bad = {{23, Point(.5, .5), 2}};
    CHECK_THROWS(prepared.ClassifyPoints(bad));
    if (mpi.rank == 0)
        bad = {{23, Q::GeometryPoint::FromCanonicalEncoding("1/100000000000000000000000000000000000000000000000003\n1/2\n0\n"), 0}};
    CHECK_THROWS(prepared.ClassifyPoints(bad));
    std::vector<G::BoundaryNearestQuery> badNearest;
    if (mpi.rank == 0)
        badNearest = {{23, Point(.5, .5), std::numeric_limits<double>::quiet_NaN()}};
    CHECK_THROWS(prepared.NearestWithin(badNearest));
    if (mpi.rank == 0)
        badNearest = {{23, Point(.5, .5), -1}};
    CHECK_THROWS(prepared.NearestWithin(badNearest));
    if (mpi.size > 1)
    {
        if (mpi.rank == 0)
            CHECK_THROWS(prepared.ClassifyPoints({}));
        else
            CHECK_THROWS(prepared.NearestWithin({}));
        auto inconsistent = settings;
        if (mpi.rank == 0)
            ++inconsistent.maximumRequestsPerRound;
        CHECK_THROWS(G::PreparedBoundaryQueries::Prepare(source, context, inconsistent));
    }
    const auto serial = G::ReadBoundaryCGNSSerial(fixture.path, 2, options.walls);
    CHECK_THROWS(G::PreparedBoundaryQueries::Prepare(serial, context, settings));
    const auto different = G::ReadBoundaryCGNS(mpi, fixture.path, options);
    CHECK_THROWS(prepared.ValidateFor(different));
    CHECK(prepared.ClassifyPoints({{23, Point(.5, .5), 0}}) ==
          std::vector<G::BoundaryPointRelation>{G::BoundaryPointRelation::Inside});
    const auto nearest = prepared.NearestWithin({{23, Point(0, 0), 0}});
    REQUIRE(nearest.size() == 1);
    REQUIRE(nearest[0]);
    CHECK(nearest[0]->closest.WithinDistance(0));
    G::BoundaryQueryCounters empty;
    CHECK(prepared.ClassifyPoints({}, &empty).empty());
    CHECK(empty.rounds == 0);
    CHECK(prepared.NearestWithin({}, &empty).empty());
    CHECK(empty.rounds == 0);
}

TEST_CASE("Prepared boundary keeps selected body identity and unselected geometry separate")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    Fixture fixture(mpi, Shape::SeparateBodies);
    auto options = fixture.Options(G::BoundaryDistribution::Even);
    options.walls = {{23, "first", {{-1, "First"}}}, {42, "second", {{-1, "Second"}}}};
    const auto source = G::ReadBoundaryCGNS(mpi, fixture.path, options);
    const auto prepared = G::PreparedBoundaryQueries::Prepare(source, source.DistributionContext());
    const auto result = prepared.ClassifyPoints({{23, Point(.5, .5), 0}, {42, Point(.5, .5), 0}, {23, Point(3.5, .5), 1}, {42, Point(3.5, .5), 1}});
    CHECK(result == std::vector<G::BoundaryPointRelation>{G::BoundaryPointRelation::Inside, G::BoundaryPointRelation::Outside,
                                                          G::BoundaryPointRelation::Outside, G::BoundaryPointRelation::Inside});
    const auto exact = Q::GeometryPoint::FromCanonicalEncoding("1/3\n1/3\n0\n");
    const auto nearest = prepared.NearestWithin({{23, exact, 1}, {42, exact, 1}});
    REQUIRE(nearest.size() == 2);
    REQUIRE(nearest[0]);
    CHECK(nearest[0]->closest.Point().CanonicalEncoding() == "1/3\n0\n0\n");
    CHECK_FALSE(nearest[1]);
    options.walls.resize(1);
    const auto selected = G::ReadBoundaryCGNS(mpi, fixture.path, options);
    const auto onlyFirst = G::PreparedBoundaryQueries::Prepare(selected, selected.DistributionContext());
    CHECK(onlyFirst.ClassifyPoints({{23, Point(3.5, .5), 0}}) ==
          std::vector<G::BoundaryPointRelation>{G::BoundaryPointRelation::Outside});
    CHECK_THROWS(onlyFirst.ClassifyPoints({{42, Point(3.5, .5), 0}}));
    options.walls.clear();
    const auto unselected = G::ReadBoundaryCGNS(mpi, fixture.path, options);
    const auto none = G::PreparedBoundaryQueries::Prepare(unselected, unselected.DistributionContext());
    CHECK(none.ClassifyPoints({}).empty());
    CHECK(none.NearestWithin({}).empty());
}

TEST_CASE("Prepared boundary owns its source and returned nearest witnesses outlive the service")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    Fixture fixture(mpi, Shape::Square);
    std::optional<G::BoundaryNearestWitness> retained;
    {
        const auto prepared = [&]
        {
            const auto source = G::ReadBoundaryCGNS(mpi, fixture.path,
                                                    fixture.Options(G::BoundaryDistribution::ReaderOwned));
            return G::PreparedBoundaryQueries::Prepare(source, source.DistributionContext());
        }();
        // The caller's import handle has gone out of scope. The prepared
        // owner must retain its immutable source and communication lifetime.
        CHECK(prepared.ClassifyPoints({{23, Point(.5, .5), 0}}) ==
              std::vector<G::BoundaryPointRelation>{G::BoundaryPointRelation::Inside});
        const auto nearest = prepared.NearestWithin({{23, Point(.5, .5), .5}});
        REQUIRE(nearest.size() == 1);
        REQUIRE(nearest[0]);
        retained = nearest[0];
    }
    // No import, prepared query owner or service context survives this scope.
    // Exact witness data and returned provenance are independent value owners.
    REQUIRE(retained);
    CHECK(retained->closest.Point().CanonicalEncoding() == "1/2\n0\n0\n");
    CHECK(retained->closest.SquaredDistance().Contains(.25));
    CHECK(retained->closest.Distance().Contains(.5));
    CHECK(retained->closest.WithinDistance(.5));
    CHECK_FALSE(retained->closest.WithinDistance(std::nextafter(.5, 0.)));
    CHECK(retained->primitive.bodyId == 23);
    CHECK(retained->primitive.id == 0);
    CHECK(retained->primitive.piece == 0);
    CHECK(retained->sourceRank == mpi.size - 1);
    CHECK(retained->sourceRow == 0);
    CHECK(retained->representationError == 0);
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    int result;
    {
        doctest::Context context(argc, argv);
        result = context.run();
    }
    MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    DNDS::MPI::Finalize();
    return result;
}
