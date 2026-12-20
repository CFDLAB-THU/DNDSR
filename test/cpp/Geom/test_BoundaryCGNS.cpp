#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Geom/IO/BoundaryCGNS.hpp"
#include <cgnslib.h>
#include <array>
#include <cmath>
#include <limits>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <unistd.h>

namespace G = DNDS::Geom;
using I = DNDS::index;
using Point = std::array<double, 3>;

namespace
{
    void CG(int result)
    {
        if (result != CG_OK)
            throw std::runtime_error(cg_get_error());
    }
    struct File
    {
        int value = -1;
        ~File()
        {
            if (value >= 0)
                cg_close(value);
        }
    };
    enum class Kind
    {
        Lines,
        ReversedLines,
        OpenLines,
        VertexBC,
        P2,
        InvalidNode,
        TriShell,
        WarpedQuads,
        RoundedQuad,
        TinyShell
    };

    void WriteFixture(const std::string &path, Kind kind)
    {
        File file;
        CG(cg_open(path.c_str(), CG_MODE_WRITE, &file.value));
        const bool shell = kind == Kind::TriShell || kind == Kind::WarpedQuads ||
                           kind == Kind::RoundedQuad || kind == Kind::TinyShell;
        const int dimension = shell ? 3 : 2;
        int base;
        CG(cg_base_write(file.value, "Boundary", dimension - 1, dimension, &base));
        auto zone = [&](const char *name, const std::vector<Point> &points, ElementType_t type,
                        const std::vector<cgsize_t> &connectivity, int nodeCount,
                        const std::vector<std::pair<std::string, std::array<cgsize_t, 2>>> &bcs)
        {
            const cgsize_t cells = cgsize_t(connectivity.size() / size_t(nodeCount));
            const cgsize_t sizes[]{cgsize_t(points.size()), cells, 0};
            int z, coordinate, section;
            CG(cg_zone_write(file.value, base, name, sizes, Unstructured, &z));
            const char *names[]{"CoordinateX", "CoordinateY", "CoordinateZ"};
            for (int axis = 0; axis < dimension; ++axis)
            {
                std::vector<double> values;
                for (const auto &point : points)
                    values.push_back(point[axis]);
                CG(cg_coord_write(file.value, base, z, RealDouble, names[axis], values.data(), &coordinate));
            }
            CG(cg_section_write(file.value, base, z, "Elements", type, 1, cells, 0, connectivity.data(), &section));
            for (const auto &bc : bcs)
            {
                int id;
                if (bc.first == "WallA")
                {
                    std::vector<cgsize_t> list;
                    for (cgsize_t cell = bc.second[0]; cell <= bc.second[1]; ++cell)
                        list.push_back(cell);
                    CG(cg_boco_write(file.value, base, z, bc.first.c_str(), BCWall, PointList, cgsize_t(list.size()), list.data(), &id));
                }
                else
                    CG(cg_boco_write(file.value, base, z, bc.first.c_str(), BCWall, PointRange, 2, bc.second.data(), &id));
                CG(cg_boco_gridlocation_write(file.value, base, z, id, kind == Kind::VertexBC ? Vertex : CellCenter));
            }
        };
        if (kind == Kind::TriShell || kind == Kind::TinyShell)
        {
            std::vector<Point> points{{0, 0, 3}, {1, 0, 3}, {0, 1, 3}, {0, 0, 4}};
            if (kind == Kind::TinyShell)
                for (auto &point : points)
                    for (auto &coordinate : point)
                        coordinate *= 1e-110;
            zone("Shell", points, TRI_3,
                 {1, 3, 2, 1, 2, 4, 1, 4, 3, 2, 3, 4}, 3, {{"WallA", {1, 2}}, {"WallB", {3, 4}}});
            return;
        }
        if (kind == Kind::RoundedQuad)
        {
            const double c = 1e6, next = std::nextafter(c, std::numeric_limits<double>::infinity());
            zone("Patch", {{c, c, c}, {c + 1, c, c}, {c + 1, c + 1, next}, {c, c + 1, c}},
                 QUAD_4, {1, 2, 3, 4}, 4, {});
            return;
        }
        if (kind == Kind::WarpedQuads)
        {
            zone("Shell", {{0, 0, 3}, {1, 0, 3}, {1, 1, 3}, {0, 1, 3}, {0, 0, 4}, {1, 0, 4}, {1, 1, 4.4}, {0, 1, 4}}, QUAD_4,
                 {1, 4, 3, 2, 5, 6, 7, 8, 1, 2, 6, 5, 2, 3, 7, 6, 3, 4, 8, 7, 4, 1, 5, 8}, 4,
                 {{"WallA", {1, 3}}, {"WallB", {4, 6}}});
            return;
        }
        if (kind == Kind::P2)
        {
            zone("HigherOrder", {{0, 0, 0}, {1, 0, 0}, {0.5, 0, 0}}, BAR_3, {1, 2, 3}, 3, {});
            return;
        }
        const std::vector<Point> square{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}};
        const bool reverse = kind == Kind::ReversedLines;
        zone("LowerRight", square, BAR_2, kind == Kind::InvalidNode ? std::vector<cgsize_t>{1, 5, 2, 3} : reverse ? std::vector<cgsize_t>{2, 1, 3, 2}
                                                                                                                  : std::vector<cgsize_t>{1, 2, 2, 3},
             2, {{"WallA", {1, 2}}});
        zone("UpperLeft", square, BAR_2, kind == Kind::OpenLines ? std::vector<cgsize_t>{3, 4} : reverse ? std::vector<cgsize_t>{4, 3, 1, 4}
                                                                                                         : std::vector<cgsize_t>{3, 4, 4, 1},
             2, {{"WallB", {1, kind == Kind::OpenLines ? 1 : 2}}});
        // Deliberately open geometry, retained and labeled but never an
        // implicit solid. Repeated section short names exercise ambiguity.
        zone("Auxiliary", {{4, 0, 0}, {5, 0, 0}}, BAR_2, {1, 2}, 2, {{"Far", {1, 1}}});
    }

    struct Fixture
    {
        DNDS::MPIInfo mpi;
        std::string path;
        Fixture(DNDS::MPIInfo mpiIn, Kind kind) : mpi(mpiIn)
        {
            long long pid = getpid();
            MPI_Bcast(&pid, 1, MPI_LONG_LONG, 0, mpi.comm);
            path = (std::filesystem::temp_directory_path() /
                    ("dndsr-boundary-cgns-" + std::to_string(pid) + "-" + std::to_string(int(kind)) + ".cgns"))
                       .string();
            int ready = 1;
            if (mpi.rank == 0)
                try
                {
                    WriteFixture(path, kind);
                }
                catch (const std::exception &error)
                {
                    INFO(error.what());
                    CHECK(false);
                    ready = 0;
                }
            MPI_Bcast(&ready, 1, MPI_INT, 0, mpi.comm);
            REQUIRE(ready == 1);
        }
        ~Fixture()
        {
            MPI_Barrier(mpi.comm);
            if (mpi.rank == 0)
                std::filesystem::remove(path);
        }
    };
    G::BoundaryCGNSOptions Options(DNDS::MPIInfo mpi, int dimension = 2)
    {
        G::BoundaryCGNSOptions options;
        options.physicalDimension = dimension;
        options.readerRank = mpi.size - 1;
        options.walls = {{23, "closed-body", {{-1, "WallA"}, {-1, "WallB"}}}};
        return options;
    }
    void CheckPartition(const G::BoundaryGeometry &geometry, DNDS::MPIInfo mpi, const G::BoundaryCGNSOptions &options)
    {
        const I count = geometry.GlobalPrimitiveCount();
        const I local = options.distribution == G::BoundaryDistribution::ReaderOwned ? (mpi.rank == options.readerRank ? count : 0) : count / mpi.size + (mpi.rank < count % mpi.size);
        const I begin = options.distribution == G::BoundaryDistribution::ReaderOwned ? 0 : (count / mpi.size) * mpi.rank + std::min(I(mpi.rank), count % mpi.size);
        CHECK(geometry.Size() == local);
        for (I row = 0; row < geometry.Size(); ++row)
        {
            CHECK(geometry.Primitive(row).id == begin + row);
            CHECK(geometry.Geometry(row).Coordinates().allFinite());
        }
        I sum = geometry.Size();
        MPI_Allreduce(MPI_IN_PLACE, &sum, 1, DNDS::DNDS_MPI_INDEX, MPI_SUM, mpi.comm);
        CHECK(sum == count);
    }
}

TEST_CASE("Bare CGNS line patches form one body and retain unselected BC geometry")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    Fixture fixture(mpi, Kind::Lines);
    auto options = Options(mpi);
    for (auto distribution : {G::BoundaryDistribution::Even, G::BoundaryDistribution::ReaderOwned})
    {
        options.distribution = distribution;
        const auto geometry = G::ReadBoundaryCGNS(mpi, fixture.path, options);
        CheckPartition(geometry, mpi, options);
        REQUIRE(geometry.IsDistributed());
        REQUIRE(geometry.DistributionContext());
        CHECK_NOTHROW(geometry.ValidateDistributedFor(*geometry.DistributionContext()));
        const auto congruent = DNDS::Runtime::CommunicationContext::Duplicate(mpi.comm);
        CHECK_NOTHROW(geometry.ValidateDistributedFor(*congruent));
        const auto alias = geometry;
        CHECK(alias.Publication() == geometry.Publication());
        if (mpi.size > 1)
        {
            const auto self = DNDS::Runtime::CommunicationContext::Duplicate(MPI_COMM_SELF);
            CHECK_THROWS(geometry.ValidateDistributedFor(*self));
            MPI_Comm reversed = MPI_COMM_NULL;
            DNDS_check_throw_info(MPI_Comm_split(mpi.comm, 0, mpi.size - 1 - mpi.rank, &reversed) == MPI_SUCCESS,
                                  "boundary provenance test communicator split failed");
            const auto reordered = DNDS::Runtime::CommunicationContext::Adopt(reversed);
            CHECK_THROWS(geometry.ValidateDistributedFor(*reordered));
        }
        CHECK(geometry.PhysicalDimension() == 2);
        CHECK(geometry.GlobalSourceElementCount() == 5);
        CHECK(geometry.GlobalPrimitiveCount() == 5);
        REQUIRE(geometry.Bodies().size() == 1);
        const auto &body = geometry.Bodies()[0];
        CHECK(body.id == 23);
        CHECK(body.primitives == 4);
        CHECK(body.components == 1);
        CHECK(body.orientation == 1);
        CHECK(body.componentMeasure == doctest::Approx(1));
        CHECK(body.selectedLabels.size() == 2);
        for (I row = 0; row < geometry.Size(); ++row)
        {
            const auto primitive = geometry.Primitive(row);
            const auto &bc = geometry.Labels()[size_t(primitive.boundaryLabel)];
            CHECK(primitive.sourceType == G::Elem::Line2);
            CHECK(primitive.piece == 0);
            CHECK(primitive.bodyId == (bc.name == "Far" ? -1 : 23));
            CHECK(geometry.RepresentationError(row) == 0);
            CHECK(geometry.Geometry(row).Coordinates().row(2).isZero());
        }
        auto mutableAlias = geometry.Coordinates();
        CHECK_THROWS(mutableAlias.Write());
        if (mpi.rank == options.readerRank)
        {
            CHECK_NOTHROW([&]
                          {
            const auto serial = G::ReadBoundaryCGNSSerial(fixture.path, 2, options.walls);
            CHECK_FALSE(serial.IsDistributed());
            CHECK_FALSE(serial.DistributionContext());
            CHECK_THROWS(serial.ValidateDistributedFor(*geometry.DistributionContext()));
            CHECK(serial.Publication() != geometry.Publication());
            CHECK(serial.Size() == 5);
            CHECK(serial.Labels().size() == geometry.Labels().size());
            for (size_t label = 0; label < serial.Labels().size(); ++label)
            {
                CHECK(serial.Labels()[label].id == geometry.Labels()[label].id);
                CHECK(serial.Labels()[label].path == geometry.Labels()[label].path);
            } }());
        }
    }
    options.distribution = G::BoundaryDistribution::Even;
    options.walls.clear();
    const auto noWalls = G::ReadBoundaryCGNS(mpi, fixture.path, options);
    CHECK(noWalls.Bodies().empty());
    for (I row = 0; row < noWalls.Size(); ++row)
        CHECK(noWalls.Primitive(row).bodyId == -1);
    // The catalog resolves the same body with stable IDs or full paths.
    G::BoundaryWallSelection explicitBody{23, "closed-body", {}};
    for (const auto &label : noWalls.Labels())
        if (label.name == "WallA")
            explicitBody.patches.push_back({label.id, ""});
        else if (label.name == "WallB")
            explicitBody.patches.push_back({-1, label.path});
    options.walls.push_back(explicitBody);
    CHECK(G::ReadBoundaryCGNS(mpi, fixture.path, options).Bodies()[0].componentMeasure == doctest::Approx(1));
}

TEST_CASE("Bare CGNS shell preserves nonzero Z and represents Quad4 with four center-fan pieces")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    for (auto kind : {Kind::TriShell, Kind::WarpedQuads})
    {
        Fixture fixture(mpi, kind);
        const auto options = Options(mpi, 3);
        const auto geometry = G::ReadBoundaryCGNS(mpi, fixture.path, options);
        CheckPartition(geometry, mpi, options);
        REQUIRE(geometry.Bodies().size() == 1);
        CHECK(geometry.Bodies()[0].orientation == 1);
        CHECK(geometry.Bodies()[0].components == 1);
        CHECK(geometry.Bodies()[0].componentMeasure == doctest::Approx(kind == Kind::TriShell ? 1. / 6 : 1.1));
        CHECK(geometry.GlobalSourceElementCount() == (kind == Kind::TriShell ? 4 : 6));
        CHECK(geometry.GlobalPrimitiveCount() == (kind == Kind::TriShell ? 4 : 24));
        for (I row = 0; row < geometry.Size(); ++row)
        {
            const auto primitive = geometry.Primitive(row);
            const auto coordinates = geometry.Geometry(row).Coordinates();
            CHECK(geometry.Geometry(row).Type() == G::Elem::Tri3);
            CHECK(coordinates.row(2).minCoeff() >= 3);
            CHECK(primitive.bodyId == 23);
            CHECK(primitive.boundaryLabel >= 0);
            if (kind == Kind::WarpedQuads)
            {
                CHECK(primitive.sourceType == G::Elem::Quad4);
                CHECK(primitive.piece >= 0);
                CHECK(primitive.piece < 4);
                if (primitive.sourceElement == 2)
                {
                    CHECK(coordinates.col(2).x() == doctest::Approx(0.5));
                    CHECK(coordinates.col(2).y() == doctest::Approx(0.5));
                    CHECK(coordinates.col(2).z() == doctest::Approx(4.1));
                    CHECK(geometry.RepresentationError(row) >= 0.4 / 16);
                    CHECK(geometry.RepresentationError(row) < 0.026);
                    // Independent bilinear/fan samples on the reference
                    // triangle verify the stored uniform source discrepancy.
                    const std::array<G::tPoint, 4> corners{{{0, 0, 4}, {1, 0, 4}, {1, 1, 4.4}, {0, 1, 4}}};
                    const std::array<std::array<double, 2>, 4> uv{{{0, 0}, {1, 0}, {1, 1}, {0, 1}}};
                    for (int a = 0; a <= 8; ++a)
                        for (int b = 0; b <= 8 - a; ++b)
                        {
                            const double w0 = a / 8., w1 = b / 8., wc = 1 - w0 - w1;
                            const int p = int(primitive.piece), next = (p + 1) % 4;
                            const double u = w0 * uv[p][0] + w1 * uv[next][0] + wc * 0.5;
                            const double v = w0 * uv[p][1] + w1 * uv[next][1] + wc * 0.5;
                            const G::tPoint source = (1 - u) * (1 - v) * corners[0] + u * (1 - v) * corners[1] + u * v * corners[2] + (1 - u) * v * corners[3];
                            const G::tPoint represented = w0 * coordinates.col(0) + w1 * coordinates.col(1) + wc * coordinates.col(2);
                            CHECK((source - represented).norm() <= geometry.RepresentationError(row) + 2e-15);
                        }
                }
            }
        }
    }
}

TEST_CASE("Bare CGNS exact boundary arithmetic retains tiny orientation and midpoint error")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    {
        Fixture fixture(mpi, Kind::TinyShell);
        const auto geometry = G::ReadBoundaryCGNS(mpi, fixture.path, Options(mpi, 3));
        REQUIRE(geometry.Bodies().size() == 1);
        CHECK(geometry.Bodies()[0].orientation == 1);
        CHECK(geometry.Bodies()[0].componentMeasure == std::numeric_limits<double>::denorm_min());
        CHECK(geometry.GlobalPrimitiveCount() == 4);
        for (I row = 0; row < geometry.Size(); ++row)
            CHECK(geometry.RepresentationError(row) == 0);
    }
    {
        Fixture fixture(mpi, Kind::RoundedQuad);
        auto options = Options(mpi, 3);
        options.walls.clear();
        const auto geometry = G::ReadBoundaryCGNS(mpi, fixture.path, options);
        CHECK(geometry.GlobalPrimitiveCount() == 4);
        const double c = 1e6, ulp = std::nextafter(c, std::numeric_limits<double>::infinity()) - c;
        // These dyadic quantities are exact: bilinear center rounds down by
        // ulp/4, and the center-fan parametric discrepancy is ulp/16.
        for (I row = 0; row < geometry.Size(); ++row)
        {
            CHECK(geometry.Geometry(row).Coordinates()(2, 2) == c);
            CHECK(geometry.RepresentationError(row) >= 5 * ulp / 16);
            CHECK(geometry.RepresentationError(row) <= std::nextafter(5 * ulp / 16, INFINITY));
        }
    }
}

TEST_CASE("Bare CGNS explicit selection and collective failures recover without changing wall meaning")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    Fixture fixture(mpi, Kind::Lines);
    const auto options = Options(mpi);
    CHECK_THROWS(G::ReadBoundaryCGNS(mpi, fixture.path + ".missing", options));
    for (const std::string selection : {"absent", "Elements", "Far"})
    {
        auto invalid = options;
        invalid.walls[0].patches = {{-1, selection}};
        CHECK_THROWS(G::ReadBoundaryCGNS(mpi, fixture.path, invalid));
    }
    auto invalid = options;
    invalid.walls[0].patches = {{999999, ""}};
    CHECK_THROWS(G::ReadBoundaryCGNS(mpi, fixture.path, invalid));
    invalid = options;
    invalid.walls.push_back({24, "overlapping-selection", invalid.walls[0].patches});
    CHECK_THROWS(G::ReadBoundaryCGNS(mpi, fixture.path, invalid));
    invalid = options;
    invalid.walls[0].patches = {{-1, "WallA"}};
    CHECK_THROWS(G::ReadBoundaryCGNS(mpi, fixture.path, invalid));
    if (mpi.size > 1)
    {
        CHECK_THROWS(G::ReadBoundaryCGNS(mpi, fixture.path + (mpi.rank == 0 ? ".mismatch" : ""), options));
        invalid = options;
        invalid.readerRank = mpi.rank == 0 ? 0 : mpi.size - 1;
        CHECK_THROWS(G::ReadBoundaryCGNS(mpi, fixture.path, invalid));
    }
    CHECK(G::ReadBoundaryCGNS(mpi, fixture.path, options).GlobalPrimitiveCount() == 5);
}

TEST_CASE("Bare CGNS rejects unsupported and malformed input while reversed orientation remains bounded")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    const auto options = Options(mpi);
    for (auto kind : {Kind::P2, Kind::VertexBC, Kind::InvalidNode, Kind::OpenLines})
    {
        Fixture fixture(mpi, kind);
        CHECK_THROWS(G::ReadBoundaryCGNS(mpi, fixture.path, options));
        if (kind == Kind::OpenLines)
        {
            auto importOnly = options;
            importOnly.walls.clear();
            CHECK(G::ReadBoundaryCGNS(mpi, fixture.path, importOnly).Bodies().empty());
        }
    }
    Fixture reversed(mpi, Kind::ReversedLines);
    const auto geometry = G::ReadBoundaryCGNS(mpi, reversed.path, options);
    REQUIRE(geometry.Bodies().size() == 1);
    CHECK(geometry.Bodies()[0].orientation == -1);
    CHECK(geometry.Bodies()[0].componentMeasure == doctest::Approx(1));
    CHECK(geometry.Bodies()[0].lower.isApprox(G::tPoint(0, 0, 0)));
    CHECK(geometry.Bodies()[0].upper.isApprox(G::tPoint(1, 1, 0)));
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
