#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Geom/IO/BoundaryCGNS.hpp"
#include "Geom/IO/BoundaryIngress.hpp"
#include "Geom/Boundary/PreparedBoundaryQueries.hpp"
#include "Geom/Cartesian/StaticMesh.hpp"
#include "Geom/Cartesian/CartesianSolidSnapshot.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"
#include <cgnslib.h>
#include <hdf5.h>
#include <nlohmann/json.hpp>
#include "DNDS/Runtime/Communication/CommunicationContext.hpp"
#include <array>
#include <cmath>
#include <limits>
#include <filesystem>
#include <functional>
#include <map>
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
        CrossingLines,
        VertexBC,
        P2,
        InvalidNode,
        TriShell,
        WarpedQuads,
        RoundedQuad,
        TinyShell,
        SymmetricLines,
        HalfLines,
        NearHalfLines,
        GapHalfLines,
        OffPlaneHalfLines,
        SymmetricTriangles,
        CrossingSymmetricTriangles
    };

    void WriteFixture(const std::string &path, Kind kind)
    {
        File file;
        CG(cg_open(path.c_str(), CG_MODE_WRITE, &file.value));
        const bool shell = kind == Kind::TriShell || kind == Kind::WarpedQuads ||
                           kind == Kind::RoundedQuad || kind == Kind::TinyShell || kind == Kind::SymmetricTriangles ||
                           kind == Kind::CrossingSymmetricTriangles;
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
        if (kind == Kind::SymmetricTriangles || kind == Kind::CrossingSymmetricTriangles)
        {
            // Octahedron, four triangles on either side of x=0.
            zone("Shell", {{1, 0, 0}, {-1, 0, 0}, {kind == Kind::CrossingSymmetricTriangles ? -.02 : 0, 1, 0}, {0, 0, 1}, {0, -1, 0}, {0, 0, -1}}, TRI_3,
                 {1, 3, 4, 1, 4, 5, 1, 5, 6, 1, 6, 3, 2, 4, 3, 2, 5, 4, 2, 6, 5, 2, 3, 6}, 3, {{"WallA", {1, 8}}});
            return;
        }
        if (kind == Kind::SymmetricLines || kind == Kind::HalfLines || kind == Kind::NearHalfLines || kind == Kind::GapHalfLines || kind == Kind::OffPlaneHalfLines)
        {
            const double seam = kind == Kind::NearHalfLines ? .005 : (kind == Kind::GapHalfLines || kind == Kind::OffPlaneHalfLines) ? .02
                                                                                                                                     : 0;
            const std::vector<Point> points{{-1, 0, 0}, {seam, -1, 0}, {1, 0, 0}, {kind == Kind::OffPlaneHalfLines ? seam : -seam, 1, 0}};
            const std::vector<cgsize_t> cells = kind == Kind::SymmetricLines ? std::vector<cgsize_t>{1, 2, 2, 3, 3, 4, 4, 1} : std::vector<cgsize_t>{2, 3, 3, 4};
            zone("Shell", points, BAR_2, cells, 2, {{"WallA", {1, cgsize_t(cells.size() / 2)}}});
            return;
        }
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
        if (kind == Kind::CrossingLines)
        {
            zone("Crossing", {{0, 0, 0}, {2, 2, 0}, {0, 2, 0}, {3, 0, 0}}, BAR_2,
                 {1, 2, 2, 3, 3, 4, 4, 1}, 2, {{"WallA", {1, 4}}});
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

    // Mutations run on rank zero only, after all collective HDF5 handles close.
    void MutateWallMetadata(const std::string &path, const std::function<void(nlohmann::json &)> &mutate)
    {
        const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
        if (file < 0)
            throw std::runtime_error("open archive for mutation failed");
        const hid_t group = H5Gopen2(file, "wall", H5P_DEFAULT);
        const hid_t attr = H5Aopen(group, "metadata_json", H5P_DEFAULT);
        const hid_t type = H5Aget_type(attr);
        const size_t size = H5Tget_size(type);
        std::string buffer(size, '\0');
        if (H5Aread(attr, type, buffer.data()) < 0)
            throw std::runtime_error("read metadata failed");
        auto metadata = nlohmann::json::parse(buffer);
        mutate(metadata);
        const std::string replacement = metadata.dump();
        if (replacement.size() > size)
            throw std::runtime_error("metadata mutation exceeds attribute capacity");
        buffer.assign(size, ' ');
        buffer.replace(0, replacement.size(), replacement);
        if (H5Awrite(attr, type, buffer.data()) < 0)
            throw std::runtime_error("write metadata failed");
        H5Tclose(type);
        H5Aclose(attr);
        H5Gclose(group);
        H5Fclose(file);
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
        for (I row = 0; row < geometry.Size(); ++row)
        {
            CHECK(geometry.Primitive(row).id >= 0);
            CHECK(geometry.Primitive(row).id < count);
            CHECK(geometry.Geometry(row).Coordinates().allFinite());
        }
        if (options.distribution == G::BoundaryDistribution::ReaderOwned && mpi.rank != options.readerRank)
            CHECK(geometry.Size() == 0);
        I sum = geometry.Size();
        MPI_Allreduce(MPI_IN_PLACE, &sum, 1, DNDS::DNDS_MPI_INDEX, MPI_SUM, mpi.comm);
        CHECK(sum == count);
        CHECK(geometry.Mesh().NumCellGhost() == 0);
        I cells = geometry.Mesh().NumCell();
        MPI_Allreduce(MPI_IN_PLACE, &cells, 1, DNDS::DNDS_MPI_INDEX, MPI_SUM, mpi.comm);
        CHECK(cells == geometry.GlobalSourceElementCount());
        std::map<I, int> pieces;
        for (I row = 0; row < geometry.Size(); ++row)
            if (geometry.Primitive(row).sourceType == G::Elem::Quad4)
                ++pieces[geometry.Primitive(row).sourceElement];
        for (const auto &entry : pieces)
            CHECK(entry.second == 4);
    }
}

TEST_CASE("Bare wall archive replays stable primitives and rejects incompatible requests")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    for (auto kind : {Kind::Lines, Kind::TriShell, Kind::WarpedQuads})
    {
        Fixture fixture(mpi, kind);
        const int dimension = kind == Kind::Lines ? 2 : 3;
        auto options = Options(mpi, dimension);
        const auto serial = G::ReadBoundaryCGNSSerial(fixture.path, dimension, options.walls);
        const std::string archive = fixture.path + ".h5";
        // A smaller writer communicator exercises replay with a changed rank
        // count; all ranks subsequently participate in the reader collective.
        MPI_Comm writers = MPI_COMM_NULL;
        MPI_Comm_split(mpi.comm, mpi.rank < std::min(2, mpi.size) ? 0 : MPI_UNDEFINED, mpi.rank, &writers);
        if (writers != MPI_COMM_NULL)
        {
            const DNDS::MPIInfo writer(writers);
            auto writerOptions = Options(writer, dimension);
            const auto wall = G::ReadBoundaryCGNS(writer, fixture.path, writerOptions);
            G::WriteBoundaryArchive(wall, archive);
            MPI_Comm_free(&writers);
        }
        MPI_Barrier(mpi.comm);
        if (mpi.rank == 0)
            std::filesystem::remove(fixture.path);
        MPI_Barrier(mpi.comm);
        for (bool recut : {false, true})
        {
            options.repartition = recut;
            const auto replay = G::ReadBoundaryArchive(mpi, archive, options);
            CheckPartition(replay, mpi, options);
            CHECK(replay.PhysicalDimension() == dimension);
            CHECK(replay.GlobalPrimitiveCount() == serial.GlobalPrimitiveCount());
            for (I row = 0; row < replay.Size(); ++row)
            {
                const auto primitive = replay.Primitive(row);
                REQUIRE(primitive.id >= 0);
                REQUIRE(primitive.id < serial.Size());
                const auto expected = serial.Primitive(primitive.id);
                CHECK(primitive.sourceElement == expected.sourceElement);
                CHECK(primitive.sectionLabel == expected.sectionLabel);
                CHECK(primitive.boundaryLabel == expected.boundaryLabel);
                CHECK(primitive.bodyId == expected.bodyId);
                CHECK(primitive.sourceType == expected.sourceType);
                CHECK(primitive.piece == expected.piece);
                CHECK(replay.Geometry(row).Coordinates().isApprox(serial.Geometry(primitive.id).Coordinates(), 0));
                CHECK(replay.RepresentationError(row) == serial.RepresentationError(primitive.id));
            }
        }
        auto invalid = options;
        invalid.physicalDimension = dimension == 2 ? 3 : 2;
        CHECK_THROWS(G::ReadBoundaryArchive(mpi, archive, invalid));
        invalid = options;
        invalid.walls[0].bodyId++;
        CHECK_THROWS(G::ReadBoundaryArchive(mpi, archive, invalid));
        CHECK_THROWS(G::ReadBoundaryArchive(mpi, archive + ".missing", options));
        MPI_Barrier(mpi.comm);
        if (mpi.rank == 0)
            std::filesystem::remove(archive);
    }
}

TEST_CASE("Bare wall archive rejects malformed metadata and absent wall group")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    Fixture fixture(mpi, Kind::Lines);
    auto options = Options(mpi);
    const auto wall = G::ReadBoundaryCGNS(mpi, fixture.path, options);
    const std::string original = fixture.path + ".original.h5";
    const std::string damaged = fixture.path + ".damaged.h5";
    G::WriteBoundaryArchive(wall, original);
    auto unchecked = std::make_shared<DNDS::Runtime::CommunicationContext>(mpi.comm, false);
    auto mutation = DNDS::Runtime::CommunicationContext::Duplicate(mpi.comm);
    for (int variant = 0; variant < 6; ++variant)
    {
        mutation->LocalStage([&]
                             {
            if (mpi.rank)
                return;
            std::filesystem::copy_file(original, damaged, std::filesystem::copy_options::overwrite_existing);
            if (variant == 4)
            {
                const hid_t file = H5Fopen(damaged.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
                const hid_t group = H5Gopen2(file, "/wall/cell_labels", H5P_DEFAULT);
                const hid_t width = H5Aopen(group, "row_width", H5P_DEFAULT);
                const int64_t truncated = 5;
                if (width < 0 || H5Awrite(width, H5T_NATIVE_INT64, &truncated) < 0)
                    throw std::runtime_error("truncate wall label width failed");
                H5Aclose(width);
                H5Gclose(group);
                H5Fclose(file);
            }
            else if (variant == 3)
            {
                const hid_t file = H5Fopen(damaged.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
                if (file < 0 || H5Ldelete(file, "wall", H5P_DEFAULT) < 0)
                    throw std::runtime_error("remove wall group failed");
                H5Fclose(file);
            }
            else
                MutateWallMetadata(damaged, [variant](nlohmann::json &metadata)
                                   {
                    if (variant == 5) metadata["version"] = 8;
                    if (variant == 0) metadata["role"] = "volume";
                    if (variant == 1) metadata["labels"][0] = nlohmann::json::array({0});
                    if (variant == 2) metadata["bodies"][0][5] = nlohmann::json::array({0}); }); });
        CHECK_THROWS(G::ReadBoundaryArchive(mpi, damaged, options, unchecked));
        MPI_Barrier(mpi.comm);
    }
    if (mpi.rank == 0)
    {
        std::filesystem::remove(original);
        std::filesystem::remove(damaged);
    }
}

TEST_CASE("Bare CGNS line patches form one body and retain unselected BC geometry")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    Fixture fixture(mpi, Kind::Lines);
    auto options = Options(mpi);
    for (auto distribution : {G::BoundaryDistribution::Metis, G::BoundaryDistribution::Even, G::BoundaryDistribution::ReaderOwned})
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
        CHECK(body.convex);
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
        auto mutableAlias = geometry.CellLabels();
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

TEST_CASE("Even wall distribution partitions source quads before splitting")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    Fixture fixture(mpi, Kind::WarpedQuads);
    auto options = Options(mpi, 3);
    options.distribution = G::BoundaryDistribution::Even;
    const auto geometry = G::ReadBoundaryCGNS(mpi, fixture.path, options);
    CheckPartition(geometry, mpi, options);
    const I cells = 6;
    const I local = cells / mpi.size + (mpi.rank < cells % mpi.size);
    const I begin = (cells / mpi.size) * mpi.rank + std::min(I(mpi.rank), cells % mpi.size);
    CHECK(geometry.Size() == 4 * local);
    for (I row = 0; row < geometry.Size(); ++row)
    {
        const auto primitive = geometry.Primitive(row);
        CHECK(primitive.sourceElement >= begin + 1);
        CHECK(primitive.sourceElement <= begin + local);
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

TEST_CASE("Mixed boundary ingress batches overlapping CGNS and archive groups and recovers after failure")
{
    const DNDS::MPIInfo control(MPI_COMM_WORLD);
    Fixture fixture(control, Kind::Lines);
    auto options = Options(control);
    const auto serial = G::ReadBoundaryCGNSSerial(fixture.path, 2, options.walls);
    const auto archive = fixture.path + ".mixed.h5";
    G::WriteBoundaryArchive(G::ReadBoundaryCGNS(control, fixture.path, options), archive);

    // The CGNS slot uses the reversed [0, size-2] subgroup. The archive slot
    // uses [1, size-1]. Their overlap and rank order differ, while rank zero
    // is a nonmember of the archive slot and the last rank is a nonmember of
    // the CGNS slot. For a one-rank run both slots remain valid.
    const bool cgnsMember = control.size == 1 || control.rank + 1 < control.size;
    const bool archiveMember = control.size == 1 || control.rank > 0;
    MPI_Comm cgnsComm = MPI_COMM_NULL, archiveComm = MPI_COMM_NULL;
    DNDS_check_throw_info(MPI_Comm_split(control.comm, cgnsMember ? 0 : MPI_UNDEFINED,
                                         cgnsMember ? control.size - 1 - control.rank : 0, &cgnsComm) == MPI_SUCCESS,
                          "mixed boundary CGNS subgroup split failed");
    DNDS_check_throw_info(MPI_Comm_split(control.comm, archiveMember ? 0 : MPI_UNDEFINED,
                                         archiveMember ? control.rank : 0, &archiveComm) == MPI_SUCCESS,
                          "mixed boundary archive subgroup split failed");

    std::shared_ptr<DNDS::Runtime::CommunicationContext> cgnsContext, archiveContext;
    std::vector<std::optional<G::BoundaryFileInput>> inputs(2);
    if (cgnsMember)
    {
        cgnsContext = DNDS::Runtime::CommunicationContext::Adopt(cgnsComm);
        DNDS::MPIInfo subgroup(cgnsContext->Communicator());
        auto selected = Options(subgroup);
        inputs[0] = G::BoundaryFileInput{cgnsContext, fixture.path, selected, false};
    }
    if (archiveMember)
    {
        archiveContext = DNDS::Runtime::CommunicationContext::Adopt(archiveComm);
        DNDS::MPIInfo subgroup(archiveContext->Communicator());
        auto selected = Options(subgroup);
        selected.repartition = true;
        inputs[1] = G::BoundaryFileInput{archiveContext, archive, selected, true};
    }

    for (auto distribution : {G::BoundaryDistribution::Metis, G::BoundaryDistribution::Even})
    {
        auto selectedInputs = inputs;
        for (auto &input : selectedInputs)
            if (input)
                input->options.distribution = distribution;
        const auto result = G::ReadBoundaryFiles(DNDS::Runtime::CommunicationContext::Duplicate(control.comm), selectedInputs);
        REQUIRE(result.size() == 2);
        for (size_t slot = 0; slot < result.size(); ++slot)
        {
            const bool member = slot == 0 ? cgnsMember : archiveMember;
            REQUIRE(result[slot].has_value() == member);
            if (!member)
                continue;
            const auto &geometry = *result[slot];
            CHECK(geometry.GlobalPrimitiveCount() == serial.GlobalPrimitiveCount());
            CHECK(geometry.GlobalSourceElementCount() == serial.GlobalSourceElementCount());
            std::map<I, G::BoundaryPrimitive> expected;
            for (I row = 0; row < serial.Size(); ++row)
                expected.emplace(serial.Primitive(row).id, serial.Primitive(row));
            for (I row = 0; row < geometry.Size(); ++row)
            {
                const auto primitive = geometry.Primitive(row);
                REQUIRE(expected.count(primitive.id) == 1);
                const auto &reference = expected.at(primitive.id);
                CHECK(primitive.sourceElement == reference.sourceElement);
                CHECK(primitive.sectionLabel == reference.sectionLabel);
                CHECK(primitive.boundaryLabel == reference.boundaryLabel);
                CHECK(primitive.bodyId == reference.bodyId);
                CHECK(primitive.sourceType == reference.sourceType);
                CHECK(primitive.piece == reference.piece);
                CHECK(geometry.Geometry(row).Coordinates().isApprox(serial.Geometry(primitive.id).Coordinates(), 0));
            }
            CHECK(geometry.Labels().size() == serial.Labels().size());
            for (size_t label = 0; label < serial.Labels().size(); ++label)
            {
                CHECK(geometry.Labels()[label].id == serial.Labels()[label].id);
                CHECK(geometry.Labels()[label].path == serial.Labels()[label].path);
            }
        }
    }

    // A failed member file is collectively reported through the control
    // schedule. A subsequent valid call must still complete on both groups.
    auto failedInputs = inputs;
    if (cgnsMember)
        failedInputs[0]->path += ".missing";
    CHECK_THROWS(G::ReadBoundaryFiles(DNDS::Runtime::CommunicationContext::Duplicate(control.comm), failedInputs));
    const auto retry = G::ReadBoundaryFiles(DNDS::Runtime::CommunicationContext::Duplicate(control.comm), inputs);
    REQUIRE(retry.size() == 2);
    CHECK(retry[0].has_value() == cgnsMember);
    CHECK(retry[1].has_value() == archiveMember);

    MPI_Barrier(control.comm);
    if (control.rank == 0)
        std::filesystem::remove(archive);
}

TEST_CASE("Bare CGNS exact self-intersection sweep is opt-in")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    Fixture crossing(mpi, Kind::CrossingLines);
    auto options = Options(mpi);
    options.walls[0].patches = {{-1, "WallA"}};
    CHECK(G::ReadBoundaryCGNS(mpi, crossing.path, options).Bodies().size() == 1);
    options.checkSelfIntersections = true;
    CHECK_THROWS(G::ReadBoundaryCGNS(mpi, crossing.path, options));
    Fixture valid(mpi, Kind::Lines);
    options.walls = Options(mpi).walls;
    CHECK(G::ReadBoundaryCGNS(mpi, valid.path, options).Bodies().front().convex);
}

TEST_CASE("Logical half walls preserve original geometry and archive provenance")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    for (auto kind : {Kind::SymmetricLines, Kind::HalfLines, Kind::NearHalfLines, Kind::SymmetricTriangles})
    {
        const int dim = kind == Kind::SymmetricTriangles ? 3 : 2;
        Fixture fixture(mpi, kind);
        auto options = Options(mpi, dim);
        options.walls[0].patches = {{-1, "WallA"}};
        G::BoundarySymmetry plane;
        plane.side = 0;
        plane.inward = G::tPoint::UnitX();
        plane.tolerance = .01;
        options.symmetry = plane;
        for (bool checked : {false, true})
        {
            options.checkSelfIntersections = checked;
            const auto wall = G::ReadBoundaryCGNS(mpi, fixture.path, options);
            REQUIRE(wall.Symmetry());
            CHECK(wall.Symmetry()->side == 0);
            CHECK(wall.Symmetry()->selfIntersectionChecked == checked);
            CHECK(wall.Bodies().front().primitives == (dim == 2 ? 2 : 4));
            CHECK(wall.Bodies().front().orientation == 1);
            CHECK(wall.Symmetry()->maximumSeamOffset == doctest::Approx(kind == Kind::NearHalfLines ? .005 : 0));
            const auto query = G::PreparedBoundaryQueries::Prepare(wall, wall.DistributionContext());
            const auto p = G::ElementsGeometry::GeometryPoint::FromCoordinates(G::tPoint(.25, 0, 0));
            CHECK(query.ClassifyPoints({{23, p, 0, 1}}).front() == G::BoundaryPointRelation::Inside);
            if (kind == Kind::NearHalfLines)
                for (I row = 0; row < wall.Size(); ++row)
                    if (wall.Primitive(row).bodyId == 23)
                        for (I node = 0; node < wall.Geometry(row).points.cols(); ++node)
                        {
                            const auto physical = wall.Geometry(row).points.col(node).eval();
                            const auto logical = wall.PredicateGeometry(row).points.col(node).eval();
                            if (std::abs(physical.x()) < .01)
                            {
                                CHECK(std::abs(physical.x()) == doctest::Approx(.005));
                                CHECK(logical.x() == doctest::Approx(0));
                            }
                        }
            const std::string archive = fixture.path + ".half.h5";
            G::WriteBoundaryArchive(wall, archive);
            const auto replay = G::ReadBoundaryArchive(mpi, archive, options);
            REQUIRE(replay.Symmetry());
            CHECK(replay.Symmetry()->maximumSeamOffset == wall.Symmetry()->maximumSeamOffset);
            CHECK(replay.Bodies().front().primitives == wall.Bodies().front().primitives);
            auto incompatible = options;
            incompatible.symmetry->tolerance *= 2;
            CHECK_THROWS(G::ReadBoundaryArchive(mpi, archive, incompatible));
            if (!checked)
            {
                incompatible = options;
                incompatible.checkSelfIntersections = true;
                CHECK_THROWS(G::ReadBoundaryArchive(mpi, archive, incompatible));
            }
            MPI_Barrier(mpi.comm);
            if (mpi.rank == 0)
                std::filesystem::remove(archive);
            MPI_Barrier(mpi.comm);
        }
        if (kind == Kind::SymmetricLines || kind == Kind::SymmetricTriangles)
        {
            options.symmetry->side = 1;
            options.symmetry->inward = -G::tPoint::UnitX();
            const auto wall = G::ReadBoundaryCGNS(mpi, fixture.path, options);
            const auto query = G::PreparedBoundaryQueries::Prepare(wall, wall.DistributionContext());
            const auto p = G::ElementsGeometry::GeometryPoint::FromCoordinates(G::tPoint(-.25, 0, 0));
            CHECK(query.ClassifyPoints({{23, p, 0, -1}}).front() == G::BoundaryPointRelation::Inside);
        }
    }
    for (auto kind : {Kind::GapHalfLines, Kind::OffPlaneHalfLines})
    {
        Fixture gap(mpi, kind);
        auto options = Options(mpi);
        options.walls[0].patches = {{-1, "WallA"}};
        G::BoundarySymmetry plane;
        plane.side = 0;
        plane.inward = G::tPoint::UnitX();
        plane.tolerance = .01;
        options.symmetry = plane;
        for (bool checked : {false, true})
        {
            options.checkSelfIntersections = checked;
            CHECK_THROWS(G::ReadBoundaryCGNS(mpi, gap.path, options));
        }
    }
    {
        Fixture crossing(mpi, Kind::CrossingSymmetricTriangles);
        auto options = Options(mpi, 3);
        options.walls[0].patches = {{-1, "WallA"}};
        G::BoundarySymmetry plane;
        plane.side = 0;
        plane.inward = G::tPoint::UnitX();
        plane.tolerance = .01;
        options.symmetry = plane;
        for (bool checked : {false, true})
        {
            options.checkSelfIntersections = checked;
            CHECK_THROWS(G::ReadBoundaryCGNS(mpi, crossing.path, options));
        }
    }
    {
        Fixture allSeam(mpi, Kind::Lines);
        auto options = Options(mpi);
        G::BoundarySymmetry plane;
        plane.side = 0;
        plane.inward = G::tPoint::UnitX();
        plane.tolerance = .01;
        options.symmetry = plane;
        CHECK_THROWS(G::ReadBoundaryCGNS(mpi, allSeam.path, options));
    }
}

TEST_CASE("Cartesian static preparation reuses an archived half wall")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    Fixture fixture(mpi, Kind::HalfLines);
    auto context = DNDS::Runtime::CommunicationContext::Duplicate(mpi.comm);
    G::CartesianInput::CartesianMeshSettings settings;
    settings.origin = {0, -2, 0};
    settings.side = 4;
    settings.baseSize = .25;
    settings.maximumLevel = 4;
    settings.wall.file = fixture.path;
    settings.wall.symmetrySide = 0;
    settings.wall.symmetryTolerance = .01;
    G::CartesianInput::CartesianWallBodySettings body;
    body.id = 23;
    body.zone = 24;
    body.name = "half-body";
    body.patches.push_back({-1, "WallA"});
    settings.wall.bodies.push_back(body);
    const auto first = G::Cartesian::BuildStaticMesh<2>(settings, context);
    REQUIRE(first.wall);
    REQUIRE(first.wall->Source().Symmetry());
    const auto archive = fixture.path + ".dnds.h5";
    G::WriteBoundaryArchive(first.wall->Source(), archive);
    settings.wall.file = archive;
    const auto replay = G::Cartesian::BuildStaticMesh<2>(settings, context);
    const auto a = first.solid.AcquireRead(), b = replay.solid.AcquireRead();
    REQUIRE(first.space.Cells().NumOwned() == replay.space.Cells().NumOwned());
    I localHoles = 0;
    for (I row = 0; row < first.space.Cells().NumOwned(); ++row)
    {
        CHECK(a.HostView().Record(row).kind == b.HostView().Record(row).kind);
        localHoles += a.HostView().Record(row).kind == G::Cartesian::SolidCellKind::Hole;
    }
    I globalHoles = 0;
    MPI_Allreduce(&localHoles, &globalHoles, 1, DNDS::DNDS_MPI_INDEX, MPI_SUM, mpi.comm);
    CHECK(globalHoles > 0);
    const auto treeArchive = fixture.path + ".tree.dnds.h5";
    {
        const auto snapshot = G::Cartesian::CartesianSolidSnapshot<2>::Capture(first.space, first.solid);
        const auto writer = std::make_shared<DNDS::Serializer::SerializerH5>(mpi);
        writer->OpenFile(treeArchive, false);
        snapshot.WriteTreeArchive(context, writer, "cartesian_tree");
        snapshot.WriteArchive(context, writer, "cartesian_solid");
        writer->CloseFile();
    }
    settings.archive = treeArchive;
    settings.origin = {1, -1, 0}; // The archive provides the physical frame.
    const auto fromTree = G::Cartesian::BuildStaticMesh<2>(settings, context);
    REQUIRE(fromTree.wall);
    REQUIRE(fromTree.wall->Source().Symmetry());
    CHECK(fromTree.wall->Source().Symmetry()->point == first.wall->Source().Symmetry()->point);
    auto reread = fromTree.solid.AcquireRead();
    I replayHoles = 0;
    for (I row = 0; row < fromTree.space.Cells().NumOwned(); ++row)
        replayHoles += reread.HostView().Record(row).kind == G::Cartesian::SolidCellKind::Hole;
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(replayHoles, mpi.comm) == globalHoles);
    MPI_Barrier(mpi.comm);
    if (mpi.rank == 0)
    {
        std::filesystem::remove(archive);
        std::filesystem::remove(treeArchive);
    }
    MPI_Barrier(mpi.comm);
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
