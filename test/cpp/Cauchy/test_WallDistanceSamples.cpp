#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Cauchy/Boundary/WallRaySearch.hpp"
#include "Cauchy/Boundary/BoundarySystem.hpp"
#include "Geom/Elements/Geometry/RayIntersection.hpp"
#include "Cauchy/Discretization/WallDistanceSamples.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include "../CFV/ReconstructionFixture.hpp"
#include <limits>
#include <fstream>
#include <filesystem>
#include <unistd.h>
#include <tuple>

namespace C = DNDS::Cauchy;
namespace G = DNDS::Geom;
using I = DNDS::index;
static DNDS::MPIInfo mpi;

namespace
{
    // Only the final KnownGroups admission may touch member communicators.
    // Trace both the mesh and its metric plan in case their namespaces differ.
    struct WallTrace
    {
        std::vector<MPI_Comm> groups;
        int members = 0, blocking = 0, posts = 0, earlyWaits = 0;
        bool Member(MPI_Comm group) const
        {
            return std::find(groups.begin(), groups.end(), group) != groups.end();
        }
    };
    thread_local WallTrace wallTrace;

    struct TraceWallSetup
    {
        explicit TraceWallSetup(const std::vector<std::optional<C::WallModel::WallRayInput>> &inputs)
        {
            for (const auto &input : inputs)
                if (input)
                {
                    wallTrace.groups.push_back(input->mesh.getMPI().comm);
                    wallTrace.groups.push_back(input->metrics.Communication()->Communicator());
                    ++wallTrace.members;
                }
        }
        ~TraceWallSetup() { wallTrace = {}; }
    };
}

extern "C" int MPI_Allreduce(const void *send, void *receive, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm)
{
    if (wallTrace.Member(comm))
        ++wallTrace.blocking;
    return PMPI_Allreduce(send, receive, count, type, op, comm);
}

extern "C" int MPI_Alltoall(const void *send, int sc, MPI_Datatype st, void *receive, int rc, MPI_Datatype rt, MPI_Comm comm)
{
    if (wallTrace.Member(comm))
        ++wallTrace.blocking;
    return PMPI_Alltoall(send, sc, st, receive, rc, rt, comm);
}

extern "C" int MPI_Ialltoall(const void *send, int sc, MPI_Datatype st, void *receive, int rc, MPI_Datatype rt,
                             MPI_Comm comm, MPI_Request *request)
{
    if (wallTrace.Member(comm))
        ++wallTrace.posts;
    return PMPI_Ialltoall(send, sc, st, receive, rc, rt, comm, request);
}

extern "C" int MPI_Waitall(int count, MPI_Request requests[], MPI_Status statuses[])
{
    if (wallTrace.posts && wallTrace.posts < wallTrace.members)
        ++wallTrace.earlyWaits;
    return PMPI_Waitall(count, requests, statuses);
}

TEST_CASE("Nodal wall sampling retains P1 and P2 shapes on distributed cells and faces")
{
    for (bool quadratic : {false, true})
    {
        auto mesh = CFVTest::CartesianHexes(mpi, quadratic ? 1 : 2);
        if (quadratic)
        {
            auto elevated = DNDS::make_ssp<G::UnstructuredMesh>(mpi, 3);
            elevated->BuildO2FromO1Elevation(*mesh);
            elevated->PrepareNativeTopology();
            mesh = std::move(elevated);
        }
        G::UnstructuredMesh::WallDistOptions options;
        options.minWallDist = 0;
        mesh->BuildNodeWallDist([](auto zone)
                                { return zone == 7; }, options);
        const int order = 4;
        const auto samples = C::WallDistanceSamples::Construct(mesh, order);
        CHECK(samples.IntegrationOrder() == order);
        // Both nodal sets have only one nonzero distance, at the box center.
        // Tensor-product interpolation gives an independent closed-form oracle;
        // this deliberately differs from the exact nearest-wall distance inside.
        const auto expected = [&](const G::tPoint &point)
        {
            double value = .5;
            for (int d = 0; d < 3; ++d)
                value *= quadratic ? 4 * point[d] * (1 - point[d]) : 1 - std::abs(2 * point[d] - 1);
            return std::max(0., value);
        };
        {
            auto access = samples.AcquireRead();
            const auto values = access.HostView();
            auto read = mesh->AcquireRead(G::MeshReadRequirements::CellFlux());
            const auto view = read.HostView();
            for (I iCell = 0; iCell < view.NumCellProc(); ++iCell)
            {
                const auto nodes = view.CellNodes(iCell);
                G::tPoint low = view.Coord(nodes[0]), high = low;
                for (I iNode = 1; iNode < I(nodes.size()); ++iNode)
                {
                    low = low.cwiseMin(view.Coord(nodes[iNode]));
                    high = high.cwiseMax(view.Coord(nodes[iNode]));
                }
                G::Elem::Quadrature quadrature(view.GetCellElement(iCell), order);
                REQUIRE(values.cells[iCell].size() == size_t(quadrature.GetNumPoints()));
                double sum = 0;
                for (int iPoint = 0; iPoint < quadrature.GetNumPoints(); ++iPoint)
                {
                    const auto param = std::get<0>(quadrature.GetQuadraturePointInfo(iPoint));
                    const G::tPoint point = (high + low) * .5 + (high - low).cwiseProduct(param) * .5;
                    const double value = expected(point);
                    CHECK(values.cells(iCell, iPoint) == doctest::Approx(value).epsilon(1e-12));
                    sum += value;
                }
                CHECK(values.cellMean(iCell, 0) == doctest::Approx(sum / quadrature.GetNumPoints()).epsilon(1e-12));
            }
            for (I iFace = 0; iFace < view.NumFaceProc(); ++iFace)
            {
                const auto nodes = view.FaceNodes(iFace);
                const G::tPoint origin = view.Coord(nodes[0]);
                const G::tPoint dx = view.Coord(nodes[1]) - origin, dy = view.Coord(nodes[3]) - origin;
                G::Elem::Quadrature quadrature(view.GetFaceElement(iFace), order);
                REQUIRE(values.faces[iFace].size() == size_t(quadrature.GetNumPoints()));
                for (int iPoint = 0; iPoint < quadrature.GetNumPoints(); ++iPoint)
                {
                    const auto param = std::get<0>(quadrature.GetQuadraturePointInfo(iPoint));
                    const G::tPoint point = origin + .5 * (1 + param[0]) * dx + .5 * (1 + param[1]) * dy;
                    CHECK(values.faces(iFace, iPoint) == doctest::Approx(expected(point)).epsilon(1e-12));
                }
            }
            CHECK_THROWS(mesh->versions.BeginMutation(DNDS::Runtime::Change::Geometry));
        }
        // Cache identity includes the wall publication, not just coordinates.
        mesh->BuildNodeWallDist([](auto)
                                { return false; }, options);
        CHECK_THROWS(samples.AcquireRead());
        const auto rebuilt = C::WallDistanceSamples::Construct(mesh, order);
        const auto access = rebuilt.AcquireRead();
        for (I iCell = 0; iCell < mesh->NumCellProc(); ++iCell)
            CHECK(access.HostView().cellMean(iCell, 0) == doctest::Approx(std::pow(DNDS::veryLargeReal, .25)));
    }
}

TEST_CASE("First-layer wall distance selects a cell value for volume and mean samples")
{
    namespace R = DNDS::Runtime;
    const auto mesh = CFVTest::CartesianHexes(mpi, 3);
    mesh->BuildNodeWallDist([](int zone)
                            { return zone == 7; });
    const auto communication = std::make_shared<R::CommunicationContext>(mpi.comm);
    const auto mask = C::WallDistanceSamples::BuildFirstLayerMask(*mesh, communication, [](int zone)
                                                                  { return zone == 7; });
    const auto sampled = C::WallDistanceSamples::Construct(mesh, 4);
    const auto centered = C::WallDistanceSamples::Construct(mesh, 4, 0., std::cref(mask));
    const auto halfMax = C::WallDistanceSamples::Construct(mesh, 4, 0., std::cref(mask), C::FirstLayerWallDistance::HalfMaxNodal);
    const auto floored = C::WallDistanceSamples::Construct(mesh, 4, .4, std::cref(mask), C::FirstLayerWallDistance::HalfMaxNodal);
    const auto midpoint = C::WallDistanceSamples::Construct(mesh, 1);
    const auto a = sampled.AcquireRead(), b = centered.AcquireRead(), c = midpoint.AcquireRead(), d = halfMax.AcquireRead();
    const auto av = a.HostView(), bv = b.HostView(), cv = c.HostView(), dv = d.HostView();
    const auto selected = C::WallDistanceSamples::Construct(mesh, 4, 0., std::cref(mask), C::FirstLayerWallDistance::HalfMaxNodal, true, false);
    const auto selectedAccess = selected.AcquireRead();
    const auto uniform = C::WallDistanceSamples::Construct(mesh, 4, .1, std::cref(mask),
                                                           C::FirstLayerWallDistance::HalfMaxNodal, false, true, true);
    const auto uniformAccess = uniform.AcquireRead();
    const auto uniformView = uniformAccess.HostView();
    const auto list = selected.FirstLayerCells().Read();
    const auto rows = list.View<R::FixedRows<1>>();
    I nextOwned = 0;
    const auto floorAccess = floored.AcquireRead();
    const auto floorView = floorAccess.HostView();
    auto requirements = G::MeshReadRequirements::CellFlux();
    requirements.wallDistance = true;
    auto access = mesh->AcquireRead(requirements);
    const auto view = access.HostView();
    double localMinimum = std::numeric_limits<double>::infinity();
    double minimumHalfMax = std::numeric_limits<double>::infinity();
    for (I iCell = 0; iCell < view.NumCellProc(); ++iCell)
    {
        const auto cellNodes = view.CellNodes(iCell);
        G::tPoint point = G::tPoint::Zero();
        double maxNodal = 0;
        for (const auto iNode : cellNodes)
        {
            point += view.Coord(iNode) / double(cellNodes.size());
            maxNodal = std::max(maxNodal, view.NodeWallDist(iNode).norm());
        }
        const bool firstLayer = point.minCoeff() < .2 || point.maxCoeff() > .8;
        const double cellCenter = cv.cells(iCell, 0);
        if (iCell < view.NumCell())
        {
            localMinimum = std::min(localMinimum, cellCenter);
            if (firstLayer)
            {
                REQUIRE(nextOwned < rows.RowCount());
                CHECK(rows(nextOwned, 0).cell == iCell);
                CHECK(rows(nextOwned, 0).distance == .5 * maxNodal);
                ++nextOwned;
            }
            if (firstLayer)
                minimumHalfMax = std::min(minimumHalfMax, .5 * maxNodal);
        }
        const double effectiveCenter = std::max(.1, cellCenter);
        CHECK(uniformView.cellMean(iCell, 0) ==
              (firstLayer ? std::max(.1, .5 * maxNodal) : effectiveCenter));
        CHECK(bv.cellMean(iCell, 0) == (firstLayer ? cellCenter : av.cellMean(iCell, 0)));
        CHECK(dv.cellMean(iCell, 0) == (firstLayer ? .5 * maxNodal : av.cellMean(iCell, 0)));
        CHECK(floorView.cellMean(iCell, 0) == doctest::Approx(.4));
        for (I iPoint = 0; iPoint < I(av.cells[iCell].size()); ++iPoint)
        {
            CHECK(uniformView.cells(iCell, iPoint) == effectiveCenter);
            CHECK(selectedAccess.HostView().cells(iCell, iPoint) == av.cells(iCell, iPoint));
            CHECK(bv.cells(iCell, iPoint) == (firstLayer ? cellCenter : av.cells(iCell, iPoint)));
            CHECK(dv.cells(iCell, iPoint) == (firstLayer ? .5 * maxNodal : av.cells(iCell, iPoint)));
            CHECK(floorView.cells(iCell, iPoint) == .4);
        }
    }
    CHECK(nextOwned == rows.RowCount());
    CHECK(centered.LocalMinimumCellCenterDistance() == localMinimum);
    CHECK(sampled.LocalMinimumCellCenterDistance() == localMinimum);
    CHECK(halfMax.LocalMinimumCellCenterDistance() == localMinimum);
    CHECK(halfMax.LocalMinimumFirstLayerDistance() == minimumHalfMax);
    for (I iFace = 0; iFace < view.NumFaceProc(); ++iFace)
        for (I iPoint = 0; iPoint < I(av.faces[iFace].size()); ++iPoint)
        {
            CHECK(bv.faces(iFace, iPoint) == av.faces(iFace, iPoint));
            CHECK(dv.faces(iFace, iPoint) == av.faces(iFace, iPoint));
            CHECK(floorView.faces(iFace, iPoint) == .4);
            const auto parents = view.FaceCells(iFace);
            const auto center = [&](I cell)
            { return std::max(.1, cv.cells(cell, 0)); };
            double expected = std::max(.1, av.faces(iFace, iPoint));
            if (parents[0] >= 0 && parents[1] == DNDS::UnInitIndex)
                expected = center(parents[0]);
            else if (parents[0] >= 0 && parents[1] >= 0)
                expected = .5 * (center(parents[0]) + center(parents[1]));
            CHECK(uniformView.faces(iFace, iPoint) == expected);
        }
}

TEST_CASE("Ray crossings admit thin warped quadrilaterals independent of winding")
{
    using namespace G::ElementsGeometry;
    const G::tPoint o{.37, .59, 0}, d{0, 0, 1};
    std::array<G::tPoint, 4> corners{{{0, 0, 1e-8}, {1, 0, 2e-8}, {1, 1, 1e-8}, {0, 1, 2e-8}}};
    const auto h = RayFaceExit(o, d, o, corners, 4, 0);
    REQUIRE(h);
    CHECK(*h > 1e-8);
    CHECK(*h < 2e-8);
    std::reverse(corners.begin(), corners.end());
    CHECK(*RayFaceExit(o, d, o, corners, 4, 0) == doctest::Approx(*h).scale(1e-12));
    CHECK_FALSE(RayFaceExit(o, -d, o, corners, 4, 0));
    CHECK_FALSE(RayTriangle({2, 2, 0}, d, corners[0], corners[1], corners[2], 0, 1));
}

TEST_CASE("Native wall rays retain the same oriented donor cells and stations across rank boundaries")
{
    namespace R = DNDS::Runtime;
    constexpr int n = 4;
    auto mesh = CFVTest::CartesianHexes(mpi, n);
    const auto metrics = DNDS::CFV::FiniteVolumePlan::ConstructMetrics(mesh, DNDS::CFV::FiniteVolumeMetricOptions{1});
    C::BoundarySettings wall;
    wall.kind = "noSlipWall";
    wall.thermal = "isothermal";
    wall.temperature = 300;
    const C::BoundarySystem boundary({{"7", wall}});
    auto metricsRead = metrics.AcquireRead();
    const auto metric = metricsRead.HostView();
    const auto cells = mesh->Entities(G::EntityKind::Cell);
    for (int mode : {0, 1, 2})
    {
        C::WallRaySearchSettings search;
        search.zones = {7};
        search.maxHeight = 1.1;
        search.stations = mode == 1 ? 2 : 0;
        if (mode == 2)
        {
            search.skipLayers = 1;
            C::WallRayRegion region;
            region.upper[2] = 0;
            region.maxHeight = .6;
            search.regions.push_back(region);
        }
        const auto table = C::WallModel::BuildWallRayTables(*mesh, metrics, boundary, search, 1);
        const auto donor = table.cells.Read(), direct = table.points.Read();
        const auto task = table.tasks.Read();
        const auto local = table.local.Read(), remote = table.exchanged.Read();
        const auto localRef = table.localReference.Read(), remoteRef = table.exchangedReference.Read();
        // Exercise the actual per-peer response ordering. For every station
        // carry its original cell ID in its geometric layer slot.
        R::Array<I> send(R::RowLayout::Dense(table.tasks.RowCount(), n)), recv(R::RowLayout::Dense(table.route->DestinationRows(), n));
        {
            auto w = send.Write();
            for (I j = 0; j < table.tasks.RowCount(); ++j)
            {
                for (int l = 0; l < n; ++l)
                    w.View()(j, l) = 0;
                const auto interval = task.View()(j, 0);
                for (int k = interval.begin; k < interval.end; ++k)
                {
                    const auto s = donor.View()(k, 0);
                    w.View()(j, int(s.height * n)) = 1 + cells.LocalToGlobal(s.slot);
                }
            }
        }
        const R::PayloadPlan payload(*table.route, send.Layout(), recv.Layout(), R::ElementSchema::Arithmetic<I>());
        auto binding = payload.Bind(send, recv, R::TransferTransport::Direct);
        binding.Begin().Wait();
        const auto incoming = recv.Read();
        const auto check = [&](auto row, auto ref, bool exchanged)
        {
            const G::tPoint origin = metric.GetFaceCent(row.face);
            const Eigen::Map<const G::tPoint> direction(ref.normal.data());
            std::array<I, n> expected{}, actual{};
            for (int l = 0; l < n; ++l)
            {
                if (mode == 1 && l >= 2)
                    continue;
                if (mode == 2 && (!l || (origin[2] == 0 && l >= 2)))
                    continue;
                const G::tPoint x = origin + direction * ((l + .5) / n);
                expected[l] = 1 + int(n * x[0]) + n * (int(n * x[1]) + n * int(n * x[2]));
            }
            for (int k = row.begin; k < row.end; ++k)
                if (exchanged)
                    for (int l = 0; l < n; ++l)
                        actual[l] += incoming.View()(k, l);
                else
                {
                    const auto s = direct.View()(k, 0);
                    actual[int(n * s.height)] = 1 + cells.LocalToGlobal(s.slot);
                }
            CHECK(actual == expected);
        };
        for (I j = 0; j < table.local.RowCount(); ++j)
            check(local.View()(j, 0), localRef.View()(j, 0), false);
        for (I j = 0; j < table.exchanged.RowCount(); ++j)
            check(remote.View()(j, 0), remoteRef.View()(j, 0), true);
        const auto globalRemote = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(table.exchanged.RowCount(), mpi.comm);
        const auto globalLocal = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(table.local.RowCount(), mpi.comm);
        CHECK(globalLocal + globalRemote == 6 * n * n);
        if (mpi.size > 1 && mode == 0)
            CHECK(globalRemote > 0);
    }
}

namespace
{
    void CheckWallTables(const C::WallModel::WallTables &actual, const C::WallModel::WallTables &expected)
    {
        CHECK(actual.sparse == expected.sparse);
        REQUIRE(actual.route);
        REQUIRE(expected.route);
        CHECK(actual.route->Context() == expected.route->Context());
        CHECK(actual.route->SourceRows() == expected.route->SourceRows());
        CHECK(actual.route->DestinationRows() == expected.route->DestinationRows());
        CHECK(actual.route->ReceiveRows() == expected.route->ReceiveRows());
        CHECK(actual.route->SendRows() == expected.route->SendRows());
        const auto compare = [](const auto &a, const auto &b, const auto &key)
        {
            REQUIRE(a.RowCount() == b.RowCount());
            const auto x = a.Read(), y = b.Read();
            for (I row = 0; row < I(a.RowCount()); ++row)
                CHECK(key(x.View()(row, 0)) == key(y.View()(row, 0)));
        };
        const auto ray = [](const auto &r)
        { return std::tie(r.parent, r.zone, r.begin, r.end, r.face); };
        const auto reference = [](const auto &r)
        { return std::tie(r.normal, r.temperature); };
        const auto station = [](const auto &s)
        { return std::tie(s.slot, s.adjacent, s.height); };
        compare(actual.local, expected.local, ray);
        compare(actual.exchanged, expected.exchanged, ray);
        compare(actual.localReference, expected.localReference, reference);
        compare(actual.exchangedReference, expected.exchangedReference, reference);
        compare(actual.points, expected.points, station);
        compare(actual.cells, expected.cells, station);
        compare(actual.tasks, expected.tasks, [](const auto &t)
                { return std::tie(t.begin, t.end, t.wall.normal, t.wall.temperature); });
    }
}

TEST_CASE("Station routes admit native rays and rank archives together and recover from rejected inputs")
{
    namespace W = C::WallModel;
    namespace F = DNDS::CFV;
    const auto mesh = CFVTest::CartesianHexes(mpi, 2);
    const auto metrics = F::FiniteVolumePlan::ConstructMetrics(mesh);
    C::BoundarySettings wall;
    wall.kind = "noSlipWall";
    wall.thermal = "isothermal";
    wall.temperature = 300;
    const C::BoundarySystem boundary({{"7", wall}});
    C::WallRaySearchSettings search;
    search.zones = {7};
    search.maxHeight = 1.1;
    search.stations = 0;
    const auto root = std::filesystem::temp_directory_path() /
                      ("dnds-wm1-" + std::to_string(getpid()) + "-" + std::to_string(mpi.rank));
    REQUIRE(std::filesystem::create_directory(root));
    const auto file = root / ("rank-" + std::to_string(mpi.rank) + ".wm1");
    const I count = mesh->NumCell() > 0 ? 1 : 0;
    auto write = [&](I mode)
    {
        std::ofstream out(file, std::ios::binary);
        const auto record = [&](const auto &row)
        { out.write(reinterpret_cast<const char *>(&row), sizeof(row)); };
        out.write("DNDSWMP1", 8);
        record(std::array<I, 13>{mpi.size, mpi.rank, mode, 2, mesh->NumCell(), count, 0, count, 0, 0, 0, 0, 0});
        if (count)
        {
            const auto ids = mesh->CurrentNativeState()->ReadOriginalEntityIds(DNDS::Geom::EntityKind::Cell);
            const I key = ids->View()(0, 0);
            record(std::array<I, 4>{key, 7, 0, 1});
            record(W::WallReference{{0, 0, 1}, wall.temperature});
            record(std::array<I, 2>{key, -1});
            record(double(.25));
        }
        for (int peer = 0; peer < 2 * mpi.size; ++peer)
            record(I{0});
        out.close();
        REQUIRE(out.good());
    };
    auto archiveSearch = search;
    std::vector<std::optional<W::WallRayInput>> inputs(3);
    inputs[0].emplace(W::WallRayInput{*mesh, metrics, boundary, search, 1});
    inputs[2].emplace(W::WallRayInput{*mesh, metrics, boundary, archiveSearch, 1, {}, root});
    if (mpi.rank != 0)
        write(5);
    CHECK_THROWS(W::BuildWallRayBatch(mpi, inputs));
    if (mpi.size > 1)
    {
        if (!mpi.rank)
            write(6);
        CHECK_THROWS(W::BuildWallRayBatch(mpi, inputs));
    }
    write(6);
    // Both routes now have valid inputs. Reject fixed heights independently
    // so a native-ray error cannot mask an archive silently ignoring them.
    search.sampling = "fixedRay";
    search.heights = {.25};
    CHECK_THROWS_WITH(W::BuildWallRayBatch(mpi, inputs), doctest::Contains("fitted wall rays require cell-center sampling"));
    search = archiveSearch;
    archiveSearch.sampling = "fixedReconstruction";
    archiveSearch.heights = {.25};
    CHECK_THROWS_WITH(W::BuildWallRayBatch(mpi, inputs), doctest::Contains("fitted wall rays require cell-center sampling"));
    archiveSearch = search;
    if (!mpi.rank)
        archiveSearch.heights = {.25};
    CHECK_THROWS(W::BuildWallRayBatch(mpi, inputs));
    archiveSearch = search;
    const auto tables = W::BuildWallRayBatch(mpi, inputs);
    REQUIRE(tables[0]);
    CHECK_FALSE(tables[1]);
    REQUIRE(tables[2]);
    CHECK_FALSE(tables[0]->sparse);
    CHECK(tables[2]->sparse);
    REQUIRE(tables[2]->route);
    CHECK(tables[2]->route->SourceRows() == 0);
    CHECK(tables[2]->route->DestinationRows() == 0);
    REQUIRE(tables[2]->local.RowCount() == count);
    if (count)
    {
        const auto local = tables[2]->local.Read();
        const auto points = tables[2]->points.Read();
        CHECK(local.BorrowElement(0, 0).parent == 0);
        CHECK(points.BorrowElement(0, 0).slot == 0);
        CHECK(points.BorrowElement(0, 0).height == .25);
    }
    std::filesystem::remove(file);
    std::filesystem::remove(root);
}

TEST_CASE("Grouped wall rays preserve scalar station order on overlapping and disjoint memberships after retry")
{
    namespace W = C::WallModel;
    using FV = DNDS::CFV::FiniteVolumePlan;
    // Reverse every group. The first four ranks join the common mesh
    // and one disjoint mesh. Additional ranks participate only on control.
    const bool member = mpi.rank < 4;
    MPI_Comm common = MPI_COMM_NULL, split = MPI_COMM_NULL;
    MPI_Comm_split(mpi.comm, member ? 0 : MPI_UNDEFINED, -mpi.rank, &common);
    MPI_Comm_split(mpi.comm, member ? mpi.rank % 2 : MPI_UNDEFINED, -mpi.rank, &split);
    {
        C::BoundarySettings wall;
        wall.kind = "noSlipWall";
        wall.thermal = "isothermal";
        wall.temperature = 300;
        const C::BoundarySystem boundary({{"7", wall}, {"8", wall}});
        std::array<C::WallRaySearchSettings, 4> search;
        std::array<std::optional<FV>, 4> metrics;
        std::vector<std::optional<W::WallRayInput>> slots(5);
        const auto prepare = [&](int i, MPI_Comm comm, I n, int budget)
        {
            auto mesh = CFVTest::CartesianHexes(DNDS::MPIInfo(comm), n);
            auto &plan = metrics[i].emplace(FV::ConstructMetrics(mesh, 1));
            search[i].zones = {7};
            search[i].maxHeight = 1.1;
            search[i].stations = budget;
            slots[i].emplace(W::WallRayInput{*mesh, plan, boundary, search[i], 1.});
        };
        if (member)
        {
            prepare(0, common, 4, 0);
            prepare(1 + mpi.rank % 2, split, 3, 2);
            prepare(3, common, 1, 1); // empty owners still need a route
        }
        // One local error, then a well-formed slot with no matching
        // wall. The latter rejects after other slots have crossed ranks.
        if (mpi.rank == 0)
            slots[0]->length = -1;
        CHECK_THROWS(W::BuildWallRayBatch(mpi, slots));
        if (mpi.rank == 0)
            slots[0]->length = 1;
        if (mpi.size > 1)
        {
            if (!mpi.rank)
                search[0].stations = 1;
            CHECK_THROWS(W::BuildWallRayBatch(mpi, slots));
            search[0].stations = 0;
        }
        search[1].zones = {8};
        CHECK_THROWS(W::BuildWallRayBatch(mpi, slots));
        search[1].zones = {7};

        const auto result = [&]
        {
            const TraceWallSetup probe(slots);
            auto tables = W::BuildWallRayBatch(mpi, slots);
            CHECK(wallTrace.blocking == 0);
            CHECK(wallTrace.posts == wallTrace.members);
            CHECK(wallTrace.earlyWaits == 0);
            return tables;
        }();
        REQUIRE(result.size() == slots.size());
        for (size_t i = 0; i < slots.size(); ++i)
        {
            REQUIRE(bool(result[i]) == bool(slots[i]));
            if (slots[i])
            {
                const auto &in = *slots[i];
                const auto expected = W::BuildWallRayTables(in.mesh, in.metrics, in.boundary, in.search, in.length);
                CheckWallTables(*result[i], expected);
            }
        }
    }
    if (member)
    {
        MPI_Comm_free(&common);
        MPI_Comm_free(&split);
    }
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    mpi.setWorld();
    int status;
    {
        doctest::Context context(argc, argv);
        status = context.run();
    }
    DNDS::MPI::Finalize();
    return status;
}
