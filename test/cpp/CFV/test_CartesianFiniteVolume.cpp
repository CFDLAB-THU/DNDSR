#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CartesianFVFixture.hpp"
#include "CFV/Detail/CartesianMetricPreparation.hpp"
#include "CFV/Detail/CellSmoothScale.hpp"
#include "Geom/Cartesian/CartesianSolid.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "ReconstructionFixture.hpp"
#include "DNDS/MPI/MPI.hpp"

namespace
{
    namespace T = CartesianFVTest;
    namespace F = DNDS::CFV;
    namespace R = DNDS::Runtime;
    using I = DNDS::index;

    template <int dim>
    void CheckPlan(T::D::SfcOrdering ordering, bool adaptive)
    {
        const auto space = T::Space<dim>(ordering, adaptive);
        const auto plan = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space));
        CHECK(plan.IsCartesian());
        CHECK(plan.Dimension() == dim);
        CHECK(plan.Cells().SameOrder(space.Cells()));
        CHECK(plan.Communication()->SharesResource(*space.Mesh().Topology().Context()));
        CHECK(plan.Space().OwnedRows() == space.Cells().NumOwned());
        {
            using Mask = DNDS::Geom::Cartesian::CartesianSolidMask<dim>;
            const auto replacement = Mask::Prepare(space, {});
            (void)plan.CellWorkPartition();
            const auto stage = plan.WithCartesianSolid(replacement);
            CHECK(plan.Space().Same(stage.Space()));
            CHECK_FALSE(plan.SameNumericalDomain(stage));
            CHECK(stage.SameNumericalDomain(stage.WithCartesianSolid(replacement)));
            (void)stage.CellWorkPartition();
            const auto other = T::Space<dim>(ordering, adaptive);
            const auto otherMask = Mask::Prepare(other, {});
            CHECK_THROWS(plan.WithCartesianSolid(otherMask));
        }
        CHECK_THROWS(plan.MeshOwner());
        CHECK_THROWS(plan.CellVolumes());
        CHECK_THROWS(plan.CellCenters());
        CHECK_THROWS(plan.CellScales());
        CHECK_THROWS(plan.FaceQuadrature());
        CHECK_THROWS(plan.FaceOffsets());
        CHECK_THROWS(plan.CellFaceOffsets());
        CHECK_THROWS(plan.VolumeQuadrature(5));
        CHECK_THROWS(plan.BuildCellMaxLenScale());
        CHECK_THROWS(plan.AcquireMeshRead());
        CHECK_THROWS(plan.AcquireRead(R::ExecutionContext::CUDA(0)));
        CHECK_THROWS(plan.GetCellVol(-1));
        CHECK_THROWS(plan.GetCellVol(plan.NumCellProc()));
        const auto geometric = space.Mesh().AcquireRead();
        const auto expected = geometric.View();
        const auto topologyRead = plan.AcquireTopologyRead();
        const auto topology = topologyRead.View();
        for (I face = 0; face < plan.NumFaceProc(); ++face)
        {
            if (topology.FaceCells(face)[1] != DNDS::UnInitIndex)
                CHECK(topology.GetFaceZone(face) == DNDS::Geom::INTERNAL_ZONE);
            else
                CHECK_FALSE(DNDS::Geom::FaceIDIsPeriodic(topology.GetFaceZone(face)));
        }
        auto read = plan.AcquireRead();
        CHECK_THROWS(read.View());
        double ownedVolume = 0;
        read.VisitTyped([&](const auto &metric)
                        {
            using Metric = std::decay_t<decltype(metric)>;
            if constexpr (std::is_same_v<Metric, F::CartesianFiniteVolumeView<dim>>)
            {
                static_assert(std::is_trivially_copyable_v<Metric>);
                metric.ValidateDevice(R::Device::Host());
                CHECK(metric.mesh.cellKeys.data == expected.cellKeys.data);
                CHECK(metric.mesh.cellFaces.offsets == expected.cellFaces.offsets);
                // Shared rule storage is bounded independently of mesh size;
                // every legacy materialization API above rejects this backend.
                CHECK(metric.cellRule.RowCount() <= 64);
                CHECK(metric.faceRule.RowCount() <= 16);
                CHECK(metric.cellPoints.ParentCount() == plan.NumCellProc());
                CHECK(metric.facePoints.ParentCount() == plan.NumFaceProc());
                for (I cell = 0; cell < plan.NumCellProc(); ++cell)
                {
                    const double h = std::ldexp(space.Mesh().Root().side, -int(expected.CellKey(cell).level));
                    T::CheckIntegral<dim>(T::Integrate(metric, cell), h, cell < plan.NumCell());
                    CHECK(metric.GetCellScale(cell) == .5 * h);
                    CHECK(metric.GetCellMaxLenScale(cell) == h);
                    CHECK((metric.GetCellCent(cell) - metric.GetCellBary(cell)).norm() == 0);
                    if (cell < plan.NumCell())
                    {
                        ownedVolume += metric.GetCellVol(cell);
                        CHECK(topology.CellFaces(cell).size() == expected.CellFaces(cell).size());
                    }
                }
            }
            else FAIL("unexpected Cartesian FV typed alternative"); });
        double globalVolume = 0;
        MPI_Allreduce(&ownedVolume, &globalVolume, 1, MPI_DOUBLE, MPI_SUM, plan.Communicator());
        CHECK(globalVolume == doctest::Approx(std::pow(2.5, dim)).epsilon(3e-13));
        const auto split = plan.CellWorkPartition();
        CHECK(split.Core().size() + split.HaloDependent().size() == size_t(plan.NumCell()));
        for (auto row : split.Core())
            for (const auto face : expected.CellFaces(row))
            {
                const auto other = expected.OtherCell(row, face);
                CHECK((other == DNDS::UnInitIndex || other < plan.NumCell()));
            }
        auto field = plan.BuildField(2);
        {
            auto write = field.Owned().Write();
            for (I row = 0; row < plan.NumCell(); ++row)
                for (int col = 0; col < 2; ++col)
                    write.View()(row, col) = 10 * double(plan.Cells().LocalToGlobal(row)) + col;
        }
        plan.BindHalo(field).Begin().Wait();
        {
            const auto ghost = field.Ghost().Read();
            for (I row = 0; row < plan.Cells().NumGhost(); ++row)
                for (int col = 0; col < 2; ++col)
                    CHECK(ghost.View()(row, col) == 10 * double(plan.Cells().LocalToGlobal(plan.NumCell() + row)) + col);
        }
        const auto same = plan.Placed(R::Device::Host(), R::ExecutionContext::Host());
        CHECK(same.Space().Same(plan.Space()));
        CHECK_NOTHROW(same.ValidateField(field, 2));
        auto moved = std::move(read);
        CHECK_THROWS(read.VisitTyped([](const auto &) {}));
        moved.Wait();
        CHECK_THROWS(moved.VisitTyped([](const auto &) {}));
        CHECK_THROWS(moved.Complete(R::Completion::Record(R::ExecutionContext::Host())));
        auto retained = [&]
        {
            const auto temporary = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space));
            return temporary.AcquireRead();
        }();
        CHECK(retained.VisitTyped([](const auto &metric)
                                  { return metric.NumCellProc(); }) == plan.NumCellProc());
    }
}

TEST_CASE("Cartesian FV arithmetic rules preserve box moments and hanging-face conservation")
{
    for (auto ordering : {T::D::SfcOrdering::Morton, T::D::SfcOrdering::Hilbert})
        for (bool adaptive : {false, true})
        {
            CheckPlan<2>(ordering, adaptive);
            CheckPlan<3>(ordering, adaptive);
        }
}

TEST_CASE("FV facade preserves unstructured typed reads and stored metric getters")
{
    const auto mesh = CFVTest::CartesianHexes(DNDS::MPIInfo(MPI_COMM_WORLD), 2);
    const auto plan = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(mesh));
    CHECK_FALSE(plan.IsCartesian());
    CHECK(plan.MeshOwner() == mesh);
    const auto read = plan.AcquireRead();
    CHECK(read.VisitTyped([](const auto &metric)
                          { return std::is_same_v<std::decay_t<decltype(metric)>, F::FiniteVolumeHostView>; }));
    const auto stored = plan.CellVolumes().Read();
    for (I cell = 0; cell < plan.NumCellProc(); ++cell)
    {
        CHECK(read.HostView().GetCellVol(cell) == stored.View()(cell, 0));
        CHECK(plan.GetCellVol(cell) == doctest::Approx(.125).epsilon(3e-13));
    }
}

namespace
{
    MPI_Comm wallControl = MPI_COMM_NULL;
    int memberVotes = 0;
}

extern "C" int MPI_Allreduce(const void *in, void *out, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm)
{
    if (wallControl != MPI_COMM_NULL && comm != wallControl)
    {
        // PreparedBoundaryQueries duplicates the common communicator to
        // isolate its protocol. A proper subset or reverse order is a
        // member vote, even if that group also duplicated its communicator.
        int order = MPI_UNEQUAL;
        PMPI_Comm_compare(wallControl, comm, &order);
        memberVotes += order != MPI_IDENT && order != MPI_CONGRUENT;
    }
    return PMPI_Allreduce(in, out, count, type, op, comm);
}

TEST_CASE("Mixed metric rejection drains smoothing halos before a checked retry")
{
    using Scale = F::Detail::CellSmoothScalePreparation;
    using Tree = F::Detail::CartesianMetricPreparation;
    const auto control = R::CommunicationContext::Duplicate(MPI_COMM_WORLD);
    const DNDS::MPIInfo mpi(control->Communicator());
    R::EagerEngine engine;
    const auto stream = engine.CreateCPUStream();
    auto mesh = CFVTest::CartesianHexes(mpi, 2);
    F::FiniteVolumeMetricOptions options;
    options.nIterCellSmoothScale = 2;
    const auto reference = F::FiniteVolumePlan::ConstructMetrics(mesh, options);
    // The wall provider occupies a proper subset. All ranks have a
    // smoothing slot whose first exchange must retire on both exits.
    std::optional<T::C::CartesianCellSpace<2>> plane;
    std::optional<T::C::CartesianSolidMask<2>> solid;
    if (mpi.rank == 0)
    {
        plane = T::Space<2>(T::D::SfcOrdering::Morton, true, false, 0, MPI_COMM_SELF);
        solid = T::C::CartesianSolidMask<2>::Prepare(*plane, {});
    }
    auto build = [&](bool reject, bool standalone)
    {
        std::vector<std::optional<Scale>> scales(2);
        std::vector<std::optional<Tree::Input>> trees(2);
        scales[0].emplace(mesh, options);
        if (plane)
        {
            auto fitted = std::make_shared<DNDS::Geom::WallDistanceSampling>();
            fitted->sample = [](I, const auto &x) -> std::optional<double>
            { return 2. + x[1]; };
            fitted->report = [reject](const auto &)
            { DNDS_check_throw_info(!reject, "reject Cartesian wall samples"); };
            F::FiniteVolumeMetricOptions grid;
            auto &wall = grid.wallDistance.emplace();
            wall.wallZones = {7};
            wall.externalSampling = std::move(fitted);
            trees[1].emplace(Tree::Input{Tree::Geometry<2>{*plane, *solid}, std::move(grid)});
        }
        if (standalone)
            return Scale::BuildMixed(mpi, std::move(scales), std::move(trees));
        return Scale::BuildMixed(*control, engine, stream, std::move(scales), std::move(trees));
    };
    for (bool standalone : {false, true})
    {
        CHECK_THROWS(build(true, standalone));
        const auto plans = build(false, standalone);
        REQUIRE(plans[0]);
        CHECK(bool(plans[1]) == bool(plane));
        const auto values = plans[0]->CellSmoothScaleFactors().Read();
        const auto expected = reference.CellSmoothScaleFactors().Read();
        REQUIRE(values.View().RowCount() == expected.View().RowCount());
        for (I i = 0; i < values.View().RowCount(); ++i)
            CHECK(values.View()(i, 0) == expected.View()(i, 0));
    }
}

TEST_CASE("Cartesian RANS batches independent surfaces and fitted samples without member votes")
{
    using Prep = F::Detail::CartesianMetricPreparation;
    using Coverage = DNDS::Geom::WallDistanceSampling::Coverage;
    const auto control = R::CommunicationContext::Duplicate(MPI_COMM_WORLD);
    const DNDS::MPIInfo mpi(control->Communicator());
    // Two members in reverse rank order, a separate single-rank tree,
    // and idle ranks. Coincident trees select opposite sides or no wall.
    MPI_Comm pair = MPI_COMM_NULL;
    MPI_Comm_split(mpi.comm, mpi.rank < 2 ? 0 : MPI_UNDEFINED, -mpi.rank, &pair);
    std::optional<T::C::CartesianCellSpace<2>> plane;
    std::optional<T::C::CartesianSolidMask<2>> planarMask;
    std::optional<T::C::CartesianCellSpace<3>> cube;
    std::optional<T::C::CartesianSolidMask<3>> cubeMask;
    std::vector<std::optional<Prep::Input>> requests(7);
    std::vector<std::optional<F::FiniteVolumePlan>> reference(7);
    std::vector<Coverage> reports;
    if (pair != MPI_COMM_NULL)
    {
        plane = T::Space<2>(T::D::SfcOrdering::Morton, true, false, 0, pair);
        MPI_Comm_free(&pair);
        planarMask = T::C::CartesianSolidMask<2>::Prepare(*plane, {});
        for (size_t i = 0; i < 4; ++i)
        {
            F::FiniteVolumeMetricOptions options;
            options.collectivePreflight = i != 1;
            auto &wall = options.wallDistance.emplace();
            wall.integrationOrder = 3;
            wall.wallZones = {i == 0 ? 7 : i == 1 ? 8
                                                  : 99};
            wall.firstLayerMethod = F::FirstLayerWallDistance::HalfMaxNodal;
            wall.retainFirstLayer = wall.replaceFirstLayerSamples = i < 2;
            if (i == 3)
            {
                auto fitted = std::make_shared<DNDS::Geom::WallDistanceSampling>();
                fitted->sample = [](I, const auto &x) -> std::optional<double>
                { return x[0] > 0 ? std::nullopt : std::make_optional(2. + x[1]); };
                fitted->report = [&](const auto &counts)
                { reports.push_back(counts); };
                wall.externalSampling = std::move(fitted);
            }
            reference[i].emplace(F::FiniteVolumePlan::ConstructMetrics(*plane, *planarMask, options));
            requests[i].emplace(Prep::Input{Prep::Geometry<2>{*plane, *planarMask}, options});
        }
        for (size_t i : {5, 6})
        {
            F::FiniteVolumeMetricOptions options;
            auto &wall = options.wallDistance.emplace();
            wall.minimumDistance = 1e-9;
            wall.integrationOrder = 3;
            wall.wallZones = {i == 5 ? 7 : 8};
            auto source = std::make_shared<F::ImmersedWallDistanceSource>();
            source->imported = {"segment", 2, {}};
            source->search.backend = "distributedBVH";
            source->fluid = [](I, const auto &, double)
            { return true; };
            source->requirePhysicalSurface = true;
            if (!mpi.rank)
            {
                auto &patch = source->imported.patches.emplace_back();
                patch.source = 44;
                const double x = i == 5 ? .17 : -.37;
                patch.xyz.col(0) = DNDS::Geom::tPoint(x, -2, 0);
                patch.xyz.col(1) = DNDS::Geom::tPoint(x, 2, 0);
            }
            wall.immersedSampling = std::move(source);
            reference[i].emplace(F::FiniteVolumePlan::ConstructMetrics(*plane, *planarMask, options));
            requests[i].emplace(Prep::Input{Prep::Geometry<2>{*plane, *planarMask}, options});
        }
    }
    if (mpi.rank == 0)
    {
        cube = T::Space<3>(T::D::SfcOrdering::Hilbert, false, true, 1, MPI_COMM_SELF);
        cubeMask = T::C::CartesianSolidMask<3>::Prepare(*cube, {});
        F::FiniteVolumeMetricOptions options;
        options.wallDistance.emplace().wallZones = {10};
        reference[4].emplace(F::FiniteVolumePlan::ConstructMetrics(*cube, *cubeMask, options));
        requests[4].emplace(Prep::Input{Prep::Geometry<3>{*cube, *cubeMask}, options});
    }
    if (mpi.size > 1)
    {
        auto invalid = requests;
        if (mpi.rank == 0)
            invalid[0]->options.wallDistance->wallZones = {8};
        CHECK_THROWS(Prep::Build(mpi, std::move(invalid), control));
    }
    {
        auto invalid = requests;
        if (!mpi.rank)
        {
            auto &source = invalid[6]->options.wallDistance->immersedSampling;
            auto rejected = std::make_shared<F::ImmersedWallDistanceSource>(*source);
            rejected->imported.patches.clear();
            source = std::move(rejected);
        }
        CHECK_THROWS(Prep::Build(mpi, std::move(invalid), control));
    }
    memberVotes = 0;
    wallControl = mpi.comm;
    const auto plans = Prep::Build(mpi, std::move(requests), control);
    wallControl = MPI_COMM_NULL;
    CHECK(memberVotes == 0);
    if (plane)
    {
        REQUIRE(reports.size() == 2);
        CHECK(reports[0].total == reports[1].total);
        CHECK(reports[0].uncovered == reports[1].uncovered);
        CHECK(reports[1].total[0] == plane->Cells().NumGlobal());
        CHECK(reports[1].uncovered[0] > 0);
        const auto mesh = plane->Mesh().AcquireRead();
        const auto left = plans[0]->WallDistance()->CellMeans().Read();
        const auto right = plans[1]->WallDistance()->CellMeans().Read();
        const auto empty = plans[2]->WallDistance()->CellMeans().Read();
        for (I row = 0; row < plane->Cells().NumLocal(); ++row)
        {
            const auto x = mesh.HostView().CellCenter(row)[0];
            CHECK(left.View()(row, 0) == doctest::Approx(1.25 + x));
            CHECK(right.View()(row, 0) == doctest::Approx(1.25 - x));
            CHECK(empty.View()(row, 0) == doctest::Approx(DNDS::veryLargeReal));
        }
    }
    const auto compare = [](const auto &actual, const auto &expected)
    {
        REQUIRE(actual.RowCount() == expected.RowCount());
        const auto a = actual.Read(), b = expected.Read();
        for (I i = 0; i < I(actual.RowCount()); ++i)
            CHECK(a.View()(i, 0) == b.View()(i, 0));
    };
    for (size_t i = 0; i < plans.size(); ++i)
    {
        CAPTURE(i);
        REQUIRE(bool(plans[i]) == bool(reference[i]));
        if (!plans[i])
            continue;
        const auto &a = plans[i]->WallDistance().value();
        const auto &b = reference[i]->WallDistance().value();
        compare(a.CellMeans(), b.CellMeans());
        compare(a.CellValues(), b.CellValues());
        compare(a.FaceValues(), b.FaceValues());
    }
}

TEST_CASE("Stationary physical sphere distances sample active Cartesian sites and extend into solid")
{
    namespace G = DNDS::Geom;
    const auto space = T::Space<2>(T::D::SfcOrdering::Morton, true);
    const auto geometry = space.Mesh().AcquireRead();
    const auto original = geometry.HostView();
    const G::tPoint center(0, 0, 0);
    const double radius = .55, floor = 1e-9;
    std::vector<uint8_t> fluid(size_t(space.Cells().NumOwned()));
    for (I cell = 0; cell < I(fluid.size()); ++cell)
    {
        const auto x = original.CellCenter(cell);
        fluid[cell] = std::hypot(x[0] - center[0], x[1] - center[1]) > radius;
    }
    const auto mask = T::C::CartesianSolidMask<2>::PrepareImmersed(space, fluid, 0, 99);
    F::FiniteVolumeMetricOptions options;
    options.integrationOrder = options.faceIntegrationOrder = 3;
    auto &wall = options.wallDistance.emplace();
    wall.integrationOrder = 3;
    wall.minimumDistance = floor;
    wall.wallZones = {99};
    wall.retainFirstLayer = true;
    auto physical = std::make_shared<F::ImmersedWallDistanceSource>();
    physical->imported = {"no imported facets", 2, {}};
    physical->search.backend = "distributedBVH";
    physical->requirePhysicalSurface = true;
    physical->spheres.push_back({center, radius});
    physical->fluid = [center, radius](I, const G::tPoint &x, double)
    { return (x - center).norm() > radius; };
    wall.immersedSampling = physical;
    const auto plan = F::FiniteVolumePlan::ConstructMetrics(space, mask, options);
    REQUIRE(plan.WallDistance());
    const auto distances = plan.WallDistance()->AcquireRead();
    const auto sampled = distances.HostView();
    const G::Elem::Quadrature rule(G::Elem::Element{G::Elem::Quad4}, 3);
    const auto read = plan.AcquireRead();
    read.VisitTyped([&](const auto &metric)
                    {
        using Metric = std::decay_t<decltype(metric)>;
        if constexpr (std::is_same_v<Metric, F::CartesianFiniteVolumeView<2>>)
        {
            const auto topology = metric.NumericalTopology();
            for (I cell = 0; cell < metric.mesh.ownedCells; ++cell)
            {
                if (!topology.IsActive(cell)) continue;
                const auto c = metric.mesh.CellCenter(cell);
                const double dc = std::max(floor, std::hypot(c[0], c[1]) - radius);
                CHECK(sampled.cellMean(cell, 0) == doctest::Approx(dc).epsilon(1e-12));
                for (I q = 0; q < rule.GetNumPoints(); ++q)
                {
                    G::Cartesian::Point<2> xi;
                    const auto r = std::get<0>(rule.GetQuadraturePointInfo(int(q)));
                    std::copy_n(r.data(), 2, xi.begin());
                    const auto x = metric.mesh.CellPoint(cell, xi);
                    const double raw = std::hypot(x[0], x[1]) - radius;
                    const double expected = raw <= 0 ? dc : std::max(floor, raw);
                    CHECK(sampled.cells(cell, q) == doctest::Approx(expected).epsilon(1e-12));
                }
            }
        }
        else FAIL("expected 2D Cartesian metrics"); });
}

TEST_CASE("Stationary imported wall sampling uses the remote physical segment")
{
    namespace G = DNDS::Geom;
    const auto space = T::Space<2>(T::D::SfcOrdering::Morton, true);
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    F::FiniteVolumeMetricOptions options;
    options.integrationOrder = options.faceIntegrationOrder = 3;
    auto &wall = options.wallDistance.emplace();
    wall.integrationOrder = 3;
    wall.minimumDistance = 1e-9;
    auto physical = std::make_shared<F::ImmersedWallDistanceSource>();
    physical->imported = {"remote segment", 2, {}};
    physical->search.backend = "distributedBVH";
    physical->requirePhysicalSurface = true;
    physical->fluid = [](I, const G::tPoint &, double)
    { return true; };
    if (mpi.rank == mpi.size - 1)
    {
        auto &patch = physical->imported.patches.emplace_back();
        patch.source = 21;
        patch.xyz.col(0) = G::tPoint(4, -10, 0);
        patch.xyz.col(1) = G::tPoint(4, 10, 0);
    }
    wall.immersedSampling = physical;
    const auto plan = F::FiniteVolumePlan::ConstructMetrics(G::MeshFacade(space), options);
    REQUIRE(plan.WallDistance());
    const auto samples = plan.WallDistance()->AcquireRead();
    const auto sampled = samples.HostView();
    const auto read = plan.AcquireRead();
    read.VisitTyped([&](const auto &metric)
                    {
        using Metric = std::decay_t<decltype(metric)>;
        if constexpr (std::is_same_v<Metric, F::CartesianFiniteVolumeView<2>>)
            for (I cell = 0; cell < metric.mesh.ownedCells; ++cell)
            {
                const auto center = metric.mesh.CellCenter(cell);
                CHECK(sampled.cellMean(cell, 0) == doctest::Approx(4 - center[0]).epsilon(1e-12));
            }
        else FAIL("expected 2D Cartesian metrics"); });
    REQUIRE(plan.WallDistance()->SearchCounters().size() == 2);
}

TEST_CASE("Cartesian FV admits arithmetic facilities and rejects unsupported profiles collectively")
{
    const auto space = T::Space<2>(T::D::SfcOrdering::Morton, false);
    for (int request = 0; request < 7; ++request)
    {
        CAPTURE(request);
        F::FiniteVolumeMetricOptions options;
        if (request == 0)
            options.axisymmetric = true;
        if (request == 1)
            options.nIterCellSmoothScale = 1;
        if (request == 2)
            options.wbapMirrorZones = {7};
        if (request == 3)
            options.facePenaltyDistances = true;
        if (request == 4)
            options.cellQuadratures.push_back({3, true, true, true});
        if (request == 5)
            options.integrationOrder = 0;
        if (request == 6)
            options.wallDistance.emplace();
        if (request == 1)
        {
            const auto plan = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options);
            CHECK(plan.CellSmoothScaleIterations() == 1);
            CHECK(plan.CellSmoothScaleFactors().RowCount() == 0);
            options.nIterCellSmoothScale = -1;
            CHECK_THROWS(F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options));
        }
        else if (request == 6)
        {
            const auto plan = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options);
            REQUIRE(plan.WallDistance().has_value());
            const auto wall = plan.WallDistance()->AcquireRead();
            const auto view = wall.HostView();
            REQUIRE(view.cellMean.RowCount() == plan.NumCellProc());
            for (DNDS::index cell = 0; cell < plan.NumCellProc(); ++cell)
                CHECK(view.cellMean(cell, 0) == doctest::Approx(DNDS::veryLargeReal));
            options.wallDistance->minimumDistance = -1;
            CHECK_THROWS(F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options));
        }
        else if (request == 2)
        {
            const auto plan = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options);
            options.wbapMirrorZones = {7, 7};
            const auto same = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options);
            CHECK(plan.SameBoundaryFlags(same));
            options.wbapMirrorZones = {10};
            const auto other = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options);
            CHECK_FALSE(plan.SameBoundaryFlags(other));
        }
        else if (request == 3)
        {
            const auto plan = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options);
            const auto read = plan.AcquireRead();
            read.VisitTyped([](const auto &view)
                            { CHECK(view.hasFacePenaltyDistances); });
            CHECK_THROWS(plan.FacePenaltyDistances());
        }
        else if (request == 4)
        {
            const auto plan = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options);
            CHECK(plan.VolumeQuadrature(3).IsArithmetic());
            CHECK(plan.VolumeQuadrature(3).FullLocal());
            CHECK_THROWS(plan.VolumeQuadrature(3).Points());
        }
        else
            CHECK_THROWS(F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options));
    }
}

TEST_CASE("Cartesian FV rejects rank-disagreeing quadrature or mirror policy and permits a consistent retry")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    if (mpi.size < 2)
    {
        MESSAGE("Cross-rank quadrature and mirror-policy disagreement is exercised by the np2/np4/np8 registrations");
        return;
    }
    const auto space = T::Space<2>(T::D::SfcOrdering::Morton, true);
    for (int mismatch = 0; mismatch < 3; ++mismatch)
    {
        F::FiniteVolumeMetricOptions options;
        if (mismatch == 0)
            options.integrationOrder = mpi.rank == 0 ? 3 : 5;
        else if (mismatch == 1)
            options.faceIntegrationOrder = mpi.rank == 0 ? 1 : 5;
        else
            options.wbapMirrorZones = mpi.rank == 0 ? std::vector<int>{7} : std::vector<int>{10};
        CHECK_THROWS(F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options));
        options.integrationOrder = 5;
        // Implicit and explicit forms of the same effective rule agree.
        options.faceIntegrationOrder = mpi.rank == 0 ? 0 : 5;
        // geometryOrder has no role in exact affine Cartesian metrics.
        options.geometryOrder = mpi.rank == 0 ? 0 : 3;
        // A retry must replace the disagreeing mirror policy too. Equivalent
        // sets agree despite ordering and duplicate zone entries.
        options.wbapMirrorZones = mpi.rank == 0 ? std::vector<int>{10, 7, 7} : std::vector<int>{7, 10};
        const auto retry = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space), options);
        CHECK(retry.NumCellProc() == space.Cells().NumLocal());
        const auto read = retry.AcquireRead();
        CHECK(read.VisitTyped([](const auto &metric)
                              { return metric.NumCellProc(); }) == retry.NumCellProc());
        auto field = retry.BuildField(1);
        CHECK_NOTHROW(retry.BindHalo(field).Begin().Wait());
    }
}

TEST_CASE("Cartesian FV rejects underflowing mapped rules before publishing a plan")
{
    const auto context = R::CommunicationContext::Duplicate(MPI_COMM_WORLD);
    const auto tree = T::D::DistributedDyadicTree<3>::Uniform(context, 2, 0, T::D::SfcOrdering::Morton);
    for (int exponent : {-358, -357})
    {
        T::C::CartesianRoot<3> root;
        root.side = std::ldexp(1., exponent);
        const auto mesh = T::C::CartesianTreeMesh<3>::Build(tree, root);
        const auto space = T::C::CartesianCellSpace<3>::Build(mesh);
        const auto geometric = mesh.AcquireRead();
        if (space.Cells().NumOwned())
        {
            CHECK(geometric.View().CellVolume(0) > 0);
            if (exponent == -358)
                CHECK(geometric.View().CellJacobian(0) == 0);
            else
                CHECK(geometric.View().CellJacobian(0) > 0);
        }
        CHECK_THROWS(F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(space)));
    }
    const auto mesh = T::C::CartesianTreeMesh<3>::Build(tree, T::C::CartesianRoot<3>{});
    const auto retry = F::FiniteVolumePlan::ConstructMetrics(DNDS::Geom::MeshFacade(T::C::CartesianCellSpace<3>::Build(mesh)));
    CHECK(retry.NumCellProc() >= retry.NumCell());
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    const int result = doctest::Context(argc, argv).run();
    DNDS::MPI::Finalize();
    return result;
}
