#include "CartesianTreeCellFixture.hpp"
#include "CartesianGeometryCases.hpp"
#include "Cauchy/Core/Simulation.hpp"
#include "Geom/Cartesian/CartesianActiveComponents.hpp"
#include <filesystem>
#include <fstream>
#include <unistd.h>

namespace
{
    namespace X = CartesianTreeCellTest;
    namespace G = CartesianGeometryTest;
    namespace C = DNDS::Cauchy;
    namespace T = DNDS::Geom::Cartesian;
    namespace R = DNDS::Runtime;
    using I = DNDS::index;

    C::DomainSettings Settings(bool acm)
    {
        C::DomainSettings s;
        s.mesh.kind = "cartesian";
        s.mesh.dimension = 2;
        s.mesh.cartesian.height = 6;
        s.mesh.cartesian.maximumLevel = 3;
        s.mesh.cartesian.baseSize = .25;
        s.mesh.cartesian.periodicAxes = {true, true, false};
        s.numerics.reconstruction = "constant";
        s.numerics.flux = "rusanov";
        s.numerics.limiter = s.numerics.p1Limiter = "none";
        s.numerics.characteristicLimiter = false;
        s.numerics.faceFallback = false;
        s.numerics.metricOrder = s.numerics.cfv.intOrder = s.numerics.cfv.maxOrder = 1;
        s.implicit.nIterCellSmoothScale = 0;
        s.implicit.diagonal = "block";
        s.implicit.linear.preconditioner = "jacobi";
        s.numerics.viscousGradient = "polynomial";
        s.implicit.iterations = 100;
        s.implicit.relativeTolerance = 1e-10;
        s.implicit.absoluteTolerance = 1e-12;
        s.implicit.rejectUnconvergedStages = true;
        s.initialPrimitive = {1, 0, 0, 0, 1};
        s.checkpointFullMesh = true;
        if (acm)
        {
            s.equation.system = "incompressibleACM";
            s.equation.eos = "none";
            s.equation.acmAlpha = 0;
            s.equation.acmBeta2 = 4;
            s.equation.acmPressureMean = 0;
            s.equation.referenceScales = {{"rho0", 1}, {"U0", 1}, {"L0", 1}, {"T0", 1}};
            s.initialState = {{"type", "primUP"}, {"state", {0, 0, 0, 0}}};
        }
        if (X::TestDevice() != R::Device::Host())
        {
            s.execution.device = "cuda";
            s.execution.deviceOrdinal = X::TestDevice().ordinal;
        }
        return s;
    }

    C::SimulationConfig Config(const C::DomainSettings &settings, const C::TimeSettings &time)
    {
        return C::SimulationConfig::ResolveCollective({{"defaults", settings}, {"time", time}, {"output", {{"checkpointFullMesh", settings.checkpointFullMesh}}}}, MPI_COMM_WORLD);
    }
    std::string Path(const char *stem)
    {
        int pid = int(getpid());
        MPI_Bcast(&pid, 1, MPI_INT, 0, MPI_COMM_WORLD);
        return (std::filesystem::temp_directory_path() / (std::string(stem) + std::to_string(pid) + ".h5")).string();
    }
    void Remove(const std::string &path)
    {
        MPI_Barrier(MPI_COMM_WORLD);
        if (DNDS::MPIInfo(MPI_COMM_WORLD).rank == 0)
            CHECK(std::filesystem::remove(path));
        MPI_Barrier(MPI_COMM_WORLD);
    }
    void SameRows(const X::Matrix &left, const X::Matrix &right, double tolerance = 2e-10)
    {
        REQUIRE(left.rows() == right.rows());
        REQUIRE(left.cols() == right.cols());
        for (I row = 0; row < left.rows(); ++row)
            for (I col = 0; col < left.cols(); ++col)
                if (tolerance == 0)
                    CHECK(left(row, col) == right(row, col));
                else
                    CHECK(left(row, col) == doctest::Approx(right(row, col)).epsilon(tolerance).scale(1));
    }

    // Tiny-test global table only: independent physical box coordinates join
    // U numbering and either tree SFC without borrowing production IDs/maps.
    X::Matrix PhysicalRows(const C::Domain &domain, int width)
    {
        const auto values = X::Read(domain.Dofs().CoupledField().Owned());
        const auto &fv = domain.Discretization();
        const auto centers = fv.PreparedGeometry().IsCartesian() ? G::CompactCenters(fv) : X::Centers(fv);
        X::Matrix local = X::Matrix::Zero(width * width, values.cols());
        std::vector<int> counts(size_t(width * width), 0);
        for (I row = 0; row < values.rows(); ++row)
        {
            const int x = int(std::floor(centers[size_t(row)][0] * width));
            const int y = int(std::floor(centers[size_t(row)][1] * width));
            REQUIRE(x >= 0);
            REQUIRE(x < width);
            REQUIRE(y >= 0);
            REQUIRE(y < width);
            const int index = x + width * y;
            ++counts[size_t(index)];
            local.row(index) = values.row(row);
        }
        MPI_Allreduce(MPI_IN_PLACE, counts.data(), int(counts.size()), MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, local.data(), int(local.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        if (fv.PreparedGeometry().IsCartesian())
        {
            // Independently enumerate all physical leaves and their solid
            // records. Each box must exist once; only active boxes have DOFs.
            std::vector<int> leafCounts(size_t(width * width), 0), activeCounts(size_t(width * width), 0);
            const auto read = fv.PreparedGeometry().MeshFacade().AcquireRead();
            const auto mesh = read.HostView();
            fv.PreparedGeometry().VisitSource([&](const auto &source)
                                              {
                if constexpr (!std::is_same_v<std::decay_t<decltype(source)>, DNDS::ssp<DNDS::Geom::UnstructuredMesh>>)
                {
                    const auto solid = source.solid.AcquireRead();
                    for (I leaf = 0; leaf < source.space.Cells().NumOwned(); ++leaf)
                    {
                        const DNDS::Geom::Elem::Quadrature rule(DNDS::Geom::Elem::Element{mesh.CellType(leaf)}, 1);
                        const auto point = mesh.CellMap(leaf, std::get<0>(rule.GetQuadraturePointInfo(0))).point;
                        const int x = int(std::floor(point[0] * width)), y = int(std::floor(point[1] * width));
                        REQUIRE(x >= 0);
                        REQUIRE(x < width);
                        REQUIRE(y >= 0);
                        REQUIRE(y < width);
                        const size_t index = size_t(x + width * y);
                        ++leafCounts[index];
                        activeCounts[index] += solid.HostView().IsActive(leaf);
                    }
                } });
            MPI_Allreduce(MPI_IN_PLACE, leafCounts.data(), int(leafCounts.size()), MPI_INT, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, activeCounts.data(), int(activeCounts.size()), MPI_INT, MPI_SUM, MPI_COMM_WORLD);
            for (size_t i = 0; i < counts.size(); ++i)
            {
                CHECK(leafCounts[i] == 1);
                CHECK(counts[i] == activeCounts[i]);
            }
        }
        else
            for (int count : counts)
                CHECK(count == 1);
        return local;
    }
    void SeedPeriodic(C::Domain &domain, bool acm)
    {
        auto values = X::Read(domain.Dofs().CoupledField().Owned());
        const auto &fv = domain.Discretization();
        const auto centers = fv.PreparedGeometry().IsCartesian() ? G::CompactCenters(fv) : X::Centers(fv);
        const double pi = std::acos(-1.);
        for (I row = 0; row < values.rows(); ++row)
        {
            const auto &x = centers[size_t(row)];
            const double u = .15 + .02 * std::sin(2 * pi * x[1]);
            const double v = -.04 + .01 * std::cos(2 * pi * x[0]);
            if (acm)
                values.row(row) << u, v, 0, .01 * std::sin(2 * pi * x[0]);
            else
            {
                const double rho = 1 + .03 * std::cos(2 * pi * x[0]);
                const double p = 1 + .02 * std::sin(2 * pi * x[1]);
                values.row(row) << rho, rho * u, rho * v, 0, p / .4 + .5 * rho * (u * u + v * v);
            }
        }
        X::Upload(domain.Dofs().CoupledField().Owned(), values, {domain.Discretization().Device(), nullptr});
    }
}

TEST_CASE("Cartesian Simulation ordinary factory and periodic stepping match independent unstructured cells")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    for (bool acm : {false, true})
    {
        auto settings = Settings(acm);
        // The cell-integrated linear norm can drop below 1e-12 before
        // the pressure component reaches its volume-weighted target.
        if (acm)
            settings.implicit.linear.absoluteTolerance = 0;
        C::TimeSettings time;
        time.method = acm ? "bdf2" : "ssprk3";
        C::Simulation cartesian(Config(settings, time), mpi.comm);
        CHECK(cartesian.GetDomain(0).Discretization().PreparedGeometry().IsCartesian());
        settings.mesh.kind = "unstructured";
        C::Simulation unstructured(Config(settings, time), mpi.comm,
                                   [](I, const C::DomainConfig &, const DNDS::MPIInfo &domainMpi)
                                   { return CauchyTest::PeriodicQuads(domainMpi, 4); });
        SeedPeriodic(cartesian.GetDomain(0), acm);
        SeedPeriodic(unstructured.GetDomain(0), acm);
        const auto initial = PhysicalRows(cartesian.GetDomain(0), 4);
        SameRows(initial, PhysicalRows(unstructured.GetDomain(0), 4));
        for (double dt : {.0001, .00015, .00012})
        {
            for (auto *simulation : {&cartesian, &unstructured})
            {
                const auto step = simulation->Advance(dt);
                REQUIRE_MESSAGE(step.accepted, step.reason);
                if (acm)
                {
                    const auto &report = simulation->GetDomain(0).LastImplicitStages().back();
                    REQUIRE(report.converged);
                    CHECK(report.residual.at(3) <= std::max(settings.implicit.absoluteTolerance,
                                                            settings.implicit.relativeTolerance * report.referenceResidual.at(3)));
                }
            }
            CHECK(cartesian.Time() == unstructured.Time());
            CHECK(cartesian.Step() == unstructured.Step());
            SameRows(PhysicalRows(cartesian.GetDomain(0), 4), PhysicalRows(unstructured.GetDomain(0), 4), 2e-9);
        }
        CHECK((PhysicalRows(cartesian.GetDomain(0), 4) - initial).norm() > 1e-8);
    }
}

TEST_CASE("Cartesian ACM admission checks pressure references per disconnected active component")
{
    C::TimeSettings time;
    time.method = "bdf2";
    for (int policy = 0; policy < 4; ++policy)
    {
        auto settings = Settings(true);
        auto &mesh = settings.mesh.cartesian;
        mesh.periodicAxes = {policy == 3, false, false};
        mesh.baseSize = .125;
        mesh.boundaryZones = {3, 4, 5, 5, 0, 0};
        C::CartesianSolidRegionSettings slab;
        slab.id = 7;
        slab.zone = 2;
        slab.region.kind = "box";
        slab.region.center = {.5, .5, 0};
        slab.region.halfExtents = {.25, 1, 0};
        mesh.solids = {slab};
        settings.boundaries["2"].kind = settings.boundaries["5"].kind = "slipWall";
        if (policy != 3)
        {
            settings.boundaries["3"].kind = policy < 2 ? "pressureOutlet" : "slipWall";
            settings.boundaries["4"].kind = policy == 0 ? "pressureOutlet" : "slipWall";
            for (const auto *zone : {"3", "4"})
                if (settings.boundaries[zone].kind == "pressureOutlet")
                    settings.boundaries[zone].state = {{"type", "primUP"}, {"state", {0, 0, 0, 0}}};
        }
        auto prepared = C::PrepareCartesianDomainGeometry(2, mesh, G::Communication());
        G::Visit<2>(prepared, [&](const auto &source)
                    {
            const auto summary = T::FindActiveComponents(source.space, source.solid);
            CHECK(summary.components == (policy == 3 ? 1 : 2)); });
        if (policy == 1 || policy == 2)
        {
            // One anchored + one closed, or two closed, cannot share one gauge.
            CHECK_THROWS_WITH(C::Domain("components", prepared, settings, time), doctest::Contains("multiple pressure nullspaces"));
        }
        else
        {
            C::Domain domain("components", prepared, settings, time);
            CHECK(domain.Discretization().HasPressureBoundary() == (policy == 0));
            CHECK(domain.CaptureStateSnapshot(false).PressureGauge().has_value() == (policy == 3));
        }
    }
}

TEST_CASE("Simulation recovers full Cartesian wall geometry after its bare CGNS input is removed")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    BoundaryWallTest::Fixture wall(mpi, 2, {{{.23, .23, 0}, {.77, .77, 0}, 42}});
    auto settings = Settings(false);
    auto &mesh = settings.mesh.cartesian;
    mesh.periodicAxes = {false, false, false};
    mesh.baseSize = .125;
    mesh.wall.file = wall.path;
    mesh.wall.readerRank = mpi.size - 1;
    mesh.wall.bodies.push_back({42, 2, "retired-wall", {{-1, "Box0"}}, 0, 0});
    settings.boundaries["2"].kind = "slipWall";
    // Exercise a nonzero band reaction. Use a relative linear solve so that
    // small integrated residuals still receive the requested BDF correction.
    settings.initialPrimitive[1] = .01;
    settings.implicit.linear.absoluteTolerance = 0;
    settings.bodyForcing.enabled = true;
    settings.bodyForcing.relaxationTime = .5;
    C::TimeSettings time;
    time.method = "bdf2";
    const auto config = Config(settings, time);
    const auto path = Path("cartesian-simulation-self-contained-");
    X::Matrix expected;
    std::array<uint64_t, 3> kinds{};
    {
        C::Simulation original(config, mpi.comm);
        G::Visit<2>(original.GetDomain(0).Discretization().PreparedGeometry(), [&](const auto &source)
                    {
            const auto read = source.solid.AcquireRead();
            for (I row = 0; row < source.space.Cells().NumOwned(); ++row)
                ++kinds[size_t(read.HostView().Record(row).kind)]; });
        MPI_Allreduce(MPI_IN_PLACE, kinds.data(), int(kinds.size()), MPI_UINT64_T, MPI_SUM, mpi.comm);
        for (auto count : kinds)
            CHECK(count > 0);
        REQUIRE(original.Advance(.001).accepted);
        const auto second = original.Advance(.0015);
        REQUIRE_MESSAGE(second.accepted, second.reason);
        original.WriteCheckpoint(path, true);
        REQUIRE(original.Advance(.0012).accepted);
        expected = PhysicalRows(original.GetDomain(0), 8);
    }
    // Only this test's file is removed. A configured re-import must now fail;
    // the archive path must rebuild its solid records without any classifier.
    Remove(wall.path);
    CHECK_FALSE(std::filesystem::exists(wall.path));
    CHECK_THROWS(C::PrepareCartesianDomainGeometry(2, mesh, G::Communication()));
    const auto factory = C::Simulation::RestartGeometryFactory(config, path, mpi.comm);
    REQUIRE(bool(factory));
    C::Simulation recovered(config, mpi.comm, factory);
    recovered.ReadCheckpoint(path);
    CHECK(recovered.Step() == 2);
    CHECK(recovered.Time() == doctest::Approx(.0025));
    G::Visit<2>(recovered.GetDomain(0).Discretization().PreparedGeometry(), [&](const auto &source)
                {
        std::array<uint64_t, 3> actual{};
        const auto read = source.solid.AcquireRead();
        for (I row = 0; row < source.space.Cells().NumOwned(); ++row)
            ++actual[size_t(read.HostView().Record(row).kind)];
        MPI_Allreduce(MPI_IN_PLACE, actual.data(), int(actual.size()), MPI_UINT64_T, MPI_SUM, mpi.comm);
        CHECK(actual == kinds); });
    REQUIRE(recovered.Advance(.0012).accepted);
    SameRows(expected, PhysicalRows(recovered.GetDomain(0), 8));
    Remove(path);
}

TEST_CASE("Cartesian accepted checkpoint reservation is transactional and internal BDF resumes")
{
    const auto settings = Settings(false);
    auto source = C::PrepareCartesianDomainGeometry(2, settings.mesh.cartesian, G::Communication());
    C::TimeSettings time;
    time.method = "bdf2";
    C::Domain direct("transaction", source, settings, time);
    SeedPeriodic(direct, false);
    REQUIRE(direct.Advance(.0001).accepted);
    const auto accepted = Path("cartesian-reservation-");
    direct.WriteCheckpoint(accepted, C::Json::object(), true);
    C::Domain resumed("transaction", source, settings, time);
    const auto before = X::Read(resumed.Dofs().CoupledField().Owned());
    auto candidate = resumed.PrepareCheckpoint(accepted, C::Json::object());
    {
        using Read = decltype(resumed.Dofs().CoupledField().Owned().Read());
        std::optional<Read> held;
        if (DNDS::MPIInfo(MPI_COMM_WORLD).rank == 0)
            held.emplace(resumed.Dofs().CoupledField().Owned().Read({resumed.Discretization().Device(), nullptr}));
        CHECK_THROWS(resumed.ReserveCheckpoint(candidate));
    }
    CHECK_THROWS(resumed.CommitCheckpoint(candidate));
    CHECK(resumed.Time() == 0);
    SameRows(before, X::Read(resumed.Dofs().CoupledField().Owned()), 0);
    resumed.ReserveCheckpoint(candidate);
    CHECK_THROWS(resumed.ReserveCheckpoint(candidate));
    resumed.CommitCheckpoint(candidate);
    CHECK_THROWS(resumed.CommitCheckpoint(candidate));
    SameRows(X::Read(direct.Dofs().CoupledField().Owned()), X::Read(resumed.Dofs().CoupledField().Owned()));
    Remove(accepted);

    C::OutputSettings output;
    output.implicit.exactCheckpoint = true;
    const C::Json metadata{{"output", output}};
    const auto internal = Path("cartesian-internal-bdf-");
    bool captured = false;
    direct.SetQuiescentObserver([&](const C::NonlinearSolveState &state)
                                {
        if (!captured && !state.terminal)
        {
            direct.WriteInternalCheckpoint(internal, metadata, state);
            captured = true;
        } });
    REQUIRE(direct.Advance(.00015).accepted);
    REQUIRE(captured);
    resumed.ReadCheckpoint(internal, metadata);
    REQUIRE(resumed.Advance(.00015).accepted);
    CHECK(resumed.Time() == direct.Time());
    SameRows(X::Read(direct.Dofs().CoupledField().Owned()), X::Read(resumed.Dofs().CoupledField().Owned()));
    Remove(internal);
}

TEST_CASE("Released Cartesian vortex and cylinder inputs resolve with bounded scientific controls")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    for (const char *name : {"isentropic_vortex", "acm_translating_vortex", "cylinder_re20", "acm_cylinder_re20"})
    {
        CAPTURE(name);
        const auto path = std::filesystem::path(DNDS_TEST_SOURCE_ROOT) / "cases/cauchy/cartesian" / (std::string(name) + ".json");
        std::ifstream input(path);
        REQUIRE(input.good());
        C::Json json;
        input >> json;
        const auto resolved = C::SimulationConfig::ResolveCollective(json, mpi.comm);
        REQUIRE(resolved.Domains().size() == 1);
        const auto &settings = resolved.Domains()[0].settings;
        CHECK(settings.mesh.kind == "cartesian");
        CHECK(settings.implicit.nIterCellSmoothScale == 0);
        CHECK(settings.checkpointFullMesh);
        CHECK(json.at("time").at("wallSeconds").get<double>() <= 600);
        if (std::string(name).find("vortex") != std::string::npos)
        {
            CHECK(settings.mesh.cartesian.periodicAxes[0]);
            CHECK(settings.mesh.cartesian.periodicAxes[1]);
            CHECK(json.at("time").at("tEnd") == 10);
        }
        else
        {
            CHECK(settings.mesh.cartesian.side == 128);
            CHECK(settings.mesh.cartesian.sizeRegions.size() == 5);
            CHECK(settings.mesh.cartesian.minimumSide == .0625);
            CHECK(settings.mesh.cartesian.solids.size() == 1);
            CHECK(settings.bodyForcing.enabled);
            CHECK(settings.bodyForcing.relaxationTime == .1);
            CHECK(settings.equation.viscosity == .05);
        }
        // Small geometry-ingress smoke only. The original case is resolved
        // unchanged above; this explicit coarse copy is not CFD evidence.
        auto mesh = settings.mesh.cartesian;
        // Keep a resolved wall and both fluid probes when the outer box grows.
        mesh.baseSize = mesh.side / 8;
        mesh.minimumSide = mesh.solids.empty() ? mesh.side / 32 : .25;
        mesh.maximumLevel = mesh.solids.empty() ? 5 : 9;
        for (auto &region : mesh.sizeRegions)
            region.size = std::max(region.size, mesh.minimumSide);
        const auto geometry = C::PrepareCartesianDomainGeometry(2, mesh, G::Communication());
        CHECK(geometry.IsCurrent());
        CHECK(geometry.IsCartesian());
    }
}
