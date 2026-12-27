#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Cauchy/Boundary/ShiftedWall.hpp"
#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Core/HistoryBatch.hpp"
#include "Cauchy/IO/OutputCoordinator.hpp"
#include "Cauchy/IO/RunControl.hpp"
#include "Cauchy/IO/PreparedImmersedWall.hpp"
#include "Cauchy/Boundary/BoundaryPointOperator.hpp"
#include "Cauchy/Physics/PointProperties.hpp"
#include "Cauchy/Discretization/ImmersedWall.hpp"
#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/Discretization/FiniteVolumePreparation.hpp"
#include "Cauchy/Discretization/SpatialPreparation.hpp"
#include "Cauchy/Discretization/ImmersedObservations.hpp"
#include "Cauchy/Discretization/ImmersedColumnKernels.hpp"
#include "Geom/Cartesian/SegmentQueries.hpp"
#include "Geom/Cartesian/WallFootprint.hpp"
#include "Cauchy/Discretization/ImmersedFluxProjection.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include "../Geom/BoundaryWallFixture.hpp"
#include <atomic>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <hdf5.h>
#include <numeric>
#include <unistd.h>

namespace
{
    namespace C = DNDS::Cauchy;
    using DNDS::Geom::tPoint;
    DNDS::MPIInfo mpi;
    std::atomic<int> traceBindings{0};
    std::atomic<int> loadSums{0};
    std::atomic<int> separateStationBindings{0};
    std::atomic<int> groupDescriptions{0};

    // Cover both blocking reductions and Runtime's lazy-wait variant.
    void CountReductions(int count, MPI_Datatype type, MPI_Op op)
    {
        // Thirteen real integral components per body in one packet.
        if (type == MPI_DOUBLE && op == MPI_SUM && (count == 13 || count == 26))
            ++loadSums;
        // FixedBindingBatch agrees its channels via ExchangeGroupDescriptions.
        if (type == MPI_UNSIGNED_CHAR && op == MPI_MAX)
            ++groupDescriptions;
    }

    std::vector<double> ReadImmersedOutput(hid_t file, const char *name);

    C::DomainSettings Settings()
    {
        C::DomainSettings s;
        s.mesh.kind = "cartesian";
        auto &mesh = s.mesh.cartesian;
        mesh.side = 4;
        mesh.origin = {-2, -2, 0};
        mesh.baseSize = .25;
        mesh.boundaryZones = {3, 4, 3, 3, 0, 0};
        mesh.solids.push_back({0, 2, {}});
        mesh.solids.front().region.radius = .5;
        mesh.sizeRegions.push_back({});
        mesh.sizeRegions.front().region.radius = .8;
        mesh.sizeRegions.front().size = .0625;
        s.equation.system = "incompressibleACM";
        s.equation.eos = "none";
        s.equation.transport = "Newtonian";
        s.equation.viscosity = .05;
        s.equation.acmBeta2 = 4;
        s.equation.referenceScales = {{"rho0", 1}, {"U0", 1}, {"L0", 1}, {"T0", 1}};
        s.initialState = {{"type", "primUP"}, {"state", {.25, 0, 0, 0}}};
        s.boundaries["2"].kind = "noSlipWall";
        s.boundaries["3"].kind = "velocityInlet";
        s.boundaries["4"].kind = "pressureOutlet";
        s.boundaries["3"].state = s.boundaries["4"].state = s.initialState;
        s.numerics.reconstruction = "gradient";
        s.numerics.limiter = s.numerics.p1Limiter = "none";
        s.numerics.positivity = s.numerics.faceFallback = false;
        s.numerics.viscousGradient = "polynomial";
        s.implicit.nIterCellSmoothScale = 0;
        s.implicit.diagonal = "block";
        s.implicit.jacobianAction = "assembled";
        s.implicit.linear.method = "ilu";
        s.implicit.linear.stopping = "fixedCount";
        s.implicit.linear.iterations = 2;
        s.implicit.minIterations = 1;
        s.implicit.iterations = 4;
        s.implicit.absoluteTolerance = 1e-11;
        s.implicit.rejectUnconvergedStages = true;
        s.immersedWall.enabled = true;
        s.immersedWall.motion.translationVelocity = {.25, 0, 0};
        return s;
    }

    C::SimulationConfig Config(const C::DomainSettings &s, const std::string &method = "bdf1")
    {
        return C::SimulationConfig::ResolveCollective({{"defaults", s},
                                                       {"time", {{"method", method}, {"steady", false}, {"dt", .08}, {"steps", 8}}},
                                                       {"output", {{"checkpointFullMesh", true}, {"checkpointInterval", 0}, {"visualizationInterval", 0}}}},
                                                      mpi.comm);
    }

    std::vector<double> Active(const C::Simulation &simulation)
    {
        const auto &d = simulation.GetDomain(0);
        const auto read = d.Dofs().CoupledField().Owned().Read();
        std::vector<double> values;
        d.Discretization().PreparedGeometry().VisitSource([&](const auto &source)
                                                          {
            if constexpr (!std::is_same_v<std::decay_t<decltype(source)>, DNDS::ssp<DNDS::Geom::UnstructuredMesh>>)
            {
                const auto &flags = source.solid.Activity().Flags();
                for (size_t i = 0; i < flags.size(); ++i)
                    if (flags[i])
                    {
                        const auto cell = source.numbering->LeafToCell(DNDS::index(i));
                        REQUIRE(cell != DNDS::UnInitIndex);
                        for (int d = 0; d < 4; ++d)
                            values.push_back(read.View()(cell, d));
                    }
            } });
        return values;
    }

    void Coflow(C::Simulation &simulation, double pressure = 0)
    {
        const auto values = Active(simulation);
        double error = 0;
        for (size_t i = 0; i < values.size(); ++i)
        {
            CHECK(std::isfinite(values[i]));
            error = std::max(error, std::abs(values[i] - (i % 4 == 0 ? .25 : i % 4 == 3 ? pressure
                                                                                        : 0)));
        }
        CHECK(error < 1e-12);
        const auto loads = simulation.MeasureImmersedLoads();
        const auto diagnostics = simulation.GetDomain(0).Diagnostics(simulation.Config().Domains().front().settings, {2});
        for (int j = 0; j < 3; ++j)
            CHECK(std::abs(diagnostics[5 + j] - loads.pressureForce[j] - loads.viscousForce[j]) < 1.e-13);
        CHECK(loads.maximumSpeed == .25);
        CHECK(std::abs(loads.area - std::acos(-1.)) < 1e-12);
        CHECK(DNDS::Geom::tPointConstMap(loads.pressureForce.data()).norm() < 1e-11);
        CHECK(DNDS::Geom::tPointConstMap(loads.viscousForce.data()).norm() < 1e-11);
        if (mpi.size > 1)
            CHECK(loads.remoteDonors > 0);
    }
}

extern "C" int MPI_Allreduce(const void *in, void *out, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm)
{
    CountReductions(count, type, op);
    return PMPI_Allreduce(in, out, count, type, op, comm);
}

extern "C" int MPI_Iallreduce(const void *in, void *out, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm, MPI_Request *request)
{
    CountReductions(count, type, op);
    return PMPI_Iallreduce(in, out, count, type, op, comm, request);
}

// Runtime agrees the exact inherited channel when compiling a binding.
// Count IBM trace preparation independently of other FV protocols. A
// standalone column Bind would also broadcast its individual channel.
extern "C" int MPI_Bcast(void *buffer, int count, MPI_Datatype type, int root, MPI_Comm comm)
{
    const auto result = PMPI_Bcast(buffer, count, type, root, comm);
    constexpr char channel[] = "immersed-traces";
    if (result == MPI_SUCCESS && type == MPI_CHAR && count == int(sizeof(channel) - 1) &&
        std::memcmp(buffer, channel, sizeof(channel) - 1) == 0)
        ++traceBindings;
    constexpr char station[] = "immersed-stations";
    if (result == MPI_SUCCESS && type == MPI_CHAR && count >= int(sizeof(station) - 1) &&
        std::memcmp(buffer, station, sizeof(station) - 1) == 0)
        ++separateStationBindings;
    return result;
}

TEST_CASE("Projected IBM reuses each stage binding while sampling fresh donor means")
{
    namespace R = DNDS::Runtime;
    auto settings = Settings();
    settings.implicit.collectiveChecks = true;
    C::Simulation simulation(Config(settings), mpi.comm);
    auto &domain = simulation.GetDomain(0);
    const auto &fv = domain.Discretization();
    const auto faces = fv.BoundaryFaces();
    using Preparation = C::FiniteVolumePreparation;
    const Preparation::Input projected{fv.PreparedGeometry(), fv.Settings(), fv.Equation(), {}, {}};
    CHECK_THROWS(Preparation::Build(mpi, {projected, projected}));
    REQUIRE(Preparation::Build(mpi, {projected}).front().has_value());
    auto first = C::EquationDofOperations::NewVector(domain.Dofs());
    auto second = C::EquationDofOperations::NewVector(domain.Dofs());
    auto residual = C::EquationDofOperations::NewVector(domain.Dofs());
    auto a = fv.BuildReconstructionState(first);
    auto b = fv.BuildReconstructionState(second);
    auto work = fv.BuildWorkspace(first);
    R::EagerEngine engine;
    const auto compute = engine.CreateCPUStream();
    const auto sample = [&](auto &state, auto &reconstruction, double pressure, double time)
    {
        {
            auto write = state.CoupledField().Owned().Write();
            auto rows = write.View();
            for (DNDS::index cell = 0; cell < rows.RowCount(); ++cell)
            {
                rows(cell, 0) = .25;
                rows(cell, 1) = rows(cell, 2) = 0;
                rows(cell, 3) = pressure;
            }
        }
        fv.Evaluate(state, residual, reconstruction, *work, engine, compute, time);
        REQUIRE(work->immersed);
        const auto read = work->immersed->Read();
        for (size_t row = 0; row < faces.size(); ++row)
            if (faces[row].zone == 2)
                CHECK(read.View()(row, 3) == doctest::Approx(pressure));
    };
    const int before = traceBindings;
    sample(first, *a, 1., 0.);
    CHECK(traceBindings == before + 1);
    if (mpi.size > 1)
    {
        // Both bindings and clocks are individually valid. Only one rank
        // would enter collective preparation for the cold second binding.
        CHECK_THROWS_WITH(fv.Evaluate(mpi.rank ? first : second, residual, mpi.rank ? *a : *b, *work, engine, compute, 0.),
                          doctest::Contains("trace cache selection differs"));
        CHECK_THROWS_WITH(fv.Evaluate(first, residual, *a, *work, engine, compute, mpi.rank ? 0. : 1.e-9),
                          doctest::Contains("trace cache selection differs"));
        CHECK(traceBindings == before + 1);
    }
    sample(second, *b, 2., 0.);
    CHECK(traceBindings == before + 2);
    // A rank-local storage mismatch must reject before preparing a new
    // pose and leave the prior stage usable on every participant.
    CHECK_THROWS(fv.Evaluate(mpi.rank ? first : second, residual, *a, *work, engine, compute, 1.e-9));
    sample(first, *a, 3., 0.);
    sample(second, *b, 4., 0.);
    CHECK(traceBindings == before + 2);
    sample(first, *a, 5., 1.e-9);
    sample(first, *a, 6., 1.e-9);
    CHECK(traceBindings == before + 3);
    if (mpi.size > 1)
    {
        // Reserve the destination on one nonempty rank. The trace candidate
        // has been bound, but the joint mean round cannot be admitted.
        const auto &ghost = first.CoupledField().Ghost();
        const int blocked = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Min>(ghost.RowCount() ? mpi.rank : mpi.size, mpi.comm);
        REQUIRE(blocked < mpi.size);
        {
            std::optional<R::Array<DNDS::real>::ReadLease> held;
            if (mpi.rank == blocked)
                held.emplace(ghost.Read());
            CHECK_THROWS(fv.Evaluate(first, residual, *a, *work, engine, compute, 2.e-9));
        }
        CHECK(traceBindings == before + 4);
        sample(first, *a, 7., 1.e-9);
        CHECK(traceBindings == before + 4);
        sample(first, *a, 8., 2.e-9);
        sample(first, *a, 9., 2.e-9);
        CHECK(traceBindings == before + 5);
    }
}

TEST_CASE("Prepared IBM residual reuses the published face traces")
{
    auto s = Settings();
    SUBCASE("Moving projected ACM") {}
    SUBCASE("Stationary reconstructed ACM") { s.immersedWall.motion = {}; }
    SUBCASE("Stationary Fu shear and heat")
    {
        s.immersedWall.motion = {};
        s.equation = C::EquationSettings{};
        s.equation.transport = "NewtonianFourier";
        s.equation.viscosity = .001;
        s.initialState = nullptr;
        s.initialPrimitive = {1., .05, 0., 0., 1.};
        for (auto zone : {"3", "4"})
        {
            s.boundaries[zone] = C::BoundarySettings{};
            s.boundaries[zone].kind = "farfield";
            s.boundaries[zone].primitive = s.initialPrimitive;
        }
        s.boundaries["2"].thermal = "isothermal";
        s.boundaries["2"].temperature = .98;
        s.execution.overlap = false;
        auto &model = s.numerics.wallModel;
        model.eta = model.lambda = 0;
        model.search.enabled = true;
        model.search.zones = {2};
        model.search.minHeight = .12;
        model.search.maxHeight = .68;
        model.search.stations = 5;
    }
    C::Simulation simulation(Config(s), mpi.comm);
    auto &domain = simulation.GetDomain(0);
    const auto &fv = domain.Discretization();
    auto &state = domain.Dofs();
    auto reference = C::EquationDofOperations::NewVector(state);
    auto replay = C::EquationDofOperations::NewVector(state);
    auto reconstruction = fv.BuildReconstructionState(state);
    auto work = fv.BuildWorkspace(state);
    DNDS::Runtime::EagerEngine engine;
    const auto stream = engine.CreateCPUStream();
    fv.Evaluate(state, reference, *reconstruction, *work, engine, stream);
    REQUIRE(bool(work->immersedColumns) == s.numerics.wallModel.search.enabled);
    REQUIRE(bool(work->owner->shiftedWallSites) == s.immersedWall.Reconstructed());
    REQUIRE(bool(work->immersed) == !s.immersedWall.Reconstructed());
    const auto &traces = work->immersedColumns ? work->immersedColumns->Traces()
                         : work->immersed      ? *work->immersed
                                               : *work->owner->shiftedWallSites;
    const auto version = traces.Version();
    const auto halo = state.CoupledField().Ghost().Version();
    fv.SubmitPreparedResidual(state, replay, reconstruction, work, engine, stream).WaitHost();
    CHECK(traces.Version() == version);
    CHECK(state.CoupledField().Ghost().Version() == halo);
    const auto a = reference.CoupledField().Owned().Read(), b = replay.CoupledField().Owned().Read();
    double error = 0;
    for (DNDS::index i = 0; i < a.View().RowCount(); ++i)
        for (DNDS::index j = 0; j < a.View().Width(); ++j)
        {
            const double delta = std::abs(a.View()(i, j) - b.View()(i, j));
            REQUIRE(std::isfinite(delta));
            error = std::max(error, delta);
        }
    CHECK(error < 1.e-12);
}

TEST_CASE("IBM placement weights numerical active centers")
{
    if (mpi.size < 2)
        return;
    auto settings = Settings();
    settings.immersedWall.motion = {};
    // Put the obstacle in one quadrant so equal leaf cuts exceed the
    // weighted trigger on both two and four ranks.
    settings.mesh.cartesian.solids.front().region.center = {.55, .54, 0};
    settings.mesh.cartesian.solids.front().region.radius = .9;
    settings.mesh.cartesian.sizeRegions.clear();
    settings.mesh.cartesian.baseSize = .125;
    settings.immersedWall.activeToInactiveWeight = 1;
    C::Simulation equal(Config(settings), mpi.comm);
    settings.immersedWall.activeToInactiveWeight = 20;
    C::Simulation weighted(Config(settings), mpi.comm);
    const auto measure = [&](const C::Simulation &sim)
    {
        std::array<double, 3> result{};
        sim.GetDomain(0).Discretization().PreparedGeometry().VisitSource([&](const auto &source)
                                                                         {
            if constexpr (!std::is_same_v<std::decay_t<decltype(source)>, DNDS::ssp<DNDS::Geom::UnstructuredMesh>>)
            {
                for (auto active : source.solid.Activity().Flags())
                    ++result[active ? 0 : 1];
                result[2] = 20 * result[0] + result[1];
            } });
        result[0] = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(result[0], mpi.comm);
        result[1] = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(result[1], mpi.comm);
        result[2] = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Max>(result[2], mpi.comm);
        return result;
    };
    const auto a = measure(equal), b = measure(weighted);
    CHECK(a[0] == b[0]);
    CHECK(a[1] == b[1]);
    CHECK(b[2] <= a[2] + 20);
    if (mpi.size == 2 || mpi.size == 4)
    {
        CHECK(a[2] > 1.1 * (20 * a[0] + a[1]) / mpi.size + 20);
        CHECK(b[2] < a[2]);
        CHECK(b[2] <= (20 * b[0] + b[1]) / mpi.size + 20);
    }
    if (!mpi.rank)
        MESSAGE("IBM placement active=", a[0], " inactive=", a[1], " peak(20A+I) equal=", a[2], " weighted=", b[2]);
    for (auto value : Active(weighted))
        CHECK(std::isfinite(value));
}

TEST_CASE("Stationary reconstructed IBM uses one physical half disk on a slip root side")
{
    auto s = Settings();
    s.immersedWall.motion = {};
    CHECK(s.immersedWall.activeToInactiveWeight == 20);
    auto &mesh = s.mesh.cartesian;
    mesh.sizeRegions.front().size = .125;
    mesh.wall.symmetrySide = 2;
    mesh.origin[1] = 0;
    mesh.boundaryZones[2] = 5;
    s.boundaries["5"].kind = "slipWall";
    C::Simulation simulation(Config(s), mpi.comm);
    const auto before = simulation.MeasureImmersedLoads();
    CHECK(before.area == doctest::Approx(std::acos(-1.) * .5));
    REQUIRE(simulation.GetDomain(0).Residual().ComponentNumber() == 4);
    CHECK(simulation.MeasureImmersedLoads().area == doctest::Approx(before.area));
    s.immersedWall.activeToInactiveWeight = .5;
    CHECK_THROWS(Config(s));
    s.immersedWall.activeToInactiveWeight = 1;
    s.boundaries["5"].kind = "noSlipWall";
    CHECK_THROWS(Config(s));
    s.boundaries["5"].kind = "slipWall";
    s.immersedWall.motion.translationVelocity = {.01, 0., 0.};
    CHECK_THROWS(Config(s));
}

TEST_CASE("A fixed imported reentrant wall uses the final tree certificates and one physical force rule")
{
    const BoundaryWallTest::Fixture fixture(mpi, 2, {{{0, 0, 0}, {5, 5, 0}}}, false, 0, 5);
    auto s = Settings();
    s.immersedWall.motion = {};
    s.initialState = {{"type", "primUP"}, {"state", {0., 0., 0., 0.}}};
    s.boundaries["3"].state = s.boundaries["4"].state = s.initialState;
    auto &mesh = s.mesh.cartesian;
    mesh.solids.clear();
    mesh.sizeRegions.clear();
    mesh.side = 12;
    mesh.origin = {-3.5, -3.5, 0};
    mesh.baseSize = .375;
    mesh.wall.file = fixture.path;
    mesh.wall.bodies.push_back({23, 2, "notched", {{-1, "Box0"}}, .1875, 0.});
    mesh.wall.maximumFacetsPerRound = 3;
    // The two fluid centers above the concave opening are connected,
    // yet one path to an off-center face site crosses the corner twice.
    CHECK_NOTHROW(C::Simulation(Config(s), mpi.comm));
    mesh.wall.requireInteriorFaceVisibility = true;
    CHECK_THROWS(C::Simulation(Config(s), mpi.comm));
    mesh.wall.bodies.front().size *= .5;
    C::Simulation fixed(Config(s), mpi.comm);
    const auto &geometry = fixed.GetDomain(0).Discretization().PreparedGeometry();
    REQUIRE(geometry.Immersed()->stationary);
    const auto &support = *geometry.Immersed()->stationary;
    CHECK(support.Counters().peakReceived <= 3);
    CHECK_THROWS(support.Centers());
    const auto band = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(support.Counters().bandCenters, mpi.comm);
    CHECK(band > 0);
    const auto before = fixed.LastImmersedUpdate().solid;
    REQUIRE(fixed.Advance(.001).accepted);
    CHECK(fixed.LastImmersedUpdate().solid == before);
    CHECK(fixed.MeasureImmersedLoads().area == doctest::Approx(28));

    // Exercise the imported-wall visibility exchange with a wall-local
    // column on each physical facet. Analytical bodies take a separate path.
    auto gas = s;
    gas.equation = C::EquationSettings{};
    gas.equation.transport = "NewtonianFourier";
    gas.equation.viscosity = .0001;
    gas.initialState = nullptr;
    gas.initialPrimitive = {1, 0, 0, 0, 1};
    gas.execution.overlap = false;
    for (auto zone : {"3", "4"})
    {
        gas.boundaries[zone] = C::BoundarySettings{};
        gas.boundaries[zone].kind = "farfield";
        gas.boundaries[zone].primitive = gas.initialPrimitive;
    }
    gas.boundaries["2"].thermal = "isothermal";
    gas.boundaries["2"].temperature = 1;
    auto &model = gas.numerics.wallModel;
    model.eta = model.lambda = 0;
    model.search.enabled = true;
    model.search.minHeight = .12;
    model.search.maxHeight = .4;
    model.search.maxCenterOffset = .2;
    model.search.stations = 5;
    model.search.zones = {2};
    C::Simulation columns(Config(gas), mpi.comm);
    const auto loads = columns.MeasureImmersedLoads();
    CHECK(loads.area == doctest::Approx(28));
    CHECK(loads.equilibriumSites > 0);
    CHECK(std::abs(loads.heatIntoWall) < 1e-11);

    s.immersedWall.motion.translationVelocity[0] = .01;
    CHECK_THROWS(C::Simulation(Config(s), mpi.comm));
}

TEST_CASE("Shifted wall traces use physical normals and preserve pressure with heating")
{
    using S = C::ShiftedWall;
    std::array<double, S::Width> site{};
    site[S::Law] = S::Isothermal;
    site[S::Gamma] = 1.4;
    site[S::RT] = 2;
    S::State u{1, .5, 0, 0, 2.625};
    REQUIRE(S::Apply(site, u, u, false));
    CHECK(u[0] == doctest::Approx(.5));
    CHECK(u[1] == 0);
    CHECK(u[4] == doctest::Approx(2.5));
    CHECK(S::Pressure(u, 1.4) == doctest::Approx(1.));
    S::State v{1, 2, 3, 4}, b{1, .5, 0, 9};
    site[S::Gamma] = 0;
    site[S::Law] = S::Slip;
    site[S::Normal] = site[S::Normal + 1] = std::sqrt(.5);
    REQUIRE(S::Apply(site, b, v, true));
    CHECK(v[0] == doctest::Approx(-.5));
    CHECK(v[1] == doctest::Approx(.5));
    CHECK(v[2] == 3);
    CHECK(v[3] == 4);
    C::Vector3 energy{5, 2.5, 0};
    S::Insulate(site, {2, 1, 0}, 2.5, energy);
    CHECK(energy[0] == doctest::Approx(1.25));
    CHECK(energy[1] == doctest::Approx(-1.25));
    CHECK(energy[2] == 0);
}

TEST_CASE("Shifted wall mean states are P0 at both sites even for oblique slip")
{
    using S = C::ShiftedWall;
    std::array<double, S::Width> site{};
    site[S::Gamma] = 1.4;
    site[S::Normal] = .6;
    site[S::Normal + 1] = .8;
    site[S::RT] = 2;
    const S::State inside{1, .5, 0, 0, 2.625};
    site[S::Law] = S::Isothermal;
    auto outside = inside;
    REQUIRE(S::ApplyMean(site, outside, true));
    CHECK(outside[0] == doctest::Approx(.5));
    CHECK(outside[1] / outside[0] == doctest::Approx(-.5));
    CHECK(S::Pressure(outside, 1.4) == doctest::Approx(1));
    auto shifted = inside;
    REQUIRE(S::Apply(site, S::State{1, .25, 0, 0, 2.53125}, shifted, true));
    CHECK(shifted[1] == doctest::Approx(0));
    site[S::Law] = S::Slip;
    outside = inside;
    REQUIRE(S::ApplyMean(site, outside, true));
    CHECK(outside[1] == doctest::Approx(.14));
    CHECK(outside[2] == doctest::Approx(-.48));
    CHECK(outside[4] == doctest::Approx(inside[4]));
    site[S::Law] = S::NoSlip;
    outside = inside;
    REQUIRE(S::ApplyMean(site, outside, false));
    CHECK(outside[0] == 1);
    CHECK(outside[1] == 0);
    CHECK(outside[4] == doctest::Approx(2.5));
}

TEST_CASE("Stationary reconstructed curvature recovers rotated quadratic gradients and reports rank loss")
{
    using DNDS::Geom::tGPoint;
    using DNDS::Geom::tPoint;
    std::vector<std::pair<DNDS::index, tPoint>> offsets;
    offsets.emplace_back(0, tPoint(.12, .16, 0));
    offsets.emplace_back(1, tPoint(-.04, .03, 0));
    offsets.emplace_back(2, tPoint(-.08, .02, 0));
    const auto planar = C::ImmersedCurvature::Fit(2, .1, offsets);
    CHECK(planar.complete);
    CHECK_FALSE(C::ImmersedCurvature::Fit(3, .1, offsets).complete);
    offsets.emplace_back(3, tPoint(.04, .02, .25));
    const auto spatial = C::ImmersedCurvature::Fit(3, .1, offsets);
    REQUIRE(spatial.complete);
    tGPoint hessian;
    hessian << 1, 2, 3, 2, 5, 6, 3, 6, 7;
    tGPoint recovered = tGPoint::Zero();
    for (const auto &e : spatial.entries)
        recovered += (hessian * offsets[e.neighbor].second) * e.coefficient.transpose();
    CHECK((recovered - hessian).norm() < 1e-12);
}

TEST_CASE("Immersed load observation preserves accepted LVR fields, diagnostics and the next step")
{
    auto s = Settings();
    s.immersedWall.motion = {};
    s.mesh.cartesian.sizeRegions.front().size = .125;
    s.equation = C::EquationSettings{};
    s.equation.transport = "NewtonianFourier";
    s.equation.viscosity = .001;
    s.initialState = nullptr;
    s.initialPrimitive = {1., .05, 0., 0., 1.};
    for (auto zone : {"3", "4"})
    {
        s.boundaries[zone] = C::BoundarySettings{};
        s.boundaries[zone].kind = "farfield";
        s.boundaries[zone].primitive = s.initialPrimitive;
    }
    s.numerics.reconstruction = "variational";
    s.numerics.cfv.maxOrder = 2;
    s.numerics.cfv.intOrder = 3;
    s.numerics.cfv.SORInstead = false;
    s.numerics.limiter = "LVR";
    s.numerics.p1Limiter = "Barth";
    s.numerics.limitedVR = DNDS::CFV::LimitedVRSettings::ForVariant("v3");
    s.implicit.rejectUnconvergedStages = false;
    const auto config = Config(s);
    C::Simulation observed(config, mpi.comm), control(config, mpi.comm);
    const auto cold = observed.MeasureImmersedLoads(0);
    REQUIRE(cold.sites > 0);
    CHECK(cold.stateFallbacks == cold.sites);
    // If the solver prepares the initial field, its result takes precedence
    // over the cold record. The observer itself must never run a sweep.
    (void)observed.GetDomain(0).Residual();
    (void)control.GetDomain(0).Residual();
    CHECK(observed.MeasureImmersedLoads(0).stateFallbacks == 0);
    REQUIRE(observed.Advance(.001).accepted);
    REQUIRE(control.Advance(.001).accepted);
    auto &domain = observed.GetDomain(0);
    const auto &settings = observed.Config().Domains().front().settings;
    const auto before = domain.Diagnostics(settings, {});
    REQUIRE(std::isfinite(before[4]));
    {
        // Keep read leases live throughout the observation and its cache hit.
        const auto snapshot = domain.CaptureStateSnapshot(true);
        REQUIRE(snapshot.Reconstruction());
        REQUIRE(snapshot.LimitedVRHistory());
        const auto load = observed.MeasureImmersedLoads(0);
        REQUIRE(load.sites > 0);
        CHECK(load.stateFallbacks == 0);
        const auto again = observed.MeasureImmersedLoads(0);
        CHECK(load.pressureForce == again.pressureForce);
        CHECK(load.viscousForce == again.viscousForce);
        const auto measured = domain.Diagnostics(settings, {2});
        for (int d = 0; d < 3; ++d)
            CHECK(measured[5 + d] == doctest::Approx(load.pressureForce[d] + load.viscousForce[d]));
        CHECK_THROWS(observed.MeasureImmersedLoads(93));
        CHECK(domain.Diagnostics(settings, {}) == before);
    }
    REQUIRE(observed.Advance(.001).accepted);
    REQUIRE(control.Advance(.001).accepted);
    CHECK(Active(observed) == Active(control));
}

TEST_CASE("Stationary reconstructed IBM preserves equilibrium across direct P1 and modal sweeps")
{
    for (bool gas : {false, true})
        for (int order : {0, 1, 2, 3})
        {
            CAPTURE(gas);
            CAPTURE(order);
            auto s = Settings();
            s.immersedWall.motion = {};
            s.mesh.cartesian.solids[0].region.center = {.013, .021, 0};
            s.mesh.cartesian.sizeRegions.front().size = .125;
            s.initialState = {{"type", "primUP"}, {"state", {0., 0., 0., 0.}}};
            s.boundaries["3"].state = s.boundaries["4"].state = s.initialState;
            if (gas)
            {
                s.equation = C::EquationSettings{};
                s.initialState = nullptr;
                s.initialPrimitive = {1., 0., 0., 0., 1.};
                for (const auto *zone : {"3", "4"})
                {
                    s.boundaries[zone] = C::BoundarySettings{};
                    s.boundaries[zone].kind = "farfield";
                    s.boundaries[zone].primitive = s.initialPrimitive;
                }
                if (order == 1)
                    s.boundaries["2"].kind = "slipWall";
                else
                {
                    s.equation.transport = "NewtonianFourier";
                    s.equation.viscosity = .001;
                    if (order != 2)
                    {
                        s.boundaries["2"].thermal = "isothermal";
                        s.boundaries["2"].temperature = 1;
                    }
                }
            }
            if (order)
            {
                s.numerics.reconstruction = "variational";
                s.numerics.cfv.maxOrder = order;
                s.numerics.cfv.intOrder = order == 3 ? 5 : 3;
                s.numerics.cfv.SORInstead = order == 2;
            }
            C::Simulation flow(Config(s), mpi.comm);
            REQUIRE(flow.Advance(.001).accepted);
            const auto loads = flow.MeasureImmersedLoads();
            CHECK(loads.area == doctest::Approx(std::acos(-1.)));
            CHECK(loads.sites > 0);
            CHECK(loads.stateFallbacks == 0);
            CHECK(loads.leakage < 1e-10);
            CHECK(std::abs(loads.heatIntoWall) < 1e-10);
            CHECK(loads.pressureGradientDefect < 1e-10);
            CHECK(std::abs(loads.pressureForce[0]) + std::abs(loads.pressureForce[1]) < 1e-10);
            CHECK(std::abs(loads.viscousForce[0]) + std::abs(loads.viscousForce[1]) < 1e-10);
            const auto &domain = flow.GetDomain(0);
            const auto read = domain.Dofs().CoupledField().Owned().Read();
            double defect = 0;
            for (DNDS::index i = 0; i < domain.Dofs().Space().OwnedRows(); ++i)
                for (int c = 0; c < (gas ? 5 : 4); ++c)
                {
                    const double exact = !gas ? 0 : c == 0 ? 1
                                                : c == 4   ? 2.5
                                                           : 0;
                    defect = std::max(defect, std::abs(read.View()(i, c) - exact));
                }
            CHECK(defect < 1e-10);
        }
}

TEST_CASE("Projected quadrature tiles partition tilted wall facets and reproduce constant loads")
{
    using DNDS::Geom::Cartesian::WallFootprint;
    for (const double x : {0., .1, .7, 4.})
        for (const double y : {0., .3, 1.})
            for (const double offset : {-.23, .38})
                for (const int split : {1, 2, 5})
                {
                    const tPoint n = tPoint(x, y, 1.).normalized();
                    const auto project = [&](const tPoint &p) -> tPoint
                    { return p + (offset - p.dot(n)) * n; };
                    const auto a = project({0, 0, 0}), b = project({1, 0, 0}), c = project({1, 1, 0}), d = project({0, 1, 0});
                    const tPoint tri[2][3] = {{a, b, c}, {a, c, d}};
                    double sum[2]{};
                    for (int j = 0; j < split; ++j)
                        for (int k = 0; k < split; ++k)
                        {
                            const double h = 1. / split;
                            WallFootprint tile{{(j + .5) * h, (k + .5) * h, 0}, -tPoint::UnitZ(), {tPoint::UnitX(), tPoint::UnitY()}, {.5 * h, .5 * h}, 3};
                            double area = 0;
                            tPoint witness;
                            for (int i = 0; i < 2; ++i)
                            {
                                const auto part = tile.Overlap({tri[i], 3}, n, witness);
                                CHECK(part >= 0);
                                area += part;
                                sum[i] += part;
                                CHECK(tile.Overlap({tri[i], 3}, -n, witness) == 0);
                                CHECK(tile.Overlap({tri[i], 3}, tPoint::UnitX(), witness) == 0);
                            }
                            CHECK(std::abs(area - h * h * n.z()) < 1.e-14);
                        }
                    for (double mass : sum)
                        CHECK(std::abs(mass - .5 * n.z()) < 1.e-14);
                }
}

TEST_CASE("Immersed normal rays honor half-open contacts and physical area fractions")
{
    using DNDS::Geom::Cartesian::SegmentInterval;
    SegmentInterval x;
    CHECK_FALSE(x.Clip(.5, 0, 0, .5));
    CHECK(x.Clip(.5, 0, .5, 1));
    CHECK(x.Clip(.75, -1, .25, .5));
    CHECK(x.begin == doctest::Approx(.25));
    CHECK(x.end == doctest::Approx(.5));
    CHECK_FALSE(x.Clip(0, 1, .5, .75));
    using S = C::ShiftedWall;
    std::array<double, S::Width> record{};
    record[S::Normal + 1] = 1;
    std::array<C::ImmersedFluxWeight, 2> q{{{0, .5}, {1, 1.5}}};
    std::array<std::array<double, 6>, 2> samples{{{2, 0, 0, 4, 0, 0}, {3, 0, 0, 5, 0, 0}}};
    const auto corrected = [&]()
    {
        using Sample = std::array<double, 6>;
        const auto value = [](Sample &sample)
        {
            return [&sample](int, int d)
            { return sample[d]; };
        };
        C::SumImmersedFlux({0, 2, 0}, [&](int i, int)
                           { return q[i]; }, 1, value(samples[0]), value(samples[1]), [&](int, int d) -> double &
                           { return record[d]; });
        S::State diffusion{0, -4, 6, 0, -10};
        S::ReplaceShearHeat(record, {1, 0, 0, 0, 2.5}, diffusion);
        return diffusion;
    };
    const auto resolved = corrected();
    CHECK(resolved[1] == -4);
    CHECK(resolved[4] == -10);
    samples[0][4] = 1;
    const auto mixed = corrected();
    CHECK(mixed[1] == doctest::Approx(-4));
    CHECK(mixed[2] == 6);
    CHECK(mixed[4] == doctest::Approx(-9.5));
    samples[1][4] = 2;
    const auto all = corrected();
    CHECK(all[1] * 2 == doctest::Approx(-11));
    CHECK(all[2] == 6);
    CHECK(all[4] * 2 == doctest::Approx(-19));
}

TEST_CASE("Projected model retains normal stress and work, including at a grazing receiver")
{
    using S = C::ShiftedWall;
    std::array<double, S::Width> record{};
    record[S::Normal] = .6;
    record[S::Normal + 1] = .8;
    // A true zero footprint removes the full resolved shear and heat.
    const auto unused = [](int, int)
    { return 0.; };
    C::SumImmersedFlux({0, 0, 0}, [](int, int)
                       { return C::ImmersedFluxWeight{}; }, 0, unused, unused, [&](int, int d) -> double &
                       { return record[d]; });
    CHECK(record[S::Fraction] == 1);
    for (const double un : {-.125, 0., .25})
        for (const double mismatch : {-3., 4.})
        {
            const S::State primitiveTrace{2, 1.2 * un, 1.6 * un, 0, 4};
            // Vary the unresolved shear while keeping the normal load 5.
            S::State viscous{0, 3 - .8 * mismatch, 4 + .6 * mismatch, 9, 13};
            const auto initial = viscous;
            S::ReplaceShearHeat(record, primitiveTrace, viscous);
            CHECK(viscous[0] == 0);
            CHECK(viscous[1] == doctest::Approx(3));
            CHECK(viscous[2] == doctest::Approx(4));
            CHECK(viscous[3] == 0);
            CHECK(viscous[4] == doctest::Approx(5 * un));
            auto supplied = record;
            supplied[S::Model] = .8;
            supplied[S::Model + 1] = -.6;
            supplied[S::Model + 3] = 2.;
            viscous = initial;
            S::ReplaceShearHeat(supplied, primitiveTrace, viscous);
            CHECK(viscous[1] == doctest::Approx(2.2));
            CHECK(viscous[2] == doctest::Approx(4.6));
            CHECK(viscous[4] == doctest::Approx(5 * un - 2));
        }
}

namespace
{
    // Recover the full physical measure for every site independently, using
    // actual CFV integration weights. A split triangle must not receive its
    // entire area on each touching rank. This fixture is the unit diameter circle.
    void CheckCircleProjection(const C::FiniteVolume &fv, bool modal)
    {
        using I = DNDS::index;
        namespace R = DNDS::Runtime;
        const auto sites = C::OwnedColumnSites(fv);
        const auto plan = C::ImmersedColumnPlan::Prepare(fv);
        const auto &map = plan.projection;
        // The shifted circle cuts across the first row of cell centers.
        // Even the molecular donor outside the requested matching window
        // must clear the finest leaf's inscribed radius.
        const auto columns = plan.columns.Read();
        const auto stations = plan.stations.Read();
        for (I i = 0; i < plan.columns.RowCount(); ++i)
        {
            const auto &column = columns.View()(i, 0);
            CHECK(column.molecular >= 0);
            CHECK(column.height >= .5 * .0625);
            for (I j = column.first; j < column.end; ++j)
            {
                if (plan.sampling.fixed)
                    CHECK(stations.View()(j, 0).height == .125);
                else
                    CHECK(stations.View()(j, 0).height >= column.height);
            }
        }
        R::Array<I> ids(R::RowLayout::Dense(I(sites.size()), 1));
        {
            auto write = ids.Write();
            for (I i = 0; i < I(sites.size()); ++i)
                write.View()(i, 0) = sites[i].primitive;
        }
        const auto ghosts = map.route ? DNDS::Geom::Setup::Transfer(*map.route, ids) : R::Array<I>(R::RowLayout::Dense(0, 1));
        const auto local = ids.Read(), remote = ghosts.Read();
        const auto siteId = [&](I slot)
        {
            return slot < I(sites.size()) ? local.View()(slot, 0) : remote.View()(slot - I(sites.size()), 0);
        };
        const auto &obs = C::ImmersedObservations::Of(fv).Sites();
        const auto slots = map.observers.HostView();
        REQUIRE(slots.size() == obs.size());
        for (size_t i = 0; i < obs.size(); ++i)
            CHECK(siteId(slots[i]) == obs[i].site);
        const auto points = modal ? fv.BoundaryPoints() : fv.BoundaryFaces();
        std::array<double, 256> measure{};
        const auto rows = map.rows.Read();
        const auto entries = map.weights.Read();
        const auto geometry = fv.Metrics().AcquireRead();
        geometry.VisitTyped([&](const auto &metric)
                            {
            I previous=-1;
            for(I i=0;i<map.rows.RowCount();++i)
            {
                const auto row=rows.View()(i,0);
                CHECK(row.point>previous);
                previous=row.point;
                const auto &p=points.at(row.point);
                CHECK(p.zone==2);
                double w=0;
                const I begin=metric.FaceQuadratureBegin(p.face);
                for(I j=begin;j<metric.FaceQuadratureEnd(p.face);++j)
                    if (!modal || j-begin==p.quadrature) w+=metric.GetFaceWeight(j);
                CHECK(w>0);
                for (I j=row.first;j<row.end;++j)
                {
                    const auto &edge=entries.View()(j,0);
                    CHECK(edge.coefficient>0);
                    measure.at(siteId(edge.slot))+=w*edge.coefficient;
                }
            } });
        DNDS::MPI::AllreduceInPlace<DNDS::MPI::Reduction::Sum>(measure, mpi.comm);
        for (double weight : measure)
            CHECK(std::abs(weight - std::acos(-1.) / measure.size()) < 1.e-13);
        CHECK(bool(map.route) == (mpi.size > 1));
    }
}

TEST_CASE("Fixed wall stations on a leaf split survive the skipped layer at either ray reach")
{
    constexpr double h = 1. / 32, delta = h * 1.e-11;
    const BoundaryWallTest::Fixture box(mpi, 2, {{{5. / 16, 5. / 16, 0}, {11. / 16, 11. / 16, 0}}});
    auto s = Settings();
    auto &mesh = s.mesh.cartesian;
    mesh.origin = {};
    mesh.side = 1;
    mesh.baseSize = h;
    mesh.sizeRegions.clear();
    mesh.solids.clear();
    mesh.wall.file = box.path;
    mesh.wall.bodies.push_back({23, 2, "square", {{-1, "Box0"}}, h, 0.});
    s.immersedWall.motion = {};
    s.execution.overlap = false;
    s.equation = C::EquationSettings{};
    s.equation.transport = "NewtonianFourier";
    s.equation.viscosity = .001;
    s.initialState = nullptr;
    s.initialPrimitive = {1, 0, 0, 0, 1};
    for (auto zone : {"3", "4"})
    {
        s.boundaries[zone] = C::BoundarySettings{};
        s.boundaries[zone].kind = "farfield";
        s.boundaries[zone].primitive = s.initialPrimitive;
    }
    s.boundaries["2"].thermal = "isothermal";
    s.boundaries["2"].temperature = 1;
    auto &model = s.numerics.wallModel;
    model.eta = model.lambda = 0;
    model.search.enabled = true;
    model.search.sampling = "fixedRay";
    model.search.skipLayers = 1;
    model.search.heights = {h - delta, h, h + delta};
    // At x=11/16, clipping the extended 3h ray rounds its first exit
    // above h. Only h-delta belongs to the skipped wall-adjacent leaf.
    for (double reach : {3 * h, 4 * h})
    {
        CAPTURE(reach);
        model.search.maxHeight = reach;
        C::Simulation simulation(Config(s), mpi.comm);
        const auto plan = C::ImmersedColumnPlan::Prepare(simulation.GetDomain(0).Discretization());
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(plan.columns.RowCount(), mpi.comm) == 4);
        const auto columns = plan.columns.Read();
        const auto stations = plan.stations.Read();
        for (DNDS::index i = 0; i < plan.columns.RowCount(); ++i)
        {
            const auto &column = columns.View()(i, 0);
            CHECK(column.end - column.first == 2);
            if (column.end - column.first == 2)
            {
                CHECK(stations.View()(column.first, 0).height == h);
                CHECK(stations.View()(column.first + 1, 0).height == h + delta);
            }
        }
    }
}

TEST_CASE("Fixed Fu sampling validates the ordered list and the equilibrium branch")
{
    auto s = Settings();
    auto &r = s.numerics.wallModel.search;
    r.Validate();
    r.sampling = "fixedRay";
    CHECK_THROWS(r.Validate());
    for (auto h : {0., -.1, .001, .0005, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        r.heights = {.001, h};
        CHECK_THROWS(r.Validate());
    }
    r.heights = {.001, .002, .004};
    r.Validate();
    r.sampling = "cellCenters";
    CHECK_THROWS(r.Validate());
    r.sampling = "other";
    CHECK_THROWS(r.Validate());
    r.sampling = "fixedReconstruction";
    CHECK_THROWS(Config(s));
}

TEST_CASE("Fixed station sampling preserves means and bounds the ray interpolant")
{
    using W = C::ImmersedRayBracket;
    const auto gas = C::PerfectGas{};
    const auto means = [](DNDS::index j, int c)
    {
        const double u = j == 0 ? 1 : j == 1 ? 4
                                             : 9;
        const double row[] = {1, u, 0, 0, 2.5 + .5 * u * u};
        return row[c];
    };
    // Uniform gas with u=x^2 at 1, 2, 3. At 1.5 the linear and quadratic
    // interpolants differ. The wall support at 0 is isothermal and at rest.
    const auto sample = [&](W q)
    { return C::InterpolateImmersedRay(gas, 1, q, means); };
    CHECK(sample({0, 1, 2, 0, .5, .25, -.125})[1] == doctest::Approx(2.25));
    CHECK(sample({0, 1, -1, 0, .5, 0, 0})[1] == doctest::Approx(2.5));
    CHECK(sample({-1, 0, 1, 0, .5, .25, -.125})[1] == doctest::Approx(.25));
    CHECK(sample({0, 1, 2, 0, .5, 0, 1})[1] == doctest::Approx(4));
    CHECK(sample({2, 2, -1, 0, 0, 0, 0})[1] == doctest::Approx(9));
    C::ImmersedPolynomialPoint point{0, 5, {.5, 0, .25 - 1. / 3., 0, 0}};
    const auto coeff = [](DNDS::index, int k)
    { return k == 5 ? 2. : k == 7 ? 3.
                                  : 0.; };
    double u[5]{};
    auto store = [&](DNDS::index, int c) -> double &
    { return u[c]; };
    C::SampleImmersedPolynomial(0, point, means, coeff, store);
    CHECK(u[1] == doctest::Approx(1.75));
    point.modes = 0;
    C::SampleImmersedPolynomial(0, point, means, coeff, store);
    CHECK(u[1] == 1);
}

TEST_CASE("Only fixed stations prefer the nearest valid sample when all y stars exceed 120")
{
    namespace W = C::WallModel;
    W::GasProperties gas{1, 3.5, .72, 1e-5, 1., 0., false};
    W::WallReference wall{{0, 1, 0}, 1};
    auto select = [&](bool fixed, double speed)
    {
        return W::EvaluateEquilibriumSegment(3, gas, wall, [](int j)
                                             { return W::PointRow{j, false, .5 * (j + 1)}; }, [&](int j)
                                             { return W::CellState{1, j == 0 ? 0. : j == 1 ? .5
                                                                                           : speed,
                                                                   0, 0, j == 0 ? 0. : 1.}; }, [](const W::CellState &v)
                                             { return v[4]; }, fixed);
    };
    const auto reference = select(false, .1);
    const auto fixed = select(true, .1);
    REQUIRE(reference.wallUnits > 120);
    CHECK(reference.equilibrium.height == 1.5);
    CHECK(fixed.equilibrium.height == 1.);
    CHECK(fixed.wallUnits > reference.wallUnits);
    // A cold far station below the band restores the ordinary distance rule.
    CHECK(select(true, 0).equilibrium.height == 1.5);
    CHECK(W::BandDistance(120) == 0);
}

TEST_CASE("Fixed immersed stations use the current publication across graded partitions")
{
    for (const auto &sampling : {std::string("fixedRay"), std::string("fixedReconstruction")})
    {
        CAPTURE(sampling);
        auto s = Settings();
        s.mesh.dimension = 3;
        auto &tree = s.mesh.cartesian;
        tree.origin[2] = -2;
        tree.boundaryZones[4] = tree.boundaryZones[5] = 3;
        tree.sizeRegions.front().size = .125;
        tree.solids.front().region.center = tree.sizeRegions.front().region.center = {.013, .021, .091};
        s.immersedWall.motion = {};
        s.execution.overlap = false;
        s.equation = C::EquationSettings{};
        s.equation.transport = "NewtonianFourier";
        s.equation.viscosity = .001;
        s.initialState = nullptr;
        s.initialPrimitive = {1., .05, 0., 0., 1.};
        for (auto zone : {"3", "4"})
        {
            s.boundaries[zone] = C::BoundarySettings{};
            s.boundaries[zone].kind = "farfield";
            s.boundaries[zone].primitive = s.initialPrimitive;
        }
        s.boundaries["2"].thermal = "isothermal";
        s.boundaries["2"].temperature = .98;
        s.numerics.reconstruction = "variational";
        s.numerics.cfv.maxOrder = 2;
        s.numerics.cfv.intOrder = 3;
        s.numerics.cfv.SORInstead = false;
        s.numerics.cfv.functional.dirWeightScheme = DNDS::CFV::ReconstructionFunctionalSettings::DirectionalWeight::HQM_OPT;
        s.numerics.reconstructionIterations = 2;
        s.numerics.limiter = "LVR";
        s.numerics.p1Limiter = "Barth";
        s.numerics.limitedVR = DNDS::CFV::LimitedVRSettings::ForVariant("v3");
        s.implicit.linear.method = "jacobi";
        s.implicit.iterations = 2;
        s.implicit.rejectUnconvergedStages = false;
        auto &model = s.numerics.wallModel;
        model.search.enabled = true;
        model.search.zones = {2};
        model.search.maxHeight = .75;
        model.search.stations = 1;
        model.search.maxThirdDistance = .375;
        model.search.sampling = sampling;
        model.search.heights = {.125, .14, .25, .5};
        model.lambda = 0;
        CHECK_THROWS(Config(s));
        model.eta = 0;
        const int separateBefore = separateStationBindings;
        C::Simulation cpu(Config(s), mpi.comm);
        auto &domain = cpu.GetDomain(0);
        // Neither a different search branch nor a per-slot attempt at a
        // second tree may enter the one-tree setup protocol.
        if (sampling == "fixedRay")
        {
            using Preparation = C::FiniteVolumePreparation;
            const auto &fv = domain.Discretization();
            std::vector<std::optional<Preparation::Input>> inputs(2);
            inputs[0].emplace(Preparation::Input{fv.PreparedGeometry(), fv.Settings(), fv.Equation(), {}, {}});
            inputs[1].emplace(*inputs[0]);
            CHECK_THROWS(Preparation::Build(mpi, inputs));
            inputs.resize(1);
            inputs.front()->settings.numerics.wallModel.search.sampling = "fixedUnknown";
            CHECK_THROWS(Preparation::Build(mpi, inputs));
            inputs.front()->settings = fv.Settings();
            // Direct construction must reject invalid controls before any
            // owner traces rays, even if only one rank supplies bad input.
            auto reject = [&](auto change)
            {
                auto invalid = inputs;
                if (!mpi.rank)
                    change(invalid.front()->settings);
                CHECK_THROWS(Preparation::Build(mpi, invalid));
            };
            reject([](auto &settings)
                   { settings.numerics.wallModel.referenceLength = 0; });
            reject([](auto &settings)
                   { settings.numerics.wallModel.heatFluxFloor = 0; });
            reject([](auto &settings)
                   { settings.execution.overlap = true; });
            reject([](auto &settings)
                   {
                       auto &wall = settings.numerics.wallModel;
                       wall.search = {};
                       wall.archive = "unused.wm1"; });
            reject([](auto &settings)
                   {
                       auto &wall = settings.numerics.wallModel;
                       wall.search.sampling = "cellCenters";
                       wall.search.heights.clear();
                       wall.lambda = .5; });
            if (mpi.size > 1)
            {
                if (mpi.rank == 0)
                    inputs[0]->settings.numerics.wallModel.search.sampling = "fixedReconstruction";
                CHECK_THROWS(Preparation::Build(mpi, inputs));
                inputs[0]->settings = fv.Settings();
                auto missing = inputs;
                if (mpi.rank == 0)
                    missing.front().reset();
                CHECK_THROWS(Preparation::Build(mpi, missing));
            }
            REQUIRE(Preparation::Build(mpi, inputs).front().has_value());
        }
        else
        {
            auto wrongOrder = s;
            wrongOrder.numerics.cfv.intOrder = 5;
            CHECK_THROWS(Config(wrongOrder));
            const auto &fv = domain.Discretization();
            auto direct = fv.Settings();
            direct.numerics.cfv.intOrder = 5;
            CHECK_THROWS_WITH(C::FiniteVolume(fv.PreparedGeometry(), direct, fv.Equation()),
                              doctest::Contains("fixedReconstruction requires variational P2/Q3"));
        }
        const auto plan = C::ImmersedColumnPlan::Prepare(domain.Discretization());
        CHECK(plan.sampling.polynomial == (sampling == "fixedReconstruction"));
        CHECK(plan.sampling.unsupported == 0);
        CHECK((plan.stations.RowCount() > plan.columns.RowCount() || !plan.columns.RowCount()));
        const int beforeCold = groupDescriptions;
        const auto cold = cpu.MeasureImmersedLoads();
        CHECK(groupDescriptions == beforeCold);
        CHECK(cold.stateFallbacks == cold.sites);
        if (plan.sampling.polynomial)
        {
            CHECK(cold.equilibriumSites == 0);
        }
        else
            CHECK(cold.equilibriumSites == cold.sites);
        const auto host = domain.Residual().CoupledField().Owned().Clone();
        const auto ref = cpu.MeasureImmersedLoads();
        REQUIRE(ref.sites > 0);
        CHECK(ref.equilibriumSites == ref.sites);
        CHECK(ref.maximumStationHeight <= .5);
        CHECK(ref.maximumStationHeight >= .125);
        CHECK(ref.heatIntoWall > 0);
        if (mpi.size > 1)
            CHECK(ref.remoteStations > 0);
        MESSAGE(sampling, " heat=", ref.heatIntoWall, " height=", ref.maximumStationHeight, " remote=", ref.remoteStations);
        REQUIRE(cpu.Advance(1e-6).accepted);
        CHECK(separateStationBindings == separateBefore);
        const auto accepted = cpu.MeasureImmersedLoads();
        CHECK(accepted.equilibriumSites == accepted.sites);
        CHECK(std::isfinite(accepted.heatIntoWall));
#ifdef DNDS_USE_CUDA
        if (std::getenv("DNDS_TEST_IMMERSED_CUDA"))
        {
            s.execution.device = "cuda";
            s.execution.deviceOrdinal = 0;
            if (mpi.size > 1)
                s.execution.communication = s.execution.nonlinearReduction = "nccl";
            C::Simulation gpu(Config(s), mpi.comm);
            const auto device = gpu.GetDomain(0).Residual().CoupledField().Owned().To(DNDS::Runtime::Device::Host());
            const auto a = host.Read(), b = device.Read();
            REQUIRE(a.View().RowCount() == b.View().RowCount());
            REQUIRE(a.View().Width() == b.View().Width());
            double error = 0;
            for (DNDS::index i = 0; i < a.View().RowCount(); ++i)
                for (int j = 0; j < 5; ++j)
                {
                    const double x = a.View()(i, j), y = b.View()(i, j);
                    REQUIRE(std::isfinite(x));
                    REQUIRE(std::isfinite(y));
                    error = std::max(error, std::abs(y - x) / (1 + std::abs(x)));
                }
            const auto actual = gpu.MeasureImmersedLoads();
            CHECK(error < 3e-7);
            CHECK(actual.equilibriumSites == ref.equilibriumSites);
            CHECK(actual.maximumStationHeight == ref.maximumStationHeight);
            CHECK(actual.heatIntoWall == doctest::Approx(ref.heatIntoWall).epsilon(1.e-7).scale(1.));
            MESSAGE(sampling, " CPU/CUDA scaled residual error=", error, " GPU heat=", actual.heatIntoWall);
            REQUIRE(gpu.Advance(1e-6).accepted);
            const auto advanced = gpu.MeasureImmersedLoads();
            CHECK(advanced.equilibriumSites == accepted.equilibriumSites);
            CHECK(advanced.heatIntoWall == doctest::Approx(accepted.heatIntoWall).epsilon(1.e-7).scale(1.));
        }
#else
        (void)host;
#endif
        if (mpi.size == 1)
        {
            const auto frame = domain.CaptureImmersedWall(false, 1);
            const auto prefix = (std::filesystem::temp_directory_path() /
                                 ("dnds-fixed-stations-" + std::to_string(getpid())))
                                    .string();
            frame.Write(prefix, domain.Discretization().Metrics().Communication());
            const auto file = H5Fopen((prefix + "_ibm.vtkhdf").c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
            REQUIRE(file >= 0);
            const auto heights = ReadImmersedOutput(file, "/VTKHDF/CellData/StationHeight");
            const auto heat = ReadImmersedOutput(file, "/VTKHDF/CellData/HeatIntoWall");
            H5Fclose(file);
            std::filesystem::remove(prefix + "_ibm.vtkhdf");
            REQUIRE(heights.size() == size_t(accepted.sites));
            for (auto h : heights)
                CHECK(std::find(model.search.heights.begin(), model.search.heights.end(), h) != model.search.heights.end());
            CHECK(std::accumulate(heat.begin(), heat.end(), 0.) == doctest::Approx(accepted.heatIntoWall).epsilon(1.e-10).scale(1.));
        }
        if (sampling == "fixedReconstruction")
        {
            auto &owned = domain.Dofs().CoupledField().Owned();
            {
                auto changed = owned.Write();
            }
            const auto stale = cpu.MeasureImmersedLoads();
            CHECK(stale.equilibriumSites == 0);
            CHECK(stale.stateFallbacks == stale.sites);
        }
    }
}

TEST_CASE("Immersed normal stations select from the current solution on a fixed adaptive mesh")
{
    for (int degree : {0, 2})
    {
        CAPTURE(degree);
        auto s = Settings();
        s.immersedWall.motion = {};
        // Break the quadrant symmetry. Some normal columns must cross
        // the partition while the receiver stays on its original rank.
        s.mesh.cartesian.solids[0].region.center = {.41, .025, 0};
        s.mesh.cartesian.sizeRegions[0].region.center = {.41, .025, 0};
        s.execution.overlap = false;
        s.equation = C::EquationSettings{};
        s.equation.transport = "NewtonianFourier";
        s.equation.viscosity = .0001;
        s.initialState = nullptr;
        s.initialPrimitive = {1, 0, 0, 0, 1};
        for (auto zone : {"3", "4"})
        {
            s.boundaries[zone] = C::BoundarySettings{};
            s.boundaries[zone].kind = "farfield";
            s.boundaries[zone].primitive = s.initialPrimitive;
        }
        s.boundaries["2"].thermal = "isothermal";
        s.boundaries["2"].temperature = 1;
        auto &model = s.numerics.wallModel;
        model.eta = model.lambda = 0;
        model.search.enabled = true;
        model.search.minHeight = .12;
        model.search.maxHeight = .68;
        model.search.stations = degree ? 0 : 5;
        model.search.zones = {2};
        if (degree)
        {
            s.numerics.reconstruction = "variational";
            s.numerics.cfv.maxOrder = degree;
            s.numerics.cfv.intOrder = 3;
        }
        C::Simulation simulation(Config(s), mpi.comm);
        CheckCircleProjection(simulation.GetDomain(0).Discretization(), degree != 0);
        const auto rest = simulation.MeasureImmersedLoads();
        // Equilibrium columns admit the stationary zero-shear solution.
        // All wall-unit distances tie at rest, so the nearest station wins.
        CHECK(rest.equilibriumSites == rest.sites);
        CHECK(rest.maximumStationHeight >= .12);
        CHECK(std::abs(rest.heatIntoWall) < 1e-11);
        REQUIRE(simulation.Advance(.001).accepted);
        auto &domain = simulation.GetDomain(0);
        const auto idle = simulation.MeasureImmersedLoads();
        // A version change on one rank must send every rank through the
        // collective refresh, even with unchanged numerical values and time.
        if (mpi.rank == 0)
        {
            auto write = domain.Dofs().CoupledField().Owned().Write();
            // The version changes only when this writer releases the rows.
            CHECK_THROWS(simulation.MeasureImmersedLoads());
        }
        else
        {
            CHECK_THROWS(simulation.MeasureImmersedLoads());
        }
        const auto stale = simulation.MeasureImmersedLoads();
        CHECK(stale.stateFallbacks == stale.sites);
        CHECK(stale.pressureForce == idle.pressureForce);
        {
            auto &owned = domain.Dofs().CoupledField().Owned();
            auto w = owned.Write();
            for (DNDS::index i = 0; i < DNDS::index(owned.RowCount()); ++i)
            {
                w.View()(i, 1) = .5;
                w.View()(i, 4) = 2.875;
            }
        }
        const auto driven = simulation.MeasureImmersedLoads();
        CHECK(driven.stateFallbacks == driven.sites);
        CHECK(driven.equilibriumSites > 0);
        CHECK(driven.equilibriumSites + driven.molecularSites + driven.resolvedSites == driven.sites);
        CHECK(driven.maximumStationHeight >= .12);
        CHECK(driven.maximumStationHeight <= .68);
        CHECK(driven.maximumStationHeight > rest.maximumStationHeight);
        CHECK(driven.heatIntoWall > 0);
        CHECK(driven.viscousForce[0] > 0);
        if (mpi.size >= 4)
            CHECK(driven.remoteStations > 0);

        // Uniform resting gas is an exact solution at both alignments.
        // Clip the first target despite a center budget of one.
        for (const double offset : {0., .03125})
        {
            s.mesh.cartesian.solids[0].region.center[1] = offset;
            model.search.sampling = degree ? "fixedReconstruction" : "fixedRay";
            model.search.stations = 1;
            model.search.heights = {.0625, .125};
            C::Simulation fixed(Config(s), mpi.comm);
            (void)fixed.GetDomain(0).Residual();
            const auto loads = fixed.MeasureImmersedLoads();
            CHECK(loads.equilibriumSites == loads.sites);
            CHECK(loads.maximumStationHeight == .125);
            CHECK(std::abs(loads.heatIntoWall) < 1.e-11);
            CheckCircleProjection(fixed.GetDomain(0).Discretization(), degree != 0);
        }
    }
}

TEST_CASE("Immersed mixed columns pull current P1 gradients and discard them on a mean-only refresh")
{
    auto s = Settings();
    s.immersedWall.motion = {};
    s.execution.overlap = false;
    s.equation = C::EquationSettings{};
    s.equation.transport = "NewtonianFourier";
    s.equation.viscosity = .001;
    s.initialState = nullptr;
    s.initialPrimitive = {1, .02, 0, 0, 1};
    for (auto zone : {"3", "4"})
    {
        s.boundaries[zone] = C::BoundarySettings{};
        s.boundaries[zone].kind = "farfield";
        s.boundaries[zone].primitive = s.initialPrimitive;
    }
    s.boundaries["2"].thermal = "isothermal";
    s.boundaries["2"].temperature = .98;
    auto &model = s.numerics.wallModel;
    model.lambda = 0;
    model.referenceLength = 40;
    model.search.enabled = true;
    model.search.minHeight = .12 / model.referenceLength;
    model.search.maxHeight = .55 / model.referenceLength;
    model.search.maxCenterOffset = .2 / model.referenceLength;
    model.search.stations = 5;
    model.search.zones = {2};
    CHECK_FALSE(model.eta.has_value());
    s.implicit.rejectUnconvergedStages = false;
    const int separateBefore = separateStationBindings;
    C::Simulation simulation(Config(s), mpi.comm);
    auto &domain = simulation.GetDomain(0);
    {
        // Two independent workspaces on the same admitted tree must get
        // separate gradient and site-result routes in one binding batch.
        using Spatial = C::SpatialPreparation;
        namespace R = DNDS::Runtime;
        const auto &fv = domain.Discretization();
        auto first = C::EquationDofOperations::NewVector(domain.Dofs());
        auto second = C::EquationDofOperations::NewVector(domain.Dofs());
        std::vector<std::optional<Spatial::Input>> inputs(2);
        inputs[0].emplace(Spatial::Input{fv, first});
        inputs[1].emplace(Spatial::Input{fv, second});
        const auto prepared = Spatial::Build(mpi, inputs);
        REQUIRE(prepared.size() == 2);
        for (const auto &slot : prepared)
        {
            REQUIRE(slot.workspace);
            REQUIRE(slot.reconstruction);
            const auto &columns = slot.workspace->immersedColumns;
            REQUIRE(columns);
            const auto &plan = *slot.workspace->owner->immersedColumns;
            REQUIRE(columns->GradientBinding());
            CHECK(columns->GradientBinding()->Matches(plan.route, slot.workspace->directGradients.at(0).Owned(), columns->local.gradients));
            REQUIRE(columns->FluxBinding().has_value() == plan.projection.route.has_value());
            if (plan.projection.route)
                CHECK(columns->FluxBinding()->Matches(*plan.projection.route, columns->local.values, columns->local.ghostValues));
            CHECK_FALSE(columns->Polynomial());
        }
        auto &shared = *prepared[0].workspace;
        auto &independent = *prepared[1].workspace;
        CHECK(shared.immersedColumns->local.gradients.Identity() != independent.immersedColumns->local.gradients.Identity());
        CHECK(shared.immersedColumns->local.values.Identity() != independent.immersedColumns->local.values.Identity());

        // DITR alternates two durable states on one scratch workspace. A
        // mean pull pinned to the workspace would still sample the first
        // stage when the second stage supplies the current gradients.
        auto secondStage = fv.BuildReconstructionState(second);
        auto residual = C::EquationDofOperations::NewVector(domain.Dofs());
        R::EagerEngine engine;
        const auto compute = engine.CreateCPUStream();
        const auto fill = [&](auto &state, double speed, double pressure)
        {
            const auto mean = fv.Equation().Gas().Conservative({1., speed, 0., 0., pressure});
            auto write = state.CoupledField().Owned().Write();
            for (DNDS::index i = 0; i < write.View().RowCount(); ++i)
                for (int j = 0; j < 5; ++j)
                    write.View()(i, j) = mean[j];
        };
        fill(first, .02, 1.);
        fill(second, -.08, 1.15);
        const auto sample = [&](auto &state, auto &reconstruction, auto &work)
        {
            fv.Evaluate(state, residual, reconstruction, work, engine, compute);
            return std::array{work.immersedColumns->local.values.Clone(), residual.CoupledField().Owned().Clone()};
        };
        const auto differences = [&](const auto &a, const auto &b)
        {
            std::array<double, 2> error{};
            for (size_t k = 0; k < error.size(); ++k)
            {
                const auto x = a[k].Read(), y = b[k].Read();
                REQUIRE(x.View().RowCount() == y.View().RowCount());
                REQUIRE(x.View().Width() == y.View().Width());
                for (DNDS::index i = 0; i < x.View().RowCount(); ++i)
                    for (DNDS::index j = 0; j < x.View().Width(); ++j)
                    {
                        const double delta = std::abs(x.View()(i, j) - y.View()(i, j));
                        CHECK(std::isfinite(delta));
                        error[k] = std::max(error[k], delta);
                    }
            }
            DNDS::MPI::AllreduceInPlace<DNDS::MPI::Reduction::Max>(error, mpi.comm);
            return error;
        };
        const int bindingsBefore = groupDescriptions;
        const auto a = sample(first, *prepared[0].reconstruction, shared);
        const auto b = sample(second, *prepared[1].reconstruction, independent);
        const auto changed = differences(a, b);
        CHECK(changed[0] > 1.e-10);
        CHECK(changed[1] > 1.e-10);
        for (double error : differences(b, sample(second, *secondStage, shared)))
            CHECK(error < 1.e-12);
        for (double error : differences(a, sample(first, *prepared[0].reconstruction, shared)))
            CHECK(error < 1.e-12);
        CHECK(groupDescriptions == bindingsBefore);
        CHECK(separateStationBindings == separateBefore);
    }
    REQUIRE(simulation.Advance(.0001).accepted);
    const auto loads = simulation.MeasureImmersedLoads();
    CHECK(loads.mixedSites > 0);
    CHECK(loads.equilibriumSites + loads.molecularSites + loads.mixedSites + loads.resolvedSites == loads.sites);
    CHECK(std::isfinite(loads.heatIntoWall));
    {
        // At the terminal correction Diagnostics still reads the previous
        // accepted means. Its cold match must leave the trial's mixed sites
        // intact for the new accepted endpoint.
        C::Simulation observed(Config(s), mpi.comm);
        auto &probe = observed.GetDomain(0);
        int terminalReads = 0;
        probe.SetQuiescentObserver([&](const C::NonlinearSolveState &cursor)
                                   {
            if (cursor.terminal)
            {
                (void)probe.Diagnostics(s, {2});
                ++terminalReads;
            } });
        REQUIRE(observed.Advance(.0001).accepted);
        probe.SetQuiescentObserver({});
        CHECK(terminalReads == 1);
        const auto after = observed.MeasureImmersedLoads();
        CHECK(after.mixedSites == loads.mixedSites);
        CHECK(std::abs(after.heatIntoWall - loads.heatIntoWall) < 1.e-12);
        for (int d = 0; d < 3; ++d)
            CHECK(std::abs(after.viscousForce[d] - loads.viscousForce[d]) < 1.e-12);
    }
    if (mpi.rank == 0)
    {
        auto write = domain.Dofs().CoupledField().Owned().Write();
    }
    const auto stale = simulation.MeasureImmersedLoads();
    CHECK(stale.stateFallbacks == stale.sites);
    CHECK(stale.mixedSites == 0);
    CHECK(separateStationBindings == separateBefore);
    model.lambda = .5;
    CHECK_THROWS(Config(s));
}

TEST_CASE("immersed BDF1 coflow crosses centers both ways and resumes full-tree history")
{
    auto settings = Settings();
    // Refine a single unrelated corner parent. The resulting odd leaf
    // count distinguishes writer SFC cuts from a fresh even split.
    auto &regions = settings.mesh.cartesian.sizeRegions;
    regions.push_back({});
    regions.back().region.center = {1.875, 1.875, 0};
    regions.back().region.radius = .02;
    regions.back().size = .125;
    const auto config = Config(settings);
    C::Simulation flow(config, mpi.comm);
    Coflow(flow);
    const auto before = flow.LastImmersedUpdate().fluid;
    CHECK_THROWS((void)flow.GetDomain(0).Advance(.01));
    CHECK_THROWS((void)flow.Advance(.14));
    CHECK(flow.Step() == 0);
    REQUIRE(flow.Advance(.08).accepted);
    const auto now = flow.LastImmersedUpdate();
    CHECK(now.fresh > 0);
    CHECK(now.retired > 0);
    CHECK(now.fluid == before + now.fresh - now.retired);
    Coflow(flow);

    int pid = int(getpid());
    MPI_Bcast(&pid, 1, MPI_INT, 0, mpi.comm);
    const auto path = (std::filesystem::temp_directory_path() / ("immersed-" + std::to_string(pid) + ".h5")).string();
    flow.WriteCheckpoint(path);
    C::Simulation resume(config, mpi.comm, C::Simulation::RestartGeometryFactory(config, path, mpi.comm));
    CHECK_THROWS((void)resume.Advance(.08));
    resume.ReadCheckpoint(path);
    CHECK(resume.Time() == flow.Time());
    // Restart publishes only the accepted endpoint. The live interval may
    // also retain cells that were active at an earlier stage.
    CHECK(resume.GetDomain(0).Dofs().CoupledField().Owned().RowCount() * 4 == DNDS::index(Active(flow).size()));
    CHECK(resume.GetDomain(0).Dofs().CoupledField().Owned().RowCount() <=
          flow.GetDomain(0).Dofs().CoupledField().Owned().RowCount());
    CHECK(Active(resume) == Active(flow));
    // Same pose at the saved instant and therefore the same center mask,
    // but a different trajectory law may not inherit the state.
    auto alteredSettings = settings;
    alteredSettings.immersedWall.motion.translationVelocity = {};
    auto alteredMotion = std::make_shared<C::PrescribedTrajectory>();
    alteredMotion->revision = 99;
    alteredMotion->sample = [](double t)
    {
        C::RigidKinematics k;
        k.center[0] = .02 + .1 * (t - .08);
        k.velocity[0] = .1;
        k.acceleration = k.angularAcceleration = C::Vector3{};
        return k;
    };
    alteredMotion->travelUpper = [](double a, double b, double)
    { return .1 * (b - a); };
    const auto alteredConfig = Config(alteredSettings).WithImmersedTrajectory(alteredMotion);
    C::Simulation altered(alteredConfig, mpi.comm, C::Simulation::RestartGeometryFactory(alteredConfig, path, mpi.comm));
    CHECK_THROWS(altered.ReadCheckpoint(path));
    CHECK(resume.LastImmersedUpdate().fluid == now.fluid);
    for (int k = 0; k < 2; ++k)
    {
        REQUIRE(flow.Advance(.08).accepted);
        REQUIRE(resume.Advance(.08).accepted);
        CHECK(resume.LastImmersedUpdate().fresh == flow.LastImmersedUpdate().fresh);
        Coflow(flow);
        Coflow(resume);
    }
    MPI_Barrier(mpi.comm);
    if (!mpi.rank)
        CHECK(std::filesystem::remove(path));
}

TEST_CASE("an unanchored immersed domain keeps its pressure gauge across changed roles")
{
    auto s = Settings();
    s.mesh.cartesian.boundaryZones[1] = 3;
    s.boundaries.erase("4");
    s.equation.acmPressureMean = 1.25;
    C::Simulation flow(Config(s), mpi.comm);
    Coflow(flow, 1.25);
    REQUIRE(flow.Advance(.08).accepted);
    CHECK(flow.LastImmersedUpdate().fresh > 0);
    CHECK(flow.LastImmersedUpdate().retired > 0);
    Coflow(flow, 1.25);
}

TEST_CASE("immersed 3D coflow preserves the uniform state on a graded octree")
{
    auto s = Settings();
    s.mesh.dimension = 3;
    auto &tree = s.mesh.cartesian;
    tree.origin[2] = -2;
    tree.boundaryZones[4] = tree.boundaryZones[5] = 3;
    tree.sizeRegions.front().size = .125;
    for (auto method : {"bdf1", "esdirk2"})
    {
        C::Simulation sphere(Config(s, method), mpi.comm);
        REQUIRE(sphere.Advance(.16).accepted);
        CHECK(sphere.LastImmersedUpdate().fresh > 0);
        CHECK(sphere.LastImmersedUpdate().retired > 0);
        // Sphere of radius 1/2 and disk of radius 1/2 both have measure pi.
        Coflow(sphere);
    }
}

TEST_CASE("rejected immersed step retains accepted fluid and permits retry")
{
    auto settings = Settings();
    settings.immersedWall.motion.angularVelocity[2] = .2;
    settings.implicit.iterations = 1;
    settings.implicit.algebraicRateTolerance = 1.e-4;
    settings.implicit.absoluteTolerance = 1e-15;
    settings.implicit.relativeTolerance = 1e-13;
    const auto config = Config(settings);
    C::Simulation flow(config, mpi.comm);
    const auto before = Active(flow);
    const auto old = &flow.GetDomain(0);
    const auto rejected = flow.Advance(.08);
    CHECK_FALSE(rejected.accepted);
    CHECK(rejected.reason.find("correction cap") != std::string::npos);
    CHECK(flow.Time() == 0);
    CHECK(flow.Step() == 0);
    CHECK(flow.LastImmersedUpdate().fresh == 0);
    CHECK(&flow.GetDomain(0) == old);
    CHECK(Active(flow) == before);
    C::Simulation reference(config, mpi.comm);
    auto controls = settings.implicit;
    // Keep rejection enabled for the retry and the fresh run. The live
    // API changes iteration limits and tolerances, not the cap policy.
    controls.iterations = 250;
    controls.relativeTolerance = .05;
    controls.absoluteTolerance = 1e-7;
    controls.pseudoCFL = 2;
    controls.maxPseudoCFL = 20;
    controls.pseudoGrowth = 1.5;
    for (auto *caseFlow : {&flow, &reference})
    {
        caseFlow->GetDomain(0).UpdateImplicitSettings(controls);
        const auto retried = caseFlow->Advance(.06);
        INFO(retried.reason);
        REQUIRE(retried.accepted);
        CHECK(caseFlow->LastImmersedUpdate().fresh > 0);
        CHECK(caseFlow->MeasureImmersedLoads().moment[2] < 0);
    }
    CHECK(Active(flow) == Active(reference));
}

TEST_CASE("immersed mechanical trace pins velocity without imposing a second pressure datum")
{
    namespace R = DNDS::Runtime;
    using Kind = C::BoundaryPointStateKind;
    const auto equation = C::EquationSystem::Resolve(Settings().equation);
    auto evaluator = equation.MakePointEvaluator();
    C::BoundaryPointOperator boundary(equation);
    C::BoundaryCondition condition;
    condition.kind = C::BoundaryKind::NoSlipWall;
    condition.immersed = true;
    R::Array<double> packet(R::RowLayout::Dense(1, 4));
    const std::vector<double> trace{.25, -.5, .1, 13}, inside{.1, .3, -.25, 7};
    {
        auto write = packet.Write();
        for (int j = 0; j < 4; ++j)
            write.View()(0, j) = trace[j];
    }
    const auto read = packet.Read();
    for (auto request : {Kind::FaceTrace, Kind::ViscousPenaltyTrace, Kind::ExteriorState})
    {
        auto point = inside;
        CHECK_FALSE(boundary.TryEvaluate(point, condition, 0, {1, 0, 0}, {}, evaluator, {}, 0, request));
        point = inside;
        REQUIRE(boundary.TryEvaluate(point, condition, 0, {1, 0, 0}, {}, evaluator, {}, 0, request,
                                     {}, 0, read.View<R::UniformTableRows>()));
        for (int j = 0; j < 3; ++j)
            CHECK((request == Kind::ExteriorState ? .5 * (inside[j] + point[j]) : point[j]) == doctest::Approx(trace[j]));
        CHECK(point[3] == (request == Kind::ExteriorState ? inside[3] : trace[3]));
    }
}

TEST_CASE("stage kinematics include angular and centripetal acceleration")
{
    C::ImmersedWall::Stage stage;
    stage.sample.center = {2, 1, 0};
    stage.sample.velocity = {.2, -.1, 0};
    stage.sample.angularVelocity = {0, 0, 2};
    stage.sample.acceleration = {1, .5, 0};
    stage.sample.angularAcceleration = {0, 0, -1};
    const tPoint b(2.5, 1, 0);
    const auto site = stage.Site({b, tPoint::UnitX()}, b, 1, 0);
    CHECK((site.velocity - tPoint(.2, .9, 0)).norm() < 1.e-14);
    CHECK((site.acceleration - tPoint(-1, 0, 0)).norm() < 1.e-14);
}

TEST_CASE("immersed temporal methods handle translating geometry and check initial rates")
{
    auto settings = Settings();
    CHECK_THROWS(Config(settings, "bdf2"));
    // The unprojected sequential pressure sweep diverges at these
    // coefficients. Independent stage constraints remove that iteration.
    const C::Json projectedDITR{{"defaults", settings},
                                {"time", {{"method", "ditr"}, {"ditr", {{"variant", "U2R1"}, {"fraction", .55}, {"theta", .9146}}}}}};
    C::Simulation projected(C::SimulationConfig::ResolveCollective(projectedDITR, mpi.comm), mpi.comm);
    REQUIRE(projected.Advance(.08).accepted);
    Coflow(projected);
    for (const auto &method : {"trapz", "esdirk2", "esdirk3", "esdirk4", "ditr"})
    {
        INFO(std::string(method));
        auto s = settings;
        C::Simulation moving(Config(s, method), mpi.comm);
        const auto admitted = moving.Advance(.08);
        INFO(admitted.reason);
        REQUIRE(admitted.accepted);
        const auto &counts = moving.LastImmersedUpdate();
        CHECK(counts.fresh > 0);
        CHECK(counts.retired > 0);
        CHECK(counts.extendedRates >= counts.fresh);
        if (std::string(method) != "trapz")
            CHECK(counts.stageMaskChanges > 0);
        Coflow(moving);
        s.implicit.rejectUnconvergedStages = false;
        s.immersedWall.motion.translationVelocity = {};
        s.immersedWall.motion.angularVelocity[2] = .4;
        s.initialState = {{"type", "primUP"}, {"state", {0, 0, 0, 0}}};
        s.boundaries["3"].state = s.boundaries["4"].state = s.initialState;
        // An impulsive spin imposed on resting ACM means is inconsistent
        // at the explicit initial stage, even when no center crosses.
        C::Simulation inconsistent(Config(s, method), mpi.comm);
        const auto rejected = inconsistent.Advance(.0001);
        CHECK_FALSE(rejected.accepted);
        CHECK(rejected.reason.find("algebraic constraint") != std::string::npos);
        CHECK(inconsistent.Time() == 0);
        s.immersedWall.motion.angularVelocity = {};
        auto ramp = std::make_shared<C::PrescribedTrajectory>();
        ramp->revision = 1;
        ramp->sample = [](double t)
        {
            C::RigidKinematics k;
            k.orientation = {std::cos(.5 * t * t), 0, 0, std::sin(.5 * t * t)};
            k.angularVelocity[2] = 2 * t;
            k.acceleration = C::Vector3{};
            k.angularAcceleration = C::Vector3{0, 0, 2};
            return k;
        };
        ramp->travelUpper = [](double a, double b, double r)
        { return (b * b - a * a) * r; };
        s.implicit.rejectUnconvergedStages = true;
        // Later DIRK stages combine earlier pressure rates. Constrain
        // the assembled pressure defect as well as each spatial RMS.
        s.implicit.residualComponents = {"u", "v", "p"};
        s.implicit.iterations = 700;
        s.implicit.relativeTolerance = .02;
        s.implicit.absoluteTolerance = 1.e-7;
        s.implicit.algebraicRateTolerance = 5.e-5;
        s.implicit.pseudoCFL = 1;
        s.implicit.maxPseudoCFL = 30;
        s.implicit.pseudoGrowth = 1.5;
        C::Simulation spinning(Config(s, method).WithImmersedTrajectory(ramp), mpi.comm);
        const auto step = spinning.Advance(.002);
        INFO(step.reason);
        CHECK(step.accepted);
        if (!step.accepted)
            continue;
        CHECK(spinning.LastImmersedUpdate().fresh == 0);
        const auto loads = spinning.MeasureImmersedLoads();
        CHECK(loads.maximumSpeed == doctest::Approx(.002));
        CHECK(loads.moment[2] < 0);
    }
}

namespace
{
    C::DomainSettings DiskPairSettings()
    {
        auto settings = Settings();
        auto &cart = settings.mesh.cartesian;
        cart.solids.front().id = 19;
        cart.solids.front().region.center[0] = -.8;
        cart.solids.push_back(cart.solids.front());
        cart.solids.back().region.center[0] = .8;
        cart.solids.back().id = 6;
        cart.solids.back().zone = 7;
        cart.sizeRegions.clear();
        cart.wallResolution = .0625;
        settings.boundaries["7"] = settings.boundaries.at("2");
        auto &wall = settings.immersedWall;
        wall.followBand = .25;
        wall.bodies = {{6, wall.motion}, {19, wall.motion}};
        wall.motion = {};
        return settings;
    }

    void CheckPair(const C::Simulation &simulation)
    {
        const auto &d = simulation.GetDomain(0);
        double error = 0;
        int bad = 0, coarseSolid = 0;
        d.Discretization().PreparedGeometry().VisitSource([&](const auto &source)
                                                          {
            if constexpr (std::is_same_v<std::decay_t<decltype(source)>, C::CartesianDomainSource<2>>)
            {
                const auto cells = source.space.Mesh().AcquireRead();
                const auto mesh = cells.HostView();
                const auto mask = source.solid.AcquireRead();
                const auto view = mask.HostView();
                const auto state = d.Dofs().CoupledField().Owned().Read();
                for (DNDS::index i = 0; i < mesh.ownedCells; ++i)
                {
                    const auto x = mesh.CellCenter(i);
                    const double dx = x[0] - .25 * simulation.Time();
                    const double distance = std::hypot(std::abs(dx) - .8, x[1]);
                    const bool fluid = distance > .5;
                    const auto record = view.Record(i);
                    bad += record.IsActive() != fluid;
                    bad += fluid && distance <= .75 && mesh.CellSide(i) > .0625;
                    if (!fluid)
                    {
                        bad += record.body != (dx < 0 ? 19 : 6) || record.zone != (dx < 0 ? 2 : 7);
                        coarseSolid += mesh.CellSide(i) > .0625;
                        continue;
                    }
                    for (int j = 0; j < 4; ++j)
                    {
                        const auto cell = source.numbering->LeafToCell(i);
                        REQUIRE(cell != DNDS::UnInitIndex);
                        const double v = state.View()(cell, j);
                        bad += !std::isfinite(v);
                        error = std::max(error, std::abs(v - (j ? 0. : .25)));
                    }
                }
            } });
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(bad, mpi.comm) == 0);
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(coarseSolid, mpi.comm) > 0);
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Max>(error, mpi.comm) < 1.e-10);
    }
}

TEST_CASE("Moving passive P1 sizing follows an IBM body and preserves the admitted travel scale")
{
    auto s = DiskPairSettings();
    auto &source = s.mesh.cartesian.meshSizeSources.emplace_back();
    source.file = (std::filesystem::path(__FILE__).parent_path().parent_path().parent_path().parent_path() /
                   "data/mesh/UniformSquare_10.cgns")
                      .string();
    source.metric = "maximumEdge";
    source.averageMinPasses = 1;
    source.motion = "6";
    const auto config = Config(s, "ditr");
    C::Simulation flow(config, mpi.comm);
    auto live = config.Domains().front().settings.implicit;
    live.linear.absoluteTolerance = 2.e-13;
    flow.ApplyLiveImplicitSettings(0, live);
    const auto prepared = flow.GetDomain(0).Discretization().PreparedGeometry().PassiveSizing();
    REQUIRE(prepared);
    if (mpi.size > 1)
    {
        // A partial publication would split the group between rebuilding
        // the passive mesh and preparing the body catalog.
        const auto &geometry = flow.GetDomain(0).Discretization().PreparedGeometry();
        const auto partial = [&](DNDS::index, const C::DomainConfig &, const DNDS::MPIInfo &group)
        {
            return geometry.VisitSource([&](const auto &tree) -> C::PreparedDomainGeometry
                                        {
                if constexpr (std::is_same_v<std::decay_t<decltype(tree)>, C::CartesianDomainSource<2>>)
                    return C::PreparedDomainGeometry(tree.space, tree.solid, {}, {}, {}, group.rank ? prepared : nullptr);
                else
                    throw std::logic_error("expected the two-dimensional IBM tree"); });
        };
        CHECK_THROWS_WITH_AS(C::Simulation(config, mpi.comm, partial), doctest::Contains("passive sizing providers"), std::exception);
    }
    REQUIRE(flow.Advance(.08).accepted);
    CHECK(flow.GetDomain(0).Discretization().PreparedGeometry().PassiveSizing() == prepared);
    CHECK(flow.LastImmersedUpdate().finestSide == s.mesh.cartesian.wallResolution);
    CheckPair(flow);
    source.multiplier = .25;
    CHECK_THROWS(C::Simulation(Config(s), mpi.comm));
    source.multiplier = 1;
    source.motion = "99";
    CHECK_THROWS(C::Simulation(Config(s), mpi.comm));
}

TEST_CASE("IBM observation agrees body order and reduces two load rows together")
{
    for (bool reconstructed : {false, true})
    {
        CAPTURE(reconstructed);
        auto s = DiskPairSettings();
        s.implicit.collectiveChecks = true;
        if (reconstructed)
        {
            s.immersedWall.followBand = 0;
            for (auto &b : s.immersedWall.bodies)
                b.motion = {};
        }
        REQUIRE(s.immersedWall.Reconstructed() == reconstructed);
        C::Simulation simulation(Config(s), mpi.comm);
        auto &domain = simulation.GetDomain(0);
        {
            auto write = domain.Dofs().CoupledField().Owned().Write();
            auto state = write.View();
            for (DNDS::index cell = 0; cell < state.RowCount(); ++cell)
                state(cell, 3) = 1. + .001 * double(cell + 1);
        }
        const auto left = simulation.MeasureImmersedLoads(19);
        const auto right = simulation.MeasureImmersedLoads(6);
        if (mpi.size > 1)
        {
            const std::vector<int> force = mpi.rank ? std::vector<int>{} : std::vector<int>{2};
            CHECK_THROWS(C::HistoryBatch::Accepted(simulation, force, {{}}, true, false));
        }
        std::vector<C::ImmersedSiteObservation> rows;
        const int before = loadSums;
        const auto results = C::HistoryBatch::ObserveImmersed(domain, {6, 19}, std::ref(rows));
        REQUIRE(results.size() == 2);
        CHECK(loadSums == before + 1);
        size_t slot = 0;
        for (const auto &ref : {right, left})
        {
            const auto &v = results[slot++];
            CHECK(v.area == doctest::Approx(ref.area));
            CHECK(v.sites == ref.sites);
            CHECK(v.stateFallbacks == ref.stateFallbacks);
            CHECK(v.remoteDonors == ref.remoteDonors);
            CHECK(v.minimumPressure == ref.minimumPressure);
            CHECK(v.maximumPressure == ref.maximumPressure);
            CHECK(v.maximumSpeed == ref.maximumSpeed);
            CHECK(v.maximumAmplification == ref.maximumAmplification);
            CHECK(v.worstCondition == ref.worstCondition);
            for (int d = 0; d < 3; ++d)
            {
                CHECK(v.pressureForce[d] == doctest::Approx(ref.pressureForce[d]).epsilon(1.e-12));
                CHECK(v.viscousForce[d] == doctest::Approx(ref.viscousForce[d]).epsilon(1.e-12));
                CHECK(v.moment[d] == doctest::Approx(ref.moment[d]).epsilon(1.e-12));
            }
        }
        CHECK(std::is_partitioned(rows.begin(), rows.end(), [](const auto &row)
                                  { return row.body == 6; }));
        CHECK(simulation.MeasureImmersedLoads(19).pressureForce == results[1].pressureForce);
        CHECK(loadSums == before + 1);
        // Even a local cache hit must not skip agreement of the request.
        if (mpi.size > 1 && domain.Discretization().Metrics().Communication()->ChecksCollectivePreflight())
            CHECK_THROWS(simulation.MeasureImmersedLoads(mpi.rank ? 6 : 19));
    }
}

TEST_CASE("independent disks carry their zones through adaptive motion and restart")
{
    const auto s = DiskPairSettings();
    for (const auto &method : {"bdf1", "trapz", "esdirk2", "esdirk3", "esdirk4", "ditr"})
    {
        INFO(std::string(method));
        const auto config = Config(s, method);
        C::Simulation flow(config, mpi.comm);
        CheckPair(flow);
        DNDS::index refined = 0, coarsened = 0;
        for (int step = 0; step < 4; ++step)
        {
            const auto advanced = flow.Advance(.08);
            INFO(advanced.reason);
            REQUIRE(advanced.accepted);
            CheckPair(flow);
            const auto &counts = flow.LastImmersedUpdate();
            refined += counts.refined;
            coarsened += counts.coarsened;
        }
        CHECK(refined > 0);
        CHECK(coarsened > 0);
        const auto left = flow.MeasureImmersedLoads(19), right = flow.MeasureImmersedLoads(6);
        CHECK(left.area == doctest::Approx(std::acos(-1.)));
        CHECK(right.area == doctest::Approx(left.area));
        CHECK(flow.MeasureImmersedLoads().area == doctest::Approx(2 * left.area));
        CHECK_THROWS(flow.MeasureImmersedLoads(8));
        if (std::string(method) != "ditr")
            continue;
        int pid = int(getpid());
        MPI_Bcast(&pid, 1, MPI_INT, 0, mpi.comm);
        const auto path = (std::filesystem::temp_directory_path() / ("adaptive-ibm-" + std::to_string(pid) + ".h5")).string();
        flow.WriteCheckpoint(path);
        C::Simulation replay(config, mpi.comm, C::Simulation::RestartGeometryFactory(config, path, mpi.comm));
        replay.ReadCheckpoint(path);
        REQUIRE(replay.Advance(.08).accepted);
        REQUIRE(flow.Advance(.08).accepted);
        CheckPair(replay);
        CHECK(Active(replay) == Active(flow));
        MPI_Barrier(mpi.comm);
        if (!mpi.rank)
            CHECK(std::filesystem::remove(path));
    }
}

TEST_CASE("each physical stage publishes its own center mask and only the required cross-stage rows")
{
    auto s = DiskPairSettings();
    s.immersedWall.followBand = 0;
    s.mesh.cartesian.sizeRegions.push_back({});
    s.mesh.cartesian.sizeRegions.front().region.radius = 1.55;
    s.mesh.cartesian.sizeRegions.front().size = .0625;
    s.immersedWall.bodies.front().motion.translationVelocity[0] = -.2;
    constexpr double dt = .08;
    for (bool coupled : {false, true})
    {
        const auto input = Config(s, coupled ? "ditr" : "esdirk4");
        C::Simulation flow(input, mpi.comm);
        const auto &domain = flow.GetDomain(0);
        const auto &geometry = domain.Discretization().PreparedGeometry();
        const auto &state = domain.Dofs().CoupledField().Owned();
        const auto rate = [&]
        {
            DNDS::Runtime::Array<double> values(DNDS::Runtime::RowLayout::Dense(state.RowCount(), 4));
            auto write = values.Write();
            for (DNDS::index i = 0; i < state.RowCount(); ++i)
                for (int j = 0; j < 4; ++j)
                    write.View()(i, j) = 0;
            return values;
        };
        C::ImmersedUpdate update;
        const auto trial = geometry.Immersed()->Prepare(geometry, s, state, rate, {}, 0., dt, dt, input.Time(), update);
        REQUIRE(trial.has_value());
        const std::vector<double> fractions = coupled ? std::vector<double>{.55, 1}
                                                      : std::vector<double>{.5, .332, .62, .849999966747388, 1};
        int errors = 0;
        for (size_t j = 0; j < fractions.size(); ++j)
        {
            const auto &stage = trial->stages.at(j + !coupled);
            const auto &at = stage.geometry ? *stage.geometry : trial->geometry;
            at.VisitSource([&](const auto &source)
                           {
                if constexpr (std::is_same_v<std::decay_t<decltype(source)>, C::CartesianDomainSource<2>>)
                {
                    const auto cells = source.space.Mesh().AcquireRead();
                    const auto mesh = cells.HostView();
                    const auto mask = source.solid.AcquireRead();
                    const auto view = mask.HostView();
                    std::vector<DNDS::index> expected;
                    for (DNDS::index row = 0; row < mesh.ownedCells; ++row)
                    {
                        const auto x = mesh.CellCenter(row);
                        const auto inside = [&](size_t k)
                        {
                            const double t = fractions[k] * dt;
                            const double center = x[0] < 0 ? -.8 + .25 * t : .8 - .2 * t;
                            return std::hypot(x[0] - center, x[1]) <= .5;
                        };
                        errors += view.Record(row).IsActive() == inside(j);
                        const double initialCenter = x[0] < 0 ? -.8 : .8;
                        bool inUnion = std::hypot(x[0] - initialCenter, x[1]) > .5;
                        for (size_t k = 0; k < fractions.size(); ++k)
                            inUnion = inUnion || !inside(k);
                        const auto numeric = source.numbering->LeafToCell(row);
                        errors += (numeric != DNDS::UnInitIndex) != inUnion;
                        if (!inside(j)) continue;
                        errors += view.Record(row).body != (x[0] < 0 ? 19 : 6);
                        for (size_t k = coupled ? 0 : j + 1; k < fractions.size(); ++k)
                            if (!inside(k))
                            {
                                REQUIRE(numeric != DNDS::UnInitIndex);
                                expected.push_back(numeric);
                                break;
                            }
                    }
                    auto actual = stage.rows;
                    std::sort(expected.begin(), expected.end());
                    std::sort(actual.begin(), actual.end());
                    errors += expected != actual;
                } });
        }
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(errors, mpi.comm) == 0);
        CHECK(flow.Step() == 0);
    }
}

TEST_CASE("IBM catalog and stage agreement preserve every body in order")
{
    using Surface = DNDS::Geom::Cartesian::ImmersedSurface;
    const auto context = DNDS::Runtime::CommunicationContext::Duplicate(mpi.comm);
    const auto s = DiskPairSettings();
    const auto &cart = s.mesh.cartesian;
    const bool last = mpi.rank == mpi.size - 1;
    if (mpi.size > 1)
    {
        auto changed = cart;
        if (last)
            changed.solids.back().region.radius *= .75;
        CHECK_THROWS(Surface::PrepareCatalog(2, context, changed));
        if (last)
            changed.solids.pop_back();
        CHECK_THROWS(Surface::PrepareCatalog(2, context, changed));
    }
    auto invalid = cart;
    if (last)
        invalid.solids.back().region.radius = -1;
    CHECK_THROWS(Surface::PrepareCatalog(2, context, invalid));
    const auto surfaces = Surface::PrepareCatalog(2, context, cart);
    REQUIRE(surfaces.size() == 2);
    C::ImmersedWall wall{};
    for (size_t b = 0; b < surfaces.size(); ++b)
    {
        auto single = cart;
        single.solids = {cart.solids[b]};
        const auto standalone = Surface::Prepare(2, context, single);
        CHECK(surfaces[b].Body() == standalone.Body());
        CHECK(surfaces[b].Zone() == standalone.Zone());
        CHECK(surfaces[b].Fingerprint() == standalone.Fingerprint());
        const auto law = s.immersedWall.Motion(surfaces[b].Body());
        wall.bodies.push_back({surfaces[b], C::RigidMotion(law, 2), 1., false});
    }
    const std::vector<DNDS::real> times{0, .025, .05};
    if (mpi.size > 1)
    {
        auto divergent = wall;
        if (last)
        {
            auto law = divergent.bodies.back().motion.Settings();
            law.translationVelocity[0] = std::nextafter(law.translationVelocity[0], 1.);
            divergent.bodies.back().motion = C::RigidMotion(law, 2);
        }
        CHECK_THROWS(divergent.Stages(times, context));
    }
    const auto stages = wall.Stages(times, context);
    REQUIRE(stages.size() == times.size());
    for (size_t j = 0; j < times.size(); ++j)
    {
        REQUIRE(stages[j].size() == surfaces.size());
        for (size_t b = 0; b < surfaces.size(); ++b)
        {
            const auto direct = wall.bodies[b].At(times[j], context);
            CHECK(stages[j][b].sample.center == direct.sample.center);
            CHECK(stages[j][b].sample.velocity == direct.sample.velocity);
        }
    }
}

TEST_CASE("immersed body IDs, zones, travel, and adaptive rollback are guarded")
{
    auto s = DiskPairSettings();
    s.immersedWall.bodies[0].body = 19;
    CHECK_THROWS(Config(s));
    s = DiskPairSettings();
    s.mesh.cartesian.solids[1].zone = 2;
    CHECK_THROWS(Config(s));
    s = DiskPairSettings();
    s.mesh.cartesian.solids[1].region.center[0] = .4;
    CHECK_THROWS(C::Simulation(Config(s), mpi.comm));
    s = DiskPairSettings();
    s.immersedWall.bodies[0].motion.translationVelocity[0] = .5;
    C::Simulation flow(Config(s, "ditr"), mpi.comm);
    CHECK_THROWS((void)flow.Advance(.08));
    const auto *domain = &flow.GetDomain(0);
    const auto invalid = flow.Advance(.04);
    CHECK_FALSE(invalid.accepted);
    CHECK(invalid.reason.find("algebraic constraint") != std::string::npos);
    CHECK(&flow.GetDomain(0) == domain);
    CHECK(flow.Step() == 0);
    CheckPair(flow);
}

TEST_CASE("a returning wall has temporary equations even with identical endpoint masks")
{
    auto s = Settings();
    // An exactly represented contact is solid. Shift right and return so
    // the leftmost contact is fluid only at the intermediate stage.
    const C::Vector3 pivot{-.03125, .03125, 0};
    s.mesh.cartesian.solids[0].region.center = pivot;
    s.immersedWall.motion = {};
    s.immersedWall.motion.center = pivot;
    s.initialState = {{"type", "primUP"}, {"state", {0, 0, 0, 0}}};
    s.boundaries["3"].state = s.boundaries["4"].state = s.initialState;
    s.implicit.residualComponents = {"u", "v", "p"};
    // Resolving the ACM pressure equation can take more sweeps than
    // the velocity equations on this accelerated reversal.
    s.implicit.iterations = 1000;
    s.implicit.linear.iterations = 4;
    s.implicit.absoluteTolerance = 1.e-7;
    s.implicit.relativeTolerance = .005;
    s.implicit.algebraicRateTolerance = 1.e-5;
    s.implicit.pseudoCFL = 1;
    s.implicit.maxPseudoCFL = 30;
    s.implicit.pseudoGrowth = 1.5;
    auto path = std::make_shared<C::PrescribedTrajectory>();
    path->revision = 82;
    constexpr double dt = .25, amplitude = 1.e-5;
    path->sample = [=](double time)
    {
        C::RigidKinematics k;
        const double q = time / dt, u = q * (1 - q), du = (1 - 2 * q) / dt;
        k.center = pivot;
        k.center[0] += 64 * amplitude * u * u * u;
        k.velocity[0] = 192 * amplitude * u * u * du;
        k.acceleration = C::Vector3{384 * amplitude * (u * du * du - u * u / (dt * dt)), 0, 0};
        k.angularAcceleration = C::Vector3{};
        return k;
    };
    path->travelUpper = [=](double, double, double)
    { return 2 * amplitude; };
    for (const auto &method : {"esdirk4", "ditr"})
    {
        INFO(std::string(method));
        C::Simulation moving(Config(s, method).WithImmersedTrajectory(path), mpi.comm);
        const auto step = moving.Advance(dt);
        INFO(step.reason);
        REQUIRE(step.accepted);
        const auto &counts = moving.LastImmersedUpdate();
        CHECK(counts.stageMaskChanges > 0);
        CHECK(counts.extendedMeans > 0);
        CHECK(counts.extendedRates > 0);
        CHECK(counts.retired == 0);
        CHECK(counts.fresh == 0);
    }
}

TEST_CASE("immersed settings fail closed and trajectory guard is collective")
{
    auto s = Settings();
    C::RunControl control(Config(s), mpi.rank);
    for (const auto *key : {"checkpointInterval", "visualizationInterval"})
    {
        const auto path = std::string("/output/implicit/") + key;
        CHECK_FALSE(control.EnqueueConfigPatch({{path, 1}}, C::ControlBoundary::Step).first);
    }
    CHECK(control.EnqueueConfigPatch({{"/output/visualizationInterval", 1}}, C::ControlBoundary::Step).first);
    CHECK(control.EnqueueConfigPatch({{"/implicit/iterations", 6}}, C::ControlBoundary::Iteration).second.applyAt == "step");
    CHECK(control.EnqueueSnapshot(true, true, C::ControlBoundary::Iteration).applyAt == "step");
    s.bodyForcing.enabled = true;
    CHECK_THROWS(Config(s));
    s = Settings();
    s.mesh.cartesian.boundaryZones[0] = 2;
    CHECK_THROWS(Config(s));
    s = Settings();
    s.numerics.reconstruction = "variational";
    CHECK_THROWS(Config(s));
    s = Settings();
    s.numerics.p1Limiter = "Barth";
    CHECK_THROWS(Config(s));
    s = Settings();
    s.numerics.firstOrderConvection = true;
    CHECK_THROWS(Config(s));
    s = Settings();
    s.immersedWall.maximumTravelFraction = 1;
    CHECK_THROWS(Config(s));
    auto bad = std::make_shared<C::PrescribedTrajectory>();
    bad->revision = 123;
    bad->sample = [](double time)
    {
        C::RigidKinematics k;
        k.center[0] = .25 * time;
        k.velocity[0] = .25;
        k.acceleration = k.angularAcceleration = C::Vector3{};
        return k;
    };
    bad->travelUpper = [](double, double, double)
    { return 0.; };
    s = Settings();
    s.immersedWall.motion.translationVelocity = {};
    C::Simulation underestimated(Config(s).WithImmersedTrajectory(bad), mpi.comm);
    CHECK_THROWS((void)underestimated.Advance(.08));
    CHECK(underestimated.Time() == 0);
    // A bad center certificate can agree at t0, t1 and their midpoint
    // while contradicting an earlier (nonmonotone) ESDIRK4 stage.
    auto excursion = std::make_shared<C::PrescribedTrajectory>(*bad);
    excursion->sample = [](double time)
    {
        C::RigidKinematics k;
        if (time > .025 && time < .03)
            k.center[0] = .001;
        k.acceleration = k.angularAcceleration = C::Vector3{};
        return k;
    };
    C::Simulation hidden(Config(s, "esdirk4").WithImmersedTrajectory(excursion), mpi.comm);
    CHECK_THROWS((void)hidden.Advance(.08));
    CHECK(hidden.Time() == 0);
    auto missing = std::make_shared<C::PrescribedTrajectory>(*bad);
    missing->sample = [](double)
    { return C::RigidKinematics{}; };
    CHECK_THROWS(C::Simulation(Config(s).WithImmersedTrajectory(missing), mpi.comm));
    missing->sample = [](double)
    {
        C::RigidKinematics k;
        k.acceleration = C::Vector3{0, 0, 1};
        k.angularAcceleration = C::Vector3{};
        return k;
    };
    CHECK_THROWS(C::Simulation(Config(s).WithImmersedTrajectory(missing), mpi.comm));
}

namespace
{
    std::vector<double> ReadImmersedOutput(hid_t file, const char *name)
    {
        const auto dataset = H5Dopen2(file, name, H5P_DEFAULT);
        DNDS_check_throw_info(dataset >= 0, "missing physical wall output field");
        const auto space = H5Dget_space(dataset);
        const auto n = H5Sget_simple_extent_npoints(space);
        DNDS_check_throw_info(n >= 0, "invalid physical wall output field shape");
        std::vector<double> result(size_t(n), 0);
        double unused = 0;
        const auto error = H5Dread(dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT,
                                   result.empty() ? &unused : result.data());
        H5Sclose(space);
        H5Dclose(dataset);
        DNDS_check_throw_info(error >= 0, "cannot read physical wall output field");
        return result;
    }
}

TEST_CASE("Moving ESDIRK wall files name the solver that advanced each stage")
{
    auto settings = Settings();
    settings.implicit.minIterations = 2;
    int pid = mpi.rank ? 0 : int(getpid());
    MPI_Bcast(&pid, 1, MPI_INT, 0, mpi.comm);
    const auto dir = std::filesystem::temp_directory_path() / ("moving-ibm-stage-" + std::to_string(pid));
    const auto config = C::SimulationConfig::ResolveCollective(
        {{"defaults", settings},
         {"time", {{"method", "esdirk2"}, {"steady", false}, {"dt", .08}, {"steps", 1}}},
         {"output", {{"prefix", (dir / "run").string()}, {"asynchronous", false}, {"visualizationInterval", 0}, {"checkpointInterval", 0}, {"finalSnapshot", false}, {"implicit", {{"immersedWallInterval", 1}}}}}},
        mpi.comm);
    C::Simulation simulation(config, mpi.comm);
    {
        C::OutputCoordinator output(simulation, config, mpi, MPI_Wtime());
        output.BeginAttempt(.08, 0, .08);
        REQUIRE(simulation.Advance(.08).accepted);
        REQUIRE(simulation.LastImmersedUpdate().stageMaskChanges > 0);
        output.FlushPending();
    }
    MPI_Barrier(mpi.comm);
    if (mpi.rank)
        return;

    // A nonterminal correction and the terminal observation may share an
    // iteration number. Use each manifest's physical file and sequence.
    bool intermediate = false, endpoint = false;
    for (const auto &item : std::filesystem::directory_iterator(dir))
    {
        if (item.path().extension() != ".json")
            continue;
        std::ifstream input(item.path());
        const auto manifest = C::Json::parse(input);
        if (manifest.value("schema", "") != "dndsr.cauchy.internal-snapshot.v1")
            continue;
        const auto &artifact = manifest.at("artifacts").at(0);
        REQUIRE(artifact.at("kind") == "immersedWall");
        const auto file = H5Fopen(artifact.at("path").get<std::string>().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        REQUIRE(file >= 0);
        const auto dataset = H5Dopen2(file, "/VTKHDF/FieldData/ObservationProvenance", H5P_DEFAULT);
        REQUIRE(dataset >= 0);
        const auto type = H5Dget_type(dataset);
        const auto space = H5Dget_space(dataset);
        REQUIRE(H5Tis_variable_str(type) > 0);
        REQUIRE(H5Sget_simple_extent_npoints(space) == 8);
        std::array<char *, 8> values{};
        REQUIRE(H5Dread(dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()) >= 0);
        CHECK(std::string(values[3]) == manifest.at("attempt").dump());
        CHECK(std::string(values[4]) == manifest.at("stage").dump());
        CHECK(std::string(values[6]) == manifest.at("iteration").dump());
        CHECK(std::string(values[7]) == artifact.at("sequence").dump());
        CHECK(H5Dvlen_reclaim(type, space, H5P_DEFAULT, values.data()) >= 0);
        H5Sclose(space);
        H5Tclose(type);
        H5Dclose(dataset);
        H5Fclose(file);
        intermediate |= manifest.at("stage") == 1;
        endpoint |= manifest.at("stage") == 2;
    }
    CHECK(intermediate);
    CHECK(endpoint);
    std::filesystem::remove_all(dir);
}

TEST_CASE("physical wall output reintegrates a moved projected ACM observation")
{
    auto settings = Settings();
    C::Simulation simulation(Config(settings), mpi.comm);
    REQUIRE(simulation.Advance(.08).accepted);
    const auto &domain = simulation.GetDomain(0);
    const auto &fv = domain.Discretization();
    const auto &geometry = fv.PreparedGeometry();
    const auto &wall = *geometry.Immersed();
    const auto context = fv.Metrics().Communication();
    std::vector<C::ImmersedSiteObservation> rows;
    const auto loads = wall.Measure(geometry, domain.Dofs().CoupledField().Owned(), simulation.Time(), {}, std::ref(rows));
    const auto stages = wall.At(simulation.Time(), context);
    std::vector<DNDS::Geom::Cartesian::PhysicalWallCell> cells;
    for (size_t b = 0; b < wall.bodies.size(); ++b)
    {
        auto part = wall.bodies[b].surface.OutputCells(stages[b].pose);
        cells.insert(cells.end(), part.begin(), part.end());
    }
    const auto output = C::PreparedImmersedWall::Capture(context, std::move(cells), rows, simulation.Time(), 2, true, {});
    int tag = mpi.rank == 0 ? int(getpid()) : 0;
    MPI_Bcast(&tag, 1, MPI_INT, 0, mpi.comm);
    const auto prefix = (std::filesystem::temp_directory_path() / ("dnds-immersed-output-" + std::to_string(tag))).string();
    output.Write(prefix, context);
    MPI_Barrier(mpi.comm);
    if (mpi.rank == 0)
    {
        const auto file = H5Fopen((prefix + "_ibm.vtkhdf").c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        REQUIRE(file >= 0);
        const auto area = ReadImmersedOutput(file, "/VTKHDF/CellData/Area");
        CHECK(std::accumulate(area.begin(), area.end(), 0.) == doctest::Approx(loads.area).epsilon(1.e-11));
        const auto pressure = ReadImmersedOutput(file, "/VTKHDF/CellData/PressureForce");
        const auto viscous = ReadImmersedOutput(file, "/VTKHDF/CellData/ViscousForce");
        const auto moment = ReadImmersedOutput(file, "/VTKHDF/CellData/Moment");
        REQUIRE(pressure.size() == 3 * area.size());
        REQUIRE(viscous.size() == pressure.size());
        REQUIRE(moment.size() == pressure.size());
        for (int d = 0; d < 3; ++d)
        {
            double p = 0, v = 0, m = 0;
            for (size_t i = 0; i < area.size(); ++i)
            {
                p += pressure[3 * i + d];
                v += viscous[3 * i + d];
                m += moment[3 * i + d];
            }
            CHECK(p == doctest::Approx(loads.pressureForce[d]).epsilon(1.e-10));
            CHECK(v == doctest::Approx(loads.viscousForce[d]).epsilon(1.e-10));
            CHECK(m == doctest::Approx(loads.moment[d]).epsilon(1.e-10));
        }
        H5Fclose(file);
        std::filesystem::remove(prefix + "_ibm.vtkhdf");
    }
}

namespace
{
    C::DomainSettings ImmersedRANSSettings(bool gas, const std::string &name, bool modal)
    {
        const auto *model = name.c_str();
        auto s = Settings();
        s.immersedWall.motion = {};
        s.mesh.cartesian.solids[0].region.center = {.013, .021, 0};
        s.mesh.cartesian.sizeRegions.front().size = .125;
        s.equation.rans.model = model;
        s.equation.rans.viscosityReference = .001;
        s.numerics.firstLayerCenterWallDistance = true;
        s.numerics.reconstruction = modal ? "variational" : "gradient";
        s.numerics.cfv.maxOrder = modal ? 2 : 1;
        s.numerics.cfv.intOrder = 3;
        s.numerics.cfv.SORInstead = false;
        s.numerics.reconstructionIterations = 2;
        const bool sa = name == "SA";
        if (gas)
        {
            s.equation = C::EquationSettings{};
            s.equation.transport = "NewtonianFourier";
            s.equation.viscosity = .001;
            s.equation.rans.model = model;
            s.equation.rans.viscosityReference = .001;
            s.initialState = nullptr;
            s.initialPrimitive = {1., .02, 0., 0., 1.};
            s.initialRANS = sa                       ? std::map<std::string, double>{{"rhoNuTilde", .01}}
                            : name == "RealizableKE" ? std::map<std::string, double>{{"rhoK", .01}, {"rhoEpsilon", .1}}
                                                     : std::map<std::string, double>{{"rhoK", .01}, {"rhoOmega", 2.}};
            s.numerics.ransState.referenceConservative = s.initialRANS;
            for (const auto *zone : {"3", "4"})
            {
                s.boundaries[zone] = C::BoundarySettings{};
                s.boundaries[zone].kind = "farfield";
                s.boundaries[zone].primitive = s.initialPrimitive;
                s.boundaries[zone].ransConservative = s.initialRANS;
            }
        }
        else
        {
            s.initialState = {{"type", "primUP"}, {"state", sa ? std::vector<double>{.02, 0., 0., 0., .01} : std::vector<double>{.02, 0., 0., 0., .01, 2.}}};
            s.referenceState = s.initialState;
            s.boundaries["3"].state = s.boundaries["4"].state = s.initialState;
        }
        s.implicit.linear.method = "jacobi";
        s.implicit.iterations = 2;
        s.implicit.rejectUnconvergedStages = false;
        return s;
    }
}

TEST_CASE("Stationary immersed RANS evaluates direct and modal residuals with physical wall distance")
{
    for (const bool gas : {false, true})
        for (const char *model : {"SA", "KOmegaSST", "KOmegaWilcox", "RealizableKE"})
            for (const bool modal : {false, true})
            {
                const auto name = std::string(model);
                if ((name == "KOmegaWilcox" && (gas || !modal)) ||
                    (name == "RealizableKE" && (!gas || !modal)))
                    continue;
                INFO("gas=", gas, " model=", model, " modal=", modal);
                auto s = ImmersedRANSSettings(gas, name, modal);
                C::Simulation simulation(Config(s), mpi.comm);
                auto &domain = simulation.GetDomain(0);
                const auto &fv = domain.Discretization();
                REQUIRE(fv.Metrics().WallDistance());
                const auto walls = fv.Metrics().WallDistance()->CellMeans().Read();
                const auto rows = walls.View();
                DNDS::index count = 0;
                fv.PreparedGeometry().VisitSource([&](const auto &source)
                                                  {
                    if constexpr (!std::is_same_v<std::decay_t<decltype(source)>, DNDS::ssp<DNDS::Geom::UnstructuredMesh>>)
                    {
                        const auto &flags = source.solid.Activity().Flags();
                        for (size_t i = 0; i < flags.size(); ++i)
                            if (flags[i])
                            {
                                const auto cell = source.numbering->LeafToCell(DNDS::index(i));
                                const auto x = fv.Metrics().GetCellCent(cell);
                                const double exact = std::hypot(x[0] - .013, x[1] - .021) - .5;
                                CHECK(rows(cell, 0) == doctest::Approx(exact).epsilon(1.e-10).scale(1));
                                CHECK(rows(cell, 0) > 0);
                                ++count;
                            }
                    } });
                count = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(count, mpi.comm);
                CHECK(count > 0);
                const auto residual = domain.Residual().ReadOwned();
                const auto values = residual.Block("rans");
                double magnitude = 0;
                for (DNDS::index i = 0; i < values.RowCount(); ++i)
                    for (DNDS::index j = 0; j < values.ComponentNumber(); ++j)
                    {
                        CHECK(std::isfinite(values(i, j)));
                        magnitude = std::max(magnitude, std::abs(values(i, j)));
                    }
                MPI_Allreduce(MPI_IN_PLACE, &magnitude, 1, MPI_DOUBLE, MPI_MAX, mpi.comm);
                CHECK(magnitude > 0);
                const auto loads = simulation.MeasureImmersedLoads();
                CHECK(loads.area == doctest::Approx(std::acos(-1.)));
                CHECK(loads.sites > 0);
                CHECK(loads.stateFallbacks == 0);
                for (int d = 0; d < 3; ++d)
                {
                    CHECK(std::isfinite(loads.viscousForce[d]));
                    CHECK(std::isfinite(loads.pressureForce[d]));
                }
            }
}

TEST_CASE("Stationary immersed RANS on a rotated upper hemisphere integrates the physical area once")
{
    auto s = ImmersedRANSSettings(false, "SA", false);
    s.mesh.dimension = 3;
    auto &tree = s.mesh.cartesian;
    tree.axes = {{{.8, 0, .6}, {0, 1, 0}, {-.6, 0, .8}}};
    tree.origin = {-4, -2, -2};
    tree.solids[0].region.center = {};
    tree.boundaryZones[4] = 3;
    tree.boundaryZones[5] = 5;
    tree.wall.symmetrySide = 5;
    s.mesh.includeSlipWallDistance = true;
    s.boundaries["5"].kind = "slipWall";
    s.initialState = {{"type", "primUP"}, {"state", {0., 0., 0., 1., .01}}};
    s.referenceState = s.boundaries["3"].state = s.boundaries["4"].state = s.initialState;
    C::Simulation simulation(Config(s), mpi.comm);
    auto &domain = simulation.GetDomain(0);
    const auto &metric = domain.Discretization().Metrics();
    REQUIRE(metric.WallDistance());
    const auto values = metric.WallDistance()->CellMeans().Read();
    for (DNDS::index i = 0; i < metric.NumCell(); ++i)
    {
        const auto &x = metric.GetCellCent(i);
        const double distance = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) - .5;
        CHECK(values.View()(i, 0) == doctest::Approx(distance).epsilon(1.e-11).scale(1.));
    }
    (void)domain.Residual();
    const auto loads = simulation.MeasureImmersedLoads();
    CHECK(loads.sites == 1024);
    CHECK(loads.area == doctest::Approx(.5 * std::acos(-1.)));
    // For p=1 the projected disk force is pi*r^2 along the upper normal.
    const tPoint expected = .25 * std::acos(-1.) * tPoint(.6, 0, .8);
    CHECK((DNDS::Geom::tPointConstMap(loads.pressureForce.data()) - expected).norm() < 1.e-10);
    CHECK(DNDS::Geom::tPointConstMap(loads.viscousForce.data()).norm() < 1.e-11);
    (void)domain.CaptureImmersedWall(false, 1);
}

TEST_CASE("Resolved IBM samples a nonconvex imported half wall without counting the symmetry plane")
{
    const BoundaryWallTest::Fixture fixture(mpi, 2, {{{0, 0, 0}, {5, 5, 0}}}, false, 0, 5, true);
    auto s = ImmersedRANSSettings(false, "SA", false);
    auto &mesh = s.mesh.cartesian;
    mesh.solids.clear();
    mesh.sizeRegions.clear();
    // Resolve all corners of the notch. A face ray on the coarser
    // offset grid can enter and leave the body at the reentrant tip.
    mesh.side = 16;
    mesh.origin = {-5.5, 0, 0};
    mesh.baseSize = .5;
    mesh.wall.file = fixture.path;
    mesh.wall.bodies.push_back({23, 2, "notched", {{-1, "Box0"}}, .125, 0.});
    mesh.wall.maximumFacetsPerRound = 3;
    mesh.wall.symmetrySide = 2;
    mesh.boundaryZones[2] = 5;
    s.boundaries["5"].kind = "slipWall";
    C::Simulation simulation(Config(s), mpi.comm);
    auto &domain = simulation.GetDomain(0);
    const auto &fv = domain.Discretization();
    REQUIRE(fv.Metrics().WallDistance());
    const auto distance = fv.Metrics().WallDistance()->CellMeans().Read();
    const std::array<tPoint, 8> vertices{{{5, 0, 0}, {5, 5, 0}, {4, 5, 0}, {4, 1, 0}, {2, 1, 0}, {2, 5, 0}, {0, 5, 0}, {0, 0, 0}}};
    double error = 0;
    for (DNDS::index cell = 0; cell < fv.Metrics().NumCell(); ++cell)
    {
        const auto &p = fv.Metrics().GetCellCent(cell);
        const tPoint x{p[0], p[1], 0};
        double expected = 1.e10;
        for (size_t i = 1; i < vertices.size(); ++i)
        {
            const tPoint d = vertices[i] - vertices[i - 1];
            const double t = std::clamp(d.dot(x - vertices[i - 1]) / d.squaredNorm(), 0., 1.);
            expected = std::min(expected, (x - vertices[i - 1] - t * d).norm());
        }
        error = std::max(error, std::abs(expected - distance.View()(cell, 0)));
    }
    CHECK(error < 1.e-11);
    (void)domain.Residual();
    const auto loads = simulation.MeasureImmersedLoads();
    CHECK(loads.area == doctest::Approx(23.));
    CHECK(loads.sites == 7);
    CHECK(loads.stateFallbacks == 0);
    (void)domain.CaptureImmersedWall(false, 1);
}

#ifdef DNDS_USE_CUDA
TEST_CASE("Stationary immersed SST residual agrees on CPU and CUDA")
{
    // Explicit opt-in avoids reserving the shared GPU in ordinary CPU CTest.
    if (!std::getenv("DNDS_TEST_IMMERSED_CUDA") || mpi.size != 1)
        return;
    for (const bool gas : {false, true})
        for (const bool modal : {false, true})
        {
            INFO("gas=", gas, " modal=", modal);
            auto s = ImmersedRANSSettings(gas, "KOmegaSST", modal);
            if (gas && modal)
            {
                s.boundaries["2"].thermal = "isothermal";
                s.boundaries["2"].temperature = 1.1;
            }
            s.execution.device = "cpu";
            C::Simulation cpu(Config(s), mpi.comm);
            const auto cpuValues = cpu.GetDomain(0).Residual().CoupledField().Owned().To(DNDS::Runtime::Device::Host());
            s.execution.device = "cuda";
            s.execution.deviceOrdinal = 0;
            C::Simulation gpu(Config(s), mpi.comm);
            const auto gpuValues = gpu.GetDomain(0).Residual().CoupledField().Owned().To(DNDS::Runtime::Device::Host());
            const auto compare = [](const auto &host, const auto &accelerated, double tolerance)
            {
                const auto a = host.Read(), b = accelerated.Read();
                REQUIRE(a.View().RowCount() == b.View().RowCount());
                REQUIRE(a.View().Width() == b.View().Width());
                double error = 0;
                for (DNDS::index i = 0; i < a.View().RowCount(); ++i)
                    for (DNDS::index j = 0; j < a.View().Width(); ++j)
                    {
                        const double x = a.View()(i, j), y = b.View()(i, j);
                        REQUIRE(std::isfinite(x));
                        REQUIRE(std::isfinite(y));
                        error = std::max(error, std::abs(y - x) / (1 + std::abs(x)));
                    }
                CHECK(error < tolerance);
                return error;
            };
            const auto residual = compare(cpuValues, gpuValues, 3.e-7);
            const auto reference = cpu.MeasureImmersedLoads(), actual = gpu.MeasureImmersedLoads();
            REQUIRE(reference.sites == actual.sites);
            CHECK(actual.stateFallbacks == 0);
            for (int d = 0; d < 3; ++d)
            {
                CHECK(reference.viscousForce[d] == doctest::Approx(actual.viscousForce[d]).epsilon(1.e-8).scale(1.));
                CHECK(reference.pressureForce[d] == doctest::Approx(actual.pressureForce[d]).epsilon(1.e-8).scale(1.));
            }
            CHECK(reference.heatIntoWall == doctest::Approx(actual.heatIntoWall).epsilon(1.e-8).scale(1.));
            if (gas && modal)
            {
                REQUIRE(std::abs(reference.heatIntoWall) > 1.e-9);
                // Request a detached site dump after the aggregate-only hit.
                // The GPU produces the same physical rows before reduction.
                auto &domain = gpu.GetDomain(0);
                const auto frame = domain.CaptureImmersedWall(false, 1);
                const auto prefix = (std::filesystem::temp_directory_path() /
                                     ("dnds-immersed-sst-" + std::to_string(getpid())))
                                        .string();
                frame.Write(prefix, domain.Discretization().Metrics().Communication());
                const auto file = H5Fopen((prefix + "_ibm.vtkhdf").c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
                REQUIRE(file >= 0);
                const auto heat = ReadImmersedOutput(file, "/VTKHDF/CellData/HeatIntoWall");
                const auto available = ReadImmersedOutput(file, "/VTKHDF/CellData/HeatAvailable");
                const auto area = ReadImmersedOutput(file, "/VTKHDF/CellData/Area");
                H5Fclose(file);
                std::filesystem::remove(prefix + "_ibm.vtkhdf");
                CHECK(heat.size() == size_t(actual.sites));
                CHECK(std::accumulate(available.begin(), available.end(), 0.) == double(actual.sites));
                CHECK(std::accumulate(area.begin(), area.end(), 0.) == doctest::Approx(actual.area).epsilon(1.e-11));
                CHECK(std::accumulate(heat.begin(), heat.end(), 0.) == doctest::Approx(actual.heatIntoWall).epsilon(1.e-10).scale(1.));
            }
            // One bounded solve also exercises the assembled wall blocks.
            REQUIRE(cpu.Advance(1.e-6).accepted);
            REQUIRE(gpu.Advance(1.e-6).accepted);
            const auto advanced = gpu.GetDomain(0).Dofs().CoupledField().Owned().To(DNDS::Runtime::Device::Host());
            const auto step = compare(cpu.GetDomain(0).Dofs().CoupledField().Owned(), advanced, 3.e-7);
            MESSAGE("SST gas=", gas, " modal=", modal, " scaled residual=", residual, " step=", step,
                    " heat=", actual.heatIntoWall);
        }
}
#endif

TEST_CASE("Stationary steady IBM applies steering and writes fields at a correction boundary")
{
    auto settings = Settings();
    settings.immersedWall.motion = {};
    settings.equation = C::EquationSettings{};
    settings.equation.transport = "NewtonianFourier";
    settings.equation.viscosity = 1e-4;
    settings.initialState = nullptr;
    settings.initialPrimitive = {1, .1, 0, 0, 1};
    for (const auto *zone : {"3", "4"})
    {
        settings.boundaries[zone] = C::BoundarySettings{};
        settings.boundaries[zone].kind = "farfield";
        settings.boundaries[zone].primitive = settings.initialPrimitive;
    }
    settings.implicit.iterations = 6;
    settings.implicit.minIterations = 6;
    settings.implicit.rejectUnconvergedStages = false;
    settings.execution.overlap = false;
    int pid = mpi.rank == 0 ? int(getpid()) : 0;
    MPI_Bcast(&pid, 1, MPI_INT, 0, mpi.comm);
    const auto dir = std::filesystem::temp_directory_path() / ("steady-ibm-live-" + std::to_string(pid));
    const auto prefix = (dir / "run").string();
    bool exact = false, wall = false, async = false;
    SUBCASE("Write the latest iterate") {}
    SUBCASE("Write an exact internal checkpoint") { exact = true; }
    SUBCASE("Capture the internal wall with the checkpoint")
    {
        wall = exact = true;
        SUBCASE("Synchronous") {}
        SUBCASE("Asynchronous")
        {
            int provided;
            MPI_Query_thread(&provided);
            if (provided != MPI_THREAD_MULTIPLE)
                return;
            async = true;
        }
        settings.boundaries["2"].thermal = "isothermal";
        settings.boundaries["2"].temperature = .98;
        auto &model = settings.numerics.wallModel;
        model.lambda = model.eta = 0;
        model.search.enabled = true;
        model.search.zones = {2};
        model.search.minHeight = .12;
        model.search.maxHeight = .55;
    }
    const auto config = C::SimulationConfig::ResolveCollective(
        {{"defaults", settings},
         {"time", {{"method", "bdf1"}, {"steady", true}, {"dt", 1}, {"steps", 1}}},
         {"output", {{"prefix", prefix}, {"asynchronous", async}, {"visualizationInterval", 0}, {"checkpointInterval", 0}, {"finalSnapshot", false}, {"implicit", {{"exactCheckpoint", exact}, {"immersedWallInterval", wall ? 1 : 0}}}}}},
        mpi.comm);
    C::Simulation simulation(config, mpi.comm);
    C::RunControl control(config, mpi.rank);
    if (mpi.rank == 0)
    {
        const auto queued = control.EnqueueConfigPatch({{"/implicit/iterations", 2}, {"/implicit/minIterations", 2}},
                                                       C::ControlBoundary::Iteration);
        REQUIRE(queued.first);
        REQUIRE(queued.second.applyAt == "iteration");
        REQUIRE(control.EnqueueSnapshot(true, true, C::ControlBoundary::Iteration).applyAt == "iteration");
    }
    {
        C::OutputCoordinator output(simulation, config, mpi, MPI_Wtime(), &control);
        // Leave the step-boundary poll out so the requests can only be applied
        // by the in-solve callback.
        output.BeginAttempt(1, 0, 0);
        const auto outcome = simulation.Advance(1);
        output.FlushPending();
        REQUIRE(outcome.accepted);
        if (wall)
        {
            output.CompleteAcceptedStep(1, 0, {}, false, false);
            output.Finalize(C::RunStop::None, true);
        }
        const auto token = C::OutputPlan::InternalToken(1, 0, 1) + "-live2";
        const C::OutputPlan plan(config.Output(), 1);
        auto checkpoint = plan.InternalCheckpointPath(0, token);
        if (mpi.rank == 0)
        {
            const auto updates = control.RecentUpdates();
            REQUIRE(updates.size() == 2);
            for (const auto &entry : updates)
            {
                CHECK(entry.at("state") == "applied");
                CHECK(entry.at("appliedIteration") == 1);
            }
            CHECK(control.CurrentConfiguration().at("domains").at(0).at("settings").at("implicit").at("iterations") == 2);
            auto visual = plan.VisualizationPrefix(0, token);
            if (wall)
            {
                // Trial and attempt are encoded in the wall snapshot key.
                const auto start = visual + "-T";
                int found = 0;
                for (const auto &item : std::filesystem::directory_iterator(dir))
                {
                    const auto path = item.path().string();
                    if (path.find(start) == 0 && path.find("-W1_ibm.vtkhdf") != std::string::npos)
                    {
                        ++found;
                        visual = path.substr(0, path.size() - std::string("_ibm.vtkhdf").size());
                        checkpoint = visual + ".h5";
                        const auto file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
                        REQUIRE(file >= 0);
                        const auto heat = ReadImmersedOutput(file, "/VTKHDF/CellData/HeatIntoWall");
                        H5Fclose(file);
                        CHECK(!heat.empty());
                        CHECK(std::isfinite(std::accumulate(heat.begin(), heat.end(), 0.)));
                    }
                }
                CHECK(found == 1);
            }
            CHECK(std::filesystem::is_regular_file(checkpoint));
            CHECK(std::filesystem::is_regular_file(visual + ".vtkhdf"));
        }
        if (!exact)
        {
            auto continued = settings;
            continued.numerics.reconstruction = "variational";
            continued.numerics.cfv.maxOrder = 2;
            continued.numerics.cfv.intOrder = 3;
            const auto selected = C::Simulation::ResolveRestartConfiguration(Config(continued, "esdirk3"), checkpoint, mpi.comm);
            C::Simulation replay(selected, mpi.comm, C::Simulation::RestartGeometryFactory(selected, checkpoint, mpi.comm));
            CHECK_THROWS(replay.ReadCheckpoint(checkpoint));
            REQUIRE_NOTHROW(replay.ReadCheckpoint(checkpoint, C::CheckpointLoadMode::MeansOnly));
            CHECK(replay.Time() == 0);
            CHECK(replay.Step() == 0);
            REQUIRE(replay.Advance(.001).accepted);
        }
    }
    MPI_Barrier(mpi.comm);
    if (mpi.rank == 0)
        std::filesystem::remove_all(dir);
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    mpi.setWorld();
    int result = doctest::Context(argc, argv).run();
    MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_INT, MPI_MAX, mpi.comm);
    DNDS::MPI::Finalize();
    return result;
}
