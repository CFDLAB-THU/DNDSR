#include "doctest.h"
#include <filesystem>
#include <unistd.h>
#include "StaticOversetFixture.hpp"
#include "Cauchy/Geometry/TreeOversetRuntime.hpp"

namespace
{
    namespace C = DNDS::Cauchy;
    namespace T = StaticOversetTest;

    C::Json ImplicitOverset(int ranks, bool split, const std::string &reconstruction)
    {
        auto input = T::Input(ranks, split, !split, reconstruction);
        input["time"]["method"] = "bdf1";
        input["linearCoupling"] = "rankLocal";
        input["defaults"]["implicit"] = {{"iterations", 3}, {"diagonal", "block"}, {"jacobianAction", "assembled"}, {"rejectUnconvergedStages", false}, {"linear", {{"method", "ilu"}, {"stopping", "fixedCount"}, {"iterations", 2}}}};
        return input;
    }
}

TEST_CASE("Stationary overset transfers at the accepted clock and rebuilds the common implicit system")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    for (const bool split : {false, true})
    {
        if (split && mpi.size == 1)
            continue;
        auto input = ImplicitOverset(mpi.size, split, "gradient");
        C::Simulation simulation(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::Geometry);
        REQUIRE(simulation.Advance(.0001).accepted);
        const auto epoch = simulation.GetOversetDiagnostics().epoch;
        const auto before = simulation.Time();
        C::OversetUpdateRequest request;
        auto &size = request.size.emplace();
        size.backgroundCap = .15625;
        size.version = 2;
        size.settings.maximumLevel = 6;
        size.settings.minimumSide = .15625;
        size.settings.balanceRoundLimit = 9;
        size.settings.redistributeRefinement = !split;
        auto bad = request;
        bad.size->backgroundCap = -1;
        CHECK_THROWS(simulation.UpdateTreeOverset(bad));
        CHECK(simulation.GetOversetDiagnostics().epoch == epoch);
        CHECK(simulation.Step() == 1);
        simulation.UpdateTreeOverset(request);
        CHECK(simulation.GetOversetDiagnostics().epoch == epoch + 1);
        CHECK(simulation.Time() == before);
        CHECK(simulation.Step() == 1);
        const auto sum = [&](uint64_t v)
        { return DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(v, mpi.comm); };
        CHECK(sum(simulation.GetOversetDiagnostics().prolongations) > 0);
        for (auto d : simulation.Placement().LocalDomains())
            CHECK(simulation.GetDomain(d).Time() == before);
        REQUIRE(simulation.Advance(.0001).accepted);
        size.backgroundCap = .3125;
        ++size.version;
        request.refreshReconstruction = true;
        simulation.UpdateTreeOverset(request);
        CHECK(sum(simulation.GetOversetDiagnostics().restrictions) > 0);
        REQUIRE(simulation.Advance(.0001).accepted);
        CHECK(simulation.Step() == 3);
    }
}

TEST_CASE("Stationary VR remap preserves a compatible seed and reconstructs on changed supports")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    auto input = ImplicitOverset(mpi.size, false, "variational");
    input["defaults"]["numerics"]["cfv"] = {{"maxOrder", 2}, {"intOrder", 3}};
    input["defaults"]["numerics"]["reconstructionIterations"] = 4;
    C::Simulation simulation(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::Geometry);
    C::OversetUpdateRequest request;
    simulation.UpdateTreeOverset(request);
    REQUIRE(simulation.Advance(.0001).accepted);
    auto &size = request.size.emplace();
    size.backgroundCap = .15625;
    size.version = 2;
    size.settings.maximumLevel = 6;
    size.settings.minimumSide = .15625;
    size.settings.balanceRoundLimit = 9;
    request.refreshReconstruction = true;
    request.localRowSeed = true;
    simulation.UpdateTreeOverset(request);
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(simulation.GetOversetDiagnostics().seededRows, mpi.comm) > 0);
    CHECK(simulation.GetOversetDiagnostics().reconstructionSweeps == 4);
    CHECK_FALSE(simulation.GetOversetDiagnostics().constantFallback);
    REQUIRE(simulation.Advance(.0001).accepted);
    size.backgroundCap = .3125;
    ++size.version;
    request.reconstruct = false;
    simulation.UpdateTreeOverset(request);
    REQUIRE(simulation.Advance(.0001).accepted);
}

namespace
{
    C::Json MovingInput(int ranks, bool split, std::string method = "bdf1")
    {
        auto input = ImplicitOverset(ranks, split, "gradient");
        input["time"]["method"] = method;
        auto &group = input["treeOverset"];
        group["motionInterval"] = .005;
        for (int b = 0; b < 2; ++b)
        {
            group["foreground"][b]["motionRadius"] = 2.01;
            group["foreground"][b]["displacement"] = .009;
            auto &motion = input["domains"][b + 1]["overrides"]["motion"];
            motion["center"] = {b ? 1.65 : -1.65, 0., 0.};
            motion["translationVelocity"] = {b ? .05 : -.05, 0., 0.};
            motion["angularVelocity"] = {0., 0., b ? -.4 : .4};
        }
        return input;
    }
}

TEST_CASE("Moving BDF1 rebinds donors, rejects interval overruns and reassembles at accepted time")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    for (const bool split : {false, true})
    {
        if (split && mpi.size == 1)
            continue;
        const auto input = MovingInput(mpi.size, split);
        C::Simulation simulation(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::Geometry);
        const auto epoch = simulation.GetOversetDiagnostics().epoch;
        const auto builds = simulation.GetInterfaceDiagnostics().mapBuilds;
        CHECK_THROWS((void)simulation.Advance(.006));
        CHECK(simulation.Step() == 0);
        CHECK_THROWS(simulation.UpdateTreeOverset({}));
        REQUIRE(simulation.Advance(.002).accepted);
        CHECK(simulation.GetInterfaceDiagnostics().mapBuilds > builds);
        CHECK(simulation.GetOversetDiagnostics().epoch == epoch);
        CHECK(simulation.PreparePhysicalInterval() == doctest::Approx(.003));
        REQUIRE(simulation.Advance(.003, .005).accepted);
        CHECK(simulation.GetOversetDiagnostics().epoch == epoch);
        CHECK(simulation.PreparePhysicalInterval() == doctest::Approx(.005));
        CHECK(simulation.GetOversetDiagnostics().epoch == epoch + 1);
        REQUIRE(simulation.Advance(.001).accepted);
        CHECK(simulation.Time() == doctest::Approx(.006));
        CHECK(simulation.Step() == 3);
        REQUIRE(simulation.Advance(.004, .01).accepted);
        for (int step = 3; step <= 8; ++step)
        {
            REQUIRE(simulation.Advance(.005, step * .005).accepted);
            if (step == 6)
                for (auto d : simulation.Placement().LocalDomains())
                    (void)simulation.GetDomain(d).Residual();
        }
        CHECK(simulation.Time() == .04);
    }
}

TEST_CASE("Moving assembly validates travel, history and external absolute kinematics")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    auto input = MovingInput(mpi.size, false, "bdf2");
    CHECK_THROWS(C::SimulationConfig::ResolveCollective(input, mpi.comm));
    input = MovingInput(mpi.size, false);
    input["treeOverset"]["foreground"][0]["displacement"] = 1.e-6;
    CHECK_THROWS(C::Simulation(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::Geometry));
    input = MovingInput(mpi.size, false);
    input["domains"][1]["overrides"]["motion"] = {{"center", {-1.65, 0., 0.}}};
    auto provider = std::make_shared<C::PrescribedTrajectory>();
    provider->revision = 12;
    provider->travelUpper = [](double a, double b, double radius)
    { return (b - a) * (1 + .2 * radius); };
    provider->sample = [](double time)
    {
        C::RigidKinematics k;
        k.center = {-1.65 + .1 * std::sin(time), 0., 0.};
        k.velocity = {.1 * std::cos(time), 0., 0.};
        k.angularVelocity = {0., 0., .2};
        k.orientation = {std::cos(.1 * time), 0., 0., std::sin(.1 * time)};
        return k;
    };
    auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm).WithTrajectory("left", provider);
    const auto frame = C::RigidMotion(config.Domains()[1].settings.motion, 2).At(.25);
    const auto p = frame.WorldPoint({-.65, 0., 0.});
    CHECK(p[0] == doctest::Approx(-1.65 + .1 * std::sin(.25) + std::cos(.05)));
    CHECK(p[1] == doctest::Approx(std::sin(.05)));
    auto wrong = std::make_shared<C::PrescribedTrajectory>(*provider);
    wrong->travelUpper = [](double, double, double)
    { return 0.; };
    CHECK_THROWS(C::Simulation(config.WithTrajectory("left", wrong), mpi.comm, T::Geometry));
    C::Simulation simulation(config, mpi.comm, T::Geometry);
    REQUIRE(simulation.Advance(.005).accepted);
    REQUIRE(simulation.Advance(.001).accepted);
}

namespace
{
    std::array<double, 3> PressureOrFlowMoments(C::Simulation &simulation)
    {
        std::array<double, 3> sum{};
        for (auto d : simulation.Placement().LocalDomains())
        {
            auto &domain = simulation.GetDomain(d);
            const auto &state = domain.Dofs();
            const auto means = state.ReadOwned();
            const auto layout = means.ComponentLayout();
            const auto values = layout.View();
            const auto geometry = domain.Discretization().Metrics().AcquireRead();
            geometry.VisitCells([&](auto cells)
                                {
                for (DNDS::index i=0;i<DNDS::index(state.Space().OwnedRows());++i)
                    if (cells.IsActive(i))
                    {
                        const double v=cells.GetCellVol(i);
                        if (!d)
                        {
                            sum[0]+=v;
                            sum[1]+=v*values(i,3);
                        }
                        for (int k=0;k<values.ComponentNumber();++k)
                            sum[2]+=v*values(i,k)*values(i,k);
                    } });
        }
        MPI_Allreduce(MPI_IN_PLACE, sum.data(), int(sum.size()), MPI_DOUBLE, MPI_SUM, simulation.Placement().Control());
        return sum;
    }

    C::Json FreePressureInput(int ranks)
    {
        auto input = MovingInput(ranks, false);
        auto &defaults = input["defaults"];
        defaults.erase("initialPrimitive");
        defaults["equation"] = {{"system", "incompressibleACM"}, {"eos", "none"}, {"referenceScales", {{"rho0", 1}, {"U0", 1}, {"L0", 1}, {"T0", 300}}}};
        defaults["initialState"] = {{"type", "primUP"}, {"state", {.05, 0., 0., -2.}}};
        defaults["numerics"]["viscousGradient"] = "polynomial";
        return input;
    }
}

TEST_CASE("Moving free pressure keeps its implicit datum at AMR and on the new donor graph")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    auto input = FreePressureInput(mpi.size);
    C::Simulation simulation(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::Geometry);
    REQUIRE(simulation.Advance(.005).accepted);
    C::OversetUpdateRequest request;
    auto &size = request.size.emplace();
    size.backgroundCap = .15625;
    size.version = 8;
    size.settings.maximumLevel = 6;
    size.settings.minimumSide = .15625;
    size.settings.balanceRoundLimit = 9;
    simulation.UpdateTreeOverset(request);
    const auto remapped = PressureOrFlowMoments(simulation);
    CHECK(remapped[1] / remapped[0] == doctest::Approx(-2.).epsilon(1.e-11));
    REQUIRE(simulation.Advance(.001).accepted);
    const auto advanced = PressureOrFlowMoments(simulation);
    CHECK(advanced[1] / advanced[0] == doctest::Approx(-2.).epsilon(1.e-11));
}

TEST_CASE("Moving restart restores accepted AMR, BG lifetime, interval phase and new rank ownership")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    const auto make = [](int n)
    {
        auto input = MovingInput(n, false);
        input["treeOverset"]["backgroundMinActiveIntervals"] = 4;
        return input;
    };
    const auto config = C::SimulationConfig::ResolveCollective(make(mpi.size), mpi.comm);
    C::Simulation original(config, mpi.comm, T::Geometry);
    REQUIRE(original.Advance(.005).accepted);
    C::OversetUpdateRequest request;
    auto &size = request.size.emplace();
    size.backgroundCap = .15625;
    size.version = 17;
    size.settings.maximumLevel = 6;
    size.settings.minimumSide = .15625;
    size.settings.balanceRoundLimit = 9;
    original.UpdateTreeOverset(request);
    REQUIRE(original.GetOversetDiagnostics().epoch == 1);
    int pid = getpid();
    MPI_Bcast(&pid, 1, MPI_INT, 0, mpi.comm);
    const auto path = (std::filesystem::temp_directory_path() / ("cauchy-moving-" + std::to_string(pid) + ".h5")).string();
    for (int phase = 0; phase < 3; ++phase)
    {
        if (phase == 1)
            REQUIRE(original.Advance(.002, .007).accepted);
        if (phase == 2)
            REQUIRE(original.Advance(.003, .010).accepted);
        original.WriteCheckpoint(path, true);
        const auto expected = PressureOrFlowMoments(original);
        const auto metadata = original.OversetCheckpoint();
        MPI_Comm readers = MPI_COMM_NULL;
        const int count = phase == 1 ? mpi.size : std::max(1, mpi.size / 2);
        MPI_Comm_split(mpi.comm, mpi.rank < count ? 0 : MPI_UNDEFINED, mpi.rank, &readers);
        if (readers != MPI_COMM_NULL)
        {
            auto resolved = C::SimulationConfig::ResolveCollective(make(count), readers);
            resolved = C::Simulation::ResolveRestartConfiguration(resolved, path, readers);
            {
                C::Simulation next(resolved, readers, C::Simulation::RestartGeometryFactory(resolved, path, readers, T::Geometry));
                CHECK_THROWS(next.PreparePhysicalInterval());
                next.ReadCheckpoint(path);
                CHECK(next.OversetCheckpoint() == metadata);
                CHECK(next.Time() == original.Time());
                CHECK(next.Step() == original.Step());
                const auto actual = PressureOrFlowMoments(next);
                for (size_t i = 0; i < actual.size(); ++i)
                    CHECK(actual[i] == doctest::Approx(expected[i]).epsilon(5.e-12));
                CHECK(next.PreparePhysicalInterval() == doctest::Approx(phase == 1 ? .003 : .005));
                CHECK(next.GetOversetDiagnostics().epoch == uint64_t(phase == 2 ? 2 : 1));
                REQUIRE(next.Advance(.001).accepted);
            }
            MPI_Comm_free(&readers);
        }
        MPI_Barrier(mpi.comm);
    }
    if (!mpi.rank)
    {
        std::filesystem::remove(path);
        std::filesystem::remove_all(path + ".parts");
    }
}

TEST_CASE("Moving initial ACM rate checks reject bad remaps before publication")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    auto input = FreePressureInput(mpi.size);
    input["defaults"]["implicit"]["algebraicRateTolerance"] = 1.e-12;
    input["time"]["method"] = "esdirk2";
    CHECK_THROWS(C::Simulation(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::Geometry));
    input["time"]["method"] = "bdf1";
    // A static transaction using the same fitted collars and deliberately
    // divergent initial wall flow permits a retry with the BDF1 policy.
    input["treeOverset"]["motionInterval"] = 0;
    for (int d = 1; d <= 2; ++d)
        input["domains"][d]["overrides"].erase("motion");
    for (auto &fg : input["treeOverset"]["foreground"])
    {
        fg["motionRadius"] = 0.;
        fg["displacement"] = 0.;
    }
    input["treeOverset"]["initialRate"] = {{"mode", "pressureThenCoupled"}, {"outerIterations", 1}, {"subspace", 2}, {"krylovIterations", 2}, {"maxPressure", 1.e-14}};
    C::Simulation simulation(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::Geometry);
    const auto initial = PressureOrFlowMoments(simulation);
    C::OversetUpdateRequest probe;
    probe.verifyInitialRate = true;
    std::string reason;
    try
    {
        simulation.UpdateTreeOverset(probe);
    }
    catch (const std::exception &e)
    {
        reason = e.what();
    }
    CHECK(reason.find("overset initial ACM rate rejected") != std::string::npos);
    CHECK(simulation.GetOversetDiagnostics().epoch == 0);
    CHECK(simulation.Time() == 0);
    CHECK(PressureOrFlowMoments(simulation) == initial);
    simulation.UpdateTreeOverset({});
    CHECK(simulation.GetOversetDiagnostics().epoch == 1);
}

TEST_CASE("Moving compatible ACM flow passes the explicit-start gate without pressure repair")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    auto input = FreePressureInput(mpi.size);
    input["time"]["method"] = "esdirk2";
    input["defaults"]["implicit"]["algebraicRateTolerance"] = 1.e-8;
    input["defaults"]["implicit"]["absoluteTolerance"] = 1.e-8;
    input["defaults"]["implicit"]["rejectUnconvergedStages"] = true;
    for (int d = 1; d <= 2; ++d)
    {
        auto &motion = input["domains"][d]["overrides"]["motion"];
        motion["translationVelocity"] = {.05, 0., 0.};
        motion["angularVelocity"] = {0., 0., 0.};
    }
    C::Simulation simulation(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::Geometry);
    REQUIRE(simulation.Advance(.005).accepted);
    REQUIRE(simulation.Advance(.001).accepted);
    const auto &report = simulation.GetOversetDiagnostics().initialRate;
    CHECK(report.evaluations == 1);
    CHECK_FALSE(report.pressureAttempted);
    CHECK(report.before < 1.e-8);
}
