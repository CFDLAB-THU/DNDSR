#include "doctest.h"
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
    simulation.UpdateTreeOverset(request);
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
            REQUIRE(simulation.Advance(.005, step * .005).accepted);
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
    C::Simulation simulation(config, mpi.comm, T::Geometry);
    REQUIRE(simulation.Advance(.005).accepted);
    REQUIRE(simulation.Advance(.001).accepted);
}
