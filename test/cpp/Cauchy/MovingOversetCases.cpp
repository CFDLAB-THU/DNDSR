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
