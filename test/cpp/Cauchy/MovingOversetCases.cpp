#include "doctest.h"
#include <algorithm>
#include <array>
#include <filesystem>
#include <numeric>
#include <type_traits>
#include <unistd.h>
#include "StaticOversetFixture.hpp"
#include "Cauchy/Geometry/TreeOversetRuntime.hpp"
#include "Cauchy/IO/CheckpointMetadata.hpp"
#include "Cauchy/Implicit/InterfaceLinearization.hpp"
#include "Cauchy/Physics/ACMFlux.hpp"

namespace
{
    namespace C = DNDS::Cauchy;
    namespace T = StaticOversetTest;

    using T::FreePressureInput;
    using T::ImplicitOverset;
    using T::MovingInput;

    // Apply the same collective patch on ranks without a local copy of domain zero too.
    void SetLinearIterations(C::Simulation &simulation, const C::SimulationConfig &config, int iterations)
    {
        std::vector<C::ImplicitSettings> batch;
        for (const auto &domain : config.Domains())
        {
            batch.push_back(domain.settings.implicit);
            batch.back().linear.iterations = iterations;
        }
        simulation.ApplyLiveImplicitSettings(batch);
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
        const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
        C::Simulation simulation(config, mpi.comm, T::Geometry);
        REQUIRE(simulation.Advance(.0001).accepted);
        SetLinearIterations(simulation, config, 3);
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
        const auto work = simulation.RankLinearWork();
        CHECK(work.solves > 0);
        CHECK(work.iterations == 3 * work.solves);
        size.backgroundCap = .3125;
        ++size.version;
        request.refreshReconstruction = true;
        simulation.UpdateTreeOverset(request);
        CHECK(sum(simulation.GetOversetDiagnostics().restrictions) > 0);
        REQUIRE(simulation.Advance(.0001).accepted);
        CHECK(simulation.Step() == 3);
    }
}

TEST_CASE("Overset positivity totals include every owned row once across dislocated domains")
{
    DNDS::MPIInfo world;
    world.setWorld();
    const auto measure = [](const DNDS::MPIInfo &mpi, bool split)
    {
        auto input = T::Input(mpi.size, split, false);
        auto &numerics = input["domains"][0]["overrides"]["numerics"];
        numerics = {{"positivity", true}, {"p1Limiter", "none"}, {"positivityBetaCutoff", 0.}};
        C::Simulation simulation(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::Geometry);
        // A velocity jump away from both foregrounds activates the direct P1
        // limiter only on the background. Foreground-only ranks contribute (0,1).
        if (simulation.Local(0))
        {
            auto &bg = simulation.GetDomain(0);
            const auto &fv = bg.Discretization();
            auto write = bg.Dofs().WriteOwned();
            const auto layout = write.ComponentLayout();
            const auto values = layout.View();
            for (T::I i = 0; i < bg.Dofs().Space().OwnedRows(); ++i)
                if (fv.Metrics().GetCellCent(i)[1] > 3)
                {
                    const auto jump = fv.Equation().Gas().Conservative({1., 10., 0., 0., .01});
                    for (int j = 0; j < 5; ++j)
                        values(i, j) = jump[j];
                }
        }
        C::OversetUpdateRequest request;
        request.reconstruct = false;
        simulation.UpdateTreeOverset(request);
        const auto &report = simulation.GetOversetDiagnostics();
        return std::make_pair(report.limitedRows, report.minimumTheta);
    };
    const auto reference = measure(DNDS::MPIInfo(MPI_COMM_SELF), false);
    REQUIRE(reference.first > 0);
    CHECK(reference.second < 1);
    if (world.size > 1)
        for (bool split : {false, true})
        {
            CAPTURE(split);
            const auto actual = measure(world, split);
            CHECK(actual.first == reference.first);
            CHECK(actual.second == doctest::Approx(reference.second).epsilon(1.e-12));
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

TEST_CASE("Configured foreground sizing follows accepted motion with no analytic regions")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    for (const bool enabled : {false, true})
    {
        auto input = MovingInput(mpi.size, false);
        auto &group = input["treeOverset"];
        group["foregroundSizing"] = enabled;
        group["forceIntervalCuts"] = true;
        for (auto &body : group["foreground"])
            body["sizeField"] = "minimumChord";
        C::Simulation sim(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::Geometry);
        for (int epoch = 0; epoch < 3; ++epoch)
        {
            REQUIRE(sim.Advance(.0025).accepted);
            const auto &d = sim.GetOversetDiagnostics();
            CHECK(d.epoch == uint64_t(epoch));
            CHECK(d.repartitioned);
            CHECK(d.sizing.peak[0] == 1);
            CHECK((d.sizing.peak[2] > 0) == enabled);
            CHECK(d.sizing.high[0] <= 1.);
            const auto count = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(d.sizing.sum[0], mpi.comm);
            CHECK((count > 1024) == enabled);
            REQUIRE(sim.Advance(.0025).accepted);
            CHECK(sim.GetOversetDiagnostics().epoch == uint64_t(epoch));
        }
    }
}

TEST_CASE("Moving DITR uses both rank-local donor graphs and rebuilds them on the next assembly")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    for (bool split : {false, true})
    {
        if (split && mpi.size == 1)
            continue;
        CAPTURE(split);
        auto input = MovingInput(mpi.size, split, "ditr");
        input.erase("linearCoupling");
        input["defaults"]["implicit"]["iterations"] = 4;
        input["defaults"]["implicit"]["minIterations"] = 4;
        input["time"]["ditr"] = {{"variant", "U2R1"}, {"fraction", 1. / 3.}, {"theta", 8. / 9.}, {"iterations", 3}, {"minIterations", 3}};
        const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
        REQUIRE(config.RankLocalLinear());
        CHECK(config.Root().at("linearCoupling") == "rankLocal");
        C::Simulation simulation(config, mpi.comm, T::Geometry);
        for (int step = 0; step < 2; ++step)
        {
            if (step == 1)
                SetLinearIterations(simulation, config, 3);
            REQUIRE(simulation.Advance(.005).accepted);
            const auto &assembly = simulation.GetOversetDiagnostics();
            CHECK(assembly.epoch == uint64_t(step));
            CHECK(assembly.stageGraphs == 2);
            const auto work = simulation.RankLinearWork();
            CHECK(work.rows == size_t(assembly.active));
            CHECK(work.solves == 6);
            CHECK(work.iterations == 6 * (2 + step));
            CHECK(work.matrixBytes >= 2 * work.rows * 25 * sizeof(double));
            CHECK(work.meanBytes == 3 * work.haloRows * 5 * sizeof(double));
            CHECK(work.incrementBytes == (1 + step) * work.meanBytes);
            for (auto domain : simulation.Placement().LocalDomains())
                CHECK(simulation.GetDomain(domain).LocalLinearWork().solves == 0);
        }
    }
}

TEST_CASE("Retained moving overset excludes nonmembers through a complete reassembly")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    if (mpi.size < 4)
        return;
    for (bool sharedBackground : {false, true})
    {
        CAPTURE(sharedBackground);
        auto input = MovingInput(mpi.size, true, "ditr");
        // Rank 3 is control-only. Rank 2 is always BG-only. Each FG owns
        // one communicator and exists on exactly one simulation rank.
        input["domains"][0]["ranks"] = sharedBackground ? std::vector<int>{2, 1, 0} : std::vector<int>{2};
        input["domains"][1]["ranks"] = {0};
        input["domains"][2]["ranks"] = {1};
        const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
        C::Simulation run(config, mpi.comm, T::Geometry);
        const auto epoch = run.GetOversetDiagnostics().epoch;
        for (int step = 0; step != 2; ++step)
        {
            REQUIRE(run.Advance(.005, .005 * (step + 1)).accepted);
            CHECK(run.Local(0) == (mpi.rank == 2 || (sharedBackground && mpi.rank < 2)));
            CHECK(run.Local(1) == (mpi.rank == 0));
            CHECK(run.Local(2) == (mpi.rank == 1));
            for (int d = 0; d < 3; ++d)
                if (run.Local(d))
                {
                    CHECK(run.GetDomain(d).Time() == run.Time());
                    CHECK(DNDS::MPIInfo(run.GetDomain(d).Communicator()).size == (sharedBackground && d == 0 ? 3 : 1));
                }
                else
                    CHECK(run.Placement().DomainRank(d) < 0);
        }
        CHECK(run.GetOversetDiagnostics().epoch == epoch + 1);
        CHECK(run.Step() == 2);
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
        CHECK(simulation.GetOversetDiagnostics().stageRoutes > 0);
        CHECK(simulation.GetOversetDiagnostics().stageGraphs == 1);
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
    input["treeOverset"]["initialRate"]["traceSweeps"] = 0;
    CHECK_THROWS(C::SimulationConfig::ResolveCollective(input, mpi.comm));
    input = MovingInput(mpi.size, false);
    input["treeOverset"]["initialRate"]["checkEndpoint"] = true;
    CHECK_THROWS(C::SimulationConfig::ResolveCollective(input, mpi.comm));
    input = MovingInput(mpi.size, false);
    input["treeOverset"]["suppressCompetition"] = true;
    input["treeOverset"]["nextGapError"] = -.05;
    CHECK_THROWS(C::SimulationConfig::ResolveCollective(input, mpi.comm));
    input["treeOverset"]["nextGapError"] = .05;
    const auto configured = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    CHECK(configured.TreeOverset()->suppressCompetition);
    CHECK(configured.TreeOverset()->rejectRepeatedDeferral);
    CHECK(configured.TreeOverset()->nextGapError.value() == .05);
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

TEST_CASE("Moving foreground admission rejects a late body collectively and preserves the accepted interval")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    auto input = MovingInput(mpi.size, mpi.size > 1);
    if (mpi.size > 1)
    {
        // Keep the mismatching rank off both foregrounds. With three or
        // more ranks it owns no mesh at all.
        input["domains"][0]["ranks"] = {1};
        input["domains"][1]["ranks"] = {0};
        input["domains"][2]["ranks"] = {0};
    }
    input["domains"][2]["overrides"]["motion"] = {{"center", {1.65, 0., 0.}}};
    auto trajectory = std::make_shared<C::PrescribedTrajectory>();
    trajectory->revision = 17;
    trajectory->sample = [](double)
    {
        C::RigidKinematics sample;
        sample.center = {1.65, 0., 0.};
        return sample;
    };
    trajectory->travelUpper = [](double, double, double)
    { return 0.; };
    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm).WithTrajectory("right", trajectory);
    const C::DomainPlacement placement(mpi.comm, config.RankGroups());
    C::OversetSources sources(config.Domains().size());
    for (const auto id : placement.LocalDomains())
        sources[id].emplace(T::Geometry(id, config.Domains()[id], DNDS::MPIInfo(placement.Context(id)->Communicator())));
    C::OversetDiagnostics diagnostics;
    std::unique_ptr<C::TreeOversetRuntime> runtime;
    C::PrepareStaticTreeOverset(config, placement, sources, diagnostics, runtime);
    const double end = runtime->EndTime();
    const auto before = runtime->Checkpoint(config, end);
    const bool fault = mpi.rank == mpi.size - 1;
    CHECK_THROWS(runtime->Routes(config, placement, fault ? 2 * end : end / 2));
    auto changed = std::make_shared<C::PrescribedTrajectory>(*trajectory);
    if (fault)
        changed->sample = [sample = trajectory->sample, end, single = mpi.size == 1](double time)
        {
            auto value = sample(time);
            if (time > 0 && time != end)
            {
                if (single)
                    throw std::runtime_error("prescribed sample unavailable");
                // Only presence changes. A numeric zero must remain distinct
                // from an unspecified derivative in the last body record.
                value.angularAcceleration = C::Vector3{};
            }
            return value;
        };
    const auto bad = config.WithTrajectory("right", changed);
    CHECK_THROWS(runtime->Routes(bad, placement, end / 2));
    CHECK_NOTHROW(runtime->Routes(config, placement, end / 2));
    int consumers = 0;
    const auto consume = [&](const auto &, const auto &, auto &&, auto &&)
    { ++consumers; };
    CHECK_THROWS(runtime->Update(bad, placement, {}, diagnostics, end, consume));
    CHECK(consumers == 0);
    CHECK(runtime->Checkpoint(config, end) == before);
    CHECK_NOTHROW(runtime->Update(config, placement, {}, diagnostics, end, consume));
    CHECK(consumers == 1);
    CHECK(runtime->EndTime() == 2 * end);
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

namespace
{
    struct RestartCell
    {
        std::array<T::I, 2> key;
        T::I active, age;
        std::array<double, 5> mean{};
    };

    // Small fixture oracle. Keep every leaf, including holes with no BG
    // numerical row. The field comparison is keyed independently of rank
    // and storage order and cannot be satisfied by a permutation of means.
    std::vector<RestartCell> RestartCells(const C::Simulation &simulation)
    {
        static_assert(std::is_trivially_copyable_v<RestartCell>);
        const DNDS::MPIInfo comm(simulation.Placement().Control());
        std::vector<RestartCell> local;
        for (const auto d : simulation.Placement().LocalDomains())
        {
            const auto &domain = simulation.GetDomain(d);
            const auto &geometry = domain.Discretization().PreparedGeometry();
            const auto ids = C::CheckpointMetadata::CellIds(domain, true);
            const auto keys = ids.Read();
            const auto mask = geometry.Activity()->AcquireRead();
            std::optional<T::R::Array<uint32_t>::ReadLease> ages;
            if (geometry.BackgroundAge())
                ages.emplace(geometry.BackgroundAge()->Read());
            const auto read = domain.Dofs().ReadOwned();
            const auto layout = read.ComponentLayout();
            const auto values = layout.View();
            REQUIRE(values.ComponentNumber() == 5);
            for (T::I i = 0; i < ids.RowCount(); ++i)
            {
                RestartCell row{{d, keys.View()(i, 0)}, mask.HostView().IsActive(i), ages ? T::I(ages->View()(i, 0)) : -1};
                if (row.active)
                {
                    const auto cell = geometry.IsCartesian() ? geometry.CartesianNumbering().LeafToCell(i) : i;
                    for (int j = 0; j < 5; ++j)
                        row.mean[j] = values(cell, j);
                }
                local.push_back(row);
            }
        }
        const int bytes = int(local.size() * sizeof(RestartCell));
        std::vector<int> counts(comm.size), offsets(comm.size);
        MPI_Allgather(&bytes, 1, MPI_INT, counts.data(), 1, MPI_INT, comm.comm);
        std::exclusive_scan(counts.begin(), counts.end(), offsets.begin(), 0);
        std::vector<RestartCell> all((offsets.back() + counts.back()) / sizeof(RestartCell));
        MPI_Allgatherv(local.data(), bytes, MPI_BYTE, all.data(), counts.data(), offsets.data(), MPI_BYTE, comm.comm);
        std::sort(all.begin(), all.end(), [](const auto &a, const auto &b)
                  { return a.key < b.key; });
        return all;
    }

    void CompareRestartCells(const std::vector<RestartCell> &expected, const std::vector<RestartCell> &actual, double tolerance)
    {
        REQUIRE(expected.size() == actual.size());
        for (size_t i = 0; i < expected.size(); ++i)
        {
            const auto &a = expected[i], &b = actual[i];
            CAPTURE(a.key[0]);
            CAPTURE(a.key[1]);
            if (i)
                CHECK(expected[i - 1].key != a.key);
            CHECK(a.key == b.key);
            CHECK(a.active == b.active);
            CHECK(a.age == b.age);
            if (a.active)
                for (int j = 0; j < 5; ++j)
                    CHECK(std::abs(a.mean[j] - b.mean[j]) <= tolerance * std::max(1., std::abs(a.mean[j])));
        }
    }

    using History = std::array<std::vector<C::NonlinearProgress>, 3>;

    History AdvanceAndObserve(C::Simulation &simulation)
    {
        History history;
        for (auto d : simulation.Placement().LocalDomains())
            simulation.GetDomain(d).SetProgressObserver([&, d](const auto &row)
                                                        { history[d].push_back(row); });
        const auto result = simulation.Advance(.001);
        for (auto d : simulation.Placement().LocalDomains())
            simulation.GetDomain(d).SetProgressObserver({});
        REQUIRE(result.accepted);
        return history;
    }
}

TEST_CASE("Moving restart restores accepted AMR, BG lifetime, interval phase and new rank ownership")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    bool compareStep = false;
    SUBCASE("ILU at each interval phase") {}
    SUBCASE("Jacobi after a cut") { compareStep = true; }
    const auto make = [compareStep](int n)
    {
        auto input = MovingInput(n, false);
        input["treeOverset"]["backgroundMinActiveIntervals"] = 4;
        // Rank-local ILU changes the preconditioner when the cut moves.
        // One Jacobi sweep per halo retains the same iteration equations.
        if (compareStep)
        {
            input["defaults"]["implicit"]["linear"]["method"] = "jacobi";
            input["defaults"]["implicit"]["minIterations"] = 3;
        }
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
    for (int phase = 0; phase < (compareStep ? 1 : 3); ++phase)
    {
        if (phase == 1)
            REQUIRE(original.Advance(.002, .007).accepted);
        if (phase == 2)
            REQUIRE(original.Advance(.003, .010).accepted);
        original.WriteCheckpoint(path, true);
        const auto expected = PressureOrFlowMoments(original);
        const auto metadata = original.OversetCheckpoint();
        const auto saved = RestartCells(original);
        const auto savedStep = original.Step();
        const auto savedTime = original.Time();
        History history;
        std::vector<RestartCell> continued;
        if (compareStep)
        {
            history = AdvanceAndObserve(original);
            continued = RestartCells(original);
        }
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
                CHECK(next.Time() == savedTime);
                CHECK(next.Step() == savedStep);
                CompareRestartCells(saved, RestartCells(next), 0.);
                const auto actual = PressureOrFlowMoments(next);
                for (size_t i = 0; i < actual.size(); ++i)
                    CHECK(actual[i] == doctest::Approx(expected[i]).epsilon(5.e-12));
                CHECK(next.PreparePhysicalInterval() == doctest::Approx(phase == 1 ? .003 : .005));
                CHECK(next.GetOversetDiagnostics().epoch == uint64_t(phase == 2 ? 2 : 1));
                if (!compareStep)
                    REQUIRE(next.Advance(.001).accepted);
                else
                {
                    const auto replay = AdvanceAndObserve(next);
                    CHECK(next.Time() == original.Time());
                    CHECK(next.Step() == original.Step());
                    CompareRestartCells(continued, RestartCells(next), 5.e-12);
                    for (auto d : next.Placement().LocalDomains())
                    {
                        CAPTURE(d);
                        REQUIRE_FALSE(history[d].empty());
                        REQUIRE(replay[d].size() == history[d].size());
                        CHECK(replay[d].back().terminal);
                        for (size_t k = 0; k < history[d].size(); ++k)
                        {
                            const auto &a = history[d][k], &b = replay[d][k];
                            CHECK(a.stage == b.stage);
                            CHECK(a.iteration == b.iteration);
                            CHECK(a.observedIteration == b.observedIteration);
                            CHECK(a.converged == b.converged);
                            CHECK(a.terminal == b.terminal);
                            CHECK(a.linearIterations == b.linearIterations);
                            REQUIRE(a.residual.size() == b.residual.size());
                            for (size_t j = 0; j < a.residual.size(); ++j)
                                CHECK(std::abs(a.residual[j] - b.residual[j]) <= 5.e-12 * std::max(1., std::abs(a.residual[j])));
                        }
                    }
                }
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
    input["treeOverset"]["initialRate"]["traceSweeps"] = 3;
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

TEST_CASE("Moving ACM screens the DITR pressure sweep separately from invertibility")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    auto input = FreePressureInput(mpi.size);
    input["time"]["method"] = "ditr";
    input["linearCoupling"] = "perDomain";
    input["time"]["ditr"] = {{"fraction", .55}, {"variant", "U2R1"}, {"theta", .9146}};
    CHECK_THROWS(C::SimulationConfig::ResolveCollective(input, mpi.comm));
    input["time"]["ditr"]["theta"] = 1.25;
    CHECK_NOTHROW(C::SimulationConfig::ResolveCollective(input, mpi.comm));
    input["time"]["ditr"]["theta"] = .9146;
    input["time"]["ditr"]["variant"] = "U2R2";
    CHECK_NOTHROW(C::SimulationConfig::ResolveCollective(input, mpi.comm));
    input["time"]["ditr"]["fraction"] = .65;
    CHECK_THROWS(C::SimulationConfig::ResolveCollective(input, mpi.comm));
}

TEST_CASE("Moving BDF1 can reject a refreshed endpoint without publishing trial fields or routes")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    auto input = FreePressureInput(mpi.size);
    // Permit the capped nonlinear iterate to reach the independent endpoint
    // check. The wall and the initial uniform flow disagree deliberately.
    input["defaults"]["implicit"]["algebraicRateTolerance"] = 1.e-14;
    input["treeOverset"]["initialRate"]["checkEndpoint"] = true;
    C::Simulation simulation(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::Geometry);
    const auto before = PressureOrFlowMoments(simulation);
    const auto checkpoint = simulation.OversetCheckpoint();
    for (int i = 0; i < 2; ++i)
    {
        const auto step = simulation.Advance(.005 / (i + 1));
        CHECK_FALSE(step.accepted);
        CHECK(step.reason.find("refreshed endpoint") != std::string::npos);
        CHECK(simulation.GetOversetDiagnostics().endpointChecks == uint64_t(i + 1));
        CHECK(simulation.GetOversetDiagnostics().endpointContinuityRatio > 1);
        CHECK(simulation.OversetCheckpoint() == checkpoint);
        CHECK(PressureOrFlowMoments(simulation) == before);
        CHECK(simulation.Time() == 0);
        CHECK(simulation.Step() == 0);
    }
}

TEST_CASE("Relative ACM continuity allows a finite capped DITR step and preserves its diagnostics")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    auto input = FreePressureInput(mpi.size);
    input["time"]["method"] = "ditr";
    input["time"]["ditr"] = {{"fraction", 1. / 3.}, {"variant", "U2R1"}, {"theta", 8. / 9.}};
    input.erase("linearCoupling");
    auto &controls = input["defaults"]["implicit"];
    controls.erase("rejectUnconvergedStages");
    controls["iterations"] = 1;
    controls["convergenceConditions"] = C::Json::array({{{"components", {"u", "v", "w"}}, {"relativeTolerance", .0025}},
                                                        {{"combine", "and"}, {"components", {"p"}}, {"relativeTolerance", .0025}}});
    input["treeOverset"]["initialRate"]["checkEndpoint"] = true;
    bool accept = true;
    SUBCASE("default") {}
    SUBCASE("strict")
    {
        controls["rejectUnconvergedStages"] = true;
        accept = false;
    }
    C::Simulation sim(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::Geometry);
    const auto result = sim.Advance(.005);
    CHECK(result.accepted == accept);
    CHECK(sim.Step() == (accept ? 1 : 0));
    CHECK(sim.GetOversetDiagnostics().endpointChecks == (accept ? 1 : 0));
    if (accept)
    {
        CHECK(sim.GetOversetDiagnostics().endpointContinuityRMS > 0);
        CHECK(sim.GetOversetDiagnostics().endpointContinuityRatio > 1);
        for (auto d : sim.Placement().LocalDomains())
        {
            const auto &s = sim.GetDomain(d).LastImplicitStages().back();
            CHECK(s.iterations == 1);
            CHECK_FALSE(s.converged);
            CHECK(s.residualTargetRatio > 1);
            for (size_t j = 0; j < 2; ++j)
                CHECK(s.algebraicRateMaxima[j] >= s.algebraicRateRMS[j]);
        }
    }
}

TEST_CASE("Moving compatible ACM flow passes the explicit-start gate without pressure repair")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    auto input = FreePressureInput(mpi.size);
    SUBCASE("ESDIRK2 with rank-local correction")
    {
        input["time"]["method"] = "esdirk2";
    }
    SUBCASE("U2R1 with the two-stage Radau IIA coefficients")
    {
        SUBCASE("per domain") { input["linearCoupling"] = "perDomain"; }
        SUBCASE("default rank correction") { input.erase("linearCoupling"); }
        SUBCASE("explicit rank correction") { input["linearCoupling"] = "rankLocal"; }
        input["time"]["method"] = "ditr";
        input["time"]["ditr"] = {{"variant", "U2R1"}, {"fraction", 1. / 3.}, {"theta", 8. / 9.}};
        input["defaults"]["implicit"]["minIterations"] = 2;
    }
    input["defaults"]["implicit"]["algebraicRateTolerance"] = 1.e-8;
    input["defaults"]["implicit"]["absoluteTolerance"] = 1.e-8;
    input["defaults"]["implicit"]["rejectUnconvergedStages"] = true;
    input["treeOverset"]["initialRate"]["checkEndpoint"] = true;
    for (int d = 1; d <= 2; ++d)
    {
        auto &motion = input["domains"][d]["overrides"]["motion"];
        motion["translationVelocity"] = {.05, 0., 0.};
        motion["angularVelocity"] = {0., 0., 0.};
    }
    const auto resolved = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    for (const auto &d : resolved.Domains())
        CHECK(d.settings.movingOverset);
    C::Simulation simulation(resolved, mpi.comm, T::Geometry);
    REQUIRE(simulation.Advance(.005).accepted);
    REQUIRE(simulation.Advance(.001).accepted);
    const auto &report = simulation.GetOversetDiagnostics().initialRate;
    if (input["time"]["method"] == "ditr")
    {
        const bool joint = input.value("linearCoupling", "auto") != "perDomain";
        CHECK(simulation.GetOversetDiagnostics().stageGraphs == (joint ? 2 : 0));
        CHECK(simulation.RankLinearWork().solves == (joint ? 4 : 0));
    }
    CHECK(simulation.GetOversetDiagnostics().endpointChecks == 1);
    CHECK(simulation.GetOversetDiagnostics().endpointContinuityRatio <= 1);
    CHECK(report.evaluations == 1);
    CHECK_FALSE(report.pressureAttempted);
    CHECK(report.before < 1.e-8);
}

TEST_CASE("Moving directed blocks differentiate the donor state in its own axes")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    constexpr double c = .8, s = .6, scale = .7, diffusion = .09, lambda = 1.45;
    DNDS::Geom::tGPoint rotation;
    rotation << c, -s, 0, s, c, 0, 0, 0, 1;
    const C::InterfaceLinearization face{{.6, -.8, 0.}, .29, {.17, -.09, 0.}, rotation};
    const double speed = .17 * .6 + .09 * .8;
    const auto compare = [&](const auto &blocks, auto q, const auto &flux)
    {
        constexpr double eps = 2.e-5;
        for (size_t j = 0; j < q.size(); ++j)
        {
            auto l = q, r = q;
            l[j] -= eps;
            r[j] += eps;
            const auto lo = flux(l), hi = flux(r);
            for (size_t i = 0; i < q.size(); ++i)
            {
                const auto fd = scale * face.measure * (hi[i] - lo[i]) / (2 * eps);
                CHECK(std::abs(blocks.other(i, j) - fd) < 2.e-8);
            }
        }
    };

    {
        const auto config = C::SimulationConfig::ResolveCollective(MovingInput(mpi.size, false), mpi.comm);
        C::Simulation simulation(config, mpi.comm, T::Geometry);
        const auto &fv = simulation.GetDomain(0).Discretization();
        const C::FlowState left{1.02, .1, .06, 0., 2.7}, right{1.13, .27, -.15, .08, 2.9};
        compare(face.Evaluate<5>(fv, left, right, scale, lambda, diffusion, false), right, [&](auto state)
                {
            const double mx = state[1], my = state[2];
            state[1] = c * mx - s * my;
            state[2] = s * mx + c * my;
            const double vn = (.6 * state[1] - .8 * state[2]) / state[0];
            const double pressure = fv.Equation().Gas().Pressure(state);
            C::FlowState value{};
            for (int j = 0; j < 5; ++j)
                value[j] = .5 * ((vn - speed) * state[j] - (lambda + diffusion) * (state[j] - left[j]));
            value[1] += .5 * .6 * pressure;
            value[2] -= .5 * .8 * pressure;
            value[4] += .5 * vn * pressure;
            return value; });
    }
    for (const auto flux : {"Roe", "rusanov"})
    {
        auto input = FreePressureInput(mpi.size);
        input["defaults"]["numerics"]["flux"] = flux;
        C::Simulation simulation(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::Geometry);
        const auto &fv = simulation.GetDomain(0).Discretization();
        const std::array<double, 4> left{.2, -.3, .1, .4}, right{.1, .2, -.3, .2};
        auto physics = fv.Equation().ACMParameters();
        physics.roe = std::string(flux) == "Roe";
        compare(face.Evaluate<4>(fv, left, right, scale, lambda, diffusion, false), right, [&](auto state)
                {
            const double u = state[0], v = state[1];
            state[0] = c * u - s * v;
            state[1] = s * u + c * v;
            std::array<double, 4> value{};
            C::ACM::NumericalFlux(physics, left, state, face.normal, value, 4, speed);
            for (int j = 0; j < 3; ++j)
                value[j] -= .5 * diffusion * (state[j] - left[j]);
            return value; });
    }
}

TEST_CASE("Moving DITR reconstructs accepted traces after loading transformed material geometry exactly once")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    int pid = getpid();
    MPI_Bcast(&pid, 1, MPI_INT, 0, mpi.comm);
    const auto dir = std::filesystem::temp_directory_path() / ("cauchy-transformed-" + std::to_string(pid));
    if (!mpi.rank)
        REQUIRE(std::filesystem::create_directory(dir));
    MPI_Barrier(mpi.comm);
    auto input = MovingInput(mpi.size, false, "ditr");
    input["linearCoupling"] = "perDomain";
    input["time"]["ditr"] = {{"variant", "U2R2"}, {"fraction", .55}};
    const auto base = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    const double scale = 1.01, degrees = 3., angle = degrees * std::acos(-1.) / 180;
    for (int id : {1, 2})
    {
        const auto material = T::Geometry(id, base.Domains()[id], mpi);
        const auto file = (dir / ("material-" + std::to_string(id))).string();
        T::G::SerializeMesh(*material.UnstructuredOwner(), file, DNDS::Serializer::SerializerFactory("H5"));
        auto &domain = input["domains"][id]["overrides"];
        domain["mesh"] = {{"file", file + ".dnds.h5"}, {"scale", scale}, {"rotationZDegrees", degrees}};
        const double x = (id == 1 ? -1.65 : 1.65) * scale;
        domain["motion"]["center"] = {x * std::cos(angle), x * std::sin(angle), 0.};
        auto &body = input["treeOverset"]["foreground"][id - 1];
        body["solidPoint"] = domain["motion"]["center"];
        body["motionRadius"] = 2.03;
    }
    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    C::Simulation original(config, mpi.comm);
    REQUIRE(original.Advance(.001).accepted);
    const auto path = (dir / "accepted.h5").string();
    original.WriteCheckpoint(path, true);
    auto resolved = C::Simulation::ResolveRestartConfiguration(config, path, mpi.comm);
    C::Simulation next(resolved, mpi.comm, C::Simulation::RestartGeometryFactory(resolved, path, mpi.comm));
    next.ReadCheckpoint(path);
    CHECK(next.OversetCheckpoint() == original.OversetCheckpoint());
    const auto check = [&]
    {
        const auto expected = PressureOrFlowMoments(original), actual = PressureOrFlowMoments(next);
        for (size_t i = 0; i < actual.size(); ++i)
            CHECK(actual[i] == doctest::Approx(expected[i]).epsilon(5.e-11));
    };
    check();
    REQUIRE(original.Advance(.001).accepted);
    REQUIRE(next.Advance(.001).accepted);
    check();
    MPI_Barrier(mpi.comm);
    if (!mpi.rank)
        std::filesystem::remove_all(dir);
}

TEST_CASE("Moving numerical rejection preserves the accepted addresses and supports a shorter retry")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    auto input = MovingInput(mpi.size, false);
    auto &controls = input["defaults"]["implicit"];
    controls["iterations"] = 1;
    controls["minIterations"] = 1;
    controls["rejectUnconvergedStages"] = true;
    controls["absoluteTolerance"] = 1.e-15;
    controls["relativeTolerance"] = 1.e-13;
    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    C::Simulation trial(config, mpi.comm, T::Geometry);
    const auto original = PressureOrFlowMoments(trial);
    const auto addresses = [](const C::Simulation &sim)
    {
        std::vector<std::array<DNDS::index, 6>> rows;
        for (const auto &a : sim.LocalInterfaceDonors())
            rows.push_back({a.receiver, a.packetRow, a.donor, a.donorOwnedCell, a.donorRank, a.center});
        return rows;
    };
    const auto initial = addresses(trial);
    const auto header = trial.OversetCheckpoint();
    const auto rejected = trial.Advance(.005);
    REQUIRE_FALSE(rejected.accepted);
    CHECK(rejected.reason.find("correction cap") != std::string::npos);
    CHECK(addresses(trial) == initial);
    CHECK(PressureOrFlowMoments(trial) == original);
    CHECK(trial.OversetCheckpoint() == header);
    CHECK(trial.Time() == 0);
    CHECK(trial.Step() == 0);
    C::Simulation fresh(config, mpi.comm, T::Geometry);
    for (auto *sim : {&trial, &fresh})
    {
        std::vector<C::ImplicitSettings> controls;
        for (const auto &domain : config.Domains())
        {
            auto &relaxed = controls.emplace_back(domain.settings.implicit);
            relaxed.iterations = 60;
            relaxed.absoluteTolerance = 1.e-10;
            relaxed.relativeTolerance = 1.e-6;
        }
        sim->ApplyLiveImplicitSettings(controls);
        REQUIRE(sim->Advance(.001).accepted);
        CHECK(sim->GetOversetDiagnostics().epoch == 0);
    }
    const auto got = PressureOrFlowMoments(trial), expected = PressureOrFlowMoments(fresh);
    for (size_t k = 0; k < got.size(); ++k)
        CHECK(got[k] == doctest::Approx(expected[k]).epsilon(2.e-11));
    CHECK(addresses(trial) == addresses(fresh));
    REQUIRE(trial.Advance(.004).accepted);
    CHECK_THROWS((void)trial.Advance(.001, .007));
    CHECK(trial.GetOversetDiagnostics().epoch == 0);
    CHECK(trial.PreparePhysicalInterval() == doctest::Approx(.005));
    CHECK(trial.GetOversetDiagnostics().epoch == 1);
}

TEST_CASE("Moving fitted three-dimensional shell crosses a periodic face-edge balanced tree")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    auto input = ImplicitOverset(mpi.size, false, "gradient");
    input["defaults"]["mesh"]["dimension"] = 3;
    input["defaults"]["implicit"]["iterations"] = 50;
    input["defaults"]["implicit"]["rejectUnconvergedStages"] = true;
    input["defaults"]["implicit"]["absoluteTolerance"] = 1.e-9;
    input["defaults"]["implicit"]["relativeTolerance"] = 1.e-5;
    input["domains"].erase(2);
    input["treeOverset"]["foreground"].erase(1);
    input["treeOverset"]["motionInterval"] = .002;
    auto &fg = input["treeOverset"]["foreground"][0];
    fg["solidPoint"] = {0., 0., 0.};
    fg["motionRadius"] = 3.91;
    fg["displacement"] = .004;
    auto &motion = input["domains"][1]["overrides"]["motion"];
    motion["translationVelocity"] = {.1, 0., .05};
    motion["angularVelocity"] = {.12, -.18, .08};
    C::CartesianMeshSettings root;
    root.origin = {-4., -4., -4.};
    root.side = 8;
    root.baseSize = 1;
    root.height = 7;
    root.maximumLevel = 4;
    root.periodicAxes = {true, true, true};
    root.balance = "faceEdge";
    input["domains"][0]["overrides"]["mesh"] = {{"kind", "cartesian"}, {"dimension", 3}, {"cartesian", root}};
    C::Simulation sim(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::BoxShell);
    REQUIRE(sim.Advance(.002).accepted);
    REQUIRE(sim.Advance(.001).accepted);
    CHECK(sim.GetOversetDiagnostics().epoch == 1);
    CHECK(sim.GetOversetDiagnostics().stageGraphs == 1);
    CHECK(sim.GetOversetDiagnostics().stageRoutes > 0);
    CHECK(sim.GetOversetDiagnostics().closureError < 1.e-12);
}

TEST_CASE("Stationary repeated AMR and migration retain uniform fluid at one physical clock")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    auto input = ImplicitOverset(mpi.size, false, "gradient");
    input["defaults"]["initialPrimitive"] = {1., 0., 0., 0., 1.};
    C::Simulation sim(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::Geometry);
    C::OversetUpdateRequest request;
    auto &size = request.size.emplace();
    size.settings.maximumLevel = 6;
    size.settings.minimumSide = .15625;
    size.settings.balanceRoundLimit = 9;
    size.settings.redistributeRefinement = true;
    std::array<std::array<double, 3>, 2> expected{};
    for (int step = 0; step < 6; ++step)
    {
        size.version = step + 1;
        size.backgroundCap = step % 2 ? .3125 : .15625;
        sim.UpdateTreeOverset(request);
        CHECK(sim.Time() == 0);
        CHECK(sim.Step() == 0);
        CHECK(sim.GetOversetDiagnostics().epoch == uint64_t(step + 1));
        CHECK_FALSE(sim.GetOversetDiagnostics().constantFallback);
        const auto actual = PressureOrFlowMoments(sim);
        if (step < 2)
            expected[step] = actual;
        for (size_t k = 0; k < actual.size(); ++k)
            CHECK(actual[k] == doctest::Approx(expected[step % 2][k]).epsilon(2.e-12));
    }
}
