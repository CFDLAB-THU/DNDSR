#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/IO/RunControl.hpp"
#include "Cauchy/Boundary/BoundaryPointOperator.hpp"
#include "Cauchy/Physics/PointProperties.hpp"
#include "Cauchy/Discretization/ImmersedWall.hpp"
#include "../Geom/BoundaryWallFixture.hpp"
#include <filesystem>
#include <unistd.h>

namespace
{
    namespace C = DNDS::Cauchy;
    using DNDS::Geom::tPoint;
    DNDS::MPIInfo mpi;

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
                        for (int d = 0; d < 4; ++d)
                            values.push_back(read.View()(i, d));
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
    CHECK(resume.GetDomain(0).Dofs().CoupledField().Owned().RowCount() ==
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
                        const double v = state.View()(i, j);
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
                        if (!inside(j)) continue;
                        errors += view.Record(row).body != (x[0] < 0 ? 19 : 6);
                        for (size_t k = coupled ? 0 : j + 1; k < fractions.size(); ++k)
                            if (!inside(k))
                            {
                                expected.push_back(row);
                                break;
                            }
                    }
                    auto actual = stage.rows;
                    std::sort(actual.begin(), actual.end());
                    errors += expected != actual;
                } });
        }
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(errors, mpi.comm) == 0);
        CHECK(flow.Step() == 0);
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
