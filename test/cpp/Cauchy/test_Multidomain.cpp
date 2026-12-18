#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Cauchy/Core/DomainRankGroup.hpp"
#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Implicit/RankLinearSystem.hpp"
#include "Cauchy/Interface/InterfaceCoupling.hpp"
#include "CartesianFixture.hpp"
#include "RotatingVortexFixture.hpp"
#include <cstdlib>
#include <filesystem>
#include <unistd.h>
#include <iostream>

namespace C = DNDS::Cauchy;
namespace R = DNDS::Runtime;
using I = DNDS::index;
static DNDS::MPIInfo mpi;

TEST_CASE("Local domain validation preserves rank order and permits overlap between groups")
{
    const C::DomainRankGroup group{"fluid", {2, 0}};
    CHECK(C::ValidDomainRankGroups({group, {"disk", {0, 1}}}, 3));
    CHECK(C::RankInGroup(group, 2) == 0);
    CHECK(C::RankInGroup(group, 0) == 1);
    CHECK(C::RankInGroup(group, 1) == -1);
    CHECK_FALSE(C::ValidDomainRankGroups({}, 3));
    CHECK_FALSE(C::ValidDomainRankGroups({group, {"fluid", {1}}}, 3));
    CHECK_FALSE(C::ValidDomainRankGroups({{"", {1}}}, 3));
    CHECK_FALSE(C::ValidDomainRankGroups({{"empty", {}}}, 3));
    CHECK_FALSE(C::ValidDomainRankGroups({{"dup", {2, 2}}}, 3));
    CHECK_FALSE(C::ValidDomainRankGroups({{"negative", {-1}}}, 3));
    CHECK_FALSE(C::ValidDomainRankGroups({group}, 2));
}

namespace
{
    C::Json Domains(bool split)
    {
        std::vector<int> a, b;
        for (int rank = mpi.size - 1; rank >= 0; --rank)
        {
            if (!split || rank % 2 == 0)
                a.push_back(rank);
            if (!split || rank % 2 == 1)
                b.push_back(rank);
        }
        if (b.empty())
            b = a;
        return C::Json::array({{{"name", "outer"}, {"ranks", a}}, {{"name", "disk"}, {"ranks", b}}});
    }
    C::Json ACMState(double pressure)
    {
        return {{"type", "primUP"}, {"state", {0., 0., 0., pressure}}};
    }
    C::Json MovingACMInput()
    {
        C::Json input{
            {"domains", Domains(mpi.size > 1)},
            {"time", {{"method", "bdf1"}}},
            {"defaults", {{"equation", {{"system", "incompressibleACM"}, {"eos", "none"}, {"acmPressureMean", 9.}, {"referenceScales", {{"rho0", 1}, {"U0", 1}, {"L0", 1}, {"T0", 300}}}}}, {"initialState", ACMState(-2.)}, {"boundaries", {{"101", {{"kind", "interface"}}}}}, {"numerics", {{"reconstruction", "gradient"}, {"flux", "Roe"}, {"positivity", false}}}, {"implicit", {{"diagonal", "block"}, {"jacobianAction", "assembled"}, {"iterations", 3}, {"rejectUnconvergedStages", false}}}}},
            {"interfaces", C::Json::array({{{"donor", "outer"}, {"receiver", "disk"}, {"donorZone", 101}, {"receiverZone", 101}, {"maxGap", .03}, {"refreshCadence", "nonlinearIteration"}},
                                           {{"donor", "disk"}, {"receiver", "outer"}, {"donorZone", 101}, {"receiverZone", 101}, {"maxGap", .03}, {"refreshCadence", "nonlinearIteration"}}})}};
        input["domains"][0]["overrides"]["boundaries"]["102"] = {{"kind", "pressureOutlet"}, {"state", ACMState(-2.)}};
        input["domains"][1]["overrides"] = {{"initialState", ACMState(-1.99)}, {"equation", {{"acmPressureMean", 7.}}}, {"motion", {{"angularVelocity", {0., 0., .02}}, {"center", {5., 5., 0.}}}}};
        input["defaults"]["implicit"]["linear"] = {{"method", "jacobi"}, {"stopping", "fixedCount"}, {"iterations", 3}};
        input["defaults"]["numerics"]["viscousGradient"] = "polynomial";
        return input;
    }
    std::vector<double> Values(const C::Domain &domain)
    {
        const auto &owned = domain.Dofs().CoupledField().Owned();
        const auto read = owned.GetDevice() == R::Device::Host() ? owned.Read() : owned.To(R::Device::Host()).Read();
        const auto values = read.View<R::UniformTableRows>();
        std::vector<double> result;
        for (I iCell = 0; iCell < values.RowCount(); ++iCell)
            for (I j = 0; j < values.Width(); ++j)
                result.push_back(values(iCell, j));
        return result;
    }
    std::array<double, 2> Integrals(const C::Simulation &simulation)
    {
        std::array<double, 2> value{};
        for (I iDomain = 0; iDomain < 2; ++iDomain)
            if (simulation.Local(iDomain))
            {
                const auto &domain = simulation.GetDomain(iDomain);
                const auto geometry = domain.Discretization().Metrics().AcquireRead();
                const auto metric = geometry.HostView();
                const auto read = domain.Dofs().CoupledField().Owned().Read();
                const auto u = read.View<R::UniformTableRows>();
                for (I iCell = 0; iCell < u.RowCount(); ++iCell)
                {
                    value[0] += metric.GetCellVol(iCell) * u(iCell, 0);
                    value[1] += metric.GetCellVol(iCell) * u(iCell, 4);
                }
            }
        MPI_Allreduce(MPI_IN_PLACE, value.data(), 2, MPI_DOUBLE, MPI_SUM, mpi.comm);
        return value;
    }
    std::string CheckpointPath(const std::string &label)
    {
        int pid = int(getpid());
        MPI_Bcast(&pid, 1, MPI_INT, 0, mpi.comm);
        return (std::filesystem::temp_directory_path() / ("cauchy-multidomain-" + label + std::to_string(pid) + ".h5")).string();
    }
    void RemoveCheckpoint(const std::string &path)
    {
        MPI_Barrier(mpi.comm);
        if (mpi.rank == 0)
        {
            CHECK(std::filesystem::remove(path));
            std::filesystem::remove_all(path + ".parts");
        }
        MPI_Barrier(mpi.comm);
    }
    // Independent fixture-coordinate oracle for a 4x4 torus. Dense global
    // storage is confined to this 160-value test snapshot, never mesh setup.
    std::vector<double> TorusValues(const C::Simulation &simulation)
    {
        std::vector<double> result(2 * 16 * 5, 0);
        for (I iDomain = 0; iDomain < 2; ++iDomain)
            if (simulation.Local(iDomain))
            {
                const auto &domain = simulation.GetDomain(iDomain);
                const auto read = domain.Dofs().CoupledField().Owned().Read();
                for (I iCell = 0; iCell < domain.Discretization().Metrics().NumCell(); ++iCell)
                {
                    const auto point = domain.Discretization().Metrics().GetCellCent(iCell);
                    const I global = I(std::floor(point[0] * .4)) + 4 * I(std::floor(point[1] * .4));
                    for (int j = 0; j < 5; ++j)
                        result[(iDomain * 16 + global) * 5 + j] = read.View()(iCell, j);
                }
            }
        MPI_Allreduce(MPI_IN_PLACE, result.data(), int(result.size()), MPI_DOUBLE, MPI_SUM, mpi.comm);
        return result;
    }
}
TEST_CASE("Multi-domain BDF2 restart reserves every domain and redistributes by persistent IDs")
{
    const auto factory = [](I, const auto &, const auto &domainMPI)
    { return CauchyTest::PeriodicQuads(domainMPI, 4, 10); };
    for (bool split : {false, true})
    {
        if (split && mpi.size == 1)
            continue;
        CAPTURE(split);
        const auto path = CheckpointPath(split ? "split-" : "shared-");
        C::Json input{{"domains", Domains(split)}, {"time", {{"method", "bdf2"}}}, {"defaults", {{"initialPrimitive", {1, .1, .2, .03, 1}}, {"initialProfile", {{"kind", "isentropicVortex"}, {"strength", .2}, {"period", 10}}}, {"numerics", {{"reconstruction", "variational"}, {"limiter", "none"}, {"reconstructionIterations", 4}, {"cfv", {{"maxOrder", 2}}}}}, {"implicit", {{"iterations", 30}, {"absoluteTolerance", 1e-12}}}}}};
        C::Simulation source(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, factory);
        REQUIRE(source.Advance(.001).accepted);
        REQUIRE(source.Advance(.002).accepted);
        const auto saved = TorusValues(source);
        const C::Json outputController{{"schema_version", 1}, {"test_cursor", 7}};
        source.WriteCheckpoint(path, true, outputController);
        REQUIRE(source.Advance(.0015).accepted);
        const auto continuation = TorusValues(source);
        std::array<uint64_t, 2> versions{};
        for (I iDomain = 0; iDomain < 2; ++iDomain)
            if (source.Local(iDomain))
                versions[iDomain] = source.GetDomain(iDomain).Dofs().CoupledField().Owned().Version();
        std::optional<R::Array<double>::ReadLease> held;
        if (source.Placement().DomainRank(1) == 0)
            held.emplace(source.GetDomain(1).Dofs().CoupledField().Owned().Read());
        CHECK_THROWS(source.ReadCheckpoint(path));
        held.reset();
        CHECK(source.Step() == 3);
        CHECK(TorusValues(source) == continuation);
        for (I iDomain = 0; iDomain < 2; ++iDomain)
            if (source.Local(iDomain))
                CHECK(source.GetDomain(iDomain).Dofs().CoupledField().Owned().Version() == versions[iDomain]);
        source.ReadCheckpoint(path);
        CHECK(source.Step() == 2);
        CHECK(source.Time() == .003);
        REQUIRE(source.RestoredOutputController());
        CHECK(*source.RestoredOutputController() == outputController);
        CHECK(TorusValues(source) == saved);
        REQUIRE(source.Advance(.0015).accepted);
        CHECK(TorusValues(source) == continuation);
        // Republishing uses a new child generation. Reverse sharing and use
        // SoA/P3 to exercise actual redistribution and intentional cold VR.
        source.WriteCheckpoint(path, true, outputController);
        input["domains"] = Domains(!split && mpi.size > 1);
        input["defaults"]["execution"]["layout"] = "soa";
        input["defaults"]["numerics"]["cfv"]["maxOrder"] = 3;
        C::Simulation redistributed(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, factory);
        redistributed.ReadCheckpoint(path);
        REQUIRE(redistributed.RestoredOutputController());
        CHECK(*redistributed.RestoredOutputController() == outputController);
        CHECK(redistributed.Step() == source.Step());
        CHECK(redistributed.Time() == source.Time());
        CHECK(TorusValues(redistributed) == continuation);
        REQUIRE(redistributed.Advance(.0005).accepted);
        RemoveCheckpoint(path);
    }
}
TEST_CASE("Directed rank assembly matches frozen flux differences and manual lagged corrections")
{
    using Vector = Eigen::Matrix<double, 5, 1>;
    using Block = Eigen::Matrix<double, 5, 5>;
    const auto factory = [](I d, const auto &, const auto &comm)
    { return CauchyTest::VortexPatch(comm, d == 1, 8, 20); };
    const auto flux = [](const Vector &u, const C::Vector3 &n) -> Vector
    {
        const Eigen::Vector3d normal(n[0], n[1], n[2]);
        const double speed = u.segment<3>(1).dot(normal) / u[0];
        const double p = .4 * (u[4] - .5 * u.segment<3>(1).squaredNorm() / u[0]);
        Vector f = speed * u;
        f.segment<3>(1) += p * normal;
        f[4] += p * speed;
        return f;
    };
    for (const bool remote : {false, true})
    {
        if (remote && mpi.size < 2)
            continue;
        auto input = MovingACMInput();
        input["linearCoupling"] = "rankLocal";
        input["interfaces"].erase(1);
        input["domains"] = Domains(false);
        input["domains"][0]["ranks"] = {0};
        input["domains"][1]["ranks"] = {int(remote)};
        input["domains"][0]["overrides"]["boundaries"]["101"] = {{"kind", "slipWall"}};
        auto &defaults = input["defaults"];
        defaults.erase("equation");
        defaults.erase("initialState");
        defaults["initialPrimitive"] = {1., .1, .2, .03, 1.};
        defaults["numerics"] = {{"reconstruction", "variational"}, {"flux", "rusanov"}, {"positivity", false}, {"cfv", {{"maxOrder", 2}, {"intOrder", 3}}}};
        defaults["implicit"]["requireConvergedReconstruction"] = false;
        const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
        C::Simulation simulation(config, mpi.comm, factory);
        // All quadrature points choose one donor. This exercises repeated
        // contributions, one-way graph structure, and empty control ranks.
        std::vector<C::InterfaceDonorRow> edges;
        std::vector<double> diagonal;
        std::vector<Block> edgeBlock;
        const Vector mean(1., .1, .2, .03, 2.5 + .5 * (.01 + .04 + .0009));
        constexpr double scale = .37, convection = 2., diffusion = .125;
        if (simulation.Local(1))
        {
            const auto &fv = simulation.GetDomain(1).Discretization();
            diagonal.assign(fv.Metrics().NumCell(), 2.);
            edgeBlock.assign(diagonal.size(), Block::Zero());
            const auto points = fv.BoundaryPoints();
            const auto geometry = fv.Metrics().AcquireRead();
            const auto metric = geometry.HostView();
            for (I q = 0; q < I(points.size()); ++q)
            {
                const auto &p = points[q];
                if (!p.interface)
                    continue;
                edges.push_back({1, q, 0, 0, 0, false});
                const double factor = .5 * scale * metric.GetFaceWeight(metric.FaceQuadratureBegin(p.face) + p.quadrature);
                diagonal[p.cell] += factor * (convection + diffusion);
                for (int j = 0; j < 5; ++j)
                {
                    Vector du = Vector::Zero();
                    du[j] = 1.e-5;
                    edgeBlock[p.cell].col(j) += factor * (flux(mean + du, p.normal) - flux(mean - du, p.normal) - 2 * (convection + diffusion) * du) / (2 * du[j]);
                }
            }
            CHECK(edges.size() > size_t(std::count_if(diagonal.begin(), diagonal.end(), [](double d)
                                                      { return d > 2.; })));
        }
        for (const std::string method : {"sgs", "ilu", "jacobi"})
        {
            CAPTURE(method);
            CAPTURE(remote);
            auto &linear = defaults["implicit"]["linear"];
            linear["method"] = method;
            linear["iterations"] = 1;
            const auto controls = C::SimulationConfig::ResolveCollective(input, mpi.comm);
            C::RankLinearSystem system(controls, simulation.Placement(), edges);
            std::array<C::AuxiliaryValues, 2> auxiliary;
            std::vector<C::DomainLinearRows> rows;
            C::LinearProblemContext *matrix = nullptr;
            const auto first = simulation.Local(0) ? simulation.GetDomain(0).Discretization().Metrics().NumCell() : 0;
            int iterations = 1;
            for (I d : simulation.Placement().LocalDomains())
            {
                const auto &domain = simulation.GetDomain(d);
                const auto &fv = domain.Discretization();
                const auto count = fv.Metrics().NumCell();
                auto &radius = auxiliary[d].faceSpectralRadius.emplace(R::RowLayout::Dense(fv.AuxiliaryFaces().size(), 2));
                {
                    auto write = radius.Write();
                    for (I i = 0; i < radius.RowCount(); ++i)
                    {
                        write.View()(i, 0) = convection;
                        write.View()(i, 1) = diffusion;
                    }
                }
                rows.push_back({fv, domain.Dofs(), domain.Dofs(), auxiliary[d], controls.Domains()[d].settings.implicit, scale,
                                [&, count](C::LinearProblemContext &target, C::JacobianAssemblyMap map)
                                {
                                    matrix = &target;
                                    auto diag = target.Diagonal().Write();
                                    auto off = target.OffDiagonal().Write();
                                    for (I i = 0; i < count; ++i)
                                    {
                                        const auto row = map.Row(i);
                                        for (int j = 0; j < 25; ++j)
                                            diag.View()(row, j) = j % 6 == 0 ? 2. : 0.;
                                        for (I b = 0; b < off.View().BlockNumber(row); ++b)
                                            off.View()(row, b).setZero();
                                    }
                                },
                                [&, d, count](const C::EquationDofs &x, const auto &report)
                                {
                                    CHECK(report.iterations == iterations);
                                    const auto read = x.CoupledField().Owned().Read();
                                    double error = 0;
                                    for (I i = 0; i < count; ++i)
                                    {
                                        Vector expected = mean;
                                        if (d && (iterations > 1 || (!remote && method != "jacobi")))
                                            expected -= edgeBlock[i] * (.5 * mean);
                                        expected /= d ? diagonal[i] : 2.;
                                        for (int j = 0; j < 5; ++j)
                                            error = std::max(error, std::abs(read.View()(i, j) - expected[j]));
                                    }
                                    CHECK(error < 1.e-9);
                                }});
            }
            system.Correct(rows);
            if (matrix)
            {
                const auto columns = matrix->Columns();
                for (I i = 0; i < first; ++i)
                    CHECK(std::all_of(columns[i].begin(), columns[i].end(), [&](I j)
                                      { return j < first; }));
                const auto off = matrix->OffDiagonal().Read();
                for (I i = 0; i < I(diagonal.size()); ++i)
                    if (diagonal[i] > 2.)
                    {
                        const auto &cols = columns[first + i];
                        const auto col = remote ? I(columns.size()) : 0;
                        const auto it = std::find(cols.begin(), cols.end(), col);
                        REQUIRE(it != cols.end());
                        CHECK((off.View()(first + i, it - cols.begin()) - edgeBlock[i]).norm() < 1.e-9);
                    }
            }
            iterations = 2;
            auto changed = controls.Domains()[0].settings.implicit.linear;
            changed.iterations = iterations;
            system.UpdateTolerances(changed);
            system.Correct(rows);
        }
        // The real stage path must also use the quadrature receiver routes.
        REQUIRE(simulation.Advance(.0001).accepted);
    }
}
TEST_CASE("ACM defaults select relative pressure, velocity and continuity and allow capped solves")
{
    auto input = MovingACMInput();
    auto &settings = input["defaults"]["implicit"];
    settings.erase("rejectUnconvergedStages");
    const auto resolve = [&]()
    { return C::SimulationConfig::ResolveCollective(input, mpi.comm).Domains().front().settings.implicit; };
    const auto defaults = resolve();
    CHECK(defaults.residualComponents == std::vector<std::string>{"u", "v", "w", "p"});
    CHECK(defaults.absoluteTolerance == 0);
    CHECK(defaults.algebraicRateTolerance == 0);
    CHECK(defaults.algebraicRateRelativeTolerance == .1);
    CHECK_FALSE(defaults.rejectUnconvergedStages);
    settings["convergenceConditions"] = C::Json::array({{{"components", {"u", "v", "w"}}, {"relativeTolerance", .0025}},
                                                        {{"combine", "and"}, {"components", {"p"}}, {"relativeTolerance", .05}}});
    const auto separate = resolve();
    REQUIRE(separate.convergenceConditions.size() == 2);
    CHECK(separate.convergenceConditions[0].relativeTolerance == .0025);
    CHECK(separate.convergenceConditions[1].relativeTolerance == .05);
    CHECK_FALSE(separate.convergenceConditions[1].absoluteTolerance);
    settings["absoluteTolerance"] = .001;
    settings["algebraicRateTolerance"] = .002;
    settings["rejectUnconvergedStages"] = true;
    const auto legacy = resolve();
    CHECK(legacy.rejectUnconvergedStages);
    CHECK(legacy.absoluteTolerance == .001);
    CHECK(legacy.algebraicRateTolerance == .002);
    CHECK(legacy.algebraicRateRelativeTolerance == 0);
    settings["algebraicRateRelativeTolerance"] = 1;
    CHECK_THROWS(resolve());
    settings["algebraicRateRelativeTolerance"] = 0;
    settings["algebraicRateTolerance"] = 0;
    CHECK_THROWS(resolve());
}

TEST_CASE("Automatic linear coupling preserves explicit choices and requires a compatible interface")
{
    auto input = MovingACMInput();
    input["domains"][1]["overrides"].erase("motion");
    for (auto method : {"bdf1", "ditr"})
    {
        CAPTURE(method);
        input["time"]["method"] = method;
        const auto resolve = [](const auto &c)
        { return C::SimulationConfig::ResolveCollective(c, mpi.comm); };
        CHECK(resolve(input).RankLocalLinear());
        auto separate = input;
        separate["linearCoupling"] = "perDomain";
        CHECK_FALSE(resolve(separate).RankLocalLinear());
        auto frozen = input;
        for (auto &edge : frozen["interfaces"])
            edge["refreshCadence"] = "stageFrozen";
        CHECK_FALSE(resolve(frozen).RankLocalLinear());
        frozen["linearCoupling"] = "rankLocal";
        CHECK_THROWS(resolve(frozen));
        auto incompatible = input;
        incompatible["domains"][0]["overrides"]["implicit"]["linear"]["iterations"] = 1;
        CHECK_FALSE(resolve(incompatible).RankLocalLinear());
        incompatible["linearCoupling"] = "rankLocal";
        CHECK_THROWS(resolve(incompatible));
    }
}

TEST_CASE("DITR couples directed surface rows on colocated and disjoint ranks")
{
    const auto factory = [](I d, const auto &, const auto &comm)
    { return CauchyTest::VortexPatch(comm, d == 1, 8, 20, CauchyTest::VortexPointDistribution::JitteredGrid, false); };
    for (bool split : {false, true})
    {
        if (split && mpi.size == 1)
            continue;
        auto input = MovingACMInput();
        input["domains"][1]["overrides"].erase("motion");
        input["time"]["method"] = "ditr";
        input["defaults"]["implicit"]["algebraicRateTolerance"] = 1.;
        input["defaults"]["implicit"]["minIterations"] = 3;
        for (I i = 0; i < 2; ++i)
            input["domains"][i]["ranks"] = Domains(split)[i]["ranks"];
        for (auto method : {"ilu", "sgs", "jacobi"})
        {
            CAPTURE(method);
            CAPTURE(split);
            input["defaults"]["implicit"]["linear"]["method"] = method;
            auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
            REQUIRE(config.RankLocalLinear());
            C::Simulation simulation(config, mpi.comm, factory);
            REQUIRE(simulation.Advance(.0001).accepted);
            const auto work = simulation.RankLinearWork();
            CHECK(work.solves == 6);
            CHECK(work.iterations == 18);
            CHECK(work.meanBytes == work.solves * work.haloRows * 4 * sizeof(double));
            if (split)
                CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(work.meanBytes, mpi.comm) > 0);
        }
    }
}

TEST_CASE("Rank-local correction uses static interface rows on shared and disjoint groups")
{
    const auto factory = [](I domain, const auto &, const auto &comm)
    {
        return CauchyTest::VortexPatch(comm, domain == 1, 8, 20,
                                       CauchyTest::VortexPointDistribution::JitteredGrid, false);
    };
    auto input = MovingACMInput();
    input["linearCoupling"] = "rankLocal";
    CHECK_THROWS(C::SimulationConfig::ResolveCollective(input, mpi.comm));
    input["domains"][1]["overrides"].erase("motion");
    input["defaults"]["execution"]["device"] = "cuda";
    CHECK_THROWS(C::SimulationConfig::ResolveCollective(input, mpi.comm));
    input["defaults"]["execution"]["device"] = "cpu";
    input["domains"][0]["overrides"]["implicit"]["linear"]["iterations"] = 1;
    CHECK_THROWS(C::SimulationConfig::ResolveCollective(input, mpi.comm));
    input["domains"][0]["overrides"].erase("implicit");
    for (const bool split : {false, true})
    {
        if (split && mpi.size == 1)
            continue;
        CAPTURE(split);
        const auto domains = Domains(split);
        for (I d = 0; d < 2; ++d)
            input["domains"][d]["ranks"] = domains[d]["ranks"];
        for (const auto method : {"ilu", "sgs", "jacobi"})
        {
            CAPTURE(method);
            input["defaults"]["implicit"]["linear"]["method"] = method;
            C::Simulation simulation(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, factory);
            REQUIRE(simulation.Advance(.001).accepted);
            REQUIRE(simulation.Advance(.001).accepted);
            CHECK(simulation.GetInterfaceDiagnostics().mapBuilds == 2);
            for (I d = 0; d < 2; ++d)
                if (simulation.Local(d))
                {
                    const auto &domain = simulation.GetDomain(d);
                    const auto u = Values(domain);
                    double speed = 0;
                    for (size_t i = 0; i < u.size(); i += 4)
                        speed = std::max(speed, std::hypot(u[i], u[i + 1]));
                    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Max>(speed, domain.Communicator()) > 1e-8);
                }
        }
    }
}
TEST_CASE("Moving ACM disk follows the pressure datum of the connected outer domain through restart")
{
    const auto factory = [](I iDomain, const auto &, const auto &domainMPI)
    {
        return CauchyTest::VortexPatch(domainMPI, iDomain == 1, 8, 20,
                                       CauchyTest::VortexPointDistribution::JitteredGrid, false);
    };
    auto input = MovingACMInput();
    bool expectMultigrid = false;
    SUBCASE("DITR resumes from reconstructed direct P1 traces at the accepted pose")
    {
        input["time"]["method"] = "ditr";
        input["defaults"]["implicit"]["algebraicRateTolerance"] = 1.;
    }
    if (mpi.size == 1)
    {
        SUBCASE("direct P1 with nonlinear packet refresh")
        {
            input["defaults"]["implicit"]["multigrid"]["levels"] = 0;
        }
        const auto modalWithCoarseLevel = [&]
        {
            expectMultigrid = true;
            auto &numerics = input["defaults"]["numerics"];
            numerics["reconstruction"] = "variational";
            numerics["cfv"] = {{"maxOrder", 2}, {"intOrder", 3}, {"SORInstead", false}};
            numerics["reconstructionIterations"] = 1;
            numerics["reconstructionTolerance"] = 0;
            auto &implicit = input["defaults"]["implicit"];
            implicit["requireConvergedReconstruction"] = false;
            implicit["multigrid"] = {{"levels", 1}, {"coarseSmooth", 1}};
            for (auto &connection : input["interfaces"])
                connection["refreshCadence"] = "stageFrozen";
        };
        const auto wallFreeRANS = [&](bool sst)
        {
            // No solid wall exists in either domain. A jump in the transported
            // turbulence scalars distinguishes a real receiver from a copied mean.
            auto &defaults = input["defaults"];
            defaults["equation"]["transport"] = "Newtonian";
            defaults["equation"]["viscosity"] = .001;
            defaults["equation"]["rans"] = {{"model", sst ? "KOmegaSST" : "SA"}, {"viscosityReference", .001}};
            defaults["numerics"]["faceFallback"] = false;
            const auto field = [&](double p, bool disk)
            {
                auto value = ACMState(p);
                auto &components = value["state"];
                components[0] = .15;
                components.push_back(disk ? .04 : .03);
                if (sst)
                    components.push_back(disk ? 2.5 : 2.);
                return value;
            };
            defaults["initialState"] = defaults["referenceState"] = field(-2., false);
            input["domains"][0]["overrides"]["boundaries"]["102"]["state"] = field(-2., false);
            input["domains"][1]["overrides"]["initialState"] = field(-1.99, true);
        };
        SUBCASE("modal P2 with one coarse level and frozen stage packets") { modalWithCoarseLevel(); }
        SUBCASE("SA modal with one coarse level on a wall-free moving patch")
        {
            wallFreeRANS(false);
            modalWithCoarseLevel();
        }
        SUBCASE("SST direct P1 with nonlinear packets on a wall-free moving patch") { wallFreeRANS(true); }
        input["defaults"]["execution"]["device"] = "cuda";
        CHECK_THROWS(C::SimulationConfig::ResolveCollective(input, mpi.comm));
        input["defaults"]["execution"]["device"] = "cpu";
    }
    else
    {
        SUBCASE("Distributed BDF direct P1 restart") {}
    }
    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    C::Simulation simulation(config, mpi.comm, factory);
    for (I d = 0; d < 2; ++d)
        if (simulation.Local(d))
        {
            const auto &domain = simulation.GetDomain(d);
            CHECK(domain.Discretization().HasPressureBoundary() == (d == 0));
            CHECK_FALSE(domain.CaptureStateSnapshot(false).PressureGauge().has_value());
        }
    constexpr double dt = .001;
    REQUIRE(simulation.Advance(dt).accepted);
    CHECK(simulation.GetInterfaceDiagnostics().queryPoints > 0);
    auto path = CheckpointPath("acm-outlet-");
    simulation.WriteCheckpoint(path, true);
    C::Simulation resumed(config, mpi.comm, factory);
    resumed.ReadCheckpoint(path);
    REQUIRE(simulation.Advance(dt).accepted);
    REQUIRE(resumed.Advance(dt).accepted);
    for (I d = 0; d < 2; ++d)
        if (simulation.Local(d))
        {
            const auto actual = Values(resumed.GetDomain(d)), expected = Values(simulation.GetDomain(d));
            REQUIRE(actual.size() == expected.size());
            for (size_t i = 0; i < actual.size(); ++i)
                CHECK(actual[i] == doctest::Approx(expected[i]).epsilon(1e-11).scale(1));
            if (d == 1)
            {
                double speed = 0;
                const auto width = resumed.GetDomain(d).Dofs().ComponentNumber();
                for (size_t i = 0; i < actual.size(); i += width)
                {
                    speed = std::max(speed, std::hypot(actual[i], actual[i + 1]));
                    CHECK(std::abs(actual[i + 3] + 2.) < .1);
                }
                CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Max>(speed, resumed.GetDomain(d).Communicator()) > 1e-8);
            }
        }
    if (mpi.size == 1)
    {
        if (expectMultigrid)
            for (I d = 0; d < 2; ++d)
            {
                const auto &stages = simulation.GetDomain(d).LastImplicitStages();
                REQUIRE_FALSE(stages.empty());
                CHECK(stages.back().multigridCycles > 0);
            }
        // Perturb only the outer donor. The disk initial state, physical data
        // and topology are identical, so a response there requires an interface.
        const auto width = input["defaults"]["initialState"]["state"].size();
        if (width > 4)
        {
            input["defaults"]["execution"]["device"] = "cpu";
            auto outer = input["defaults"]["initialState"];
            for (size_t j = 4; j < width; ++j)
                outer["state"][j] = 2 * outer["state"][j].get<double>();
            input["domains"][0]["overrides"]["initialState"] = std::move(outer);
            C::Simulation changed(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, factory);
            REQUIRE(changed.Advance(dt).accepted);
            REQUIRE(changed.Advance(dt).accepted);
            if (changed.Local(1))
            {
                const auto a = Values(simulation.GetDomain(1)), b = Values(changed.GetDomain(1));
                REQUIRE(a.size() == b.size());
                for (size_t j = 4; j < width; ++j)
                {
                    double difference = 0;
                    for (size_t i = j; i < a.size(); i += width)
                        difference = std::max(difference, std::abs(a[i] - b[i]));
                    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Max>(difference, changed.GetDomain(1).Communicator()) > 1e-8);
                }
            }
        }
    }
    RemoveCheckpoint(path);
}

TEST_CASE("Moving ACM disk shares one pressure shift across a closed interface")
{
    const auto factory = [](I domain, const auto &, const auto &comm)
    {
        return CauchyTest::VortexPatch(comm, domain == 1, 8, 20,
                                       CauchyTest::VortexPointDistribution::JitteredGrid, false);
    };
    auto input = MovingACMInput();
    input["domains"][0]["overrides"]["boundaries"]["102"] = {{"kind", "slipWall"}};
    input["defaults"]["execution"]["device"] = "cuda";
    CHECK_THROWS(C::SimulationConfig::ResolveCollective(input, mpi.comm));
    input["defaults"]["execution"]["device"] = "cpu";
    SUBCASE("BDF with refreshed packets") {}
    SUBCASE("DITR with stage-frozen packets")
    {
        input["time"]["method"] = "ditr";
        input["defaults"]["implicit"]["algebraicRateTolerance"] = 1.;
        for (auto &edge : input["interfaces"])
            edge["refreshCadence"] = "stageFrozen";
    }
    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    C::Simulation original(config, mpi.comm, factory);
    input["defaults"]["equation"]["acmPressureMean"] = 3.;
    C::Simulation shifted(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, factory);
    const auto compare = [&](const C::Simulation &a, const C::Simulation &b, double difference)
    {
        for (I d = 0; d < 2; ++d)
            if (a.Local(d))
            {
                const auto av = Values(a.GetDomain(d)), bv = Values(b.GetDomain(d));
                REQUIRE(av.size() == bv.size());
                double maxError = 0;
                for (size_t i = 0; i < av.size(); ++i)
                {
                    const double error = (av[i] - bv[i]) - (i % 4 == 3 ? difference : 0.);
                    maxError = std::isfinite(error) ? std::max(maxError, std::abs(error)) : std::numeric_limits<double>::infinity();
                }
                CHECK(maxError < 1e-10);
            }
    };
    compare(original, shifted, 6.);
    if (original.Local(1))
    {
        CHECK_FALSE(original.GetDomain(1).CaptureStateSnapshot(false).PressureGauge());
        CHECK(Values(original.GetDomain(1)).at(3) == doctest::Approx(9.01));
    }
    constexpr double dt = .001;
    REQUIRE(original.Advance(dt).accepted);
    REQUIRE(shifted.Advance(dt).accepted);
    compare(original, shifted, 6.);
    if (original.Local(0))
    {
        const auto &domain = original.GetDomain(0);
        const auto u = Values(domain);
        const auto &geometry = domain.Discretization().Metrics();
        const auto &cells = geometry.CellVolumes();
        const auto host = cells.GetDevice() == R::Device::Host() ? cells : cells.To(R::Device::Host());
        const auto read = host.Read();
        const auto rows = read.View<R::FixedRows<1>>();
        double pv = 0, volume = 0;
        for (I c = 0; c < geometry.NumCell(); ++c)
        {
            pv += rows(c, 0) * u[c * 4 + 3];
            volume += rows(c, 0);
        }
        using namespace DNDS::MPI;
        const double integral = AllreduceValue<Reduction::Sum>(pv, domain.Communicator());
        const double measure = AllreduceValue<Reduction::Sum>(volume, domain.Communicator());
        CHECK(integral / measure == doctest::Approx(9.).epsilon(1e-13));
    }
    const auto path = CheckpointPath("acm-closed-");
    original.WriteCheckpoint(path, true);
    shifted.ReadCheckpoint(path, C::CheckpointLoadMode::MeansOnly);
    compare(original, shifted, 6.);
    C::Simulation resumed(config, mpi.comm, factory);
    resumed.ReadCheckpoint(path);
    REQUIRE(original.Advance(dt).accepted);
    REQUIRE(resumed.Advance(dt).accepted);
    compare(original, resumed, 0.);
    RemoveCheckpoint(path);
}

TEST_CASE("Coordinated domains retain single-domain time equations and atomic publication")
{
    for (const std::string method : {"ssprk3", "bdf2", "esdirk4", "ditr"})
    {
        CAPTURE(method);
        C::Json input{{"domains", Domains(mpi.size > 1)}, {"time", {{"method", method}}}, {"defaults", {{"numerics", {{"reconstruction", "constant"}, {"flux", "rusanov"}}}, {"initialPrimitive", {1, .1, .2, .03, 1}}, {"initialProfile", {{"kind", "isentropicVortex"}, {"strength", .2}, {"period", 10}}}, {"implicit", {{"iterations", 30}, {"absoluteTolerance", 1e-12}}}}}};
        const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
        const auto factory = [](I, const auto &, const auto &domainMPI)
        { return CauchyTest::PeriodicQuads(domainMPI, 4, 10); };
        C::Simulation simulation(config, mpi.comm, factory);
        std::vector<std::unique_ptr<C::Domain>> reference(2);
        for (I iDomain = 0; iDomain < 2; ++iDomain)
            if (simulation.Local(iDomain))
            {
                const auto &domain = config.Domains()[iDomain];
                reference[iDomain] = std::make_unique<C::Domain>(domain.placement.name,
                                                                 factory(iDomain, domain, DNDS::MPIInfo(simulation.Placement().Context(iDomain)->Communicator())), domain.settings, config.Time());
            }
        for (int step = 0; step < 2; ++step)
        {
            REQUIRE(simulation.Advance(.001).accepted);
            for (I iDomain = 0; iDomain < 2; ++iDomain)
                if (reference[iDomain])
                {
                    REQUIRE(reference[iDomain]->Advance(.001).accepted);
                    CHECK(Values(simulation.GetDomain(iDomain)) == Values(*reference[iDomain]));
                    CHECK(simulation.GetDomain(iDomain).Time() == simulation.Time());
                }
        }
        // Only one rank in the second domain retains a reader. Every domain's
        // accepted field and BDF history must remain at the previous step.
        std::vector<std::vector<double>> before(2);
        for (I iDomain = 0; iDomain < 2; ++iDomain)
            if (simulation.Local(iDomain))
                before[iDomain] = Values(simulation.GetDomain(iDomain));
        std::optional<R::Array<double>::ReadLease> held;
        if (simulation.Placement().DomainRank(1) == 0)
            held.emplace(simulation.GetDomain(1).Dofs().CoupledField().Owned().Read());
        CHECK_THROWS(simulation.Advance(.001));
        CHECK(simulation.Step() == 2);
        CHECK(simulation.Time() == .002);
        held.reset();
        for (I iDomain = 0; iDomain < 2; ++iDomain)
            if (simulation.Local(iDomain))
                CHECK(Values(simulation.GetDomain(iDomain)) == before[iDomain]);
        REQUIRE(simulation.Advance(.001).accepted);
        for (I iDomain = 0; iDomain < 2; ++iDomain)
            if (reference[iDomain])
            {
                REQUIRE(reference[iDomain]->Advance(.001).accepted);
                CHECK(Values(simulation.GetDomain(iDomain)) == Values(*reference[iDomain]));
            }
    }
}
TEST_CASE("P3 flow5 crosses a posed disk interface with dense and sparse distributed matching")
{
    for (bool split : {false, true})
    {
        if (split && mpi.size == 1)
            continue;
        for (double omega : {0., .02})
        {
            CAPTURE(split);
            CAPTURE(omega);
            C::Json input{{"domains", Domains(split)}, {"time", {{"method", !split && omega == 0 ? "esdirk2" : "ssprk3"}}}, {"defaults", {{"initialPrimitive", {1, .1, .2, .03, 1}}, {"initialProfile", {{"kind", "isentropicVortex"}, {"strength", .5}, {"period", 10}}}, {"boundaries", {{"101", {{"kind", "interface"}}}}}, {"numerics", {{"reconstruction", "variational"}, {"flux", "rusanov"}, {"limiter", "none"}, {"positivity", false}, {"reconstructionIterations", 12}, {"cfv", {{"maxOrder", 3}, {"intOrder", 5}, {"jacobiRelax", .8}, {"boundaryDerivativeWeights", {1, 0, 0, 0}}}}}}}}, {"interfaces", C::Json::array({{{"donor", "outer"}, {"receiver", "disk"}, {"donorZone", 101}, {"receiverZone", 101}, {"maxGap", .02}}, {{"donor", "disk"}, {"receiver", "outer"}, {"donorZone", 101}, {"receiverZone", 101}, {"maxGap", .02}}})}};
            input["domains"][1]["overrides"] = {{"motion", {{"angularVelocity", {0, 0, omega}}, {"center", {5, 5, 0}}}}};
            // This branch requests an exact accepted checkpoint after an
            // intentionally rejected trial. Preserve its warm coefficients.
            if (!split && omega != 0)
                input["time"]["exactReconstructionRollback"] = true;
            const auto factory = [](I iDomain, const auto &, const auto &domainMPI)
            { return CauchyTest::VortexPatch(domainMPI, iDomain == 1, 12, 32); };
            const auto sparseConfig = C::SimulationConfig::ResolveCollective(input, mpi.comm);
            C::Simulation sparse(sparseConfig, mpi.comm, factory);
            const auto initial = Integrals(sparse);
            for (int step = 0; step < 3; ++step)
                REQUIRE(sparse.Advance(.001).accepted);
            const auto final = Integrals(sparse);
            const auto diagnostics = sparse.GetInterfaceDiagnostics();
            CHECK(diagnostics.queryPoints > 0);
            CHECK(diagnostics.maximumGap <= .02);
            CHECK(diagnostics.mapBuilds == (omega == 0 ? 2 : 20));
            double error = 0;
            for (I iDomain = 0; iDomain < 2; ++iDomain)
                if (sparse.Local(iDomain))
                {
                    const auto &domain = sparse.GetDomain(iDomain);
                    const auto &settings = sparseConfig.Domains()[iDomain].settings;
                    error = std::max(error, domain.Discretization().Error(domain.Dofs(), settings.initialProfile, settings.initialPrimitive, sparse.Time())[2][0]);
                    CHECK(domain.Discretization().Admissible(domain.Dofs()));
                }
            MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, mpi.comm);
            if (mpi.rank == 0)
                std::cout << "IV interfaces split=" << split << " omega=" << omega << " rho_Linf=" << error << " mass_drift=" << final[0] - initial[0] << " energy_drift=" << final[1] - initial[1] << '\n';
            CHECK(error > 1e-10);
            CHECK(error < 2e-3);
            CHECK(std::abs(final[0] - initial[0]) < 2e-3);
            CHECK(std::abs(final[1] - initial[1]) < 5e-3);
            // Same physical meshes and poses, independent dense routing. Every
            // resulting field component must agree, not merely the match count.
            for (auto &connection : input["interfaces"])
                connection["routing"] = "allGatherBoundary";
            C::Simulation dense(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, factory);
            for (int step = 0; step < 3; ++step)
                REQUIRE(dense.Advance(.001).accepted);
            for (I iDomain = 0; iDomain < 2; ++iDomain)
                if (sparse.Local(iDomain))
                    CHECK(Values(sparse.GetDomain(iDomain)) == Values(dense.GetDomain(iDomain)));
            if (!split && omega != 0)
            {
                const auto old = Values(sparse.GetDomain(0));
                std::optional<R::Array<double>::ReadLease> held;
                if (mpi.rank == 0)
                    held.emplace(sparse.GetDomain(1).Dofs().CoupledField().Owned().Read());
                CHECK_THROWS(sparse.Advance(.001));
                held.reset();
                CHECK(sparse.Step() == 3);
                CHECK(Values(sparse.GetDomain(0)) == old);
                CHECK(sparse.GetDomain(0).StableStep(.2) > 0);
                CHECK_NOTHROW(sparse.GetDomain(0).Diagnostics(sparseConfig.Domains()[0].settings, {}));
                const auto path = CheckpointPath("rotating-");
                sparse.WriteCheckpoint(path, true);
                {
                    std::optional<R::Array<double>::ReadLease> heldRestart;
                    if (mpi.rank == 0)
                        heldRestart.emplace(sparse.GetDomain(1).Dofs().CoupledField().Owned().Read());
                    CHECK_THROWS(sparse.ReadCheckpoint(path));
                }
                // Failed publication must also restore accepted interface
                // packets; diagnostics/CFL must not consume trial-time traces.
                CHECK(sparse.Step() == 3);
                CHECK(sparse.GetDomain(0).StableStep(.2) > 0);
                REQUIRE(sparse.Advance(.001).accepted);
                const std::array<std::vector<double>, 2> continuation{Values(sparse.GetDomain(0)), Values(sparse.GetDomain(1))};
                sparse.ReadCheckpoint(path);
                CHECK(sparse.Step() == 3);
                CHECK(sparse.GetDomain(0).StableStep(.2) > 0);
                REQUIRE(sparse.Advance(.001).accepted);
                for (I iDomain = 0; iDomain < 2; ++iDomain)
                    CHECK(Values(sparse.GetDomain(iDomain)) == continuation[iDomain]);
                RemoveCheckpoint(path);
            }
        }
    }
}
TEST_CASE("P0 and physical-gradient P1 publish complete multidomain traces without modal storage")
{
    for (const std::string reconstruction : {"constant", "gradient"})
        for (const bool split : {false, true})
        {
            if (split && mpi.size == 1)
                continue;
            CAPTURE(reconstruction);
            CAPTURE(split);
            C::Json input{
                {"domains", Domains(split)},
                {"time", {{"method", "ssprk3"}}},
                {"defaults",
                 {{"initialPrimitive", {1, .1, .2, .03, 1}},
                  {"initialProfile",
                   {{"kind", "isentropicVortex"}, {"strength", .2}, {"period", 10}}},
                  {"boundaries", {{"101", {{"kind", "interface"}}}}},
                  {"numerics",
                   {{"reconstruction", reconstruction},
                    {"flux", "rusanov"},
                    {"limiter", reconstruction == "gradient" ? "Barth" : "none"},
                    {"positivity", false}}}}},
                {"interfaces",
                 C::Json::array(
                     {{{"donor", "outer"},
                       {"receiver", "disk"},
                       {"donorZone", 101},
                       {"receiverZone", 101},
                       {"maxGap", .03}},
                      {{"donor", "disk"},
                       {"receiver", "outer"},
                       {"donorZone", 101},
                       {"receiverZone", 101},
                       {"maxGap", .03}}})}};
            input["domains"][1]["overrides"] = {
                {"motion",
                 {{"angularVelocity", {0, 0, .02}}, {"center", {5, 5, 0}}}}};
            const auto factory = [](I iDomain, const auto &, const auto &domainMPI)
            { return CauchyTest::VortexPatch(domainMPI, iDomain == 1, 8, 20); };
            C::Simulation simulation(
                C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm,
                factory);
            I interfaceCenters = 0;
            for (I iDomain = 0; iDomain < 2; ++iDomain)
                if (simulation.Local(iDomain))
                {
                    const auto &fv = simulation.GetDomain(iDomain).Discretization();
                    const auto packet = fv.BuildBoundaryInputs();
                    // Direct FV requests centers only. Matching must not also
                    // send the same location as a one-point quadrature role.
                    CHECK(fv.ReadBoundaryPoints().View().RowCount() == 0);
                    CHECK(packet.QuadratureValues().Space().OwnedRows() == 0);
                    const auto faces = fv.ReadBoundaryFaces();
                    CHECK(packet.FaceCenterValues().Space().OwnedRows() == size_t(faces.View().RowCount()));
                    for (I iFace = 0; iFace < faces.View().RowCount(); ++iFace)
                        interfaceCenters += faces.View()(iFace, 0).interface;
                }
            interfaceCenters = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(interfaceCenters, mpi.comm);
            REQUIRE(simulation.Advance(.001).accepted);
            const auto diagnostics = simulation.GetInterfaceDiagnostics();
            CHECK(diagnostics.queryPoints == interfaceCenters);
            CHECK(interfaceCenters > 0);
            CHECK(diagnostics.maximumGap <= .03);
            for (I iDomain = 0; iDomain < 2; ++iDomain)
                if (simulation.Local(iDomain))
                    CHECK(simulation.GetDomain(iDomain)
                              .Discretization()
                              .Admissible(simulation.GetDomain(iDomain).Dofs()));
        }
}
TEST_CASE("DITR freezes distinct rotating midpoint and endpoint interface packets")
{
    for (const bool split : {false, true})
    {
        if (split && mpi.size == 1)
            continue;
        CAPTURE(split);
        C::Json input{
            {"domains", Domains(split)},
            {"time", {{"method", "ditr"}}},
            {"defaults",
             {{"initialPrimitive", {1, .1, .2, .03, 1}},
              {"initialProfile",
               {{"kind", "isentropicVortex"},
                {"strength", .2},
                {"period", 10}}},
              {"boundaries", {{"101", {{"kind", "interface"}}}}},
              {"implicit", {{"iterations", 3}}},
              {"numerics",
               {{"reconstruction", "gradient"},
                {"gradient", "leastSquares"},
                {"flux", "rusanov"},
                {"limiter", "Barth"},
                {"positivity", false}}}}},
            {"interfaces",
             C::Json::array(
                 {{{"donor", "outer"},
                   {"receiver", "disk"},
                   {"donorZone", 101},
                   {"receiverZone", 101},
                   {"maxGap", .03}},
                  {{"donor", "disk"},
                   {"receiver", "outer"},
                   {"donorZone", 101},
                   {"receiverZone", 101},
                   {"maxGap", .03}}})}};
        input["domains"][1]["overrides"] = {
            {"motion",
             {{"angularVelocity", {0, 0, .02}}, {"center", {5, 5, 0}}}}};
        // The shared receiver schedule also supports different access-check
        // policies and launchers without a host wait at the packet boundary.
        input["domains"][0]["overrides"]["execution"]["checkAccess"] = false;
        input["domains"][1]["overrides"]["execution"]["hostThreads"] = 1;
        for (auto &connection : input["interfaces"])
            connection["refreshCadence"] = "nonlinearIteration";
        const auto factory = [](I iDomain, const auto &, const auto &domainMPI)
        { return CauchyTest::VortexPatch(domainMPI, iDomain == 1, 8, 20); };
        C::Simulation simulation(
            C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm,
            factory);
        REQUIRE(simulation.Advance(1e-4).accepted);
        const auto diagnostics = simulation.GetInterfaceDiagnostics();
        CHECK(diagnostics.queryPoints > 0);
        CHECK(diagnostics.maximumGap <= .03);
        for (I iDomain = 0; iDomain < 2; ++iDomain)
            if (simulation.Local(iDomain))
            {
                const auto &domain = simulation.GetDomain(iDomain);
                CHECK(domain.LastCoupledIterations() > 0);
                CHECK(domain.Discretization().Admissible(domain.Dofs()));
            }
        // Exercise the actual matcher/sampler/return route with distinguishable
        // stage data. Solver admissibility alone cannot detect packet aliasing
        // or midpoint/endpoint route reuse at the wrong rigid-body pose.
        std::vector<std::optional<C::FiniteVolume>> local(2);
        std::vector<std::optional<C::EquationDofs>> values(2);
        std::vector<std::shared_ptr<C::FiniteVolume::ReconstructionState>> reconstruction(2);
        std::vector<std::shared_ptr<C::FiniteVolume::Workspace>> workspace(2);
        std::array<std::vector<std::optional<C::BoundaryInputs>>, 2> frozen{
            std::vector<std::optional<C::BoundaryInputs>>(2),
            std::vector<std::optional<C::BoundaryInputs>>(2)};
        for (I iDomain = 0; iDomain < 2; ++iDomain)
            if (simulation.Local(iDomain))
            {
                local[iDomain] = simulation.GetDomain(iDomain).Discretization();
                values[iDomain] = C::EquationDofs::Coupled(
                    local[iDomain]->Equation().Schema(), local[iDomain]->Metrics().BuildField(5));
                reconstruction[iDomain] = local[iDomain]->BuildReconstructionState(*values[iDomain]);
                workspace[iDomain] = local[iDomain]->BuildWorkspace(*values[iDomain]);
            }
        C::InterfaceCoupling coupling(simulation.Config(), simulation.Placement().ControlContext(), local);
        for (int round = 0; round < 2; ++round)
            for (int slot = 0; slot < 2; ++slot)
            {
                const double time = slot == 0 ? 5e-5 : 1e-4;
                const double density = 2 + slot + 2 * round;
                std::vector<C::InterfaceDomainInput> donors(2);
                for (I iDomain = 0; iDomain < 2; ++iDomain)
                    if (local[iDomain])
                    {
                        local[iDomain]->Initialize(*values[iDomain], {}, {density, 0, 0, 0, 1});
                        donors[iDomain].values = local[iDomain]->PublishInterfaceDonor(
                            *values[iDomain], *reconstruction[iDomain], *workspace[iDomain], false);
                    }
                C::StateEpoch epoch;
                epoch.trial = 1;
                epoch.coupledStage = slot;
                epoch.couplingIteration = round;
                auto refresh = round == 0 ? coupling.BeginRefresh(donors, time, epoch)
                                          : coupling.BeginValueRefresh(donors, time, epoch);
                // A receiver can retain its exact round before completion;
                // copying the handle must not lose the deferred publication.
                std::vector<std::optional<C::BoundaryInputs>> pending(2);
                for (I iDomain = 0; iDomain < 2; ++iDomain)
                    if (local[iDomain])
                    {
                        pending[size_t(iDomain)] = refresh.PendingInputs(iDomain);
                        REQUIRE(pending[size_t(iDomain)]);
                        CHECK_THROWS(pending[size_t(iDomain)]->Time());
                    }
                refresh.Complete();
                for (I iDomain = 0; iDomain < 2; ++iDomain)
                    if (local[iDomain])
                    {
                        const auto packet = refresh.Inputs(iDomain);
                        REQUIRE(packet);
                        CHECK(pending[size_t(iDomain)]->SamePublication(*packet));
                        CHECK_NOTHROW(local[iDomain]->ValidateBoundaryInputs(*pending[size_t(iDomain)], time));
                        CHECK(packet->Epoch().coupledStage == uint64_t(slot));
                        CHECK(packet->Epoch().couplingIteration == uint64_t(round));
                        CHECK(packet->Time() == time);
                        const auto rows = packet->QuadratureValues().ReadOwned();
                        const auto flow = rows.Block("flow");
                        const auto &points = local[iDomain]->BoundaryPoints();
                        for (I iPoint = 0; iPoint < I(points.size()); ++iPoint)
                            if (points[iPoint].interface)
                                CHECK(flow(iPoint, 0) == doctest::Approx(density));
                        if (round == 0)
                            frozen[slot][iDomain] = local[iDomain]->FreezeBoundaryInputs(*packet);
                        else
                        {
                            const auto &old = *frozen[slot][iDomain];
                            REQUIRE(packet->InterfaceSources().size() == old.InterfaceSources().size());
                            for (I iSource = 0; iSource < I(old.InterfaceSources().size()); ++iSource)
                                CHECK(packet->InterfaceSources()[iSource].routeGeneration == old.InterfaceSources()[iSource].routeGeneration);
                            local[iDomain]->ValidateBoundaryInputs(old, time);
                            const auto oldRows = old.QuadratureValues().ReadOwned();
                            for (I iPoint = 0; iPoint < I(points.size()); ++iPoint)
                                if (points[iPoint].interface)
                                    CHECK(oldRows.Block("flow")(iPoint, 0) == doctest::Approx(2 + slot));
                        }
                    }
            }
    }
}
TEST_CASE("Split flow and SA fields cross a rotating interface as one equation packet")
{
    if (mpi.size < 2)
        return;
    C::Json input{
        {"domains", Domains(true)},
        {"time", {{"method", "ssprk3"}}},
        {"defaults",
         {{"equation",
           {{"transport", "NewtonianFourier"},
            {"viscosity", 1e-3},
            {"rans", {{"model", "SA"}}}}},
          {"execution",
           {{"fieldGrouping", "equationBlocks"}, {"layout", "soa"}}},
          {"initialPrimitive", {1, .1, .2, .03, 1}},
          {"initialRANS", {{"rhoNuTilde", .01}}},
          {"boundaries", {{"101", {{"kind", "interface"}}}}},
          {"numerics",
           {{"reconstruction", "gradient"},
            {"gradient", "leastSquares"},
            {"viscousGradient", "polynomial"},
            {"flux", "rusanov"},
            {"faceFallback", false},
            {"limiter", "Barth"},
            {"positivity", false}}}}},
        {"interfaces",
         C::Json::array(
             {{{"donor", "outer"},
               {"receiver", "disk"},
               {"donorZone", 101},
               {"receiverZone", 101},
               {"maxGap", .03}},
              {{"donor", "disk"},
               {"receiver", "outer"},
               {"donorZone", 101},
               {"receiverZone", 101},
               {"maxGap", .03}}})}};
    input["domains"][1]["overrides"] = {
        {"motion",
         {{"angularVelocity", {0, 0, .02}}, {"center", {5, 5, 0}}}}};
    const auto factory = [](I iDomain, const auto &, const auto &domainMPI)
    { return CauchyTest::VortexPatch(domainMPI, iDomain == 1, 8, 20); };
    C::Simulation simulation(
        C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm,
        factory);
    REQUIRE(simulation.Advance(1e-4).accepted);
    for (I iDomain = 0; iDomain < 2; ++iDomain)
        if (simulation.Local(iDomain))
        {
            const auto &domain = simulation.GetDomain(iDomain);
            CHECK(domain.Dofs().PhysicalFieldNumber() == 2);
            const auto read = domain.Dofs().ReadOwned();
            const auto flow = read.Block("flow");
            const auto rans = read.Block("rans");
            for (I iCell = 0; iCell < flow.owned.RowCount(); ++iCell)
            {
                CHECK(std::isfinite(flow.owned(iCell, 0)));
                CHECK(std::isfinite(rans.owned(iCell, 0)));
                CHECK(flow.owned(iCell, 0) > 0);
                CHECK(rans.owned(iCell, 0) >= 0);
            }
        }
}
TEST_CASE("Coupled redistribution preserves frozen interface rounds and nonlinear cadence")
{
    const auto snapshot = [](const C::Simulation &simulation)
    {
        struct Row
        {
            I domain, cell;
            std::array<double, 4> values;
        };
        std::vector<Row> rows;
        for (I d = 0; d < 2; ++d)
            if (simulation.Local(d))
            {
                const auto &domain = simulation.GetDomain(d);
                const auto read = domain.Dofs().CoupledField().Owned().Read();
                for (I i = 0; i < domain.Discretization().Metrics().NumCell(); ++i)
                {
                    Row row{d, domain.Discretization().Mesh().OriginalEntityId(DNDS::Geom::EntityKind::Cell, i), {}};
                    for (int j = 0; j < 4; ++j)
                        row.values[j] = read.View()(i, j);
                    rows.push_back(row);
                }
            }
        const int bytes = int(rows.size() * sizeof(Row));
        std::vector<int> sizes(size_t(mpi.size)), offsets(size_t(mpi.size));
        MPI_Allgather(&bytes, 1, MPI_INT, sizes.data(), 1, MPI_INT, mpi.comm);
        int total = 0;
        for (int rank = 0; rank < mpi.size; ++rank)
        {
            offsets[rank] = total;
            total += sizes[rank];
        }
        std::vector<Row> all(size_t(total / sizeof(Row)));
        MPI_Allgatherv(rows.data(), bytes, MPI_BYTE, all.data(), sizes.data(), offsets.data(), MPI_BYTE, mpi.comm);
        std::sort(all.begin(), all.end(), [](const auto &a, const auto &b)
                  { return std::tie(a.domain, a.cell) < std::tie(b.domain, b.cell); });
        return all;
    };
    for (const std::string method : {"bdf1", "ditr"})
        for (const std::string cadence : {"stageFrozen", "nonlinearIteration"})
        {
            INFO(method);
            INFO(cadence);
            auto input = MovingACMInput();
            input["time"]["method"] = method;
            input["defaults"]["implicit"]["minIterations"] = 3;
            // Fixed-work transport comparison, not an ACM constraint solve.
            input["defaults"]["implicit"]["algebraicRateTolerance"] = 1.;
            input["defaults"]["execution"]["redistributionSetup"] = "migrate";
            for (auto &connection : input["interfaces"])
                connection["refreshCadence"] = cadence;
            const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
            const auto factory = [](I d, const auto &, const auto &domainMPI)
            { return CauchyTest::VortexPatch(domainMPI, d == 1, 8, 20, CauchyTest::VortexPointDistribution::JitteredGrid, false); };
            C::Simulation reference(config, mpi.comm, factory), changed(config, mpi.comm, factory);
            for (int step = 0; step < 2; ++step)
            {
                std::vector<DNDS::Geom::ReorderInput> requests(2);
                for (I d = 0; d < 2; ++d)
                    if (changed.Local(d))
                    {
                        const auto &domain = changed.GetDomain(d);
                        const DNDS::MPIInfo domainMPI(domain.Communicator());
                        requests[d].explicitMaps.push_back({DNDS::Geom::EntityKind::Cell,
                                                            std::vector<DNDS::MPI_int>(size_t(domain.Discretization().Metrics().NumCell()), (domainMPI.rank + 1) % domainMPI.size)});
                    }
                changed.QueueRedistribution(std::move(requests), 1);
                REQUIRE(reference.Advance(1e-4).accepted);
                REQUIRE(changed.Advance(1e-4).accepted);
                const auto a = snapshot(reference), b = snapshot(changed);
                REQUIRE(a.size() == b.size());
                for (size_t i = 0; i < a.size(); ++i)
                {
                    CHECK(a[i].domain == b[i].domain);
                    CHECK(a[i].cell == b[i].cell);
                    for (int j = 0; j < 4; ++j)
                        CHECK(b[i].values[j] == doctest::Approx(a[i].values[j]).epsilon(5e-9).scale(1));
                }
            }
        }
}
TEST_CASE("Directed pressure information must reach every island from an outlet")
{
    const auto factory = [](I d, const auto &, const auto &comm)
    { return CauchyTest::VortexPatch(comm, d == 1, 8, 20, CauchyTest::VortexPointDistribution::JitteredGrid, false); };
    for (const bool reverse : {false, true})
    {
        auto input = MovingACMInput();
        input["domains"][1]["overrides"].erase("motion");
        const size_t donor = reverse ? 1 : 0;
        input["interfaces"].erase(1 - donor);
        input["domains"][donor]["overrides"]["boundaries"]["101"] = {{"kind", "slipWall"}};
        const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
        if (reverse)
        {
            CHECK_THROWS(C::Simulation(config, mpi.comm, factory));
            continue;
        }
        C::Simulation simulation(config, mpi.comm, factory);
        REQUIRE(simulation.Advance(.001).accepted);
        if (simulation.Local(1))
        {
            const auto values = Values(simulation.GetDomain(1));
            for (size_t i = 3; i < values.size(); i += 4)
                CHECK(values[i] < 0);
        }
    }
}

TEST_CASE("Two closed surface components retain independent pressure targets")
{
    const auto factory = [](I d, const auto &, const auto &comm)
    { return CauchyTest::VortexPatch(comm, d % 2 == 1, 8, 20, CauchyTest::VortexPointDistribution::JitteredGrid, false); };
    auto input = MovingACMInput();
    input["domains"][1]["overrides"].erase("motion");
    input["domains"][0]["overrides"]["boundaries"]["102"] = {{"kind", "slipWall"}};
    auto outer = input["domains"][0], inner = input["domains"][1];
    outer["name"] = "secondOuter";
    inner["name"] = "secondDisk";
    outer["overrides"]["equation"]["acmPressureMean"] = 4.;
    input["domains"].push_back(outer);
    input["domains"].push_back(inner);
    for (int i = 0; i < 2; ++i)
    {
        auto edge = input["interfaces"][i];
        edge["donor"] = i ? "secondDisk" : "secondOuter";
        edge["receiver"] = i ? "secondOuter" : "secondDisk";
        input["interfaces"].push_back(edge);
    }
    input["linearCoupling"] = "rankLocal";
    C::Simulation simulation(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, factory);
    REQUIRE(simulation.Advance(.001).accepted);
    for (int d = 0; d < 2; ++d)
        if (simulation.Local(d))
        {
            const auto a = Values(simulation.GetDomain(d)), b = Values(simulation.GetDomain(d + 2));
            REQUIRE(a.size() == b.size());
            double maximum = 0;
            for (size_t i = 0; i < a.size(); ++i)
                maximum = std::max(maximum, std::abs(a[i] - b[i] - (i % 4 == 3 ? 5. : 0.)));
            CHECK(maximum < 1.e-10);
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
