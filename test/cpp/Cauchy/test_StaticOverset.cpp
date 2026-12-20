#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "StaticOversetFixture.hpp"
#include "Cauchy/IO/CheckpointMetadata.hpp"
#include <filesystem>
#include <unistd.h>
#include "Cauchy/Interface/InterfaceCoupling.hpp"

namespace T = StaticOversetTest;
namespace C = DNDS::Cauchy;
static DNDS::MPIInfo mpi;

namespace
{
    // Tiny-fixture oracle. Compare every sample by persistent cell identity
    // across numbering changes. Production uses the sparse owner routes.
    template <size_t N>
    std::vector<std::array<T::I, N>> Gather(const std::vector<std::array<T::I, N>> &local)
    {
        const int count = int(local.size() * N);
        std::vector<int> counts(mpi.size), offsets(mpi.size);
        MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, mpi.comm);
        std::exclusive_scan(counts.begin(), counts.end(), offsets.begin(), 0);
        std::vector<std::array<T::I, N>> all((offsets.back() + counts.back()) / N);
        MPI_Allgatherv(local.data(), count, MPI_INT64_T, all.data(), counts.data(), offsets.data(), MPI_INT64_T, mpi.comm);
        std::sort(all.begin(), all.end());
        return all;
    }

    using Signature = std::array<T::I, 7>;
    std::vector<Signature> Samples(const C::Simulation &simulation)
    {
        using Address = std::array<T::I, 3>;
        std::vector<std::array<T::I, 4>> local;
        for (const auto d : simulation.Placement().LocalDomains())
        {
            const auto ids = C::CheckpointMetadata::CellIds(simulation.GetDomain(d));
            const auto read = ids.Read();
            for (T::I i = 0; i < ids.RowCount(); ++i)
                local.push_back({d, mpi.rank, i, read.View()(i, 0)});
        }
        std::map<Address, T::I> persistent;
        for (auto [d, rank, row, id] : Gather(local))
            persistent.emplace(Address{d, rank, row}, id);
        std::vector<Signature> samples;
        const auto donors = simulation.LocalInterfaceDonors();
        for (const auto d : simulation.Placement().LocalDomains())
        {
            const auto &fv = simulation.GetDomain(d).Discretization();
            const auto centers = fv.BoundaryFaces(), points = fv.BoundaryPoints();
            for (const auto &edge : donors)
                if (edge.receiver == d)
                {
                    const auto &p = (edge.center ? centers : points).at(edge.packetRow);
                    samples.push_back({d, persistent.at({d, mpi.rank, p.cell}), edge.center,
                                       std::llround(p.point[0] * 1e10), std::llround(p.point[1] * 1e10),
                                       edge.donor, persistent.at({edge.donor, edge.donorRank, edge.donorOwnedCell})});
                }
        }
        return Gather(samples);
    }
}

TEST_CASE("Static overset preserves active receivers across retained and weighted placements")
{
    std::vector<T::I> reference;
    std::vector<Signature> expected;
    for (int mode = 0; mode < 4; ++mode)
    {
        CAPTURE(mode);
        const bool split = mode == 1;
        if (split && mpi.size < 2)
            continue;
        auto input = T::Input(mpi.size, split, mode == 2);
        if (mode == 3)
        {
            if (mpi.size < 4)
                continue;
            input["domains"][0]["ranks"] = {2, 1, 0};
            input["domains"][1]["ranks"] = {3, 0};
            input["domains"][2]["ranks"] = {1, 3, 2};
        }
        C::Simulation simulation(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::Geometry);
        const auto &setup = simulation.GetOversetDiagnostics();
        CHECK(setup.repartitioned == (mode == 2));
        CHECK(setup.solidSamples == 0);
        std::vector<T::I> holesByDomain;
        if (mode != 2)
            CHECK(setup.migrated == 0);
        int pid = getpid();
        MPI_Bcast(&pid, 1, MPI_INT, 0, mpi.comm);
        for (int d = 0; d < 3; ++d)
            if (simulation.Local(d))
            {
                auto &domain = simulation.GetDomain(d);
                const auto &activity = domain.Discretization().PreparedGeometry().Activity();
                REQUIRE(activity);
                const auto holes = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(
                    activity->Cells().NumOwned() - activity->NumActiveOwned(), domain.Communicator());
                CHECK(holes > 0);
                const auto ids = C::CheckpointMetadata::CellIds(domain);
                const auto read = ids.Read();
                const auto view = activity->AcquireRead();
                for (T::I i = 0; i < ids.RowCount(); ++i)
                    if (!view.HostView().IsActive(i))
                        holesByDomain.push_back(3 * read.View()(i, 0) + d);
                if (mode == 2)
                {
                    const auto prefix = (std::filesystem::temp_directory_path() /
                                         ("dnds-static-overset-" + std::to_string(pid) + "-" + std::to_string(d)))
                                            .string();
                    domain.WriteVisualization(prefix);
                    if (!mpi.rank)
                        for (const auto suffix : {".vtkhdf", "_bnd.vtkhdf"})
                        {
                            CHECK(std::filesystem::file_size(prefix + suffix) > 0);
                            std::filesystem::remove(prefix + suffix);
                        }
                }
                CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(activity->NumReceivers(), domain.Communicator()) > 0);
            }
        // Tiny-fixture oracle only. Compare the complete sorted set of
        // (domain,persistent ID) pairs after changing owners and rank order.
        int count = int(holesByDomain.size());
        std::vector<int> counts(mpi.size), offsets(mpi.size);
        MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, mpi.comm);
        std::exclusive_scan(counts.begin(), counts.end(), offsets.begin(), 0);
        std::vector<T::I> all(offsets.back() + counts.back());
        MPI_Allgatherv(holesByDomain.data(), count, MPI_INT64_T, all.data(), counts.data(), offsets.data(), MPI_INT64_T, mpi.comm);
        std::sort(all.begin(), all.end());
        if (!mode)
            reference = all;
        CHECK(reference == all);
        const auto samples = Samples(simulation);
        if (!mode)
            expected = samples;
        CHECK(samples == expected);
        REQUIRE(simulation.Advance(.0001).accepted);
        CHECK(simulation.GetInterfaceDiagnostics().mapBuilds == 4);
    }
}

namespace
{
    std::vector<double> Snapshot(const C::EquationDofs &state)
    {
        auto read = state.ReadOwned();
        const auto layout = read.ComponentLayout();
        const auto values = layout.View();
        std::vector<double> result;
        for (T::I cell = 0; cell < T::I(state.Space().OwnedRows()); ++cell)
            for (T::I j = 0; j < values.ComponentNumber(); ++j)
                result.push_back(values(cell, j));
        return result;
    }

    void CheckKernels(C::Domain &domain)
    {
        using FV = C::FiniteVolume;
        const auto &fv = domain.Discretization();
        auto &state = domain.Dofs();
        auto packet = fv.BuildBoundaryInputs();
        const auto fill = [&](const auto &points, C::EquationDofs &destination)
        {
            if (points.empty())
                return;
            auto write = destination.WriteOwned();
            const auto layout = write.ComponentLayout();
            const auto values = layout.View();
            for (size_t i = 0; i < points.size(); ++i)
            {
                const auto &point = points[i].point;
                const auto gas = fv.Equation().Gas().Conservative({1 + .01 * point[1], .08, .02 * point[0], 0, 1});
                for (int j = 0; j < 5; ++j)
                    values(i, j) = gas[j];
            }
        };
        fill(fv.BoundaryFaces(), packet.FaceCenterValues());
        fill(fv.BoundaryPoints(), packet.QuadratureValues());
        fv.PublishBoundaryInputs(packet, 0);
        T::R::EagerEngine engine(2);
        auto stream = engine.CreateCPUStream();
        const auto evaluate = [&](FV::RHSKernelPolicy policy)
        {
            auto result = C::EquationDofOperations::NewVector(state);
            auto rec = fv.BuildReconstructionState(state);
            auto work = fv.BuildWorkspace(state, std::nullopt, FV::WorkspaceOptions{policy});
            fv.SetBoundaryInputs(*work, packet);
            fv.Evaluate(state, result, *rec, *work, engine, stream);
            return Snapshot(result);
        };
        const auto baseline = evaluate(FV::RHSKernelPolicy::Generic);
        const auto actual = evaluate(FV::RHSKernelPolicy::Profiled);
        const auto active = fv.PreparedGeometry().Activity()->AcquireRead();
        double error = 0, inactive = 0;
        for (size_t j = 0; j < actual.size(); ++j)
        {
            REQUIRE(std::isfinite(actual[j]));
            error = std::max(error, std::abs(actual[j] - baseline[j]));
            if (!active.HostView().IsActive(j / 5))
                inactive = std::max(inactive, std::abs(actual[j]));
        }
        CHECK(error < 2.e-11);
        CHECK(inactive == 0.);
    }
}

TEST_CASE("Static overset gas kernels agree across activity and halo schedules")
{
    for (const std::string reconstruction : {"gradient", "variational"})
    {
        CAPTURE(reconstruction);
        std::vector<double> baseline;
        for (const bool overlap : {false, true})
        {
            auto input = T::Input(mpi.size, false, false, reconstruction);
            input["defaults"]["execution"]["overlap"] = overlap;
            input["defaults"]["execution"]["coreFirstCellOrdering"] = false;
            input["defaults"]["numerics"]["cfv"] = {{"maxOrder", 2}, {"intOrder", 3}};
            input["defaults"]["numerics"]["reconstructionIterations"] = 4;
            C::Simulation simulation(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::Geometry);
            if (!overlap)
                for (int d = 0; d < 3; ++d)
                    CheckKernels(simulation.GetDomain(d));
            REQUIRE(simulation.Advance(.0001).accepted);
            std::vector<double> current;
            for (int d = 0; d < 3; ++d)
            {
                const auto values = Snapshot(simulation.GetDomain(d).Dofs());
                current.insert(current.end(), values.begin(), values.end());
            }
            if (!overlap)
                baseline = current;
            REQUIRE(current.size() == baseline.size());
            double error = 0;
            for (size_t j = 0; j < current.size(); ++j)
                error = std::max(error, std::abs(current[j] - baseline[j]));
            CHECK(error < 1e-11);
        }
    }
}

TEST_CASE("Static overset assembles one rank-local gas system through implicit stages")
{
    for (const bool split : {false, true})
    {
        if (split && mpi.size == 1)
            continue;
        auto input = T::Input(mpi.size, split, !split);
        input["time"]["method"] = "esdirk2";
        input["linearCoupling"] = "rankLocal";
        input["defaults"]["implicit"] = {{"iterations", 3}, {"diagonal", "block"}, {"jacobianAction", "assembled"}, {"rejectUnconvergedStages", false}, {"linear", {{"method", "ilu"}, {"stopping", "fixedCount"}, {"iterations", 2}}}};
        C::Simulation simulation(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::Geometry);
        const auto initial = simulation.GetInterfaceDiagnostics();
        REQUIRE(simulation.Advance(.0001).accepted);
        REQUIRE(simulation.Advance(.0001).accepted);
        const auto summary = simulation.GetInterfaceDiagnostics();
        CHECK(summary.mapBuilds == 4);
        const auto packets = summary.remoteValueBytes - initial.remoteValueBytes;
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Max>(packets, mpi.comm) == packets);
        if (split)
            CHECK(packets > 0);
        if (mpi.size == 1)
            CHECK(packets == 0);
        const auto work = simulation.RankLinearWork();
        CHECK(work.rows == size_t(simulation.GetOversetDiagnostics().active));
        CHECK(work.iterations == 2 * work.solves);
        CHECK(work.meanBytes == work.solves * work.haloRows * 5 * sizeof(double));
        CHECK(work.incrementBytes == work.meanBytes);
        CHECK(work.matrixBytes >= work.rows * 25 * sizeof(double));
        CHECK(work.iluBytes >= work.rows * 50 * sizeof(double));
    }
}

TEST_CASE("Static overset matches a three-dimensional shell across split Cartesian patches")
{
    auto input = T::Input(mpi.size, false, false);
    input["domains"].erase(2);
    input["treeOverset"]["foreground"].erase(1);
    input["treeOverset"]["foreground"][0]["solidPoint"] = {0, 0, 0};
    input["defaults"]["mesh"]["dimension"] = 3;
    C::CartesianMeshSettings mesh;
    mesh.origin = {-4, -4, -4};
    mesh.side = 8;
    mesh.baseSize = 1;
    mesh.height = 7;
    mesh.maximumLevel = 4;
    mesh.periodicAxes = {true, true, true};
    mesh.balance = "faceEdge";
    C::CartesianSizeRegionSettings local;
    local.region.center = {2., 0., 0.};
    local.region.radius = .7;
    local.size = .5;
    mesh.sizeRegions.push_back(local);
    input["domains"][0]["overrides"]["mesh"] = {{"kind", "cartesian"}, {"dimension", 3}, {"cartesian", mesh}};
    C::Simulation simulation(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::BoxShell);
    const auto &bg = simulation.GetDomain(0).Discretization();
    const auto &fg = simulation.GetDomain(1).Discretization();
    const auto &activity = *fg.PreparedGeometry().Activity();
    CHECK(activity.NumActiveOwned() == fg.Metrics().NumCell());
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(activity.NumReceivers(), mpi.comm) == 54);
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(bg.Metrics().NumCell(), mpi.comm) > 512);
    REQUIRE(simulation.Advance(1.e-4).accepted);
}

TEST_CASE("Tree overset fills optional settings before validating distance competition")
{
    auto input = T::Input(mpi.size, false, false);
    auto &group = input["treeOverset"];
    group.erase("loadTolerance");
    group.erase("placement");
    auto &first = group["foreground"][0];
    first.erase("nodalDistanceError");
    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    REQUIRE(config.TreeOverset());
    for (const auto &domain : config.Domains())
        CHECK_FALSE(domain.settings.movingOverset);
    CHECK(config.TreeOverset()->placement == "retain");
    CHECK(config.TreeOverset()->foreground.front().nodalDistanceError == 0);
    first["wallZones"] = C::Json::array();
    CHECK_THROWS(C::SimulationConfig::ResolveCollective(input, mpi.comm));
}

TEST_CASE("Static overset rejects unresolved walls and invalid joint placement collectively")
{
    auto input = T::Input(mpi.size, mpi.size > 1, true);
    if (mpi.size > 1)
        CHECK_THROWS(C::SimulationConfig::ResolveCollective(input, mpi.comm));
    input = T::Input(mpi.size, false, false);
    input["treeOverset"]["background"] = "missing";
    CHECK_THROWS_WITH_AS(C::SimulationConfig::Resolve(input, mpi.size), doctest::Contains("unknown treeOverset background"), std::exception);
    input = T::Input(mpi.size, false, false);
    input["treeOverset"]["foreground"][0]["domain"] = "missing";
    CHECK_THROWS_WITH_AS(C::SimulationConfig::Resolve(input, mpi.size), doctest::Contains("unknown treeOverset foreground"), std::exception);
    input = T::Input(mpi.size, false, false);
    input["treeOverset"]["foreground"][0]["solidPoint"] = {1., 0., 0.};
    CHECK_THROWS(C::Simulation(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::Geometry));
    input = T::Input(mpi.size, false, false);
    input["treeOverset"]["overlap"] = 2.;
    CHECK_THROWS(C::Simulation(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::Geometry));
}

TEST_CASE("Closed FG and BG pressure uses the active background volume and survives checkpoint remapping")
{
    auto input = T::Input(mpi.size, false, true);
    input["output"]["statistics"] = {{"enabled", true}, {"method", "cumulative"}};
    auto &defaults = input["defaults"];
    defaults.erase("initialPrimitive");
    defaults["equation"] = {{"system", "incompressibleACM"}, {"eos", "none"}, {"acmPressureMean", 3.}, {"referenceScales", {{"rho0", 1}, {"U0", 1}, {"L0", 1}, {"T0", 300}}}};
    defaults["initialState"] = {{"type", "primUP"}, {"state", {.05, 0., 0., -2.}}};
    defaults["numerics"]["flux"] = "Roe";
    defaults["numerics"]["viscousGradient"] = "polynomial";
    defaults["implicit"] = {{"iterations", 3}, {"diagonal", "block"}, {"jacobianAction", "assembled"}, {"rejectUnconvergedStages", false}, {"linear", {{"method", "ilu"}, {"stopping", "fixedCount"}, {"iterations", 2}}}};
    input["time"]["method"] = "bdf2";
    input["linearCoupling"] = "rankLocal";
    input["domains"][1]["overrides"]["equation"]["acmPressureMean"] = 10.;
    const auto make = [&]()
    { return C::Simulation(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::Geometry); };
    auto original = make();
    auto check = [&](C::Simulation &simulation, double target)
    {
        auto &bg = simulation.GetDomain(0);
        const auto values = Snapshot(bg.Dofs());
        const auto geometry = bg.Discretization().Metrics().AcquireRead();
        double total[2]{};
        geometry.VisitCells([&](const auto &cells)
                            {
            for (size_t row=0;row<values.size()/4;++row)
                if (cells.IsActive(row))
                {
                    total[0]+=cells.GetCellVol(row)*values[row*4+3];
                    total[1]+=cells.GetCellVol(row);
                } });
        MPI_Allreduce(MPI_IN_PLACE, total, 2, MPI_DOUBLE, MPI_SUM, mpi.comm);
        CHECK(total[0] / total[1] == doctest::Approx(target).epsilon(1.e-11));
    };
    check(original, 3.);
    REQUIRE(original.Advance(.001).accepted);
    check(original, 3.);
    int pid = getpid();
    MPI_Bcast(&pid, 1, MPI_INT, 0, mpi.comm);
    const auto path = (std::filesystem::temp_directory_path() / ("cauchy-overset-" + std::to_string(pid) + ".h5")).string();
    original.WriteCheckpoint(path, true);
    auto exact = make();
    exact.ReadCheckpoint(path);
    check(exact, 3.);
    for (int d = 0; d < 3; ++d)
    {
        const auto &domain = exact.GetDomain(d);
        const auto sample = *domain.ReadStatistics();
        CHECK(sample.metadata.at("volume").at("samples") == 1);
        const auto geometry = domain.Discretization().Metrics().AcquireRead();
        const auto state = Snapshot(domain.Dofs());
        const auto means = sample.cells.Read();
        geometry.VisitCells([&](const auto &cells)
                            {
            for (DNDS::index i=0; i<sample.cells.RowCount(); ++i)
                if (cells.IsActive(i))
                    CHECK(means.View()(i,0) == doctest::Approx(state[i*4+3]).scale(1.));
                else
                    CHECK(std::isnan(means.View()(i,0))); });
    }
    // Fail publication on one FG member after the group's pressure projection.
    // The next advance must still reproduce the uninterrupted reference.
    const auto before = Snapshot(exact.GetDomain(1).Dofs());
    std::optional<T::R::Array<double>::ReadLease> held;
    if (exact.Placement().DomainRank(1) == 0)
        held.emplace(exact.GetDomain(1).Dofs().CoupledField().Owned().Read());
    CHECK_THROWS((void)exact.Advance(.001));
    held.reset();
    CHECK(exact.Step() == 1);
    CHECK(exact.GetDomain(1).ReadStatistics()->metadata.at("volume").at("samples") == 1);
    CHECK(Snapshot(exact.GetDomain(1).Dofs()) == before);
    check(exact, 3.);
    REQUIRE(original.Advance(.001).accepted);
    REQUIRE(exact.Advance(.001).accepted);
    for (int d = 0; d < 3; ++d)
    {
        const auto a = Snapshot(original.GetDomain(d).Dofs()), b = Snapshot(exact.GetDomain(d).Dofs());
        REQUIRE(a.size() == b.size());
        double err = 0;
        for (size_t i = 0; i < a.size(); ++i)
            err = std::max(err, std::abs(a[i] - b[i]));
        CHECK(err < 1.e-10);
    }
    input["defaults"]["equation"]["acmPressureMean"] = 7.;
    // A different datum is permitted on a fresh mean-only restart.
    input["linearCoupling"] = "perDomain";
    input["treeOverset"]["placement"] = "retain";
    input["treeOverset"]["forceCuts"] = false;
    for (auto &d : input["domains"])
        std::reverse(d["ranks"].begin(), d["ranks"].end());
    auto changed = make();
    CHECK_THROWS(changed.ReadCheckpoint(path));
    check(changed, 7.);
    changed.ReadCheckpoint(path, C::CheckpointLoadMode::MeansOnly);
    CHECK(changed.GetDomain(0).ReadStatistics()->cellNames.empty());
    check(changed, 7.);
    REQUIRE(changed.Advance(.001).accepted);
    check(changed, 7.);
    MPI_Barrier(mpi.comm);
    if (mpi.rank == 0)
    {
        std::filesystem::remove(path);
        std::filesystem::remove_all(path + ".parts");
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
