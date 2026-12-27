#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Cauchy/Core/Simulation.hpp"
#include "CartesianFixture.hpp"
#include "../CFV/ReconstructionFixture.hpp"
#include <cstdlib>
#include <map>

namespace C = DNDS::Cauchy;
namespace R = DNDS::Runtime;
using I = DNDS::index;
static DNDS::MPIInfo mpi;
namespace
{
    std::vector<double> Values(const C::Domain &domain, bool statistics = false)
    {
        const auto host = statistics ? domain.ReadStatistics()->cells : domain.Dofs().CoupledField().Owned().To(R::Device::Host());
        const I width = host.Layout().Width();
        std::vector<double> result(size_t(16 * width), 0);
        const auto &fv = domain.Discretization();
        const auto read = host.Read();
        const auto centers = fv.Metrics().CellCenters().To(R::Device::Host());
        const auto centerRead = centers.Read();
        for (I cell = 0; cell < fv.Metrics().NumCell(); ++cell)
        {
            const I global = I(std::floor(centerRead.View()(cell, 0) * .4)) + 4 * I(std::floor(centerRead.View()(cell, 1) * .4));
            REQUIRE(global >= 0);
            REQUIRE(global < 16);
            for (I j = 0; j < width; ++j)
                result[size_t(global * width + j)] = read.View()(cell, j);
        }
        MPI_Allreduce(MPI_IN_PLACE, result.data(), int(result.size()), MPI_DOUBLE, MPI_SUM, mpi.comm);
        return result;
    }
    void Queue(C::Simulation &simulation, bool retainBoundary = false)
    {
        DNDS::Geom::ReorderInput input;
        const auto cells = simulation.GetDomain(0).Discretization().Metrics().NumCell();
        if (mpi.size == 1)
        {
            std::vector<I> reversed(static_cast<size_t>(cells));
            for (I i = 0; i < cells; ++i)
                reversed[i] = cells - 1 - i;
            input.localPermutations.emplace(DNDS::Geom::EntityKind::Cell, std::move(reversed));
        }
        else
        {
            input.explicitMaps.push_back({DNDS::Geom::EntityKind::Cell,
                                          std::vector<DNDS::MPI_int>(size_t(cells), (mpi.rank + 1) % mpi.size)});
            if (retainBoundary)
            {
                const auto count = simulation.GetDomain(0).Discretization().Mesh().NumBnd();
                input.explicitMaps.push_back({DNDS::Geom::EntityKind::Bnd, std::vector<DNDS::MPI_int>(size_t(count), mpi.rank)});
            }
        }
        simulation.QueueRedistribution({std::move(input)}, 1);
    }
    void Report(const C::Simulation &simulation, const std::vector<double> &reference,
                const std::vector<double> &changed, const std::string &kind, int step)
    {
        if (!std::getenv("DNDS_TEST_MIGRATION_REPORT"))
            return;
        double error = 0;
        for (size_t i = 0; i < reference.size(); ++i)
            error = std::max(error, std::abs(reference[i] - changed[i]));
        uint64_t bytes = 0;
        for (const auto &record : simulation.RedistributionRecords()[0])
            if (record.migrated)
                bytes += record.ownedBytes;
        MPI_Allreduce(MPI_IN_PLACE, &bytes, 1, MPI_UINT64_T, MPI_SUM, mpi.comm);
        if (!mpi.rank)
            std::cout << "MIGRATION_EVIDENCE " << C::Json{{"case", kind}, {"ranks", mpi.size}, {"step", step + 1}, {"max_abs_state_difference", error}, {"owned_payload_bytes", bytes}}.dump() << '\n';
    }
}
TEST_CASE("Boundary-only recut preserves face moments when a rank receives its first cell")
{
    C::Json input{
        {"time", {{"method", "bdf1"}}},
        {"output", {{"statistics", {{"enabled", true}, {"volume", false}, {"boundary", true}, {"timeScale", .003}}}}},
        {"defaults", {{"mesh", {{"dimension", 3}}}, {"initialPrimitive", {1., .3, .2, -.1, 1.}}, {"boundaries", {{"7", {{"kind", "slipWall"}}}}}, {"numerics", {{"reconstruction", "constant"}, {"flux", "rusanov"}}}, {"implicit", {{"iterations", 3}, {"minIterations", 3}, {"rejectUnconvergedStages", false}, {"linear", {{"method", "jacobi"}, {"stopping", "fixedCount"}, {"iterations", 2}}}}}}}};
    const auto factory = [](I, const auto &, const auto &group)
    { return CFVTest::CartesianHexes(group, 1); };
    C::Simulation reference(C::SimulationConfig::ResolveCollective(input, MPI_COMM_SELF), MPI_COMM_SELF, factory);
    C::Simulation moved(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, factory);
    // A slip-wall momentum flux is normal to its face. Key each row by
    // signed axis so the comparison is independent of the new face order.
    const auto rows = [](const C::StatisticsFrame &frame)
    {
        std::map<int, std::vector<double>> result;
        const auto read = frame.faces.Read();
        const auto values = read.View();
        const I firstMomentum = I(frame.faceNames.size()) - 4;
        for (I i = 0; i < frame.faces.RowCount(); ++i)
        {
            int axis = 0;
            for (int j = 1; j < 3; ++j)
                if (std::abs(values(i, firstMomentum + j)) > std::abs(values(i, firstMomentum + axis)))
                    axis = j;
            const double p = values(i, firstMomentum + axis);
            CHECK(std::abs(p) > .1);
            auto &row = result[2 * axis + int(p > 0)];
            for (I j = 0; j < I(frame.faceNames.size()); ++j)
                row.push_back(values(i, j));
        }
        return result;
    };
    std::map<int, std::vector<double>> first;
    for (int step = 1; step <= 3; ++step)
    {
        const bool owned = moved.GetDomain(0).Discretization().Metrics().NumCell() != 0;
        // The default follow policy leaves faces behind on the first
        // recut. Also retain the file boundary on the second recut.
        if (step > 1)
            Queue(moved, step == 3);
        const double dt = step * .001;
        REQUIRE(reference.Advance(dt).accepted);
        REQUIRE(moved.Advance(dt).accepted);
        const auto a = *reference.GetDomain(0).ReadStatistics();
        const auto b = *moved.GetDomain(0).ReadStatistics();
        CHECK(b.cells.RowCount() == 0);
        CHECK(b.metadata.at("volume").at("samples") == 0);
        CHECK(b.metadata.at("boundary").at("samples") == step);
        CHECK(b.metadata.at("lastStep") == step);
        CHECK(b.metadata == a.metadata);
        CHECK(b.faceNames == a.faceNames);
        const bool now = moved.GetDomain(0).Discretization().Metrics().NumCell() != 0;
        if (step > 1 && mpi.size > 1 && now)
            CHECK_FALSE(owned);
        if (step == 3 && mpi.size > 1)
            CHECK(moved.GetDomain(0).Discretization().Mesh().NumBnd() == (owned ? 6 : 0));
        CHECK(b.faces.RowCount() == (now ? 6 : 0));
        const auto expected = rows(a);
        REQUIRE(expected.size() == 6);
        if (step == 1)
            first = expected;
        else
            CHECK(expected != first);
        if (now)
        {
            const auto actual = rows(b);
            REQUIRE(actual.size() == expected.size());
            for (const auto &[key, row] : expected)
            {
                const auto &got = actual.at(key);
                REQUIRE(got.size() == row.size());
                for (size_t j = 0; j < row.size(); ++j)
                    CHECK(got[j] == doctest::Approx(row[j]).epsilon(1.e-12).scale(1));
            }
        }
    }
}

TEST_CASE("Live finest redistribution retains steady BDF DIRK and DITR numerical trajectories")
{
    for (const std::string method : {"steady", "bdf2", "esdirk3", "ditr"})
        for (const std::string policy : {"rebuild", "rebuildOperators", "migrate"})
        {
            INFO(method);
            INFO(policy);
            C::Json input{
                {"time", {{"method", method == "steady" ? "bdf1" : method}, {"steady", method == "steady"}}},
                {"defaults", {{"initialPrimitive", {1, .1, .2, .03, 1}}, {"initialProfile", {{"kind", "isentropicVortex"}, {"strength", .2}, {"period", 10}}}, {"execution", {{"redistributionSetup", policy}}}, {"numerics", {{"reconstruction", "variational"}, {"limiter", "none"}, {"reconstructionIterations", 3}, {"cfv", {{"maxOrder", 2}}}}}, {"implicit", {{"iterations", 4}, {"minIterations", 4}, {"absoluteTolerance", 1e-14}, {"relativeTolerance", 1e-14}, {"pseudoCFL", 1}, {"maxPseudoCFL", 3}, {"pseudoGrowth", 1.2}, {"rejectUnconvergedStages", false}, {"diagonal", "block"}, {"jacobianAction", "assembled"}, {"linear", {{"method", "jacobi"}, {"stopping", "fixedCount"}, {"iterations", 3}, {"jacobiLocalSweeps", 1}}}}}}}};
            if (method == "bdf2")
                input["output"]["statistics"] = {{"enabled", true}, {"timeScale", .01}, {"boundary", false}};
            if (method == "esdirk3")
                input["defaults"]["implicit"]["multigrid"] = {
                    {"levels", 1}, {"cycles", 4}, {"coarseSmooth", 2}};
            if (std::getenv("DNDS_TEST_MIGRATION_CUDA"))
                input["defaults"]["execution"]["device"] = "cuda";
            const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
            const auto factory = [](I, const auto &, const auto &domainMPI)
            { return CauchyTest::PeriodicQuads(domainMPI, 4, 10); };
            C::Simulation reference(config, mpi.comm, factory), migrated(config, mpi.comm, factory);
            for (int step = 0; step < 2; ++step)
            {
                Queue(migrated);
                REQUIRE(reference.Advance(.001).accepted);
                REQUIRE(migrated.Advance(.001).accepted);
                CHECK(migrated.Step() == reference.Step());
                if (method == "bdf2")
                {
                    CHECK(migrated.GetDomain(0).ReadStatistics()->metadata.at("volume").at("samples") == step + 1);
                    const auto before = Values(reference.GetDomain(0), true), after = Values(migrated.GetDomain(0), true);
                    REQUIRE(before.size() == after.size());
                    for (size_t i = 0; i < before.size(); ++i)
                        CHECK(after[i] == doctest::Approx(before[i]).epsilon(2e-10).scale(1));
                }
                CHECK(migrated.Time() == reference.Time());
                const auto a = Values(reference.GetDomain(0)), b = Values(migrated.GetDomain(0));
                for (size_t i = 0; i < a.size(); ++i)
                    CHECK(b[i] == doctest::Approx(a[i]).epsilon(2e-10).scale(1));
                Report(migrated, a, b, method + "/" + policy, step);
                const auto &ra = reference.GetDomain(0).LastImplicitStages();
                const auto &rb = migrated.GetDomain(0).LastImplicitStages();
                REQUIRE(ra.size() == rb.size());
                for (size_t i = 0; i < ra.size(); ++i)
                {
                    CHECK(ra[i].iterations == rb[i].iterations);
                    CHECK(ra[i].pseudoCFL == rb[i].pseudoCFL);
                    for (size_t j = 0; j < ra[i].referenceResidual.size(); ++j)
                        CHECK(rb[i].referenceResidual[j] == doctest::Approx(ra[i].referenceResidual[j]).epsilon(2e-9).scale(1e-10));
                }
                REQUIRE(migrated.RedistributionRecords().size() == 1);
                CHECK_FALSE(migrated.RedistributionRecords()[0].empty());
                bool operatorPayload = false;
                for (const auto &record : migrated.RedistributionRecords()[0])
                    if (record.field == "CFV/VR/matrixAInvB")
                        operatorPayload |= record.migrated && record.ownedBytes != 0;
                CHECK(operatorPayload == (policy == "migrate"));
            }
        }
}
TEST_CASE("Live RANS redistribution retains LVR history and paired DITR source derivatives")
{
    for (bool packedRaw : {false, true})
    {
        INFO(packedRaw);
        C::Json input{
            {"time", {{"method", "ditr"}}},
            {"defaults", {{"equation", {{"transport", "NewtonianFourier"}, {"viscosity", .001}, {"rans", {{"model", "SA"}}}}}, {"initialPrimitive", {1, .1, .2, .03, 1}}, {"initialRANS", {{"rhoNuTilde", .01}}}, {"execution", {{"redistributionSetup", "migrate"}, {"fieldGrouping", "coupled"}}}, {"numerics", {{"reconstruction", "variational"}, {"limiter", "LVR"}, {"reconstructionIterations", 3}, {"faceFallback", false}, {"viscousGradient", "polynomial"}, {"limitedVR", {{"pressureJump", {.00001, .0001}}, {"alphaUpdateRelaxation", .4}, {"detectExpansion", true}}}, {"cfv", {{"maxOrder", 2}, {"intOrder", 3}, {"cacheDiffBase", true}, {"cacheDiffBaseOrder", 1}}}}}, {"implicit", {{"iterations", 4}, {"minIterations", 4}, {"sourceJacobianMode", "rhsQuadrature"}, {"pseudoCFL", .1}, {"maxPseudoCFL", .1}, {"rejectUnconvergedStages", false}, {"diagonal", "block"}, {"jacobianAction", "assembled"}, {"linear", {{"method", "jacobi"}, {"stopping", "fixedCount"}, {"iterations", 3}, {"jacobiLocalSweeps", 1}}}}}}}};
        C::InitialFieldSettings initial;
        initial.integrationOrder = 3;
        initial.exprtkInitializers.push_back({{"inRegion := 1; UExprtk[0] := 1 + .02*sin(2*pi*x[0]/10);",
                                               "UExprtk[1] := .1; UExprtk[2] := .2 + .01*sin(2*pi*x[0]/10); UExprtk[3] := .03;",
                                               "UExprtk[4] := 1 + .02*cos(2*pi*x[0]/10); UExprtk[5] := .01; 0;"},
                                              "primRhoP"});
        input["defaults"]["initialField"] = C::Json(initial);
        if (packedRaw)
            input["defaults"]["numerics"]["cfv"]["storage"] = {
                {"representation", "raw"}, {"rawBPrecision", "fp32"}, {"inversePrecision", "fp32"}};
        if (std::getenv("DNDS_TEST_MIGRATION_CUDA"))
            input["defaults"]["execution"]["device"] = "cuda";
        const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
        const auto factory = [](I, const auto &, const auto &domainMPI)
        { return CauchyTest::PeriodicQuads(domainMPI, 4, 10); };
        C::Simulation reference(config, mpi.comm, factory), changed(config, mpi.comm, factory);
        for (int step = 0; step < 2; ++step)
        {
            Queue(changed);
            REQUIRE(reference.Advance(.001).accepted);
            REQUIRE(changed.Advance(.001).accepted);
            const auto a = Values(reference.GetDomain(0)), b = Values(changed.GetDomain(0));
            REQUIRE(a.size() == b.size());
            for (size_t i = 0; i < a.size(); ++i)
                CHECK(b[i] == doctest::Approx(a[i]).epsilon(3e-9).scale(1));
            Report(changed, a, b, packedRaw ? "DITR-SA-LVR/raw-fp32" : "DITR-SA-LVR/precomputed", step);
            bool history = false, basis = false, paired = false;
            for (const auto &record : changed.RedistributionRecords()[0])
            {
                history |= record.field == "Cauchy/LVR/history" && record.migrated;
                basis |= record.field == "CFV/sampling/volumeBasis" && record.migrated;
                paired |= record.field.find("stageSourceDerivative") != std::string::npos && record.migrated;
            }
            CHECK(history);
            CHECK(basis);
            CHECK(paired);
        }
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
