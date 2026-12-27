#include "doctest.h"
#include "FittedWallFixture.hpp"
#include "../CFV/ReconstructionFixture.hpp"
#include "Cauchy/Core/DomainExecutionContext.hpp"
#include "Cauchy/Geometry/TreeOversetRuntime.hpp"
#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"
#include "CUDATestStream.hpp"
#include "StaticOversetFixture.hpp"
#include "RotatingVortexFixture.hpp"
#include "Cauchy/Interface/InterfaceDiagnostics.hpp"
#include "Cauchy/Interface/CUDA/InterfacePacketKernels.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include <atomic>
#include <limits>
#include "Cauchy/Core/NumericalReductions.hpp"
#include "DNDS/Algebra/AmgXPreconditioner.hpp"
#include "../Geom/BoundaryWallFixture.hpp"
#include <filesystem>
#include <unistd.h>

namespace
{
    std::atomic<bool> countingStatistics{false};
    std::atomic<int> blockingStatisticsVotes{0}, postedStatisticsVotes{0};
}

extern "C" int MPI_Allreduce(const void *in, void *out, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm)
{
    if (countingStatistics)
        ++blockingStatisticsVotes;
    return PMPI_Allreduce(in, out, count, type, op, comm);
}

extern "C" int MPI_Iallreduce(const void *in, void *out, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm, MPI_Request *request)
{
    if (countingStatistics)
        ++postedStatisticsVotes;
    return PMPI_Iallreduce(in, out, count, type, op, comm, request);
}

namespace
{
    namespace C = DNDS::Cauchy;
    namespace R = DNDS::Runtime;
    namespace T = StaticOversetTest;
    using I = DNDS::index;

    C::Json Implicit()
    {
        return {{"diagonal", "block"}, {"jacobianAction", "assembled"}, {"minIterations", 3}, {"iterations", 3}, {"rejectUnconvergedStages", false}, {"linear", {{"method", "jacobi"}, {"stopping", "fixedCount"}, {"iterations", 2}}}};
    }
    void Backend(C::Json &input, const std::string &provider)
    {
        auto &e = input["defaults"]["execution"];
        e["device"] = provider == "cpu" ? "cpu" : "cuda";
        e["communication"] = provider == "nccl" ? "nccl" : "mpi-direct";
        e["nonlinearReduction"] = provider == "nccl" ? "nccl" : "mpi";
        e["coreFirstCellOrdering"] = false;
        e["checkAccess"] = true;
    }
    void ACM(C::Json &defaults)
    {
        defaults.erase("initialPrimitive");
        defaults["equation"] = {{"system", "incompressibleACM"}, {"eos", "none"}, {"acmPressureMean", 3.}, {"referenceScales", {{"rho0", 1}, {"U0", 1}, {"L0", 1}, {"T0", 300}}}};
        defaults["initialState"] = {{"type", "primUP"}, {"state", {.05, 0., 0., -2.}}};
        defaults["numerics"]["flux"] = "Roe";
        defaults["numerics"]["viscousGradient"] = "polynomial";
    }
    struct Result
    {
        std::vector<DNDS::real> values;
        std::vector<std::array<I, 6>> points;
        C::InterfaceDiagnostics diagnostics;
        C::LinearWork work;
        bool combined = false;
        bool member = false;
        double change = 0;
    };
    // Explicit observation boundary. Compare owned data in the same
    // numerical ordering after each accepted step.
    std::vector<double> Observe(const C::Simulation &sim, bool resident)
    {
        std::vector<double> out;
        for (auto id : sim.Placement().LocalDomains())
        {
            const auto &field = sim.GetDomain(id).Dofs().CoupledField().Owned();
            CHECK((field.GetDevice().space == R::MemorySpace::CUDA) == resident);
            const auto host = resident ? field.To(R::Device::Host()) : field;
            const auto read = host.Read();
            for (I i = 0; i < host.RowCount(); ++i)
                for (I j = 0; j < host.Layout().Width(); ++j)
                    out.push_back(read.View()(i, j));
        }
        return out;
    }

    template <class Factory>
    Result Solve(C::Json input, const std::string &provider, const Factory &factory)
    {
        const auto mpi = CauchyTest::WorldMPI();
        Backend(input, provider);
        auto resolved = C::SimulationConfig::ResolveCollective(input, mpi.comm);
        C::Simulation sim(resolved, mpi.comm, factory);
        Result r;
        r.combined = resolved.RankLocalLinear();
        r.member = !sim.Placement().LocalDomains().empty();
        const bool gpu = provider != "cpu";
        for (const auto &sample : sim.LocalInterfaceDonors())
            r.points.push_back({sample.receiver, sample.packetRow, sample.donor, sample.donorOwnedCell, sample.donorRank, sample.center});
        const auto before = Observe(sim, gpu);
        uint64_t maps = 0;
        for (int step = 0; step < 2; ++step)
        {
            REQUIRE(sim.Advance(1.e-4).accepted);
            r.diagnostics = sim.GetInterfaceDiagnostics();
            if (step)
                CHECK(maps == r.diagnostics.mapBuilds);
            maps = r.diagnostics.mapBuilds;
            const auto current = Observe(sim, gpu);
            REQUIRE(current.size() == before.size());
            for (size_t k = 0; k < current.size(); ++k)
                r.change = std::max(r.change, std::abs(current[k] - before[k]));
            r.values.insert(r.values.end(), current.begin(), current.end());
            if (resolved.Domains().size() == 1 && sim.GetDomain(0).Discretization().Settings().immersedWall.enabled)
            {
                const auto load = sim.MeasureImmersedLoads();
                CHECK(sim.MeasureImmersedLoads().pressureForce == load.pressureForce);
                CHECK(load.sites > 0);
                CHECK(load.stateFallbacks == 0);
                const auto &model = resolved.Domains().front().settings.numerics.wallModel;
                if (model.search.enabled && !model.eta)
                    CHECK(load.mixedSites > 0);
                for (const auto &v : {load.pressureForce, load.viscousForce, load.moment})
                    r.values.insert(r.values.end(), v.begin(), v.end());
                r.values.insert(r.values.end(), {load.area, load.maximumSpeed, load.minimumPressure, load.maximumPressure,
                                                 load.leakage, load.heatIntoWall, load.pressureGradientDefect, double(load.unresolvedCurvature),
                                                 double(load.equilibriumSites), double(load.molecularSites), double(load.mixedSites), load.maximumStationHeight});
            }
        }
        r.work = sim.RankLinearWork();
        r.change = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Max>(r.change, mpi.comm);
        return r;
    }
    template <class Factory>
    void Compare(C::Json input, const Factory &factory, bool remote)
    {
        const auto reference = Solve(input, "cpu", factory);
        REQUIRE(reference.change > 1.e-12);
        if (remote)
            REQUIRE(reference.diagnostics.remoteValueBytes > 0);
        for (const std::string provider : {"mpi", "nccl"})
        {
            if (provider == "nccl" && !R::NCCLTransferProvider::Available())
                continue;
            CAPTURE(provider);
            const auto gpu = Solve(input, provider, factory);
            CHECK(gpu.combined == reference.combined);
            CHECK(gpu.member == reference.member);
            // CPU includes empty control ranks in the solve communicator.
            // The GPU payload group must exclude a control-only rank.
            CHECK(gpu.work.solves == (gpu.member ? reference.work.solves : 0));
            CHECK(gpu.work.iterations == (gpu.member ? reference.work.iterations : 0));
            CHECK(gpu.work.meanBytes == reference.work.meanBytes);
            CHECK(gpu.work.incrementBytes == reference.work.incrementBytes);
            if (gpu.combined && !gpu.values.empty())
                CHECK(gpu.work.iterations >= 2 * gpu.work.solves);
            CHECK(gpu.points == reference.points);
            CHECK(gpu.diagnostics.queryPoints == reference.diagnostics.queryPoints);
            CHECK(gpu.diagnostics.mapBuilds == reference.diagnostics.mapBuilds);
            CHECK(gpu.diagnostics.remoteValueBytes == reference.diagnostics.remoteValueBytes);
            CHECK(gpu.diagnostics.meanFallbacks == reference.diagnostics.meanFallbacks);
            REQUIRE(gpu.values.size() == reference.values.size());
            double error = 0;
            bool finite = true;
            for (size_t i = 0; i < gpu.values.size(); ++i)
            {
                finite &= std::isfinite(gpu.values[i]) && std::isfinite(reference.values[i]);
                error = std::max(error, std::abs(gpu.values[i] - reference.values[i]) / (1 + std::abs(reference.values[i])));
            }
            CHECK(finite);
            CHECK(error < 2.e-8);
        }
    }
}

TEST_CASE("Resident compact CUDA-aware MPI reductions support in-place and distinct operands")
{
    const auto mpi = CauchyTest::WorldMPI();
    CauchyTest::NonDefaultCUDAStream lane;
    const auto device = lane.Context().device;
    C::NumericalReductions ops(R::CommunicationContext::Duplicate(mpi.comm));
    for (I width : {1, 7})
        for (auto op : {R::Reduction::Sum, R::Reduction::Min, R::Reduction::Max})
            for (bool inPlace : {false, true})
            {
                R::Array<double> input(R::RowLayout::Dense(1, width));
                {
                    auto write = input.Write();
                    for (I i = 0; i < width; ++i)
                        write.View()(0, i) = i + mpi.rank + 1;
                }
                auto src = input.To(device, lane.Context());
                auto dst = inPlace ? src : R::Array<double>(src.Layout(), device);
                const auto binding = ops.Bind(src, dst, op);
                binding->Submit(lane.engine, lane.stream).WaitHost();
                const auto host = dst.To(R::Device::Host(), lane.Context());
                const auto read = host.Read();
                for (I i = 0; i < width; ++i)
                {
                    const double expected = op == R::Reduction::Sum ? mpi.size * (i + 1) + mpi.size * (mpi.size - 1) / 2 : op == R::Reduction::Min ? i + 1
                                                                                                                                                   : i + mpi.size;
                    CHECK(read.View()(0, i) == expected);
                }
            }
}

TEST_CASE("Resident CUDA-aware MPI positivity statistics share fold and publication admission")
{
    const auto mpi = CauchyTest::WorldMPI();
    CauchyTest::NonDefaultCUDAStream lane;
    const auto device = lane.Context().device;
    for (bool checked : {false, true})
        for (I width : {1, 3})
        {
            CAPTURE(checked);
            CAPTURE(width);
            const auto context = R::CommunicationContext::Duplicate(mpi.comm, checked);
            const auto layout = R::RowLayout::Dense(1, width);
            R::Array<I> hostCounts(layout), counts(layout, device), limited(layout, device);
            R::Array<double> hostMinima(layout), minima(layout, device), alpha(layout, device);
            const auto binding = C::NumericalReductions::BindDeviceStatistics(context, counts, limited, minima, alpha);
            for (I pass : {0, 1})
            {
                CAPTURE(pass);
                constexpr I large = I(1) << 53;
                {
                    auto c = hostCounts.Write();
                    auto m = hostMinima.Write();
                    for (I i = 0; i < width; ++i)
                    {
                        c.View()(0, i) = (mpi.rank ? 0 : large) + mpi.rank + i + pass + 1;
                        m.View()(0, i) = 1. / (mpi.rank + i + pass + 2);
                    }
                }
                counts.CopyFrom(hostCounts, lane.Context()).Wait();
                minima.CopyFrom(hostMinima, lane.Context()).Wait();
                blockingStatisticsVotes = postedStatisticsVotes = 0;
                countingStatistics = true;
                binding->Submit(lane.engine, lane.stream).WaitHost();
                countingStatistics = false;
                CHECK(blockingStatisticsVotes.load() == 0);
                CHECK(postedStatisticsVotes.load() == (checked && mpi.size > 1 ? 2 : 0));
                const auto totals = limited.To(R::Device::Host(), lane.Context());
                const auto bounds = alpha.To(R::Device::Host(), lane.Context());
                const auto c = totals.Read();
                const auto m = bounds.Read();
                for (I i = 0; i < width; ++i)
                {
                    CHECK(c.View()(0, i) == large + mpi.size * (i + pass + 1) + I(mpi.size) * (mpi.size - 1) / 2);
                    CHECK(m.View()(0, i) == 1. / (mpi.size + i + pass + 1));
                }
            }
        }
}

TEST_CASE("Resident volume admissibility replaces the whole row using the actual donor index")
{
    CauchyTest::NonDefaultCUDAStream lane;
    const auto device = lane.Context().device;
    const auto equation = C::EquationSystem::Resolve(C::DomainSettings{}.equation);
    const C::AdmissibilityPolicy policy(equation, 1.e-8, 1.e-8, 0, 1.e-8);
    R::Array<I> cells(R::RowLayout::Dense(4, 1));
    R::Array<double> means(R::RowLayout::Dense(2, 5)), samples(R::RowLayout::Dense(4, 5));
    R::Array<unsigned long long> counts(R::RowLayout::Dense(1, 1));
    counts.Write().At(0, 0) = 7;
    {
        auto c = cells.Write();
        auto m = means.Write(), u = samples.Write();
        for (I i = 0; i < 4; ++i)
        {
            c.View()(i, 0) = i % 2;
            for (I j = 0; j < 5; ++j)
            {
                if (i < 2)
                    m.View()(i, j) = j == 0 ? 2 + i : j == 4 ? 8 + i
                                                             : .02 * (i + j);
                u.View()(i, j) = j == 0 ? 1 : j == 4 ? 4
                                                     : .1 * j;
            }
        }
        u.View()(1, 4) = -1;
        u.View()(2, 0) = 1.e-12;
        u.View()(3, 2) = std::numeric_limits<double>::quiet_NaN();
    }
    auto ids = cells.To(device);
    auto donors = means.To(device), values = samples.To(device);
    auto counter = counts.To(device);
    for (int pass : {0, 1})
    {
        CAPTURE(pass);
        R::SubmitArrays(lane.engine, lane.stream, [bounds = policy.View()](auto where, auto indices, auto source, auto target, auto count)
                        { C::CUDA::CheckVolumeRows(where, bounds, indices, source, target, count); }, R::ReadAs<R::FixedRows<1>>(ids), R::ReadAs<R::UniformTableRows>(donors), R::ReadWriteAs<R::UniformTableRows>(values), R::ReadWriteAs<R::FixedRows<1>>(counter));
        lane.stream.Record().WaitHost();
        const auto host = values.To(R::Device::Host());
        const auto read = host.Read(), m = means.Read(), u = samples.Read();
        CHECK(counter.To(R::Device::Host()).Read().View()(0, 0) == 10);
        for (I i = 0; i < 4; ++i)
            for (I j = 0; j < 5; ++j)
                CHECK(read.View()(i, j) == (i ? m.View()(i % 2, j) : u.View()(i, j)));
    }
}

TEST_CASE("Resident static overset matches accepted CPU fields and both donor directions")
{
    const auto mpi = CauchyTest::WorldMPI();
    auto input = T::ImplicitOverset(mpi.size, false, "gradient");
    input["defaults"]["implicit"] = Implicit();
    input["linearCoupling"] = "auto";
    auto &s = input["defaults"];
    bool remote = false;
    SUBCASE("weighted direct P1 gas") { s["numerics"]["positivity"] = true; }
    SUBCASE("independent domain correction") { input["linearCoupling"] = "perDomain"; }
    SUBCASE("transported SA shielding")
    {
        input["time"]["method"] = "ditr";
        for (int i = 1; i < 3; ++i)
            input["domains"][i]["overrides"]["boundaries"]["101"]["kind"] = "noSlipWall";
        s["equation"] = {{"viscosityModel", "constant"}, {"viscosity", .001}, {"transport", "NewtonianFourier"}, {"rans", {{"model", "SA"}, {"viscosityReference", .001}, {"desScale", .65}}}};
        s["initialRANS"] = {{"rhoNuTilde", .1}};
        s["numerics"]["faceFallback"] = false;
        s["numerics"]["viscousGradient"] = "polynomial";
        s["numerics"]["ransCellCenterViscosity"] = true;
        s["numerics"]["ransState"]["referenceConservative"] = s["initialRANS"];
        s["numerics"]["riemann"] = {{"dissipationMode", "DES"}, {"dissipationCoefficient", .2}};
    }
    SUBCASE("frozen Roe dissipation")
    {
        s["numerics"]["flux"] = "Roe";
        s["implicit"]["roeDissipation"] = true;
    }
    SUBCASE("disjoint P2 gas")
    {
        input["domains"] = T::Input(mpi.size, mpi.size > 1, false)["domains"];
        input["treeOverset"]["placement"] = "retain";
        input["treeOverset"]["forceCuts"] = false;
        s["numerics"]["reconstruction"] = "variational";
        s["numerics"]["cfv"] = {{"maxOrder", 2}, {"intOrder", 3}, {"SORInstead", false}};
        s["numerics"]["reconstructionIterations"] = 3;
        remote = mpi.size > 1;
    }
    SUBCASE("connected ACM pressure with two DITR slots")
    {
        ACM(s);
        input["time"]["method"] = "ditr";
        input["domains"][1]["overrides"]["equation"]["acmPressureMean"] = 10.;
    }
    Compare(input, T::Geometry, remote);
}

TEST_CASE("Resident fitted three-dimensional shell supports explicit refresh")
{
    const auto mpi = CauchyTest::WorldMPI();
    auto input = T::ShellInput(mpi.size);
    input["defaults"]["implicit"] = Implicit();
    Compare(input, T::BoxShell, false);
}

TEST_CASE("Resident connected pressure survives a fitted checkpoint")
{
    const auto mpi = CauchyTest::WorldMPI();
    auto input = T::ImplicitOverset(mpi.size, false, "gradient");
    auto &s = input["defaults"];
    ACM(s);
    s["implicit"] = Implicit();
    input["time"]["exactReconstructionRollback"] = true;
    input["output"]["forceZones"] = {101};
    Backend(input, "mpi");
    const auto resolved = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    C::Simulation original(resolved, mpi.comm, T::Geometry);
    CHECK_THROWS_WITH(original.UpdateTreeOverset({}), doctest::Contains("reassembly requires CPU"));
    REQUIRE(original.Advance(1.e-4).accepted);
    int pid = getpid();
    MPI_Bcast(&pid, 1, MPI_INT, 0, mpi.comm);
    const auto path = (std::filesystem::temp_directory_path() / ("cauchy-static-gpu-" + std::to_string(pid) + ".h5")).string();
    original.WriteCheckpoint(path, true);
    // Zone 101 is present only on the fitted bodies. Preparing a snapshot
    // must retain the device placement of both Cartesian and FG masks.
    for (const auto i : original.Placement().LocalDomains())
    {
        const auto values = original.GetDomain(i).Diagnostics(resolved.Domains()[i].settings, {101});
        CHECK(std::isfinite(values[5]));
        if (!i)
            CHECK(values[5] == 0.);
    }
    original.WriteVisualization(path + ".parts/view");
    C::Simulation resumed(resolved, mpi.comm, T::Geometry);
    resumed.ReadCheckpoint(path);
    {
        // One receiver cannot publish. No other domain may advance its
        // accepted state, and the next trial must agree with the restart.
        CauchyTest::NonDefaultCUDAStream lane;
        std::optional<R::Array<double>::ReadLease> held;
        if (!mpi.rank)
            held.emplace(original.GetDomain(1).Dofs().CoupledField().Owned().Read(lane.Context()));
        CHECK_THROWS((void)original.Advance(1.e-4));
        CHECK(original.Step() == 1);
    }
    for (int step = 0; step < 2; ++step)
    {
        if (step)
        {
            REQUIRE(original.Advance(1.e-4).accepted);
            REQUIRE(resumed.Advance(1.e-4).accepted);
        }
        const auto a = Observe(original, true), b = Observe(resumed, true);
        REQUIRE(a.size() == b.size());
        double error = 0.;
        for (size_t i = 0; i < a.size(); ++i)
            error = std::max(error, std::abs(a[i] - b[i]));
        CHECK(error < 1.e-10);
    }
    MPI_Barrier(mpi.comm);
    if (!mpi.rank)
    {
        std::filesystem::remove(path);
        std::filesystem::remove_all(path + ".parts");
    }
}

TEST_CASE("Resident nonmatching patches advance in the canonical implicit solver")
{
    const auto mpi = CauchyTest::WorldMPI();
    const auto last = mpi.size - 1;
    C::Json input = {{"domains", C::Json::array({{{"name", "outer"}, {"ranks", {0}}}, {{"name", "disk"}, {"ranks", {last}}}})},
                     {"time", {{"method", "bdf1"}}},
                     {"linearCoupling", "auto"}};
    auto &s = input["defaults"];
    s["mesh"]["dimension"] = 2;
    s["implicit"] = Implicit();
    s["numerics"] = {{"reconstruction", "gradient"}, {"positivity", false}, {"limiter", "none"}};
    ACM(s);
    s["boundaries"]["101"]["kind"] = "interface";
    input["domains"][0]["overrides"]["boundaries"]["102"]["kind"] = "slipWall";
    input["domains"][1]["overrides"]["initialState"] = {{"type", "primUP"}, {"state", {.05, 0., 0., -1.99}}};
    input["interfaces"] = C::Json::array();
    for (bool reverse : {false, true})
        input["interfaces"].push_back({{"donor", reverse ? "disk" : "outer"}, {"receiver", reverse ? "outer" : "disk"}, {"donorZone", 101}, {"receiverZone", 101}, {"maxGap", .03}, {"refreshCadence", "nonlinearIteration"}});
    bool remote = false;
    SUBCASE("disjoint") { remote = mpi.size > 1; }
    SUBCASE("control rank without a local domain") { input["domains"][1]["ranks"] = {0}; }
    SUBCASE("shared membership")
    {
        if (last)
            input["domains"][0]["ranks"] = {last, 0};
    }
    Compare(input, [](I domain, const auto &, const auto &comm)
            { return CauchyTest::VortexPatch(comm, domain == 1, 8, 20, CauchyTest::VortexPointDistribution::JitteredGrid, false); }, remote);
}

TEST_CASE("Resident AmgX keeps directed combined rows and remote correction halos")
{
    if (!DNDS::Algebra::AmgXPreconditioner::Available())
        return;
    const auto mpi = CauchyTest::WorldMPI();
    auto input = T::ImplicitOverset(mpi.size, false, "gradient");
    input["linearCoupling"] = "auto";
    bool combined = true;
    std::string storage = "native";
    SUBCASE("combined native") {}
    SUBCASE("combined upload") { storage = "upload"; }
    SUBCASE("per-domain comparison")
    {
        input["linearCoupling"] = "perDomain";
        combined = false;
    }
    SUBCASE("combined separated foregrounds")
    {
        input["domains"] = T::Input(mpi.size, mpi.size > 1, false)["domains"];
        input["treeOverset"]["placement"] = "retain";
        input["treeOverset"]["forceCuts"] = false;
    }
    auto &defaults = input["defaults"];
    defaults["implicit"] = Implicit();
    auto &linear = defaults["implicit"]["linear"];
    linear["method"] = "amgx";
    linear["matrixStorage"] = {{"indices", "int32"}, {"amgxStorage", storage}};
    std::vector<double> first;
    for (const std::string provider : {"mpi", "nccl"})
    {
        if (provider == "nccl" && !R::NCCLTransferProvider::Available())
            continue;
        CAPTURE(provider);
        const auto gpu = Solve(input, provider, T::Geometry);
        REQUIRE(gpu.combined == combined);
        CHECK(gpu.change > 1.e-12);
        if (combined)
        {
            CHECK(gpu.work.solves > 0);
            CHECK(gpu.work.iterations == 2 * gpu.work.solves);
            if (mpi.size > 1)
            {
                CHECK(gpu.work.meanBytes > 0);
                CHECK(gpu.work.incrementBytes > 0);
            }
        }
        if (first.empty())
            first = gpu.values;
        REQUIRE(first.size() == gpu.values.size());
        double delta = 0;
        for (size_t j = 0; j < first.size(); ++j)
            delta = std::max(delta, std::abs(first[j] - gpu.values[j]));
        CHECK(std::all_of(gpu.values.begin(), gpu.values.end(), [](double x)
                          { return std::isfinite(x); }));
        CHECK(delta < 2.e-8);
    }
}

TEST_CASE("Resident stationary wall traces and physical loads agree with CPU")
{
    bool gas = false, model = false, lvr = false, adaptive = false, roe = false;
    int order = 0, notch = 0;
    SUBCASE("ACM direct") {}
    SUBCASE("ACM P1") { order = 1; }
    SUBCASE("ACM P2") { order = 2; }
    SUBCASE("ACM P3") { order = 3; }
    SUBCASE("gas isothermal") { gas = true; }
    // A mean-dependent solver exercises the exterior mean as well as the
    // two face traces. A face-only Rusanov comparison misses mixed-order means.
    SUBCASE("gas isothermal Roe mean pair") { gas = roe = true; }
    SUBCASE("gas slip")
    {
        gas = true;
        order = 1;
    }
    SUBCASE("gas adiabatic")
    {
        gas = true;
        order = 2;
    }
    SUBCASE("gas LVR v3")
    {
        gas = lvr = true;
        order = 2;
    }
    SUBCASE("gas P3 isothermal")
    {
        gas = true;
        order = 3;
    }
    SUBCASE("equilibrium columns") { gas = model = true; }
    SUBCASE("adaptive columns with LVR")
    {
        gas = model = adaptive = lvr = roe = true;
        order = 2;
    }
    SUBCASE("reentrant slot") { notch = 2; }
    SUBCASE("reentrant extrusion") { notch = 3; }
    C::DomainSettings s;
    s.mesh.kind = "cartesian";
    auto &m = s.mesh.cartesian;
    m.side = 4;
    m.origin = {-2, -2, 0};
    m.baseSize = .25;
    m.boundaryZones = {3, 4, 3, 3, 0, 0};
    m.solids.push_back({0, 2, {}});
    m.solids[0].region.radius = .5;
    m.solids[0].region.center = {.41, .025, 0};
    m.sizeRegions.push_back({});
    m.sizeRegions[0].region.center = m.solids[0].region.center;
    m.sizeRegions[0].region.radius = .8;
    m.sizeRegions[0].size = .125;
    std::optional<BoundaryWallTest::Fixture> fixture;
    if (notch)
    {
        s.mesh.dimension = notch;
        fixture.emplace(CauchyTest::WorldMPI(), notch, std::vector<BoundaryWallTest::Box>{{{0, 0, 0}, {5, 5, 2}}}, false, 0, 5);
        m.solids.clear();
        m.sizeRegions.clear();
        m.side = 8;
        m.origin = {-1, -1, notch == 3 ? -1. : 0.};
        m.baseSize = 1.;
        if (notch == 3)
            m.boundaryZones = {3, 4, 3, 3, 3, 3};
        m.wall.file = fixture->path;
        m.wall.bodies.push_back({23, 2, "notched", {{-1, "Box0"}}, .25, 0.});
        m.wall.maximumFacetsPerRound = 64;
    }
    s.immersedWall.enabled = true;
    s.boundaries["2"].kind = "noSlipWall";
    s.numerics.reconstruction = order ? "variational" : "gradient";
    if (roe)
        s.numerics.flux = "Roe_M9";
    s.numerics.limiter = s.numerics.p1Limiter = "none";
    s.numerics.positivity = s.numerics.faceFallback = false;
    s.numerics.viscousGradient = "polynomial";
    s.numerics.reconstructionIterations = 4;
    if (lvr)
    {
        s.numerics.limiter = "LVR";
        s.numerics.p1Limiter = "Barth";
        s.numerics.limitedVR = DNDS::CFV::LimitedVRSettings::ForVariant("v3");
    }
    s.execution.overlap = !model;
    if (order)
    {
        s.numerics.cfv.maxOrder = order;
        s.numerics.cfv.intOrder = order == 3 ? 5 : 3;
        s.numerics.cfv.SORInstead = false;
    }
    if (!gas)
    {
        s.equation.system = "incompressibleACM";
        s.equation.eos = "none";
        s.equation.transport = "Newtonian";
        s.equation.viscosity = .05;
        s.equation.acmBeta2 = 4;
        s.equation.referenceScales = {{"rho0", 1}, {"U0", 1}, {"L0", 1}, {"T0", 1}};
        s.initialState = {{"type", "primUP"}, {"state", {.05, 0., 0., 0.}}};
        s.boundaries["3"].kind = "velocityInlet";
        s.boundaries["4"].kind = "pressureOutlet";
        s.boundaries["3"].state = s.boundaries["4"].state = s.initialState;
    }
    else
    {
        s.initialState = nullptr;
        s.initialPrimitive = {1, .05, 0, 0, 1};
        for (auto zone : {"3", "4"})
        {
            s.boundaries[zone].kind = "farfield";
            s.boundaries[zone].primitive = s.initialPrimitive;
        }
        if (order == 1)
            s.boundaries["2"].kind = "slipWall";
        else
        {
            s.equation.transport = "NewtonianFourier";
            s.equation.viscosity = .0001;
            if (order != 2 || adaptive)
            {
                s.boundaries["2"].thermal = "isothermal";
                s.boundaries["2"].temperature = .95;
            }
        }
        if (model)
        {
            auto &wall = s.numerics.wallModel;
            wall.eta = wall.lambda = 0;
            wall.search.enabled = true;
            wall.search.minHeight = .12;
            wall.search.maxHeight = .68;
            wall.search.stations = 5;
            wall.search.zones = {2};
            if (adaptive)
            {
                wall.eta.reset();
                wall.referenceLength = 40;
                wall.search.minHeight /= wall.referenceLength;
                wall.search.maxHeight /= wall.referenceLength;
                wall.search.maxCenterOffset = .2 / wall.referenceLength;
            }
        }
    }
    C::Json input = {{"defaults", s}, {"time", {{"method", "bdf1"}}}};
    input["defaults"]["implicit"] = Implicit();
    Compare(input, C::Simulation::MeshFactory{}, false);
}

TEST_CASE("Resident fitted wall placement reuses station routes and refreshes donor values")
{
    const auto mpi = CauchyTest::WorldMPI();
    const auto mesh = CFVTest::CartesianHexes(mpi, 4);
    for (bool mixed : {false, true})
    {
        CAPTURE(mixed);
        auto settings = FittedWallTest::Settings();
        settings.execution.communication = "mpi-direct";
        settings.execution.nonlinearReduction = "mpi";
        auto &wall = settings.numerics.wallModel;
        if (mixed)
        {
            wall.eta.reset();
            wall.lambda.reset();
        }
        else
            wall.eta = wall.lambda = 0;

        const auto equation = C::EquationSystem::Resolve(settings.equation);
        const C::FiniteVolume host(mesh, settings, equation);
        std::array<std::vector<double>, 2> expected;
        for (bool resident : {false, true})
        {
            CAPTURE(resident);
            auto execution = settings.execution;
            execution.device = resident ? "cuda" : "cpu";
            C::DomainExecutionContext context(execution);
            const auto device = resident ? R::Device::CUDA(0) : R::Device::Host();
            const R::ExecutionContext copy{device, nullptr};
            blockingStatisticsVotes = postedStatisticsVotes = 0;
            countingStatistics = true;
            const auto plan = resident ? host.Placed(device, copy) : host;
            countingStatistics = false;
            CHECK(blockingStatisticsVotes.load() == 0);
            CHECK(postedStatisticsVotes.load() == 0);
            auto state = C::EquationDofs::Coupled(equation.Schema(), plan.Metrics().BuildField(5));
            auto residual = C::EquationDofOperations::NewVector(state);
            auto reconstruction = plan.BuildReconstructionState(state);
            auto work = plan.BuildWorkspace(state, {}, C::FiniteVolume::WorkspaceOptions(C::FiniteVolume::RHSKernelPolicy::Auto, true));
            CHECK(bool(work->WallBinding()) == (mpi.size > 1));
            for (int pass = 0; pass < 2; ++pass)
            {
                CAPTURE(pass);
                auto values = host.Metrics().BuildField(5);
                {
                    auto write = values.Owned().Write();
                    for (I cell = 0; cell < write.View().RowCount(); ++cell)
                    {
                        const auto mean = equation.Gas().Conservative({1., 0., .4 - .03 * pass + .001 * mpi.rank, 0., .084});
                        for (int j = 0; j < 5; ++j)
                            write.View()(cell, j) = mean[j];
                    }
                }
                state.CoupledField().Owned().CopyFrom(values.Owned(), copy).Wait();
                plan.Evaluate(state, residual, *reconstruction, *work, context.Engine(), context.ComputeStream());
                context.Engine().Synchronize();
                const auto loads = plan.LastBoundaryFluxIntegrals(*work, {7}, context.ComputeStream());
                REQUIRE(loads.size() == 1);
                REQUIRE(loads[0].flux.size() == 5);
                auto observed = loads[0].flux;
                const auto rhs = residual.CoupledField().Owned().To(R::Device::Host());
                const auto read = rhs.Read();
                for (I cell = 0; cell < rhs.RowCount(); ++cell)
                    for (int j = 0; j < 5; ++j)
                        observed.push_back(read.View()(cell, j));
                if (!resident)
                    expected[pass] = std::move(observed);
                else
                {
                    REQUIRE(observed.size() == expected[pass].size());
                    for (size_t i = 0; i < observed.size(); ++i)
                        CHECK(observed[i] == doctest::Approx(expected[pass][i]).epsilon(2e-9).scale(1));
                }
            }
        }
        CHECK(expected[0] != expected[1]);
    }
}
