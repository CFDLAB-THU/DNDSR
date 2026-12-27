#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Cauchy/Core/Domain.hpp"
#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Core/HistoryBatch.hpp"
#include "Cauchy/IO/OutputStaging.hpp"
#include "Cauchy/IO/StateArchive.hpp"
#include "Cauchy/IO/CheckpointMetadata.hpp"
#include "Cauchy/IO/AsyncOutput.hpp"
#include "Cauchy/IO/TemporalStatistics.hpp"
#include "Cauchy/IO/BoundaryOutputPlan.hpp"
#include "Cauchy/IO/OutputCoordinator.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"
#include "Physics/Thermodynamics/ConservativeConversion.hpp"
#include "CartesianFixture.hpp"
#include "../CFV/ReconstructionFixture.hpp"
#include "../Geom/InterfaceFixture.hpp"
#include "Geom/IO/NativeMeshArchive.hpp"
#include "Geom/Transition/NativeMeshTransition.hpp"
#include "DNDS/Runtime/Array/ArrayIO.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include <hdf5.h>
#include <filesystem>
#include <unistd.h>
#include <limits>
#include <fstream>
#include <sstream>

namespace C = DNDS::Cauchy;
namespace R = DNDS::Runtime;
static DNDS::MPIInfo mpi;
namespace
{
    std::string Path(const std::string &label)
    {
        int pid = int(getpid());
        MPI_Bcast(&pid, 1, MPI_INT, 0, mpi.comm);
        return (std::filesystem::temp_directory_path() / (label + std::to_string(pid) + ".h5")).string();
    }
    C::FlowState Wave(const C::Domain &domain, DNDS::index iCell)
    {
        const auto point = domain.Discretization().Metrics().GetCellCent(iCell);
        return domain.Equation().Gas().Conservative({1 + .05 * std::sin(6.283185307179586 * (point[0] + point[1])), .3, -.1, .2, 1});
    }
    void Initialize(C::Domain &domain)
    {
        auto write = domain.Dofs().CoupledField().Owned().Write();
        for (DNDS::index iCell = 0; iCell < domain.Discretization().Metrics().NumCell(); ++iCell)
        {
            const auto value = Wave(domain, iCell);
            for (int j = 0; j < 5; ++j)
                write.View<R::UniformTableRows>()(iCell, j) = value[j];
        }
    }
    void CompareEquation(const C::EquationDofs &a, const C::EquationDofs &b, double tolerance = 0)
    {
        const auto left = a.ReadOwned(), right = b.ReadOwned();
        for (DNDS::index iBlock = 0; iBlock < a.BlockNumber(); ++iBlock)
            for (DNDS::index iCell = 0; iCell < left.Block(iBlock).owned.RowCount(); ++iCell)
                for (DNDS::index j = 0; j < left.Block(iBlock).ComponentNumber(); ++j)
                    if (tolerance == 0)
                        CHECK(left.Block(iBlock)(iCell, j) == right.Block(iBlock)(iCell, j));
                    else
                        CHECK(left.Block(iBlock)(iCell, j) == doctest::Approx(right.Block(iBlock)(iCell, j)).epsilon(tolerance));
    }
    template <class T>
    std::vector<T> ReadVTKField(const std::string &path, const std::string &field, hid_t type)
    {
        const auto file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        REQUIRE(file >= 0);
        const auto dataset = H5Dopen(file, ("VTKHDF/" + field).c_str(), H5P_DEFAULT);
        REQUIRE(dataset >= 0);
        const auto space = H5Dget_space(dataset);
        const auto count = H5Sget_simple_extent_npoints(space);
        REQUIRE(count >= 0);
        std::vector<T> rows(static_cast<size_t>(count));
        if (count)
            REQUIRE(H5Dread(dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, rows.data()) >= 0);
        H5Sclose(space);
        H5Dclose(dataset);
        H5Fclose(file);
        return rows;
    }
    void Remove(const std::vector<std::string> &paths)
    {
        MPI_Barrier(mpi.comm);
        if (mpi.rank == 0)
            for (const auto &path : paths)
                CHECK(std::filesystem::remove(path));
        MPI_Barrier(mpi.comm);
    }
}

TEST_CASE("Checkpoint staging excludes competing trial writers until commit or abandonment")
{
    const auto a = Path("cauchy-claim-a-"), b = Path("cauchy-claim-b-");
    const auto mesh = CauchyTest::PeriodicQuads(mpi, 4);
    C::DomainSettings settings;
    C::TimeSettings time;
    time.method = "bdf2";
    settings.implicit.iterations = settings.implicit.minIterations = 2;
    C::Domain source("claim", mesh, settings, time), target("claim", mesh, settings, time);
    Initialize(source);
    const C::Json config{{"test", "checkpoint claim"}};
    REQUIRE(source.Advance(.001).accepted);
    source.WriteCheckpoint(a, config);
    target.WriteCheckpoint(b, config);
    if (mpi.size > 1)
    {
        // Direct staging does not pass through the simulation manifest.
        // Reject inconsistent file and dataset choices before opening HDF5.
        CHECK_THROWS(target.PrepareCheckpoint(mpi.rank ? a : b, config));
        CHECK_THROWS(target.PrepareCheckpoint(a, config, mpi.rank ? C::CheckpointLoadMode::Resume : C::CheckpointLoadMode::MeansOnly));
        CHECK_THROWS(target.ReadCheckpoint(mpi.rank ? b : a, config));
    }
    {
        auto abandoned = target.PrepareCheckpoint(b, config);
        CHECK_THROWS(target.PrepareCheckpoint(a, config));
    }
    auto prepared = target.PrepareCheckpoint(a, config);
    auto candidate = std::move(prepared);
    {
        auto independent = source.PrepareCheckpoint(b, config);
        CHECK_THROWS(target.PrepareCheckpoint(b, config));
        CHECK_THROWS(target.Residual());
        CHECK_THROWS((void)target.PrepareStep(.001));
        std::optional<R::Array<double>::ReadLease> pin;
        if (mpi.rank == 0)
            pin.emplace(target.Dofs().CoupledField().Owned().Read());
        CHECK_THROWS(target.ReserveCheckpoint(candidate));
    }
    CHECK_THROWS(target.Residual());
    target.ReserveCheckpoint(candidate);
    target.CommitCheckpoint(candidate);
    CHECK(target.Time() == source.Time());
    CHECK(target.Epoch().acceptedStep == source.Epoch().acceptedStep);
    CompareEquation(target.Dofs(), source.Dofs());
    REQUIRE(target.Advance(.001).accepted);
    REQUIRE(source.Advance(.001).accepted);
    CompareEquation(target.Dofs(), source.Dofs());
    Remove({a, b});
}

TEST_CASE("Accepted boundary output observes SSPRK endpoints after rollback, writes and restart")
{
    C::DomainSettings settings;
    settings.mesh.dimension = 3;
    settings.boundaries["7"].kind = "slipWall";
    settings.boundaryFacialFluxes = true;
    settings.numerics.reconstruction = "constant";
    C::TimeSettings time;
    time.method = "ssprk3";
    C::Domain domain("flux", CFVTest::CartesianHexes(mpi, 3), settings, time);
    Initialize(domain);
    const auto config = C::Json::object();
    const auto restart = Path("cauchy-flux-source-");
    domain.WriteCheckpoint(restart, config);
    auto io = R::CommunicationContext::Duplicate(mpi.comm);
    const auto checkOutput = [&](const C::PreparedVisualization &frame, bool flux, double rhsTime = 0)
    {
        const auto prefix = Path("cauchy-flux-observation-");
        frame.Write(prefix, io);
        const auto boundary = prefix + "_bnd.vtkhdf";
        const auto file = H5Fopen(boundary.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        REQUIRE(file >= 0);
        for (const auto *name : {"CellData/force_tangential", "CellData/flux_rhoE_facial", "FieldData/flux_evaluation_time"})
            CHECK(H5Lexists(file, (std::string("VTKHDF/") + name).c_str(), H5P_DEFAULT) == int(flux));
        H5Fclose(file);
        if (flux)
        {
            CHECK(ReadVTKField<double>(boundary, "FieldData/flux_evaluation_time", H5T_NATIVE_DOUBLE).at(0) == doctest::Approx(rhsTime));
            CHECK(ReadVTKField<int>(boundary, "FieldData/flux_stage", H5T_NATIVE_INT).at(0) == 0);
        }
        Remove({prefix + ".vtkhdf", boundary});
    };
    domain.Residual();
    checkOutput(domain.PrepareVisualization(0), true);
    constexpr double dt = .001;
    REQUIRE(domain.BeginStep(dt).accepted);
    domain.PrepareGroup();
    REQUIRE(domain.ApplyExplicitGroup().accepted);
    REQUIRE(domain.CompleteGroup().accepted);
    CHECK_THROWS(domain.Residual());
    CHECK_THROWS(domain.PrepareCheckpoint(restart, config));
    checkOutput(domain.PrepareVisualization(0), false);
    domain.DiscardStep();
    CHECK(domain.MeasureBoundaryFluxes({7}).size() == 1);
    checkOutput(domain.PrepareVisualization(0), true);
    domain.Residual();
    REQUIRE(domain.PrepareStep(dt).accepted);
    CHECK_THROWS(domain.Residual());
    domain.CommitStep();
    auto accepted = domain.PrepareVisualization(0);
    {
        auto write = domain.Dofs().WriteOwned();
        write.CancelUnmodified();
    }
    checkOutput(domain.PrepareVisualization(0), true, dt);
    domain.ReadCheckpoint(restart, config);
    checkOutput(domain.PrepareVisualization(0), true);
    checkOutput(accepted, true, dt);
    Remove({restart});
}

TEST_CASE("Endpoint flux matches an independent evaluation and preserves SSPRK evolution")
{
    C::DomainSettings s;
    s.mesh.dimension = 3;
    auto &bc = s.boundaries["7"];
    bc.kind = "analytic";
    bc.profile.kind = "isentropicVortex";
    bc.profile.strength = .2;
    bc.profile.period = 10;
    bc.primitive = {1., .4, .2, 0., 1.};
    s.boundaryFacialFluxes = true;
    s.numerics.reconstruction = "gradient";
    s.numerics.p1Limiter = "Barth";
    SUBCASE("direct P1") {}
    SUBCASE("frozen LVR v3")
    {
        s.numerics.reconstruction = "variational";
        s.numerics.cfv.maxOrder = 2;
        s.numerics.cfv.intOrder = 3;
        s.numerics.cfv.SORInstead = false;
        s.numerics.limiter = "LVR";
        s.numerics.limitedVR = DNDS::CFV::LimitedVRSettings::ForVariant("v3");
    }
    C::TimeSettings time;
    time.method = "ssprk3";
    C::Domain observed("observed", CFVTest::CartesianHexes(mpi, 3), s, time);
    C::Domain control("control", CFVTest::CartesianHexes(mpi, 3), s, time);
    Initialize(observed);
    Initialize(control);
    constexpr double dt = .001;
    REQUIRE(observed.Advance(dt).accepted);
    REQUIRE(control.Advance(dt).accepted);
    const auto diagnostics = observed.Diagnostics(s, {});
    {
        const auto snapshot = observed.CaptureStateSnapshot(true);
        if (s.numerics.limiter == "LVR")
        {
            REQUIRE(snapshot.Reconstruction());
            REQUIRE(snapshot.LimitedVRHistory());
        }
        const auto flux = observed.MeasureBoundaryFluxes({7});
        REQUIRE(flux.size() == 1);
        REQUIRE(observed.VisualizationFluxOrigin(false));
        CHECK(observed.VisualizationFluxOrigin(false)->evaluationTime == dt);
        CHECK(observed.MeasureBoundaryFluxes({7}).front().flux == flux.front().flux);
        CHECK(observed.Diagnostics(s, {}) == diagnostics);
        CompareEquation(observed.Dofs(), control.Dofs());
        if (s.numerics.reconstruction == "gradient")
        {
            control.Residual();
            const auto reference = control.MeasureBoundaryFluxes({7});
            REQUIRE(reference.size() == 1);
            CHECK(reference.front().flux == flux.front().flux);
        }
    }
    REQUIRE(observed.Advance(dt).accepted);
    REQUIRE(control.Advance(dt).accepted);
    CompareEquation(observed.Dofs(), control.Dofs());
}

TEST_CASE("Endpoint flux follows same-time interface replacements and one-rank writes")
{
    C::DomainSettings s;
    s.mesh.dimension = 3;
    s.numerics.reconstruction = "constant";
    s.numerics.flux = "rusanov";
    s.boundaries["7"].kind = "interface";
    s.boundaryFacialFluxes = true;
    C::Domain domain("endpoint", CFVTest::CartesianHexes(mpi, 3), s);
    Initialize(domain);
    const auto &fv = domain.Discretization();
    const auto bind = [&](double rho)
    {
        auto input = fv.BuildBoundaryInputs();
        const auto state = domain.Equation().Gas().Conservative({rho, .3, -.1, .2, 1.});
        for (auto *section : {&input.FaceCenterValues(), &input.QuadratureValues()})
        {
            auto write = section->WriteOwned();
            auto rows = write.Block("flow");
            for (DNDS::index i = 0; i < rows.RowCount(); ++i)
                for (int j = 0; j < 5; ++j)
                    rows(i, j) = state[j];
        }
        fv.PublishBoundaryInputs(input, domain.Time());
        domain.BindInterfaceInputs(input);
        return input;
    };
    const auto packet = bind(1.);
    const auto first = domain.MeasureBoundaryFluxes({7});
    REQUIRE(first.size() == 1);
    domain.BindInterfaceInputs(packet);
    CHECK(domain.VisualizationFluxOrigin(false).has_value());
    const auto replacement = bind(1.5);
    CHECK_FALSE(domain.VisualizationFluxOrigin(false));
    const auto next = domain.MeasureBoundaryFluxes({7});
    REQUIRE(next.size() == 1);
    CHECK(next[0].flux != first[0].flux);
    if (mpi.rank == 0)
    {
        auto write = domain.Dofs().CoupledField().Owned().Write();
        for (DNDS::index i = 0; i < write.View().RowCount(); ++i)
            write.View()(i, 4) += .5;
    }
    const auto changed = domain.MeasureBoundaryFluxes({7});
    REQUIRE(changed.size() == 1);
    CHECK(domain.VisualizationFluxOrigin(false).has_value());
    CHECK(changed[0].flux != next[0].flux);
    domain.Residual();
    CHECK(changed[0].flux == domain.MeasureBoundaryFluxes({7}).front().flux);
}

TEST_CASE("Modeled-wall exact restart preserves the projected time input independently of accepted means")
{
    const auto mesh = CFVTest::CartesianHexes(mpi, 2, true);
    mesh->BuildNodeWallDist([](auto zone)
                            { return zone == 8; });
    C::DomainSettings settings;
    settings.mesh.dimension = 3;
    settings.equation.transport = "NewtonianFourier";
    settings.equation.viscosity = .001;
    settings.equation.rans.model = "SA";
    settings.equation.rans.viscosityReference = .01;
    settings.numerics.reconstruction = "constant";
    settings.numerics.faceFallback = false;
    settings.numerics.viscousGradient = "polynomial";
    settings.initialState = {{"type", "primRhoP"}, {"state", {1., 1., 0., 0., 1., .02}}};
    settings.boundaries["7"].kind = "extrapolate";
    auto &wall = settings.boundaries["8"];
    wall.kind = "noSlipWall";
    wall.wallFunction = "nicholsNelson";
    wall.thermal = "isothermal";
    wall.temperature = .9;
    settings.implicit.iterations = settings.implicit.minIterations = 2;
    C::OutputSettings output;
    output.implicit.exactCheckpoint = true;
    const C::Json config{{"test", "projected initial"}, {"output", output}};
    for (const std::string method : {"bdf2", "esdirk3", "ditr"})
    {
        CAPTURE(method);
        C::TimeSettings time;
        time.method = method;
        C::Domain direct("wall", mesh, settings, time), resumed("wall", mesh, settings, time);
        const auto path = Path("cauchy-wall-internal-");
        {
            auto means = direct.Dofs().WriteOwned();
            const auto sa = means.Block("rans");
            for (DNDS::index cell = 0; cell < sa.RowCount(); ++cell)
                sa(cell, 0) = .02;
        }
        bool written = false;
        direct.SetQuiescentObserver([&](const C::NonlinearSolveState &cursor)
                                    {
            if (!written && !cursor.terminal)
            {
                direct.WriteInternalCheckpoint(path, config, cursor);
                written = true;
            } });
        constexpr double dt = 1.e-4;
        REQUIRE(direct.Advance(dt).accepted);
        REQUIRE(written);
        DNDS::Serializer::SerializerH5 file(mpi);
        file.OpenFile(path, true);
        std::string metadata;
        file.ReadString("metadata_json", metadata);
        file.CloseFile();
        const auto stored = C::Json::parse(metadata).at("time_state");
        CHECK_FALSE(stored.at("initial_from_accepted").get<bool>());
        int initials = 0;
        for (const auto &field : stored.at("payloads"))
            if (field.at("name") == (method == "ditr" ? "ditr_initial" : "time_initial"))
                ++initials;
        CHECK(initials == 1);
        resumed.ReadCheckpoint(path, config);
        CHECK_THROWS(resumed.Residual());
        REQUIRE(resumed.Advance(dt).accepted);
        CompareEquation(direct.Dofs(), resumed.Dofs(), 2e-13);
        if (method == "bdf2")
        {
            auto a = direct.CaptureStateSnapshot(false), b = resumed.CaptureStateSnapshot(false);
            REQUIRE(a.PreviousState());
            REQUIRE(b.PreviousState());
            CompareEquation(*a.PreviousState(), *b.PreviousState());
        }
        REQUIRE(direct.Advance(dt).accepted);
        REQUIRE(resumed.Advance(dt).accepted);
        CompareEquation(direct.Dofs(), resumed.Dofs(), 2e-13);
        Remove({path});
    }
}

TEST_CASE("Accepted domain snapshots pin one immutable mean generation")
{
    C::DomainSettings settings;
    C::Domain domain("snapshot", CauchyTest::PeriodicQuads(mpi, 3), settings);
    {
        const auto snapshot = domain.CaptureStateSnapshot();
        const auto retained = snapshot;
        CHECK(snapshot.Name() == "snapshot");
        CHECK(snapshot.Time() == doctest::Approx(0));
        CHECK(snapshot.Epoch().acceptedStep == 0);
        CHECK(snapshot.Means().ComponentNumber() == domain.Dofs().ComponentNumber());
        CHECK_FALSE(snapshot.Reconstruction());
        CHECK_THROWS(domain.Dofs().WriteOwned());
        CHECK(retained.Means().PhysicalField(0).Owned().SharedStorage() ==
              snapshot.Means().PhysicalField(0).Owned().SharedStorage());
    }
    auto write = domain.Dofs().WriteOwned();
    write.CancelUnmodified();
}
TEST_CASE("Prepared checkpoint owns its fields metadata and communicator beyond the domain")
{
    const auto path = Path("cauchy-prepared-");
    C::DomainSettings settings;
    std::optional<C::PreparedCheckpoint> prepared;
    R::Array<DNDS::real> expected;
    {
        C::Domain source("prepared", CauchyTest::PeriodicQuads(mpi, 3), settings);
        Initialize(source);
        expected = source.Dofs().CoupledField().Owned().Clone();
        auto io = R::CommunicationContext::Duplicate(source.Discretization().Metrics().Communicator());
        prepared.emplace(source.PrepareCheckpoint(io));
        CHECK(prepared->Detached());
        io.reset();
        auto write = source.Dofs().WriteOwned();
        const auto flow = write.Block("flow");
        for (DNDS::index iCell = 0; iCell < flow.RowCount(); ++iCell)
            flow(iCell, 0) = 99;
    }
    prepared->Write(path, C::Json::object());
    C::Domain restored("prepared", CauchyTest::PeriodicQuads(mpi, 3), settings);
    restored.ReadCheckpoint(path, C::Json::object());
    const auto a = expected.Read(), b = restored.Dofs().CoupledField().Owned().Read();
    for (DNDS::index iCell = 0; iCell < expected.RowCount(); ++iCell)
        for (DNDS::index j = 0; j < 5; ++j)
            CHECK(a.View()(iCell, j) == b.View()(iCell, j));
    prepared.reset();
    Remove({path});
}
TEST_CASE("Checkpoint capture admits every domain before opening a child and retries after a local lease conflict")
{
    // Two disjoint groups at np2. At np4 rank 1 owns both groups and rank 3
    // owns neither. The isolated writer on the last group rejects both files.
    const int writer = std::min(2, mpi.size - 1);
    std::vector<int> first{0}, second{writer};
    if (mpi.size >= 3)
    {
        first.insert(first.begin(), 1);
        second.push_back(1);
    }
    const C::Json input{
        {"domains", C::Json::array({{{"name", "a"}, {"ranks", first}},
                                    {{"name", "b"}, {"ranks", second}, {"overrides", {{"numerics", {{"reconstruction", "constant"}}}}}}})},
        {"defaults", {{"numerics", {{"reconstruction", "variational"}, {"limiter", "none"}, {"reconstructionIterations", 2}, {"cfv", {{"maxOrder", 2}}}}}}},
        {"output", {{"checkpointFullMesh", true}}}};
    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    const auto factory = [](DNDS::index id, const auto &, const auto &comm)
    { return CauchyTest::PeriodicQuads(comm, 3 + id); };
    C::Simulation simulation(config, mpi.comm, factory);
    for (auto id : simulation.Placement().LocalDomains())
        Initialize(simulation.GetDomain(id));
    const auto path = Path("cauchy-capture-round-");
    const auto generations = path + ".parts";
    simulation.WriteCheckpoint(path, true);
    {
        std::optional<R::Array<double>::WriteLease> held;
        if (mpi.rank == writer)
            held.emplace(simulation.GetDomain(1).Dofs().CoupledField().Owned().Write());
        CHECK_THROWS(simulation.WriteCheckpoint(path, true));
        if (held)
            held->CancelUnmodified();
    }
    if (mpi.rank == 0)
        CHECK(std::distance(std::filesystem::directory_iterator(generations), std::filesystem::directory_iterator{}) == 1);
    C::Simulation restored(config, mpi.comm, factory);
    restored.ReadCheckpoint(path);
    for (auto id : simulation.Placement().LocalDomains())
        CompareEquation(restored.GetDomain(id).Dofs(), simulation.GetDomain(id).Dofs());
    simulation.WriteCheckpoint(path, true);
    Remove({path});
    if (mpi.rank == 0)
        CHECK(std::filesystem::remove_all(generations) > 0);
}

TEST_CASE("Full native mesh is recoverable and coordinate validation can be disabled independently")
{
    const auto path = Path("cauchy-full-mesh-");
    C::DomainSettings settings;
    settings.checkpointFullMesh = true;
    auto mesh = CauchyTest::PeriodicQuads(mpi, 4);
    C::Domain source("flow", mesh, settings);
    Initialize(source);
    source.WriteCheckpoint(path, C::Json::object());
    auto file = std::make_shared<DNDS::Serializer::SerializerH5>(mpi);
    file->OpenFile(path, true);
    auto archived = DNDS::Geom::ReadNativeMeshArchive(mpi, file, "native_mesh");
    CHECK(archived->NumGlobal(DNDS::Geom::EntityKind::Cell) == mesh->NumCellGlobal());
    file->CloseFile();
    auto changed = CauchyTest::PeriodicQuads(mpi, 4, 1, .01);
    C::Domain strict("flow", changed, settings);
    CHECK_THROWS(strict.ReadCheckpoint(path, C::Json::object()));
    settings.restartCheckCoordinates = false;
    C::Domain permissive("flow", changed, settings);
    permissive.ReadCheckpoint(path, C::Json::object());
    Remove({path});
}

TEST_CASE("Shared VTK mesh reuses topology after coordinate motion and points across static dumps")
{
    const auto dir = std::filesystem::path(Path("cauchy-shared-vtk-"));
    auto mesh = CauchyTest::PeriodicQuads(mpi, 4);
    const auto dump = [&](const auto &geometry, const std::string &name)
    {
        auto settings = geometry->hdf5OutSetting;
        settings.sharedMesh = true;
        geometry->PrintParallelVTKHDFDataArray((dir / name).string(), "", 1, 0, 0, 0,
                                               [](int)
                                               { return std::string("sample"); }, [](int, DNDS::index)
                                               { return 4.; },
                                               {}, {}, {}, {}, {}, {}, 0., mpi.comm, &settings);
    };
    dump(mesh, "a");
    dump(mesh, "b");
    dump(CauchyTest::PeriodicQuads(mpi, 4, 1, .01), "c");
    if (mpi.rank == 0)
    {
        size_t points = 0, topology = 0;
        for (const auto &entry : std::filesystem::directory_iterator(dir))
        {
            const auto name = entry.path().filename().string();
            points += name.find("dnds-vtk-points-") == 0;
            topology += name.find("dnds-vtk-topology-") == 0;
        }
        CHECK(points == 2);
        CHECK(topology == 1);
        const auto a = (dir / "a.vtkhdf").string(), b = (dir / "b.vtkhdf").string(), c = (dir / "c.vtkhdf").string();
        CHECK(ReadVTKField<double>(a, "Points", H5T_NATIVE_DOUBLE) == ReadVTKField<double>(b, "Points", H5T_NATIVE_DOUBLE));
        CHECK(ReadVTKField<double>(a, "Points", H5T_NATIVE_DOUBLE) != ReadVTKField<double>(c, "Points", H5T_NATIVE_DOUBLE));
        CHECK(ReadVTKField<long long>(a, "Connectivity", H5T_NATIVE_LLONG) == ReadVTKField<long long>(c, "Connectivity", H5T_NATIVE_LLONG));
        std::filesystem::remove_all(dir);
    }
    MPI_Barrier(mpi.comm);
}

TEST_CASE("Accepted manifest reports separate boundary observations even on a nonmember writer")
{
    const auto directory = Path("cauchy-observation-");
    const auto prefix = directory + "/run";
    // Split the domains at np2. At np4 rank zero writes the manifest but
    // owns neither domain, and rank one owns both.
    const std::vector<int> first{mpi.size >= 3 ? 1 : 0};
    std::vector<int> second{mpi.size >= 2 ? 1 : 0};
    if (mpi.size >= 3)
        second.insert(second.begin(), 2);
    const C::Json input{
        {"domains", C::Json::array({{{"name", "plain"}, {"ranks", first}},
                                    {{"name", "integrated"}, {"ranks", second}, {"overrides", {{"boundaries", {{"7", {{"kind", "extrapolate"}, {"integrateFlux", true}}}}}}}}})},
        {"defaults", {{"mesh", {{"dimension", 3}}}, {"boundaries", {{"7", {{"kind", "extrapolate"}}}}}, {"initialPrimitive", {1., .2, .1, .05, 1.}}, {"numerics", {{"reconstruction", "gradient"}, {"flux", "rusanov"}}}}},
        {"time", {{"method", "ssprk3"}, {"dt", .001}, {"steps", 1}}},
        {"output", {{"prefix", prefix}, {"visualizationInterval", 1}, {"checkpointInterval", 0}, {"finalSnapshot", false}}}};
    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    C::Simulation simulation(config, mpi.comm, [](DNDS::index, const auto &, const auto &group)
                             { return CFVTest::CartesianHexes(group, 3); });
    const C::OutputPlan plan(config.Output(), 2);
    // One writer cannot open its history. Every rank must reject before
    // the manifest gather, including members of the other group only.
    const auto blocked = plan.HistoryBare(0) + ".csv";
    if (mpi.rank == 0)
        std::filesystem::create_directories(blocked);
    MPI_Barrier(mpi.comm);
    CHECK_THROWS(C::OutputCoordinator(simulation, config, mpi, MPI_Wtime()));
    if (mpi.rank == 0)
        std::filesystem::remove(blocked);
    MPI_Barrier(mpi.comm);
    {
        C::OutputCoordinator outputs(simulation, config, mpi, MPI_Wtime());
        outputs.BeginAttempt(.001, 0, .001);
        REQUIRE(simulation.Advance(.001).accepted);
        outputs.FlushPending();
        outputs.CompleteAcceptedStep(.001, 0, {}, false, false);
        outputs.Finalize(C::RunStop::None, true);
    }

    C::Json manifest;
    std::ifstream(plan.SnapshotManifestPath(C::OutputPlan::StepToken(1))) >> manifest;
    std::array<bool, 2> seen{};
    for (const auto &artifact : manifest.at("artifacts"))
        if (artifact.at("kind") == "boundary")
        {
            const auto id = artifact.at("domain").get<size_t>();
            REQUIRE(id < seen.size());
            CHECK_FALSE(seen[id]);
            seen[id] = true;
            const auto &flux = artifact.at("facialFluxes");
            CHECK(flux.at("available").get<bool>() == (id == 1));
            if (id == 1)
            {
                const auto when = flux.at("observationTime").get<double>();
                CHECK(when == simulation.Time());
                const auto path = artifact.at("path").get<std::string>();
                CHECK(ReadVTKField<double>(path, "FieldData/flux_evaluation_time", H5T_NATIVE_DOUBLE).at(0) == when);
            }
            else
                CHECK_FALSE(flux.contains("observationTime"));
        }
    CHECK(seen[0]);
    CHECK(seen[1]);

    // The explicit API must publish both files even when this rank has no
    // local mesh. Reusing the current endpoint must leave means untouched.
    std::array<uint64_t, 2> epochs{};
    for (auto id : simulation.Placement().LocalDomains())
        epochs[id] = simulation.GetDomain(id).Dofs().CoupledField().Owned().MutationEpoch();
    const auto direct = directory + "/explicit";
    if (mpi.size > 1)
        CHECK_THROWS(simulation.WriteVisualization(direct, mpi.rank == 0 ? 1 : 0));
    simulation.WriteVisualization(direct, 0);
    for (auto id : simulation.Placement().LocalDomains())
        CHECK(simulation.GetDomain(id).Dofs().CoupledField().Owned().MutationEpoch() == epochs[id]);
    CHECK(std::filesystem::exists(direct + "_domain0.vtkhdf"));
    CHECK(ReadVTKField<double>(direct + "_domain1_bnd.vtkhdf", "FieldData/flux_evaluation_time", H5T_NATIVE_DOUBLE).at(0) == simulation.Time());
    MPI_Barrier(mpi.comm);
    if (mpi.rank == 0)
        std::filesystem::remove_all(directory);
    MPI_Barrier(mpi.comm);
}

TEST_CASE("Internal visualization observes published groups across redistribution")
{
    // At np2 the groups are disjoint. At np4 rank zero has no domain and
    // rank one belongs to both. The last group has its own history writer.
    const std::vector<int> first{mpi.size >= 3 ? 1 : 0};
    std::vector<int> second{mpi.size >= 2 ? 1 : 0};
    if (mpi.size >= 3)
        second.insert(second.begin(), 2);
    int provided = MPI_THREAD_SINGLE;
    MPI_Query_thread(&provided);
    // The last case migrates a singleton before its first DITR correction.
    // Excluded control ranks must still participate in the next observation.
    struct Case
    {
        std::string method;
        bool singleton;
    };
    for (const auto &run : {Case{"bdf1", false}, Case{"ditr", false}, Case{"ditr", true}})
    {
        if (run.singleton && mpi.size < 2)
            continue;
        INFO(run.method);
        INFO(run.singleton);
        const auto directory = Path("cauchy-internal-" + run.method + (run.singleton ? "-subset-" : "-"));
        const bool async = run.method == "ditr" && !run.singleton && provided == MPI_THREAD_MULTIPLE;
        C::Json input{
            {"domains", C::Json::array({{{"name", "plain"}, {"ranks", first}},
                                        {{"name", "integrated"}, {"ranks", second}, {"overrides", {{"boundaries", {{"7", {{"kind", "extrapolate"}, {"integrateFlux", true}}}}}}}}})},
            {"defaults", {{"mesh", {{"dimension", 3}}}, {"boundaries", {{"7", {{"kind", "extrapolate"}}}}}, {"initialPrimitive", {1., .2, .1, .05, 1.}}, {"numerics", {{"reconstruction", "gradient"}, {"flux", "rusanov"}}}, {"implicit", {{"iterations", 2}, {"minIterations", 2}, {"rejectUnconvergedStages", false}}}}},
            {"time", {{"method", run.method}, {"dt", .001}, {"steps", 1}}},
            {"output", {{"prefix", directory + "/run"}, {"asynchronous", async}, {"finalSnapshot", false}, {"visualizationSnapshots", C::Json::array({{{"step", 1}, {"stage", 0}, {"iteration", 1}}})}}}};
        if (run.singleton)
            input["domains"] = C::Json::array({{{"name", "plain"}, {"ranks", second}}});
        const size_t count = run.singleton ? 1 : 2;
        const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
        C::Simulation simulation(config, mpi.comm, [](DNDS::index, const auto &, const auto &group)
                                 { return CFVTest::CartesianHexes(group, 3); });
        const C::OutputPlan plan(config.Output(), count);
        const auto token = C::OutputPlan::InternalToken(1, 0, 1);
        std::vector<DNDS::Geom::ReorderInput> requests(count);
        for (auto id : simulation.Placement().LocalDomains())
        {
            const auto &domain = simulation.GetDomain(id);
            const DNDS::MPIInfo group(domain.Communicator());
            requests[id].explicitMaps.push_back({DNDS::Geom::EntityKind::Cell,
                                                 std::vector<DNDS::MPI_int>(size_t(domain.Discretization().Metrics().NumCell()), (group.rank + 1) % group.size)});
        }
        simulation.QueueRedistribution(std::move(requests), run.method == "ditr" && !run.singleton ? 1 : 0);
        {
            C::OutputCoordinator outputs(simulation, config, mpi, MPI_Wtime());
            outputs.BeginAttempt(.001, 0, .001);
            REQUIRE(simulation.Advance(.001).accepted);
            REQUIRE(simulation.RedistributionRecords().size() == count);
            outputs.FlushPending();
            outputs.CompleteAcceptedStep(.001, 0, {}, false, false);
            outputs.Finalize(C::RunStop::None, true);
        }
        MPI_Barrier(mpi.comm);
        for (size_t id = 0; id < count; ++id)
        {
            C::Json manifest;
            std::ifstream(plan.InternalSnapshotManifestPath(id, token)) >> manifest;
            CHECK(manifest.at("domain") == id);
            CHECK(manifest.at("stage") == 0);
            CHECK(manifest.at("iteration") == 1);
            CHECK(manifest.at("restartScope") == "visualization_only");
            const auto &artifacts = manifest.at("artifacts");
            REQUIRE(artifacts.size() == 2);
            CHECK(std::filesystem::exists(artifacts.at(0).at("path").get<std::string>()));
            const auto &boundary = artifacts.at(1);
            const auto &flux = boundary.at("facialFluxes");
            CHECK(flux.at("available").get<bool>() == (id == 1));
            if (id == 1)
                CHECK(ReadVTKField<double>(boundary.at("path").get<std::string>(), "FieldData/flux_evaluation_time", H5T_NATIVE_DOUBLE).at(0) ==
                      flux.at("observationTime").get<double>());
        }
        MPI_Barrier(mpi.comm);
        if (mpi.rank == 0)
            std::filesystem::remove_all(directory);
        MPI_Barrier(mpi.comm);
    }
}

TEST_CASE("Asynchronous HDF output snapshots survive foreground field mutation and MPI")
{
    const auto prefix = Path("cauchy-async-");
    const C::Json input{{"defaults", {{"mesh", {{"dimension", 3}}}, {"boundaries", {{"7", {{"kind", "extrapolate"}}}}}}},
                        {"output", {{"prefix", prefix}, {"asynchronous", true}, {"boundaryFacialFluxes", true}, {"statistics", {{"enabled", true}, {"timeScale", .01}}}}}};
    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    const auto factory = [](DNDS::index, const auto &, const auto &domainMPI)
    { return CFVTest::CartesianHexes(domainMPI, 2); };
    C::Simulation source(config, mpi.comm, factory);
    int provided = MPI_THREAD_SINGLE;
    MPI_Query_thread(&provided);
    if (provided != MPI_THREAD_MULTIPLE)
    {
        CHECK_THROWS(C::AsyncOutput(source));
        return;
    }
    auto &domain = source.GetDomain(0);
    {
        auto write = domain.Dofs().WriteOwned();
        const auto flow = write.Block("flow");
        const auto value = domain.Equation().Gas().Conservative({1.3, .1, -.02, 0, 1});
        for (DNDS::index iCell = 0; iCell < flow.RowCount(); ++iCell)
            for (DNDS::index j = 0; j < 5; ++j)
                flow(iCell, j) = value[j];
    }
    const C::OutputPlan plan(config.Output(), 1);
    REQUIRE(source.Advance(.001).accepted);
    const std::string token = "-S1";
    C::AsyncOutput output(source);
    const C::Json marker{{"schema", "test.completed-output"}, {"step", 1}};
    REQUIRE(domain.PrepareStep(.001).accepted);
    REQUIRE(domain.VisualizationFluxOrigin(true));
    domain.DiscardStep();
    output.Submit(source, config, plan, token, true, true, {}, marker);
    {
        auto write = domain.Dofs().WriteOwned();
        const auto flow = write.Block("flow");
        for (DNDS::index iCell = 0; iCell < flow.RowCount(); ++iCell)
            flow(iCell, 0) = 99;
    }
    // A foreground collective uses the original communicator while the file
    // worker uses independent I/O contexts. No source lease blocks this update.
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(1, mpi.comm) == mpi.size);
    output.Drain();
    C::Simulation restored(config, mpi.comm, factory);
    restored.ReadCheckpoint(plan.CheckpointPath(token));
    CHECK(restored.GetDomain(0).ReadStatistics()->metadata.at("boundary").at("samples") == 1);
    {
        const auto read = restored.GetDomain(0).Dofs().ReadOwned();
        const auto flow = read.Block("flow");
        for (DNDS::index iCell = 0; iCell < flow.owned.RowCount(); ++iCell)
            CHECK(flow(iCell, 0) == 1.3);
    }
    const auto volume = plan.VisualizationPrefix(0, token);
    const auto boundary = volume + "_bnd.vtkhdf";
    const auto rho = ReadVTKField<double>(boundary, "CellData/rho", H5T_NATIVE_DOUBLE);
    const auto zones = ReadVTKField<int>(boundary, "CellData/bnd_zone_id", H5T_NATIVE_INT);
    REQUIRE(rho.size() == 24);
    REQUIRE(zones.size() == rho.size());
    for (size_t i = 0; i < rho.size(); ++i)
    {
        CHECK(rho[i] == 1.3);
        CHECK(zones[i] == 7);
    }
    const auto file = H5Fopen(boundary.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE(file >= 0);
    CHECK(H5Lexists(file, "VTKHDF/CellData/force_tangential", H5P_DEFAULT) > 0);
    CHECK(H5Lexists(file, "VTKHDF/CellData/mean_shear_x", H5P_DEFAULT) > 0);
    H5Fclose(file);
    CHECK(ReadVTKField<double>(boundary, "FieldData/flux_evaluation_time", H5T_NATIVE_DOUBLE).at(0) == doctest::Approx(.001));
    CHECK_FALSE(std::filesystem::exists(volume + "_surface_rank" + std::to_string(mpi.rank) + ".csv"));
    if (mpi.rank == 0)
    {
        std::ifstream file(plan.SnapshotManifestPath(token));
        C::Json published;
        file >> published;
        CHECK(published == marker);
    }
    Remove({plan.CheckpointPath(token), volume + ".vtkhdf", boundary, plan.SnapshotManifestPath(token)});
}
static void CheckViscousWallSnapshot(bool acm)
{
    const auto prefix = Path("cauchy-boundary-flux-");
    C::DomainSettings settings;
    settings.mesh.dimension = 3;
    settings.mesh.boundaryIds = {{"solid", 7}, {"slip", 8}};
    settings.equation.system = acm ? "incompressibleACM" : "compressible";
    settings.equation.eos = acm ? "none" : "perfectGas";
    settings.equation.transport = acm ? "Newtonian" : "NewtonianFourier";
    settings.equation.viscosity = .01;
    settings.equation.referenceScales = {{"rho0", 1}, {"U0", 1}, {"L0", 1}, {"T0", 300}};
    settings.equation.rans.model = "KOmegaSST";
    settings.boundaries["7"].kind = "noSlipWall";
    settings.boundaries["8"].kind = "slipWall";
    settings.initialState = {{"type", acm ? "primUP" : "cons"},
                             {"state", acm ? C::Json::array({.1, 0, 0, .7, .03, 2})
                                           : C::Json::array({1, .1, 0, 0, 1.755, .03, 2})}};
    settings.referenceState = settings.initialState;
    settings.numerics.faceFallback = false;
    settings.numerics.viscousGradient = "polynomial";
    settings.implicit.diagonal = "block";
    settings.implicit.jacobianAction = "assembled";
    settings.boundaryFacialFluxes = true;
    C::TimeSettings time;
    time.method = "bdf1";
    C::Domain domain("acm", CFVTest::CartesianHexes(mpi, 3, true), settings, time);
    {
        auto write = domain.Dofs().WriteOwned();
        auto flow = write.Block("flow"), rans = write.Block("rans");
        for (DNDS::index cell = 0; cell < flow.RowCount(); ++cell)
        {
            const auto center = domain.Discretization().Metrics().GetCellCent(cell);
            if (acm)
            {
                flow(cell, 0) = center[1];
                flow(cell, 3) = .7;
            }
            else
            {
                const auto state = domain.Equation().Gas().Conservative({1, center[1], 0, 0, .7});
                for (int j = 0; j < 5; ++j)
                    flow(cell, j) = state[j];
            }
            rans(cell, 0) = .03 + .02 * center[1];
        }
    }
    domain.Residual(); // Publish the facial flux being checked.
    domain.WriteVisualization(prefix, 0);
    const auto boundary = prefix + "_bnd.vtkhdf";
    const auto zones = ReadVTKField<int>(boundary, "CellData/bnd_zone_id", H5T_NATIVE_INT);
    const auto dictionary = ReadVTKField<int>(boundary, "FieldData/bnd_zone_ids", H5T_NATIVE_INT);
    CHECK(dictionary == std::vector<int>{7, 8});
    const auto u = ReadVTKField<double>(boundary, "CellData/u", H5T_NATIVE_DOUBLE);
    const auto normals = ReadVTKField<double>(boundary, "CellData/norm", H5T_NATIVE_DOUBLE);
    const auto force = ReadVTKField<double>(boundary, "CellData/force_tangential", H5T_NATIVE_DOUBLE);
    const auto fluxV = ReadVTKField<double>(boundary, acm ? "CellData/flux_v_facial" : "CellData/flux_rhov_facial", H5T_NATIVE_DOUBLE);
    const auto fluxK = ReadVTKField<double>(boundary, "CellData/flux_rhoK_facial", H5T_NATIVE_DOUBLE);
    REQUIRE(zones.size() == 54);
    REQUIRE(normals.size() == 3 * zones.size());
    REQUIRE(force.size() == normals.size());
    int slipFaces = 0, noSlipWithShear = 0;
    for (size_t iFace = 0; iFace < zones.size(); ++iFace)
        if (zones[iFace] == 8)
        {
            ++slipFaces;
            CHECK(normals[3 * iFace + 1] == doctest::Approx(-1. / 9.));
            CHECK(u[iFace] == doctest::Approx(1. / 6.)); // Adjacent cell mean.
            CHECK(std::abs(force[3 * iFace]) < 1e-13);
            // Only pressure contributes. The compressible case retains a
            // reconstructed kinetic/internal energy split at unit density.
            CHECK(fluxV[iFace] == doctest::Approx(.7).epsilon(acm ? 1e-12 : 2e-2));
            CHECK(std::abs(fluxK[iFace]) < 1e-13);
        }
        else if (std::abs(force[3 * iFace]) > 1e-8)
            ++noSlipWithShear;
    CHECK(slipFaces == 9);
    CHECK(noSlipWithShear > 0);
    Remove({prefix + ".vtkhdf", boundary});
}

TEST_CASE("Boundary snapshot writes native zones and suppresses viscous slip-wall flux")
{
    for (bool acm : {true, false})
    {
        CAPTURE(acm);
        CheckViscousWallSnapshot(acm);
    }
}

TEST_CASE("Boundary snapshots route overlapping file groups before opening any provider")
{
    const auto dir = Path("cauchy-routed-batch-");
    // At np4 the groups overlap on rank two and the controller has no
    // numerical domain. At np2 they have exactly opposite member order.
    std::vector<int> first{0}, second{0};
    if (mpi.size > 1)
    {
        first = mpi.size >= 4 ? std::vector<int>{1, 2} : std::vector<int>{0, 1};
        second = {mpi.size - 1, mpi.size >= 4 ? 2 : 0};
    }
    C::Json input{
        {"domains", C::Json::array({{{"name", "left"}, {"ranks", first}}, {{"name", "right"}, {"ranks", second}}})},
        {"defaults", {{"mesh", {{"dimension", 3}}}, {"boundaries", {{"7", {{"kind", "slipWall"}}}}}, {"numerics", {{"reconstruction", "constant"}, {"flux", "rusanov"}}}}},
        {"time", {{"method", "ssprk3"}}},
        {"output", {{"prefix", dir + "/async"}, {"boundaryFacialFluxes", true}, {"statistics", {{"enabled", true}, {"timeScale", .002}}}}}};
    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    C::Simulation simulation(config, mpi.comm, [](DNDS::index, const auto &, const auto &group)
                             { return InterfaceFixture::WarpedHexes(group); });
    const auto &placement = simulation.Placement();
    for (auto id : placement.LocalDomains())
    {
        auto &domain = simulation.GetDomain(id);
        const double tag = 10 * id + placement.DomainRank(id);
        const auto state = domain.Equation().Gas().Conservative({1 + tag, 0, 0, 0, 2 + tag});
        auto write = domain.Dofs().CoupledField().Owned().Write();
        for (int j = 0; j < 5; ++j)
            write.View()(0, j) = state[j];
    }
    REQUIRE(simulation.Advance(.0001).accepted);
    if (mpi.size > 1)
    {
        // A later group's incompatible path rejects the entire preparation,
        // including the otherwise valid first file on ranks outside group 1.
        C::OutputStaging staging;
        C::HistoryBatch::PrepareVisualization(simulation);
        auto snapshots = C::HistoryBatch::CaptureVisualization(simulation, 0, staging);
        const std::vector<std::string> paths{dir + "/first", dir + "/second" + std::to_string(mpi.rank)};
        CHECK_THROWS(C::PreparedVisualization::WriteBatch(placement, snapshots, paths));
        CHECK_FALSE(std::filesystem::exists(paths.front() + ".vtkhdf"));
    }
    simulation.WriteVisualization(dir + "/sync", 0);
    const C::OutputPlan plan(config.Output(), 2);
    int provided = MPI_THREAD_SINGLE;
    MPI_Query_thread(&provided);
    if (provided == MPI_THREAD_MULTIPLE)
    {
        C::AsyncOutput output(simulation);
        output.Submit(simulation, config, plan, "-S1", false, true, {}, C::Json{{"step", 1}});
        output.Drain();
    }

    // Every detached sample must follow the boundary owner, including the
    // pressure contribution to the instantaneous and averaged momentum flux.
    for (int id = 0; id < 2; ++id)
    {
        const int members = int(placement.Group(id).ranks.size());
        std::vector<std::string> prefixes{dir + "/sync_domain" + std::to_string(id)};
        if (provided == MPI_THREAD_MULTIPLE)
            prefixes.push_back(plan.VisualizationPrefix(id, "-S1"));
        for (const auto &prefix : prefixes)
        {
            const auto path = prefix + "_bnd.vtkhdf";
            const auto rho = ReadVTKField<double>(path, "CellData/rho", H5T_NATIVE_DOUBLE);
            const auto norm = ReadVTKField<double>(path, "CellData/norm", H5T_NATIVE_DOUBLE);
            const auto flux = ReadVTKField<double>(path, "CellData/flux_rhou_facial", H5T_NATIVE_DOUBLE);
            const auto mean = ReadVTKField<double>(path, "CellData/mean_flux_rhou_facial", H5T_NATIVE_DOUBLE);
            REQUIRE(rho.size() == size_t(6 * members));
            REQUIRE(norm.size() == 3 * rho.size());
            REQUIRE(flux.size() == rho.size());
            REQUIRE(mean.size() == rho.size());
            for (size_t i = 0; i < rho.size(); ++i)
            {
                const int owner = (int(i / 6) + 1) % members;
                const auto area = std::hypot(norm[3 * i], norm[3 * i + 1], norm[3 * i + 2]);
                REQUIRE(area > 0);
                const double tag = 10 * id + owner;
                const double expected = -(2 + tag) * norm[3 * i] / area;
                CHECK(rho[i] == doctest::Approx(1 + tag));
                CHECK(flux[i] == doctest::Approx(expected).scale(1));
                CHECK(mean[i] == doctest::Approx(expected).scale(1));
            }
        }
    }
    MPI_Barrier(mpi.comm);
    if (!mpi.rank)
        std::filesystem::remove_all(dir);
    MPI_Barrier(mpi.comm);
}

TEST_CASE("Boundary snapshot follows the face owner when the boundary record is remote")
{
    const auto prefix = Path("cauchy-boundary-remote-");
    C::DomainSettings settings;
    settings.mesh.dimension = 3;
    settings.boundaryFacialFluxes = true;
    settings.boundaries["7"].kind = "slipWall";
    settings.numerics.reconstruction = "constant";
    C::Domain domain("gas", InterfaceFixture::WarpedHexes(mpi), settings, C::TimeSettings{});
    {
        const auto state = domain.Equation().Gas().Conservative({1. + mpi.rank, 0, 0, 0, 2. + mpi.rank});
        auto write = domain.Dofs().CoupledField().Owned().Write();
        for (int j = 0; j < 5; ++j)
            write.View()(0, j) = state[j];
    }
    domain.Residual();
    // Use the writer communicator while preserving the rotated parent-face ownership.
    domain.PrepareVisualization(0).Write(prefix, DNDS::Runtime::CommunicationContext::Duplicate(mpi.comm));
    const auto boundary = prefix + "_bnd.vtkhdf";
    const auto rho = ReadVTKField<double>(boundary, "CellData/rho", H5T_NATIVE_DOUBLE);
    const auto mass = ReadVTKField<double>(boundary, "CellData/flux_rho_facial", H5T_NATIVE_DOUBLE);
    const auto momentum = ReadVTKField<double>(boundary, "CellData/flux_rhou_facial", H5T_NATIVE_DOUBLE);
    const auto normal = ReadVTKField<double>(boundary, "CellData/norm", H5T_NATIVE_DOUBLE);
    REQUIRE(rho.size() == size_t(6 * mpi.size));
    REQUIRE(momentum.size() == rho.size());
    REQUIRE(mass.size() == rho.size());
    REQUIRE(normal.size() == 3 * rho.size());
    for (int rank = 0; rank < mpi.size; ++rank)
        for (int slot = 0; slot < 6; ++slot)
        {
            const auto row = 6 * rank + slot;
            const auto owner = (rank + 1) % mpi.size;
            const double area = std::hypot(normal[3 * row], normal[3 * row + 1], normal[3 * row + 2]);
            REQUIRE(area > 0);
            CHECK(rho[row] == 1. + owner);
            CHECK(std::abs(mass[row]) < 1e-13);
            CHECK(momentum[row] == doctest::Approx(-(2. + owner) * normal[3 * row] / area).scale(1));
        }
    Remove({prefix + ".vtkhdf", boundary});
}

TEST_CASE("Equation archive remaps coupled and split fields without confusing component ranges")
{
    const auto mesh = CauchyTest::PeriodicQuads(mpi, 3);
    C::DomainSettings settings;
    C::FiniteVolume fv(mesh, settings, C::EquationSystem::Resolve(settings.equation));
    auto schema = C::EquationSystem::Resolve(settings.equation).Schema();
    schema.blocks.push_back({"tracers", {{"a", "1", "tracer"}, {"b", "1", "tracer"}}, {}});
    auto coupled = C::EquationDofs::Coupled(schema, fv.Metrics().BuildField(R::RowLayout::ColMajor(0, 7)));
    {
        auto write = coupled.WriteOwned();
        for (DNDS::index iBlock = 0; iBlock < coupled.BlockNumber(); ++iBlock)
        {
            const auto values = write.Block(iBlock);
            for (DNDS::index iCell = 0; iCell < mesh->NumCell(); ++iCell)
                for (DNDS::index j = 0; j < values.ComponentNumber(); ++j)
                    values(iCell, j) = 1000 * mpi.rank + 100 * iCell + 10 * iBlock + j;
        }
    }
    DNDS::Algebra::DofBundle fields(fv.Metrics().Space());
    fields.Add("flow", fv.Metrics().BuildField(R::RowLayout::Dense(0, 5)));
    fields.Add("tracers", fv.Metrics().BuildField(R::RowLayout::TiledColMajor(0, 2, 32)));
    auto split = C::EquationDofs::Separate(schema, std::move(fields));
    auto context = std::make_shared<R::CommunicationContext>(mpi.comm);
    std::vector<R::RowRequest> requests;
    for (DNDS::index iCell = 0; iCell < mesh->NumCell(); ++iCell)
        requests.push_back({mpi.rank, mesh->NumCell() - 1 - iCell, iCell});
    R::RowTransferPlan route(context, mesh->NumCell(), mesh->NumCell(), requests);
    C::StateArchive archive{C::DescribeEquationStorage(coupled), {coupled.PhysicalField(0).Owned()}};
    archive.Restore(split, route, context);
    {
        const auto read = split.ReadOwned();
        for (DNDS::index iBlock = 0; iBlock < split.BlockNumber(); ++iBlock)
            for (DNDS::index iCell = 0; iCell < mesh->NumCell(); ++iCell)
                for (DNDS::index j = 0; j < read.Block(iBlock).ComponentNumber(); ++j)
                    CHECK(read.Block(iBlock)(iCell, j) == 1000 * mpi.rank + 100 * (mesh->NumCell() - 1 - iCell) + 10 * iBlock + j);
    }
    C::StateArchive splitArchive{C::DescribeEquationStorage(split), {split.PhysicalField(0).Owned(), split.PhysicalField(1).Owned()}};
    splitArchive.Restore(coupled, route, context);
    const auto read = coupled.ReadOwned();
    for (DNDS::index iBlock = 0; iBlock < coupled.BlockNumber(); ++iBlock)
        for (DNDS::index iCell = 0; iCell < mesh->NumCell(); ++iCell)
            for (DNDS::index j = 0; j < read.Block(iBlock).ComponentNumber(); ++j)
                CHECK(read.Block(iBlock)(iCell, j) == 1000 * mpi.rank + 100 * iCell + 10 * iBlock + j);
}
#ifdef DNDS_USE_CANTERA
namespace
{
    C::DomainSettings MixtureSettings()
    {
        C::DomainSettings settings;
        settings.equation.eos = "idealGasMixture";
        settings.equation.mixture.mechanismFile = "h2o2.yaml";
        settings.initialTemperature = 1000 / settings.equation.mixture.T0;
        settings.initialMassFractions = {{"H2", .1}, {"O2", .2}};
        settings.initialPrimitive = {1, .2, -.1, .03, 1};
        settings.execution.layout = "soa";
        settings.numerics.reconstruction = "variational";
        settings.numerics.cfv.maxOrder = 2;
        settings.numerics.reconstructionIterations = 4;
        settings.numerics.faceFallback = false;
        return settings;
    }
    void InitializeMixtureWave(C::Domain &domain)
    {
        auto state = domain.Dofs();
        auto write = state.WriteOwned();
        for (DNDS::index iBlock = 0; iBlock < domain.Dofs().BlockNumber(); ++iBlock)
        {
            const auto values = write.Block(iBlock);
            for (DNDS::index iCell = 0; iCell < values.RowCount(); ++iCell)
            {
                const auto point = domain.Discretization().Metrics().GetCellCent(iCell);
                const double scale = 1 + .05 * std::sin(6.283185307179586 * (point[0] + point[1]));
                for (DNDS::index j = 0; j < values.ComponentNumber(); ++j)
                    values(iCell, j) *= scale;
            }
        }
    }
}
TEST_CASE("Mixture restart redistributes every block and cold starts changed polynomial degree")
{
    const auto path = Path("cauchy-mixture-redistributed-"), cold = path + ".cold.h5";
    auto settings = MixtureSettings();
    const C::Json metadata{{"test", "mixture persistent IDs"}};
    MPI_Comm writers = MPI_COMM_NULL;
    MPI_Comm_split(mpi.comm, mpi.rank < std::max(1, mpi.size / 2) ? 0 : MPI_UNDEFINED, mpi.rank, &writers);
    if (writers != MPI_COMM_NULL)
    {
        {
            C::Domain source("mixture", CauchyTest::PeriodicQuads(DNDS::MPIInfo(writers), 4), settings);
            InitializeMixtureWave(source);
            source.Residual();
            source.WriteCheckpoint(path, metadata, true);
        }
        MPI_Comm_free(&writers);
    }
    MPI_Barrier(mpi.comm);
    settings.execution.layout = "aosoa32";
    settings.numerics.cfv.maxOrder = 3;
    const auto mesh = CauchyTest::PeriodicQuads(mpi, 4);
    C::Domain restored("mixture", mesh, settings), expected("mixture", mesh, settings);
    InitializeMixtureWave(expected);
    restored.ReadCheckpoint(path, metadata);
    CompareEquation(restored.Dofs(), expected.Dofs());
    restored.WriteCheckpoint(cold, metadata, true);
    auto file = std::make_shared<DNDS::Serializer::SerializerH5>(mpi);
    file->OpenFile(cold, true);
    std::string text;
    file->ReadString("metadata_json", text);
    const auto description = C::Json::parse(text).at("reconstruction_storage");
    const auto range = DNDS::EvenSplitRange(mpi.rank, mpi.size, 16);
    const auto coefficients = C::StateArchive::Read(file, "reconstruction_field_", description, mpi, {range.second - range.first, range.first});
    for (const auto &field : coefficients.fields)
    {
        const auto read = field.Read();
        for (DNDS::index iCell = 0; iCell < field.RowCount(); ++iCell)
            for (DNDS::index j = 0; j < field.RowSize(iCell); ++j)
                CHECK(read.View()(iCell, j) == 0);
    }
    file->CloseFile();
    Remove({path, cold});
}
TEST_CASE("Mixture BDF2 restart restores species history and warm reconstruction transactionally")
{
    const auto path = Path("cauchy-mixture-history-");
    auto settings = MixtureSettings();
    C::TimeSettings time;
    time.method = "bdf2";
    const auto mesh = CauchyTest::PeriodicQuads(mpi, 3);
    C::Domain source("mixture", mesh, settings, time);
    InitializeMixtureWave(source);
    REQUIRE(source.Advance(1e-5).accepted);
    REQUIRE(source.Advance(2e-5).accepted);
    const C::Json metadata{{"test", "mixture history"}};
    source.WriteCheckpoint(path, metadata, true);
    settings.execution.layout = "aosoa32";
    C::Domain restored("mixture", mesh, settings, time);
    const auto before = restored.Dofs().Clone();
    const auto speciesField = restored.Dofs().LocateBlock("species").physicalField;
    std::optional<R::Array<double>::ReadLease> held;
    if (mpi.rank == 0)
        held.emplace(restored.Dofs().PhysicalField(speciesField).Owned().Read());
    CHECK_THROWS(restored.ReadCheckpoint(path, metadata));
    CompareEquation(restored.Dofs(), before);
    CHECK(restored.Time() == 0);
    held.reset();
    restored.ReadCheckpoint(path, metadata);
    CompareEquation(restored.Dofs(), source.Dofs());
    CHECK(restored.PreviousTimeStep() == source.PreviousTimeStep());
    REQUIRE(source.Advance(1.5e-5).accepted);
    REQUIRE(restored.Advance(1.5e-5).accepted);
    CompareEquation(restored.Dofs(), source.Dofs(), 2e-13);
    Remove({path});
}
TEST_CASE("Physical Strang source composes with transport and preserves retry and restart history semantics")
{
    {
        auto bdf2Settings = MixtureSettings();
        bdf2Settings.equation.source = "chemical";
        C::TimeSettings bdf2Time;
        bdf2Time.method = "bdf2";
        bdf2Time.sourceSplitting = "strang";
        const auto mesh = CauchyTest::PeriodicQuads(mpi, 3);
        CHECK_THROWS(C::Domain("mixture", mesh, bdf2Settings, bdf2Time));
    }
    for (const std::string method : {"ssprk3", "esdirk2", "bdf1"})
    {
        CAPTURE(method);
        auto settings = MixtureSettings();
        settings.equation.source = "chemical";
        settings.numerics.positivity = true;
        settings.implicit.linear.method = "ilu";
        settings.implicit.multigrid.levels = method == "esdirk2" ? 1 : 0;
        C::TimeSettings time;
        time.method = method;
        time.sourceSplitting = "strang";
        time.exactReconstructionRollback = true;
        const auto mesh = CauchyTest::PeriodicQuads(mpi, 3);
        C::Domain source("mixture", mesh, settings, time);
        CHECK(source.UsesStrangSource());
        InitializeMixtureWave(source);
        auto transportSettings = settings;
        transportSettings.equation.source = "none";
        auto transportTime = time;
        transportTime.sourceSplitting = "coupled";
        C::Domain reference("mixture", mesh, transportSettings, transportTime);
        InitializeMixtureWave(reference);
        auto firstStep = source.Dofs().Clone();
        const auto scales = source.Equation().Mixture().Scales();
        const auto *directory = std::getenv("DNDS_MECH_PATH");
        const auto mechanism = directory ? std::string(directory) + "/h2o2.yaml" : "h2o2.yaml";
        DNDS::Physics::Chemistry::ChemicalSource oracle(mechanism, "", scales.U0, scales.rho0);
        const auto halfStep = [&](C::Domain &domain, double duration)
        {
            auto state = domain.Dofs();
            auto write = state.WriteOwned();
            const auto flow = write.Block("flow"), rhoY = write.Block("species");
            std::vector<double> fractions(size_t(oracle.nSpecies()));
            for (DNDS::index iCell = 0; iCell < flow.RowCount(); ++iCell)
            {
                double sum = 0;
                for (int k = 0; k < oracle.nSpecies() - 1; ++k)
                    sum += fractions[k] = std::max(0., rhoY(iCell, k) / flow(iCell, 0));
                fractions.back() = std::max(0., 1 - sum);
                sum += fractions.back();
                for (auto &value : fractions)
                    value /= sum;
                C::FlowState u;
                for (int j = 0; j < 5; ++j)
                    u[j] = flow(iCell, j);
                const double energy = DNDS::Physics::Thermodynamics::ConservativeSpecificInternalEnergy<3>(u) * scales.SpecificEnergy();
                double temperature = oracle.temperatureFromUV(energy, 1 / (u[0] * scales.rho0), {fractions.data(), oracle.nSpecies()});
                oracle.advanceConstVolume(temperature, u[0] * scales.rho0, {fractions.data(), oracle.nSpecies()}, 1,
                                          duration * scales.Time(), time.reactor.rtol, time.reactor.atol, time.reactor.maxOrder, time.reactor.maxSteps);
                sum = 0;
                for (int k = 0; k < oracle.nSpecies() - 1; ++k)
                    sum += fractions[k] = std::max(0., fractions[k]);
                for (int k = 0; k < oracle.nSpecies() - 1; ++k)
                    rhoY(iCell, k) = u[0] * fractions[k] * (sum >= 1 ? (1 - 1e-14) / sum : 1);
            }
        };
        for (const double dt : {1e-5, 1.5e-5})
        {
            REQUIRE(source.Advance(dt).accepted);
            halfStep(reference, .5 * dt);
            REQUIRE(reference.Advance(dt).accepted);
            halfStep(reference, .5 * dt);
            CompareEquation(source.Dofs(), reference.Dofs(), 3e-10);
            if (dt == 1e-5)
                C::EquationDofOperations::Copy(firstStep, source.Dofs());
        }
        if (method == "esdirk2")
        {
            const C::Json config{{"defaults", C::Json(settings)}, {"time", C::Json(time)}, {"domains", C::Json::array({{{"name", "a"}}, {{"name", "b"}}})}};
            C::Simulation coordinated(C::SimulationConfig::ResolveCollective(config, mpi.comm), mpi.comm,
                                      [](DNDS::index, const auto &, const auto &domainMPI)
                                      { return CauchyTest::PeriodicQuads(domainMPI, 3); });
            for (DNDS::index iDomain = 0; iDomain < 2; ++iDomain)
                InitializeMixtureWave(coordinated.GetDomain(iDomain));
            REQUIRE(coordinated.Advance(1e-5).accepted);
            for (DNDS::index iDomain = 0; iDomain < 2; ++iDomain)
                CompareEquation(coordinated.GetDomain(iDomain).Dofs(), firstStep, 3e-10);
        }
        const auto path = Path("cauchy-strang-" + method);
        const C::Json metadata{{"test", "physical Strang source"}};
        source.WriteCheckpoint(path, metadata, true);
        auto file = std::make_shared<DNDS::Serializer::SerializerH5>(mpi);
        file->OpenFile(path, true);
        std::string serialized;
        file->ReadString("metadata_json", serialized);
        CHECK(C::Json::parse(serialized)["source_integration"] == "strang");
        CHECK_FALSE(C::Json::parse(serialized)["history"].get<bool>());
        file->CloseFile();
        C::Domain restored("mixture", mesh, settings, time);
        restored.ReadCheckpoint(path, metadata);
        const auto accepted = source.Dofs().Clone();
        REQUIRE(source.PrepareStep(1.2e-5).accepted);
        source.DiscardStep();
        CompareEquation(source.Dofs(), accepted);
        REQUIRE(source.Advance(1.2e-5).accepted);
        REQUIRE(restored.Advance(1.2e-5).accepted);
        CompareEquation(source.Dofs(), restored.Dofs(), 2e-13);
        Remove({path});
    }
}
TEST_CASE("Mixture visualization shares volume species fields with adjacent boundary cells")
{
    const auto prefix = Path("cauchy-mixture-output-");
    auto settings = MixtureSettings();
    settings.mesh.dimension = 3;
    settings.boundaries["7"].kind = "extrapolate";
    const auto mesh = CFVTest::CartesianHexes(mpi, 1);
    C::Domain domain("mixture", mesh, settings);
    const auto before = domain.Dofs().Clone();
    domain.WriteVisualization(prefix, 1);
    CompareEquation(domain.Dofs(), before);
    const auto file = H5Fopen((prefix + ".vtkhdf").c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE(file >= 0);
    for (const auto &field : std::vector<std::pair<std::string, double>>{{"rho", 1}, {"rhoY:H2", .1}, {"Y:H2", .1}, {"Y:O2", .2}, {"Y:N2", .7}, {"T", settings.initialTemperature}})
    {
        const auto dataset = H5Dopen(file, ("VTKHDF/CellData/" + field.first).c_str(), H5P_DEFAULT);
        REQUIRE(dataset >= 0);
        const auto space = H5Dget_space(dataset);
        REQUIRE(H5Sget_simple_extent_npoints(space) == 1);
        double value = 0;
        CHECK(H5Dread(dataset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, &value) >= 0);
        CHECK(value == doctest::Approx(field.second).epsilon(1e-12));
        H5Sclose(space);
        H5Dclose(dataset);
    }
    H5Fclose(file);
    const auto boundary = prefix + "_bnd.vtkhdf";
    for (const auto &field : std::vector<std::pair<std::string, double>>{{"rhoY:H2", .1}, {"Y:H2", .1}, {"T", settings.initialTemperature}})
    {
        const auto values = ReadVTKField<double>(boundary, "CellData/" + field.first, H5T_NATIVE_DOUBLE);
        REQUIRE(values.size() == 6);
        for (double value : values)
            CHECK(value == doctest::Approx(field.second).epsilon(1e-12));
    }
    Remove({prefix + ".vtkhdf", boundary});
}
#endif
TEST_CASE("Cauchy HDF5 filters write readable checkpoint and VTKHDF data")
{
    using Compression = DNDS::Serializer::HDF5Compression;
    auto filter = Compression::bitshuffleFilter;
    bool automatic = false;
    SUBCASE("Bitshuffle + LZ4") {}
    SUBCASE("Zstandard") { filter = Compression::zstdFilter; }
    SUBCASE("deflate") { filter = H5Z_FILTER_DEFLATE; }
    SUBCASE("automatic") { automatic = true; }
    const auto canEncodeCollectively = [](H5Z_filter_t candidate)
    {
        int available = Compression::CanEncode(candidate);
        MPI_Allreduce(MPI_IN_PLACE, &available, 1, MPI_INT, MPI_MIN, mpi.comm);
        return available != 0;
    };
    if (automatic)
    {
        filter = H5Z_FILTER_NONE;
#ifdef H5_HAVE_PARALLEL_FILTERED_WRITES
        if (canEncodeCollectively(Compression::zstdFilter))
            filter = Compression::zstdFilter;
        else if (canEncodeCollectively(Compression::bitshuffleFilter))
            filter = Compression::bitshuffleFilter;
#endif
    }
    else if (!canEncodeCollectively(filter))
        return;
    CAPTURE(filter);
    const auto path = Path("cauchy-hdf-filter-");
    const auto visualization = path + "_vis";
    C::Json input{{"output", {{"checkpointHdfChunkSize", 256}, {"visualizationSharedMesh", false}}},
                  {"defaults", {{"mesh", {{"dimension", 3}}}, {"boundaries", {{"7", {{"kind", "extrapolate"}}}}}}}};
    const bool bitshuffle = filter == Compression::bitshuffleFilter;
    if (!automatic && bitshuffle)
    {
        input["output"]["hdfBitshuffleLZ4"] = true;
        input["output"]["checkpointHdfBitshuffleLZ4"] = true;
    }
    else if (!automatic)
    {
        const auto mode = filter == Compression::zstdFilter ? "zstd" : "deflate";
        input["output"]["hdfCompression"] = mode;
        input["output"]["checkpointHdfCompression"] = mode;
    }
    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    const auto factory = [](DNDS::index, const auto &, const DNDS::MPIInfo &domainMPI)
    { return CFVTest::CartesianHexes(domainMPI, 2); };
    C::Simulation source(config, mpi.comm, factory);
    source.WriteCheckpoint(path, false);
    source.WriteVisualization(visualization);
    const std::pair<std::string, const char *> datasets[]{
        {path, "state_field_0/values"}, {visualization + ".vtkhdf", "VTKHDF/CellData/rho"}};
    if (mpi.rank == 0)
        for (const auto &[filename, name] : datasets)
        {
            const auto file = H5Fopen(filename.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
            REQUIRE(file >= 0);
            const auto data = H5Dopen2(file, name, H5P_DEFAULT);
            REQUIRE(data >= 0);
            const auto properties = H5Dget_create_plist(data);
            if (filter == H5Z_FILTER_NONE)
            {
                CHECK(H5Pget_nfilters(properties) == 0);
                CHECK(H5Pget_layout(properties) == H5D_CONTIGUOUS);
            }
            else
            {
                unsigned int flags = 0, options[5]{};
                size_t nOptions = 5;
                CHECK(H5Pget_filter_by_id2(properties, filter, &flags, &nOptions, options, 0, nullptr, nullptr) >= 0);
                CHECK(nOptions == (bitshuffle ? 5 : 1));
                CHECK(options[bitshuffle ? 4 : 0] == (bitshuffle ? 2 : 1));
            }
            H5Pclose(properties);
            H5Dclose(data);
            H5Fclose(file);
        }
    C::Simulation restored(config, mpi.comm, factory);
    restored.ReadCheckpoint(path, C::CheckpointLoadMode::MeansOnly);
    CompareEquation(restored.GetDomain(0).Dofs(), source.GetDomain(0).Dofs());
    Remove({path, visualization + ".vtkhdf", visualization + "_bnd.vtkhdf"});
}

TEST_CASE("Managed restart selects SA controls before setup and preserves all six fields")
{
    const auto path = Path("cauchy-sa-config-selection-");
    C::Json input{{"defaults", {{"equation", {{"transport", "NewtonianFourier"}, {"viscosity", .001}, {"rans", {{"model", "SA"}, {"viscosityReference", .01}, {"desMode", "IDDES"}}}}}, {"initialRANS", {{"rhoNuTilde", .02}}}, {"numerics", {{"reconstruction", "gradient"}, {"faceFallback", false}, {"viscousGradient", "polynomial"}}}}}};
    const auto factory = [](DNDS::index, const auto &, const DNDS::MPIInfo &domainMPI)
    { return CauchyTest::PeriodicQuads(domainMPI, 3); };
    input["output"]["checkpointHdfChunkSize"] = 65536;
    input["output"]["checkpointHdfDeflateLevel"] = 4;
    const auto oldConfig = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    C::Simulation source(oldConfig, mpi.comm, factory);
    source.WriteCheckpoint(path, false);
    if (mpi.rank == 0)
    {
        const auto file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        REQUIRE(file >= 0);
        const auto dataset = H5Dopen(file, "state_field_0/values", H5P_DEFAULT);
        REQUIRE(dataset >= 0);
        const auto properties = H5Dget_create_plist(dataset);
        hsize_t chunk = 0;
        CHECK(H5Pget_chunk(properties, 1, &chunk) == 1);
        CHECK(chunk == 65536);
        unsigned flags = 0, level = 0;
        size_t count = 1;
        CHECK(H5Pget_filter_by_id2(properties, H5Z_FILTER_DEFLATE, &flags, &count, &level, 0, nullptr, nullptr) >= 0);
        CHECK(level == 4);
        H5Pclose(properties);
        H5Dclose(dataset);
        H5Fclose(file);
    }
    input["defaults"]["equation"]["rans"]["desMode"] = "WMLES";
    const auto current = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    const auto selected = C::Simulation::ResolveRestartConfiguration(current, path, mpi.comm);
    CHECK(selected.Domains()[0].settings.equation.rans.desMode == DNDS::Physics::RANS::SAHybridMode::WMLES);
    C::Simulation target(selected, mpi.comm, factory);
    target.ReadCheckpoint(path, C::CheckpointLoadMode::MeansOnly);
    const auto a = source.GetDomain(0).Dofs().CoupledField().Owned().Read();
    const auto b = target.GetDomain(0).Dofs().CoupledField().Owned().Read();
    REQUIRE(a.View().Width() == 6);
    for (DNDS::index cell = 0; cell < a.View().RowCount(); ++cell)
        for (int component = 0; component < 6; ++component)
            CHECK(a.View()(cell, component) == b.View()(cell, component));
    input["restart"]["policies"]["/domains/0/settings/equation/rans"] = "fromCheckpoint";
    const auto restored = C::Simulation::ResolveRestartConfiguration(
        C::SimulationConfig::ResolveCollective(input, mpi.comm), path, mpi.comm);
    CHECK(restored.Domains()[0].settings.equation.rans.desMode == DNDS::Physics::RANS::SAHybridMode::IDDES);
    input["restart"]["policies"]["/domains/0/settings/equation/rans"] = "checkConsistency";
    CHECK_THROWS(C::Simulation::ResolveRestartConfiguration(
        C::SimulationConfig::ResolveCollective(input, mpi.comm), path, mpi.comm));
    Remove({path});
}
TEST_CASE("Configured RANS BDF2 restores all fields across layouts and rejects changed model metadata")
{
    for (bool twoEquation : {false, true})
    {
        const auto path = Path("cauchy-sa-history-");
        C::DomainSettings settings;
        settings.equation.transport = "NewtonianFourier";
        settings.equation.viscosity = .001;
        settings.equation.rans.model = "SA";
        settings.equation.rans.viscosityReference = .01;
        settings.initialPrimitive = {1, .1, 0, 0, 1};
        settings.initialRANS = {{"rhoNuTilde", .02}};
        if (twoEquation)
        {
            settings.equation.rans.model = "KOmegaSST";
            settings.initialRANS = {{"rhoK", .02}, {"rhoOmega", .1}};
            settings.numerics.ransState.referenceConservative = settings.initialRANS;
        }
        settings.execution.layout = "soa";
        settings.execution.fieldGrouping = "equationBlocks";
        settings.execution.hostThreads = 2;
        settings.numerics.reconstruction = "variational";
        settings.numerics.cfv.maxOrder = 2;
        settings.numerics.reconstructionIterations = 4;
        settings.numerics.faceFallback = false;
        settings.numerics.limiter = "none";
        settings.numerics.viscousGradient = "polynomial";
        settings.implicit.diagonal = "block";
        settings.implicit.residualComponents = twoEquation ? std::vector<std::string>{"rho", "rhoK", "rhoOmega"} : std::vector<std::string>{"rho", "rhoNuTilde"};
        settings.implicit.linear.method = "gmres";
        settings.implicit.linear.preconditioner = "ilu";
        C::TimeSettings time;
        time.method = "bdf2";
        const auto config = C::SimulationConfig::Resolve({{"defaults", settings}, {"time", time}}, mpi.size);
        const auto mesh = CauchyTest::PeriodicQuads(mpi, 4);
        CHECK_FALSE(mesh->HasNodeWallDist());
        C::Domain source("sa", mesh, config.Domains()[0].settings, config.Time());
        CHECK(mesh->HasNodeWallDist());
        CHECK(source.Dofs().PhysicalFieldNumber() == 2);
        {
            auto state = source.Dofs();
            auto write = state.WriteOwned();
            const auto sa = write.Block("rans");
            for (DNDS::index iCell = 0; iCell < mesh->NumCell(); ++iCell)
                sa(iCell, 0) *= 1 + .02 * std::sin(6.283185307179586 * source.Discretization().Metrics().GetCellCent(iCell)[0]);
        }
        CHECK(source.StableStep(.5) > 0);
        REQUIRE(source.Advance(1e-4).accepted);
        REQUIRE(source.Advance(2e-4).accepted);
        REQUIRE(!source.LastImplicitStages().empty());
        CHECK(source.LastImplicitStages().back().converged);
        const C::Json metadata = config.Root();
        auto olderConfig = metadata;
        olderConfig["domains"][0]["settings"]["equation"]["rans"].erase("useQCR");
        source.WriteCheckpoint(path, olderConfig, true);
        std::string olderModel;
        {
            auto file = std::make_shared<DNDS::Serializer::SerializerH5>(mpi);
            file->OpenFile(path, true);
            std::string text;
            file->ReadString("metadata_json", text);
            auto description = C::Json::parse(text);
            CHECK(description.at("flow").at("rans").at("model") == settings.equation.rans.model);
            description["flow"]["rans"].erase("useQCR");
            olderModel = description.dump();
            file->CloseFile();
        }
        // Emulate the actual earlier on-disk model metadata, not just an old
        // caller config. Write the shorter JSON into its fixed-size attribute.
        DNDS::MPI::LocalStage(mpi, [&]
                              {
            if (mpi.rank != 0) return;
            const auto file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
            DNDS_check_throw_info(file >= 0, "cannot edit checkpoint fixture metadata");
            const auto attribute = H5Aopen(file, "metadata_json", H5P_DEFAULT), type = H5Aget_type(attribute);
            const auto size = H5Tget_size(type);
            DNDS_check_throw_info(H5Tis_variable_str(type) == 0 && olderModel.size() <= size, "fixture metadata string shape changed");
            olderModel.resize(size, '\0');
            CHECK(H5Awrite(attribute, type, olderModel.data()) >= 0);
            H5Tclose(type); H5Aclose(attribute); H5Fclose(file); });
        settings.execution.layout = "aosoa32";
        settings.execution.fieldGrouping = "coupled";
        C::Domain restored("sa", mesh, settings, time);
        CHECK(restored.Dofs().PhysicalFieldNumber() == 1);
        restored.ReadCheckpoint(path, metadata);
        const auto compare = [&](double tolerance)
        {
            const auto a = source.Dofs().ReadOwned(), b = restored.Dofs().ReadOwned();
            for (const auto *name : {"flow", "rans"})
            {
                const auto u = a.Block(name), v = b.Block(name);
                for (DNDS::index iCell = 0; iCell < mesh->NumCell(); ++iCell)
                    for (DNDS::index j = 0; j < u.ComponentNumber(); ++j)
                        CHECK(std::abs(u(iCell, j) - v(iCell, j)) <= tolerance);
            }
        };
        compare(0);
        CHECK(restored.PreviousTimeStep() == source.PreviousTimeStep());
        REQUIRE(source.Advance(1.5e-4).accepted);
        REQUIRE(restored.Advance(1.5e-4).accepted);
        compare(2e-12);
        settings.equation.rans.useQCR = true;
        C::Domain different("sa", mesh, settings, time);
        const C::EquationDofOperations::Binding before(different.Dofs());
        auto strict = metadata;
        strict["domains"][0]["settings"]["equation"]["rans"]["useQCR"] = true;
        strict["restart"]["policies"]["/domains/0/settings/equation/rans"] = "checkConsistency";
        CHECK_THROWS(different.ReadCheckpoint(path, strict));
        CHECK_NOTHROW(before.Check(different.Dofs(), true));
        Remove({path});
    }
}
TEST_CASE("Legacy numerical defaults remain mandatory for exact internal restart")
{
    const C::Json activePP{{"defaults", {{"numerics", {{"positivity", true}}}}}};
    const auto config = C::SimulationConfig::ResolveCollective(activePP, mpi.comm);
    for (const auto *field : {"riemann/useStencil", "positivityReconstruction"})
    {
        CAPTURE(field);
        auto saved = config.Root();
        auto &numerics = saved["domains"][0]["settings"]["numerics"];
        if (std::string(field) == "riemann/useStencil")
            numerics["riemann"].erase("useStencil");
        else
            numerics.erase("positivityReconstruction");
        CHECK(C::CheckpointMetadata::ConfigurationSelected(saved, config.Root(), false));
        CHECK_FALSE(C::CheckpointMetadata::ConfigurationSelected(saved, config.Root(), true));
        auto input = C::Json{{"restart", {{"defaultPolicy", "fromCheckpoint"}}}};
        const auto restored = C::SimulationConfig::ResolveCollective(input, mpi.comm).WithCheckpointConfiguration(saved, mpi.size);
        CHECK(C::CheckpointMetadata::ConfigurationSelected(saved, restored.Root(), true));
    }
}
TEST_CASE("Older viscous archives retain primitive gradients and reject a silent polynomial method change")
{
    const auto path = Path("cauchy-viscous-policy-");
    const C::Json input{{"defaults", {{"equation", {{"transport", "NewtonianFourier"}, {"viscosity", .02}}}}}};
    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    const auto mesh = CauchyTest::PeriodicQuads(mpi, 2);
    C::Domain source("flow", mesh, config.Domains()[0].settings);
    Initialize(source);
    auto old = config.Root();
    auto &numerics = old["domains"][0]["settings"]["numerics"];
    for (const auto *name : {"viscousGradient", "viscousLimited", "noGRPOnWall"})
        numerics.erase(name);
    numerics.erase("firstOrderConvection");
    numerics.erase("resolvedCellOmega");
    source.WriteCheckpoint(path, old);
    C::Domain restored("flow", mesh, config.Domains()[0].settings);
    CHECK_NOTHROW(restored.ReadCheckpoint(path, config.Root()));
    {
        const auto a = source.Dofs().CoupledField().Owned().Read(), b = restored.Dofs().CoupledField().Owned().Read();
        for (DNDS::index iCell = 0; iCell < mesh->NumCell(); ++iCell)
            for (int j = 0; j < 5; ++j)
                CHECK(a.View<R::UniformTableRows>()(iCell, j) == b.View<R::UniformTableRows>()(iCell, j));
    }
    auto polynomialInput = input;
    polynomialInput["restart"]["policies"]["/domains/0/settings/numerics/viscousGradient"] = "checkConsistency";
    polynomialInput["defaults"]["numerics"]["viscousGradient"] = "polynomial";
    const auto polynomial = C::SimulationConfig::ResolveCollective(polynomialInput, mpi.comm);
    C::Domain changed("flow", mesh, polynomial.Domains()[0].settings);
    const auto version = changed.Dofs().CoupledField().Owned().Version();
    CHECK_THROWS(changed.ReadCheckpoint(path, polynomial.Root()));
    CHECK(changed.Dofs().CoupledField().Owned().Version() == version);
    auto meanConvection = config.Root();
    meanConvection["restart"]["policies"]["/domains/0/settings/numerics/firstOrderConvection"] = "checkConsistency";
    meanConvection["domains"][0]["settings"]["numerics"]["firstOrderConvection"] = true;
    CHECK_THROWS(restored.ReadCheckpoint(path, meanConvection));
    auto forced = config.Root();
    auto &acm = forced["domains"][0]["settings"];
    acm["equation"]["system"] = "incompressibleACM";
    acm["equation"]["transport"] = "Newtonian";
    acm["equation"]["rans"]["model"] = "KOmegaSST";
    auto &wall = acm["numerics"];
    wall["viscousGradient"] = "polynomial";
    wall["limiter"] = "Barth";
    wall["resolvedCellOmega"] = true;
    const auto centered = C::CheckpointMetadata::CompatibleConfig(forced);
    wall["firstLayerWallDistanceMethod"] = "halfMaxNodal";
    CHECK(C::CheckpointMetadata::CompatibleConfig(forced) != centered);
    wall["firstLayerWallDistanceMethod"] = "cellCenter";
    wall["viscousLimited"] = false;
    CHECK(C::CheckpointMetadata::CompatibleConfig(forced) != centered);
    Remove({path});
}
TEST_CASE("Resume compares active pressure blending across legacy and named selections")
{
    auto current = C::SimulationConfig::Resolve(C::Json::object(), 1).Root();
    auto &fields = current["domains"][0]["settings"]["numerics"]["riemann"];
    fields["dissipationMode"] = "constant";
    fields["dissipationCoefficient"] = .1;
    fields["pressureBlendFlux"] = "LLF";
    auto previous = current;
    auto &old = previous["domains"][0]["settings"]["numerics"]["riemann"];
    old.erase("pressureRatioStart");
    old.erase("pressureRatioFull");
    old["pressureLLFBlendStart"] = 1.05;
    old["pressureLLFBlendFull"] = 2.;
    old.erase("pressureBlendFlux");
    old["pressureLLFBlend"] = true;
    CHECK(C::CheckpointMetadata::CompatibleConfig(current) == C::CheckpointMetadata::CompatibleConfig(previous));
    fields["pressureBlendFlux"] = "HLLE";
    CHECK(C::CheckpointMetadata::CompatibleConfig(current) != C::CheckpointMetadata::CompatibleConfig(previous));
    fields["pressureBlendFlux"] = "LLF";
    fields["pressureRatioFull"] = 3.;
    CHECK(C::CheckpointMetadata::CompatibleConfig(current) != C::CheckpointMetadata::CompatibleConfig(previous));
}
TEST_CASE("Older physical-boundary archives omit inactive composition without invalidating restart")
{
    const auto path = Path("cauchy-boundary-composition-");
    const C::Json input{{"defaults", {{"mesh", {{"dimension", 3}}}, {"boundaries", {{"7", {{"kind", "extrapolate"}}}}}}}};
    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    const auto mesh = CFVTest::CartesianHexes(mpi, 1);
    C::Domain source("flow", mesh, config.Domains()[0].settings);
    auto old = config.Root();
    old["domains"][0]["settings"]["boundaries"]["7"].erase("massFractions");
    source.WriteCheckpoint(path, old);
    C::Domain restored("flow", mesh, config.Domains()[0].settings);
    CHECK_NOTHROW(restored.ReadCheckpoint(path, config.Root()));
    const auto version = restored.Dofs().CoupledField().Owned().Version();
    auto changed = config.Root();
    changed["domains"][0]["settings"]["boundaries"]["7"]["massFractions"] = C::Json{{"H2", .1}};
    changed["restart"]["policies"]["/domains/0/settings/boundaries/7/massFractions"] = "checkConsistency";
    CHECK_THROWS(restored.ReadCheckpoint(path, changed));
    CHECK(restored.Dofs().CoupledField().Owned().Version() == version);
    Remove({path});
}
TEST_CASE("Checkpoint changes MPI partition and polynomial degree using persistent cell IDs with cold reconstruction")
{
    const auto plain = Path("cauchy-id-plain-"), polynomial = plain + ".rec.h5", cold = plain + ".cold.h5";
    C::Json input{{"defaults", {{"numerics", {{"reconstruction", "variational"}, {"reconstructionIterations", 40}, {"cfv", {{"maxOrder", 2}}}}}}}};
    MPI_Comm writerComm = MPI_COMM_NULL;
    const int writerRanks = std::max(1, mpi.size / 2);
    MPI_Comm_split(mpi.comm, mpi.rank < writerRanks ? 0 : MPI_UNDEFINED, mpi.rank, &writerComm);
    if (writerComm != MPI_COMM_NULL)
    {
        {
            const DNDS::MPIInfo writers(writerComm);
            const auto config = C::SimulationConfig::ResolveCollective(input, writerComm);
            C::Domain source("fluid", CauchyTest::PeriodicQuads(writers, 6), config.Domains()[0].settings);
            Initialize(source);
            source.Residual().CoupledField();
            source.WriteCheckpoint(plain, config.Root());
            source.WriteCheckpoint(polynomial, config.Root(), true);
            auto serializer = std::make_shared<DNDS::Serializer::SerializerH5>(writers);
            serializer->OpenFile(plain, true);
            const auto keys = serializer->ListCurrentPath();
            CHECK_FALSE(keys.count("mesh_topology"));
            CHECK_FALSE(keys.count("mesh_coordinates"));
            CHECK_FALSE(keys.count("native_mesh"));
            CHECK_FALSE(keys.count("reconstruction_field_0"));
            CHECK(serializer->ListCurrentPath().count("metadata_json") == 1);
            serializer->CloseFile();
            serializer->OpenFile(polynomial, true);
            std::string metadataText;
            serializer->ReadString("metadata_json", metadataText);
            const auto descriptor = C::Json::parse(metadataText).at("reconstruction_storage");
            const auto archive = C::StateArchive::Read(serializer, "reconstruction_field_", descriptor, writers,
                                                       DNDS::Serializer::ArrayGlobalOffset_Unknown);
            REQUIRE(archive.fields.size() == 1);
            const auto &rec = archive.fields[0];
            serializer->CloseFile();
            double norm = 0;
            {
                const auto read = rec.Read();
                for (DNDS::index iCell = 0; iCell < rec.RowCount(); ++iCell)
                    for (DNDS::index j = 0; j < rec.RowSize(iCell); ++j)
                        norm += std::abs(read.View()(iCell, j));
            }
            MPI_Allreduce(MPI_IN_PLACE, &norm, 1, MPI_DOUBLE, MPI_SUM, writerComm);
            CHECK(norm > 1e-8); // A zero fixture could not prove cold-start conversion.
        }
        MPI_Comm_free(&writerComm);
    }
    MPI_Barrier(mpi.comm);
    input["defaults"]["numerics"]["cfv"]["maxOrder"] = 3;
    // Iteration budgets/tolerances are restart controls, not stored physics.
    // Retune them together with the existing degree/layout/partition migration.
    input["defaults"]["numerics"]["reconstructionIterations"] = 80;
    input["defaults"]["numerics"]["reconstructionTolerance"] = 1e-12;
    input["defaults"]["execution"]["layout"] = "soa";
    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    auto targetMesh = CauchyTest::PeriodicQuads(mpi, 6);
    std::vector<DNDS::index> before;
    for (DNDS::index iCell = 0; iCell < targetMesh->NumCell(); ++iCell)
        before.push_back(targetMesh->OriginalEntityId(DNDS::Geom::EntityKind::Cell, iCell));
    targetMesh->ReorderLocalCells();
    DNDS::index changed = 0;
    for (DNDS::index iCell = 0; iCell < targetMesh->NumCell(); ++iCell)
        changed += before[iCell] != targetMesh->OriginalEntityId(DNDS::Geom::EntityKind::Cell, iCell);
    MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_INT64_T, MPI_SUM, mpi.comm);
    CHECK(changed > 0); // Prove this fixture exercises a real mesh permutation.
    C::Domain target("fluid", targetMesh, config.Domains()[0].settings);
    for (const auto &path : {plain, polynomial})
    {
        target.ReadCheckpoint(path, config.Root());
        const auto read = target.Dofs().CoupledField().Owned().Read();
        const auto values = read.View<R::UniformTableRows>();
        for (DNDS::index iCell = 0; iCell < values.RowCount(); ++iCell)
        {
            const auto expected = Wave(target, iCell);
            for (int j = 0; j < 5; ++j)
                CHECK(values(iCell, j) == expected[j]);
        }
    }
    auto incompatible = config.Root();
    incompatible["domains"][0]["settings"]["numerics"]["flux"] = "Roe";
    incompatible["restart"]["policies"]["/domains/0/settings/numerics/flux"] = "checkConsistency";
    const auto version = target.Dofs().CoupledField().Owned().Version();
    CHECK_THROWS(target.ReadCheckpoint(plain, incompatible));
    CHECK(target.Dofs().CoupledField().Owned().Version() == version);
    target.WriteCheckpoint(cold, config.Root(), true);
    auto serializer = std::make_shared<DNDS::Serializer::SerializerH5>(mpi);
    serializer->OpenFile(cold, true);
    std::string metadataText;
    serializer->ReadString("metadata_json", metadataText);
    const auto descriptor = C::Json::parse(metadataText).at("reconstruction_storage");
    const auto archive = C::StateArchive::Read(serializer, "reconstruction_field_", descriptor, mpi,
                                               DNDS::Serializer::ArrayGlobalOffset_Unknown);
    REQUIRE(archive.fields.size() == 1);
    const auto &coefficients = archive.fields[0];
    serializer->CloseFile();
    {
        const auto read = coefficients.Read();
        CHECK(coefficients.Layout().Width() == 45);
        for (DNDS::index iCell = 0; iCell < coefficients.RowCount(); ++iCell)
            for (DNDS::index j = 0; j < coefficients.RowSize(iCell); ++j)
                CHECK(read.View()(iCell, j) == 0);
    }
    Remove({plain, polynomial, cold});
}
TEST_CASE("ACM BDF2 restart preserves the pressure gauge and differential history")
{
    const auto path = Path("cauchy-acm-history-");
    C::DomainSettings settings;
    settings.equation.system = "incompressibleACM";
    settings.equation.eos = "none";
    settings.equation.acmPressureMean = 0;
    settings.equation.referenceScales = {{"rho0", 1}, {"U0", 1}, {"L0", 1}, {"T0", 300}};
    settings.initialState = {{"type", "primUP"}, {"state", {.5, 0, 0, -2}}};
    settings.numerics.reconstruction = "constant";
    settings.implicit.jacobianAction = "assembled";
    settings.implicit.diagonal = "block";
    C::TimeSettings time;
    time.method = "bdf2";
    auto mesh = CauchyTest::PeriodicQuads(mpi, 4);
    C::Domain direct("acm", mesh, settings, time);
    REQUIRE(direct.CaptureStateSnapshot(false).PressureGauge() == std::optional<DNDS::real>(0));
    settings.equation.acmPressureMean.reset();
    C::Domain resumed("acm", mesh, settings, time);
    REQUIRE(resumed.CaptureStateSnapshot(false).PressureGauge() == std::optional<DNDS::real>(-2));
    {
        auto write = direct.Dofs().WriteOwned();
        const auto flow = write.Block("flow");
        for (DNDS::index iCell = 0; iCell < flow.RowCount(); ++iCell)
            flow(iCell, 1) = .1 * std::sin(2 * 3.141592653589793 * direct.Discretization().Metrics().GetCellCent(iCell)[0]);
    }
    REQUIRE(direct.Advance(.01).accepted);
    REQUIRE(direct.Advance(.007).accepted);
    const C::Json metadata{{"case", "ACM restart"}};
    direct.WriteCheckpoint(path, metadata, true);
    resumed.ReadCheckpoint(path, metadata);
    CHECK(resumed.CaptureStateSnapshot(false).PressureGauge() == std::optional<DNDS::real>(0));
    REQUIRE(resumed.PreviousTimeStep() == .007);
    REQUIRE(direct.Advance(.008).accepted);
    REQUIRE(resumed.Advance(.008).accepted);
    auto a = direct.Dofs().ReadOwned(), b = resumed.Dofs().ReadOwned();
    double difference = 0;
    for (DNDS::index iCell = 0; iCell < a.Block("flow").RowCount(); ++iCell)
        for (int j = 0; j < 4; ++j)
            difference = std::max(difference, std::abs(a.Block("flow")(iCell, j) - b.Block("flow")(iCell, j)));
    CHECK(difference < 1e-14);
    Remove({path});
}
TEST_CASE("A mean-only initial checkpoint can seed a different nonlinear stage policy")
{
    const auto path = Path("cauchy-initial-method-");
    C::DomainSettings settings;
    const auto mesh = CauchyTest::PeriodicQuads(mpi, 4);
    C::TimeSettings time;
    time.method = "bdf1";
    C::Domain source("fluid", mesh, settings, time);
    Initialize(source);
    time.method = "ditr";
    C::Domain restored("fluid", mesh, settings, time);
    const C::Json metadata{{"case", "initial means"}};
    source.WriteCheckpoint(path, metadata, false);
    restored.ReadCheckpoint(path, metadata);
    REQUIRE(restored.Time() == 0);
    const auto expected = source.Dofs().ReadOwned();
    const auto actual = restored.Dofs().ReadOwned();
    for (DNDS::index iCell = 0; iCell < actual.Block("flow").RowCount(); ++iCell)
        for (int j = 0; j < 5; ++j)
            CHECK(actual.Block("flow")(iCell, j) == expected.Block("flow")(iCell, j));
    Remove({path});
}
TEST_CASE("ACM internal restart adopts the stored absolute pressure target")
{
    C::DomainSettings settings;
    settings.equation.system = "incompressibleACM";
    settings.equation.eos = "none";
    settings.equation.acmPressureMean = 3.25;
    settings.equation.referenceScales = {{"rho0", 1}, {"U0", 1}, {"L0", 1}, {"T0", 300}};
    settings.initialState = {{"type", "primUP"}, {"state", {.5, 0., 0., -2.}}};
    settings.numerics.reconstruction = "constant";
    settings.implicit.jacobianAction = "assembled";
    settings.implicit.diagonal = "block";
    settings.implicit.iterations = settings.implicit.minIterations = 3;
    C::TimeSettings time;
    time.method = "bdf1";
    auto mesh = CauchyTest::PeriodicQuads(mpi, 4);
    C::Domain direct("acm", mesh, settings, time);
    const auto path = Path("cauchy-acm-internal-");
    C::OutputSettings output;
    output.implicit.exactCheckpoint = true;
    const C::Json metadata{{"case", "ACM internal restart"}, {"output", output}};
    bool written = false;
    direct.SetQuiescentObserver([&](const C::NonlinearSolveState &state)
                                {
        if (!written && !state.terminal)
        {
            direct.WriteInternalCheckpoint(path, metadata, state);
            written = true;
        } });
    REQUIRE(direct.Advance(.01).accepted);
    REQUIRE(written);

    settings.equation.acmPressureMean.reset();
    C::Domain resumed("acm", mesh, settings, time);
    resumed.ReadCheckpoint(path, metadata);
    CHECK(resumed.CaptureStateSnapshot(false).PressureGauge() == std::optional<DNDS::real>(3.25));
    REQUIRE(resumed.Advance(.01).accepted);
    CHECK(direct.Time() == resumed.Time());
    auto a = direct.Dofs().ReadOwned(), b = resumed.Dofs().ReadOwned();
    for (DNDS::index iCell = 0; iCell < a.Block("flow").RowCount(); ++iCell)
        for (int j = 0; j < 4; ++j)
            CHECK(a.Block("flow")(iCell, j) == b.Block("flow")(iCell, j));
    Remove({path});
}

TEST_CASE("Implicit restart preserves variable BDF2 history and rebuilds live DITR stage bindings")
{
    for (const std::string method : {"bdf2", "ditr"})
    {
        const auto path = Path("cauchy-" + method + "-history-");
        C::DomainSettings settings;
        settings.numerics.reconstruction = "variational";
        settings.numerics.cfv.maxOrder = 2;
        settings.numerics.reconstructionIterations = 80;
        settings.numerics.reconstructionTolerance = 1e-11;
        settings.implicit.minIterations = 0;
        settings.implicit.relativeTolerance = 1e-9;
        settings.implicit.linear.relativeTolerance = 1e-3;
        C::TimeSettings time;
        time.method = method;
        const auto mesh = CauchyTest::PeriodicQuads(mpi, 4);
        C::Domain source("flow", mesh, settings, time), restored("flow", mesh, settings, time);
        Initialize(source);
        REQUIRE(source.Advance(.001).accepted);
        REQUIRE(source.Advance(.002).accepted);
        const C::Json metadata{{"test", method + " native continuation"}};
        source.WriteCheckpoint(path, metadata, true);
        if (method == "ditr")
            REQUIRE(restored.Advance(.0007).accepted); // build an old intermediate binding before replacement
        const auto oldTime = restored.Time();
        const auto oldDt = restored.PreviousTimeStep();
        const auto oldStep = restored.Epoch().acceptedStep;
        std::optional<R::Array<double>::ReadLease> held;
        if (mpi.rank == 0)
            held.emplace(restored.Dofs().CoupledField().Owned().Read());
        CHECK_THROWS(restored.ReadCheckpoint(path, metadata));
        CHECK(restored.Time() == oldTime);
        CHECK(restored.PreviousTimeStep() == oldDt);
        CHECK(restored.Epoch().acceptedStep == oldStep);
        held.reset();
        restored.ReadCheckpoint(path, metadata);
        CHECK(restored.Time() == source.Time());
        CHECK(restored.PreviousTimeStep() == .002);
        CHECK(restored.Epoch().acceptedStep == source.Epoch().acceptedStep);
        REQUIRE(source.Advance(.0015).accepted);
        REQUIRE(restored.Advance(.0015).accepted);
        const auto a = source.Dofs().CoupledField().Owned().Read(), b = restored.Dofs().CoupledField().Owned().Read();
        for (DNDS::index iCell = 0; iCell < source.Discretization().Metrics().NumCell(); ++iCell)
            for (int j = 0; j < 5; ++j)
                CHECK(a.View()(iCell, j) == b.View()(iCell, j));
        Remove({path});
    }
}
TEST_CASE("Restart dt growth reads the accepted scalar and supports files predating it")
{
    for (const std::string method : {"bdf2", "trapz"})
    {
        const auto path = Path("cauchy-previous-step-" + method);
        const C::Json metadata{{"test", "physical timestep history"}};
        C::DomainSettings settings;
        settings.numerics.reconstruction = "constant";
        settings.implicit.minIterations = 0;
        C::TimeSettings time;
        time.method = method;
        time.positivity.enabled = true;
        auto mesh = CauchyTest::PeriodicQuads(mpi, 4);
        C::Domain source("flow", mesh, settings, time), restored("flow", mesh, settings, time);
        REQUIRE(source.Advance(.001).accepted);
        REQUIRE(source.Advance(.002).accepted);
        source.WriteCheckpoint(path, metadata);
        restored.ReadCheckpoint(path, metadata);
        CHECK(restored.PreviousTimeStep() == .002);
        CHECK(restored.LimitPhysicalStep(.006).dt == .004);
        DNDS::MPI::LocalStage(mpi, [&]
                              {
            if (mpi.rank == 0)
            {
                const auto file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
                DNDS_check_throw_info(file >= 0, "cannot open legacy-dt test fixture");
                const auto removed = H5Adelete(file, "last_accepted_dt");
                H5Fclose(file);
                DNDS_check_throw_info(removed >= 0, "cannot remove accepted-dt fixture attribute");
            } });
        restored.ReadCheckpoint(path, metadata);
        CHECK(restored.PreviousTimeStep() == (method == "bdf2" ? .002 : 0));
        CHECK(restored.LimitPhysicalStep(.006).dt == (method == "bdf2" ? .004 : .006));
        // Nonfinite, impossible-clock and conflicting-history scalar input
        // must fail before publishing means or changing accepted history.
        for (const double invalid : {std::numeric_limits<double>::quiet_NaN(), .1, method == "bdf2" ? .001 : -.001})
        {
            source.WriteCheckpoint(path, metadata);
            DNDS::MPI::LocalStage(mpi, [&]
                                  {
                if (mpi.rank == 0)
                {
                    const auto file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
                    DNDS_check_throw_info(file >= 0, "cannot open invalid-dt test fixture");
                    const auto attribute = H5Aopen(file, "last_accepted_dt", H5P_DEFAULT);
                    DNDS_check_throw_info(attribute >= 0, "missing accepted-dt fixture attribute");
                    const auto written = H5Awrite(attribute, H5T_NATIVE_DOUBLE, &invalid);
                    H5Aclose(attribute); H5Fclose(file);
                    DNDS_check_throw_info(written >= 0, "cannot write invalid accepted-dt fixture");
                } });
            const auto version = restored.Dofs().CoupledField().Owned().Version();
            const auto previous = restored.PreviousTimeStep(), clock = restored.Time();
            CHECK_THROWS(restored.ReadCheckpoint(path, metadata));
            CHECK(restored.Dofs().CoupledField().Owned().Version() == version);
            CHECK(restored.PreviousTimeStep() == previous);
            CHECK(restored.Time() == clock);
        }
        Remove({path});
    }
}
TEST_CASE("CGNS checkpoint remains physical across independently built MPI partitions")
{
    const auto path = Path("cauchy-cgns-repartition-");
    // Check fixture availability before splitting writer participants. An absent
    // mesh must fail all ranks, not leave nonwriters waiting after a writer exits.
    DNDS::MPI::LocalStage(mpi, []
                          { DNDS_check_throw_info(std::filesystem::is_regular_file(std::string(DNDS_TEST_SOURCE_ROOT) + "/data/mesh/IV10_20.cgns"),
                                                  "checkpoint partition test requires data/mesh/IV10_20.cgns"); });
    C::Json input{{"defaults", {{"mesh", {{"file", std::string(DNDS_TEST_SOURCE_ROOT) + "/data/mesh/IV10_20.cgns"}, {"dimension", 2}, {"periodicLengths", {10, 10, 0}}, {"boundaryIds", {{"PERIODIC_1", -1}, {"PERIODIC_1_DONOR", -4}, {"PERIODIC_2", -2}, {"PERIODIC_2_DONOR", -5}}}}}, {"numerics", {{"reconstruction", "constant"}, {"cfv", {{"maxOrder", 1}}}}}}}};
    bool acm = false;
    SUBCASE("compressible perfect gas") {}
    SUBCASE("ACM accepted step with an absolute pressure target")
    {
        acm = true;
        auto &defaults = input["defaults"];
        defaults["equation"] = {{"system", "incompressibleACM"}, {"eos", "none"}, {"acmPressureMean", 3.25}, {"referenceScales", {{"rho0", 1}, {"U0", 1}, {"L0", 1}, {"T0", 300}}}};
        defaults["initialState"] = {{"type", "primUP"}, {"state", {.31, -.12, .07, -1}}};
        defaults["implicit"] = {{"diagonal", "block"}, {"jacobianAction", "assembled"}};
        input["time"] = {{"method", "bdf1"}};
    }
    const auto value = [acm](const C::Domain &domain, DNDS::index iCell)
    {
        const auto id = domain.Discretization().Mesh().OriginalEntityId(DNDS::Geom::EntityKind::Cell, iCell);
        if (acm)
            return C::FlowState{.31, -.12, .07, 3.25 + .01 * (id % 5), 0};
        return domain.Equation().Gas().Conservative({1 + .0001 * id, .31, -.12, .07, 1.2});
    };
    MPI_Comm writerComm = MPI_COMM_NULL;
    MPI_Comm_split(mpi.comm, mpi.rank < std::max(1, mpi.size / 2) ? 0 : MPI_UNDEFINED, mpi.rank, &writerComm);
    if (writerComm != MPI_COMM_NULL)
    {
        {
            const auto config = C::SimulationConfig::ResolveCollective(input, writerComm);
            C::Simulation simulation(config, writerComm);
            auto &domain = simulation.GetDomain(0);
            if (acm)
                REQUIRE(simulation.Advance(.001).accepted);
            {
                auto write = domain.Dofs().CoupledField().Owned().Write();
                for (DNDS::index iCell = 0; iCell < domain.Discretization().Metrics().NumCell(); ++iCell)
                {
                    const auto expected = value(domain, iCell);
                    for (int j = 0; j < (acm ? 4 : 5); ++j)
                        write.View()(iCell, j) = expected[j];
                }
            }
            domain.WriteCheckpoint(path, config.Root());
        }
        MPI_Comm_free(&writerComm);
    }
    MPI_Barrier(mpi.comm);
    if (acm)
        input["defaults"]["equation"].erase("acmPressureMean");
    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    C::Simulation restored(config, mpi.comm);
    restored.ReadCheckpoint(path);
    const auto &domain = restored.GetDomain(0);
    const auto read = domain.Dofs().CoupledField().Owned().Read();
    for (DNDS::index iCell = 0; iCell < domain.Discretization().Metrics().NumCell(); ++iCell)
    {
        const auto expected = value(domain, iCell);
        for (int j = 0; j < (acm ? 4 : 5); ++j)
            CHECK(read.View()(iCell, j) == expected[j]);
    }
    if (acm)
    {
        CHECK(domain.CaptureStateSnapshot(false).PressureGauge() == std::optional<DNDS::real>(3.25));
        CHECK(domain.Time() == .001);
    }
    Remove({path});
}
TEST_CASE("Rigid motion restart retains absolute-state convention and BDF history")
{
    const auto path = Path("cauchy-rigid-frame-");
    const C::Json input{{"defaults", {{"motion", {{"angularVelocity", {0, 0, .2}}, {"center", {.4, .3, 0}}}}, {"numerics", {{"reconstruction", "constant"}}}}}, {"time", {{"method", "bdf2"}}}};
    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    const auto mesh = CauchyTest::PeriodicQuads(mpi, 3);
    C::Domain source("flow", mesh, config.Domains()[0].settings, config.Time());
    REQUIRE(source.Advance(.001).accepted);
    const C::Json outputController{{"schema_version", 1}, {"test_cursor", 9}};
    source.WriteCheckpoint(path, config.Root(), false, outputController);
    {
        auto serializer = std::make_shared<DNDS::Serializer::SerializerH5>(mpi);
        serializer->OpenFile(path, true);
        std::string metadata;
        serializer->ReadString("metadata_json", metadata);
        std::string output;
        serializer->ReadString("output_controller_json", output);
        CHECK(C::Json::parse(output) == outputController);
        const auto frame = C::Json::parse(metadata)["frame"];
        CHECK(frame["convention"] == "absolute-velocity-and-energy-in-mesh-axes");
        CHECK(frame["law"]["angularVelocity"][2] == .2);
        CHECK(frame["rotation_column_major"].size() == 9);
        serializer->CloseFile();
    }
    C::Domain restored("flow", mesh, config.Domains()[0].settings, config.Time());
    restored.ReadCheckpoint(path, config.Root());
    CHECK(restored.Time() == source.Time());
    REQUIRE(source.Advance(.002).accepted);
    REQUIRE(restored.Advance(.002).accepted);
    const auto a = source.Dofs().CoupledField().Owned().Read(), b = restored.Dofs().CoupledField().Owned().Read();
    const auto u = a.View<R::UniformTableRows>(), v = b.View<R::UniformTableRows>();
    for (DNDS::index iCell = 0; iCell < u.RowCount(); ++iCell)
        for (int j = 0; j < 5; ++j)
            CHECK(u(iCell, j) == v(iCell, j));
    Remove({path});
}
TEST_CASE("Internal checkpoint scope selects current stage means or exact restart payloads")
{
    for (const bool steady : {true, false})
        for (const bool exact : {true, false})
        {
            CAPTURE(steady);
            CAPTURE(exact);
            const auto path = Path("cauchy-internal-means-");
            C::Json input{
                {"defaults", {{"mesh", {{"dimension", 2}}}, {"numerics", {{"reconstruction", "variational"}, {"cfv", {{"maxOrder", 2}}}}}, {"implicit", {{"iterations", 2}, {"minIterations", 2}}}}},
                {"time", {{"method", steady ? "bdf1" : "bdf2"}, {"steady", steady}}}};
            if (exact)
                input["output"]["implicit"]["exactCheckpoint"] = true;
            const auto factory = [](DNDS::index, const auto &, const DNDS::MPIInfo &domainMPI)
            { return CauchyTest::PeriodicQuads(domainMPI, 4); };
            const auto sourceConfig = C::SimulationConfig::ResolveCollective(input, mpi.comm);
            C::Simulation source(sourceConfig, mpi.comm, factory);
            auto &domain = source.GetDomain(0);
            Initialize(domain);
            if (!steady)
                REQUIRE(source.Advance(.001).accepted);
            const auto accepted = domain.Dofs().CoupledField().Owned().Clone();
            const auto expectedTime = source.Time() + (steady || exact ? 0 : .002);
            const auto expectedStep = source.Step();
            bool written = false;
            domain.SetQuiescentObserver([&](const C::NonlinearSolveState &state)
                                        {
            if (state.terminal && !written)
            {
                domain.WriteInternalCheckpoint(path, sourceConfig.Root(), state, C::Json{{"sentinel", 1}});
                written = true;
            } });
            REQUIRE(source.Advance(.002).accepted);
            REQUIRE(written);
            {
                DNDS::Serializer::SerializerH5 file(mpi);
                file.OpenFile(path, true);
                const auto keys = file.ListCurrentPath();
                std::string description;
                file.ReadString("metadata_json", description);
                const auto metadata = C::Json::parse(description);
                CHECK(metadata.at("restart_scope") == (exact ? "exact_internal" : "latest_iterate"));
                CHECK(bool(keys.count("cauchy_internal_format")) == exact);
                CHECK(bool(keys.count("output_controller_json")) == exact);
                CHECK(bool(keys.count("history_field_0")) == (exact && !steady));
                if (exact)
                {
                    const auto &payloads = metadata.at("time_state").at("payloads");
                    REQUIRE(payloads.size() == 1);
                    CHECK(payloads.at(0).at("name") == "trial");
                }
                else
                {
                    CHECK(keys.count("state_field_0") == 1);
                    CHECK(keys.count("internal_time_0_field_0") == 0);
                    CHECK(keys.count("reconstruction_field_0") == 0);
                }
                file.CloseFile();
            }

            input["defaults"]["numerics"]["vrBoundaryValue"] = "physicalMirrored";
            const auto targetConfig = C::SimulationConfig::ResolveCollective(input, mpi.comm);
            C::Simulation target(targetConfig, mpi.comm, factory);
            if (exact)
            {
                CHECK_THROWS(target.ReadCheckpoint(path));
                target.ReadCheckpoint(path, C::CheckpointLoadMode::MeansOnly);
            }
            else
                target.ReadCheckpoint(path);
            CHECK(target.Time() == expectedTime);
            CHECK(target.Step() == expectedStep);
            CHECK(target.GetDomain(0).PreviousTimeStep() == 0);
            CHECK_FALSE(target.RestoredOutputController());
            {
                const auto now = domain.Dofs().CoupledField().Owned().Read();
                const auto before = accepted.Read();
                const auto imported = target.GetDomain(0).Dofs().CoupledField().Owned().Read();
                bool changed = false;
                for (DNDS::index iCell = 0; iCell < imported.View().RowCount(); ++iCell)
                    for (int j = 0; j < 5; ++j)
                    {
                        changed |= before.View()(iCell, j) != now.View()(iCell, j);
                        CHECK(imported.View()(iCell, j) == (steady || !exact ? now.View()(iCell, j) : before.View()(iCell, j)));
                    }
                CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Max>(int(changed), mpi.comm) == 1);
            }
            {
                const auto snapshot = target.GetDomain(0).CaptureStateSnapshot(true);
                const auto reconstruction = snapshot.Reconstruction();
                REQUIRE(reconstruction);
                const auto coefficients = reconstruction->CoupledField().Owned().Read();
                for (DNDS::index iCell = 0; iCell < coefficients.View().RowCount(); ++iCell)
                    for (const auto value : coefficients.View()[iCell])
                        CHECK(value == 0);
            }
            REQUIRE(target.Advance(.002).accepted);
            Remove({path});
        }
}

TEST_CASE("Live iteration limits follow internal and accepted checkpoint images")
{
    int provided = MPI_THREAD_SINGLE;
    MPI_Query_thread(&provided);
    for (bool async : {false, true})
    {
        if (async && provided != MPI_THREAD_MULTIPLE)
            continue;
        CAPTURE(async);
        const auto directory = Path("cauchy-steered-cap-");
        const C::Json input{
            {"defaults", {{"mesh", {{"dimension", 2}}}, {"numerics", {{"reconstruction", "gradient"}}}, {"implicit", {{"iterations", 2}, {"minIterations", 2}, {"rejectUnconvergedStages", false}}}}},
            {"time", {{"method", "bdf1"}, {"dt", .002}, {"steps", 1}}},
            {"output", {{"prefix", directory + "/run"}, {"asynchronous", async}, {"finalSnapshot", false}, {"checkpointInterval", 1}, {"visualizationInterval", 0}, {"implicit", {{"exactCheckpoint", true}}}, {"checkpointSnapshots", C::Json::array({{{"step", 1}, {"stage", 0}, {"iteration", 3}}})}}}};
        const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
        C::Simulation simulation(config, mpi.comm, [](DNDS::index, const auto &, const DNDS::MPIInfo &group)
                                 { return CauchyTest::PeriodicQuads(group, 4); });
        Initialize(simulation.GetDomain(0));
        C::RunControl control(config, mpi.rank);
        {
            C::OutputCoordinator outputs(simulation, config, mpi, MPI_Wtime(), &control);
            if (mpi.rank == 0)
                CHECK(control.EnqueueConfigPatch({{"/implicit/iterations", 4}, {"/implicit/minIterations", 4}}).first);
            CHECK(outputs.PollStop() == C::RunStop::None);
            outputs.BeginAttempt(.002, 0, .002);
            REQUIRE(simulation.Advance(.002).accepted);
            outputs.FlushPending();
            // The exact image already owns the cap that admitted correction
            // three. A later step-boundary patch applies to the next image.
            if (mpi.rank == 0)
                CHECK(control.EnqueueConfigPatch({{"/implicit/iterations", 6}}).first);
            CHECK(outputs.PollStop() == C::RunStop::None);
            outputs.CompleteAcceptedStep(.002, 0, {}, false, false);
            outputs.Finalize(C::RunStop::None, true);
        }
        const C::OutputPlan plan(config.Output(), 1);
        for (bool internal : {true, false})
        {
            const auto path = internal ? plan.InternalCheckpointPath(0, C::OutputPlan::InternalToken(1, 0, 3))
                                       : plan.CheckpointPath(C::OutputPlan::StepToken(1));
            REQUIRE(std::filesystem::is_regular_file(path));
            DNDS::Serializer::SerializerH5 file(mpi);
            file.OpenFile(path, true);
            std::string encoded;
            file.ReadString("resolved_config", encoded);
            file.CloseFile();
            const auto saved = C::Json::parse(encoded);
            const auto &implicit = saved.at("domains").at(0).at("settings").at("implicit");
            CHECK(implicit.at("iterations") == (internal ? 4 : 6));
            CHECK(implicit.at("minIterations") == 4);
        }
        MPI_Barrier(mpi.comm);
        if (mpi.rank == 0)
            std::filesystem::remove_all(directory);
        MPI_Barrier(mpi.comm);
    }
}

TEST_CASE("Single-subset DITR checkpoint admits the cursor on idle control ranks")
{
    if (mpi.size < 2)
        return;
    const auto directory = Path("cauchy-ditr-subset-");
    std::vector<int> members;
    for (int rank = 1; rank < mpi.size; ++rank)
        members.push_back(rank);
    C::DomainSettings settings;
    settings.mesh.dimension = 2;
    settings.numerics.reconstruction = "gradient";
    SUBCASE("direct P1") {}
    SUBCASE("LVR and damaged stage payloads")
    {
        settings.numerics.reconstruction = "variational";
        settings.numerics.cfv.maxOrder = 2;
        settings.numerics.cfv.intOrder = 3;
        settings.numerics.cfv.SORInstead = false;
        settings.numerics.limiter = "LVR";
        settings.numerics.limitedVR = DNDS::CFV::LimitedVRSettings::ForVariant("v3");
        settings.numerics.positivity = true;
    }
    settings.implicit.collectiveChecks = false;
    settings.implicit.iterations = settings.implicit.minIterations = 3;
    settings.implicit.rejectUnconvergedStages = false;
    const C::Json input{
        {"domains", C::Json::array({{{"name", "subset"}, {"ranks", members}}})},
        {"defaults", settings},
        {"time", {{"method", "ditr"}, {"dt", .004}, {"steps", 1}, {"exactReconstructionRollback", settings.numerics.limiter == "LVR"}}},
        {"output", {{"prefix", directory + "/run"}, {"finalSnapshot", false}, {"implicit", {{"exactCheckpoint", true}}}, {"checkpointSnapshots", C::Json::array({{{"step", 1}, {"stage", 0}, {"iteration", 1}}})}}}};
    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    const auto factory = [](DNDS::index, const auto &, const DNDS::MPIInfo &group)
    { return CauchyTest::PeriodicQuads(group, 4); };
    C::Simulation reference(config, mpi.comm, factory);
    auto live = config.Domains().front().settings.implicit;
    live.linear.absoluteTolerance = 2.e-13;
    reference.ApplyLiveImplicitSettings(0, live);
    if (reference.Local(0))
        Initialize(reference.GetDomain(0));
    {
        C::RunControl control(config, mpi.rank);
        C::OutputCoordinator outputs(reference, config, mpi, MPI_Wtime(), &control);
        outputs.BeginAttempt(.002, 0, .002);
        REQUIRE(reference.Advance(.002).accepted);
        if (mpi.rank == 0)
        {
            CHECK_FALSE(reference.Local(0));
            const auto status = control.CurrentStatus();
            CHECK(status.at("stage") == 0);
            CHECK(status.at("iteration") == 3);
        }
        outputs.FlushPending();
        outputs.CompleteAcceptedStep(.002, 0, {}, false, false);
        outputs.Finalize(C::RunStop::None, true);
    }
    const C::OutputPlan plan(config.Output(), 1);
    const auto path = plan.InternalCheckpointPath(0, C::OutputPlan::InternalToken(1, 0, 1));
    C::Simulation resumed(config, mpi.comm, factory);
    // Restoring the detached midpoint must preserve the live solver limits
    // on the domain members and the control-only root.
    resumed.ApplyLiveImplicitSettings(0, live);
    CHECK_THROWS(resumed.ReadCheckpoint(path, mpi.rank == 0 ? C::CheckpointLoadMode::MeansOnly : C::CheckpointLoadMode::Resume));
    {
        // A failure after preparing the trial must reject the entire read,
        // including on rank zero, which owns no member or field.
        std::optional<R::Array<double>::ReadLease> held;
        if (mpi.rank == 1)
            held.emplace(resumed.GetDomain(0).Dofs().CoupledField().Owned().Read());
        CHECK_THROWS(resumed.ReadCheckpoint(path));
        CHECK_FALSE(resumed.RestoredOutputController());
    }
    if (settings.numerics.limiter == "LVR")
    {
        // Change just one fp64 value in one writer row. Admission must
        // propagate both to other file members and to the idle control rank,
        // without obtaining any accepted writer. Retry on this same simulation.
        REQUIRE(resumed.Advance(.001).accepted);
        const auto versions = [&]
        {
            std::array<uint64_t, 3> epochs{};
            if (resumed.Local(0))
            {
                const auto snapshot = resumed.GetDomain(0).CaptureStateSnapshot(true);
                epochs = {snapshot.Means().CoupledField().Owned().MutationEpoch(),
                          snapshot.Reconstruction()->CoupledField().Owned().MutationEpoch(),
                          snapshot.LimitedVRHistory()->MutationEpoch()};
                CHECK(snapshot.Time() == .001);
                CHECK(snapshot.Epoch().acceptedStep == 1);
            }
            return epochs;
        };
        const auto initial = versions();
        for (const std::string key : {"internal_middle_warm_field_0", "internal_endpoint_final_field_0", "internal_middle_limited_vr_history"})
        {
            CAPTURE(key);
            const auto damaged = directory + "/damaged.h5";
            DNDS::MPI::LocalStage(mpi, [&]
                                  {
                if (mpi.rank) return;
                std::filesystem::copy_file(path, damaged, std::filesystem::copy_options::overwrite_existing);
                const auto file = H5Fopen(damaged.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
                DNDS_check_throw_info(file >= 0, "cannot open internal checkpoint fixture");
                const auto dataset = H5Dopen(file, (key + "/values").c_str(), H5P_DEFAULT);
                DNDS_check_throw_info(dataset >= 0, "missing internal checkpoint test payload");
                const auto space = H5Dget_space(dataset);
                const hsize_t first = 0, bytes = sizeof(double);
                const auto buffer = H5Screate_simple(1, &bytes, nullptr);
                const auto bad = key == "internal_middle_limited_vr_history" ? 2.0 : std::numeric_limits<double>::quiet_NaN();
                const bool changed = H5Sselect_hyperslab(space, H5S_SELECT_SET, &first, nullptr, &bytes, nullptr) >= 0 &&
                                     H5Dwrite(dataset, H5T_NATIVE_UINT8, buffer, space, H5P_DEFAULT, &bad) >= 0;
                H5Sclose(buffer);
                H5Sclose(space);
                H5Dclose(dataset);
                H5Fclose(file);
                DNDS_check_throw_info(changed, "cannot corrupt internal checkpoint fixture"); });
            CHECK_THROWS(resumed.ReadCheckpoint(damaged));
            CHECK(versions() == initial);
            CHECK(resumed.Step() == 1);
            CHECK(resumed.Time() == .001);
            CHECK_FALSE(resumed.RestoredOutputController());
        }
    }
    resumed.ReadCheckpoint(path);
    CHECK(resumed.RestoredOutputController().has_value());
    CHECK(resumed.Step() == 0);
    CHECK(resumed.Time() == 0);
    // Reproduce a trial already halved by the controller before capture.
    // The control root does not own a domain or read the cursor itself.
    std::vector<C::PhysicalStepLimit> limits;
    const auto dt = resumed.SelectPhysicalStep(config.Time(), limits);
    REQUIRE(dt == .002);
    REQUIRE(limits.size() == 1);
    CHECK(limits.front().dt == dt);
    CHECK(resumed.SelectPhysicalStep(config.Time(), limits) == dt);
    REQUIRE(resumed.Advance(dt).accepted);
    CHECK(resumed.SelectPhysicalStep(config.Time(), limits) == .004);
    CHECK(resumed.Step() == reference.Step());
    CHECK(resumed.Time() == reference.Time());
    if (resumed.Local(0))
        CompareEquation(resumed.GetDomain(0).Dofs(), reference.GetDomain(0).Dofs(), 2e-13);
    MPI_Barrier(mpi.comm);
    if (mpi.rank == 0)
        std::filesystem::remove_all(directory);
    MPI_Barrier(mpi.comm);
}

TEST_CASE("Exact internal checkpoints resume BDF DIRK and DITR nonlinear iterations")
{
    C::OutputSettings output;
    output.implicit.exactCheckpoint = true;
    const C::Json metadata{{"test", "exact internal nonlinear continuation"}, {"output", output}};
    for (const std::string method : {"bdf2", "esdirk4", "esdirk4-terminal", "ditr", "ditr-sa-quadrature"})
    {
        CAPTURE(method);
        const auto path = Path("cauchy-internal-" + method + "-");
        C::DomainSettings settings;
        settings.statistics.enabled = true;
        settings.statistics.method = "cumulative";
        settings.numerics.reconstruction = "variational";
        settings.numerics.cfv.maxOrder = 2;
        settings.numerics.reconstructionIterations = 3;
        settings.numerics.faceFallback = false;
        settings.implicit.iterations = settings.implicit.minIterations = 3;
        settings.implicit.relativeTolerance = 1;
        settings.implicit.absoluteTolerance = 0;
        C::TimeSettings time;
        const bool quadratureSA = method == "ditr-sa-quadrature";
        const bool terminalDIRK = method == "esdirk4-terminal";
        time.method = quadratureSA ? "ditr" : terminalDIRK ? "esdirk4"
                                                           : method;
        if (quadratureSA)
        {
            settings.equation.transport = "NewtonianFourier";
            settings.equation.viscosity = .001;
            settings.equation.rans.model = "SA";
            settings.equation.rans.viscosityReference = .01;
            settings.initialRANS = {{"rhoNuTilde", .02}};
            settings.numerics.ransState.referenceConservative = {{"rho", 1}, {"rhoNuTilde", .02}};
            settings.numerics.viscousGradient = "polynomial";
            settings.implicit.sourceJacobianMode = "rhsQuadrature";
            settings.implicit.diagonal = "block";
        }
        const auto mesh = CauchyTest::PeriodicQuads(mpi, 4);
        if (quadratureSA)
            mesh->BuildNodeWallDist([](auto)
                                    { return false; });
        C::Domain uninterrupted("flow", mesh, settings, time);
        Initialize(uninterrupted);
        if (method == "bdf2")
            REQUIRE(uninterrupted.Advance(.001).accepted); // Resume with a live previous time level.
        bool written = false;
        uninterrupted.SetQuiescentObserver([&](const C::NonlinearSolveState &state)
                                           {
            if (!written && state.terminal == terminalDIRK)
            {
                uninterrupted.WriteInternalCheckpoint(path, metadata, state);
                written = true;
            } });
        REQUIRE(uninterrupted.Advance(.002).accepted);
        REQUIRE(written);

        C::Domain resumed("flow", mesh, settings, time);
        resumed.ReadCheckpoint(path, metadata);
        REQUIRE(resumed.Advance(.002).accepted);
        const auto compare = [&](const C::Domain &a, const C::Domain &b)
        {
            const auto direct = *a.ReadStatistics(), restored = *b.ReadStatistics();
            CHECK(direct.metadata.at("volume") == restored.metadata.at("volume"));
            CHECK(restored.metadata.at("volume").at("samples") == b.Epoch().acceptedStep);
            const auto x = direct.cells.Read(), y = restored.cells.Read();
            for (DNDS::index i = 0; i < direct.cells.RowCount(); ++i)
                for (DNDS::index j = 0; j < direct.cells.Layout().Width(); ++j)
                    CHECK(x.View()(i, j) == y.View()(i, j));
            const auto left = a.Dofs().ReadOwned(), right = b.Dofs().ReadOwned();
            for (DNDS::index iBlock = 0; iBlock < a.Dofs().BlockNumber(); ++iBlock)
                for (DNDS::index iCell = 0; iCell < left.Block(iBlock).owned.RowCount(); ++iCell)
                    for (DNDS::index j = 0; j < left.Block(iBlock).ComponentNumber(); ++j)
                        CHECK(left.Block(iBlock)(iCell, j) == right.Block(iBlock)(iCell, j));
        };
        compare(uninterrupted, resumed);
        REQUIRE(uninterrupted.Advance(.0015).accepted);
        REQUIRE(resumed.Advance(.0015).accepted);
        compare(uninterrupted, resumed);
        Remove({path});
    }
}
TEST_CASE("A stop queued on one rank checkpoints the accepted step or steady correction")
{
    for (const bool steady : {false, true})
    {
        CAPTURE(steady);
        const auto directory = Path(steady ? "cauchy-steady-stop-" : "cauchy-transient-stop-");
        const auto prefix = directory + "/run";
        const C::Json input{{"defaults", {{"mesh", {{"dimension", 2}}}, {"numerics", {{"reconstruction", "variational"}, {"cfv", {{"maxOrder", 2}}}}}, {"implicit", {{"iterations", 5}, {"minIterations", 5}, {"relativeTolerance", 1}}}}},
                            {"time", {{"method", "bdf1"}, {"steady", steady}, {"dt", .002}, {"steps", 2}}},
                            {"output", {{"prefix", prefix}, {"finalSnapshot", false}, {"implicit", {{"exactCheckpoint", true}}}}}};
        const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
        const auto factory = [](DNDS::index, const auto &, const DNDS::MPIInfo &domainMPI)
        { return CauchyTest::PeriodicQuads(domainMPI, 4); };
        C::Simulation simulation(config, mpi.comm, factory);
        C::Simulation reference(config, mpi.comm, factory);
        Initialize(simulation.GetDomain(0));
        Initialize(reference.GetDomain(0));
        REQUIRE(reference.Advance(.002).accepted);
        C::RunControl control(config, mpi.rank);
        CHECK(control.CurrentConfiguration() == config.Root());
        int polls = 0;
        {
            C::OutputCoordinator outputs(simulation, config, mpi, MPI_Wtime(), &control, [&]
                                         {
                if (++polls == 2 && mpi.rank == mpi.size - 1)
                    control.EnqueueStop(); });
            CHECK(outputs.PollStop() == C::RunStop::None);
            outputs.BeginAttempt(.002, 0, steady ? 0 : .002);
            const auto outcome = simulation.Advance(.002);
            outputs.FlushPending();
            CHECK(outcome.interrupted == steady);
            CHECK(outcome.accepted == !steady);
            CHECK(simulation.Step() == (steady ? 0 : 1));
            if (!steady)
            {
                CHECK_FALSE(outputs.CompleteAcceptedStep(.002, 0, {}, false, false));
                CHECK(outputs.PollStop() == C::RunStop::Requested);
            }
            CHECK(outputs.Finalize(C::RunStop::Requested, false) == 0);
            const auto history = control.CurrentHistory(1);
            CHECK(history.at("rank") == mpi.rank);
            CHECK(history.at("capacity") == C::RunControl::HistoryCapacity);
            CHECK(history.at("records").size() == (mpi.rank == 0 ? 1 : 0));
            if (mpi.rank == 0)
            {
                CHECK(history.at("records").front().at("domain") == 0);
                CHECK(history.at("retained").get<size_t>() > 0);
                CHECK(control.CurrentHistory(0).at("records").empty());
            }
        }
        auto readSummary = std::ifstream(prefix + "-summary.json");
        REQUIRE(bool(readSummary));
        C::Json summary;
        readSummary >> summary;
        CHECK(summary.at("status") == "graceful-stop");
        CHECK(summary.at("stopBoundary") == (steady ? "iteration" : "step"));
        C::Simulation resumed(config, mpi.comm, factory);
        resumed.ReadCheckpoint(summary.at("checkpoint").get<std::string>());
        if (steady)
        {
            CHECK(resumed.Step() == 0);
            REQUIRE(resumed.Advance(.002).accepted);
        }
        CHECK(resumed.Step() == 1);
        CompareEquation(resumed.GetDomain(0).Dofs(), reference.GetDomain(0).Dofs(), 2e-13);
        MPI_Barrier(mpi.comm);
        if (mpi.rank == 0)
            std::filesystem::remove_all(directory);
        MPI_Barrier(mpi.comm);
    }
}

TEST_CASE("Temporal statistics match independent clipped time and density weights across restart")
{
    using I = DNDS::index;
    C::StatisticsSettings policy;
    CHECK_FALSE(policy.enabled);
    policy.enabled = true;
    CHECK_THROWS(policy.Validate(false));
    policy.timeScale = .002;
    CHECK_THROWS(policy.Validate(true));
    policy.startTime = .0005;
    policy.endTime = .0025;
    for (const bool favre : {true, false})
    {
        C::DomainSettings settings;
        settings.statistics = policy;
        if (!favre)
        {
            settings.statistics.method = "cumulative";
            settings.statistics.weighting = "reynolds";
            settings.execution.hostThreads = 1;
        }
        settings.mesh.dimension = 3;
        settings.boundaries["7"].kind = "slipWall";
        settings.numerics.reconstruction = "constant";
        settings.visualizationSharedMesh = false;
        C::TimeSettings time;
        time.method = "ssprk3";
        auto mesh = CFVTest::CartesianHexes(mpi, 3);
        C::Domain direct("sample", mesh, settings, time);
        Initialize(direct);
        REQUIRE(direct.PrepareStep(.001).accepted);
        direct.DiscardStep();
        CHECK(direct.ReadStatistics()->cellNames.empty());
        REQUIRE(direct.Advance(.001).accepted);
        const auto first = *direct.ReadStatistics();
        CHECK(first.metadata.at("volume").at("samples") == 1);
        CHECK(first.metadata.at("boundary").at("samples") == 1);
        CHECK(first.metadata.at("lastFluxTime").get<double>() == doctest::Approx(.001));
        CHECK(first.metadata.at("boundarySampling") == "acceptedEndpoint");
        const auto path = Path("temporal-restart-");
        direct.WriteCheckpoint(path, C::Json::object());
        C::Domain resumed("sample", mesh, settings, time);
        resumed.ReadCheckpoint(path, C::Json::object());
        CHECK(resumed.ReadStatistics()->metadata == first.metadata);
        for (auto *domain : {&direct, &resumed})
        {
            {
                auto values = domain->Dofs().CoupledField().Owned().Write();
                for (I i = 0; i < first.cells.RowCount(); ++i)
                {
                    const auto u = domain->Equation().Gas().Conservative({2., -.1, .2, .05, 1.5});
                    for (int j = 0; j < 5; ++j)
                        values.View()(i, j) = u[j];
                }
            }
            REQUIRE(domain->Advance(.002).accepted);
        }
        const auto result = *resumed.ReadStatistics(), control = *direct.ReadStatistics();
        // Trial identifiers are local to each solver lifetime.
        CHECK(result.metadata.at("fluxTrial") == resumed.Epoch().trial);
        CHECK(control.metadata.at("fluxTrial") == direct.Epoch().trial);
        auto original = control.metadata;
        original["fluxTrial"] = result.metadata.at("fluxTrial");
        CHECK(result.metadata == original);
        CHECK(result.metadata.at("volume").at("samples") == 2);
        CHECK(result.metadata.at("volume").at("duration").get<double>() == doctest::Approx(.002));
        CHECK(result.cellNames.at(1) == (favre ? "favre_u" : "mean_u"));
        const double a = favre ? -std::expm1(-.25) * std::exp(-.75) : .0005;
        const double b = favre ? -std::expm1(-.75) : .0015;
        auto x = first.cells.Read(), y = result.cells.Read(), z = control.cells.Read();
        {
            auto end = resumed.Dofs().CoupledField().Owned().Read();
            for (I i = 0; i < result.cells.RowCount(); ++i)
            {
                const double r0 = x.View()(i, 4), r1 = end.View()(i, 0), u0 = x.View()(i, 1), v0 = x.View()(i, 2);
                const double u1 = end.View()(i, 1) / r1, v1 = end.View()(i, 2) / r1;
                const double wa = favre ? a * r0 : a, wb = favre ? b * r1 : b;
                const double u = (wa * u0 + wb * u1) / (wa + wb), v = (wa * v0 + wb * v1) / (wa + wb);
                CHECK(x.View()(i, 7) == 0);
                CHECK(y.View()(i, 1) == doctest::Approx(u));
                CHECK(y.View()(i, 4) == doctest::Approx((a * r0 + b * r1) / (a + b)));
                CHECK(y.View()(i, 7) == doctest::Approx((wa * (u0 - u) * (v0 - v) + wb * (u1 - u) * (v1 - v)) / (wa + wb)));
                CHECK(y.View()(i, 13) == doctest::Approx((a * r0 * (u0 - u) * (v0 - v) + b * r1 * (u1 - u) * (v1 - v)) / (a + b)));
                for (I j = 0; j < I(result.cellNames.size()); ++j)
                    CHECK(y.View()(i, j) == z.View()(i, j));
            }
        }
        auto f = result.faces.Read(), g = control.faces.Read();
        for (I i = 0; i < result.faces.RowCount(); ++i)
            for (I j = 0; j < I(result.faceNames.size()); ++j)
                CHECK(f.View()(i, j) == g.View()(i, j));
        auto prefix = Path("temporal-vtk-");
        resumed.WriteVisualization(prefix, 0);
        CHECK(ReadVTKField<double>(prefix + ".vtkhdf", "CellData/mean_rho", H5T_NATIVE_DOUBLE).size() == 27);
        CHECK(ReadVTKField<double>(prefix + "_bnd.vtkhdf", "CellData/mean_shear_x", H5T_NATIVE_DOUBLE).size() == 54);
        if (favre)
        {
            auto compact = settings;
            compact.statistics.includeInVisualization = false;
            C::Domain archived("sample", mesh, compact, time);
            archived.ReadCheckpoint(path, C::Json::object());
            CHECK(archived.ReadStatistics()->metadata == first.metadata);
            REQUIRE(archived.Advance(.002).accepted);
            const auto before = archived.ReadStatistics()->metadata;
            const auto stem = Path("temporal-checkpoint-only-");
            archived.WriteVisualization(stem, 0);
            for (const auto &name : {stem + ".vtkhdf", stem + "_bnd.vtkhdf"})
            {
                const auto file = H5Fopen(name.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
                REQUIRE(file >= 0);
                CHECK(H5Lexists(file, "VTKHDF/CellData/rho", H5P_DEFAULT) > 0);
                CHECK(H5Lexists(file, "VTKHDF/CellData/mean_rho", H5P_DEFAULT) == 0);
                CHECK(H5Lexists(file, "VTKHDF/CellData/mean_shear_x", H5P_DEFAULT) == 0);
                if (name == stem + "_bnd.vtkhdf")
                    CHECK(H5Lexists(file, "VTKHDF/FieldData/statistics_json", H5P_DEFAULT) == 0);
                H5Fclose(file);
            }
            archived.WriteCheckpoint(stem + ".h5", C::Json::object());
            C::Domain recovered("sample", mesh, settings, time);
            recovered.ReadCheckpoint(stem + ".h5", C::Json::object());
            CHECK(recovered.ReadStatistics()->metadata == before);
            Remove({stem + ".vtkhdf", stem + "_bnd.vtkhdf", stem + ".h5"});
        }
        REQUIRE(resumed.Advance(.001).accepted);
        CHECK(resumed.ReadStatistics()->metadata == result.metadata);
        resumed.ResetStatistics();
        CHECK(resumed.ReadStatistics()->cellNames.empty());
        settings.statistics.timeScale = .5;
        C::Domain incompatible("sample", mesh, settings, time);
        CHECK_THROWS(incompatible.ReadCheckpoint(path, C::Json::object()));
        settings.statistics.resetOnRestart = true;
        C::Domain reset("sample", mesh, settings, time);
        reset.ReadCheckpoint(path, C::Json::object());
        CHECK(reset.ReadStatistics()->cellNames.empty());
        Remove({path, prefix + ".vtkhdf", prefix + "_bnd.vtkhdf"});
    }
}

TEST_CASE("Numerical boundary statistics stay aligned with reordered local and remote VTKHDF faces")
{
    namespace G = DNDS::Geom;
    C::DomainSettings settings;
    settings.mesh.dimension = 3;
    settings.boundaries["7"].kind = settings.boundaries["8"].kind = "slipWall";
    settings.boundaryFacialFluxes = true;
    settings.numerics.reconstruction = "constant";
    settings.statistics.enabled = true;
    settings.statistics.timeScale = .002;
    settings.visualizationSharedMesh = false;
    C::TimeSettings time;
    time.method = "ssprk3";
    auto mesh = CFVTest::CartesianHexes(mpi, 2, true);
    // Physical boundary records need not share the numerical cell order.
    G::ReorderInput reverse;
    auto &order = reverse.localPermutations[G::EntityKind::Bnd];
    for (DNDS::index i = mesh->NumBnd(); i > 0; --i)
        order.push_back(i - 1);
    mesh = G::UnstructuredMesh::FromNative(mpi, G::NativeMeshTransition::Build(*mesh->CurrentNativeState(), mpi, reverse).state);
    for (int pass = 0; pass < (mpi.size > 1 ? 2 : 1); ++pass)
    {
        CAPTURE(pass);
        if (pass)
        {
            G::ReorderInput shift;
            shift.explicitMaps.push_back({G::EntityKind::Bnd, std::vector<DNDS::MPI_int>(size_t(mesh->NumBnd()), (mpi.rank + 1) % mpi.size)});
            mesh = G::UnstructuredMesh::FromNative(mpi, G::NativeMeshTransition::Build(*mesh->CurrentNativeState(), mpi, shift).state);
        }
        C::Domain domain("sample", mesh, settings, time);
        REQUIRE(domain.Advance(.0001).accepted);
        const auto checkFV = [&]
        {
            const auto stats = *domain.ReadStatistics();
            const auto faces = domain.Discretization().BoundaryFaces();
            REQUIRE(stats.faces.RowCount() == DNDS::index(faces.size()));
            const auto field = std::find(stats.faceNames.begin(), stats.faceNames.end(), "mean_flux_rhov_facial");
            REQUIRE(field != stats.faceNames.end());
            const auto read = stats.faces.Read();
            for (size_t i = 0; i < faces.size(); ++i)
                CHECK(read.View()(i, field - stats.faceNames.begin()) == doctest::Approx(-faces[i].normal[1]).scale(1));
        };
        checkFV();
        const auto prefix = Path("cauchy-stat-order-");
        domain.WriteVisualization(prefix, 0);
        REQUIRE(domain.Advance(.0001).accepted);
        checkFV();
        const auto boundary = prefix + "_bnd.vtkhdf";
        const auto zones = ReadVTKField<int>(boundary, "CellData/bnd_zone_id", H5T_NATIVE_INT);
        const auto norm = ReadVTKField<double>(boundary, "CellData/norm", H5T_NATIVE_DOUBLE);
        const auto flux = ReadVTKField<double>(boundary, "CellData/flux_rhov_facial", H5T_NATIVE_DOUBLE);
        const auto mean = ReadVTKField<double>(boundary, "CellData/mean_flux_rhov_facial", H5T_NATIVE_DOUBLE);
        REQUIRE(zones.size() == 24);
        REQUIRE(norm.size() == zones.size() * 3);
        REQUIRE(flux.size() == zones.size());
        REQUIRE(mean.size() == zones.size());
        // The stationary gas has unit pressure and every face area is 1/4.
        CHECK(std::count(zones.begin(), zones.end(), 8) == 4);
        for (size_t row = 0; row < zones.size(); ++row)
        {
            CHECK((norm[3 * row + 1] < -.2) == (zones[row] == 8));
            CHECK(flux[row] == doctest::Approx(-4 * norm[3 * row + 1]).scale(1));
            CHECK(mean[row] == doctest::Approx(flux[row]).scale(1));
        }
        Remove({prefix + ".vtkhdf", boundary});
    }
}

TEST_CASE("Boundary-only statistics preserve the same face fluxes without volume moments")
{
    C::DomainSettings settings;
    settings.mesh.dimension = 3;
    settings.boundaries["7"].kind = "noSlipWall";
    settings.equation.transport = "NewtonianFourier";
    settings.equation.viscosity = .02;
    settings.numerics.reconstruction = "constant";
    settings.statistics.enabled = true;
    settings.statistics.timeScale = .002;
    settings.visualizationSharedMesh = false;
    C::TimeSettings time;
    time.method = "ssprk3";
    auto mesh = CFVTest::CartesianHexes(mpi, 3);
    C::Domain reference("sample", mesh, settings, time);
    settings.statistics.volume = false;
    settings.statistics.boundary = false;
    CHECK_THROWS(settings.statistics.Validate(false));
    settings.statistics.boundary = true;
    C::Domain only("sample", mesh, settings, time);
    Initialize(reference);
    Initialize(only);
    REQUIRE(reference.Advance(.0001).accepted);
    REQUIRE(only.Advance(.0001).accepted);
    const auto path = Path("temporal-faces-");
    only.WriteCheckpoint(path, C::Json::object());
    C::Domain resumed("sample", mesh, settings, time);
    resumed.ReadCheckpoint(path, C::Json::object());
    CHECK_FALSE(resumed.VisualizationFluxOrigin(false));
    resumed.WriteVisualization(path, 0);
    for (const auto &name : {path + ".vtkhdf", path + "_bnd.vtkhdf"})
    {
        const auto file = H5Fopen(name.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        REQUIRE(file >= 0);
        CHECK(H5Lexists(file, "VTKHDF/CellData/rho", H5P_DEFAULT) > 0);
        CHECK(H5Lexists(file, "VTKHDF/CellData/mean_rho", H5P_DEFAULT) == 0);
        CHECK(H5Lexists(file, "VTKHDF/CellData/mean_parent_p", H5P_DEFAULT) == 0);
        CHECK(H5Lexists(file, "VTKHDF/CellData/mean_energy_into_wall", H5P_DEFAULT) == int(name == path + "_bnd.vtkhdf"));
        H5Fclose(file);
    }
    REQUIRE(reference.Advance(.0002).accepted);
    REQUIRE(resumed.Advance(.0002).accepted);
    const auto full = *reference.ReadStatistics(), faces = *resumed.ReadStatistics();
    CHECK(faces.cellNames.empty());
    CHECK(faces.cells.RowCount() == 0);
    CHECK(faces.metadata.at("volume").at("samples") == 0);
    CHECK(faces.metadata.at("boundary").at("samples") == 2);
    CHECK(faces.metadata.at("boundary") == full.metadata.at("boundary"));
    REQUIRE_FALSE(full.faceNames.empty());
    REQUIRE(full.faceNames.front() == "mean_parent_p");
    REQUIRE(faces.faceNames == std::vector<std::string>(full.faceNames.begin() + 1, full.faceNames.end()));
    REQUIRE(faces.faces.RowCount() == full.faces.RowCount());
    const auto a = faces.faces.Read(), b = full.faces.Read();
    for (DNDS::index i = 0; i < faces.faces.RowCount(); ++i)
        for (DNDS::index j = 0; j < DNDS::index(faces.faceNames.size()); ++j)
            CHECK(a.View()(i, j) == doctest::Approx(b.View()(i, j + 1)).scale(1));
    Remove({path, path + ".vtkhdf", path + "_bnd.vtkhdf"});
}

TEST_CASE("Temporal statistics preserve signed shear reversal and missing face coverage")
{
    C::DomainSettings settings;
    settings.mesh.dimension = 3;
    settings.boundaries["7"].kind = "slipWall";
    settings.statistics.enabled = true;
    settings.statistics.method = "cumulative";
    C::Domain domain("sample", CFVTest::CartesianHexes(mpi, 3), settings);
    const auto &fv = domain.Discretization();
    auto boundary = std::make_shared<C::BoundaryOutputGeometry>();
    const auto points = fv.BoundaryFaces();
    boundary->rows = R::Array<C::BoundaryOutputRow>(R::RowLayout::Dense(points.empty() ? 0 : 1, 1));
    if (!points.empty())
    {
        C::BoundaryOutputRow row{};
        row.face = points.front().face;
        row.zone = 7;
        boundary->rows.Write().View()(0, 0) = row;
    }
    C::TemporalStatistics recorder(fv, 5, boundary);
    for (int n = 1; n <= 3; ++n)
    {
        std::optional<C::BoundaryFluxOrigin> origin;
        if (n != 2)
            origin = C::BoundaryFluxOrigin{{}, -1, n - .25};
        recorder.Record(n - 1, n, n, origin, [&](auto &, auto &state, auto &flux)
                        {
            state = R::Array<double>(R::RowLayout::Dense(fv.Metrics().NumCell(),10));
            auto write = state.Write();
            for (DNDS::index i=0; i<state.RowCount(); ++i)
                for (int j=0; j<10; ++j)
                    write.View()(i,j) = 1;
            if (!origin)
                return;
            flux.emplace(R::RowLayout::Dense(boundary->rows.RowCount(),8));
            auto face = flux->Write();
            for (DNDS::index i=0; i<flux->RowCount(); ++i)
                for (int j=0; j<8; ++j)
                    face.View()(i,j) = j==5 ? 2-n : (j==4 ? -n : 0); });
    }
    const auto sample = recorder.Snapshot();
    CHECK(sample.metadata.at("volume").at("samples") == 3);
    CHECK(sample.metadata.at("boundary").at("duration") == 2);
    const auto read = sample.faces.Read();
    for (DNDS::index i = 0; i < sample.faces.RowCount(); ++i)
    {
        CHECK(read.View()(i, 1) == 0);
        CHECK(read.View()(i, 4) == 1);
        CHECK(read.View()(i, 5) == 2);
        CHECK(read.View()(i, 6) == 1);
    }
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    mpi.setWorld();
    doctest::Context context;
    context.applyCommandLine(argc, argv);
    const auto result = context.run();
    DNDS::MPI::Finalize();
    return result;
}
