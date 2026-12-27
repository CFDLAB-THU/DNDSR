#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "StaticOversetFixture.hpp"
#include "Cauchy/Discretization/FiniteVolumePreparation.hpp"
#include "Cauchy/Geometry/BackgroundConstruction.hpp"
#include "Cauchy/Geometry/DomainGeometryAdmission.hpp"
#include "Cauchy/Geometry/TreeOversetRuntime.hpp"
#include "Geom/Cartesian/MaterialSizing.hpp"
#include "Cauchy/IO/CheckpointMetadata.hpp"
#include <filesystem>
#include <cstring>
#include <hdf5.h>
#include <unistd.h>
#include "Cauchy/Interface/InterfaceCoupling.hpp"
#include "Geom/TreeOverset/MaterialWallDistance.hpp"

namespace T = StaticOversetTest;
namespace C = DNDS::Cauchy;
static DNDS::MPIInfo mpi;
static thread_local unsigned zoneUnions = 0;

extern "C" int MPI_Allgatherv(const void *send, int count, MPI_Datatype type, void *receive,
                              const int counts[], const int offsets[], MPI_Datatype target, MPI_Comm comm)
{
    ++zoneUnions;
    return PMPI_Allgatherv(send, count, type, receive, counts, offsets, target, comm);
}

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
        std::vector<std::array<T::I, 4>> local, localLeaves;
        for (const auto d : simulation.Placement().LocalDomains())
        {
            const auto ids = C::CheckpointMetadata::CellIds(simulation.GetDomain(d));
            const auto read = ids.Read();
            for (T::I i = 0; i < ids.RowCount(); ++i)
                local.push_back({d, mpi.rank, i, read.View()(i, 0)});
            const auto leafIds = C::CheckpointMetadata::CellIds(simulation.GetDomain(d), true);
            const auto leaves = leafIds.Read();
            for (T::I i = 0; i < leafIds.RowCount(); ++i)
                localLeaves.push_back({d, mpi.rank, i, leaves.View()(i, 0)});
        }
        std::map<Address, T::I> persistent, leafPersistent;
        for (auto [d, rank, row, id] : Gather(local))
            persistent.emplace(Address{d, rank, row}, id);
        for (auto [d, rank, row, id] : Gather(localLeaves))
            leafPersistent.emplace(Address{d, rank, row}, id);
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
                                       edge.donor, leafPersistent.at({edge.donor, edge.donorRank, edge.donorOwnedCell})});
                }
        }
        return Gather(samples);
    }
}

TEST_CASE("FV preparation rejects divergent schedules before any subgroup provider")
{
    if (mpi.size < 2)
        return;
    using Preparation = C::FiniteVolumePreparation;
    C::DomainConfig domain;
    auto &settings = domain.settings;
    settings.mesh.dimension = 2;
    settings.numerics.reconstruction = "gradient";
    settings.numerics.limiter = "none";
    settings.numerics.positivity = false;
    settings.boundaries["101"].kind = "slipWall";
    settings.boundaries["102"].kind = "extrapolate";
    const auto geometry = T::Geometry(1, domain, mpi);
    const auto equation = C::EquationSystem::Resolve(settings.equation);
    std::vector<std::optional<Preparation::Input>> slots(1);
    if (mpi.rank)
        slots[0].emplace(Preparation::Input{geometry, settings, equation, {}, {}});
    CHECK_THROWS(Preparation::Build(mpi, slots));
    if (!mpi.rank)
    {
        slots[0].emplace(Preparation::Input{geometry, settings, equation, {}, {}});
        slots[0]->settings.numerics.reconstruction = "variational";
    }
    CHECK_THROWS(Preparation::Build(mpi, slots));
    if (!mpi.rank)
    {
        slots[0]->settings.numerics.reconstruction = "gradient";
        slots.resize(2);
    }
    CHECK_THROWS(Preparation::Build(mpi, slots));
    slots.resize(1);
    CHECK_NOTHROW(Preparation::Build(mpi, slots));
}

TEST_CASE("FV boundary union respects placement, masks and physical pressure per slot")
{
    using Preparation = C::FiniteVolumePreparation;
    using Usage = Preparation::BoundaryUsage;
    std::map<std::string, C::BoundarySettings> settings;
    settings["7"].kind = "slipWall";
    settings["19"].kind = "pressureOutlet";
    const C::BoundarySystem conditions(settings);
    const std::vector<int> wall{7}, outlet{19}, unknown{19, 20};
    std::vector<int> mixed;
    if (mpi.rank == 0)
        mixed.push_back(7);
    if (mpi.rank == mpi.size - 1)
        mixed.push_back(19);
    std::vector<std::optional<Usage>> slots(3);
    slots[0].emplace(Usage{conditions, mixed, false});
    if (mpi.rank == 0)
        slots[1].emplace(Usage{conditions, wall, true});
    if (mpi.rank == mpi.size - 1)
        slots[2].emplace(Usage{conditions, outlet, true});

    const auto before = zoneUnions;
    const auto anchors = Preparation::AdmitBoundaries(mpi, slots);
    CHECK(zoneUnions == before + 1);
    REQUIRE(anchors.size() == slots.size());
    CHECK(anchors[0] == 1);
    CHECK(anchors[1] == 0);
    CHECK(anchors[2] == (mpi.rank == mpi.size - 1));

    if (mpi.size > 1)
    {
        // Rank zero has no local outlet, but must recognize it as one.
        settings["19"].kind = "slipWall";
        const C::BoundarySystem wrong(settings);
        if (!mpi.rank)
            slots[0].emplace(Usage{wrong, mixed, false});
        CHECK_THROWS(Preparation::AdmitBoundaries(mpi, slots));
        slots[0].emplace(Usage{conditions, mixed, false});
    }

    // A complete removal is tolerated under a mask only. Conversely
    // every used zone still needs a condition, even after an anchor.
    if (slots[1])
        slots[1]->masked = false;
    CHECK_THROWS(Preparation::AdmitBoundaries(mpi, slots));
    if (slots[1])
        slots[1]->masked = true;
    if (slots[2])
        slots[2].emplace(Usage{conditions, unknown, true});
    CHECK_THROWS(Preparation::AdmitBoundaries(mpi, slots));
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
        CHECK(setup.sizing.peak[2] > 0);
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(setup.sizing.sum[0], mpi.comm) > 1024);
        CHECK(setup.sizing.high[0] <= 1.);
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
                CHECK_FALSE(domain.Discretization().HasPressureBoundary());
                const auto &activity = domain.Discretization().PreparedGeometry().Activity();
                REQUIRE(activity);
                const auto holes = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(
                    activity->Cells().NumOwned() - activity->NumActiveOwned(), domain.Communicator());
                CHECK(holes > 0);
                const auto ids = C::CheckpointMetadata::CellIds(domain, true);
                const auto read = ids.Read();
                const auto view = activity->AcquireRead();
                for (T::I i = 0; i < ids.RowCount(); ++i)
                {
                    if (!view.HostView().IsActive(i))
                        holesByDomain.push_back(3 * read.View()(i, 0) + d);
                    if (domain.Discretization().PreparedGeometry().IsCartesian())
                    {
                        const auto &numbering = domain.Discretization().PreparedGeometry().CartesianNumbering();
                        const auto cell = numbering.LeafToCell(i);
                        CHECK((cell >= 0) == view.HostView().IsActive(i));
                        if (cell >= 0)
                            CHECK(numbering.CellToLeaf(cell) == i);
                    }
                }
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
            const auto cell = T::I(j / 5);
            const auto &geometry = fv.PreparedGeometry();
            const auto leaf = geometry.IsCartesian() ? geometry.CartesianNumbering().CellToLeaf(cell) : cell;
            if (!active.HostView().IsActive(leaf))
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

TEST_CASE("Passive-only sizing uses the coupled BG prefix before binding and agrees with partition-only")
{
    const auto path = (std::filesystem::path(__FILE__).parent_path().parent_path().parent_path().parent_path() /
                       "data/mesh/UniformSquare_10.cgns")
                          .string();
    auto input = T::Input(mpi.size, mpi.size > 1, false);
    input["treeOverset"]["foregroundSizing"] = false;
    auto &cart = input["domains"][0]["overrides"]["mesh"]["cartesian"];
    cart["meshSizeSources"] = C::Json::array({{{"file", path}, {"multiplier", 2.}, {"averageMinPasses", 2}}});
    auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    const auto resolved = C::ResolveOversetSizing(config, 0, 1);
    REQUIRE(resolved);
    CHECK(resolved->foreground.empty());
    C::DomainPlacement placement(mpi.comm, config.RankGroups());
    const auto sized = C::BuildSizedBackground(config, placement, 0);
    auto factory = [](T::I id, const C::DomainConfig &domain, const DNDS::MPIInfo &local)
    {
        if (id)
            return T::Geometry(id, domain, local);
        auto base = domain.settings.mesh.cartesian;
        base.meshSizeSources.clear();
        return C::PrepareCartesianDomainGeometry(2, base, DNDS::Runtime::CommunicationContext::Duplicate(local.comm));
    };
    C::Simulation simulation(std::move(config), mpi.comm, factory);
    T::I count = 0;
    auto keys = [](const auto &geometry)
    {
        std::vector<uint64_t> rows;
        geometry.VisitSource([&](const auto &source)
                             {
            if constexpr(std::is_same_v<std::decay_t<decltype(source)>,C::CartesianDomainSource<2>>)
            {
                const auto &tree=source.space.Mesh().Topology();
                for(T::I i=0;i<tree.OwnedCount();++i)rows.push_back(tree.Codec().Interval(tree.OwnedNode(i)).begin);
            } });
        return rows;
    };
    if (placement.DomainRank(0) >= 0)
    {
        REQUIRE(sized);
        const auto expected = keys(*sized);
        CHECK(keys(simulation.GetDomain(0).Discretization().PreparedGeometry()) == expected);
        count = T::I(expected.size());
    }
    else
        CHECK_FALSE(sized);
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(count, mpi.comm) > 1024);
    auto invalid = input;
    invalid["domains"][0]["overrides"]["mesh"]["cartesian"]["meshSizeSources"][0]["file"] = path + ".absent";
    const auto rejected = C::SimulationConfig::ResolveCollective(invalid, mpi.comm);
    CHECK_THROWS(C::BuildSizedBackground(rejected, placement, 0));
}

TEST_CASE("Fitted smoothed diameter uses an explicit material field through forced placement")
{
    auto input = T::Input(mpi.size, false, true);
    input["treeOverset"]["foreground"][0]["averageMinPasses"] = 2;
    input["domains"][1]["overrides"]["mesh"]["wallSearch"] = {{"backend", "distributedBVH"}};
    input["treeOverset"]["foreground"][1]["sizeField"] = "maximumEdge";
    input["treeOverset"]["foreground"][1]["sizeMultiplier"] = 2.;
    auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    const auto size = C::ResolveOversetSizing(config, 0, 1);
    REQUIRE(size);
    REQUIRE(size->foreground.size() == 2);
    CHECK(size->foreground[0].cellField == "diameter");
    CHECK(size->foreground[1].cellField == "maximumEdge");
    C::Simulation simulation(std::move(config), mpi.comm, T::Geometry);
    REQUIRE(simulation.Advance(1.e-4).accepted);
}

TEST_CASE("Static overset matches a three-dimensional shell across split Cartesian patches")
{
    auto input = T::ShellInput(mpi.size);
    C::Simulation simulation(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, T::BoxShell);
    const auto &bg = simulation.GetDomain(0).Discretization();
    const auto &fg = simulation.GetDomain(1).Discretization();
    const auto &activity = *fg.PreparedGeometry().Activity();
    std::vector<C::DomainActivityInput> admission{{std::cref(bg.PreparedGeometry())}, {std::cref(fg.PreparedGeometry())}};
    CHECK_NOTHROW(C::AdmitDomainActivity(mpi, admission));
    const C::PreparedDomainGeometry independent(fg.PreparedGeometry().UnstructuredOwner());
    if (mpi.rank == 0)
    {
        if (mpi.size == 1)
            admission[1].source.Reset();
        else
            admission[1].source.Emplace(independent);
    }
    CHECK_THROWS(C::AdmitDomainActivity(mpi, admission));
    admission[1].source.Emplace(fg.PreparedGeometry());
    if (mpi.size > 1)
    {
        admission[1].collectiveChecks = mpi.rank != 0;
        CHECK_THROWS(C::AdmitDomainActivity(mpi, admission));
        admission[1].collectiveChecks = true;
    }
    CHECK_NOTHROW(C::AdmitDomainActivity(mpi, admission));
    CHECK(activity.NumActiveOwned() == fg.Metrics().NumCell());
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(activity.NumReceivers(), mpi.comm) == 54);
    CHECK(bg.Metrics().CartesianNumbering().Leaves().NumGlobal() > 512);
    CHECK(bg.Metrics().NumCell() == bg.PreparedGeometry().Activity()->NumActiveOwned());
    REQUIRE(simulation.Advance(1.e-4).accepted);
}

TEST_CASE("Tree overset fills optional settings before validating distance competition")
{
    auto input = T::Input(mpi.size, false, false);
    auto &group = input["treeOverset"];
    group.erase("loadTolerance");
    group.erase("placement");
    group.erase("foregroundSizing");
    auto &first = group["foreground"][0];
    first.erase("nodalDistanceError");
    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    REQUIRE(config.TreeOverset());
    CHECK(config.TreeOverset()->foregroundSizing);
    CHECK_FALSE(config.TreeOverset()->forceIntervalCuts);
    for (const auto &domain : config.Domains())
        CHECK_FALSE(domain.settings.movingOverset);
    CHECK(config.TreeOverset()->placement == "retain");
    CHECK(config.TreeOverset()->foreground.front().nodalDistanceError == 0);
    first.erase("wallDistanceSource");
    CHECK_THROWS(C::SimulationConfig::ResolveCollective(input, mpi.comm));
    first["wallDistanceSource"] = "archive";
    CHECK_THROWS(C::SimulationConfig::ResolveCollective(input, mpi.comm));
    first["wallDistanceSource"] = "preprocess";
    first["wallZones"] = C::Json::array();
    CHECK_THROWS(C::SimulationConfig::ResolveCollective(input, mpi.comm));
}

TEST_CASE("Fitted wall batch shares node validation with numerical ghost vectors")
{
    namespace O = DNDS::Geom::TreeOverset;
    const auto config = C::SimulationConfig::ResolveCollective(T::Input(mpi.size, false, false), mpi.comm);
    const auto mesh = T::Geometry(1, config.Domains()[1], mpi).UnstructuredOwner();
    O::WallDistanceInput input{"left", {101}, {102}, {}, false, 1e-9};
    auto shared = input;
    shared.noSlip = shared.competition;
    const auto control = DNDS::Runtime::CommunicationContext::Duplicate(mpi.comm);
    const auto results = O::MaterialWallDistance::PrepareBatch(control, 2,
                                                               {O::MaterialWallInput{*mesh, input, true}, std::nullopt, O::MaterialWallInput{*mesh, shared, true}});
    REQUIRE(results.size() == 3);
    REQUIRE(results[0]);
    CHECK_FALSE(results[1]);
    REQUIRE(results[2]);
    CHECK(results[0]->nodal.Layout().Width() == 4);
    CHECK(results[2]->nodal.Layout().Width() == 2);
    CHECK_FALSE(mesh->HasNodeWallDist());
    for (const size_t k : {0, 2})
    {
        const auto &field = *results[k];
        const auto detached = DNDS::Geom::UnstructuredMesh::FromNative(mpi,
                                                                       mesh->CurrentNativeState()->WithWallDistance({field.numerical, field.numericalGhost}));
        REQUIRE(detached->HasNodeWallDist());
        const auto reference = DNDS::Geom::UnstructuredMesh::FromNative(mpi, mesh->CurrentNativeState());
        reference->PublishNodeWallDist(field.numerical);
        const auto view = detached->CurrentNativeState()->BorrowHostView();
        for (T::I i = 0; i < view.NumNodeProc(); ++i)
        {
            const auto r = (DNDS::Geom::tPoint(view.Coord(i)) - DNDS::Geom::tPoint(-1.65, 0, 0)).norm();
            const auto distance = detached->NodeWallDist(i).norm();
            CHECK(detached->NodeWallDist(i) == reference->NodeWallDist(i));
            if (k == 2)
                CHECK(distance == doctest::Approx(r - 1).epsilon(1.e-10));
            else if (r > 1.999)
                CHECK(distance < 1.e-10);
        }
    }
    if (mpi.size > 1)
    {
        if (mpi.rank == 0)
            ++input.execution;
        CHECK_THROWS(O::MaterialWallDistance::PrepareBatch(control, 2, {O::MaterialWallInput{*mesh, input, true}}));
    }
}

TEST_CASE("Fitted material archive keys the wall subset and node frame independently of domain placement")
{
    namespace O = DNDS::Geom::TreeOverset;
    int pid = int(getpid());
    MPI_Bcast(&pid, 1, MPI_INT, 0, mpi.comm);
    const auto path = std::filesystem::temp_directory_path() / ("material-walls-" + std::to_string(pid) + ".h5");
    const auto config = C::SimulationConfig::ResolveCollective(T::Input(mpi.size, false, false), mpi.comm);
    const auto &domain = config.Domains()[1];
    O::WallDistanceInput input{"left", {101}, {102}, path.string(), false, 1e-9};
    const auto original = T::Geometry(1, domain, mpi).UnstructuredOwner();
    const auto field = O::MaterialWallDistance::Prepare(*original, 2, input);
    CHECK(field.nodal.Layout().Width() == 4);
    {
        auto alt = input;
        alt.archive.clear();
        alt.search.backend = "distributedBVH";
        const auto pulled = O::MaterialWallDistance::Prepare(*original, 2, alt);
        const auto reference = field.nodal.Read(), candidate = pulled.nodal.Read();
        for (T::I i = 0; i < original->NumNode(); ++i)
            for (int col : {0, 2})
            {
                const auto error = candidate.View()(i, col + 1);
                CHECK(error >= input.uncertainty);
                CHECK(std::abs(reference.View()(i, col) - candidate.View()(i, col)) <= reference.View()(i, col + 1) + error);
            }
    }
    CHECK_FALSE(original->HasNodeWallDist());
    input.read = true;
    // Read different shards on the opposite rank numbering. Persistent
    // node IDs, instead of file offsets, must decide every correspondence.
    MPI_Comm reversed = MPI_COMM_NULL;
    MPI_Comm_split(mpi.comm, 0, mpi.size - 1 - mpi.rank, &reversed);
    {
        const DNDS::MPIInfo readers(reversed);
        const auto mesh = T::Geometry(1, domain, readers).UnstructuredOwner();
        // Same file, opposite rank order, independent ID directories. Keep
        // one empty slot and a live search in the same control transaction.
        auto live = input;
        live.archive.clear();
        live.read = false;
        auto restoredBatch = O::MaterialWallDistance::PrepareBatch(
            DNDS::Runtime::CommunicationContext::Duplicate(mpi.comm), 2,
            {O::MaterialWallInput{*original, input}, std::nullopt, O::MaterialWallInput{*mesh, input},
             O::MaterialWallInput{*mesh, live}});
        REQUIRE(restoredBatch[0]);
        CHECK_FALSE(restoredBatch[1]);
        REQUIRE(restoredBatch[2]);
        REQUIRE(restoredBatch[3]);
        for (const auto k : {0, 2})
        {
            const auto reference = (k == 0 ? field : *restoredBatch[3]).nodal.Read();
            const auto actual = restoredBatch[k]->nodal.Read();
            for (T::I i = 0; i < actual.View().RowCount(); ++i)
                for (int col = 0; col < 4; ++col)
                    CHECK(reference.View()(i, col) == actual.View()(i, col));
        }
        auto &restored = restoredBatch[2].value();
        mesh->PublishNodeWallDist(restored.numerical);
        const auto data = restored.nodal.Read();
        const auto read = mesh->AcquireRead(DNDS::Geom::MeshReadRequirements::CellFlux());
        const auto view = read.HostView();
        for (T::I i = 0; i < mesh->NumNode(); ++i)
        {
            const auto r = (DNDS::Geom::tPoint(view.Coord(i)) - DNDS::Geom::tPoint(-1.65, 0, 0)).norm();
            CHECK(data.View()(i, 0) == doctest::Approx(r - 1).epsilon(1e-10));
            CHECK(data.View()(i, 1) >= 1e-9);
            CHECK(data.View()(i, 3) >= 1e-9);
            CHECK(data.View()(i, 2) == mesh->NodeWallDist(i).norm());
            if (r > 1.999)
                CHECK(data.View()(i, 2) < 1e-10);
        }
        input.noSlip = {101};
        CHECK_THROWS(O::MaterialWallDistance::Prepare(*mesh, 2, input));
        input.noSlip = {102};
        const auto changed = T::Geometry(2, domain, readers).UnstructuredOwner();
        CHECK_THROWS(O::MaterialWallDistance::Prepare(*changed, 2, input));
    }
    MPI_Comm_free(&reversed);
    // Exercise the two distinct fitted fields. Corrupt one numerical
    // bound first, then the entire competition field. Even a single
    // unavailable error must fail collectively before interpolation.
    auto control = DNDS::Runtime::CommunicationContext::Duplicate(mpi.comm);
    for (const bool whole : {false, true})
    {
        control->LocalStage([&]
                            {
            if (mpi.rank)
                return;
            const hid_t file = H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);
            const hid_t dataset = H5Dopen2(file, "/nodes/values", H5P_DEFAULT);
            const hid_t extent = H5Dget_space(dataset);
            const auto bytes = H5Sget_simple_extent_npoints(extent);
            constexpr size_t width = 11;
            DNDS_check_throw_info(bytes > 0 && bytes % (width * sizeof(double)) == 0, "bad fitted archive test layout");
            std::vector<unsigned char> raw(static_cast<size_t>(bytes));
            DNDS_check_throw_info(H5Dread(dataset, H5T_NATIVE_UCHAR, H5S_ALL, H5S_ALL, H5P_DEFAULT, raw.data()) >= 0,
                                  "cannot read fitted test rows");
            constexpr double unknown = DNDS::Geom::NodalWallHit::unavailable;
            const auto count = whole ? raw.size() / (sizeof(double) * width) : 1;
            for (size_t i = 0; i < count; ++i)
                std::memcpy(raw.data() + sizeof(double) * (i * width + (whole ? 6 : 10)), &unknown, sizeof(double));
            DNDS_check_throw_info(H5Dwrite(dataset, H5T_NATIVE_UCHAR, H5S_ALL, H5S_ALL, H5P_DEFAULT, raw.data()) >= 0,
                                  "cannot update fitted test rows");
            H5Sclose(extent);
            H5Dclose(dataset);
            H5Fclose(file); });
        CHECK_THROWS(O::MaterialWallDistance::Prepare(*original, 2, input));
        CHECK_FALSE(original->HasNodeWallDist());
        input.read = false;
        input.search.backend = "distributedBVH";
        auto recomputed = O::MaterialWallDistance::Prepare(*original, 2, input);
        CHECK(recomputed.nodal.Layout().Width() == 4);
        input.read = true;
        CHECK_NOTHROW(O::MaterialWallDistance::Prepare(*original, 2, input));
    }
    if (!mpi.rank)
        std::filesystem::remove(path);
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
