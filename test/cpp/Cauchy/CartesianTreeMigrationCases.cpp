#include "CartesianTreeCellFixture.hpp"
#include "CartesianFixture.hpp"
#include "CartesianGeometryCases.hpp"
#include "Cauchy/Geometry/GeometryRedistribution.hpp"
#include "Cauchy/Core/FieldMigration.hpp"
#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Core/DomainMesh.hpp"
#include "Cauchy/Geometry/PrepareCartesianDomainGeometry.hpp"
#include "Cauchy/Core/DomainPlacement.hpp"
#include "Geom/Cartesian/StaticMeshBatch.hpp"
#include "Geom/Cartesian/StationaryWallSupport.hpp"
#include "DNDS/Serializer/SerializerJSON.hpp"
#include "../Geom/BoundaryWallFixture.hpp"
#include <numeric>

namespace
{
    namespace T = CartesianTreeCellTest;
    namespace G = CartesianGeometryTest;
    namespace C = DNDS::Cauchy;
    namespace R = DNDS::Runtime;
    using T::I;
    using T::Matrix;

    template <int dim>
    Matrix Marker(const T::Geometry &geometry, bool acm)
    {
        Matrix values(geometry.physical.centers.size(), acm ? 4 : 5);
        for (I row = 0; row < values.rows(); ++row)
        {
            values.row(row) = T::State(geometry.physical.centers[size_t(row)], acm, 1, false, true).transpose();
            if (!geometry.active[size_t(row)])
                for (I j = 0; j < values.cols(); ++j)
                {
                    const uint64_t bits = j == 1 ? UINT64_C(0x8000000000000000) : UINT64_C(0x7ff8000000000071) + uint64_t(j);
                    std::memcpy(&values(row, j), &bits, sizeof(double));
                }
        }
        return values;
    }
    void EqualBytes(const Matrix &actual, const Matrix &expected)
    {
        REQUIRE(actual.rows() == expected.rows());
        REQUIRE(actual.cols() == expected.cols());
        for (I row = 0; row < actual.rows(); ++row)
            for (I col = 0; col < actual.cols(); ++col)
                CHECK(std::memcmp(&actual(row, col), &expected(row, col), sizeof(double)) == 0);
    }
    template <int dim>
    C::CartesianSfcRedistribution Cuts(const T::T::CartesianCellSpace<dim> &space, bool last = false)
    {
        const auto &tree = space.Mesh().Topology();
        C::CartesianSfcRedistribution request;
        request.cuts.assign(size_t(tree.Size() + 1), last ? 0 : tree.Topology().RootEnd());
        request.cuts.front() = 0;
        request.cuts.back() = tree.Topology().RootEnd();
        return request;
    }

    template <int dim>
    void RoutedFields()
    {
        for (const auto order : {T::D::SfcOrdering::Morton, T::D::SfcOrdering::Hilbert})
        {
            T::Fixture<dim> fixture(true, T::Solid::Low, dim - 1, true, false, 2, order);
            const C::PreparedDomainGeometry source(fixture.space, fixture.mask);
            auto request = Cuts(fixture.space);
            const auto communication = fixture.space.Mesh().Topology().Context();
            auto invalid = request;
            invalid.cuts.front() = 1;
            CHECK_THROWS(C::PreparedGeometryRedistribution::Prepare(source, invalid, 1, communication));
            const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
            C::CartesianSfcRedistribution badWeights;
            badWeights.mode = C::CartesianSfcRedistribution::Mode::Weighted;
            badWeights.ownedWeights.assign(size_t(fixture.space.Cells().NumOwned()), 1);
            if (mpi.rank == 0 && !badWeights.ownedWeights.empty())
                badWeights.ownedWeights[0] = -1;
            CHECK_THROWS(C::PreparedGeometryRedistribution::Prepare(source, badWeights, 1, communication));
            for (bool acm : {false, true})
            {
                const auto settings = T::Settings(fixture.geometry, acm);
                const C::FiniteVolume host(source, settings, C::EquationSystem::Resolve(settings.equation));
                for (int layout = 0; layout < 3; ++layout)
                {
                    const auto device = layout == 2 ? T::TestDevice() : R::Device::Host();
                    INFO("migration layout=", layout, ", CUDA=", device != R::Device::Host());
                    C::RankExecution rank(device, layout == 1 ? 1 : 0, true);
                    const auto &lane = rank.Compute();
                    const auto plan = device == R::Device::Host() ? host : host.Placed(device, lane.Context());
                    auto transition = C::PreparedGeometryRedistribution::Prepare(plan.PreparedGeometry(), request, 1, communication);
                    CHECK(transition->Transfer().IsCartesian());
                    CHECK_THROWS(transition->Transfer().Mesh());
                    auto destination = plan.Redistribute(transition->Transfer(), DNDS::CFV::DerivedDataPolicy::Migrate, lane.Context());
                    auto packet = plan.BuildBoundaryInputs();
                    const C::StateEpoch epoch{4, 5, 6, 7, 8};
                    plan.PublishBoundaryInputs(packet, .375, epoch);
                    C::BoundaryMigrationCache packetCache;
                    const auto movedPacket = destination.TransferBoundaryInputs(plan, packet, transition->Transfer(), packetCache);
                    CHECK_NOTHROW(destination.ValidateBoundaryInputs(movedPacket, .375));
                    CHECK(movedPacket.Epoch().acceptedStep == epoch.acceptedStep);
                    CHECK(movedPacket.Epoch().trial == epoch.trial);
                    CHECK(movedPacket.Epoch().stage == epoch.stage);
                    CHECK(movedPacket.Epoch().couplingIteration == epoch.couplingIteration);
                    CHECK(movedPacket.Epoch().coupledStage == epoch.coupledStage);
                    CHECK(movedPacket.InterfaceSources().empty());
                    auto unsupported = plan.BuildBoundaryInputs();
                    C::BoundaryInterfaceSource origin;
                    origin.donorDomain = 0;
                    origin.receiverDomain = 1;
                    origin.routeGeneration = 1;
                    origin.routeOwner = std::make_shared<const uint64_t>(1);
                    plan.PublishBoundaryInputs(unsupported, .375, epoch, {origin});
                    CHECK_THROWS(destination.TransferBoundaryInputs(plan, unsupported, transition->Transfer(), packetCache));
                    const auto cachedPacket = destination.TransferBoundaryInputs(plan, packet, transition->Transfer(), packetCache);
                    CHECK(cachedPacket.SamePublication(movedPacket));
                    auto original = T::Field(plan, layout);
                    const auto expectedSource = Marker<dim>(fixture.geometry, acm);
                    const auto sourceRows = G::CompactRows(expectedSource, plan.PreparedGeometry().CartesianNumbering());
                    T::Upload(original.CoupledField().Owned(), sourceRows, lane.Context());
                    T::Upload(original.CoupledField().Ghost(), Matrix::Constant(original.CoupledField().Ghost().RowCount(), expectedSource.cols(), T::Poison), lane.Context());
                    auto moved = C::FieldMigration(destination).Allocate(original);
                    auto &transfer = transition->Transfer();
                    const auto before = transfer.Records().size();
                    const auto rows = transfer.Cells().DestinationRows();
                    // A second slot uses the same namespace for host-only
                    // labels. Encode the physical marker bits independently.
                    static_assert(sizeof(I) == sizeof(double));
                    R::Array<I> labels(R::RowLayout::Dense(sourceRows.rows(), 4));
                    R::Array<I> migrated(R::RowLayout::Dense(rows, 4, 4 + mpi.rank % 2));
                    {
                        auto write = labels.Write();
                        for (I row = 0; row < sourceRows.rows(); ++row)
                            for (I col = 0; col < 4; ++col)
                                std::memcpy(&write.View()(row, col), &sourceRows(row, col), sizeof(I));
                    }
                    if (layout == 0)
                    {
                        R::Array<I> bad(R::RowLayout::Dense(rows, mpi.rank == 0 ? 3 : 4));
                        C::FieldMigrationBatch rejected(*communication, rank, 2);
                        rejected.Add(0, destination, transfer, moved, original);
                        rejected.Add(1, destination, transfer, bad, labels, "labels");
                        CHECK_THROWS(rejected.Execute());
                        CHECK(transfer.Records().size() == before);
                    }
                    C::FieldMigrationBatch batch(*communication, rank, 2);
                    batch.Add(0, destination, transfer, moved, original);
                    batch.Add(1, destination, transfer, migrated, labels, "labels");
                    if (layout == 1)
                    {
                        // One blocked destination in the last slot must cancel
                        // earlier reservations. Reuse the batch after release.
                        const auto version = moved.CoupledField().Owned().Version();
                        std::optional<R::Array<I>::ReadLease> busy;
                        if (mpi.rank == 0)
                            busy.emplace(migrated.Read());
                        CHECK_THROWS(batch.Execute());
                        CHECK(moved.CoupledField().Owned().Version() == version);
                        CHECK(transfer.Records().size() == before);
                    }
                    batch.Execute();
                    REQUIRE(transfer.Records().size() == before + 2);
                    CHECK(transfer.Records()[before].field == original.Fields().Name(0));
                    CHECK(transfer.Records()[before].ownedBytes == rows * sourceRows.cols() * sizeof(double));
                    CHECK(transfer.Records()[before + 1].field == "labels");
                    CHECK(transfer.Records()[before + 1].ownedBytes == rows * 4 * sizeof(I));
                    CHECK(moved.CoupledField().Owned().Layout().Kind() == original.CoupledField().Owned().Layout().Kind());
                    CHECK(moved.CoupledField().Width() == original.CoupledField().Width());
                    EqualBytes(T::Read(original.CoupledField().Owned()), sourceRows);
                    transition->Transfer().VisitCartesian([&](const auto &geometry)
                                                          {
                        if constexpr (std::decay_t<decltype(geometry)>::dimension == dim)
                        {
                            const auto target = T::Fixture<dim>::BuildGeometry(geometry.destinationSpace, T::Solid::Low, dim - 1);
                            const auto expected = Marker<dim>(target, acm);
                            const auto expectedOwned = G::CompactRows(expected, *geometry.destinationNumbering);
                            EqualBytes(T::Read(moved.CoupledField().Owned()), expectedOwned);
                            const auto read = migrated.Read();
                            for (I row = 0; row < expectedOwned.rows(); ++row)
                                for (I col = 0; col < 4; ++col)
                                    CHECK(std::memcmp(&read.View()(row, col), &expectedOwned(row, col), sizeof(I)) == 0);
                            EqualBytes(T::Read(moved.CoupledField().Ghost()), G::CompactRows(expected, *geometry.destinationNumbering, true));
                            CHECK(geometry.sourceSolid.Generation() == geometry.destinationSolid.Generation());
                            if (mpi.size > 1) CHECK((geometry.destinationSpace.Cells().NumOwned() == 0) == (mpi.rank != 0));
                        } });
                    transition->Publish();
                    CHECK_THROWS(transition->Transfer());
                    transition.reset();
                    CHECK_NOTHROW(destination.Metrics().Validate());
                    CHECK_NOTHROW(moved.Validate());
                    rank.Engine().Synchronize();
                }
            }
        }
    }

    std::vector<uint64_t> Rows(const C::Domain &domain)
    {
        const auto state = T::Read(domain.Dofs().CoupledField().Owned());
        std::vector<uint64_t> local;
        domain.Discretization().PreparedGeometry().VisitSource([&](const auto &geometry)
                                                               {
            if constexpr (!std::is_same_v<std::decay_t<decltype(geometry)>, DNDS::ssp<T::G::UnstructuredMesh>>)
            {
                const auto &tree = geometry.space.Mesh().Topology();
                const auto solidRead = geometry.solid.AcquireRead();
                for (I row = 0; row < tree.OwnedCount(); ++row)
                {
                    const auto key = tree.OwnedNode(row);
                    const I cell = geometry.numbering->LeafToCell(row);
                    local.push_back(key.anchor[0]);
                    local.push_back(key.anchor[1]);
                    if constexpr (std::is_same_v<std::decay_t<decltype(geometry)>, C::CartesianDomainSource<3>>) local.push_back(key.anchor[2]);
                    else local.push_back(0);
                    local.push_back(key.level);
                    local.push_back(solidRead.HostView().IsActive(row));
                    for (I j = 0; j < state.cols(); ++j)
                    {
                        uint64_t bits;
                        if (cell == DNDS::UnInitIndex)
                            bits = 0;
                        else
                            std::memcpy(&bits, &state(cell, j), sizeof(double));
                        local.push_back(bits);
                    }
                }
            } });
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        const int count = int(local.size());
        std::vector<int> counts(size_t(mpi.size)), offsets(size_t(mpi.size + 1));
        MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, mpi.comm);
        for (int rank = 0; rank < mpi.size; ++rank)
            offsets[size_t(rank + 1)] = offsets[size_t(rank)] + counts[size_t(rank)];
        std::vector<uint64_t> all(size_t(offsets.back()));
        MPI_Allgatherv(local.data(), count, MPI_UINT64_T, all.data(), counts.data(), offsets.data(), MPI_UINT64_T, mpi.comm);
        // The leaf order remains the selected SFC order under repartition.
        return all;
    }
    void Compare(const C::Simulation &reference, const C::Simulation &changed)
    {
        CHECK(reference.Time() == changed.Time());
        CHECK(reference.Step() == changed.Step());
        const auto &a = reference.GetDomain(0), &b = changed.GetDomain(0);
        CHECK(a.PreviousTimeStep() == b.PreviousTimeStep());
        const auto expected = Rows(a), actual = Rows(b);
        REQUIRE(expected.size() == actual.size());
        const size_t width = size_t(a.Dofs().ComponentNumber()) + 5;
        for (size_t row = 0; row < expected.size(); row += width)
        {
            for (size_t j = 0; j < 5; ++j)
                CHECK(actual[row + j] == expected[row + j]);
            for (size_t j = 5; j < width; ++j)
                if (!expected[row + 4])
                    CHECK(actual[row + j] == expected[row + j]);
                else
                {
                    double x, y;
                    std::memcpy(&x, &expected[row + j], sizeof(double));
                    std::memcpy(&y, &actual[row + j], sizeof(double));
                    CHECK(y == doctest::Approx(x).epsilon(3e-9).scale(1));
                }
        }
        const auto &stagesA = a.LastImplicitStages(), &stagesB = b.LastImplicitStages();
        REQUIRE(stagesA.size() == stagesB.size());
        for (size_t j = 0; j < stagesA.size(); ++j)
        {
            CHECK(stagesA[j].iterations == stagesB[j].iterations);
            CHECK(stagesA[j].converged == stagesB[j].converged);
            CHECK(stagesA[j].pseudoCFL == stagesB[j].pseudoCFL);
        }
    }
    void Queue(C::Simulation &simulation, bool weighted)
    {
        C::CartesianSfcRedistribution request;
        simulation.GetDomain(0).Discretization().PreparedGeometry().VisitSource([&](const auto &geometry)
                                                                                {
            if constexpr (!std::is_same_v<std::decay_t<decltype(geometry)>, DNDS::ssp<T::G::UnstructuredMesh>>)
            {
                request = Cuts(geometry.space);
                if (weighted)
                {
                    request.mode = C::CartesianSfcRedistribution::Mode::Weighted;
                    request.cuts.clear();
                    const auto &tree = geometry.space.Mesh().Topology();
                    for (I row = 0; row < tree.OwnedCount(); ++row)
                        request.ownedWeights.push_back(1 + double(tree.OwnedNode(row).anchor[0]) / double(tree.Topology().RootEnd()));
                }
            } });
        simulation.QueueRedistribution(C::GeometryRedistributionRequest({C::DomainRedistributionInput(std::move(request))}), 1);
    }

    template <int dim>
    void Trajectory(bool acm, int profile)
    {
        T::Fixture<dim> fixture(true, T::Solid::Low, dim - 1, true);
        auto settings = T::Settings(fixture.geometry, acm, true);
        settings.mesh.kind = "cartesian";
        settings.execution.device = T::TestDevice() == R::Device::Host() ? "cpu" : "cuda";
        settings.execution.deviceOrdinal = T::TestDevice() == R::Device::Host() ? 0 : T::TestDevice().ordinal;
        settings.execution.layout = "aos";
        settings.execution.redistributionSetup = DNDS::CFV::DerivedDataPolicy::Migrate;
        settings.numerics.positivity = settings.numerics.faceFallback = false;
        settings.numerics.viscousGradient = "polynomial";
        settings.numerics.reconstruction = profile ? "variational" : "constant";
        settings.numerics.reconstructionIterations = 3;
        settings.numerics.reconstructionTolerance = 0;
        settings.numerics.cfv.maxOrder = profile == 1 ? 2 : profile == 2 ? 3
                                                                         : 1;
        settings.numerics.cfv.intOrder = settings.numerics.metricOrder = profile ? 6 : 1;
        settings.numerics.cfv.SORInstead = false;
        settings.implicit.diagonal = "block";
        settings.implicit.jacobianAction = "assembled";
        settings.implicit.iterations = settings.implicit.minIterations = 3;
        settings.implicit.absoluteTolerance = settings.implicit.relativeTolerance = 1e-25;
        settings.implicit.pseudoCFL = settings.implicit.maxPseudoCFL = 1;
        settings.implicit.rejectUnconvergedStages = false;
        settings.implicit.requireConvergedReconstruction = false;
        settings.implicit.linear.method = "jacobi";
        settings.implicit.linear.stopping = "fixedCount";
        settings.implicit.linear.iterations = 3;
        settings.implicit.linear.jacobiLocalSweeps = 1;
        settings.implicit.positivity.rhsFPPMode = "none";
        if (acm)
        {
            settings.initialState = C::Json{{"type", "primUP"}, {"state", {0., 0., 0., 1.}}};
            settings.implicit.iterations = 40;
            settings.implicit.minIterations = 2;
            settings.implicit.absoluteTolerance = 1e-10;
            settings.implicit.relativeTolerance = 1e-8;
            settings.implicit.rejectUnconvergedStages = true;
        }
        if (profile == 1)
        {
            settings.numerics.limiter = "LVR";
            settings.numerics.p1Limiter = "Barth";
            settings.numerics.limitedVR = DNDS::CFV::LimitedVRSettings::ForVariant("v2");
            settings.numerics.limitedVR.pressureJump = {1e-6, 1e-5};
            settings.numerics.limitedVR.alphaUpdateRelaxation = .4;
            settings.bodyForcing.enabled = true;
            settings.bodyForcing.relaxationTime = .37;
            settings.implicit.sourceJacobianMode = "rhsQuadrature";
        }
        if (profile == 2)
        {
            settings.implicit.multigrid.levels = 2;
            settings.implicit.multigrid.cycles = 3;
            settings.implicit.multigrid.preSmooth = settings.implicit.multigrid.postSmooth = settings.implicit.multigrid.coarseSmooth = 1;
        }
        const std::string method = profile == 1 ? "ditr" : profile == 2 ? "esdirk3"
                                                                        : "bdf2";
        const auto config = C::SimulationConfig::ResolveCollective(C::Json{{"defaults", C::Json(settings)}, {"time", {{"method", method}}}}, MPI_COMM_WORLD);
        const auto factory = [&](I, const auto &, const auto &)
        { return C::PreparedDomainGeometry(fixture.space, fixture.mask); };
        C::Simulation reference(config, MPI_COMM_WORLD, factory), changed(config, MPI_COMM_WORLD, factory);
        auto seed = G::CompactRows(Marker<dim>(fixture.geometry, acm), reference.GetDomain(0).Discretization().PreparedGeometry().CartesianNumbering());
        if (acm)
            for (I row = 0; row < seed.rows(); ++row)
                seed(row, 3) = 1;
        for (auto *simulation : {&reference, &changed})
            T::Upload(simulation->GetDomain(0).Dofs().CoupledField().Owned(), seed,
                      {simulation->GetDomain(0).Discretization().Device(), nullptr});
        for (int step = 0; step < 2; ++step)
        {
            Queue(changed, step != 0);
            // These are explicitly fixed-work migration trajectory tests;
            // capped reports remain capped, never PDE convergence evidence.
            REQUIRE(reference.Advance(.0002 * (step + 1)).accepted);
            REQUIRE(changed.Advance(.0002 * (step + 1)).accepted);
            Compare(reference, changed);
            if (acm)
                for (const auto &stage : changed.GetDomain(0).LastImplicitStages())
                    CHECK(stage.converged);
            REQUIRE(changed.RedistributionRecords().size() == 1);
            bool shared = false, state = false, history = false, pairedSource = false;
            for (const auto &record : changed.RedistributionRecords()[0])
            {
                shared |= record.field == "CFV/Cartesian/metrics" && !record.migrated && record.ownedBytes == 0;
                state |= record.migrated;
                history |= record.field == "Cauchy/LVR/history" && record.migrated;
                pairedSource |= record.field.find("stageSourceDerivative") != std::string::npos && record.migrated;
                CHECK_FALSE(record.field == "CFV/VR/matrixAInvB");
            }
            CHECK(shared);
            CHECK(state);
            if (profile == 1)
            {
                CHECK(history);
                CHECK(pairedSource);
            }
        }
    }

    // Count only blocking member reductions, scoped to the batch. Control
    // agreement and the explicitly grouped nonblocking route posts are legal.
    thread_local MPI_Comm recutControl = MPI_COMM_NULL;
    thread_local int recutMemberReductions = 0;
    thread_local int recutMemberGathers = 0;
    thread_local int directoryPosts = 0;
    thread_local int pendingDirectories = 0;
    thread_local int maxPendingDirectories = 0;
    struct RecutProbe
    {
        explicit RecutProbe(MPI_Comm control)
        {
            recutMemberReductions = 0;
            recutMemberGathers = 0;
            directoryPosts = 0;
            pendingDirectories = maxPendingDirectories = 0;
            recutControl = control;
        }
        ~RecutProbe() { recutControl = MPI_COMM_NULL; }
    };

    struct ImportedSizingSnapshot
    {
        std::vector<uint64_t> keys;
        std::array<uint64_t, 3> solidKinds{};
        uint64_t cappedLeaves = 0;
        uint64_t selectedWallHoles = 0;
        uint64_t badHoleLabels = 0;
    };

    ImportedSizingSnapshot ImportedSizing(const C::PreparedDomainGeometry &prepared, I body = 41, int zone = 7)
    {
        ImportedSizingSnapshot result;
        prepared.VisitSource([&](const auto &geometry)
                             {
            using Source = std::decay_t<decltype(geometry)>;
            if constexpr (!std::is_same_v<Source, DNDS::ssp<T::G::UnstructuredMesh>>)
            {
                const auto &tree = geometry.space.Mesh().Topology();
                const auto solid = geometry.solid.AcquireRead();
                for (I row = 0; row < tree.OwnedCount(); ++row)
                {
                    const auto key = tree.OwnedNode(row);
                    result.keys.insert(result.keys.end(), key.anchor.begin(), key.anchor.end());
                    result.keys.push_back(key.level);
                    const auto record = solid.HostView().Record(row);
                    result.keys.push_back(static_cast<uint64_t>(record.kind));
                    result.keys.push_back(static_cast<uint64_t>(record.body));
                    result.keys.push_back(static_cast<uint64_t>(record.zone));
                    ++result.solidKinds.at(static_cast<size_t>(record.kind));
                    if (record.kind == DNDS::Geom::Cartesian::SolidCellKind::Hole)
                    {
                        ++result.selectedWallHoles;
                        result.badHoleLabels += record.body != body || record.zone != zone;
                    }
                    if (key.level >= 4)
                        ++result.cappedLeaves;
                }
            } });
        return result;
    }
}

TEST_CASE("Cartesian ownership routes preserve exact cell fields holes halos and source lifetime")
{
    RoutedFields<2>();
    RoutedFields<3>();
}
TEST_CASE("Common Cartesian Simulation migration retains fixed-work BDF DITR pMG and LVR trajectories")
{
    Trajectory<2>(true, 0);
    Trajectory<3>(false, 0);
    Trajectory<2>(false, 1);
    Trajectory<2>(false, 2);
}

TEST_CASE("Imported wall and repeated passive P1 sizing agree across distributed reduction routes")
{
    namespace CT = DNDS::Geom::CartesianInput;
    const DNDS::MPIInfo control(MPI_COMM_WORLD);
    const BoundaryWallTest::Fixture wall(control, 2, {{{-.55, -.55, 0}, {.55, .55, 0}, 41}});
    const BoundaryWallTest::Fixture otherWall(control, 2, {{{.2, -.8, 0}, {1.4, .4, 0}, 42}});
    const auto sourcePath = (std::filesystem::path(__FILE__).parent_path().parent_path().parent_path().parent_path() /
                             "data/mesh/UniformSquare_10.cgns")
                                .string();

    auto makeSettings = [&](const std::string &route)
    {
        CT::CartesianMeshSettings settings;
        settings.side = 6;
        settings.origin = {-3., -3., 0.};
        settings.height = 6;
        settings.maximumLevel = 5;
        settings.baseSize = .75;
        settings.wallResolution = .375;
        settings.sizingRoute = route;
        settings.construction.redistribution = "always";
        settings.wall.file = wall.path;
        settings.wall.readerRank = control.size - 1;
        settings.wall.maximumRequestsPerRound = 3;
        settings.wall.maximumFacetsPerRound = 3;
        settings.wall.bodies.push_back({41, 7, "imported", {{-1, "Box0"}}, .375, .75});
        CT::CartesianMeshSourceSettings passive;
        passive.file = sourcePath;
        passive.metric = "maximumEdge";
        passive.multiplier = 2.25;
        passive.averageMinPasses = 1;
        settings.meshSizeSources = {passive, passive};
        settings.meshSizeSources.back().averageMinPasses = 0;
        settings.excludeSolidInteriorFromSizing = true;
        return settings;
    };

    const auto build = [&](const std::string &route, bool wallSizing = true)
    {
        auto settings = makeSettings(route);
        if (!wallSizing)
        {
            settings.wallResolution = 0;
            settings.wall.bodies.front().size = 0;
            settings.wall.bodies.front().band = 0;
        }
        return C::PrepareCartesianDomainGeometry(2, settings, R::CommunicationContext::Duplicate(control.comm));
    };
    const auto ownerReduced = build("backgroundOwner");
    const auto sourceReduced = build("source");
    const auto contactOnly = build("backgroundOwner", false);
    const auto expected = ImportedSizing(ownerReduced);
    const auto actual = ImportedSizing(sourceReduced);
    const auto contact = ImportedSizing(contactOnly);
    REQUIRE(expected.keys == actual.keys);
    CHECK(expected.solidKinds == actual.solidKinds);
    CHECK(expected.cappedLeaves == actual.cappedLeaves);
    CHECK(expected.selectedWallHoles == actual.selectedWallHoles);
    CHECK(expected.badHoleLabels == 0);
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Max>(int(expected.keys != contact.keys), control.comm) > 0);
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(expected.solidKinds[2], control.comm) > 0);
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(expected.selectedWallHoles, control.comm) > 0);
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(expected.cappedLeaves, control.comm) > 0);

    // A second import has its own geometry and wall sizing policy; reusing
    // the first import's labels or contact bands must be observable.
    auto other = makeSettings("backgroundOwner");
    other.wall.file = otherWall.path;
    other.wall.bodies.front() = {42, 9, "other", {{-1, "Box0"}}, .375, 0};
    other.excludeSolidInteriorFromSizing = false;
    const auto second = C::PrepareCartesianDomainGeometry(2, other, R::CommunicationContext::Duplicate(control.comm));
    const auto secondSnapshot = ImportedSizing(second, 42, 9);
    CHECK(secondSnapshot.badHoleLabels == 0);
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(secondSnapshot.selectedWallHoles, control.comm) > 0);
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Max>(int(secondSnapshot.keys != expected.keys), control.comm) > 0);

    // Exercise the same imports in one production batch with reversed,
    // overlapping groups. The final rank is control-only when possible.
    std::vector<int> firstRanks, secondRanks;
    const int participants = control.size > 2 ? control.size - 1 : control.size;
    for (int r = participants - 1; r >= 0; --r)
    {
        firstRanks.push_back(r);
        if (r > 0 || participants == 1)
            secondRanks.push_back(r);
    }
    std::reverse(secondRanks.begin(), secondRanks.end());
    C::DomainPlacement placement(control.comm, {{"first", firstRanks}, {"second", secondRanks}});
    auto firstSettings = makeSettings("source");
    auto secondSettings = other;
    firstSettings.wall.readerRank = int(firstRanks.size()) - 1;
    secondSettings.wall.readerRank = int(secondRanks.size()) - 1;
    std::array<std::optional<ImportedSizingSnapshot>, 2> reference;
    for (I slot = 0; slot < 2; ++slot)
        if (placement.DomainRank(slot) >= 0)
        {
            const auto &settings = slot ? secondSettings : firstSettings;
            const auto single = C::PrepareCartesianDomainGeometry(2, settings, placement.Context(slot));
            reference[size_t(slot)] = ImportedSizing(single, slot ? 42 : 41, slot ? 9 : 7);
        }
    using Batch = DNDS::Geom::Cartesian::StaticMeshBatch;
    std::vector<Batch::Slot> slots(2);
    if (placement.DomainRank(0) >= 0)
        slots[0].emplace(Batch::Input{2, firstSettings, placement.Context(0)});
    if (placement.DomainRank(1) >= 0)
        slots[1].emplace(Batch::Input{2, secondSettings, placement.Context(1)});
    // CGNS parsing and serial METIS are reader-local here. All other ranks
    // must reach joint setup without waiting for a membership reduction.
    auto results = [&]
    {
        RecutProbe probe(placement.Control());
        auto prepared = Batch::Build(placement.ControlContext(), slots);
        CHECK(recutMemberReductions == 0);
        CHECK(recutMemberGathers == 0);
        return prepared;
    }();

    // Also isolate directory preparation to count the nonblocking posts.
    // The rank outside both groups must enter admission and rejection.
    using Queries = DNDS::Geom::PreparedBoundaryQueries;
    std::vector<std::optional<Queries::Input>> directories(results.size());
    int expectedPosts = 0;
    for (size_t slot = 0; slot < results.size(); ++slot)
        if (results[slot])
        {
            const auto &wallSource = std::get<DNDS::Geom::Cartesian::StaticMesh<2>>(*results[slot]).wall;
            directories[slot].emplace(Queries::Input{wallSource->Source(), placement.Context(slot), wallSource->Settings()});
            ++expectedPosts;
        }
    auto invalid = directories;
    if (placement.DomainRank(0) == 0)
        invalid[0]->settings.maximumPointBytes = 0;
    CHECK_THROWS(Queries::PrepareBatch(placement.ControlContext(), invalid));
    {
        RecutProbe probe(placement.Control());
        const auto rebuilt = Queries::PrepareBatch(placement.ControlContext(), directories);
        CHECK(recutMemberReductions == 0);
        CHECK(recutMemberGathers == 0);
        CHECK(directoryPosts == expectedPosts);
        for (size_t i = 0; i < directories.size(); ++i)
        {
            REQUIRE(bool(rebuilt[i]) == bool(directories[i]));
            if (rebuilt[i])
                rebuilt[i]->ValidateFor(directories[i]->source);
        }
    }
    for (size_t slot = 0; slot < results.size(); ++slot)
    {
        REQUIRE(results[slot].has_value() == reference[slot].has_value());
        if (!results[slot])
            continue;
        auto mesh = std::get<DNDS::Geom::Cartesian::StaticMesh<2>>(std::move(*results[slot]));
        C::PreparedDomainGeometry prepared(std::move(mesh.space), std::move(mesh.solid), {}, {}, std::move(mesh.wall), std::move(mesh.passive));
        const auto actual = ImportedSizing(prepared, slot ? 42 : 41, slot ? 9 : 7);
        CHECK(actual.keys == reference[slot]->keys);
        CHECK(actual.solidKinds == reference[slot]->solidKinds);
        CHECK(actual.badHoleLabels == 0);
    }
}

TEST_CASE("Stationary wall repair refines fluid center crossings and agrees across batched grids")
{
    namespace CT = DNDS::Geom::CartesianInput;
    using Batch = DNDS::Geom::Cartesian::StaticMeshBatch;
    using Supports = DNDS::Geom::Cartesian::StationarySupportBatch;
    using Kind = DNDS::Geom::Cartesian::SolidCellKind;
    const DNDS::MPIInfo control(MPI_COMM_WORLD);
    const BoundaryWallTest::Fixture wall(control, 2, {{{-.2, -.73, 0}, {.2, .73, 0}, 41}});
    const BoundaryWallTest::Fixture other(control, 2, {{{-.2, -.68, 0}, {.2, .82, 0}, 42}});
    std::array<CT::CartesianMeshSettings, 2> settings;
    for (size_t slot = 0; slot < settings.size(); ++slot)
    {
        auto &s = settings[slot];
        s.side = 4;
        s.origin = {-2., -2., 0.};
        s.height = 6;
        s.maximumLevel = 5;
        s.baseSize = 1;
        s.wall.file = slot ? other.path : wall.path;
        s.wall.readerRank = control.size - 1;
        s.wall.maximumFacetsPerRound = 3;
        s.wall.bodies.push_back({slot ? 42 : 41, slot ? 9 : 7, "imported", {{-1, "Box0"}}, 0, 0});
        s.wallRefinement.maximumLevel = 5;
    }
    const auto controlContext = R::CommunicationContext::Duplicate(control.comm);
    const std::array contexts{R::CommunicationContext::Duplicate(control.comm), R::CommunicationContext::Duplicate(control.comm)};
    auto rejected = settings[0];
    rejected.wallRefinement.maximumLevel = 2; // h=1: both centers are outside the thin wall.
    std::vector<Batch::Slot> invalid(2);
    invalid[0].emplace(Batch::Input{2, rejected, contexts[0]});
    invalid[1].emplace(Batch::Input{2, settings[1], contexts[1]});
    CHECK_THROWS(Batch::Build(controlContext, invalid));

    std::array<ImportedSizingSnapshot, 2> reference;
    for (size_t slot = 0; slot < settings.size(); ++slot)
    {
        const auto single = C::PrepareCartesianDomainGeometry(2, settings[slot], contexts[slot]);
        reference[slot] = ImportedSizing(single, slot ? 42 : 41, slot ? 9 : 7);
        auto unrefined = settings[slot];
        unrefined.wallRefinement.maximumLevel = -1;
        const auto original = C::PrepareCartesianDomainGeometry(2, unrefined, contexts[slot]);
        const auto originalSnapshot = ImportedSizing(original, slot ? 42 : 41, slot ? 9 : 7);
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Max>(int(reference[slot].keys != originalSnapshot.keys), control.comm) > 0);
        CHECK(reference[slot].badHoleLabels == 0);
        // The finest repaired boxes at x=0 have width .25. They cross
        // x=+/-.2, so even a solid center cannot certify the whole box.
        CHECK(reference[slot].selectedWallHoles == 0);
    }
    // Retry after collective rejection using the original settings and context.
    std::vector<Batch::Slot> slots(2);
    for (size_t slot = 0; slot < settings.size(); ++slot)
        slots[slot].emplace(Batch::Input{2, settings[slot], contexts[slot]});
    auto results = Batch::Build(controlContext, slots);
    std::vector<Supports::Slot> requests(results.size());
    for (size_t i = 0; i < results.size(); ++i)
    {
        REQUIRE(results[i].has_value());
        const auto &mesh = std::get<DNDS::Geom::Cartesian::StaticMesh<2>>(*results[i]);
        const auto &body = settings[i].wall.bodies.front();
        requests[i].emplace(Supports::Input<2>{mesh.space, mesh.solid, *mesh.wall, body.id, body.zone, 3});
    }
    std::vector<std::optional<DNDS::Geom::Cartesian::StationaryWallSupport>> support;
    {
        RecutProbe probe(controlContext->Communicator());
        support = Supports::Build(controlContext, requests);
        CHECK(recutMemberReductions == 0);
        CHECK(recutMemberGathers == 0);
        CHECK(maxPendingDirectories == 2);
    }
    for (size_t slot = 0; slot < results.size(); ++slot)
    {
        REQUIRE(support[slot].has_value());
        auto mesh = std::get<DNDS::Geom::Cartesian::StaticMesh<2>>(std::move(*results[slot]));
        I inside = 0;
        {
            const auto read = mesh.space.Mesh().AcquireRead();
            const auto view = read.HostView();
            const auto &centers = support[slot]->Centers();
            REQUIRE(centers.size() == size_t(view.ownedCells));
            for (I row = 0; row < view.ownedCells; ++row)
            {
                const auto x = view.CellCenter(row);
                const bool solid = std::abs(x[0]) < .2 && x[1] > (slot ? -.68 : -.73) && x[1] < (slot ? .82 : .73);
                CHECK(centers[row].kind == (solid ? Kind::Hole : Kind::Fluid));
                if (solid)
                {
                    ++inside;
                    CHECK(support[slot]->CertificateKind(row) == Kind::ForcingBand);
                    CHECK(centers[row].body == (slot ? 42 : 41));
                    CHECK(centers[row].zone == (slot ? 9 : 7));
                }
            }
        }
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(inside, control.comm) > 0);
        C::PreparedDomainGeometry prepared(std::move(mesh.space), std::move(mesh.solid), {}, {}, std::move(mesh.wall), std::move(mesh.passive));
        const auto actual = ImportedSizing(prepared, slot ? 42 : 41, slot ? 9 : 7);
        CHECK(actual.keys == reference[slot].keys);
        CHECK(actual.solidKinds == reference[slot].solidKinds);
        CHECK(actual.badHoleLabels == 0);
    }
}

namespace
{
    template <int dim>
    C::PreparedDomainGeometry RecutSource(const std::shared_ptr<R::CommunicationContext> &context, bool exhausted = false)
    {
        using Tree = T::D::DistributedDyadicTree<dim>;
        constexpr auto order = dim == 2 ? T::D::SfcOrdering::Morton : T::D::SfcOrdering::Hilbert;
        auto tree = Tree::Uniform(context, 4, 2, order);
        if constexpr (dim == 3)
        {
            // Equal leaf totals keep round zero an identity. Refine one
            // corner per member to exercise hanging and periodic contacts.
            std::vector<uint8_t> flags(size_t(tree.OwnedCount()));
            flags.front() = 1;
            tree = tree.RefineOwned(flags);
        }
        if (exhausted)
            tree = Tree::FromOwnedArray(context, 4, order, tree.OwnedKeys(), UINT64_MAX);
        T::T::PeriodicAxes<dim> periodic;
        periodic.enabled[1] = true;
        auto space = T::T::CartesianCellSpace<dim>::Build(T::T::CartesianTreeMesh<dim>::Build(tree, {}, nullptr, {}, periodic));
        return C::PreparedDomainGeometry(space, T::Fixture<dim>::BuildMask(space, T::Solid::Low, 0)).PrepareNumericalSpace();
    }

    template <int dim>
    void CheckRebuilt(const T::T::CartesianCellSpace<dim> &source, const T::T::CartesianCellSpace<dim> &target,
                      const T::T::CartesianSolidMask<dim> &mask, const std::vector<uint64_t> &cuts)
    {
        // Standalone rebuild rediscovers contacts and ghosts from the
        // redistributed keys. Reclassify the analytic solid independently.
        const auto tree = source.Mesh().Topology().Repartition(cuts);
        const auto reference = T::T::CartesianCellSpace<dim>::Build(source.Mesh().Rebuilt(tree));
        const auto expected = T::Fixture<dim>::BuildMask(reference, T::Solid::Low, 0);
        const auto actualRead = target.Mesh().AcquireRead(), expectedRead = reference.Mesh().AcquireRead();
        const auto a = actualRead.HostView(), b = expectedRead.HostView();
        const auto maskRead = mask.AcquireRead(), solidRead = expected.AcquireRead();
        REQUIRE(a.localCells == b.localCells);
        REQUIRE(a.ownedCells == b.ownedCells);
        REQUIRE(a.localFaces == b.localFaces);
        CHECK(a.ownedFaces == b.ownedFaces);
        for (I row = 0; row < a.localCells; ++row)
        {
            CHECK(a.CellKey(row) == b.CellKey(row));
            for (int side = 0; side < 2; ++side)
                CHECK(a.cellOwners(row, side) == b.cellOwners(row, side));
            const auto got = maskRead.HostView().Record(row), want = solidRead.HostView().Record(row);
            CHECK(got.kind == want.kind);
            CHECK(got.body == want.body);
            CHECK(got.zone == want.zone);
            if (row >= a.ownedCells)
                continue;
            REQUIRE(a.CellFaces(row).size() == b.CellFaces(row).size());
            for (I slot = 0; slot < I(a.CellFaces(row).size()); ++slot)
            {
                CHECK(a.CellFaces(row)[slot] == b.CellFaces(row)[slot]);
                CHECK(a.FaceParentSlot(row, slot) == b.FaceParentSlot(row, slot));
            }
        }
        for (I face = 0; face < a.localFaces; ++face)
        {
            for (int j = 0; j < dim + 2; ++j)
                CHECK(a.faceKeys(face, j) == b.faceKeys(face, j));
            for (int j = 0; j < 4; ++j)
                CHECK(a.parentMaps(face, j) == b.parentMaps(face, j));
            for (int side = 0; side < 2; ++side)
                CHECK(a.faceCells(face, side) == b.faceCells(face, side));
            CHECK(a.normalSigns(face, 0) == b.normalSigns(face, 0));
            CHECK(a.faceOwners(face, 0) == b.faceOwners(face, 0));
            CHECK(a.GetFaceZone(face) == b.GetFaceZone(face));
        }
    }

    void RequireRecut(DNDS::CFV::DerivedDataTransfer &transfer, const std::vector<uint64_t> &cuts)
    {
        transfer.VisitCartesian([&](const auto &geometry)
                                {
            const auto &before = geometry.sourceSpace.Mesh().Topology();
            const auto &after = geometry.destinationSpace.Mesh().Topology();
            const auto &from = *geometry.sourceNumbering;
            const auto &to = *geometry.destinationNumbering;
            const bool unchanged = before.Directory().Cuts() == cuts;
            CHECK(after.Directory().Cuts() == cuts);
            CHECK(after.Generation() == before.Generation() + !unchanged);
            CHECK(geometry.destinationSpace.Mesh().Periodic() == geometry.sourceSpace.Mesh().Periodic());
            CHECK((geometry.sourceSpace.Publication() == geometry.destinationSpace.Publication()) == unchanged);
            CHECK((geometry.sourceSolid.Publication() == geometry.destinationSolid.Publication()) == unchanged);
            CHECK((from.Publication() == to.Publication()) == unchanged);

            if (!unchanged)
                CheckRebuilt(geometry.sourceSpace, geometry.destinationSpace, geometry.destinationSolid, cuts);
            const auto &cells = transfer.Cells();
            CHECK(cells.SourceRows() == from.Cells().NumOwned());
            CHECK(cells.DestinationRows() == to.Cells().NumOwned());
            if (unchanged)
            {
                std::vector<I> self(size_t(cells.SourceRows()));
                std::iota(self.begin(), self.end(), I(0));
                CHECK(cells.SendRows()[size_t(before.Rank())] == self);
                CHECK(cells.ReceiveRows() == cells.SendRows());
            }
            R::Array<uint64_t> source(R::RowLayout::Dense(cells.SourceRows(), 1));
            R::Array<uint64_t> destination(R::RowLayout::Dense(cells.DestinationRows(), 1));
            {
                auto write = source.Write();
                for (I i = 0; i < cells.SourceRows(); ++i)
                    write.View()(i, 0) = before.Codec().Interval(before.OwnedNode(from.CellToLeaf(i))).begin;
            }
            transfer.CopyCells(source, destination, 1, "compact key");
            const auto read = destination.Read();
            const auto mask = geometry.destinationSolid.AcquireRead();
            for (I leaf = 0; leaf < after.OwnedCount(); ++leaf)
            {
                const auto cell = to.LeafToCell(leaf);
                CHECK((cell != DNDS::UnInitIndex) == mask.HostView().IsActive(leaf));
                if (cell != DNDS::UnInitIndex)
                    CHECK(read.View()(cell, 0) == after.Codec().Interval(after.OwnedNode(leaf)).begin);
            } });
    }
}

extern "C" int MPI_Allreduce(const void *in, void *out, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm)
{
    if (recutControl != MPI_COMM_NULL && comm != recutControl)
        ++recutMemberReductions;
    return PMPI_Allreduce(in, out, count, type, op, comm);
}

extern "C" int MPI_Iallgather(const void *in, int n, MPI_Datatype type, void *out, int m, MPI_Datatype result,
                              MPI_Comm comm, MPI_Request *request)
{
    if (recutControl != MPI_COMM_NULL && comm != recutControl)
    {
        ++directoryPosts;
        maxPendingDirectories = std::max(maxPendingDirectories, ++pendingDirectories);
    }
    return PMPI_Iallgather(in, n, type, out, m, result, comm, request);
}

extern "C" int MPI_Allgather(const void *in, int n, MPI_Datatype type, void *out, int m, MPI_Datatype result, MPI_Comm comm)
{
    if (recutControl != MPI_COMM_NULL && comm != recutControl)
        ++recutMemberGathers;
    return PMPI_Allgather(in, n, type, out, m, result, comm);
}

namespace
{
    template <int dim>
    void CompareConstructed(const C::CartesianDomainSource<dim> &actual,
                            const C::CartesianDomainSource<dim> &reference)
    {
        const auto &as = actual.space, &es = reference.space;
        CHECK(as.Mesh().Topology().Directory().Cuts() == es.Mesh().Topology().Directory().Cuts());
        CHECK(as.Mesh().Periodic() == es.Mesh().Periodic());
        CHECK(as.Cells().NumOwned() == es.Cells().NumOwned());
        REQUIRE(as.Cells().NumLocal() == es.Cells().NumLocal());
        const auto ar = as.Mesh().AcquireRead(), er = es.Mesh().AcquireRead();
        const auto a = ar.HostView(), e = er.HostView();
        const auto am = actual.solid.AcquireRead(), em = reference.solid.AcquireRead();
        CHECK(a.localFaces == e.localFaces);
        for (I row = 0; row < a.localCells; ++row)
        {
            CHECK(a.CellKey(row) == e.CellKey(row));
            CHECK(as.Cells().LocalToGlobal(row) == es.Cells().LocalToGlobal(row));
            for (int col = 0; col < 2; ++col)
                CHECK(a.cellOwners(row, col) == e.cellOwners(row, col));
            const auto got = am.HostView().Record(row), want = em.HostView().Record(row);
            CHECK(got.kind == want.kind);
            CHECK(got.body == want.body);
            CHECK(got.zone == want.zone);
        }
    }
}

TEST_CASE("Cartesian domain ingress coordinates independent analytical construction")
{
    const DNDS::MPIInfo world(MPI_COMM_WORLD);
    const auto control = R::CommunicationContext::Duplicate(world.comm);
    std::array<C::DomainConfig, 2> domains;
    std::array<C::DomainSetupTimings, 2> timings;
    std::array<std::shared_ptr<R::CommunicationContext>, 2> contexts;
    std::vector<std::optional<C::DomainMeshInput>> inputs(2);
    for (size_t slot = 0; slot < inputs.size(); ++slot)
    {
        auto &settings = domains[slot].settings.mesh;
        settings.kind = "cartesian";
        settings.dimension = slot ? 3 : 2;
        auto &tree = settings.cartesian;
        tree.height = 5;
        tree.maximumLevel = slot ? 0 : 3;
        tree.baseSize = slot ? 1. : .25;
        tree.periodicAxes[0] = !slot;
        if (!slot)
        {
            C::CartesianSolidRegionSettings solid;
            solid.id = 7;
            solid.zone = 17;
            solid.region.center = {.5, .5, 0};
            solid.region.radius = .21;
            tree.solids.push_back(solid);
            C::CartesianSizeRegionSettings region;
            region.region.center = {.25, .25, 0};
            region.region.radius = .2;
            region.size = .125;
            tree.sizeRegions.push_back(region);
        }
        // At four ranks, rank 3 is control-only, rank 1 participates in
        // both groups, and the first group reverses its rank order. A 3D
        // root-only mesh also leaves all but one group member empty.
        const bool member = world.size <= 2 || (slot ? world.rank == 1 || world.rank == 2 : world.rank < 2);
        MPI_Comm group = MPI_COMM_NULL;
        MPI_Comm_split(world.comm, member ? 0 : MPI_UNDEFINED, slot ? world.rank : -world.rank, &group);
        if (member)
        {
            contexts[slot] = R::CommunicationContext::Duplicate(group);
            MPI_Comm_free(&group);
            inputs[slot].emplace(C::DomainMeshInput{domains[slot], contexts[slot], timings[slot], {}});
        }
    }
    // Local admission failure must reject on all control ranks, then permit
    // retry with the same contexts and unchanged geometry inputs.
    if (world.rank == 0)
        domains[0].settings.mesh.kind = "bad-kind";
    CHECK_THROWS(C::ReadCartesianDomains(control, inputs));
    domains[0].settings.mesh.kind = "cartesian";
    std::vector<std::optional<C::PreparedDomainGeometry>> actual;
    {
        RecutProbe probe(control->Communicator());
        actual = C::ReadCartesianDomains(control, inputs);
        CHECK(recutMemberReductions == 0);
        CHECK(recutMemberGathers == 0);
    }
    for (size_t slot = 0; slot < inputs.size(); ++slot)
    {
        CHECK(bool(actual[slot]) == bool(inputs[slot]));
        if (!inputs[slot])
            continue;
        const auto &settings = domains[slot].settings.mesh;
        const auto expected = C::PrepareCartesianDomainGeometry(settings.dimension, settings.cartesian, contexts[slot]);
        actual[slot]->VisitSource([&](const auto &got)
                                  {
            using Source = std::decay_t<decltype(got)>;
            if constexpr (std::is_same_v<Source, C::CartesianDomainSource<2>> || std::is_same_v<Source, C::CartesianDomainSource<3>>)
                expected.VisitSource([&](const auto &want)
                                     {
                    if constexpr (std::is_same_v<Source, std::decay_t<decltype(want)>>)
                        CompareConstructed(got, want);
                    else
                        FAIL("Cartesian dimensions differ"); });
            else
                FAIL("expected Cartesian geometry"); });
    }
}

TEST_CASE("Cartesian recut preserves identity and groups mixed overlapping SFC memberships")
{
    using Batch = C::PreparedGeometryRedistribution;
    using Selection = C::CartesianSfcRedistribution;
    const DNDS::MPIInfo world(MPI_COMM_WORLD);
    const auto control = R::CommunicationContext::Duplicate(world.comm);
    std::vector<std::optional<Batch::Request>> slots(2);
    std::array<std::optional<C::PreparedDomainGeometry>, 2> sources;
    std::array<C::DomainRedistributionInput, 2> inputs{Selection{}, Selection{}};
    std::array<std::vector<uint64_t>, 2> expected;
    for (size_t k = 0; k < slots.size(); ++k)
    {
        // At np4 one rank has no geometry. Rank one belongs to both,
        // and the 2D membership runs in reverse control rank order.
        const bool member = world.size <= 2 || (k ? world.rank == 1 || world.rank == 2 : world.rank < 2);
        MPI_Comm comm = MPI_COMM_NULL;
        MPI_Comm_split(world.comm, member ? 0 : MPI_UNDEFINED, k ? world.rank : -world.rank, &comm);
        if (!member)
            continue;
        const auto context = R::CommunicationContext::Duplicate(comm);
        MPI_Comm_free(&comm);
        sources[k].emplace(k ? RecutSource<3>(context) : RecutSource<2>(context));
        slots[k].emplace(Batch::Request{*sources[k], inputs[k], 1, context});
    }

    for (int round = 0; round < 3; ++round)
    {
        for (size_t k = 0; k < slots.size(); ++k)
            if (slots[k])
                sources[k]->VisitSource([&](const auto &geometry)
                                        {
                    if constexpr (!std::is_same_v<std::decay_t<decltype(geometry)>, DNDS::ssp<DNDS::Geom::UnstructuredMesh>>)
                    {
                        auto &request = std::get<Selection>(inputs[k]);
                        const auto &tree = geometry.space.Mesh().Topology();
                        if (!k && round < 2)
                        {
                            expected[k] = request.cuts = tree.Directory().Cuts();
                            return;
                        }
                        request.mode = Selection::Mode::Weighted;
                        request.cuts.clear();
                        request.cutRule = k ? T::D::CutRule::NearestPrefix : T::D::CutRule::FirstCrossing;
                        request.ownedWeights.assign(size_t(tree.OwnedCount()), round && !tree.Rank() ? 3. : 1.);
                        expected[k] = tree.WeightedCuts(request.ownedWeights, request.cutRule);
                    } });
        if (!round && world.size > 1)
        {
            // Individually valid but inconsistent cuts must reject on the
            // whole control group before any rank chooses the identity path.
            if (world.rank == 0)
                std::get<Selection>(inputs[0]).cuts[1] = 0;
            CHECK_THROWS(Batch::PrepareBatch(control, slots));
            if (world.rank == 0)
                std::get<Selection>(inputs[0]).cuts = expected[0];
        }
        std::unique_ptr<Batch> plan;
        {
            RecutProbe probe(control->Communicator());
            plan = Batch::PrepareBatch(control, slots);
            CHECK(recutMemberReductions == 0);
        }
        for (size_t k = 0; k < slots.size(); ++k)
            if (slots[k])
                RequireRecut(plan->Transfer(k), expected[k]);
            else
                CHECK_THROWS(plan->Transfer(k));
        plan->Publish();
    }

    // An unchanged cut must not hide an exhausted generation.
    const auto exhausted = RecutSource<2>(control, true);
    Selection same;
    exhausted.VisitSource([&](const auto &geometry)
                          {
        if constexpr (std::is_same_v<std::decay_t<decltype(geometry)>, C::CartesianDomainSource<2>>)
            same.cuts = geometry.space.Mesh().Topology().Directory().Cuts(); });
    CHECK_THROWS(Batch::Prepare(exhausted, same, 1, control));
}

namespace
{
    /// During mixed migration the first persistent payload is the leaf
    /// permutation. Keep the actual request handles until their Waitall.
    /// The native partition scan must occur inside that interval. Finally
    /// both mesh kinds must enter the same parent-route admission.
    struct MixedRecutProbe
    {
        bool enabled = false;
        MPI_Request first = MPI_REQUEST_NULL;
        bool submitted = false, scannedWhilePending = false, retired = false;
        int parentPosts = 0, lastParents = 0;
    };
    thread_local MixedRecutProbe mixedRecut;

    // MeshRecords uses transient receives on the control context. Identify
    // the request that is still live when the native reader starts. Later
    // native traffic must neither replace it nor consume its completion.
    struct IngressProbe
    {
        MPI_Comm control = MPI_COMM_NULL;
        MPI_Request pending = MPI_REQUEST_NULL;
        bool reading = false, postedBeforeRead = false, pendingAtGhosts = false, retired = false;
    };
    thread_local IngressProbe ingressProbe;
}

extern "C" int MPI_Irecv(void *data, int count, MPI_Datatype type, int source, int tag,
                         MPI_Comm comm, MPI_Request *request)
{
    const auto code = PMPI_Irecv(data, count, type, source, tag, comm, request);
    if (code == MPI_SUCCESS && ingressProbe.control == comm && !ingressProbe.reading)
        ingressProbe.pending = *request;
    return code;
}

extern "C" int MPI_Startall(int count, MPI_Request requests[])
{
    const int code = PMPI_Startall(count, requests);
    if (mixedRecut.enabled && count && !mixedRecut.submitted)
    {
        mixedRecut.first = requests[0];
        mixedRecut.submitted = true;
    }
    return code;
}

extern "C" int MPI_Iscan(const void *input, void *out, int count, MPI_Datatype type,
                         MPI_Op op, MPI_Comm comm, MPI_Request *request)
{
    if (mixedRecut.enabled && mixedRecut.submitted && !mixedRecut.retired)
        mixedRecut.scannedWhilePending = true;
    return PMPI_Iscan(input, out, count, type, op, comm, request);
}

extern "C" int MPI_Ialltoall(const void *in, int n, MPI_Datatype type, void *out, int m,
                             MPI_Datatype result, MPI_Comm comm, MPI_Request *request)
{
    if (mixedRecut.enabled && type == MPI_INT && result == MPI_INT && (n == 1 || n == 2))
        ++mixedRecut.parentPosts;
    return PMPI_Ialltoall(in, n, type, out, m, result, comm, request);
}

extern "C" int MPI_Waitall(int count, MPI_Request requests[], MPI_Status statuses[])
{
    if (ingressProbe.pending != MPI_REQUEST_NULL)
        for (int i = 0; i < count; ++i)
            if (requests[i] == ingressProbe.pending)
            {
                ingressProbe.retired = ingressProbe.reading;
                ingressProbe.pending = MPI_REQUEST_NULL;
                break;
            }
    if (recutControl != MPI_COMM_NULL && count)
        pendingDirectories = 0;
    if (mixedRecut.enabled && count)
    {
        if (mixedRecut.submitted && !mixedRecut.retired)
            for (int i = 0; i < count; ++i)
                if (requests[i] == mixedRecut.first)
                    mixedRecut.retired = true;
        if (mixedRecut.parentPosts)
        {
            mixedRecut.lastParents = mixedRecut.parentPosts;
            mixedRecut.parentPosts = 0;
        }
    }
    return PMPI_Waitall(count, requests, statuses);
}

TEST_CASE("Mixed ingress keeps tree requests posted across native setup and drains on rejection")
{
    namespace D = DNDS::Diagnostics;
    namespace CT = DNDS::Geom::Cartesian;
    const DNDS::MPIInfo world(MPI_COMM_WORLD);
    // The native reader shares rank zero with a reversed tree pair.
    // At four ranks the other native member owns no tree and rank 3 is idle.
    std::vector<C::DomainRankGroup> groups{{"native", {0}}, {"fresh", {0}}, {"restart", {0}}};
    if (world.size > 1)
    {
        groups[0].ranks.push_back(world.size > 2 ? 2 : 1);
        groups[1].ranks = groups[2].ranks = {1, 0};
    }
    C::DomainPlacement placement(world.comm, groups);
    const auto control = placement.ControlContext();
    std::vector<C::DomainConfig> domains(groups.size());
    std::vector<C::DomainSetupTimings> timings(groups.size());
    std::vector<std::optional<C::DomainMeshInput>> inputs(groups.size());
    std::vector<CT::CartesianArchiveBatch::Slot> saved(groups.size());
    std::vector<std::optional<C::PreparedDomainGeometry>> reference(groups.size());
    for (const auto i : placement.LocalDomains())
    {
        auto &d = domains[i];
        d.placement = groups[i];
        D::SetupProgress progress;
        auto &m = d.settings.mesh;
        m.dimension = 2;
        if (!i)
        {
            const auto root = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path().parent_path();
            m.file = (root / "data/mesh/Uniform_3x3_wall.cgns").string();
            m.boundaryIds = {{"WALL", 7}};
            progress = D::SetupProgress([](const D::SetupProgressEvent &event)
                                        {
                if (event.state != D::SetupProgressState::Starting) return;
                if (event.phase == "mesh/read")
                {
                    ingressProbe.reading = true;
                    ingressProbe.postedBeforeRead = ingressProbe.pending != MPI_REQUEST_NULL;
                }
                if (event.phase == "mesh/ghost")
                    ingressProbe.pendingAtGhosts = ingressProbe.pending != MPI_REQUEST_NULL; });
        }
        else
        {
            m.kind = "cartesian";
            auto &s = m.cartesian;
            s.height = 5;
            s.maximumLevel = 3;
            s.baseSize = .125;
            s.periodicAxes[0] = true;
            if (i == 2)
            {
                C::CartesianSolidRegionSettings body;
                body.id = 7;
                body.zone = 17;
                body.region.center = {.5, .5, 0};
                body.region.radius = .21;
                s.solids.push_back(body);
            }
            const auto context = placement.Context(i);
            reference[i] = C::PrepareCartesianDomainGeometry(2, s, context);
            if (i == 2)
            {
                auto file = std::make_shared<DNDS::Serializer::SerializerJSON>();
                reference[i]->VisitSource([&](const auto &source)
                                          {
                    if constexpr (std::is_same_v<std::decay_t<decltype(source)>, C::CartesianDomainSource<2>>)
                    {
                        const auto image = CT::CartesianSolidSnapshot<2>::Capture(source.space, source.solid);
                        image.WriteTreeArchive(context, file, "cartesian_tree");
                        image.WriteArchive(context, file, "cartesian_solid");
                    } });
                saved[i] = CT::CartesianArchiveBatch::Read(2, context, file, DNDS::Serializer::ArrayGlobalOffset_Unknown);
                // Rebuilding the saved grid from configuration would lose the solid.
                s.solids.clear();
            }
        }
        inputs[i].emplace(C::DomainMeshInput{d, placement.Context(i), timings[i], progress});
    }
    std::vector<std::optional<C::PreparedDomainGeometry>> result;
    for (bool reject : {true, false})
    {
        domains[0].settings.mesh.repartition = reject; // invalid for serial input
        ingressProbe = {placement.Control()};
        if (reject)
            CHECK_THROWS(C::ReadDomainGeometries(control, inputs, saved));
        else
            result = C::ReadDomainGeometries(control, inputs, saved);
        const auto observed = ingressProbe;
        ingressProbe = {};
        if (world.size > 1 && world.rank == 0)
        {
            CHECK(observed.postedBeforeRead);
            CHECK(observed.pendingAtGhosts == !reject);
            CHECK(observed.retired);
        }
        CHECK(observed.pending == MPI_REQUEST_NULL);
    }
    REQUIRE(result.size() == groups.size());
    for (size_t i = 0; i < inputs.size(); ++i)
    {
        REQUIRE(bool(result[i]) == bool(inputs[i]));
        if (!result[i])
            continue;
        CHECK(result[i]->IsCurrent());
        if (i == 0)
        {
            CHECK_FALSE(result[i]->IsCartesian());
            CHECK(result[i]->UnstructuredOwner()->NumCellGlobal() > 0);
            continue;
        }
        result[i]->VisitSource([&](const auto &got)
                               {
            if constexpr (std::is_same_v<std::decay_t<decltype(got)>, C::CartesianDomainSource<2>>)
                reference[i]->VisitSource([&](const auto &want)
                                          {
                    if constexpr (std::is_same_v<std::decay_t<decltype(want)>, C::CartesianDomainSource<2>>)
                        CompareConstructed(got, want);
                    else
                        FAIL("wrong reference geometry"); });
            else
                FAIL("expected a 2D tree"); });
    }
}

TEST_CASE("Mixed migration starts tree keys before native placement and admits all parent routes together")
{
    using Batch = C::PreparedGeometryRedistribution;
    const DNDS::MPIInfo world(MPI_COMM_WORLD);
    if (world.size < 2)
        return;
    auto control = R::CommunicationContext::Duplicate(world.comm);
    // At four ranks test a reversed shared pair and disjoint pairs. Also
    // include a placement with an excluded rank and a shared middle rank.
    for (int mode = 0; mode < (world.size >= 4 ? 3 : 1); ++mode)
    {
        std::vector<std::optional<Batch::Request>> slots(2);
        std::array<std::optional<C::PreparedDomainGeometry>, 2> sources;
        std::array<C::DomainRedistributionInput, 2> inputs{DNDS::Geom::ReorderInput{}, C::CartesianSfcRedistribution{}};
        for (size_t k = 0; k < slots.size(); ++k)
        {
            const int start = k ? mode : 0;
            const bool member = world.rank == start || world.rank == start + 1;
            MPI_Comm comm = MPI_COMM_NULL;
            MPI_Comm_split(world.comm, member ? 0 : MPI_UNDEFINED, k ? -world.rank : world.rank, &comm);
            if (!member)
                continue;
            auto context = R::CommunicationContext::Duplicate(comm);
            MPI_Comm_free(&comm);
            if (!k)
            {
                auto mesh = CauchyTest::PeriodicQuads(DNDS::MPIInfo(context->Communicator()), 4);
                sources[k].emplace(mesh);
                auto &request = std::get<DNDS::Geom::ReorderInput>(inputs[k]);
                request.explicitMaps.push_back({DNDS::Geom::EntityKind::Cell, std::vector<int>(size_t(mesh->NumCell()), 1)});
            }
            else
            {
                sources[k].emplace(RecutSource<2>(context));
                sources[k]->VisitSource([&](const auto &geometry)
                                        {
                    if constexpr (std::is_same_v<std::decay_t<decltype(geometry)>, C::CartesianDomainSource<2>>)
                        inputs[k] = Cuts(geometry.space); });
            }
            slots[k].emplace(Batch::Request{*sources[k], inputs[k], 1, context});
        }
        // Reject after the tree payload posts, drain all matched requests
        // and reuse the same tag namespace on the retry.
        auto &targets = std::get<DNDS::Geom::ReorderInput>(inputs[0]).explicitMaps;
        if (!world.rank)
            targets.front().targetRanks.front() = -1;
        mixedRecut = {true};
        CHECK_THROWS(Batch::PrepareBatch(control, slots));
        mixedRecut.enabled = false;
        if (slots[1])
        {
            CHECK(mixedRecut.submitted);
            CHECK(mixedRecut.retired);
        }
        if (!world.rank)
            targets.front().targetRanks.front() = 1;
        mixedRecut = {true};
        auto plan = Batch::PrepareBatch(control, slots);
        mixedRecut.enabled = false;
        if (slots[0] && slots[1])
            CHECK(mixedRecut.scannedWhilePending);
        if (slots[1])
            CHECK(mixedRecut.retired);
        CHECK(mixedRecut.lastParents == int(bool(slots[0])) + int(bool(slots[1])));
        if (slots[0])
        {
            const auto &transfer = plan->Transfer(0);
            CHECK(transfer.Cells().SourceRows() == 8);
            CHECK(transfer.Cells().DestinationRows() == (world.rank ? 16 : 0));
            CHECK(transfer.Mesh().SourceMesh() == sources[0]->UnstructuredOwner());
            CHECK(transfer.Mesh().DestinationMesh()->NumCell() == transfer.Cells().DestinationRows());
        }
        if (slots[1])
            RequireRecut(plan->Transfer(1), std::get<C::CartesianSfcRedistribution>(inputs[1]).cuts);
        plan->Publish();
    }
}
