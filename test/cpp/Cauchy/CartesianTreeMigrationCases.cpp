#include "CartesianTreeCellFixture.hpp"
#include "Cauchy/Geometry/GeometryRedistribution.hpp"
#include "Cauchy/Core/FieldMigration.hpp"
#include "Cauchy/Core/Simulation.hpp"

namespace
{
    namespace T = CartesianTreeCellTest;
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
                T::Backends(host, [&](const auto &plan, auto &, const auto &lane, int layout)
                            {
                    auto transition = C::PreparedGeometryRedistribution::Prepare(source, request, 1, communication);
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
                    T::Upload(original.CoupledField().Owned(), expectedSource.topRows(fixture.geometry.physical.owned), lane.Context());
                    T::Upload(original.CoupledField().Ghost(), Matrix::Constant(original.CoupledField().Ghost().RowCount(), expectedSource.cols(), T::Poison), lane.Context());
                    const C::FieldMigration fields(destination, transition->Transfer());
                    const auto moved = fields.Move(original);
                    CHECK(moved.CoupledField().Owned().Layout().Kind() == original.CoupledField().Owned().Layout().Kind());
                    CHECK(moved.CoupledField().Width() == original.CoupledField().Width());
                    EqualBytes(T::Read(original.CoupledField().Owned()), expectedSource.topRows(fixture.geometry.physical.owned));
                    transition->Transfer().VisitCartesian([&](const auto &geometry)
                    {
                        if constexpr (std::decay_t<decltype(geometry)>::dimension == dim)
                        {
                            const auto target = T::Fixture<dim>::BuildGeometry(geometry.destinationSpace, T::Solid::Low, dim - 1);
                            const auto expected = Marker<dim>(target, acm);
                            EqualBytes(T::Read(moved.CoupledField().Owned()), expected.topRows(target.physical.owned));
                            EqualBytes(T::Read(moved.CoupledField().Ghost()), expected.bottomRows(expected.rows() - target.physical.owned));
                            CHECK(geometry.sourceSolid.Generation() == geometry.destinationSolid.Generation());
                            if (mpi.size > 1) CHECK((geometry.destinationSpace.Cells().NumOwned() == 0) == (mpi.rank != 0));
                        }
                    });
                    transition->Publish();
                    CHECK_THROWS(transition->Transfer());
                    transition.reset();
                    CHECK_NOTHROW(destination.Metrics().Validate());
                    CHECK_NOTHROW(moved.Validate()); });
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
                    local.push_back(key.anchor[0]);
                    local.push_back(key.anchor[1]);
                    if constexpr (std::is_same_v<std::decay_t<decltype(geometry)>, C::CartesianDomainSource<3>>) local.push_back(key.anchor[2]);
                    else local.push_back(0);
                    local.push_back(key.level);
                    local.push_back(solidRead.HostView().IsActive(row));
                    for (I j = 0; j < state.cols(); ++j)
                    {
                        uint64_t bits;
                        std::memcpy(&bits, &state(row, j), sizeof(double));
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
        auto seed = Marker<dim>(fixture.geometry, acm).topRows(fixture.geometry.physical.owned).eval();
        if (acm)
            for (I row = 0; row < seed.rows(); ++row)
                if (fixture.geometry.active[size_t(row)])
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
