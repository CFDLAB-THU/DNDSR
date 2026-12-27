#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "DNDS/Diagnostics/CommunicationAudit.hpp"
#include "Cauchy/Core/DomainRankGroup.hpp"
#include "Cauchy/Core/DomainMesh.hpp"
#include "Cauchy/Core/RankExecution.hpp"
#include "Cauchy/Discretization/FiniteVolumePreparation.hpp"
#include "Cauchy/Discretization/SpatialBatch.hpp"
#include "Cauchy/Implicit/NonlinearNormSum.hpp"
#include "Cauchy/Implicit/NonlinearPreparation.hpp"
#include "Cauchy/Multigrid/PolynomialMultigrid.hpp"
#include "Cauchy/Implicit/NonlinearSolve.hpp"
#include <atomic>
#include <chrono>
#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Core/HistoryBatch.hpp"
#include "Cauchy/IO/OutputStaging.hpp"
#include "Geom/Setup/PreparationBatch.hpp"
#include "Geom/TreeOverset/MaterialWallDistance.hpp"
#include "../CFV/ReconstructionFixture.hpp"
#include "../CFV/CartesianFVFixture.hpp"
#include "Cauchy/Implicit/RankLinearSystem.hpp"
#include "Cauchy/Interface/InterfaceCoupling.hpp"
#include "CartesianFixture.hpp"
#include "RotatingVortexFixture.hpp"
#include <cstdlib>
#include <filesystem>
#include <unistd.h>
#include <iostream>
#include <type_traits>
#ifdef DNDS_COMMUNICATION_AUDIT
#    include <thread>
#endif

namespace C = DNDS::Cauchy;
namespace R = DNDS::Runtime;
using I = DNDS::index;
static DNDS::MPIInfo mpi;
static_assert(!std::is_copy_constructible_v<C::RankExecution> && !std::is_copy_assignable_v<C::RankExecution>);
static_assert(!std::is_move_constructible_v<C::RankExecution> && !std::is_move_assignable_v<C::RankExecution>);
static_assert(!std::is_copy_constructible_v<R::EagerEngine> && !std::is_copy_assignable_v<R::EagerEngine>);

namespace
{
#ifdef DNDS_COMMUNICATION_AUDIT
    namespace Audit = DNDS::Diagnostics::CommunicationAudit;
    std::atomic<unsigned> localReductions{0}, controllerReductions{0};
    void ObserveReduction() noexcept
    {
        const auto origin = Audit::Current();
        if (origin.owner == Audit::Owner::Local)
            ++localReductions;
        else if (origin.owner == Audit::Owner::Controller)
            ++controllerReductions;
    }
#endif
    std::atomic<bool> countingNorms{false};
    std::atomic<int> blockingNormVotes{0}, postedNormVotes{0};
    MPI_Comm scaleControl = MPI_COMM_NULL;
    int scaleRounds = 0, scaleRoutes = 0, scaleGroupVotes = 0;
    // The shared control communicator can also serialize two otherwise
    // independent families. Count the simultaneous peer-count submissions
    // at their join and the condition-number maximum over all VR slots.
    struct MixedPreparationProbe
    {
        int slots = 0, pending = 0, widest = 0, inverseMaxima = 0;
        void Reduction(MPI_Comm comm, MPI_Datatype type, MPI_Op op, int count)
        {
            if (slots && comm == scaleControl && count == slots && type == MPI_DOUBLE && op == MPI_MAX)
                ++inverseMaxima;
        }
    } mixedPreparation;
    struct WallRounds
    {
        MPI_Comm control = MPI_COMM_NULL;
        int counts = 0, patches = 0, joins = 0, blocking = 0;
        bool pending = false;
        bool Member(MPI_Comm comm) const { return control != MPI_COMM_NULL && comm != control; }
    } wallRounds;
    std::atomic<bool> countingRefresh{false};
    std::atomic<int> refreshBroadcasts{0};
    std::atomic<bool> countingPlacement{false};
    std::atomic<int> parentSplits{0}, groupCreates{0};
}

extern "C" int MPI_Bcast(void *buffer, int count, MPI_Datatype type, int root, MPI_Comm comm)
{
    if (countingRefresh)
        ++refreshBroadcasts;
    if (wallRounds.Member(comm))
        ++wallRounds.blocking;
    return PMPI_Bcast(buffer, count, type, root, comm);
}

extern "C" int MPI_Comm_split(MPI_Comm comm, int color, int key, MPI_Comm *result)
{
    if (countingPlacement)
        ++parentSplits;
    return PMPI_Comm_split(comm, color, key, result);
}

extern "C" int MPI_Comm_create_group(MPI_Comm comm, MPI_Group group, int tag, MPI_Comm *result)
{
    if (countingPlacement)
        ++groupCreates;
    return PMPI_Comm_create_group(comm, group, tag, result);
}

extern "C" int MPI_Allreduce(const void *in, void *out, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm)
{
#ifdef DNDS_COMMUNICATION_AUDIT
    ObserveReduction();
#endif
    if (wallRounds.Member(comm))
        ++wallRounds.blocking;
    if (countingNorms)
        ++blockingNormVotes;
    if (scaleControl != MPI_COMM_NULL && comm != scaleControl)
        ++scaleGroupVotes;
    mixedPreparation.Reduction(comm, type, op, count);
    return PMPI_Allreduce(in, out, count, type, op, comm);
}

extern "C" int MPI_Iallreduce(const void *in, void *out, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm, MPI_Request *request)
{
#ifdef DNDS_COMMUNICATION_AUDIT
    ObserveReduction();
#endif
    if (countingNorms)
        ++postedNormVotes;
    if (comm == scaleControl && count == 1 && type == MPI_INT && op == MPI_MIN && in == MPI_IN_PLACE)
        ++scaleRounds;
    mixedPreparation.Reduction(comm, type, op, count);
    return PMPI_Iallreduce(in, out, count, type, op, comm, request);
}

extern "C" int MPI_Ialltoall(const void *in, int n, MPI_Datatype type, void *out, int m, MPI_Datatype result,
                             MPI_Comm comm, MPI_Request *request)
{
    if (scaleControl != MPI_COMM_NULL && comm != scaleControl && n == 1 && m == 1 && type == MPI_INT && result == MPI_INT)
    {
        ++scaleRoutes;
        if (mixedPreparation.slots)
            ++mixedPreparation.pending;
    }
    return PMPI_Ialltoall(in, n, type, out, m, result, comm, request);
}

extern "C" int MPI_Allgatherv(const void *in, int n, MPI_Datatype send, void *out, const int counts[],
                              const int offsets[], MPI_Datatype receive, MPI_Comm comm)
{
    if (wallRounds.Member(comm))
        ++wallRounds.blocking;
    return PMPI_Allgatherv(in, n, send, out, counts, offsets, receive, comm);
}

extern "C" int MPI_Iallgather(const void *in, int n, MPI_Datatype send, void *out, int m, MPI_Datatype receive,
                              MPI_Comm comm, MPI_Request *request)
{
    if (wallRounds.Member(comm))
    {
        ++wallRounds.counts;
        wallRounds.pending = true;
    }
    return PMPI_Iallgather(in, n, send, out, m, receive, comm, request);
}

extern "C" int MPI_Iallgatherv(const void *in, int n, MPI_Datatype send, void *out, const int counts[],
                               const int offsets[], MPI_Datatype receive, MPI_Comm comm, MPI_Request *request)
{
    if (wallRounds.Member(comm))
    {
        ++wallRounds.patches;
        wallRounds.pending = true;
    }
    return PMPI_Iallgatherv(in, n, send, out, counts, offsets, receive, comm, request);
}

extern "C" int MPI_Waitall(int count, MPI_Request requests[], MPI_Status statuses[])
{
    if (mixedPreparation.pending)
    {
        mixedPreparation.widest = std::max(mixedPreparation.widest, std::min(count, mixedPreparation.pending));
        mixedPreparation.pending = 0;
    }
    if (wallRounds.pending)
    {
        ++wallRounds.joins;
        wallRounds.pending = false;
    }
    return PMPI_Waitall(count, requests, statuses);
}

TEST_CASE("Fresh unstructured RANS walls gather by phase and publish all halos together")
{
    // Reversed overlap, singleton, previously built wall and control-only
    // ranks exercise admission, payload ordering and empty selections.
    std::vector<C::DomainRankGroup> groups{{"lower", {0}}, {"slip", {0}}, {"empty", {0}}, {"reuse", {0}}};
    if (mpi.size > 1)
    {
        groups[0].ranks.push_back(1);
        groups[1].ranks.insert(groups[1].ranks.begin(), 1);
        groups[3].ranks = {1};
    }
    C::DomainPlacement placement(mpi.comm, groups);
    const DNDS::MPIInfo control(placement.Control());
    std::vector<C::DomainSettings> settings(groups.size());
    std::vector<std::shared_ptr<DNDS::Geom::UnstructuredMesh>> meshes(groups.size());
    std::vector<std::optional<C::DomainWallInput>> inputs(groups.size());
    std::vector<R::VersionStamp> stamps(groups.size());
    for (auto slot : placement.LocalDomains())
    {
        auto &mesh = meshes[slot];
        mesh = CFVTest::CartesianHexes(DNDS::MPIInfo(placement.Context(slot)->Communicator()), 2, true);
        auto &options = settings[slot];
        options.boundaries.clear();
        if (slot == 1 || slot == 3)
            mesh->BuildNodeWallDist([](auto)
                                    { return false; });
        if (slot == 1)
        {
            options.mesh.includeSlipWallDistance = true;
            options.boundaries["8"].kind = "slipWall";
            options.mesh.wallSearch.backend = "legacyReplicated";
            options.mesh.wallDistExecution = 1;
        }
        else if (slot != 2)
            options.boundaries["8"].kind = "noSlipWall";
        stamps[slot] = mesh->versions.Stamp();
        inputs[slot].emplace(C::DomainWallInput{*mesh, options, {}});
    }
    // A member with a live borrow rejects the entire set, including meshes
    // that have already staged their wall selections. A retry must be safe.
    {
        std::optional<DNDS::Geom::MeshReadAccess> read;
        if (mpi.rank == 0)
            read.emplace(meshes[1]->AcquireRead());
        CHECK_THROWS(C::EnsureDomainWallDistances(control, inputs, placement.ControlContext()));
        for (auto slot : placement.LocalDomains())
            CHECK(stamps[slot].Valid());
    }

    wallRounds = {placement.Control()};
    C::EnsureDomainWallDistances(control, inputs, placement.ControlContext());
    wallRounds.control = MPI_COMM_NULL;
    CHECK(wallRounds.blocking == 0);
    CHECK(wallRounds.counts == (mpi.rank == 0 ? 3 : mpi.rank == 1 ? 2
                                                                  : 0));
    CHECK(wallRounds.patches == (mpi.rank < 2 ? 4 : 0));
    CHECK(wallRounds.joins == (mpi.rank < 2 ? 2 : 0));
    CHECK_FALSE(wallRounds.pending);

    const auto verify = [&]
    {
        for (auto slot : placement.LocalDomains())
        {
            const auto &mesh = *meshes[slot];
            REQUIRE(mesh.HasNodeWallDist());
            CHECK(stamps[slot].Valid() == (slot == 3));
            for (I i = 0; i < mesh.NumNodeProc(); ++i)
                if (slot < 2)
                {
                    const DNDS::Geom::tPoint expected{0, mesh.Coord(i)[1], 0};
                    CHECK(mesh.NodeWallDist(i).isApprox(expected, 1e-12));
                }
                else
                    CHECK(mesh.NodeWallDist(i).norm() == std::pow(DNDS::veryLargeReal, .25));
        }
    };
    verify();
    // Force both nonempty slots through the shared point-query backend.
    for (auto slot : placement.LocalDomains())
        if (slot < 2)
        {
            settings[slot].mesh.wallSearch.backend = "pointQuery";
            settings[slot].mesh.includeSlipWallDistance = true;
        }
    C::EnsureDomainWallDistances(control, inputs, placement.ControlContext());
    verify();
    for (auto slot : placement.LocalDomains())
        if (slot < 2)
        {
            auto &search = settings[slot].mesh.wallSearch;
            search.backend = "distributedBVH";
            search.prefixDepth = 0;
            search.replyBytes = slot == 0 ? 208 : 832;
            search.requestBytes = 8;
        }
    wallRounds = {placement.Control()};
    C::EnsureDomainWallDistances(control, inputs, placement.ControlContext());
    wallRounds.control = MPI_COMM_NULL;
    CHECK(wallRounds.blocking == 0);
    CHECK(wallRounds.counts == (mpi.rank < 2 ? 2 : 0));
    CHECK(wallRounds.patches == (mpi.rank < 2 ? 2 : 0));
    CHECK(wallRounds.joins == (mpi.rank < 2 ? 2 : 0));
    CHECK_FALSE(wallRounds.pending);
    verify();

    // The first fitted mesh has two different represented walls. The
    // second has two zone lists but just one represented wall. Each
    // physical selection should contribute exactly one directory.
    namespace O = DNDS::Geom::TreeOverset;
    std::vector<std::optional<O::MaterialWallInput>> material(groups.size());
    for (auto slot : placement.LocalDomains())
        if (slot < 2)
        {
            O::WallDistanceInput request;
            request.domain = groups[slot].name;
            request.competition = {8, slot == 0 ? 7 : 99};
            request.noSlip = {8};
            request.search = settings[slot].mesh.wallSearch;
            material[slot].emplace(O::MaterialWallInput{*meshes[slot], std::move(request), true});
        }
    wallRounds = {placement.Control()};
    const auto fitted = O::MaterialWallDistance::PrepareBatch(placement.ControlContext(), 3, std::move(material));
    wallRounds.control = MPI_COMM_NULL;
    CHECK(wallRounds.blocking == 0);
    CHECK(wallRounds.counts == (mpi.rank < 2 ? 3 : 0));
    CHECK(wallRounds.patches == (mpi.rank < 2 ? 3 : 0));
    CHECK(wallRounds.joins == (mpi.rank < 2 ? 2 : 0));
    CHECK_FALSE(wallRounds.pending);
    for (auto slot : placement.LocalDomains())
        if (slot < 2)
        {
            const auto &mesh = *meshes[slot];
            REQUIRE(fitted[slot]);
            const auto distances = fitted[slot]->nodal.Read();
            const auto owned = fitted[slot]->numerical.Read(), ghost = fitted[slot]->numericalGhost.Read();
            for (I i = 0; i < mesh.NumNodeProc(); ++i)
            {
                const auto point = mesh.Coord(i);
                if (i < mesh.NumNode())
                {
                    const auto nearest = std::min(point.minCoeff(), 1 - point.maxCoeff());
                    CHECK(distances.View()(i, 0) == (slot == 0 ? nearest : point[1]));
                    CHECK(distances.View()(i, 2) == point[1]);
                }
                for (I d = 0; d < 3; ++d)
                    CHECK((i < mesh.NumNode() ? owned.View()(i, d) : ghost.View()(i - mesh.NumNode(), d)) ==
                          mesh.NodeWallDist(i)[d]);
            }
        }
}

TEST_CASE("Unstructured FV metrics bind every halo once and smooth by common dependency rounds")
{
    using Preparation = C::FiniteVolumePreparation;
    std::vector<C::DomainRankGroup> groups{{"short", {0}}, {"disabled", {0}}, {"long", {0}}, {"single", {0}}};
    if (mpi.size > 1)
    {
        groups[0].ranks.push_back(1);
        groups[1].ranks = {1};
        groups[2].ranks.insert(groups[2].ranks.begin(), 1);
    }
    const std::array<int, 4> passes{1, 0, 4, 2};
    C::DomainPlacement placement(mpi.comm, groups);
    C::RankExecution rank(R::Device::Host(), 0, true);
    C::DomainSettings settings;
    settings.numerics.limiter = "none";
    const auto equation = C::EquationSystem::Resolve(settings.equation);
    std::vector<std::optional<Preparation::Input>> inputs(groups.size());
    std::vector<std::optional<C::FiniteVolume>> reference(groups.size());
    for (auto i : placement.LocalDomains())
    {
        const DNDS::MPIInfo group(placement.Context(i)->Communicator());
        auto mesh = CauchyTest::PeriodicQuads(group, 3, 1, 1. / 6);
        settings.implicit.nIterCellSmoothScale = passes[i];
        // Both checked and local policies must avoid subgroup votes.
        // Include one variational slot in the common setup round.
        settings.implicit.collectiveChecks = i != 2;
        settings.numerics.reconstruction = i == 2 ? "variational" : "constant";
        reference[i].emplace(mesh, settings, equation);
        inputs[i].emplace(Preparation::Input{C::PreparedDomainGeometry(mesh), settings, equation, {}, {}});
    }
    // A rejected membership must still complete all later overlapping
    // preparations. Retry below with a consistent pass count.
    if (mpi.size > 1)
    {
        auto invalid = inputs;
        if (mpi.rank == 1)
            ++invalid[0]->settings.implicit.nIterCellSmoothScale;
        CHECK_THROWS(Preparation::Build(*placement.ControlContext(), rank, std::move(invalid)));
    }
    scaleRounds = scaleRoutes = scaleGroupVotes = 0;
    scaleControl = placement.Control();
    auto plans = Preparation::Build(*placement.ControlContext(), rank, std::move(inputs));
    scaleControl = MPI_COMM_NULL;
    CHECK(scaleRounds == 4);
    CHECK(scaleGroupVotes == 0);
    CHECK(scaleRoutes == int(placement.LocalDomains().size()));
    REQUIRE(plans.size() == reference.size());
    for (size_t i = 0; i < plans.size(); ++i)
    {
        REQUIRE(bool(plans[i]) == bool(reference[i]));
        if (!plans[i])
            continue;
        const auto &actual = plans[i]->Metrics();
        const auto &expected = reference[i]->Metrics();
        CHECK(actual.Communication()->ChecksCollectivePreflight() == (i != 2));
        if (const auto source = actual.MeshOwner()->PreparationCommunication())
            CHECK(source->SharesResource(*actual.Communication()));
        CHECK(actual.CellSmoothScaleIterations() == passes[i]);
        CHECK(actual.HaloRoute().SendRows() == expected.HaloRoute().SendRows());
        CHECK(actual.HaloRoute().ReceiveRows() == expected.HaloRoute().ReceiveRows());
        REQUIRE(actual.CellSmoothScaleFactors().RowCount() == (passes[i] ? actual.NumCell() : 0));
        const auto a = actual.CellSmoothScaleFactors().Read();
        const auto b = expected.CellSmoothScaleFactors().Read();
        for (I cell = 0; cell < a.View().RowCount(); ++cell)
            CHECK(a.View()(cell, 0) == b.View()(cell, 0));
    }
}

TEST_CASE("Mixed FV admission shares Cartesian metric and operator rounds on overlapping rank groups")
{
    using Preparation = C::FiniteVolumePreparation;
    namespace T = CartesianFVTest;
    // Disjoint direct P1 and FG members share a third, reversed VR
    // group. Extra control ranks have no input at all.
    std::vector<C::DomainRankGroup> groups{{"fg", {0}}, {"p1", {0}}, {"vr", {0}}};
    if (mpi.size > 1)
    {
        groups[1].ranks = {1};
        groups[2].ranks = {1, 0};
    }
    C::DomainPlacement placement(mpi.comm, groups);
    C::RankExecution rank(R::Device::Host(), 0, true);
    const auto equation = C::EquationSystem::Resolve(C::DomainSettings{}.equation);
    std::vector<std::optional<Preparation::Input>> inputs(groups.size());
    std::vector<std::optional<C::FiniteVolume>> reference(groups.size());
    for (auto i : placement.LocalDomains())
    {
        const DNDS::MPIInfo group(placement.Context(i)->Communicator());
        C::DomainSettings settings;
        settings.mesh.dimension = 2;
        settings.numerics.reconstruction = i == 1 ? "gradient" : "variational";
        settings.numerics.gradient = i == 1 ? "greenGauss" : "leastSquares";
        settings.numerics.cfv.intOrder = 3;
        settings.numerics.cfv.maxOrder = 2;
        settings.implicit.nIterCellSmoothScale = 1;
        settings.implicit.collectiveChecks = i != 1;
        auto geometry = [&]() -> C::PreparedDomainGeometry
        {
            if (i == 0)
                return C::PreparedDomainGeometry(CauchyTest::PeriodicQuads(group, 3));
            for (int zone = 7; zone < 11; ++zone)
                settings.boundaries[std::to_string(zone)].kind = "extrapolate";
            const auto space = T::Space<2>(T::D::SfcOrdering::Morton, true, false, 0, group.comm);
            // Drop the first fine cell by global ID to exercise both
            // compact row numbering and the filtered numerical halo.
            std::vector<uint8_t> active(size_t(space.Cells().NumOwned()), 1);
            for (I cell = 0; cell < I(active.size()); ++cell)
                if (space.Cells().LocalToGlobal(cell) == 0)
                    active[size_t(cell)] = 0;
            C::PreparedDomainGeometry source(space, T::C::CartesianSolidMask<2>::PrepareImmersed(space, active, 0, 7));
            return i == 1 ? source.PrepareNumericalSpace() : source;
        }();
        reference[i].emplace(geometry, settings, equation);
        inputs[i].emplace(Preparation::Input{std::move(geometry), settings, equation, {}, {}});
    }
    if (mpi.size > 1)
    {
        auto invalid = inputs;
        if (mpi.rank == 0)
            invalid[2]->settings.numerics.leastSquares.distancePower = -1;
        CHECK_THROWS(Preparation::Build(*placement.ControlContext(), rank, std::move(invalid)));
    }
    {
        // A supplied metric must never route a slot onto another mesh.
        auto invalid = inputs;
        if (mpi.rank == 0)
            invalid[0]->preparedMetrics = reference[2]->Metrics();
        CHECK_THROWS(Preparation::Build(*placement.ControlContext(), rank, std::move(invalid)));
    }
    scaleGroupVotes = 0;
    scaleControl = placement.Control();
    mixedPreparation = {int(groups.size())};
    auto plans = Preparation::Build(*placement.ControlContext(), rank, std::move(inputs));
    scaleControl = MPI_COMM_NULL;
    mixedPreparation.slots = 0;
    CHECK(scaleGroupVotes == 0);
    CHECK(mixedPreparation.pending == 0);
    CHECK(mixedPreparation.widest == int(placement.LocalDomains().size()));
    CHECK(mixedPreparation.inverseMaxima == 1);
    REQUIRE(plans.size() == reference.size());
    for (size_t i = 0; i < plans.size(); ++i)
    {
        REQUIRE(bool(plans[i]) == bool(reference[i]));
        if (!plans[i])
            continue;
        const auto &actual = plans[i]->Metrics();
        const auto &expected = reference[i]->Metrics();
        CHECK(actual.IsCartesian() == (i != 0));
        CHECK(actual.Communication()->ChecksCollectivePreflight() == (i != 1));
        CHECK(actual.HaloRoute().SendRows() == expected.HaloRoute().SendRows());
        CHECK(actual.HaloRoute().ReceiveRows() == expected.HaloRoute().ReceiveRows());
        REQUIRE(actual.NumCellProc() == expected.NumCellProc());
        if (i != 0)
        {
            CHECK_FALSE(actual.CartesianNumbering().IsIdentity());
            for (I row = 0; row < actual.NumCellProc(); ++row)
                CHECK(actual.CartesianNumbering().CellToLeaf(row) == expected.CartesianNumbering().CellToLeaf(row));
        }
        const auto vr = plans[i]->PolynomialReconstruction();
        REQUIRE(bool(vr) == (i != 1));
        if (vr)
        {
            const auto a = vr->GetInverseDiagnostics();
            const auto b = reference[i]->PolynomialReconstruction()->GetInverseDiagnostics();
            CHECK(a.cells == 9);
            CHECK(a.rankCounts == b.rankCounts);
            CHECK(a.maxCondition == b.maxCondition);
            CHECK(a.maxConditionCell == b.maxConditionCell);
        }
    }
}

TEST_CASE("Polynomial hierarchy admission joins both DITR slots without blocking subgroup votes")
{
    using Preparation = C::NonlinearPreparation;
    std::vector<C::DomainRankGroup> groups{{"nested", {0}}, {"short", {0}}, {"none", {0}}};
    if (mpi.size > 1)
        groups[0].ranks = {1, 0};
    if (mpi.size > 2)
        groups[2].ranks = {2}; // An implicit member without a polynomial level.
    C::DomainPlacement placement(mpi.comm, groups);
    auto rank = std::make_shared<C::RankExecution>(R::Device::Host(), 0, true);
    std::vector<std::optional<C::FiniteVolume>> plans(groups.size());
    std::vector<std::optional<C::EquationDofs>> states(2 * groups.size());
    std::vector<std::optional<Preparation::Input>> inputs(states.size());
    const auto equation = C::EquationSystem::Resolve(C::DomainSettings{}.equation);
    for (auto i : placement.LocalDomains())
    {
        C::DomainSettings settings;
        settings.coordinatedLinear = true;
        settings.implicit.collectiveChecks = i != 1;
        settings.implicit.multigrid.levels = 2 - int(i);
        settings.implicit.multigrid.scratchPool = true;
        settings.numerics.reconstruction = "variational";
        settings.numerics.cfv.maxOrder = 3;
        settings.numerics.cfv.intOrder = 5;
        settings.numerics.reconstructionTolerance = 1e-12;
        const DNDS::MPIInfo group(placement.Context(i)->Communicator());
        auto &fv = plans[i].emplace(CauchyTest::PeriodicQuads(group, 4), settings, equation);
        C::DomainExecutionContext context(settings.execution, {}, rank);
        std::shared_ptr<C::FiniteVolume::Workspace> workspace;
        for (auto k : {2 * i, 2 * i + 1})
        {
            auto &state = states[k].emplace(C::EquationDofs::Coupled(equation.Schema(), fv.Metrics().BuildField(5)));
            fv.Initialize(state, {}, {1, .1, .2, 0, 1});
            if (!workspace)
                workspace = fv.BuildWorkspace(state);
            inputs[k].emplace(Preparation::Input{fv, state, fv.BuildReconstructionState(state), workspace, context, fv.Settings(), DNDS::Algebra::ComponentSelection(state.ComponentNumber(), state.Schema().ResolveComponents(settings.implicit.ResolveResidualComponents(false))), {}});
        }
    }
    auto fine = Preparation::Build(placement.ControlContext(), *rank, inputs);
    // A missing midpoint on one member must reject the entire candidate.
    // No other group enters an independent constructor while it rejects.
    auto saved = mpi.rank == 0 ? std::move(fine[1]) : nullptr;
    CHECK_THROWS(Preparation::BuildHierarchies(placement.ControlContext(), *rank, inputs, fine));
    if (saved)
        fine[1] = std::move(saved);
    scaleGroupVotes = 0;
    scaleControl = placement.Control();
    auto hierarchy = Preparation::BuildHierarchies(placement.ControlContext(), *rank, inputs, fine);
    scaleControl = MPI_COMM_NULL;
    CHECK(scaleGroupVotes == 0);
    REQUIRE(hierarchy.size() == states.size());
    for (size_t k = 0; k < hierarchy.size(); ++k)
    {
        const auto depth = inputs[k] ? inputs[k]->settings.implicit.multigrid.levels : 0;
        REQUIRE(bool(hierarchy[k]) == (depth != 0));
        if (hierarchy[k])
            CHECK(hierarchy[k]->CoarseLevelCount() == depth);
    }
}

TEST_CASE("Placement creates only member contexts and completes independent groups after a rejection")
{
    if (mpi.size < 2)
        return;
    MPI_Comm reversed = MPI_COMM_NULL;
    MPI_Comm_split(mpi.comm, 0, mpi.size - 1 - mpi.rank, &reversed);
    {
        const DNDS::MPIInfo parent(reversed);
        const std::vector<C::DomainRankGroup> groups{{"first", {0}}, {"second", {1}}, {"shared", {1, 0}}};
        parentSplits = groupCreates = 0;
        countingPlacement = true;
        C::DomainPlacement placement(reversed, groups);
        countingPlacement = false;
        CHECK(parentSplits == 0);
        CHECK(groupCreates == (parent.rank < 2 ? 2 : 0));
        CHECK(placement.Rank() == parent.rank);
        const auto slots = placement.LocalDomains();
        for (I i = 0; i < placement.DomainNumber(); ++i)
        {
            const int expected = C::RankInGroup(groups[i], parent.rank);
            CHECK(placement.DomainRank(i) == expected);
            if (expected < 0)
                CHECK_THROWS(placement.Context(i));
            else
            {
                const DNDS::MPIInfo group(placement.Context(i)->Communicator());
                CHECK(group.rank == expected);
                CHECK(group.size == int(groups[i].ranks.size()));
            }
        }
        // A rejected singleton must still join the subsequent shared
        // provider. Control-only ranks see the failure at the common vote.
        std::vector<I> visited;
        const auto run = [&](bool reject)
        {
            DNDS::Geom::Setup::PrepareGroups(placement.ControlContext(), slots, [&](I i)
                                             {
                visited.push_back(i);
                DNDS_check_throw_info(!reject || i != 0, "singleton rejected");
                int count = 1;
                MPI_Allreduce(MPI_IN_PLACE, &count, 1, MPI_INT, MPI_SUM, placement.Context(i)->Communicator());
                CHECK(count == int(groups[i].ranks.size())); }, "another group rejected its setup");
        };
        CHECK_THROWS(run(true));
        CHECK(visited == slots);
        visited.clear();
        run(false);
        CHECK(visited == slots);
    }
    MPI_Comm_free(&reversed);
}

TEST_CASE("Shared unstructured ingress recovers from a disagreement and finishes each phase across memberships")
{
    namespace D = DNDS::Diagnostics;
    const auto root = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path().parent_path();
    const auto file = (root / "data/mesh/Uniform_3x3_wall.cgns").string();
    std::vector<C::DomainRankGroup> groups{{"first", {0}}, {"second", {mpi.size > 1 ? 1 : 0}}, {"shared", {0}}};
    if (mpi.size > 1)
        groups[2].ranks.insert(groups[2].ranks.begin(), 1);
    C::DomainPlacement placement(mpi.comm, groups);
    std::vector<C::DomainConfig> domains(groups.size());
    std::vector<C::DomainSetupTimings> timing(groups.size());
    std::vector<std::optional<C::DomainMeshInput>> inputs(groups.size());
    std::vector<std::pair<I, std::string>> starts;
    const auto slots = placement.LocalDomains();
    for (auto id : slots)
    {
        auto &d = domains[id];
        d.placement = groups[id];
        d.settings.mesh.file = file;
        d.settings.mesh.boundaryIds = {{"WALL", 7}};
        d.settings.mesh.scale = 2;
        d.settings.mesh.rotationZDegrees = 90;
        d.settings.implicit.collectiveChecks = id != 1;
        D::SetupProgress progress([&, id](const D::SetupProgressEvent &event)
                                  {
            if(event.state==D::SetupProgressState::Starting && (event.phase=="mesh/reorder" ||
                event.phase=="mesh/topology" || event.phase=="mesh/ghost"))
                starts.emplace_back(id,event.phase); });
        inputs[id].emplace(C::DomainMeshInput{d, placement.Context(id), timing[id], progress, id == 2});
    }
    if (mpi.size > 1)
    {
        if (mpi.rank == 0)
            domains[2].settings.mesh.scale = 3;
        CHECK_THROWS(C::ReadDomainMeshes(placement.ControlContext(), inputs));
        CHECK(starts.empty());
        if (mpi.rank == 0)
            domains[2].settings.mesh.scale = 2;
    }
    auto results = C::ReadDomainMeshes(placement.ControlContext(), inputs);
    REQUIRE(results.size() == groups.size());
    for (size_t i = 0; i < groups.size(); ++i)
        CHECK(bool(results[i]) == bool(inputs[i]));
    std::vector<std::pair<I, std::string>> expected;
    for (const auto phase : {"mesh/reorder", "mesh/topology", "mesh/ghost"})
        for (auto id : slots)
            expected.emplace_back(id, phase);
    CHECK(starts == expected);
    if (slots.empty())
        return;
    const auto &fileMesh = results[mpi.rank];
    const auto &posed = results[2];
    REQUIRE(fileMesh);
    REQUIRE(posed);
    CHECK(fileMesh->Entities(DNDS::Geom::EntityKind::Cell).ChecksCollectivePreflight() == (mpi.rank == 0));
    CHECK(posed->Entities(DNDS::Geom::EntityKind::Cell).ChecksCollectivePreflight());
    std::map<I, DNDS::Geom::tPoint> coordinates;
    for (I i = 0; i < fileMesh->NumNode(); ++i)
        coordinates.emplace(fileMesh->OriginalEntityId(DNDS::Geom::EntityKind::Node, i), fileMesh->Coord(i));
    for (I i = 0; i < posed->NumNodeProc(); ++i)
    {
        const auto point = coordinates.at(posed->OriginalEntityId(DNDS::Geom::EntityKind::Node, i));
        const auto value = posed->Coord(i);
        CHECK(value[0] == doctest::Approx(-2 * point[1]).scale(1));
        CHECK(value[1] == doctest::Approx(2 * point[0]).scale(1));
    }
}

TEST_CASE("Complementary domain work precedes one packed nonlinear observation")
{
    if (mpi.size < 2)
        return;
    for (int count : {2, 3, 6})
    {
        CAPTURE(count);
        // In the middle case FGs have disjoint membership and the BG is
        // common. Ranks beyond 1 have no domain but still join the sum.
        auto groups = C::Json::array();
        for (int i = 0; i < count; ++i)
        {
            const auto ranks = count == 3 && i < 2 ? std::vector<int>{i} : std::vector<int>{0, 1};
            groups.push_back({{"name", "domain" + std::to_string(i)}, {"ranks", ranks}});
        }
        const auto config = C::SimulationConfig::ResolveCollective(
            {{"domains", groups}, {"time", {{"method", "ditr"}}}}, mpi.comm);
        C::DomainPlacement placement(mpi.comm, config.RankGroups());
        const auto local = placement.LocalDomains();
        C::RankExecution rank(R::Device::Host(), count == 6 ? 2 : 0, true);
        C::SpatialBatch batch(placement.ControlContext()->WithPreflight(false), rank, placement, config, std::vector<I>(count, 5));
        const auto schema = C::EquationSystem::Resolve(C::EquationSettings{}).Schema();
        C::NonlinearSolveSetup setup(C::ImplicitSettings{}, schema, mpi.rank, "ditrSequential2Stage",
                                     {2, C::NonlinearDetail::ResidualObservation::AfterUpdate, true});
        std::vector<C::NonlinearSession> sessions;
        std::vector<C::LocalNormSlots> held(count);
        C::NonlinearSolveGroup group;
        group.spatial.Emplace(batch);
        MPI_Request token = MPI_REQUEST_NULL;
        int payload = -1;
        if (mpi.rank == 0)
            MPI_Irecv(&payload, 1, MPI_INT, 1, 206, mpi.comm, &token);
        bool released = false;
        for (const auto id : local)
        {
            C::NonlinearProblem problem;
            problem.advanceStage = [](int, auto &, bool) {};
            problem.reconstruction = []
            { return std::make_pair(0, 0.); };
            problem.produceNorms = [&, id](C::LocalNormSlots &slots)
            {
                // This test-only rendezvous is independent of the numerical
                // communicator. A blocking sum of A before B times out.
                if (id == 0 && mpi.rank == 0)
                {
                    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(4);
                    int ready = 0;
                    while (!ready && std::chrono::steady_clock::now() < end)
                        MPI_Test(&token, &ready, MPI_STATUS_IGNORE);
                    released = ready && payload == count;
                }
                for (int stage = 0; stage < 4; ++stage)
                {
                    slots[stage] = std::make_shared<C::LocalNorm>(6, R::Device::Host());
                    const auto rows = count == 3 && id < 2 ? 1 : mpi.rank == (id % 2) ? 8
                                                             : count == 2             ? 0
                                                                                      : 1;
                    auto write = slots[stage]->Local().Write();
                    for (int j = 0; j < 6; ++j)
                        write.View()(0, j) = rows * (100 * id + 10 * stage + j + 1);
                }
                held[id] = slots;
                if (id == 1 && mpi.rank == 1)
                {
                    payload = count;
                    MPI_Isend(&payload, 1, MPI_INT, 0, 206, mpi.comm, &token);
                }
            };
            problem.measure = [&, id](auto &result)
            {
                for (int stage = 0; stage < 4; ++stage)
                {
                    const auto sum = held[id][stage]->Read();
                    const int rows = count == 3 && id < 2 ? 1 : count == 2 ? 8
                                                                           : 9;
                    for (int j = 0; j < 6; ++j)
                        CHECK(sum.at(j) == rows * (100 * id + 10 * stage + j + 1));
                    if (!stage)
                        std::copy_n(sum.begin(), result.size(), result.begin());
                }
            };
            sessions.push_back(C::NonlinearSession::Prepare(setup, 0, std::move(problem)));
        }
        for (auto &session : sessions)
            group.domains.emplace_back(session);
        // This fixture only supplies observations. A native solve cannot
        // enter a per-session correction, even from a custom DITR policy.
        group.policy = setup.policy;
        group.communication = placement.ControlContext();
        CHECK_THROWS_WITH_AS(C::SolveNonlinearGroup(group), doctest::Contains("correction providers"), std::exception);
        CHECK_THROWS_WITH_AS(group.Correct(), doctest::Contains("correction providers"), std::exception);
        CHECK_THROWS_WITH_AS(group.AdvanceCoupledStage(0), doctest::Contains("correction providers"), std::exception);
        for (auto &session : sessions)
        {
            session.BeginIteration();
            session.AdvanceStage(0);
            session.AdvanceStage(1);
        }
        blockingNormVotes = postedNormVotes = 0;
        countingNorms = true;
        group.ObserveAll();
        countingNorms = false;
        MPI_Wait(&token, MPI_STATUS_IGNORE);
        CHECK((mpi.rank != 0 || released));
        CHECK(blockingNormVotes.load() == 0);
        CHECK(postedNormVotes.load() == 1);
    }
}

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
TEST_CASE("Restored DITR midpoints require no per-domain solver broadcasts")
{
    auto groups = Domains(false);
    // Rank zero belongs to both slots. At np >= 4 the remaining ranks
    // outside the first two must still join midpoint setup on control.
    if (mpi.size >= 2)
        groups[0]["ranks"] = {1, 0};
    groups[1]["ranks"] = {0};
    const auto factory = [](I, const auto &, const auto &group)
    { return CauchyTest::PeriodicQuads(group, 4, 10); };
    std::optional<int> ioBroadcasts;
    for (const std::string method : {"bdf1", "ditr"})
    {
        CAPTURE(method);
        C::Json input{
            {"domains", groups},
            {"time", {{"method", method}}},
            {"defaults",
             {{"initialPrimitive", {1, .1, .2, .03, 1}},
              {"initialProfile", {{"kind", "isentropicVortex"}, {"strength", .2}, {"period", 10}}},
              {"implicit", {{"iterations", 3}, {"rejectUnconvergedStages", false}}},
              {"numerics", {{"reconstruction", "constant"}, {"flux", "rusanov"}}}}}};
        C::Simulation run(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, factory);
        const auto path = CheckpointPath("midpoint-" + method);
        REQUIRE(run.Advance(.001).accepted);
        run.WriteCheckpoint(path, false);
        REQUIRE(run.Advance(.001).accepted);
        const auto next = TorusValues(run);

        // Both archives have the same fields and no history. HDF5 and
        // schema agreement are shared costs. Standalone solver setup here
        // would add equation and controls broadcasts for each midpoint.
        refreshBroadcasts = 0;
        countingRefresh = true;
        run.ReadCheckpoint(path);
        countingRefresh = false;
        if (!ioBroadcasts)
            ioBroadcasts = refreshBroadcasts.load();
        CHECK(refreshBroadcasts.load() == *ioBroadcasts);
        REQUIRE(run.Advance(.001).accepted);
        CHECK(TorusValues(run) == next);
        RemoveCheckpoint(path);
    }
}

TEST_CASE("DITR checkpoint donors admit all children and retry a rejected dislocated publication")
{
    auto groups = Domains(true);
    // Include both a distributed halo and an idle control rank at np >= 4.
    if (mpi.size >= 4)
    {
        groups[0]["ranks"] = {2, 0};
        groups[1]["ranks"] = {1};
    }
    C::Json input{
        {"domains", groups},
        {"time", {{"method", "ditr"}}},
        {"defaults",
         {{"initialPrimitive", {1, .1, .2, .03, 1}},
          {"initialProfile", {{"kind", "isentropicVortex"}, {"strength", .2}, {"period", 10}}},
          {"boundaries", {{"101", {{"kind", "interface"}}}}},
          {"implicit", {{"iterations", 3}, {"rejectUnconvergedStages", false}}},
          {"numerics", {{"reconstruction", "variational"}, {"flux", "rusanov"}, {"limiter", "none"}, {"positivity", false}, {"reconstructionIterations", 3}, {"cfv", {{"maxOrder", 2}, {"intOrder", 3}}}}}}},
        {"interfaces", C::Json::array({{{"donor", "outer"}, {"receiver", "disk"}, {"donorZone", 101}, {"receiverZone", 101}, {"maxGap", .03}, {"refreshCadence", "nonlinearIteration"}},
                                       {{"donor", "disk"}, {"receiver", "outer"}, {"donorZone", 101}, {"receiverZone", 101}, {"maxGap", .03}, {"refreshCadence", "nonlinearIteration"}}})}};
    const auto factory = [](I id, const auto &, const auto &comm)
    { return CauchyTest::VortexPatch(comm, id == 1, 8, 20); };
    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    const auto path = CheckpointPath("ditr-retry-");
    C::Simulation reference(config, mpi.comm, factory);
    REQUIRE(reference.Advance(1e-4).accepted);
    reference.WriteCheckpoint(path, true);
    C::Simulation retry(config, mpi.comm, factory);
    const auto members = retry.Placement().LocalDomains();
    std::array<uint64_t, 2> versions{};
    for (auto id : members)
        versions[id] = retry.GetDomain(id).Dofs().CoupledField().Owned().Version();

    // Only disk ranks see the missing path. No other rank may start reading
    // a child while they leave the restore, including idle control ranks.
    std::filesystem::path child, saved;
    DNDS::MPI::LocalStage(mpi, [&]
                          {
        if (mpi.rank == 0)
        {
            child = std::filesystem::directory_iterator(path + ".parts")->path() / "domain1.h5";
            saved = child.string() + ".held";
            std::filesystem::rename(child, saved);
        } });
    CHECK_THROWS(retry.ReadCheckpoint(path));
    DNDS::MPI::LocalStage(mpi, [&]
                          { if (mpi.rank == 0) std::filesystem::copy_file(child.parent_path()/"domain0.h5",child); });
    // Path admission succeeds. Only disk members discover the wrong
    // domain in the readable child, after leaving collective HDF5.
    CHECK_THROWS(retry.ReadCheckpoint(path));
    DNDS::MPI::LocalStage(mpi, [&]
                          {
        if(mpi.rank==0)
        {
            std::filesystem::remove(child);
            std::filesystem::rename(saved,child);
        } });
    {
        // This rejection occurs after the predictor and reconstructed trace.
        std::optional<R::Array<double>::ReadLease> pin;
        if (mpi.rank == 0)
        {
            auto &outer = retry.GetDomain(0);
            pin.emplace(outer.Dofs().CoupledField().Owned().Read());
            // Externally admitted restore errors are local and recoverable.
            CHECK_THROWS(outer.Discretization().ReserveReconstructionRestore(nullptr, outer.Dofs(), {}, false));
        }
        CHECK_THROWS(retry.ReadCheckpoint(path));
    }
    CHECK(retry.Step() == 0);
    CHECK(retry.Time() == 0);
    for (auto id : members)
        CHECK(retry.GetDomain(id).Dofs().CoupledField().Owned().Version() == versions[id]);

    retry.ReadCheckpoint(path);
    CHECK(retry.Step() == reference.Step());
    CHECK(retry.Time() == reference.Time());
    for (auto id : members)
        CHECK(Values(retry.GetDomain(id)) == Values(reference.GetDomain(id)));
    // Compare with a restore without the failed attempts. Both reconstructions
    // must start from the archived warm state and the same accepted packets.
    reference.ReadCheckpoint(path);
    REQUIRE(reference.Advance(1e-4).accepted);
    REQUIRE(retry.Advance(1e-4).accepted);
    for (auto id : members)
        CHECK(Values(retry.GetDomain(id)) == Values(reference.GetDomain(id)));
    RemoveCheckpoint(path);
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
        for (const auto *coupling : {"auto", "rankLocal", "perDomain"})
        {
            CAPTURE(coupling);
            incompatible["linearCoupling"] = coupling;
            CHECK_THROWS_WITH_AS(resolve(incompatible), doctest::Contains("common implicit schedule"), std::exception);
        }
    }
}

TEST_CASE("Implicit domains require matching linear rounds and polynomial smoother schedules")
{
    // A member of just one group must still reject a mismatch with its peer.
    C::Json input{{"domains", Domains(true)}, {"time", {{"method", "bdf1"}}}, {"linearCoupling", "perDomain"}};
    auto &defaults = input["defaults"];
    defaults["numerics"] = {{"reconstruction", "variational"}, {"cfv", {{"maxOrder", 3}, {"intOrder", 5}}}};
    auto &implicit = defaults["implicit"];
    implicit = {{"diagonal", "block"}, {"jacobianAction", "assembled"}, {"linear", {{"method", "jacobi"}, {"stopping", "fixedCount"}, {"iterations", 2}}}};
    const auto reject = [&](const C::Json &patch)
    {
        INFO("implicit override " << patch.dump());
        auto mixed = input;
        mixed["domains"][1]["overrides"]["implicit"] = patch;
        CHECK_THROWS_WITH_AS(C::SimulationConfig::ResolveCollective(mixed, mpi.comm),
                             doctest::Contains("common implicit schedule"), std::exception);
    };
    REQUIRE_NOTHROW(C::SimulationConfig::ResolveCollective(input, mpi.comm));
    // A second ILU sweep needs a defect exchange while Jacobi can already post.
    reject({{"linear", {{"method", "ilu"}}}});
    reject({{"linear", {{"stopping", "residual"}}}});
    reject({{"linear", {{"jacobiLocalSweeps", 2}}}});
    input["time"] = {{"method", "ssprk3"}, {"steady", true}};
    reject({{"linear", {{"method", "ilu"}}}});
    input["time"]["steady"] = false;
    auto explicitStep = input;
    explicitStep["domains"][1]["overrides"]["implicit"]["linear"]["method"] = "ilu";
    CHECK_NOTHROW(C::SimulationConfig::ResolveCollective(explicitStep, mpi.comm));

    input["time"]["method"] = "ditr";
    implicit["linear"] = {{"method", "gmres"}, {"preconditioner", "sgs"}, {"stopping", "residual"}};
    REQUIRE_NOTHROW(C::SimulationConfig::ResolveCollective(input, mpi.comm));
    reject({{"linear", {{"preconditioner", "jacobi"}}}});
    reject({{"linear", {{"residualCheckInterval", 2}}}});
    reject({{"linear", {{"relativeTolerance", .025}}}});
    reject({{"linear", {{"absoluteTolerance", 1e-6}}}});
    reject({{"linear", {{"subspace", 4}}}});
    reject({{"sgs", {{"sweeps", 2}}}});
    reject({{"sgs", {{"exchangeBetweenSweeps", true}}}});
    implicit["linear"]["preconditioner"] = "ilu";
    reject({{"ilu", {{"preconditionerCorrections", 2}}}});

    input["time"]["method"] = "bdf1";
    implicit["linear"]["preconditioner"] = "sgs";
    implicit["multigrid"] = {{"levels", 2}, {"cycles", 3}, {"preSmooth", 1}, {"postSmooth", 1}, {"coarseSmooth", 2}};
    REQUIRE_NOTHROW(C::SimulationConfig::ResolveCollective(input, mpi.comm));
    reject({{"multigrid", {{"levels", 0}}}});
    reject({{"multigrid", {{"levels", 1}}}});
    reject({{"multigrid", {{"cycles", 2}}}});
    reject({{"multigrid", {{"reuseCoarseRate", false}}}});
    reject({{"iterations", 77}});
    reject({{"multigrid", {{"preSmooth", 2}}}});
    reject({{"multigrid", {{"postSmooth", 0}}}});
    reject({{"multigrid", {{"coarseSmooth", 1}}}});
    const auto rejectLevel = [&](const char *level, const C::Json &patch)
    {
        C::Json change;
        change["multigrid"]["coarseLevelSettings"][level] = patch;
        reject(change);
    };
    rejectLevel("1", {{"preSmooth", 2}});
    rejectLevel("1", {{"postSmooth", 0}});
    rejectLevel("2", {{"postSmooth", 1}});
    rejectLevel("1", {{"solver", {{"linear", {{"preconditioner", "jacobi"}}}}}});
    rejectLevel("2", {{"solver", {{"linear", {{"iterations", 3}}}}}});
    rejectLevel("2", {{"solver", {{"sgs", {{"exchangeBetweenSweeps", true}}}}}});

    // Explicit and inherited values that produce the same schedule agree.
    auto &peer = input["domains"][1]["overrides"];
    peer["execution"]["overlap"] = false;
    peer["implicit"]["multigrid"]["coarseLevelSettings"]["1"] =
        {{"preSmooth", 1}, {"postSmooth", 1}, {"solver", {{"linear", {{"preconditioner", "sgs"}}}}}};
    CHECK_NOTHROW(C::SimulationConfig::ResolveCollective(input, mpi.comm));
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

TEST_CASE("Execution lanes are shared within each simulation rank and isolated between simulations")
{
    {
        C::RankExecution owner(R::Device::Host(), 0, true);
        auto borrowed = owner.Compute().LockEngine();
        CHECK(borrowed.Owns(owner.Communication()));
        CHECK_FALSE(owner.Compute().SameLane(owner.Communication()));
    }
    C::Json input{{"domains", Domains(false)}, {"time", {{"method", "bdf1"}}}, {"defaults", {{"numerics", {{"reconstruction", "constant"}, {"flux", "rusanov"}}}, {"initialPrimitive", {1, .1, .2, .03, 1}}}}};
    input["domains"][0]["overrides"]["execution"]["hostThreads"] = 1;
    input["domains"][1]["overrides"]["execution"]["checkAccess"] = false;
    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    const auto factory = [](I, const auto &, const auto &domainMPI)
    { return CauchyTest::PeriodicQuads(domainMPI, 4, 10); };
    C::Simulation first(config, mpi.comm, factory);
    {
        C::Simulation second(config, mpi.comm, factory);
        CHECK(first.GetDomain(0).SharesExecutionWith(first.GetDomain(1)));
        CHECK(second.GetDomain(0).SharesExecutionWith(second.GetDomain(1)));
        CHECK_FALSE(first.GetDomain(0).SharesExecutionWith(second.GetDomain(0)));
        REQUIRE(second.Advance(.001).accepted);
        CHECK(first.Step() == 0);
    }
    REQUIRE(first.Advance(.001).accepted);
}

TEST_CASE("CFL and positivity use one placement schedule and preserve domain reports")
{
    if (mpi.size < 2)
        return;
    for (int pattern = 0; pattern < (mpi.size >= 4 ? 3 : 2); ++pattern)
    {
        std::optional<std::pair<int, int>> expected;
        for (int width : {2, 4, 6})
        {
            CAPTURE(pattern);
            CAPTURE(width);
            auto domains = Domains(pattern != 0);
            if (pattern == 2)
            {
                domains[0]["ranks"] = {0};
                domains[1]["ranks"] = {1};
            }
            const auto pair = domains;
            for (int i = 2; i < width; ++i)
            {
                auto entry = pair[i % 2];
                entry["name"] = "probe" + std::to_string(i);
                domains.push_back(entry);
            }
            if (pattern == 2)
                domains.push_back({{"name", "shared"}, {"ranks", {1, 0}}});
            const I count = I(domains.size());
            C::Json input{{"domains", domains}, {"time", {{"method", "ssprk3"}, {"dt", .5}, {"cfl", .2}, {"positivity", {{"enabled", true}}}}}, {"defaults", {{"numerics", {{"reconstruction", "constant"}, {"flux", "rusanov"}}}, {"initialPrimitive", {1, .1, .2, .03, 1}}}}};
            const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
            C::Simulation run(config, mpi.comm, [](I id, const auto &, const auto &group)
                              { return CauchyTest::PeriodicQuads(group, 4 + (id % 2) * 2, 10); });
            if (pattern == 2)
            {
                CHECK(run.Local(0) == (mpi.rank == 0));
                CHECK(run.Local(1) == (mpi.rank == 1));
                CHECK(run.Local(count - 1) == (mpi.rank < 2));
                if (mpi.rank >= 2)
                    CHECK(run.Placement().LocalDomains().empty());
            }
            std::vector<C::PhysicalStepLimit> limits;
            const auto &time = config.Time();
            const auto first = run.SelectPhysicalStep(time, limits);
            auto dt = time.dt;
            for (I id = 0; id < count; ++id)
                if (run.Local(id))
                    dt = std::min(dt, run.GetDomain(id).StableStep(time.cfl));
            MPI_Allreduce(MPI_IN_PLACE, &dt, 1, MPI_DOUBLE, MPI_MIN, mpi.comm);
            auto reference = dt;
            REQUIRE(limits.size() == size_t(count));
            for (I id = 0; id < count; ++id)
                if (run.Local(id))
                {
                    const auto individual = run.GetDomain(id).LimitPhysicalStep(dt);
                    CHECK(limits[id].minimumAlpha == individual.minimumAlpha);
                    CHECK(limits[id].limitedCells == individual.limitedCells);
                    CHECK(limits[id].growthLimited == individual.growthLimited);
                    CHECK(limits[id].dt == individual.dt);
                    reference = std::min(reference, individual.dt);
                }
            MPI_Allreduce(MPI_IN_PLACE, &reference, 1, MPI_DOUBLE, MPI_MIN, mpi.comm);
            CHECK(first == reference);
            // The first use can build bindings. Count only the prepared path.
            blockingNormVotes = postedNormVotes = 0;
            countingNorms = true;
            const auto next = run.SelectPhysicalStep(time, limits);
            countingNorms = false;
            CHECK(next == reference);
            const auto calls = std::make_pair(blockingNormVotes.load(), postedNormVotes.load());
            if (!expected)
                expected = calls;
            CHECK(calls.first == expected->first);
            CHECK(calls.second == expected->second);
        }
    }
}

TEST_CASE("Detached warm endpoint fits share admission and preserve the original polynomial")
{
    if (mpi.size < 2)
        return;
    std::optional<std::pair<int, int>> counts;
    for (int width : {2, 4})
    {
        auto domains = C::Json::array();
        for (int i = 0; i < width; ++i)
            domains.push_back({{"name", "fit" + std::to_string(i)},
                               {"ranks", i % 2 == 0 ? C::Json::array({1, 0}) : C::Json::array({1})}});
        C::Json input{
            {"domains", domains}, {"time", {{"method", "ssprk3"}}}, {"defaults", {{"mesh", {{"dimension", 3}}}, {"boundaries", {{"7", {{"kind", "extrapolate"}}}}}, {"initialPrimitive", {1., .2, .1, .05, 1.}}, {"implicit", {{"collectiveChecks", true}}}, {"numerics", {{"reconstruction", "variational"}, {"flux", "rusanov"}, {"limiter", "none"}, {"positivity", true}, {"cfv", {{"maxOrder", 2}, {"intOrder", 3}}}}}}}};
        const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
        C::Simulation run(config, mpi.comm, [](I, const auto &, const auto &group)
                          { return CFVTest::CartesianHexes(group, 3); });
        C::RankExecution rank(R::Device::Host(), 0, true);
        C::SpatialBatch batch(run.Placement().ControlContext(), rank, run.Placement(), config, std::vector<I>(width, 5));
        std::vector<std::shared_ptr<C::FiniteVolume::ReconstructionState>> records(width);
        std::vector<std::shared_ptr<C::FiniteVolume::Workspace>> work(width);
        std::vector<std::optional<C::EquationDofs>> scratch(width);
        std::vector<C::EndpointInput> requests;
        std::vector<uint64_t> epochs(width);
        for (auto i : run.Placement().LocalDomains())
        {
            auto &d = run.GetDomain(i);
            const auto &fv = d.Discretization();
            records[i] = fv.BuildReconstructionState(d.Dofs());
            work[i] = fv.BuildWorkspace(d.Dofs());
            scratch[i].emplace(d.Dofs().Clone());
            const auto &guess = fv.ReconstructionGuess(*records[i]);
            if (i % 2 == 0)
                fv.RestoreReconstructionGuess(*records[i], guess.Clone());
            epochs[i] = guess.CoupledField().Owned().Version();
            requests.push_back({{fv, d.Dofs(), *records[i], *work[i], 0}, *scratch[i], i % 2 != 0, size_t(i)});
        }
        auto invalid = requests;
        if (mpi.rank == 0)
            invalid.front().slot = width;
        CHECK_THROWS_AS(batch.ObserveBoundaries(invalid, true), std::exception);
        blockingNormVotes = postedNormVotes = 0;
        countingNorms = true;
        batch.ObserveBoundaries(requests, true);
        countingNorms = false;
        const auto calls = std::make_pair(blockingNormVotes.load(), postedNormVotes.load());
        if (!counts)
            counts = calls;
        CHECK(calls == *counts);
        for (const auto &r : requests)
        {
            const auto &in = r.input;
            CHECK(in.plan.ReconstructionGuess(in.reconstruction).CoupledField().Owned().Version() == epochs[r.slot]);
            if (r.finalized)
                CHECK_NOTHROW(in.plan.AcquireFinalizedReconstruction(in.reconstruction));
            else
                CHECK_THROWS_AS(in.plan.AcquireFinalizedReconstruction(in.reconstruction), std::exception);
        }
    }
}

TEST_CASE("Accepted history refreshes an entire stale slot and ignores logical nonmembers")
{
    if (mpi.size < 2)
        return;
    for (bool split : {false, true})
    {
        std::optional<std::pair<int, int>> counts, stepCounts, captureCounts;
        for (int width : {2, 4})
        {
            CAPTURE(split);
            CAPTURE(width);
            auto domains = Domains(false);
            if (split)
            {
                domains[0]["ranks"] = {1, 0};
                domains[1]["ranks"] = mpi.size > 2 ? C::Json::array({2}) : C::Json::array({1});
            }
            const auto pair = domains;
            for (int i = 2; i < width; ++i)
            {
                auto entry = pair[i % 2];
                entry["name"] = "copy" + std::to_string(i);
                domains.push_back(entry);
            }
            C::Json input{
                {"domains", domains}, {"time", {{"method", "ssprk3"}}}, {"defaults", {{"mesh", {{"dimension", 3}}}, {"boundaries", {{"7", {{"kind", "extrapolate"}}}}}, {"initialPrimitive", {1., .2, .1, .05, 1.}}, {"numerics", {{"reconstruction", "gradient"}, {"flux", "rusanov"}}}}}, {"output", {{"boundaryFacialFluxes", true}}}};
            input["output"]["statistics"] = {{"enabled", true}, {"method", "cumulative"}};
            const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
            C::Simulation run(config, mpi.comm, [](I, const auto &, const auto &group)
                              { return CFVTest::CartesianHexes(group, 3); });
            blockingNormVotes = postedNormVotes = 0;
            countingNorms = true;
            const auto result = run.Advance(.0001);
            countingNorms = false;
            REQUIRE(result.accepted);
            const auto stepCalls = std::make_pair(blockingNormVotes.load(), postedNormVotes.load());
            if (!stepCounts)
                stepCounts = stepCalls;
            CHECK(stepCalls == *stepCounts);
            const std::vector<std::vector<int>> zones(size_t(width), std::vector<int>{7});
            const auto before = C::HistoryBatch::Accepted(run, {}, zones, true, true);
            // No ranks except zero write. Only even-numbered groups refresh.
            if (mpi.rank == 0)
                for (int i = 0; i < width; i += 2)
                {
                    auto write = run.GetDomain(i).Dofs().CoupledField().Owned().Write();
                    for (I j = 0; j < write.View().RowCount(); ++j)
                        write.View()(j, 4) += .5;
                }
            blockingNormVotes = postedNormVotes = 0;
            countingNorms = true;
            C::AcceptedObservation observation;
            observation.visualization = true;
            const auto after = C::HistoryBatch::Accepted(run, {}, zones, true, true, std::ref(observation));
            countingNorms = false;
            const auto calls = std::make_pair(blockingNormVotes.load(), postedNormVotes.load());
            if (!counts)
                counts = calls;
            CHECK(calls == *counts);
            C::OutputStaging staging;
            blockingNormVotes = postedNormVotes = 0;
            countingNorms = true;
            auto snapshots = C::HistoryBatch::CaptureVisualization(run, 0, staging);
            countingNorms = false;
            const auto captureCalls = std::make_pair(blockingNormVotes.load(), postedNormVotes.load());
            if (!captureCounts)
                captureCounts = captureCalls;
            CHECK(captureCalls == *captureCounts);
            for (int i = 0; i < width; ++i)
            {
                CHECK(bool(snapshots[i]) == run.Local(i));
                CHECK(after[i].member == run.Local(i));
                if (!run.Local(i))
                {
                    CHECK(after[i].fluxes.empty());
                    CHECK(after[i].bounds.empty());
                    continue;
                }
                auto &domain = run.GetDomain(i);
                const auto statistics = domain.ReadStatistics();
                REQUIRE(statistics);
                CHECK(statistics->metadata.at("boundary").at("samples") == 1);
                CHECK(statistics->metadata.at("lastFluxTime") == run.Time());
                REQUIRE(before[i].fluxes.size() == 1);
                REQUIRE(after[i].fluxes.size() == 1);
                CHECK(after[i].bounds == domain.MeasureStateBounds(false));
                CHECK((after[i].bounds != before[i].bounds) == (i % 2 == 0));
                const auto cache = domain.MeasureBoundaryFluxes({7});
                REQUIRE(cache.size() == 1);
                CHECK(cache[0].flux == after[i].fluxes.front().flux);
                CHECK(cache[0].area == after[i].fluxes.front().area);
            }
        }
    }
}

TEST_CASE("Coupled implicit positivity and validation use one schedule across domain widths")
{
    if (mpi.size < 2)
        return;
    for (bool split : {false, true})
        for (const std::string method : {"bdf1", "ditr"})
        {
            std::optional<std::pair<int, int>> expected;
            for (int width : {2, 4})
            {
                CAPTURE(method);
                CAPTURE(split);
                CAPTURE(width);
                auto domains = Domains(split);
                if (split && mpi.size >= 4)
                {
                    domains[0]["ranks"] = {0};
                    domains[1]["ranks"] = {2, 1};
                }
                const auto pair = domains;
                for (int i = 2; i < width; ++i)
                {
                    auto entry = pair[i % 2];
                    entry["name"] = "replica" + std::to_string(i);
                    domains.push_back(entry);
                }
                C::Json input{
                    {"domains", domains}, {"time", {{"method", method}}}, {"linearCoupling", "rankLocal"}, {"defaults", {{"initialPrimitive", {1., .1, .2, .03, 1.}}, {"initialProfile", {{"kind", "isentropicVortex"}, {"strength", .2}, {"period", 10}}}, {"numerics", {{"reconstruction", "constant"}, {"flux", "rusanov"}, {"positivity", true}}}, {"implicit", {{"collectiveChecks", false}, {"iterations", 2}, {"minIterations", 2}, {"rejectUnconvergedStages", false}, {"diagonal", "block"}, {"jacobianAction", "assembled"}, {"linear", {{"method", "jacobi"}, {"iterations", 2}}}, {"positivity", {{"rhsFPPMode", "rhs"}, {"rhsFPPReduction", "minimumAll"}}}}}}}};
                const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
                REQUIRE(config.RankLocalLinear());
                C::Simulation run(config, mpi.comm, [](I, const auto &, const auto &domainMPI)
                                  { return CauchyTest::PeriodicQuads(domainMPI, 4, 10); });
                REQUIRE(run.Advance(.0001).accepted);
                std::vector<std::vector<C::NonlinearProgress>> histories(width);
                for (I i : run.Placement().LocalDomains())
                    run.GetDomain(i).SetProgressObserver([&, i](const auto &entry)
                                                         { histories[i].push_back(entry); }, 1, true);
                blockingNormVotes = postedNormVotes = 0;
                countingNorms = true;
                const auto step = run.Advance(.0001);
                countingNorms = false;
                REQUIRE(step.accepted);
                for (I i : run.Placement().LocalDomains())
                {
                    REQUIRE_FALSE(histories[i].empty());
                    CHECK(histories[i].back().terminal);
                    for (const auto &entry : histories[i])
                    {
                        // Ordinary implicit progress reports the first
                        // correction against the unsampled initial state.
                        if (entry.observedIteration == 0 && !entry.terminal)
                        {
                            CHECK(entry.stateBounds.empty());
                            continue;
                        }
                        REQUIRE(entry.stateBounds.size() == 10);
                        for (int j = 0; j < 10; j += 2)
                            CHECK(entry.stateBounds[j] <= entry.stateBounds[j + 1]);
                    }
                }
                const auto calls = std::make_pair(blockingNormVotes.load(), postedNormVotes.load());
                REQUIRE(calls.first + calls.second > 0);
                if (!expected)
                    expected = calls;
                CHECK(calls.first == expected->first);
                CHECK(calls.second == expected->second);
                for (I i = 2; i < width; ++i)
                    if (run.Local(i))
                        CHECK(Values(run.GetDomain(i)) == Values(run.GetDomain(i % 2)));
            }
        }
}

TEST_CASE("Combined Jacobi admits each additional halo sweep once")
{
    if (mpi.size < 2)
        return;
    auto domains = Domains(false);
    if (mpi.size >= 4)
    {
        // Include a CPU participant with no graph rows.
        domains[0]["ranks"] = {0, 1};
        domains[1]["ranks"] = {2, 1};
    }
    auto measure = [&](int sweeps, const char *preflight)
    {
        C::Json input{
            {"domains", domains}, {"time", {{"method", "bdf1"}}}, {"linearCoupling", "rankLocal"}, {"defaults", {{"initialPrimitive", {1., .1, .2, .03, 1.}}, {"initialProfile", {{"kind", "isentropicVortex"}, {"strength", .2}, {"period", 10}}}, {"execution", {{"checkAccess", true}, {"transferPreflight", preflight}}}, {"numerics", {{"reconstruction", "constant"}, {"flux", "rusanov"}, {"positivity", false}}}, {"implicit", {{"collectiveChecks", true}, {"iterations", 1}, {"minIterations", 1}, {"rejectUnconvergedStages", false}, {"diagonal", "block"}, {"jacobianAction", "assembled"}, {"linear", {{"method", "jacobi"}, {"iterations", sweeps}, {"stopping", "fixedCount"}}}}}}}};
        const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
        REQUIRE(config.RankLocalLinear());
        C::Simulation run(config, mpi.comm, [](I, const auto &, const auto &domainMPI)
                          { return CauchyTest::PeriodicQuads(domainMPI, 4, 10); });
        REQUIRE(run.Advance(.0001).accepted);
        const auto before = run.RankLinearWork();
        blockingNormVotes = postedNormVotes = 0;
        countingNorms = true;
        const auto result = run.Advance(.0001);
        countingNorms = false;
        REQUIRE(result.accepted);
        const auto after = run.RankLinearWork();
        REQUIRE(after.solves == before.solves + 1);
        REQUIRE(after.iterations == before.iterations + size_t(sweeps));
        return std::make_pair(blockingNormVotes.load(), postedNormVotes.load());
    };
    // Sweep one starts at zero. Subtract the same local checks and all
    // non-solver transfers to isolate admission for the second sweep.
    const auto one = measure(1, "collective");
    const auto two = measure(2, "collective");
    const auto localOne = measure(1, "abortOnFailure");
    const auto localTwo = measure(2, "abortOnFailure");
    CHECK(two.first - one.first == localTwo.first - localOne.first);
    CHECK(two.second - one.second == localTwo.second - localOne.second + 1);
}

TEST_CASE("Independent ACM domains preserve their free pressure references on partial rank groups")
{
    if (mpi.size < 4)
        return;
    for (bool split : {false, true})
    {
        auto input = MovingACMInput();
        input.erase("interfaces");
        input["defaults"].erase("boundaries");
        input["domains"] = Domains(split);
        auto &domains = input["domains"];
        if (split)
        {
            domains[0]["ranks"] = {0};
            domains[1]["ranks"] = {2, 1};
        }
        input["defaults"]["equation"].erase("acmPressureMean");
        domains[0]["overrides"] = {{"initialState", ACMState(-1.25)}, {"equation", {{"acmPressureMean", 7.}}}};
        domains[1]["overrides"] = {{"initialState", ACMState(-3.)}};
        const auto configuration = C::SimulationConfig::ResolveCollective(input, mpi.comm);
        C::Simulation simulation(configuration, mpi.comm, [](I, const auto &, const auto &group)
                                 { return CauchyTest::PeriodicQuads(group, 4, 10); });
        auto check = [&]
        {
            for (I id : simulation.Placement().LocalDomains())
            {
                const auto values = Values(simulation.GetDomain(id));
                REQUIRE(!values.empty());
                for (size_t i = 3; i < values.size(); i += 4)
                    CHECK(values[i] == doctest::Approx(id == 0 ? 7. : -3.).epsilon(1e-11));
            }
        };
        if (split && mpi.rank == 3)
            CHECK(simulation.Placement().LocalDomains().empty());
        check();
        REQUIRE(simulation.Advance(.0001).accepted);
        check();
    }
}

TEST_CASE("Common linear controls retain independent matrices and residual stopping")
{
    C::Json input{{"domains", Domains(false)}, {"time", {{"method", "bdf1"}}}, {"linearCoupling", "perDomain"}};
    auto &defaults = input["defaults"];
    defaults["initialPrimitive"] = {1., .1, .2, .03, 1.};
    defaults["numerics"] = {{"reconstruction", "constant"}, {"flux", "rusanov"}, {"positivity", false}};
    defaults["implicit"] = {{"iterations", 1}, {"minIterations", 1}, {"diagonal", "block"}, {"jacobianAction", "assembled"}, {"linear", {{"method", "jacobi"}, {"iterations", 2}, {"stopping", "residual"}, {"absoluteTolerance", 1e-6}, {"relativeTolerance", 0}}}};
    input["domains"][1]["overrides"]["initialProfile"] = {{"kind", "isentropicVortex"}, {"strength", .2}, {"period", 10}};
    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    REQUIRE_FALSE(config.RankLocalLinear());
    C::Simulation run(config, mpi.comm, [](I id, const auto &, const auto &group)
                      { return CauchyTest::PeriodicQuads(group, id ? 6 : 4, 10); });
    REQUIRE(run.Advance(.0001).accepted);
    // Both domains enter the linear batch. Only the vortex needs a sweep.
    for (I id : run.Placement().LocalDomains())
    {
        CAPTURE(id);
        const auto &domain = run.GetDomain(id);
        CHECK(domain.LocalLinearWork().solves == 1);
        REQUIRE(domain.LastImplicitStages().size() == 1);
        const auto &report = domain.LastImplicitStages().front();
        CHECK((report.linearIterations > 0) == (id == 1));
    }
}

TEST_CASE("Independent FAS resolves GMRES scaling and positivity per smoother level")
{
    if (mpi.size < 2)
        return;
    auto domains = Domains(false);
    if (mpi.size >= 4)
    {
        // A singleton and a distributed hierarchy share the same schedule.
        // The fourth rank participates only in control.
        domains[0]["ranks"] = {0};
        domains[1]["ranks"] = {2, 1};
    }
    auto measure = [&](bool scaled, bool finePP, bool coarsePP, bool optIn)
    {
        C::Json input{
            {"domains", domains}, {"time", {{"method", "bdf1"}}}, {"linearCoupling", "perDomain"}, {"defaults", {{"initialPrimitive", {1., .1, .2, .03, 1.}}, {"initialProfile", {{"kind", "isentropicVortex"}, {"strength", .2}, {"period", 10}}}, {"numerics", {{"reconstruction", "variational"}, {"flux", "rusanov"}, {"positivity", true}, {"reconstructionIterations", 1}, {"reconstructionTolerance", 0}, {"cfv", {{"maxOrder", 2}, {"intOrder", 3}}}}}, {"implicit", {{"collectiveChecks", false}, {"iterations", 1}, {"minIterations", 1}, {"requireConvergedReconstruction", false}, {"rejectUnconvergedStages", false}, {"diagonal", "block"}, {"jacobianAction", "assembled"}, {"positivity", {{"rhsFPPMode", finePP ? "rhs" : "none"}, {"rhsFPPReduction", "minimumAll"}}}, {"linear", {{"method", "jacobi"}, {"iterations", 1}, {"stopping", "fixedCount"}}}}}}}};
        auto &mg = input["defaults"]["implicit"]["multigrid"];
        mg = {{"levels", 1}, {"cycles", 1}, {"preSmooth", 1}, {"postSmooth", 1}, {"coarseSmooth", 1}, {"coarseRHSFPP", optIn}};
        auto &coarse = mg["coarseLevelSettings"]["1"]["solver"];
        coarse["linear"] = {{"method", "gmres"}, {"preconditioner", "jacobi"}, {"stopping", "residual"}, {"componentScaling", scaled ? "meanState" : "none"}, {"relativeTolerance", 0}, {"absoluteTolerance", 0}};
        coarse["positivity"]["rhsFPPMode"] = coarsePP ? "rhs" : "none";
        auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
        C::Simulation run(config, mpi.comm, [](I, const auto &, const auto &domainMPI)
                          { return CauchyTest::PeriodicQuads(domainMPI, 4, 10); });
        postedNormVotes = 0;
        countingNorms = true;
        const auto step = run.Advance(.0001);
        countingNorms = false;
        REQUIRE(step.accepted);
        for (auto id : run.Placement().LocalDomains())
        {
            const auto &stage = run.GetDomain(id).LastImplicitStages().back();
            CHECK(stage.multigridCycles == 1);
            CHECK(stage.levelCorrections == std::vector<I>{2, 1});
        }
        return postedNormVotes.load();
    };
    // One coarse mean-state sum. Each permitted RHS forecast adds a
    // count and a minimum, including the two distinct fine smoothers.
    const int base = measure(false, false, false, false);
    CHECK(measure(true, false, true, false) == base + 1);
    CHECK(measure(true, false, true, true) == base + 3);
    CHECK(measure(true, true, false, true) == base + 5);
}

TEST_CASE("Checked DITR midpoint and exact retry admit all polynomial domains together")
{
    const auto factory = [](I, const auto &, const DNDS::MPIInfo &group)
    { return CauchyTest::PeriodicQuads(group, 4, 10); };
    std::optional<std::pair<int, int>> expected;
    for (int width : {2, 4})
    {
        CAPTURE(width);
        auto domains = Domains(false);
        if (mpi.size > 1)
        {
            domains[0]["ranks"] = {1, 0};
            domains[1]["ranks"] = {1};
        }
        for (int i = 2; i < width; ++i)
        {
            auto entry = domains[i % 2];
            entry["name"] = "repeat" + std::to_string(i);
            domains.push_back(entry);
        }
        const C::Json input{
            {"domains", domains}, {"time", {{"method", "ditr"}, {"exactReconstructionRollback", true}}}, {"linearCoupling", "perDomain"}, {"defaults", {{"initialPrimitive", {1., .1, .2, .03, 1.}}, {"initialProfile", {{"kind", "isentropicVortex"}, {"strength", .2}, {"period", 10}}}, {"numerics", {{"reconstruction", "variational"}, {"flux", "rusanov"}, {"limiter", "none"}, {"reconstructionIterations", 1}, {"cfv", {{"maxOrder", 2}, {"intOrder", 3}}}}}, {"implicit", {{"collectiveChecks", true}, {"iterations", 2}, {"minIterations", 2}, {"rejectUnconvergedStages", false}, {"requireConvergedReconstruction", false}}}}}};
        C::Simulation run(C::SimulationConfig::ResolveCollective(input, mpi.comm), mpi.comm, factory);
        REQUIRE(run.Advance(.0001).accepted);
        // Deny the accepted writer on one member after all correction work.
        // The next attempt must restore the original modal guess.
        std::optional<R::Array<double>::ReadLease> held;
        if (run.Placement().DomainRank(1) == 0)
            held.emplace(run.GetDomain(1).Dofs().CoupledField().Owned().Read());
        CHECK_THROWS((void)run.Advance(.0001));
        REQUIRE(run.Step() == 1);
        held.reset();
        blockingNormVotes = postedNormVotes = 0;
        countingNorms = true;
        const auto accepted = run.Advance(.0001);
        countingNorms = false;
        REQUIRE(accepted.accepted);
        const auto calls = std::make_pair(blockingNormVotes.load(), postedNormVotes.load());
        if (!expected)
            expected = calls;
        CHECK(calls.first == expected->first);
        CHECK(calls.second == expected->second);
        for (auto i : run.Placement().LocalDomains())
            if (i >= 2)
                CHECK(Values(run.GetDomain(i)) == Values(run.GetDomain(i % 2)));
    }
}

TEST_CASE("Borrowed implicit domains reject standalone steps before admission or mutation")
{
    for (const auto *coupling : {"perDomain", "rankLocal"})
    {
        CAPTURE(coupling);
        C::Json input{{"domains", Domains(mpi.size > 1)}, {"time", {{"method", "bdf1"}}}, {"linearCoupling", coupling}};
        input["defaults"]["numerics"] = {{"reconstruction", "constant"}, {"flux", "rusanov"}};
        input["defaults"]["implicit"] = {{"diagonal", "block"}, {"jacobianAction", "assembled"}, {"linear", {{"method", "jacobi"}, {"iterations", 2}, {"stopping", "fixedCount"}}}};
        const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
        C::Simulation run(config, mpi.comm, [](I, const auto &, const auto &domainMPI)
                          { return CauchyTest::PeriodicQuads(domainMPI, 4, 10); });
        for (auto slot : run.Placement().LocalDomains())
        {
            auto &domain = run.GetDomain(slot);
            const auto trial = domain.TrialIdentifier();
            blockingNormVotes = postedNormVotes = 0;
            countingNorms = true;
            CHECK_THROWS_WITH_AS((void)domain.BeginStep(.001), doctest::Contains("managed implicit"), std::exception);
            CHECK_THROWS_WITH_AS((void)domain.PrepareStep(.001), doctest::Contains("managed implicit"), std::exception);
            CHECK_THROWS_WITH_AS((void)domain.Advance(.001), doctest::Contains("managed implicit"), std::exception);
            CHECK_THROWS_WITH_AS(domain.CommitStep(), doctest::Contains("managed implicit"), std::exception);
            countingNorms = false;
            CHECK(blockingNormVotes.load() == 0);
            CHECK(postedNormVotes.load() == 0);
            CHECK(domain.TrialIdentifier() == trial);
        }
        REQUIRE(run.Advance(.001).accepted);
    }
}

TEST_CASE("Independent implicit solves keep collective counts fixed across domain widths")
{
    if (mpi.size < 4)
        return;
    for (bool split : {false, true})
        for (const std::string timeMethod : {"bdf1", "ditr"})
            for (const std::string linearMethod : {"jacobi", "sgs", "ilu", "gmres", "multigrid", "nested", "scaledFAS"})
            {
                CAPTURE(split);
                CAPTURE(timeMethod);
                CAPTURE(linearMethod);
                std::optional<std::pair<int, int>> expected;
                for (int width : {2, 4})
                {
                    CAPTURE(width);
                    auto domains = Domains(split);
                    if (split)
                    {
                        domains[0]["ranks"] = {0};
                        domains[1]["ranks"] = {2, 1};
                    }
                    const auto pair = domains;
                    for (int i = 2; i < width; ++i)
                    {
                        auto entry = pair[i % 2];
                        entry["name"] = "independent" + std::to_string(i);
                        domains.push_back(entry);
                    }
                    C::Json input{
                        {"domains", domains}, {"time", {{"method", timeMethod}}}, {"linearCoupling", "perDomain"}, {"defaults", {{"initialPrimitive", {1., .1, .2, .03, 1.}}, {"initialProfile", {{"kind", "isentropicVortex"}, {"strength", .2}, {"period", 10}}}, {"numerics", {{"reconstruction", "constant"}, {"flux", "rusanov"}, {"positivity", false}}}, {"implicit", {{"collectiveChecks", false}, {"iterations", 2}, {"minIterations", 2}, {"rejectUnconvergedStages", false}, {"diagonal", "block"}, {"jacobianAction", "assembled"}, {"linear", {{"method", linearMethod}, {"iterations", 2}, {"stopping", "fixedCount"}}}}}}}};
                    if (linearMethod == "multigrid" || linearMethod == "nested" || linearMethod == "scaledFAS")
                    {
                        auto &numerics = input["defaults"]["numerics"];
                        numerics["reconstruction"] = "variational";
                        numerics["reconstructionIterations"] = 1;
                        numerics["reconstructionTolerance"] = 0;
                        numerics["cfv"] = {{"maxOrder", 2}, {"intOrder", 3}};
                        auto &implicit = input["defaults"]["implicit"];
                        implicit["linear"]["method"] = "jacobi";
                        implicit["requireConvergedReconstruction"] = false;
                        implicit["multigrid"] = {{"levels", 1}, {"coarseSmooth", 1}};
                        if (linearMethod == "nested")
                        {
                            numerics["cfv"] = {{"maxOrder", 3}, {"intOrder", 5}};
                            implicit["multigrid"] = {{"levels", 2}, {"reuseCoarseRate", false}, {"coarseSmooth", 2}, {"postSmooth", 1}, {"scratchPool", true}, {"updateComponents", {1, 2}}};
                        }
                    }
                    if (linearMethod == "gmres" || linearMethod == "scaledFAS")
                    {
                        input["defaults"]["implicit"]["linear"]["method"] = "gmres";
                        input["defaults"]["implicit"]["linear"]["stopping"] = "residual";
                        input["defaults"]["implicit"]["linear"]["componentScaling"] = "meanState";
                    }
                    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
                    REQUIRE(config.Domains().front().settings.coordinatedLinear);
                    C::Simulation run(config, mpi.comm, [](I, const auto &, const auto &domainMPI)
                                      { return CauchyTest::PeriodicQuads(domainMPI, 4, 10); });
                    REQUIRE(run.Advance(.0001).accepted);
                    std::vector<std::vector<DNDS::real>> before(width);
                    for (I i : run.Placement().LocalDomains())
                        before[i] = Values(run.GetDomain(i));
                    blockingNormVotes = postedNormVotes = 0;
                    countingNorms = true;
                    const auto step = run.Advance(.0001);
                    countingNorms = false;
                    REQUIRE(step.accepted);
                    const auto calls = std::make_pair(blockingNormVotes.load(), postedNormVotes.load());
                    REQUIRE(calls.first + calls.second > 0);
                    if (!expected)
                        expected = calls;
                    CHECK(calls.first == expected->first);
                    CHECK(calls.second == expected->second);
                    for (I i : run.Placement().LocalDomains())
                    {
                        const auto after = Values(run.GetDomain(i));
                        CHECK(after != before[i]);
                        const auto &stage = run.GetDomain(i).LastImplicitStages().back();
                        const auto &mg = config.Domains()[i].settings.implicit.multigrid;
                        if (mg.levels)
                        {
                            const I cycles = stage.multigridCycles;
                            CHECK(cycles == (timeMethod == "ditr" ? 4 : 2));
                            std::vector<I> corrections(mg.levels + 1, (mg.preSmooth + mg.postSmooth) * cycles);
                            corrections.back() = mg.coarseSmooth * cycles;
                            CHECK(stage.levelCorrections == corrections);
                        }
                        if (i >= 2)
                            CHECK(after == Values(run.GetDomain(i % 2)));
                    }
                    if (width == 2)
                    {
                        // Reproduce each placement in isolation. Packed reductions
                        // may change floating summation order on disjoint groups.
                        for (I i = 0; i < (split ? 2 : 1); ++i)
                        {
                            input["domains"] = C::Json::array({pair[i]});
                            const auto isolated = C::SimulationConfig::ResolveCollective(input, mpi.comm);
                            REQUIRE(isolated.Domains().front().settings.coordinatedLinear);
                            C::Simulation oracle(isolated, mpi.comm, [](I, const auto &, const auto &domainMPI)
                                                 { return CauchyTest::PeriodicQuads(domainMPI, 4, 10); });
                            REQUIRE(oracle.Advance(.0001).accepted);
                            REQUIRE(oracle.Advance(.0001).accepted);
                            if (!oracle.Placement().LocalDomains().empty())
                            {
                                // The one-domain simulation also batches now.
                                // Retain an independent correction oracle by
                                // advancing a standalone domain on the same ranks.
                                const DNDS::MPIInfo group(oracle.GetDomain(0).Communicator());
                                C::Domain standalone("reference", CauchyTest::PeriodicQuads(group, 4, 10),
                                                     isolated.Domains().front().settings, isolated.Time());
                                REQUIRE_FALSE(standalone.Discretization().Settings().coordinatedLinear);
                                REQUIRE(oracle.GetDomain(0).Discretization().Settings().coordinatedLinear);
                                REQUIRE(standalone.Advance(.0001).accepted);
                                REQUIRE(standalone.Advance(.0001).accepted);
                                const auto reference = Values(standalone);
                                for (auto *domain : {&run.GetDomain(i), &oracle.GetDomain(0)})
                                {
                                    const auto actual = Values(*domain);
                                    REQUIRE(actual.size() == reference.size());
                                    double difference = 0;
                                    for (size_t j = 0; j < actual.size(); ++j)
                                        difference = std::max(difference, std::abs(actual[j] - reference[j]));
                                    CHECK(difference < 1.e-11);
                                }
                            }
                        }
                    }
                }
            }
}

#ifdef DNDS_COMMUNICATION_AUDIT
TEST_CASE("Communication audit detects local MPI bypass and attributes delayed progress")
{
    // Only controller code calls MPI. CPU worker callbacks test propagation
    // without requiring MPI_THREAD_MULTIPLE.
    struct Delayed final : R::ExecutionProgress
    {
        Audit::Origin seen;
        int value = 1;
        MPI_Request request = MPI_REQUEST_NULL;
        bool Poll() override
        {
            if (request == MPI_REQUEST_NULL)
            {
                seen = Audit::Current();
                MPI_Iallreduce(MPI_IN_PLACE, &value, 1, MPI_INT, MPI_SUM, MPI_COMM_SELF, &request);
            }
            int done = 0;
            MPI_Test(&request, &done, MPI_STATUS_IGNORE);
            return done != 0;
        }
    };

    const auto beforeLocal = localReductions.load(), beforeController = controllerReductions.load();
    R::EagerEngine engine(1);
    auto lane = engine.CreateCPUStream();
    auto local = std::make_shared<Delayed>(), previous = std::make_shared<Delayed>();
    Audit::Origin submitted, worker, accepted;
    std::thread::id workerThread;
    {
        const Audit::Scope phase(Audit::Owner::Local, "test/local");
        submitted = Audit::Current();
        {
            const Audit::Scope nested(Audit::Owner::Controller, "test/nested");
            int value = 1;
            MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_INT, MPI_SUM, mpi.comm);
            CHECK(value == mpi.size);
            CHECK(localReductions.load() == beforeLocal + 1);
        }
        engine.Submit(lane, [&](R::ExecutionContext)
                      {
            worker = Audit::Current();
            workerThread = std::this_thread::get_id(); });
        engine.RegisterProgress(local);
    }
    {
        const Audit::Scope phase(Audit::Owner::Controller, "test/controller");
        accepted = Audit::Current();
        engine.Synchronize();
        CHECK(Audit::Current().id == accepted.id);
        engine.RegisterProgress(previous);
    }
    {
        const Audit::Scope phase(Audit::Owner::Local, "test/later");
        engine.Synchronize();
        CHECK(Audit::Current().owner == Audit::Owner::Local);
    }
    CHECK(Audit::Current().owner == Audit::Owner::Unmarked);
    CHECK(workerThread != std::this_thread::get_id());
    CHECK(worker.id == submitted.id);
    CHECK(worker.activity == Audit::Activity::Callback);
    CHECK(local->seen.id == submitted.id);
    CHECK(local->seen.activity == Audit::Activity::Progress);
    CHECK(previous->seen.id == accepted.id);
    CHECK(previous->seen.activity == Audit::Activity::Progress);
    CHECK(localReductions.load() == beforeLocal + 2);
    CHECK(controllerReductions.load() == beforeController + 1);
}
#endif

TEST_CASE("SSPRK collective count follows the physical stage count across domain widths")
{
    if (mpi.size < 2)
        return;
    for (bool split : {false, true})
    {
        std::optional<std::pair<int, int>> expected;
        for (int width : {2, 4, 6})
        {
            CAPTURE(split);
            CAPTURE(width);
            auto domains = Domains(split);
            const auto pair = domains;
            for (int i = 2; i < width; ++i)
            {
                auto entry = pair[i % 2];
                entry["name"] = "side" + std::to_string(i);
                domains.push_back(entry);
            }
            C::Json input{{"domains", domains}, {"time", {{"method", "ssprk3"}}}, {"defaults", {{"numerics", {{"reconstruction", "constant"}, {"flux", "rusanov"}}}, {"initialPrimitive", {1, .1, .2, .03, 1}}}}};
            const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
            C::Simulation run(config, mpi.comm, [](I, const auto &, const auto &domainMPI)
                              { return CauchyTest::PeriodicQuads(domainMPI, 4, 10); });
            // Exclude setup, including collective communicator allocation.
            // Repeat to catch a route that is used only after the first step.
            for (int step = 0; step < 2; ++step)
            {
                blockingNormVotes = postedNormVotes = 0;
#ifdef DNDS_COMMUNICATION_AUDIT
                const auto localBefore = localReductions.load(), controllerBefore = controllerReductions.load();
                const auto entries = Audit::LocalEntries();
#endif
                countingNorms = true;
                const auto result = run.Advance(.001);
                countingNorms = false;
                REQUIRE(result.accepted);
#ifdef DNDS_COMMUNICATION_AUDIT
                // Measure and apply per local domain, two aggregate decisions
                // per stage even on an idle rank. Missing markers must fail.
                CHECK(Audit::LocalEntries() - entries == 6 * run.Placement().LocalDomains().size());
                CHECK(localReductions.load() == localBefore);
                CHECK(controllerReductions.load() - controllerBefore == 6);
#endif
                const auto calls = std::make_pair(blockingNormVotes.load(), postedNormVotes.load());
                REQUIRE(calls.first + calls.second > 0);
                if (!expected)
                    expected = calls;
                CHECK(calls.first == expected->first);
                CHECK(calls.second == expected->second);
            }
        }
    }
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
        CHECK_THROWS((void)simulation.Advance(.001));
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
            // This combination deliberately holds a reader on just one rank
            // below and expects recoverable, coordinated rejection.
            if (!split && omega != 0)
                input["defaults"]["implicit"]["collectiveChecks"] = true;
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
                CHECK_THROWS((void)sparse.Advance(.001));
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
        uint64_t warmedMaps = 0, warmedBindings = 0;
        std::array<uint64_t, 2> launches{};
        for (int round = 0; round < 3; ++round)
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
                epoch.trial = round == 0 ? 1 : 2;
                epoch.coupledStage = slot;
                epoch.couplingIteration = round;
                const auto prior = coupling.Diagnostics();
                // Re-prime a new physical trial at exactly the same pose.
                // The last round refreshes values inside that second trial.
                refreshBroadcasts = 0;
                countingRefresh = round != 0;
                auto refresh = round <= 1 ? coupling.BeginRefresh(donors, time, epoch)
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
                countingRefresh = false;
                CHECK(refreshBroadcasts.load() == 0);
                const auto now = coupling.Diagnostics();
                CHECK(now.retirements == now.launches);
                if (round == 0)
                {
                    launches[slot] = now.launches - prior.launches;
                    if (slot == 1)
                    {
                        warmedMaps = now.mapBuilds;
                        warmedBindings = now.bindings;
                        CHECK(warmedBindings == launches[0] + launches[1]);
                    }
                }
                else
                {
                    CHECK(now.mapBuilds == warmedMaps);
                    CHECK(now.bindings == warmedBindings);
                    CHECK(now.launches - prior.launches == launches[slot]);
                }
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
TEST_CASE("A rejected frozen interface step hides invalidated donor addresses after redistribution")
{
    auto input = MovingACMInput();
    // Both meshes span every rank, including in the two-rank test.
    const auto groups = Domains(false);
    for (size_t d = 0; d < 2; ++d)
        input["domains"][d]["ranks"] = groups[d]["ranks"];
    for (auto &edge : input["interfaces"])
        edge["refreshCadence"] = "stageFrozen";
    input["defaults"]["execution"]["redistributionSetup"] = "migrate";
    auto &controls = input["defaults"]["implicit"];
    controls["iterations"] = 2;
    controls["minIterations"] = 2;
    controls["absoluteTolerance"] = 1e-25;
    controls["relativeTolerance"] = 1e-25;
    controls["algebraicRateTolerance"] = 1.;
    controls["rejectUnconvergedStages"] = true;
    const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
    C::Simulation simulation(config, mpi.comm, [](I d, const auto &, const auto &comm)
                             { return CauchyTest::VortexPatch(comm, d == 1, 8, 20, CauchyTest::VortexPointDistribution::JitteredGrid, false); });
    const auto donorCount = [&]()
    {
        const auto local = I(simulation.LocalInterfaceDonors().size());
        return DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(local, mpi.comm);
    };
    const I initial = donorCount();
    REQUIRE(initial > 0);
    std::array<std::vector<I>, 2> prior;
    std::vector<DNDS::Geom::ReorderInput> requests(2);
    for (I d = 0; d < 2; ++d)
    {
        const auto &domain = simulation.GetDomain(d);
        const DNDS::MPIInfo group(domain.Communicator());
        const auto &fv = domain.Discretization();
        for (I i = 0; i < fv.Metrics().NumCell(); ++i)
            prior[d].push_back(fv.Mesh().OriginalEntityId(DNDS::Geom::EntityKind::Cell, i));
        std::sort(prior[d].begin(), prior[d].end());
        requests[d].explicitMaps.push_back({DNDS::Geom::EntityKind::Cell,
                                            std::vector<DNDS::MPI_int>(prior[d].size(), (group.rank + 1) % group.size)});
    }
    simulation.QueueRedistribution(std::move(requests), 1);
    const auto rejected = simulation.Advance(1e-4);
    REQUIRE_FALSE(rejected.accepted);
    CHECK_FALSE(rejected.interrupted);
    CHECK(rejected.reason.find("correction cap") != std::string::npos);
    CHECK(simulation.Step() == 0);
    CHECK(simulation.Time() == 0);
    REQUIRE(simulation.RedistributionRecords().size() == 2);
    for (I d = 0; d < 2; ++d)
    {
        CHECK_FALSE(simulation.RedistributionRecords()[d].empty());
        const auto &fv = simulation.GetDomain(d).Discretization();
        if (mpi.size > 1)
            for (I i = 0; i < fv.Metrics().NumCell(); ++i)
                CHECK_FALSE(std::binary_search(prior[d].begin(), prior[d].end(),
                                               fv.Mesh().OriginalEntityId(DNDS::Geom::EntityKind::Cell, i)));
    }
    // Frozen accepted traces survived. The old donor addresses belong to the
    // retired partition and the rejected step never reached endpoint refresh.
    CHECK_THROWS_WITH_AS(simulation.LocalInterfaceDonors(), doctest::Contains("accepted donor addresses unavailable"), std::runtime_error);
    for (I d = 0; d < 2; ++d)
    {
        auto relaxed = config.Domains()[d].settings.implicit;
        relaxed.absoluteTolerance = 1e6;
        simulation.ApplyLiveImplicitSettings(d, relaxed);
    }
    REQUIRE(simulation.Advance(5e-5).accepted);
    CHECK(simulation.Step() == 1);
    CHECK(simulation.Time() == doctest::Approx(5e-5));
    CHECK(donorCount() == initial);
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
            // Rebuild and import can share a controller even when their
            // memberships and the number of halo rounds differ.
            if (method == "ditr" && cadence == "stageFrozen")
            {
                input["domains"][0]["overrides"]["execution"]["redistributionSetup"] = "rebuild";
                input["output"]["statistics"] = {{"enabled", true}, {"method", "cumulative"}, {"boundary", false}};
            }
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
                if (changed.Local(0) && changed.Local(1))
                    CHECK(changed.GetDomain(0).SharesExecutionWith(changed.GetDomain(1)));
                if (config.Output().statistics.enabled)
                    for (I d = 0; d < 2; ++d)
                        if (changed.Local(d))
                            CHECK(changed.GetDomain(d).ReadStatistics()->metadata.at("volume").at("samples") == step + 1);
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
