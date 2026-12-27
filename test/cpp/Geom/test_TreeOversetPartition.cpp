#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Geom/TreeOverset/UnifiedPartition.hpp"
#include "Geom/TreeOverset/NativeMigration.hpp"
#include "Geom/TreeOverset/TreeOversetManager.hpp"
#include "Geom/TreeOverset/ActiveAssembly.hpp"
#include "Geom/TreeOverset/ActiveMeshRead.hpp"
#include "Geom/Setup/EntityHaloBatch.hpp"
#include "Geom/Setup/IdRowBatch.hpp"
#include "Geom/Setup/MeshPhases.hpp"
#include "Geom/Setup/PartitionCounts.hpp"
#include "Geom/TreeOverset/OversetTransition.hpp"
#include "Geom/TreeOverset/OversetFaceGeometryPlan.hpp"
#include "Geom/Unstructured/NativeMeshBuilder.hpp"
#include "Geom/Connectivity/NativeMeshTopology.hpp"
#include "Geom/Interface/BoundaryCondition.hpp"
#include "Geom/Access/MeshFacade.hpp"
#include <cmath>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string_view>

#include "TreeOversetFixture.hpp"

static DNDS::MPIInfo world;

namespace
{
    // Observe real MPI calls between joint admission and the FG capture
    // checkpoint. The production coordinator has no tracing callback.
    struct MigrationTrace
    {
        MPI_Comm comm = MPI_COMM_NULL;
        MPI_Request counts = MPI_REQUEST_NULL;
        int width = 0, starts = 0, earlyWaits = 0;
        bool membershipInFlight = false, captured = false;

        void Membership(MPI_Comm group)
        {
            if (comm == group && counts != MPI_REQUEST_NULL)
                membershipInFlight = true;
        }
    };
    thread_local MigrationTrace placementTrace;

    // The joined recut posts one transient two-way FG activity payload.
    // Both Cartesian row request tables must be built before its first
    // receive retires. No assumption about MPI progress or wall time.
    struct HandoffTrace
    {
        MPI_Comm comm = MPI_COMM_NULL;
        MPI_Request first = MPI_REQUEST_NULL;
        int routes = 0;
        bool retired = false;
    };
    thread_local HandoffTrace handoffTrace;

    struct TraceHandoff
    {
        explicit TraceHandoff(MPI_Comm comm) { handoffTrace = HandoffTrace{comm}; }
        ~TraceHandoff() { handoffTrace = {}; }
    };

    struct TracePlacement
    {
        explicit TracePlacement(MPI_Comm comm) { placementTrace = MigrationTrace{comm}; }
        ~TracePlacement() { placementTrace = {}; }
    };
}

extern "C" int MPI_Ialltoall(const void *send, int sendCount, MPI_Datatype sendType, void *receive, int receiveCount,
                             MPI_Datatype receiveType, MPI_Comm comm, MPI_Request *request)
{
    const auto status = PMPI_Ialltoall(send, sendCount, sendType, receive, receiveCount, receiveType, comm, request);
    if (placementTrace.comm == comm && !placementTrace.width && send == MPI_IN_PLACE && receiveType == DNDS::DNDS_MPI_INDEX)
    {
        placementTrace.width = receiveCount;
        placementTrace.counts = *request;
    }
    return status;
}

extern "C" int MPI_Allgather(const void *send, int sendCount, MPI_Datatype sendType, void *receive, int receiveCount,
                             MPI_Datatype receiveType, MPI_Comm comm)
{
    placementTrace.Membership(comm);
    return PMPI_Allgather(send, sendCount, sendType, receive, receiveCount, receiveType, comm);
}

extern "C" int MPI_Iallgather(const void *send, int sendCount, MPI_Datatype sendType, void *receive, int receiveCount,
                              MPI_Datatype receiveType, MPI_Comm comm, MPI_Request *request)
{
    placementTrace.Membership(comm);
    return PMPI_Iallgather(send, sendCount, sendType, receive, receiveCount, receiveType, comm, request);
}

extern "C" int MPI_Wait(MPI_Request *request, MPI_Status *status)
{
    if (placementTrace.comm != MPI_COMM_NULL && placementTrace.counts == *request)
        placementTrace.counts = MPI_REQUEST_NULL;
    return PMPI_Wait(request, status);
}

extern "C" int MPI_Startall(int count, MPI_Request requests[])
{
    if (placementTrace.comm != MPI_COMM_NULL && !placementTrace.captured && count)
        ++placementTrace.starts;
    return PMPI_Startall(count, requests);
}

extern "C" int MPI_Irecv(void *buffer, int count, MPI_Datatype type, int source, int tag, MPI_Comm comm, MPI_Request *request)
{
    const int status = PMPI_Irecv(buffer, count, type, source, tag, comm, request);
    if (handoffTrace.comm == comm && handoffTrace.first == MPI_REQUEST_NULL && !handoffTrace.retired)
        handoffTrace.first = *request;
    return status;
}

extern "C" int MPI_Alltoallv(const void *send, const int sendCounts[], const int sendOffsets[], MPI_Datatype sendType,
                             void *receive, const int receiveCounts[], const int receiveOffsets[], MPI_Datatype receiveType,
                             MPI_Comm comm)
{
    if (handoffTrace.comm == comm && handoffTrace.first != MPI_REQUEST_NULL)
        ++handoffTrace.routes;
    return PMPI_Alltoallv(send, sendCounts, sendOffsets, sendType, receive, receiveCounts, receiveOffsets, receiveType, comm);
}

extern "C" int MPI_Waitall(int count, MPI_Request requests[], MPI_Status statuses[])
{
    if (placementTrace.comm != MPI_COMM_NULL && !placementTrace.captured && placementTrace.starts)
        ++placementTrace.earlyWaits;
    if (handoffTrace.first != MPI_REQUEST_NULL && count && std::find(requests, requests + count, handoffTrace.first) != requests + count)
    {
        handoffTrace.first = MPI_REQUEST_NULL;
        handoffTrace.retired = true;
    }
    return PMPI_Waitall(count, requests, statuses);
}

namespace
{
    struct PhaseProbe
    {
        using Counts = G::Setup::PartitionCounts<2>;
        int slot;
        std::vector<int> &trace;
        Counts counts;
        void Prepare()
        {
            trace.push_back(10 + slot);
            counts.Prepare(world.size);
            for (int i = 0; i <= world.rank; ++i)
                counts.Add(0, world.rank, slot);
            counts.Add(1, world.rank, world.rank);
            counts.Seal();
        }
        void Consume()
        {
            trace.push_back(40 + slot);
            const auto total = world.size * (world.size + 1) / 2;
            CHECK(counts.totals[2 * slot] == total);
            CHECK(counts.inclusive[2 * slot] == (world.rank + 1) * (world.rank + 2) / 2);
            CHECK(counts.LocalOnly(1));
            for (int peer = 0; peer < world.size; ++peer)
                CHECK(counts.incoming[2 * peer] == (world.rank == slot ? peer + 1 : 0));
        }
        void Reject()
        {
            if (!world.rank && slot == 1)
                throw std::runtime_error("last member rejected");
        }
    };

    struct ProbeBatch
    {
        const DNDS::MPIInfo &control;
        std::vector<std::reference_wrapper<PhaseProbe>> members;
        std::vector<int> &trace;
    };

    struct ProbeExchange
    {
        PhaseProbe::Counts::Round round;
        std::vector<int> &trace;
        static ProbeExchange Submit(ProbeBatch &batch)
        {
            ProbeExchange operation{{batch.control, batch.members.size()}, batch.trace};
            for (PhaseProbe &mesh : batch.members)
            {
                batch.trace.push_back(20 + mesh.slot);
                operation.round.Post(batch.control.comm, mesh.counts);
            }
            return operation;
        }
        void Wait()
        {
            trace.push_back(30);
            round.Wait();
        }
    };
}

TEST_CASE("Typed mesh phases submit every group before waiting and reject before any post")
{
    if (world.size < 2)
        return;
    std::vector<int> trace;
    trace.reserve(14);
    PhaseProbe a{0, trace, {}}, b{1, trace, {}};
    ProbeBatch batch{world, {a, b}, trace};
    using Count = G::Setup::MeshPhase<&PhaseProbe::Prepare, ProbeExchange, &PhaseProbe::Consume>;
    G::Setup::RunMeshPhases<Count, Count>(batch);
    const std::vector<int> expected{10, 11, 20, 21, 30, 40, 41, 10, 11, 20, 21, 30, 40, 41};
    CHECK(trace == expected);
    trace.clear();
    using Rejected = G::Setup::MeshPhase<&PhaseProbe::Reject, ProbeExchange>;
    CHECK_THROWS(G::Setup::RunMeshPhases<Rejected>(batch));
    CHECK(trace.empty());
}

TEST_CASE("Grouped persistent IDs match exact rows in independent, reversed and sparse memberships")
{
    using I = DNDS::index;
    using Array = R::Array<I>;
    using G::Setup::BuildIdRows;
    using G::Setup::IdRowInput;
    const auto control = R::CommunicationContext::Duplicate(world.comm);
    MPI_Comm even = MPI_COMM_NULL;
    MPI_Comm_split(world.comm, world.rank % 2 ? MPI_UNDEFINED : 0, world.size - world.rank, &even);
    std::shared_ptr<R::CommunicationContext> subset;
    if (even != MPI_COMM_NULL)
    {
        subset = R::CommunicationContext::Duplicate(even);
        MPI_Comm_free(&even);
    }

    // Slot 1 is an overlapping subset. Slots 0 and 2 intentionally use the
    // same communicator and IDs, with different target orders and data.
    // Slot 3 is absent everywhere, and slot 4 is a typed empty input.
    const std::array<std::shared_ptr<R::CommunicationContext>, 5> groups{control, subset, control, {}, control};
    std::vector<std::optional<IdRowInput>> inputs(groups.size());
    std::array<Array, 5> source, target, payload;
    const auto rows = [](int rank, int size)
    { return size > 1 && rank == 0 ? 0 : 3; };
    const auto key = [](int owner, I row)
    { return INT64_MAX - I(4) * owner - row; };
    for (size_t k = 0; k < groups.size(); ++k)
        if (groups[k])
        {
            const DNDS::MPIInfo member(groups[k]->Communicator());
            const int owner = (member.rank + 1) % member.size;
            const int sends = k == 4 ? 0 : rows(member.rank, member.size);
            const int receives = k == 4 ? 0 : rows(owner, member.size);
            source[k] = Array(R::RowLayout::Dense(sends, 1));
            target[k] = Array(R::RowLayout::Dense(receives, 1));
            payload[k] = Array(R::RowLayout::Dense(sends, 1));
            auto ids = source[k].Write(), values = payload[k].Write(), requests = target[k].Write();
            for (I i = 0; i < sends; ++i)
            {
                ids.View()(i, 0) = key(member.rank, i);
                values.View()(i, 0) = I(k) * 100000 + 4 * member.rank + i;
            }
            for (I i = 0; i < receives; ++i)
                requests.View()(i, 0) = key(owner, k == 2 ? i : 2 - i);
            inputs[k].emplace(IdRowInput{groups[k], source[k], target[k]});
        }
    const auto routes = BuildIdRows(world, control, inputs);
    REQUIRE(routes.size() == groups.size());
    for (size_t k = 0; k < groups.size(); ++k)
    {
        REQUIRE(bool(routes[k]) == bool(groups[k]));
        if (!routes[k])
            continue;
        const DNDS::MPIInfo member(groups[k]->Communicator());
        const int owner = (member.rank + 1) % member.size;
        Array result(R::RowLayout::Dense(target[k].RowCount(), 1));
        R::PayloadPlan(*routes[k], payload[k].Layout(), result.Layout(), R::ElementSchema::For<I>())
            .Bind(payload[k], result)
            .Begin()
            .Wait();
        const auto read = result.Read();
        for (I i = 0; i < result.RowCount(); ++i)
            CHECK(read.View()(i, 0) == I(k) * 100000 + 4 * owner + (k == 2 ? i : 2 - i));
    }
}

TEST_CASE("Grouped ID directory rejects malformed keys collectively and permits repeated gathers")
{
    using I = DNDS::index;
    using G::Setup::BuildIdRows;
    using G::Setup::IdRowInput;
    const auto control = R::CommunicationContext::Duplicate(world.comm);
    R::Array<I> source(R::RowLayout::Dense(2, 1)), target(R::RowLayout::Dense(2, 1));
    {
        auto ids = source.Write(), requests = target.Write();
        for (I row = 0; row < 2; ++row)
            ids.View()(row, 0) = requests.View()(row, 0) = 2 * world.rank + row;
    }
    std::vector<std::optional<IdRowInput>> inputs(2);
    inputs[1].emplace(IdRowInput{control, source, target, false});
    if (world.rank == 0)
        target.Write().View()(1, 0) = 2 * world.size;
    CHECK_THROWS(BuildIdRows(world, control, inputs));
    if (world.rank == 0)
        target.Write().View()(1, 0) = 0;
    CHECK_NOTHROW(BuildIdRows(world, control, inputs));
    inputs[1]->requireBijection = true;
    CHECK_THROWS(BuildIdRows(world, control, inputs));
    inputs[1]->requireBijection = false;
    if (world.rank == 0)
        source.Write().View()(1, 0) = world.size > 1 ? 2 : 0;
    CHECK_THROWS(BuildIdRows(world, control, inputs));
    if (world.rank == 0)
    {
        source.Write().View()(1, 0) = 1;
        target.Write().View()(1, 0) = 1;
    }
    inputs[1]->requireBijection = true;
    CHECK_NOTHROW(BuildIdRows(world, control, inputs));
}

TEST_CASE("A joint geometry halo preserves distinct mesh numbering with reversed and absent owners")
{
    using Rows = G::Setup::EntityHaloRows<double, 4>;
    const auto control = R::CommunicationContext::Duplicate(world.comm);
    std::array<MPI_Comm, 3> communicators{};
    std::array<std::optional<G::EntitySpace>, 3> spaces;
    std::vector<std::optional<Rows>> fields(3);
    for (int i = 0; i < 3; ++i)
    {
        const bool member = i != 1 || world.rank % 2 == 0;
        MPI_Comm_split(world.comm, member ? 0 : MPI_UNDEFINED, i == 0 ? world.size - world.rank : world.rank, &communicators[i]);
        if (!member)
            continue;
        const DNDS::MPIInfo domain(communicators[i]);
        const auto owned = G::EntitySpace::CreateOwned(G::EntityKind::Node, domain,
                                                       domain.size > 1 && domain.rank == i % domain.size ? 0 : domain.rank + 2);
        // Tiny independent oracle. Pull every remote row and check it by
        // global ID rather than reconstructing the coordinator's offsets.
        std::vector<DNDS::index> remote;
        for (DNDS::index row = 0; row < owned.NumGlobal(); ++row)
            if (owned.Owner(row) != domain.rank)
                remote.push_back(row);
        spaces[i].emplace(owned.WithGhosts(std::move(remote)));
        auto &slot = fields[i].emplace(Rows{*spaces[i], communicators[i], owned.NumOwned() ? (i == 2 ? 4u : 2u) : 0u, {}});
        for (DNDS::index row = 0; row < owned.NumOwned(); ++row)
        {
            const double id = 10000 * i + owned.LocalToGlobal(row);
            slot.values.push_back({id, -id, id + 1, id + 2});
        }
    }
    G::Setup::EntityHaloBatch::Exchange(control, fields);
    for (int i = 0; i < 3; ++i)
    {
        if (!spaces[i])
            continue;
        const auto &slot = *fields[i];
        CHECK(slot.columns == (i == 2 ? 4 : 2));
        REQUIRE(slot.values.size() == size_t(spaces[i]->NumLocal()));
        for (DNDS::index row = 0; row < spaces[i]->NumLocal(); ++row)
        {
            const double id = 10000 * i + spaces[i]->LocalToGlobal(row);
            CHECK(slot.values[row] == std::array<double, 4>{id, -id, id + 1, id + 2});
        }
    }
    // Explicit lookup can request a different subset and ordering from a
    // published ghost list. Exercise repeated keys, send-only ranks and
    // one slot absent on every member in this round.
    using Halo = G::Setup::EntityHaloBatch;
    std::vector<Halo::IndexLookup> requests(4);
    std::array<std::vector<DNDS::index>, 3> ownedKeys, pulls;
    std::vector<DNDS::index> expected;
    for (int i = 0; i < 3; ++i)
        if (spaces[i])
        {
            const auto &space = *spaces[i];
            for (DNDS::index row = 0; row < space.NumOwned(); ++row)
                ownedKeys[i].push_back(10000 * i + space.LocalToGlobal(row));
            if (world.rank || world.size == 1)
                pulls[i] = {space.NumGlobal() - 1, 0, space.NumGlobal() - 1};
            for (auto g : pulls[i])
                expected.push_back(10000 * i + g);
            requests[i] = {std::cref(space), communicators[i], std::cref(ownedKeys[i]), std::cref(pulls[i])};
        }
    auto lookup = Halo::BeginLookup(control, requests);
    for (auto &input : ownedKeys)
        input.clear();
    for (auto &keys : pulls)
        keys.clear();
    const auto replies = lookup.Wait();
    REQUIRE(replies.RowCount() == expected.size());
    const auto read = replies.Read();
    for (size_t i = 0; i < expected.size(); ++i)
        CHECK(read.View()(i, 0) == expected[i]);
    fields.clear();
    for (auto &space : spaces)
        space.reset();
    for (auto &comm : communicators)
        if (comm != MPI_COMM_NULL)
            MPI_Comm_free(&comm);
}

static NativeFixture MappedFixture(const DNDS::MPIInfo &mpi)
{
    const auto nr = DNDS::EvenSplitRange(mpi.rank, mpi.size, 8), br = DNDS::EvenSplitRange(mpi.rank, mpi.size, 6);
    const auto nodes = G::EntitySpace::CreateOwned(G::EntityKind::Node, mpi, nr.second - nr.first);
    const auto cells = nodes.CreateSibling(G::EntityKind::Cell, mpi.rank == 0 ? 1 : 0);
    const auto boundaries = nodes.CreateSibling(G::EntityKind::Bnd, br.second - br.first);
    auto cones = R::BuildArrayRows<DNDS::index>(size_t(cells.NumOwned()), [](size_t)
                                                { return size_t(8); }, [](size_t, auto row)
                                                {for (size_t i=0;i<8;++i) row[i]=DNDS::index(i); }, 8);
    auto bcones = R::BuildArrayRows<DNDS::index>(size_t(boundaries.NumOwned()), [](size_t)
                                                 { return size_t(4); }, [&](size_t row, auto out)
                                                 {
            G::Elem::Element cell{G::Elem::Hex8};
            const std::array<DNDS::index,8> ids{0,1,2,3,4,5,6,7};
            std::array<DNDS::index,4> face{};cell.ExtractFaceNodes(int(br.first+DNDS::index(row)),ids,face);
            std::copy(face.begin(),face.end(),out.begin()); }, 4);
    const auto reference = G::Elem::GetStandardCoord(G::Elem::Hex8);
    auto coordinates = R::BuildArrayRows<double>(size_t(nodes.NumOwned()), [](size_t)
                                                 { return size_t(3); }, [&](size_t row, auto out)
                                                 {
            const auto node=nr.first+DNDS::index(row);
            for (int axis=0;axis<3;++axis) out[size_t(axis)]=.5+.25*reference(axis,node);
            out[0]+=(out[1]-.5)*(out[2]-.5)/8; }, 3);
    auto cellInfo = R::BuildArrayRows<G::ElemInfo>(size_t(cells.NumOwned()), [](size_t)
                                                   { return size_t(1); }, [](size_t, auto out)
                                                   { out[0] = G::ElemInfo{G::Elem::Hex8, G::INTERNAL_ZONE}; }, 1);
    auto bndInfo = R::BuildArrayRows<G::ElemInfo>(size_t(boundaries.NumOwned()), [](size_t)
                                                  { return size_t(1); }, [](size_t, auto out)
                                                  { out[0] = G::ElemInfo{G::Elem::Quad4, G::BC_ID_DEFAULT_FAR}; }, 1);
    G::NativeMeshInput input{mpi, 3, cells, nodes, boundaries, cones, bcones, coordinates, cellInfo, bndInfo, {}};
    for (const auto &space : {nodes, cells, boundaries})
        input.ids.emplace(space.Kind(), R::BuildArrayRows<DNDS::index>(size_t(space.NumOwned()), [](size_t)
                                                                       { return size_t(1); }, [&](size_t row, auto out)
                                                                       { out[0] = 100 + space.LocalToGlobal(DNDS::index(row)); }, 1));
    auto state = G::ConstructNativeMesh(std::move(input));
    state = G::PrepareNativeMeshTopology(*state, mpi, true, false);
    return WithFields(G::UnstructuredMesh::FromNative(mpi, std::move(state)));
}

static O::ForegroundSnapshot Capture(const NativeFixture &fixture)
{
    return O::ForegroundSnapshot::Capture(*fixture.mesh, 0, *fixture.fields.Get<double>(*fixture.mesh, "distance"),
                                          *fixture.fields.Get<double>(*fixture.mesh, "error"), 1);
}

static void CheckFields(const NativeFixture &fixture)
{
    const auto cells = fixture.mesh->Entities(G::EntityKind::Cell), nodes = fixture.mesh->Entities(G::EntityKind::Node);
    const auto field = fixture.fields.Get<double>(*fixture.mesh, "state"), nodal = fixture.fields.Get<double>(*fixture.mesh, "distance");
    CHECK(field->UntypedValues(cells).Layout().Stride() == 7);
    CHECK(nodal->UntypedValues(nodes).Layout().Stride() == 5);
    const auto values = field->Read(cells), distance = nodal->Read(nodes);
    for (DNDS::index row = 0; row < cells.NumOwned(); ++row)
    {
        const auto id = fixture.mesh->OriginalEntityId(G::EntityKind::Cell, row);
        CHECK(values.View()(size_t(row), 0) == double(id / 4294967296LL));
        CHECK(values.View()(size_t(row), 1) == 4294967296. + double(id % 4294967296LL));
        CHECK(values.View()(size_t(row), 2) == 8589934592.);
    }
    for (DNDS::index row = 0; row < nodes.NumOwned(); ++row)
    {
        CHECK(distance.View()(size_t(row), 0) == double(fixture.mesh->OriginalEntityId(G::EntityKind::Node, row)) / 128);
        CHECK(distance.View()(size_t(row), 1) == .125);
    }
}

TEST_CASE("Partition policy never hides a hard violation behind cadence or a migration budget")
{
    O::PartitionPolicy policy;
    policy.cadence = 10;
    policy.cooldown = 5;
    O::PlacementMetrics current, candidate;
    current.imbalance = .3;
    current.rho = .4;
    candidate.imbalance = .04;
    candidate.rho = .08;
    CHECK(policy.Decide(current, candidate, {1, 2, 3}, 3, 2).action == O::PartitionAction::Repartition);
    policy.maximumMovedEntities = 5;
    CHECK(policy.Decide(current, candidate, {1, 2, 3}, 3, 2).action == O::PartitionAction::Reject);
    policy.hardLoad = policy.hardLocality = false;
    const auto soft = policy.Decide(current, candidate, {1, 2, 3}, 3, 2);
    CHECK(soft.action == O::PartitionAction::Retain);
    CHECK(soft.degraded);
    CHECK(soft.reason == O::PartitionReason::DeferredSoftTarget);
    policy = {};
    candidate.imbalance = .2;
    CHECK(policy.Decide(current, candidate, {}, 1).reason == O::PartitionReason::CandidateMissesHardTarget);
    CHECK_THROWS(policy.Decide(current, candidate, {}, 1, 2));
    policy.cadence = 0;
    CHECK_THROWS(policy.Validate());
}

static O::MaterialCell AnchorQuad(DNDS::index id, double x, double y)
{
    constexpr double r = 1. / 16;
    O::MaterialCell cell;
    cell.persistentId = id;
    cell.type = G::Elem::Quad4;
    cell.coordinates = {x - r, y - r, 0, x + r, y - r, 0, x + r, y + r, 0, x - r, y + r, 0};
    return cell;
}

TEST_CASE("Unified partition anchors use continuous node means and only true SFC ties")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    auto corner = AnchorQuad(1, .5, .75), solid = AnchorQuad(4, .875, .875);
    corner.role = solid.role = O::MaterialRole::Solid;
    auto nearFace = AnchorQuad(2, .5, .125);
    // The exact mean lies 1/4 ulp above .5 even though rounding it to double gives .5.
    nearFace.coordinates[3] = std::nextafter(nearFace.coordinates[3], 1.);
    std::vector<O::MaterialCell> cells;
    for (const auto &cell : {AnchorQuad(0, .375, .375), corner, nearFace, AnchorQuad(3, .75, .375), solid})
        if (cell.persistentId % world.size == world.rank)
            cells.push_back(cell);
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
        for (unsigned height : {2u, 8u})
        {
            const auto tree = D::DistributedDyadicTree<2>::Uniform(context, height, 2, order);
            const auto assembly = O::Assembly<2>::Prepare(O::SpatialOverlay<2>::Build(tree, {}, cells, {0}, 1), {{0}});
            const auto proposal = O::UnifiedPartition<2>::Prepare(assembly);
            const D::SfcPartition directory(proposal.Cuts(), tree.Topology().RootEnd());
            // Enumerate the geometrically incident level-two leaves independently of overlay hits.
            const auto code = [&](unsigned x, unsigned y)
            {
                const unsigned side = 1u << (height - 2);
                return tree.Codec().Interval({{x * side, y * side}, 2}).begin;
            };
            const std::array<uint64_t, 5> expected{code(1, 1), std::min({code(1, 2), code(2, 2), code(1, 3), code(2, 3)}),
                                                   code(2, 0), std::min(code(2, 1), code(3, 1)), code(3, 3)};
            for (size_t row = 0; row < cells.size(); ++row)
            {
                const auto anchor = expected.at(size_t(cells[row].persistentId));
                CHECK(proposal.OwnedAnchorCodes().at(row) == anchor);
                CHECK(proposal.OwnedTargetRanks().at(row) == directory.Owner(anchor));
            }
        }
}

TEST_CASE("Unified partition resolves a posed hanging-node tie in a rotated Cartesian root")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    G::Cartesian::CartesianRoot<2> root;
    root.origin = {2, 0};
    root.axes = {{{0, -1}, {1, 0}}};
    root.side = 2;
    G::ElementsGeometry::RigidCayleyPath path;
    path.dimension = 2;
    path.translation[1] = -.5;
    const auto pose = G::ElementsGeometry::RigidPose::At(path, 1);
    std::vector<O::MaterialCell> cells;
    if (world.rank == world.size - 1)
        cells.push_back(AnchorQuad(0, 1.5, 1.5));
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        auto tree = D::DistributedDyadicTree<2>::Uniform(context, 8, 1, order);
        const auto lowerLeft = tree.Topology().Child(tree.Topology().Root(), 0);
        std::vector<uint8_t> refine(size_t(tree.OwnedCount()));
        for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
            refine[size_t(row)] = tree.OwnedNode(row) == lowerLeft;
        tree = tree.RefineOwned(refine);
        const auto overlay = O::SpatialOverlay<2>::Build(tree, root, cells, {0}, 1, {pose});
        const auto proposal = O::UnifiedPartition<2>::Prepare(O::Assembly<2>::Prepare(overlay, {{0}}));
        // Posed world mean (1.5, 1) maps to (.5, .25), touching two fine leaves and one coarse leaf.
        const auto &topology = tree.Topology();
        const auto code = [&](const auto &key)
        { return tree.Codec().Interval(key).begin; };
        const auto expected = std::min({code(topology.Child(lowerLeft, 1)), code(topology.Child(lowerLeft, 3)),
                                        code(topology.Child(topology.Root(), 1))});
        if (!cells.empty())
            CHECK(proposal.OwnedAnchorCodes().at(0) == expected);
    }
}

TEST_CASE("Unified partition anchors a tetrahedron by node mean across an octree corner")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    const auto tree = D::DistributedDyadicTree<3>::Uniform(context, 2, 2, D::SfcOrdering::Hilbert);
    std::vector<O::MaterialCell> cells;
    if (world.rank == 0)
    {
        // Each component of the mean is 31/64, while the AABB center is at 34/64.
        constexpr double lo = 7. / 16, hi = 10. / 16;
        O::MaterialCell tet;
        tet.type = G::Elem::Tet4;
        tet.persistentId = 0;
        tet.coordinates = {lo, lo, lo, hi, lo, lo, lo, hi, lo, lo, lo, hi};
        cells.push_back(tet);
    }
    const auto assembly = O::Assembly<3>::Prepare(O::SpatialOverlay<3>::Build(tree, {}, cells, {0}, 1), {{0}});
    const auto proposal = O::UnifiedPartition<3>::Prepare(assembly);
    if (!cells.empty())
        CHECK(proposal.OwnedAnchorCodes().at(0) == tree.Codec().Interval({{1, 1, 1}, 2}).begin);
}

TEST_CASE("Unified curve proposal predicts actual native mesh and field redistribution")
{
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        auto fixture = Fixture(world);
        const auto snapshot = Capture(fixture);
        const auto context = R::CommunicationContext::Duplicate(world.comm);
        const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 7, 4, order);
        const O::AssemblyMargins margins{{1. / 256, 1. / 256}, 1. / 512, 1. / 256, 4096};
        auto material = snapshot.cells;
        if (world.rank == world.size - 1)
            for (int part = 0; part < 2; ++part)
            {
                O::MaterialCell solid;
                solid.body = 1;
                solid.role = O::MaterialRole::Solid;
                solid.type = G::Elem::Tri3;
                solid.persistentId = 999 + part;
                const G::tPoint a{.90625, .40625, 0}, b{.953125, .40625, 0}, c{.953125, .453125, 0}, d{.90625, .453125, 0};
                const std::array<G::tPoint, 3> points{a, part ? c : b, part ? d : c};
                for (size_t j = 0; j < 3; ++j)
                    for (size_t k = 0; k < 3; ++k)
                        solid.coordinates[3 * j + k] = points[j][k];
                material.push_back(solid);
            }
        const std::vector<double> padding{margins.SupportRadius(0), margins.SupportRadius(1)};
        const auto initial = O::Assembly<2>::Prepare(O::SpatialOverlay<2>::Build(tree, {}, material, padding, 1), margins);
        // Independent small test oracle only. Nearby foreign solid reservation
        // can legitimately remove FG cells; repartition must preserve each ID's
        // decision, rather than make every FG cell active.
        std::array<int, 32> initialActivity{};
        {
            const auto read = initial.ReadForegroundActive();
            for (size_t row = 0; row < snapshot.cells.size(); ++row)
                initialActivity[size_t(snapshot.cells[row].persistentId - 100)] = read.View()(row, 0);
        }
        DNDS::MPI::AllreduceInPlace<DNDS::MPI::Reduction::Sum>(initialActivity, world.comm);
        O::PartitionWeights weights;
        // Break the centered fixture's symmetry on the second pass to
        // guarantee real BG migration for every multi-rank run.
        if (order == D::SfcOrdering::Hilbert)
            weights.solidBase = 1000000;
        const auto proposal = O::UnifiedPartition<2>::Prepare(initial, weights);
        if (order == D::SfcOrdering::Hilbert && world.size > 1)
            REQUIRE(proposal.Cuts() != tree.Directory().Cuts());
        const auto activeFG = weights.foregroundBase + weights.foregroundActive;
        const auto activeBG = weights.backgroundBase + weights.backgroundActive;
        CHECK(activeBG == .75 * activeFG);
        CHECK(weights.backgroundBase / activeBG == weights.foregroundBase / activeFG);
        int nActiveBG = 0;
        {
            const auto bg = initial.ReadBackgroundActive();
            for (size_t row = 0; row < size_t(tree.OwnedCount()); ++row)
                nActiveBG += bg.View()(row, 0);
        }
        DNDS::MPI::AllreduceInPlace<DNDS::MPI::Reduction::Sum>(DNDS::MPI::ContiguousView<int>{&nActiveBG, 1}, world.comm);
        const auto nActiveFG = std::accumulate(initialActivity.begin(), initialActivity.end(), 0);
        const auto &placement = proposal.Current();
        const auto measuredOnly = O::UnifiedPartition<2>::Prepare(proposal.Source(), weights, true, D::CutRule::NearestPrefix,
                                                                  [](const auto &)
                                                                  { return false; });
        CHECK_FALSE(measuredOnly.HasCandidate());
        CHECK_THROWS(measuredOnly.Candidate());
        CHECK_THROWS(measuredOnly.Migration());
        CHECK_THROWS(measuredOnly.LeafWeights());
        CHECK_THROWS(O::NativeForegroundTargets(measuredOnly, snapshot));
        CHECK(measuredOnly.Current().rankWork == placement.rankWork);
        CHECK(measuredOnly.Current().rho == placement.rho);
        CHECK(measuredOnly.Current().rhoAnchor == placement.rhoAnchor);
        CHECK(measuredOnly.Counters().anchorWeights.issuedRows == 0);
        CHECK(measuredOnly.Counters().candidateSeconds == 0);
        CHECK(measuredOnly.Cuts().empty());
        const auto expected = nActiveFG * activeFG + (32 - nActiveFG) * weights.foregroundBase +
                              nActiveBG * activeBG + (256 - nActiveBG) * weights.backgroundBase +
                              2 * weights.solidBase + placement.foregroundIncidences * weights.foregroundIncidence +
                              placement.solidIncidences * weights.solidIncidence;
        CHECK(std::accumulate(placement.rankWork.begin(), placement.rankWork.end(), 0.) == expected);
        const auto uniform = O::UnifiedPartition<2>::Prepare(initial, {1, 0, 1, 0, 1, 0, 0}, false);
        const auto &counts = uniform.Current().rankWork;
        CHECK(std::accumulate(counts.begin(), counts.end(), 0.) == 256 + 32 + 2);
        O::PartitionPolicy policy;
        policy.hardLoad = policy.hardLocality = false;
        CHECK(proposal.Decide(policy, 0, {}, true).action == O::PartitionAction::Repartition);
        const auto targets = O::NativeForegroundTargets(proposal, snapshot);
        const auto sourcePublication = fixture.mesh->CurrentNativeState();
        const std::vector<O::NativeMigrationInput> inputs{{0, fixture.mesh, fixture.fields, targets}};
        // Reject once with counts in flight, then after both real payloads
        // have started. Retrying on the same context must remain possible.
        auto wrong = targets;
        if (world.rank == 0)
            wrong.push_back(-1);
        CHECK_THROWS(O::UnifiedMigration<2>::Prepare(context, proposal, {{0, fixture.mesh, fixture.fields, wrong}}, 1, true));
        CHECK_THROWS(O::UnifiedMigration<2>::Prepare(context, proposal, inputs, 1, true, [](std::string_view phase)
                                                     {
            if (world.rank == 0 && phase == "cloned")
                throw std::runtime_error("rejected with pending placement"); }));
        CHECK(fixture.mesh->CurrentNativeState() == sourcePublication);
        CheckFields(fixture);
        auto joined = [&]
        {
            const TracePlacement probe(context->Communicator());
            auto result = O::UnifiedMigration<2>::Prepare(context, proposal, inputs, 1, true, [](std::string_view phase)
                                                          {
                if (phase == "cloned")
                    placementTrace.captured = true; });
            CHECK(placementTrace.captured);
            CHECK(placementTrace.membershipInFlight);
            CHECK(placementTrace.width == 1 + int(bool(result.leaves)));
            const int starts = int(result.solidMigration.issuedRows > 0) + int(!result.solid.empty()) +
                               int(result.backgroundMigration.issuedRows > 0) + int(result.leaves && result.tree.OwnedCount());
            CHECK(placementTrace.starts == starts);
            CHECK(placementTrace.earlyWaits == 0);
            return result;
        }();
        REQUIRE(joined.foreground.size() == 1);
        REQUIRE(joined.cells.size() == 1);
        auto &migrated = joined.foreground.front();
        CHECK(joined.cells.front().SourceRows() == fixture.mesh->NumCell());
        CHECK(joined.cells.front().DestinationRows() == migrated.mesh->NumCell());
        CHECK(fixture.mesh->CurrentNativeState() == sourcePublication);
        CHECK(migrated.movedCells == proposal.Migration().foreground);
        CheckFields(fixture);
        NativeFixture next{migrated.mesh, std::move(migrated.fields)};
        CheckFields(next);
        const auto nextSnapshot = Capture(next);
        auto nextMaterial = nextSnapshot.cells;
        G::Setup::ExchangeCounters solidCost, treeCost;
        const auto nextSolid = proposal.MigrateSolid(&solidCost);
        REQUIRE(nextSolid.size() == joined.solid.size());
        for (size_t i = 0; i < nextSolid.size(); ++i)
            CHECK(O::MaterialPayload::EncodeSolid(nextSolid[i]) == O::MaterialPayload::EncodeSolid(joined.solid[i]));
        CHECK(joined.solidMigration.issuedRows == solidCost.issuedRows);
        CHECK(joined.solidMigration.sentBytes == solidCost.sentBytes);
        CHECK(joined.solidMigration.receivedBytes == solidCost.receivedBytes);
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(nextSolid.size()), world.comm) == 2);
        for (const auto &cell : nextSolid)
        {
            CHECK(cell.body == 1);
            CHECK(cell.persistentId >= 999);
            CHECK(cell.persistentId <= 1000);
        }
        nextMaterial.insert(nextMaterial.end(), nextSolid.begin(), nextSolid.end());
        std::optional<R::RowTransferPlan> route;
        const auto nextTree = tree.Repartition(proposal.Cuts(), &route, &treeCost);
        REQUIRE(bool(joined.leaves) == bool(route));
        CHECK(joined.tree.Directory().Cuts() == nextTree.Directory().Cuts());
        CHECK(joined.tree.Generation() == nextTree.Generation());
        REQUIRE(joined.tree.OwnedCount() == nextTree.OwnedCount());
        for (DNDS::index row = 0; row < nextTree.OwnedCount(); ++row)
            CHECK(joined.tree.OwnedNode(row) == nextTree.OwnedNode(row));
        CHECK(joined.backgroundMigration.issuedRows == treeCost.issuedRows);
        CHECK(joined.backgroundMigration.sentBytes == treeCost.sentBytes);
        CHECK(joined.backgroundMigration.receivedBytes == treeCost.receivedBytes);
        if (route)
        {
            CHECK(joined.leaves->SendRows() == route->SendRows());
            CHECK(joined.leaves->ReceiveRows() == route->ReceiveRows());
        }
        else
            CHECK(joined.tree.PublicationIdentity() == tree.PublicationIdentity());
        const auto rebuilt = O::Assembly<2>::Prepare(O::SpatialOverlay<2>::Build(nextTree, {}, nextMaterial, padding, 2), margins);
        const auto measured = O::UnifiedPartition<2>::Prepare(rebuilt, weights, false);
        CHECK(measured.Current().rankWork == proposal.Candidate().rankWork);
        CHECK(measured.Current().foregroundIncidences == proposal.Current().foregroundIncidences);
        CHECK(measured.Current().remoteForegroundIncidences == proposal.Candidate().remoteForegroundIncidences);
        CHECK(measured.Current().rho == measured.Current().rhoAnchor);
        CHECK(measured.Current().solidIncidences > 0);
        CHECK(measured.Current().solidIncidences == proposal.Current().solidIncidences);
        CHECK_THROWS(proposal.ValidateFor(rebuilt));
        const auto fg = rebuilt.ReadForegroundActive();
        for (size_t row = 0; row < nextSnapshot.cells.size(); ++row)
            CHECK(fg.View()(row, 0) == initialActivity[size_t(nextSnapshot.cells[row].persistentId - 100)]);
        if (route)
        {
            R::Array<uint8_t> old = R::BuildArrayRows<uint8_t>(size_t(tree.OwnedCount()), [](size_t)
                                                               { return size_t(1); }, [&](size_t row, auto out)
                                                               {const auto r = initial.ReadBackgroundActive();out[0]=r.View()(row,0); }, 1);
            R::PayloadPlan payload(*route, old.Layout(), R::ElementSchema::Arithmetic<uint8_t>());
            R::Array<uint8_t> moved(payload.DestinationLayout());
            auto binding = payload.Bind(old, moved);
            auto op = binding.Begin();
            op.Wait();
            const auto a = moved.Read(), b = rebuilt.ReadBackgroundActive();
            for (size_t row = 0; row < size_t(nextTree.OwnedCount()); ++row)
                CHECK(a.View()(row, 0) == b.View()(row, 0));
        }
    }
}

TEST_CASE("SFC redistribution preserves live foreground transfers on the shared mesh context")
{
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        const auto context = R::CommunicationContext::Duplicate(world.comm);
        auto fixture = Fixture(world, context);
        const auto shared = fixture.mesh->PreparationCommunication();
        REQUIRE(shared);
        const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 7, 4, order);
        const auto snapshot = Capture(fixture);
        const auto overlay = O::SpatialOverlay<2>::Build(tree, {}, snapshot.cells, {0}, 1);
        const auto proposal = O::UnifiedPartition<2>::Prepare(O::Assembly<2>::Prepare(overlay, {{0}}));
        const auto targets = O::NativeForegroundTargets(proposal, snapshot);

        // The accepted solver can reuse its persistent bindings until the
        // candidate mesh is published. Keep a real exchange alive across it.
        const int donor = (world.rank + 1) % world.size;
        R::RowTransferPlan route(shared, 1, 1, {{donor, 0, 0}});
        R::Array<double> send(R::RowLayout::Dense(1, 1)), receive(R::RowLayout::Dense(1, 1));
        R::PayloadPlan payload(route, send.Layout(), R::ElementSchema::Arithmetic<double>());
        const auto binding = payload.Bind(send, receive, R::TransferTransport::Direct,
                                          {R::TransferMode::Persistent, shared, 1});
        const auto checkExchange = [&](int offset)
        {
            send.Write().View()(0, 0) = world.rank + offset;
            binding.Begin().Wait();
            CHECK(receive.Read().View()(0, 0) == donor + offset);
        };
        checkExchange(10);
        // Other retired transfers need not release their leases in lockstep.
        const auto held = world.rank == 0 ? shared->Reserve(2) : nullptr;
        auto joined = O::UnifiedMigration<2>::Prepare(context, proposal, {{0, fixture.mesh, fixture.fields, targets}}, 1, false);
        CHECK(joined.cells.empty());
        auto &migrated = joined.foreground.front();
        CHECK(migrated.movedCells == proposal.Migration().foreground);
        if (world.size > 1)
            CHECK(migrated.movedCells > 0);
        CheckFields(fixture);
        CheckFields({migrated.mesh, migrated.fields});
        checkExchange(20);
    }
}

TEST_CASE("Overset recuts keep each retained face with an incident cell")
{
    if (world.size < 2)
        return;
    const auto coupling = R::CommunicationContext::Duplicate(world.comm);
    auto fixture = Fixture(world, coupling);
    const auto original = fixture.mesh->Entities(G::EntityKind::Face);
    REQUIRE(original.NumGlobal() == 56);
    std::vector<DNDS::index> ids(56);
    if (world.rank == 0)
    {
        REQUIRE(original.NumOwned() == 56);
        for (DNDS::index i = 0; i < 56; ++i)
            ids[i] = fixture.mesh->OriginalEntityId(G::EntityKind::Face, i);
    }
    MPI_Bcast(ids.data(), 56, DNDS::DNDS_MPI_INDEX, 0, world.comm);
    std::sort(ids.begin(), ids.end());
    for (bool split : {false, true})
    {
        std::vector<int> targets(size_t(fixture.mesh->NumCell()), 1);
        if (split)
            for (size_t i = 0; i < targets.size(); ++i)
                targets[i] = int((i / 2) % size_t(world.size));
        auto migrated = O::PrepareNativeMigration(coupling, 0, fixture.mesh, fixture.fields, targets);
        auto &mesh = *migrated.mesh;
        auto read = mesh.AcquireRead(G::MeshReadRequirements::CellFlux());
        const auto view = read.HostView();
        std::vector<int> seen(ids.size());
        for (DNDS::index f = 0; f < mesh.NumFace(); ++f)
        {
            bool local = false;
            for (auto c : view.FaceCells(f))
                local |= c >= 0 && c < mesh.NumCell();
            CHECK(local);
            auto id = mesh.OriginalEntityId(G::EntityKind::Face, f);
            auto pos = std::lower_bound(ids.begin(), ids.end(), id);
            if (pos != ids.end() && *pos == id)
                ++seen[size_t(pos - ids.begin())];
        }
        DNDS::MPI::AllreduceInPlace<DNDS::MPI::Reduction::Sum>(DNDS::MPI::ContiguousView<int>{seen.data(), seen.size()}, world.comm);
        CHECK(seen == std::vector<int>(56, 1));
        if (!split)
        {
            CHECK(mesh.Entities(G::EntityKind::Cell).NumLocal() == (world.rank == 1 ? 32 : 0));
            CHECK(mesh.Entities(G::EntityKind::Face).NumLocal() == (world.rank == 1 ? 56 : 0));
        }
        CheckFields({migrated.mesh, migrated.fields});
        CheckFields(fixture);
    }
}

TEST_CASE("Two distributed recuts use independent leader maps and preserve both face closures")
{
    if (world.size < 2)
        return;
    const auto coupling = R::CommunicationContext::Duplicate(world.comm);
    auto a = Fixture(world, coupling), b = Fixture(world, coupling);
    std::vector<int> split(size_t(a.mesh->NumCell()));
    for (size_t i = 0; i < split.size(); ++i)
        split[i] = int(i % world.size);
    const auto first = O::PrepareNativeMigrations(coupling, {{0, a.mesh, a.fields, split}, {1, b.mesh, b.fields, split}});
    REQUIRE(first.size() == 2);
    std::vector<int> left(size_t(first[0].mesh->NumCell()), 0);
    std::vector<int> right(size_t(first[1].mesh->NumCell()), world.size - 1);
    const auto second = O::PrepareNativeMigrations(coupling, {{0, first[0].mesh, first[0].fields, left},
                                                              {1, first[1].mesh, first[1].fields, right}});
    REQUIRE(second.size() == 2);
    for (size_t i = 0; i < second.size(); ++i)
    {
        const bool owner = world.rank == (i ? world.size - 1 : 0);
        const auto &mesh = *second[i].mesh;
        CHECK(mesh.Entities(G::EntityKind::Cell).NumLocal() == (owner ? 32 : 0));
        CHECK(mesh.Entities(G::EntityKind::Face).NumLocal() == (owner ? 56 : 0));
        CheckFields({first[i].mesh, first[i].fields});
        CheckFields({second[i].mesh, second[i].fields});
    }
}

TEST_CASE("Foreground routes retain reversed disjoint groups with empty members across opposing recuts")
{
    const auto coupling = R::CommunicationContext::Duplicate(world.comm);
    MPI_Comm comm[2] = {MPI_COMM_NULL, MPI_COMM_NULL};
    for (int b = 0; b < 2; ++b)
    {
        // On four ranks use disjoint {2,0}, {3,1}. Extra ranks only serve
        // coupling operations. On two ranks include a single-rank body.
        const bool member = world.size < 4 ? (b == 0 || world.rank == 0) : (world.rank == b || world.rank == b + 2);
        MPI_Comm_split(world.comm, member ? 0 : MPI_UNDEFINED, -world.rank, &comm[b]);
    }
    {
        NativeFixture current[2];
        for (int b = 0; b < 2; ++b)
            if (comm[b] != MPI_COMM_NULL)
                current[b] = Fixture(DNDS::MPIInfo(comm[b]));
        for (int phase = 0; phase < 2; ++phase)
        {
            std::vector<O::NativeMigrationInput> slots;
            std::vector<int> targets[2];
            for (int b = 0; b < 2; ++b)
            {
                if (const auto &mesh = current[b].mesh)
                    for (DNDS::index row = 0; row < mesh->NumCell(); ++row)
                    {
                        const auto id = mesh->OriginalEntityId(G::EntityKind::Cell, row);
                        const int low = world.size < 4 ? 0 : b;
                        const int high = world.size < 4 ? (b ? 0 : world.size - 1) : b + 2;
                        targets[b].push_back((id + phase) % 2 ? low : high);
                    }
                slots.push_back({uint64_t(b), current[b].mesh, current[b].fields, targets[b]});
            }
            std::vector<R::RowTransferPlan> routes;
            const auto moved = O::PrepareNativeMigrations(coupling, slots, {}, 1, std::ref(routes));
            REQUIRE(routes.size() == 2);
            std::vector<O::MaterialCell> from(1), to(2);
            from[0].role = to[0].role = to[1].role = O::MaterialRole::Solid;
            const auto append = [](auto &cells, const auto &mesh, int b)
            {
                if (!mesh)
                    return;
                for (DNDS::index i = 0; i < mesh->NumCell(); ++i)
                {
                    auto &cell = cells.emplace_back();
                    cell.body = uint32_t(b);
                    cell.persistentId = mesh->OriginalEntityId(G::EntityKind::Cell, i);
                }
            };
            for (int b = 0; b < 2; ++b)
            {
                append(from, current[b].mesh, b);
                append(to, moved[b].mesh, b);
            }
            const auto flags = [](const auto &cells, int step)
            {
                return R::BuildArrayRows<uint8_t>(cells.size(), [](size_t)
                                                  { return 1; }, [&](size_t i, auto row)
                                                  { row[0] = (cells[i].persistentId + cells[i].body + step) % 3 == 0; }, 1);
            };
            const auto before = flags(from, 0), after = flags(to, 1);
            const auto begin = [&]
            { return O::HandoffDetail::ForegroundRound::Submit(coupling, 2, from, before.Read(), to, after.Read(), routes); };
            // Checked rejection with a fully posted payload must release
            // all requests before retry on this same coupling namespace.
            if (!phase)
            {
                const TraceHandoff probe(coupling->Communicator());
                CHECK_THROWS([&]
                             {
                    auto pending = begin();
                    coupling->LocalStage([&]
                                         { DNDS_check_throw_info(world.rank != 0, "reject background overlap"); }); }());
                if (from.size() > 1 || to.size() > 2)
                    CHECK(handoffTrace.retired);
            }
            const auto changes = begin().Wait();
            for (int b = 0; b < 2; ++b)
            {
                const auto &change = changes[b];
                const auto &old = current[b].mesh;
                const auto &next = moved[b].mesh;
                CHECK(change.route.SourceRows() == (old ? old->NumCell() : 0));
                CHECK(change.route.DestinationRows() == (next ? next->NumCell() : 0));
                std::vector<DNDS::index> gains, losses;
                if (old)
                {
                    for (DNDS::index i = 0; i < old->NumCell(); ++i)
                        if ((old->OriginalEntityId(G::EntityKind::Cell, i) + b) % 3 == 0)
                            losses.push_back(i);
                    for (DNDS::index i = 0; i < next->NumCell(); ++i)
                        if ((next->OriginalEntityId(G::EntityKind::Cell, i) + b + 1) % 3 == 0)
                            gains.push_back(i);
                    CheckFields({next, moved[b].fields});
                }
                CHECK(change.gained == gains);
                CHECK(change.lost == losses);
                current[b] = {next, moved[b].fields};
            }
        }
    }
    for (auto &group : comm)
        if (group != MPI_COMM_NULL)
            MPI_Comm_free(&group);
}

TEST_CASE("Native migration checks every schema and reserves all destinations before publication")
{
    using Transition = G::PreparedMeshTransition;
    NativeFixture a = Fixture(world), b = Fixture(world);
    auto fieldsA = a.fields.Register(), fieldsB = b.fields.Register();
    G::MeshTransitionHandle first(a.mesh), second(b.mesh);
    G::ReorderInput map;
    map.explicitMaps.push_back({G::EntityKind::Cell, std::vector<DNDS::MPI_int>(size_t(a.mesh->NumCell()), (world.rank + 1) % world.size)});
    REQUIRE(a.mesh->NumCell() == b.mesh->NumCell());
    REQUIRE_FALSE(fieldsB.empty());
    std::vector<std::optional<Transition::Request>> requests{
        Transition::Request{first, map, fieldsA, 1}, Transition::Request{second, map, fieldsB, 1}};
    if (world.size > 1)
    {
        const auto original = fieldsB[0].name;
        if (world.rank == 0)
            fieldsB[0].name[0] = 'X';
        CHECK_THROWS(Transition::PrepareBatch(world, requests));
        fieldsB[0].name = original;
        if (world.rank == 0)
            requests[1]->ghostLayers = 2;
        CHECK_THROWS(Transition::PrepareBatch(world, requests));
        requests[1]->ghostLayers = 1;
    }
    auto batch = Transition::PrepareBatch(world, requests);
    // Expire only the second target on a single member. Even the first
    // mesh and all registered slots must still refer to their old spaces.
    if (world.rank == 0)
        second = G::MeshTransitionHandle(b.mesh);
    CHECK_THROWS(Transition::PublishBatch(world, batch));
    CHECK(first.Get() == a.mesh);
    CHECK(second.Get() == b.mesh);
    CheckFields(a);
    CheckFields(b);
}

TEST_CASE("A failed first migration still serves overlapping and disjoint memberships")
{
    if (world.size < 2)
        return;
    const auto coupling = R::CommunicationContext::Duplicate(world.comm);
    MPI_Comm comm[2] = {MPI_COMM_NULL, MPI_COMM_NULL};
    for (bool overlap : {false, true})
    {
        const bool member[] = {world.rank == 0, world.rank == 1 || (overlap && world.rank == 0)};
        for (int d = 0; d < 2; ++d)
            MPI_Comm_split(world.comm, member[d] ? 0 : MPI_UNDEFINED, -world.rank, &comm[d]);
        {
            NativeFixture fixtures[2];
            std::vector<int> targets[2];
            std::vector<O::NativeMigrationInput> rows;
            for (int d = 0; d < 2; ++d)
            {
                if (member[d])
                {
                    fixtures[d] = Fixture(DNDS::MPIInfo(comm[d]));
                    targets[d].assign(size_t(fixtures[d].mesh->NumCell()), d);
                }
                rows.push_back({uint64_t(7 + d), fixtures[d].mesh, fixtures[d].fields, targets[d]});
            }
            int attempts = 0;
            CHECK_THROWS(O::PrepareNativeMigrations(coupling, rows, [&](const char *phase)
                                                    {
                if(std::string(phase)=="reordered")
                {
                    ++attempts;
                    DNDS_check_throw_info(world.rank!=0 || attempts!=1,"injected first group failure");
                } }));
            CHECK(attempts == int(member[0]) + int(member[1]));
            auto output = O::PrepareNativeMigrations(coupling, rows);
            REQUIRE(output.size() == 2);
            CHECK(output[0].domainToCoupling == std::vector<int>{0});
            const std::vector<int> expected = overlap ? std::vector<int>{1, 0} : std::vector<int>{1};
            CHECK(output[1].domainToCoupling == expected);
            for (int d = 0; d < 2; ++d)
            {
                CHECK(bool(output[d].mesh) == member[d]);
                if (member[d])
                {
                    CheckFields(fixtures[d]);
                    CheckFields({output[d].mesh, output[d].fields});
                }
            }
        }
        for (auto &group : comm)
            if (group != MPI_COMM_NULL)
                MPI_Comm_free(&group);
    }
}

TEST_CASE("Native FG migration handles reversed subcommunicators and coherent rejection without source publication")
{
    const bool member = world.size == 1 || world.rank < world.size - 1;
    MPI_Comm domain = MPI_COMM_NULL;
    MPI_Comm_split(world.comm, member ? 0 : MPI_UNDEFINED, world.size - world.rank, &domain);
    {
        const auto coupling = R::CommunicationContext::Duplicate(world.comm);
        NativeFixture fixture;
        if (member)
            fixture = Fixture(DNDS::MPIInfo(domain));
        std::vector<int> targets;
        if (member)
            targets.assign(size_t(fixture.mesh->NumCell()), 0);
        const auto source = member ? fixture.mesh->CurrentNativeState() : nullptr;
        const auto moved = O::PrepareNativeMigration(coupling, 7, fixture.mesh, fixture.fields, targets);
        if (member)
        {
            CHECK(moved.domainToCoupling.front() == (world.size == 1 ? 0 : world.size - 2));
            CheckFields({moved.mesh, moved.fields});
            CheckFields(fixture);
            CHECK(fixture.mesh->CurrentNativeState() == source);
        }
        else
            CHECK_FALSE(moved.mesh);
        CHECK_THROWS(O::PrepareNativeMigration(coupling, 7, fixture.mesh, fixture.fields, targets,
                                               [&](const char *phase)
                                               { if(member && fixture.mesh->mpi.rank==0 && std::string(phase)=="reordered")
                DNDS_check_throw_info(false,"injected failure after private reorder"); }));
        if (member)
        {
            CHECK(fixture.mesh->CurrentNativeState() == source);
            CheckFields(fixture);
        }
        const auto retry = O::PrepareNativeMigration(coupling, 7, fixture.mesh, fixture.fields, targets);
        if (member)
            CheckFields({retry.mesh, retry.fields});
        if (world.size > 1)
        {
            for (auto &rank : targets)
                rank = world.size - 1;
            CHECK_THROWS(O::PrepareNativeMigration(coupling, 7, fixture.mesh, fixture.fields, targets));
        }
    }
    if (domain != MPI_COMM_NULL)
        MPI_Comm_free(&domain);
}

TEST_CASE("Singleton FG failure reaches absent coupling ranks for any exception type")
{
    MPI_Comm domain = MPI_COMM_NULL;
    MPI_Comm_split(world.comm, world.rank == 0 ? 0 : MPI_UNDEFINED, world.rank, &domain);
    {
        const auto coupling = R::CommunicationContext::Duplicate(world.comm);
        NativeFixture fixture;
        std::vector<int> targets;
        if (world.rank == 0)
        {
            fixture = Fixture(DNDS::MPIInfo(domain));
            targets.assign(size_t(fixture.mesh->NumCell()), 0);
        }
        const auto source = fixture.mesh ? fixture.mesh->CurrentNativeState() : nullptr;
        for (bool standard : {true, false})
        {
            bool injected = false;
            const auto checkpoint = [&](const char *phase)
            {
                if (std::string(phase) == "reordered")
                {
                    injected = true;
                    if (standard)
                        throw std::runtime_error("");
                    struct NonstandardFailure
                    {
                    };
                    throw NonstandardFailure{};
                }
            };
            CHECK_THROWS(O::PrepareNativeMigration(coupling, 7, fixture.mesh, fixture.fields, targets, checkpoint));
            CHECK(injected == (world.rank == 0));
            const auto retry = O::PrepareNativeMigration(coupling, 7, fixture.mesh, fixture.fields, targets);
            if (fixture.mesh)
            {
                CHECK(fixture.mesh->CurrentNativeState() == source);
                CheckFields(fixture);
                CheckFields({retry.mesh, retry.fields});
            }
            else
                CHECK_FALSE(retry.mesh);
        }
    }
    if (domain != MPI_COMM_NULL)
        MPI_Comm_free(&domain);
}

TEST_CASE("Pending publication agrees on manager, preparation, operation and consumer mode")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 3, 1, D::SfcOrdering::Morton);
    O::TreeOversetManager<2> manager(context), other(context);
    // NativeMeshTransition starts concurrent payloads at tag one. A
    // coupling context may also own the foreground mesh's row transfers.
    CHECK_NOTHROW(context->Reserve(1));
    CHECK_NOTHROW(context->Reserve(2));
    O::OversetSettings settings;
    settings.partition.loadEnabled = settings.partition.localityEnabled = false;
    const auto source = manager.PrepareInitial(tree, {}, {}, {}, settings, {}, 0, 1).Commit(false);
    const auto otherSource = other.PrepareInitial(tree, {}, {}, {}, settings, {}, 0, 1).Commit(false);
    auto first = manager.PrepareNext({}, 2);
    auto second = manager.PrepareNext({}, 2);
    auto later = manager.PrepareNext({}, 3);
    auto independent = other.PrepareNext({}, 2);
    const auto token = std::make_shared<const int>(42);
    int reads = 0;
    const auto validate = [&]
    {
        const auto current = manager.Current();
        DNDS_check_throw_info(current && current->Publication() == source.Publication(), "invalid source during consumer validation");
        ++reads;
    };
    if (world.size > 1)
    {
        CHECK_THROWS((world.rank ? later : first).Commit(false));
        CHECK_THROWS((world.rank ? second : first).Commit(false));
        CHECK_THROWS((world.rank ? independent : first).Commit(false));
        CHECK_THROWS(O::ActiveAssembly<2>::Build((world.rank ? second : first).Candidate(), {}));
        CHECK_THROWS(O::ActiveAssembly<2>::Build((world.rank ? independent : first).Candidate(), {}));
        if (world.rank)
            CHECK_THROWS(first.Commit(false));
        else
            CHECK_THROWS(O::ActiveAssembly<2>::Build(first.Candidate(), {}));
        CHECK_THROWS((world.rank ? second : first).AttachConsumer(token, validate));
        CHECK_THROWS((world.rank ? second : first).Discard());
        if (world.rank)
            CHECK_THROWS(first.Discard());
        else
            CHECK_THROWS(first.AttachConsumer(token, validate));
        if (world.rank)
            CHECK_THROWS(first.Commit(false));
        else
            CHECK_THROWS(first.Discard());
        CHECK(reads == 0);
    }
    CHECK(manager.Current()->Publication() == source.Publication());
    CHECK(other.Current()->Publication() == otherSource.Publication());
    CHECK_NOTHROW(O::ActiveAssembly<2>::Build(first.Candidate(), {}));
    first.AttachConsumer(token, validate);
    if (world.size > 1)
        CHECK_THROWS(first.Commit(world.rank == 0));
    CHECK(reads == 1);
    const auto committed = first.Commit();
    CHECK(reads == 2);
    CHECK(committed.Motion().EndTimeId() == 2);
    CHECK(committed.Consumer() == token);
    CHECK_THROWS(second.Commit(false));
    second.Discard();
    later.Discard();
    CHECK(independent.Commit(false).Id() == 1);
}

TEST_CASE("Epoch publication always votes even with optional transport preflight disabled")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm, false);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 3, 1, D::SfcOrdering::Morton);
    O::TreeOversetManager<2> manager(context);
    O::OversetSettings settings;
    settings.partition.loadEnabled = settings.partition.localityEnabled = false;
    auto pending = manager.PrepareInitial(tree, {}, {}, {}, settings, {}, 0, 1);
    bool ready = true;
    pending.AttachConsumer(std::make_shared<const int>(1), [&]
                           { DNDS_check_throw_info(ready, "consumer rejected publication"); });
    ready = world.rank != 0;
    CHECK_THROWS(pending.Commit());
    CHECK_FALSE(manager.Current());
    ready = true;
    CHECK(pending.Commit().Id() == 0);
}

TEST_CASE("Overset manager commits one complete epoch and rejects stale or failed prepared state")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 7, 4, D::SfcOrdering::Hilbert);
    auto fixture = Fixture(world, context);
    {
        const auto access = G::MeshFacade(fixture.mesh).AcquireRead();
        const auto view = access.HostView();
        CHECK(view.Dimension() == 2);
        for (DNDS::index row = 0; row < view.NumOwned(); ++row)
        {
            CHECK(view.CellType(row) == G::Elem::Tri3);
            CHECK(view.CellMap(row, {.25, .25, 0}).measure > 0);
            for (auto face : view.CellFaces(row))
            {
                CHECK(view.FaceType(face) == G::Elem::Line2);
                CHECK(view.FaceMap(face, G::tPoint::Zero()).normal.norm() == doctest::Approx(1.));
            }
        }
    }
    O::TreeOversetManager<2> manager(context);
    O::OversetSettings settings;
    settings.backgroundZones = {11, 12, 13, 14};
    settings.margins = {{1. / 64}, 1. / 512, 1. / 256, 4096};
    // Small indivisible fixture bundles need a looser load target than the
    // large-demo preset. The policy's exact 10%/20% logic is tested separately.
    settings.partition.loadTolerance = .5;
    settings.partition.localityTolerance = 1;
    O::BodyMotion motion;
    motion.path.dimension = 2;
    motion.path.center = {.5, .5, 0};
    motion.referenceRadius = .6;
    motion.path.translation = {1. / 512, 0, 0};
    auto initial = manager.PrepareInitial(tree, {}, {{fixture.mesh, fixture.fields}}, {}, settings, {motion}, 0, 1);
    CHECK_FALSE(manager.Current());
    CHECK_THROWS(initial.Commit()); // explicit consumer contract
    auto token = std::make_shared<const int>(42);
    initial.AttachConsumer(token, [] {});
    const auto epoch = initial.Commit();
    REQUIRE(manager.Current());
    CHECK(manager.Current()->Publication() == epoch.Publication());
    CHECK(epoch.Consumer() == token);
    CheckFields({epoch.Foreground()[0].mesh, epoch.Foreground()[0].fields});
    CheckFields(fixture);
    CHECK(epoch.Placement().imbalance <= .5);
    CHECK_FALSE(epoch.Counters().partitionPasses.back().candidateBuilt);
    CHECK(epoch.Counters().partitionPasses.back().anchorWeights.issuedRows == 0);
    CHECK(epoch.Masks().Margins().displacement[0] == 1. / 64);
    {
        const auto active = O::ActiveAssembly<2>::Build(epoch, {{G::BC_ID_DEFAULT_FAR}});
        CHECK_NOTHROW(active.Validate());
        REQUIRE(active.Foreground().front());
        const auto &domain = active.Foreground().front()->Cells().Communication();
        REQUIRE(domain);
        int relation = MPI_UNEQUAL;
        REQUIRE(MPI_Comm_compare(domain->Communicator(), epoch.Foreground().front().mesh->getMPI().comm, &relation) == MPI_SUCCESS);
        CHECK((relation == MPI_IDENT || relation == MPI_CONGRUENT));
        const O::ActiveMeshRead<2> start(active, 0, 0, 1), end(active, 0, 1, 2), bg(active, 1, .5, 3);
        CHECK_THROWS(start.ValidateFor(active, 0, 1, 1));
        const auto a = start.HostView(), b = end.HostView(), background = bg.HostView();
        for (DNDS::index i = 0; i < a.active.owned.RowCount(); ++i)
        {
            const auto row = a.active.owned(i, 0);
            const G::tPoint xi{.25, .25, 0};
            const auto before = a.CellMap(row, xi), after = b.CellMap(row, xi);
            CHECK(after.point[0] - before.point[0] == doctest::Approx(1. / 512));
            CHECK(before.measure == after.measure);
        }
        for (DNDS::index i = 0; i < background.material.NumOwned(); ++i)
            if (background.active.IsActive(i))
                for (auto incidence : background.active.CellFaces(i))
                {
                    const auto point = background.FaceMap(i, incidence.slot, G::tPoint::Zero());
                    const auto center = background.CellMap(i, G::tPoint::Zero());
                    CHECK(point.normal.dot(point.point - center.point) > 0);
                }
        REQUIRE(active.Foreground()[0]);
        const auto &fg = *active.Foreground()[0];
        const auto count = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(fg.NumActiveOwned()), world.comm);
        const auto receivers = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(fg.NumReceivers()), world.comm);
        CHECK(count == 32);     // isolated FG remains intact, including its far ring
        CHECK(receivers == 16); // one receiver per original exterior edge
        const auto read = fg.AcquireRead();
        const auto view = read.HostView();
        for (DNDS::index row = 0; row < fg.NumReceivers(); ++row)
            CHECK(view.receivers(row, 0).incidence.kind == O::ActiveFaceKind::OversetFar);
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(active.Background().NumReceivers()), world.comm) > 0);
        const auto layout = O::FaceSamplingLayout<2>::Build(active, 17);
        const auto sampleCount = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(layout.Samples().size()), world.comm);
        CHECK(sampleCount == 56); // 16 FG edges and 40 BG edges around the padded hole
        for (const double lambda : {0., .5, 1.})
        {
            const auto geometry = O::OversetFaceGeometryPlan<2>::Prepare(layout, lambda, 100 + uint64_t(2 * lambda));
            CHECK_NOTHROW(geometry.ValidateFor(layout, lambda, 100 + uint64_t(2 * lambda)));
            CHECK_THROWS(geometry.ValidateFor(layout, lambda, 999));
            const auto &donors = geometry.Donors();
            CHECK(donors.Locations().size() == layout.Samples().size());
            CHECK(donors.Counters().solidQueries == 0);
            CHECK(donors.Counters().fluidQueries == layout.Samples().size());
            for (size_t row = 0; row < layout.Samples().size(); ++row)
            {
                const auto &sample = layout.Samples()[row];
                const auto &match = donors.Locations()[row];
                CHECK_FALSE(match.solid);
                CHECK(match.donorDomain == 1 - sample.domain);
                CHECK(match.match.coordinateError.value() >= 0);
                CHECK(match.match.coordinateError.value() < 1e-14);
                CHECK(match.match.queryId == DNDS::index(row));
            }
            CHECK(donors.Routes().size() == 2);
            const auto sent = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(donors.Counters().sentBytes, world.comm);
            const auto received = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(donors.Counters().receivedBytes, world.comm);
            CHECK(sent == received);
            if (lambda == .5)
            {
                // One requester, with every other rank still serving. Limit a
                // round to one reply and compare with the unrestricted search.
                const auto samples = layout.QueriesAt(lambda);
                const int requester = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Min>(
                    samples.empty() ? world.size : world.rank, world.comm);
                REQUIRE(requester < world.size);
                std::vector<O::VolumeQuery> queries;
                constexpr DNDS::index firstId = (DNDS::index(1) << 54) + 1;
                if (world.rank == requester)
                    for (size_t i = 0; i < 3; ++i)
                    {
                        queries.push_back(samples[i % samples.size()]);
                        queries.back().id = firstId + DNDS::index(i);
                    }
                constexpr size_t reply = 6 * sizeof(DNDS::index) + 4 * sizeof(DNDS::real);
                const auto batch = O::VolumeDonorPlan<2>::Prepare(active, std::move(queries), lambda, 101, layout.Id(),
                                                                  65536, true, 65536 + 3 * sizeof(DNDS::index), reply);
                CHECK(batch.Counters().traffic.rounds >= 3);
                CHECK(batch.Counters().traffic.peakRequests <= 1);
                CHECK(batch.Counters().traffic.peakServed <= 1);
                CHECK(batch.Counters().traffic.peakReplyBytes <= reply);
                REQUIRE(batch.Locations().size() == (world.rank == requester ? 3 : 0));
                REQUIRE(batch.Routes().size() == 2);
                std::array<DNDS::index, 2> used{};
                for (size_t i = 0; i < batch.Locations().size(); ++i)
                {
                    const auto &expected = donors.Locations().at(i % samples.size());
                    const auto &got = batch.Locations()[i];
                    REQUIRE(got.donorDomain == expected.donorDomain);
                    const auto match = batch.Routes()[got.donorDomain].Get(used[got.donorDomain]++);
                    CHECK(match.queryId == firstId + DNDS::index(i));
                    CHECK(match.donorCellId == expected.match.donorCellId);
                    CHECK(match.donorOwnedCell == expected.match.donorOwnedCell);
                    CHECK(match.donorRank == expected.match.donorRank);
                    CHECK(match.donorPoint == expected.match.donorPoint);
                    CHECK(match.coordinateError == expected.match.coordinateError);
                }
                for (size_t lane = 0; lane < used.size(); ++lane)
                {
                    const auto &route = batch.Routes()[lane];
                    CHECK(route.Size() == used[lane]);
                    CHECK_FALSE(route.HostOnly());
                    CHECK((route.Identity() == G::DonorRouteIdentity{lane, epoch.Id(), 101, layout.Id()}));
                }
            }
        }
        CHECK_THROWS(O::FaceSamplingLayout<2>::Build(active, 18, [](auto, const auto &, auto)
                                                     { return std::vector<O::FacialSamplePoint>{}; }));
        std::vector<O::VolumeQuery> missing;
        if (world.rank == 0)
            missing.push_back({0, 1, G::ElementsGeometry::GeometryPoint::FromCoordinates({0, 0, 0})});
        CHECK_THROWS(O::VolumeDonorPlan<2>::Prepare(active, std::move(missing), 0, 100, 19));
    }
    CHECK_THROWS(initial.Commit(false));
    CHECK_THROWS(manager.PrepareInitial(tree, {}, {{fixture.mesh, fixture.fields}}, {}, settings, {motion}, 0, 1));

    CHECK_THROWS(manager.PrepareNext({motion}, 2, {}, {}, [&](const char *phase)
                                     {
        if (world.rank == 0 && std::string(phase) == "migrated")
            DNDS_check_throw_info(false,"injected failure after private overset preparation"); }));
    CHECK(manager.Current()->Publication() == epoch.Publication());
    auto first = manager.PrepareNext({motion}, 2);
    auto stale = manager.PrepareNext({motion}, 2);
    const auto next = first.Commit(false);
    CHECK(next.Id() == 1);
    CHECK(next.Motion().BeginTimeId() == 1);
    CHECK(next.Motion().EndTimeId() == 2);
    CHECK(next.BackgroundCells().Cells().SameOrder(epoch.BackgroundCells().Cells()));
    CHECK(next.Masks().Overlay().Poses()[0].CanonicalEncoding() == epoch.Motion().Poses(1)[0].CanonicalEncoding());
    CHECK_THROWS(stale.Commit(false));
    stale.Discard();
    epoch.Validate(); // retained old epoch remains usable
    CHECK(epoch.Motion().EndTimeId() == 1);
    CheckFields({next.Foreground()[0].mesh, next.Foreground()[0].fields});

    auto changed = manager.PrepareNext({motion}, 3);
    const auto &fg = next.Foreground()[0];
    const auto cells = fg.mesh->Entities(G::EntityKind::Cell);
    auto state = fg.fields.Get<double>(*fg.mesh, "state");
    if (cells.NumOwned())
    {
        auto write = state->Write(cells);
        write.View()(0, 0) += 1;
    }
    CHECK_THROWS(changed.Commit(false));
    changed.Discard();
    CHECK(manager.Current()->Publication() == next.Publication());
    if (cells.NumOwned())
    {
        auto write = state->Write(cells);
        write.View()(0, 0) -= 1;
    }
    // A same-layout replacement can leave the registered slot and all of
    // its versions intact. The live field wrapper must still be checked.
    const auto original = *state;
    for (bool moveOut : {false, true})
    {
        auto rebound = manager.PrepareNext({motion}, 3);
        if (world.rank == 0)
        {
            if (moveOut)
            {
                auto detached = std::move(*state);
                detached.Validate(cells);
            }
            else
                *state = G::EntityField<double>(cells, R::Array<double>(R::RowLayout::Dense(size_t(cells.NumOwned()), 3, 7)));
        }
        CHECK_THROWS(rebound.Commit(false));
        CHECK(manager.Current()->Publication() == next.Publication());
        if (world.rank == 0)
            *state = original;
        rebound.Discard();
    }
    auto mutated = manager.PrepareNext({motion}, 3);
    bool alter = false;
    mutated.AttachConsumer(token, [&]
                           {
        if (alter && world.rank == 0)
            *state = state->ForkHostSlot(cells); });
    alter = true;
    CHECK_THROWS(mutated.Commit());
    CHECK(manager.Current()->Publication() == next.Publication());
    if (world.rank == 0)
        *state = original;
    mutated.Discard();
    auto badConsumer = manager.PrepareNext({motion}, 3);
    bool allowed = true;
    badConsumer.AttachConsumer(token, [&]
                               { DNDS_check_throw_info(allowed || world.rank != 0, "consumer changed before commit"); });
    allowed = false;
    CHECK_THROWS(badConsumer.Commit());
    badConsumer.Discard();
    CHECK(manager.Current()->Publication() == next.Publication());

    O::BackgroundSizeUpdate size;
    size.backgroundCap = 1. / 32;
    size.version = 2;
    size.settings.maximumLevel = 7;
    size.settings.minimumSide = 1. / 128;
    size.settings.balanceRoundLimit = 7;
    size.settings.redistributeRefinement = true;
    const auto requests = std::vector<G::Cartesian::LeafRequest>(next.BackgroundCells().Cells().NumOwned(), {5});
    size.requests.emplace(epoch.BackgroundCells(), size.version, requests, epoch.Publication());
    CHECK_THROWS(manager.PrepareNext({motion}, 3, size));
    size.requests.emplace(next.BackgroundCells(), size.version, requests, next.Publication());
    size.backgroundCap = 1;
    auto adapted = manager.PrepareNext({motion}, 3, size);
    const auto previous = O::ActiveAssembly<2>::Build(next, {{G::BC_ID_DEFAULT_FAR}});
    const auto candidate = O::ActiveAssembly<2>::Build(adapted.Candidate(), {{G::BC_ID_DEFAULT_FAR}});
    const O::OversetTransition<2> transition(adapted, previous, candidate);
    transition.ValidateFor(adapted);
    CHECK(transition.Foreground()[0].gained.empty());
    CHECK(transition.Foreground()[0].lost.empty());
    CHECK(transition.CenterSupport().Queries().size() == transition.Background().Forward().GainedSlots().size());
    CHECK_FALSE(transition.Background().Forward().Route().HasCollisions());
    const auto final = adapted.Commit(false);
    CHECK_THROWS(transition.ValidateFor(adapted));
    CHECK(final.Background().BoundaryZones() == epoch.Background().BoundaryZones());
    CHECK(final.Background().BoundaryZones()[3] == 14);
    CHECK(final.Counters().size.tree.refinementRounds > 0);
    const auto oldCount = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(next.Background().Topology().OwnedCount()), world.comm);
    const auto newCount = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(final.Background().Topology().OwnedCount()), world.comm);
    CHECK(newCount > oldCount);
    CHECK_FALSE(final.BackgroundCells().Cells().SameOrder(next.BackgroundCells().Cells()));
    CHECK_NOTHROW(next.BackgroundCells().ValidateFor(next.Background()));
    CheckFields({final.Foreground()[0].mesh, final.Foreground()[0].fields});

    // Coarsening creates previously inactive overlaps on the destination.
    // Resolve their exact centers through the source, before committing.
    size.requests.reset();
    size.backgroundCap = .5;
    ++size.version;
    auto policy = settings.partition;
    policy.loadEnabled = policy.localityEnabled = false;
    auto coarse = manager.PrepareNext({motion}, 4, size, policy);
    const auto target = O::ActiveAssembly<2>::Build(coarse.Candidate(), {{G::BC_ID_DEFAULT_FAR}});
    const O::OversetTransition<2> merge(coarse, candidate, target);
    const auto &support = merge.CenterSupport();
    const auto gainCount = uint64_t(merge.Background().Forward().GainedSlots().size());
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(gainCount, world.comm) > 0);
    CHECK(support.Counters().fluidQueries == gainCount);
    for (const auto &location : support.Locations())
        CHECK(location.donorDomain == 0);
    coarse.Discard();
    CHECK(manager.Current()->Publication() == final.Publication());
}

static void CheckSeparatingForegrounds(O::CompetitionMode mode, bool recut = false)
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 7, 5, D::SfcOrdering::Morton);
    G::Cartesian::CartesianRoot<2> root;
    root.origin.fill(-.5);
    root.side = 2;
    auto left = Fixture(world), right = Fixture(world);
    O::TreeOversetManager<2> manager(context);
    O::OversetSettings settings;
    settings.margins = {{.125, .125}, 1. / 128, 1. / 128, 4096};
    settings.margins.handoff.mode = mode;
    settings.forceIntervalPartition = recut;
    if (mode != O::CompetitionMode::Disabled)
        settings.margins.handoff.nextGapError = .125;
    settings.partition.loadEnabled = settings.partition.localityEnabled = false;
    std::vector<O::BodyMotion> motion(2);
    std::vector<G::ElementsGeometry::RigidPose> poses;
    for (int i = 0; i < 2; ++i)
    {
        const double sign = i ? 1. : -1.;
        auto &body = motion[i];
        body.referenceRadius = .8;
        body.path.dimension = 2;
        body.path.translation = {sign * .25, 0, 0};
        poses.push_back(G::ElementsGeometry::RigidPose::At(body.path, 1));
        body.path.center = {.5 + sign * .25, .5, 0};
        body.path.translation = {sign * .109375, 0, 0};
        body.path.q1[2] = sign / 256;
    }
    auto first = manager.PrepareInitial(tree, root, {{left.mesh, left.fields}, {right.mesh, right.fields}}, {},
                                        settings, motion, 0, 1, poses);
    const std::vector<std::vector<int32_t>> zones(2, {G::BC_ID_DEFAULT_FAR});
    const auto source = O::ActiveAssembly<2>::Build(first.Commit(false), zones);
    auto pending = manager.PrepareNext(motion, 2);
    CHECK(pending.ForegroundMigration().size() == (recut ? 2u : 0u));
    const auto destination = O::ActiveAssembly<2>::Build(pending.Candidate(), zones);
    const auto transition = [&]
    {
        const TraceHandoff probe(context->Communicator());
        O::OversetTransition<2> result(pending, source, destination);
        if (recut && std::any_of(pending.ForegroundMigration().begin(), pending.ForegroundMigration().end(),
                                 [](const auto &route)
                                 { return route.SourceRows() || route.DestinationRows(); }))
        {
            CHECK(handoffTrace.retired);
            CHECK(handoffTrace.routes == 2);
        }
        return result;
    }();
    uint64_t gains = 0;
    for (size_t body = 0; body < 2; ++body)
    {
        const auto &change = transition.Foreground()[body];
        const auto before = source.Foreground()[body]->AcquireRead();
        const auto after = destination.Foreground()[body]->AcquireRead();
        const auto &old = source.AssemblyEpoch().Snapshots()[body]->cells;
        const auto &next = destination.AssemblyEpoch().Snapshots()[body]->cells;
        // Independent tiny oracle indexed by fixture ID, never by ownership.
        std::array<int, 64> activity{};
        for (size_t row = 0; row < old.size(); ++row)
            activity.at(old[row].persistentId - 100) = before.HostView().IsActive(row);
        for (size_t row = 0; row < next.size(); ++row)
            activity.at(next[row].persistentId - 100 + 32) = after.HostView().IsActive(row);
        DNDS::MPI::AllreduceInPlace<DNDS::MPI::Reduction::Sum>(activity, world.comm);
        const auto ids = R::BuildArrayRows<DNDS::index>(old.size(), [](size_t)
                                                        { return 1; }, [&](size_t i, auto out)
                                                        { out[0] = old[i].persistentId; }, 1);
        const auto transferred = G::Setup::Transfer(change.route, ids);
        const auto read = transferred.Read();
        for (size_t row = 0; row < next.size(); ++row)
        {
            CHECK(read.View()(row, 0) == next[row].persistentId);
            const bool oldActive = activity.at(next[row].persistentId - 100);
            const bool newActive = after.HostView().IsActive(row);
            CHECK(std::binary_search(change.gained.begin(), change.gained.end(), DNDS::index(row)) == (newActive && !oldActive));
        }
        for (size_t row = 0; row < old.size(); ++row)
        {
            const bool oldActive = before.HostView().IsActive(row);
            const bool newActive = activity.at(old[row].persistentId - 100 + 32);
            CHECK(std::binary_search(change.lost.begin(), change.lost.end(), DNDS::index(row)) == (oldActive && !newActive));
        }
        gains += change.gained.size();
        const O::ActiveMeshRead<2> end(source, body, 1, 1), start(destination, body, 0, 2);
        CHECK(end.HostView().rotation.isApprox(start.HostView().rotation));
        CHECK_FALSE(end.HostView().rotation.isIdentity());
    }
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(gains, world.comm) > 0);
    const auto &counters = pending.Candidate().Masks().Counters().handoff;
    CHECK(counters.proposedForeground == (mode == O::CompetitionMode::Disabled ? 0 : gains));
    CHECK(counters.gainSites == 4 * counters.proposedForeground);
    CHECK(counters.deferredForeground == 0);
    if (mode != O::CompetitionMode::Disabled)
    {
        // Cross-check the lightweight old-mask lookup against the full
        // distributed volume donor plan at the shared endpoint.
        std::vector<O::VolumeQuery> queries;
        const auto &epoch = destination.AssemblyEpoch();
        const auto posesAtStart = epoch.Motion().Poses(0);
        for (uint32_t body = 0; body < 2; ++body)
            for (auto row : transition.Foreground()[body].gained)
                for (const auto &point : O::GainSites(epoch.Snapshots()[body]->cells.at(row), settings.margins.handoff))
                    queries.push_back({DNDS::index(queries.size()), body, posesAtStart[body].Apply(point)});
        const auto support = transition.PrepareSupport(std::move(queries), 17);
        CHECK(support.Counters().fluidQueries == counters.gainSites);
        for (const auto &location : support.Locations())
            CHECK(location.donorDomain == 2);
    }
    const auto &locations = transition.CenterSupport().Locations();
    REQUIRE(locations.size() >= gains);
    for (size_t row = 0; row < gains; ++row)
        CHECK(locations[row].donorDomain == 2);
    pending.Commit(false);
}

TEST_CASE("Separating foregrounds recover material rows through the old background")
{
    CheckSeparatingForegrounds(O::CompetitionMode::Disabled);
    CheckSeparatingForegrounds(O::CompetitionMode::Observe);
    CheckSeparatingForegrounds(O::CompetitionMode::Observe, true);
    CheckSeparatingForegrounds(O::CompetitionMode::Suppress);
}

TEST_CASE("Shared 3D overset checks edge balance and promotes face-only adaptation before assembly")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    auto tree = D::DistributedDyadicTree<3>::Uniform(context, 4, 1, D::SfcOrdering::Morton);
    // Keep the low octant coarse. A refined descendant in the diagonally
    // opposite XY quadrant meets it along an edge, with a level jump of two.
    for (unsigned step = 0; step < 2; ++step)
    {
        std::vector<uint8_t> flags(size_t(tree.OwnedCount()));
        for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
        {
            const auto key = tree.OwnedNode(row);
            const auto &[x, y, z] = key.anchor;
            flags[size_t(row)] = step ? key.level == 2 && x == 8 && y == 8 && z == 0 : (x || y) && z == 0;
        }
        tree = tree.RefineOwned(flags);
    }
    CHECK(tree.IsBalanced(D::BalanceMode::Face));
    CHECK_FALSE(tree.IsBalanced(D::BalanceMode::FaceEdge));
    O::OversetSettings settings;
    settings.partition.loadEnabled = settings.partition.localityEnabled = false;
    O::TreeOversetManager<3> manager(context);
    CHECK_THROWS(manager.PrepareInitial(tree, {}, {}, {}, settings, {}, 0, 1));
    CHECK_FALSE(manager.Current().has_value());
    O::BackgroundSizeUpdate sizing;
    sizing.settings.minimumSide = 1. / 8;
    sizing.settings.maximumLevel = 3;
    sizing.settings.allowCoarsening = false;
    sizing.settings.balanceRoundLimit = 4;
    auto first = manager.PrepareInitial(tree, {}, {}, {}, settings, {}, 0, 1, {}, sizing);
    const auto epoch = first.Commit(false);
    CHECK(epoch.Counters().size.tree.balance.mode == D::BalanceMode::FaceEdge);
    CHECK(epoch.Masks().Overlay().Tree().IsBalanced(D::BalanceMode::FaceEdge));
    sizing.settings.balanceMode = D::BalanceMode::Full;
    sizing.version = 1;
    const auto next = manager.PrepareNext({}, 2, sizing).Commit(false);
    CHECK(next.Counters().size.tree.balance.mode == D::BalanceMode::Full);
    CHECK(next.Masks().Overlay().Tree().IsBalanced(D::BalanceMode::Full));
}

TEST_CASE("Native mapped Hex8 epochs supply exact facial FG BG donors at multiple times")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    const auto tree = D::DistributedDyadicTree<3>::Uniform(context, 20, 3, D::SfcOrdering::Hilbert);
    const auto fixture = MappedFixture(world);
    {
        const auto read = G::MeshFacade(fixture.mesh).AcquireRead();
        const auto common = read.HostView();
        for (DNDS::index cell = 0; cell < common.NumOwned(); ++cell)
        {
            bool warped = false;
            for (auto face : common.CellFaces(cell))
            {
                const auto a = common.FaceMap(face, {-.5, -.5, 0});
                const auto b = common.FaceMap(face, {.5, .5, 0});
                warped |= (a.normal - b.normal).norm() > 1e-5;
            }
            CHECK(warped);
        }
    }
    O::TreeOversetManager<3> manager(context);
    O::OversetSettings settings;
    settings.margins = {{1. / 128}, 1. / 256, 1. / 64, 4096};
    settings.geometry.faces.maximumDeviation = 1. / 1024;
    // One indivisible cell deliberately tests dislocated service and empty
    // owners. Load/locality controls are exercised by the multi-cell fixtures.
    settings.partition.loadEnabled = settings.partition.localityEnabled = false;
    O::BodyMotion motion;
    motion.path.center = {.5, .5, .5};
    motion.referenceRadius = .5;
    motion.path.translation = {1. / 256, 0, 0};
    auto sum = [](uint64_t value)
    { return DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(value, world.comm); };
    for (uint64_t step = 0; step < 2; ++step)
    {
        auto update = step == 0 ? manager.PrepareInitial(tree, {}, {{fixture.mesh, fixture.fields}}, {}, settings, {motion}, 0, 1) : manager.PrepareNext({motion}, step + 1);
        const auto candidate = update.Candidate();
        CheckFields({candidate.Foreground()[0].mesh, candidate.Foreground()[0].fields});
        CHECK(sum(candidate.Masks().Counters().activeForeground) == 1);
        CHECK(sum(candidate.Masks().Counters().activeBackground) == 504);
        const auto active = O::ActiveAssembly<3>::Build(candidate, {{G::BC_ID_DEFAULT_FAR}});
        const auto layout = O::FaceSamplingLayout<3>::Build(active, 200 + step);
        CHECK(sum(layout.Samples().size()) == 30); // Six FG faces plus 24 BG hole faces.
        for (const double lambda : {0., .5, 1.})
        {
            const auto plan = O::OversetFaceGeometryPlan<3>::Prepare(layout, lambda, 1000 + step * 3 + uint64_t(lambda * 2));
            const auto &donors = plan.Donors();
            CHECK(donors.Counters().fluidQueries == layout.Samples().size());
            CHECK(donors.Counters().solidQueries == 0);
            CHECK(donors.Counters().preparedPointGeometries <= candidate.Masks().Overlay().SupportGeometry().size());
            for (size_t row = 0; row < layout.Samples().size(); ++row)
            {
                const auto &located = donors.Locations()[row];
                CHECK_FALSE(located.solid);
                CHECK(located.donorDomain == 1 - layout.Samples()[row].domain);
                if (located.donorDomain == 0)
                {
                    const auto &p = located.match.donorPoint;
                    const double originalX = p[0] - (p[1] - .5) * (p[2] - .5) / 8;
                    CHECK(originalX > .25);
                    CHECK(originalX < .75);
                    CHECK(p[1] > .25);
                    CHECK(p[1] < .75);
                    CHECK(p[2] > .25);
                    CHECK(p[2] < .75);
                }
            }
            CHECK(sum(donors.Counters().sentBytes) == sum(donors.Counters().receivedBytes));
        }
        update.Commit(false); // This fixture prepares geometry, never a PDE state.
    }
    CheckFields(fixture);
}

TEST_CASE("Overset manager checks domain membership before domain capture and pins its destination slot")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 5, 3, D::SfcOrdering::Morton);
    auto fixture = Fixture(world);
    O::OversetSettings settings;
    settings.margins = {{0}, 0, 0, 4096};
    settings.partition.loadEnabled = settings.partition.localityEnabled = false;
    O::BodyMotion motion;
    motion.path.dimension = 2;
    motion.path.center = {.5, .5, 0};
    motion.referenceRadius = .6;
    O::TreeOversetManager<2> manager(context);
    if (world.size > 1)
    {
        O::NativeForeground incomplete;
        if (world.rank != 0)
            incomplete = {fixture.mesh, fixture.fields};
        CHECK_THROWS(manager.PrepareInitial(tree, {}, {incomplete}, {}, settings, {motion}, 0, 1));
    }
    std::optional<O::TreeOversetManager<2>> temporary(std::in_place, context);
    auto pending = temporary->PrepareInitial(tree, {}, {{fixture.mesh, fixture.fields}}, {}, settings, {motion}, 0, 1);
    if (!world.rank)
        temporary.reset();
    CHECK_THROWS(pending.Commit(false));
    if (temporary)
        CHECK_FALSE(temporary->Current());
    pending.Discard();
    CHECK_FALSE(manager.Current());
    CHECK(manager.PrepareInitial(tree, {}, {{fixture.mesh, fixture.fields}}, {}, settings, {motion}, 0, 1).Commit(false).Id() == 0);
}

TEST_CASE("Published consumers may retain active geometry without ownership cycles")
{
    const auto context = R::CommunicationContext::Duplicate(world.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 3, 1, D::SfcOrdering::Morton);
    std::weak_ptr<const void> geometry, consumer, discarded;
    {
        O::TreeOversetManager<2> manager(context);
        O::OversetSettings settings;
        settings.partition.loadEnabled = settings.partition.localityEnabled = false;
        auto update = manager.PrepareInitial(tree, {}, {}, {}, settings, {}, 0, 1);
        auto active = std::make_shared<const O::ActiveAssembly<2>>(O::ActiveAssembly<2>::Build(update.Candidate(), {}));
        geometry = update.Candidate().Publication();
        consumer = active;
        update.AttachConsumer(active, [active]
                              { active->Validate(); });
        const auto committed = update.Commit();
        CHECK(committed.Consumer() == active);
        CHECK_FALSE(committed.GeometryOnly().Consumer());
        CHECK(manager.Current()->Consumer() == active);
        {
            auto pending = manager.PrepareNext({}, 2);
            CHECK(pending.Source()->Consumer() == active);
            auto rejected = std::make_shared<const O::ActiveAssembly<2>>(O::ActiveAssembly<2>::Build(pending.Candidate(), {}));
            discarded = rejected;
            pending.AttachConsumer(rejected, [rejected]
                                   { rejected->Validate(); });
            rejected.reset();
            pending.Discard();
            CHECK(discarded.expired());
        }
        CHECK_FALSE(consumer.expired());
    }
    CHECK(consumer.expired());
    CHECK(geometry.expired());
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    world.setWorld();
    int result;
    {
        doctest::Context context(argc, argv);
        result = context.run();
    }
    DNDS::MPI::Finalize();
    return result;
}
