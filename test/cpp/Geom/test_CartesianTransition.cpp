#include "doctest.h"
#include "Geom/Cartesian/CartesianClosure.hpp"
#include "Geom/Cartesian/CartesianSpaceBatch.hpp"
#include "Geom/Cartesian/CartesianTransition.hpp"
#include "Geom/Cartesian/DistributedSizeField.hpp"

namespace C = DNDS::Geom::Cartesian;
namespace D = DNDS::Geom::DyadicTree;
namespace R = DNDS::Runtime;
using Row = DNDS::index;

template <int dim>
static C::CartesianCellSpace<dim> Space(D::DistributedDyadicTree<dim> tree)
{
    return C::CartesianCellSpace<dim>::Build(C::CartesianTreeMesh<dim>::Build(tree, {}));
}

template <int dim>
static void CheckRoute(const C::CartesianOverlap<dim> &map, const D::DistributedDyadicTree<dim> &from,
                       const D::DistributedDyadicTree<dim> &to)
{
    CHECK_FALSE(map.Route().HasCollisions());
    CHECK(map.Route().DestinationRows() == Row(map.Pairs().size()));
    R::Array<uint64_t> source(R::RowLayout::Dense(from.OwnedCount(), 2));
    {
        auto write = source.Write();
        for (Row row = 0; row < from.OwnedCount(); ++row)
        {
            write.View()(row, 0) = from.Codec().Interval(from.OwnedNode(row)).begin;
            write.View()(row, 1) = from.OwnedNode(row).level;
        }
    }
    const R::PayloadPlan plan(map.Route(), source.Layout(), R::ElementSchema::Arithmetic<uint64_t>());
    R::Array<uint64_t> received(plan.DestinationLayout());
    auto binding = plan.Bind(source, received);
    binding.Begin().Wait();
    const auto read = received.Read();
    for (Row row = 0; row < to.OwnedCount(); ++row)
    {
        const auto key = to.OwnedNode(row);
        const auto interval = to.Codec().Interval(key);
        const auto coverage = map.Coverage(row);
        CHECK(coverage.active + coverage.hole == interval.end - interval.begin);
        double volume = 0;
        for (Row slot = map.Offsets()[row]; slot < map.Offsets()[row + 1]; ++slot)
        {
            const auto &pair = map.Pairs()[slot];
            CHECK(pair.destination == row);
            CHECK(pair.migrated == (pair.source.owner != to.Rank()));
            const auto old = from.Codec().Interval(pair.source.key);
            CHECK(old.begin < interval.end);
            CHECK(old.end > interval.begin);
            CHECK(read.View()(slot, 0) == old.begin);
            CHECK(read.View()(slot, 1) == pair.source.key.level);
            volume += map.Volume(slot);
        }
        CHECK(volume == doctest::Approx(std::ldexp(1., -dim * int(key.level))));
    }
}

template <int dim>
static void CheckTransition(D::SfcOrdering order)
{
    const auto context = R::CommunicationContext::Duplicate(MPI_COMM_WORLD);
    using Tree = D::DistributedDyadicTree<dim>;
    constexpr auto height = D::DyadicTopology<dim>::MaxHeight;
    const auto coarse = Tree::Uniform(context, height, 0, order);
    const auto fine = Tree::Uniform(context, height, 2, order);
    const auto a = Space(coarse), b = Space(fine);
    std::vector<uint8_t> mask;
    for (Row row = 0; row < fine.OwnedCount(); ++row)
        mask.push_back(fine.OwnedNode(row).anchor[0] != 0);
    const C::CellActivity previous(b.Cells(), mask);
    const auto retained = previous;
    const C::CartesianTransition<dim> map(b, a, &previous);
    CheckRoute(map.Forward(), fine, coarse);
    CheckRoute(map.Inverse(), coarse, fine);
    map.ValidateFor(b, a, &retained);
    CHECK_THROWS(map.ValidateFor(b, a));
    if (coarse.OwnedCount())
    {
        CHECK(map.Forward().Coverage(0).Mixed());
        CHECK(map.Forward().Coverage(0).ActiveFraction() == .75);
        CHECK(map.Forward().GainedSlots().size() == (1u << (2 * dim - 2)));
        CHECK(map.Forward().LostSlots().empty());
    }
    for (auto &flag : mask)
        flag = !flag;
    const C::CellActivity flipped(b.Cells(), mask);
    CHECK_THROWS(map.ValidateFor(b, a, &flipped));
    CHECK_NOTHROW(map.ValidateFor(b, a, &retained));
    const C::CartesianTransition<dim> changed(b, b, &previous, &flipped);
    CHECK(changed.Forward().Pairs().size() == size_t(fine.OwnedCount()));
    CHECK(changed.Forward().GainedSlots().size() + changed.Forward().LostSlots().size() == size_t(fine.OwnedCount()));
    for (const auto &pair : changed.Forward().Pairs())
        CHECK(pair.SameKey());

    std::vector<double> weights;
    for (Row row = 0; row < fine.OwnedCount(); ++row)
        weights.push_back(fine.OwnedNode(row).anchor[0] == 0 ? 10. : 1.);
    const auto moved = fine.Repartition(fine.WeightedCuts(weights));
    const C::CartesianTransition<dim> pure(b, Space(moved));
    CheckRoute(pure.Forward(), fine, moved);
    for (const auto &pair : pure.Forward().Pairs())
        CHECK(pair.SameKey());

    // A full inactive strip cuts otherwise reachable two-hop paths.
    for (Row row = 0; row < fine.OwnedCount(); ++row)
        mask[row] = fine.OwnedNode(row).anchor[0] != (1u << (height - 2));
    const C::CellActivity strip(b.Cells(), mask);
    CHECK_THROWS(map.ValidateFor(b, a, &strip));
    const C::CartesianClosure<dim> active(b, D::BalanceMode::Face, 2, {}, &strip);
    active.ValidateFor(b.Cells(), &strip);
    CHECK_THROWS(active.ValidateFor(b.Cells(), &flipped));
    const auto neighbors = active.ReadNeighbors();
    for (Row row = 0; row < fine.OwnedCount(); ++row)
    {
        if (!strip.Flags()[row])
            CHECK(neighbors.View()[row].empty());
        for (auto neighbor : neighbors.View()[row])
        {
            const auto x = active.CellKey(neighbor.cell).anchor[0];
            CHECK(x != (1u << (height - 2)));
            CHECK((x == 0) == (fine.OwnedNode(row).anchor[0] == 0));
        }
    }
}

TEST_CASE("Distributed overlap maps transport both directions and preserve activity by full dyadic key")
{
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        CheckTransition<2>(order);
        CheckTransition<3>(order);
    }
}

TEST_CASE("Retained cell activity never aliases a caller's mutable mask")
{
    const auto context = R::CommunicationContext::Duplicate(MPI_COMM_WORLD);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 4, 0, D::SfcOrdering::Morton);
    const auto space = Space(tree);
    std::vector<uint8_t> flags(size_t(tree.OwnedCount()), 1);
    const C::CellActivity previous(space.Cells(), flags);
    const C::CartesianTransition<2> original(space, space, &previous, &previous);
    const auto retained = previous;
    std::fill(flags.begin(), flags.end(), 0);
    const C::CellActivity replacement(space.Cells(), flags);
    const C::CartesianTransition<2> updated(space, space, &retained, &replacement);
    CHECK(retained.Publication() == previous.Publication());
    CHECK(replacement.Publication() != previous.Publication());
    CHECK_NOTHROW(original.ValidateFor(space, space, &retained, &retained));
    CHECK_THROWS(original.ValidateFor(space, space, &retained, &replacement));
    CHECK(original.Forward().LostSlots().empty());
    CHECK(updated.Forward().LostSlots().size() == flags.size());
    CHECK(updated.Inverse().GainedSlots().size() == flags.size());
    if (!flags.empty())
    {
        CHECK(retained.Flags()[0] == 1);
        flags[0] = 2;
        CHECK_THROWS(C::CellActivity(space.Cells(), flags));
    }
    flags.push_back(1);
    CHECK_THROWS(C::CellActivity(space.Cells(), flags));
}

TEST_CASE("Adaptation bindings validate source and destination extents before overlap exchange")
{
    const auto context = R::CommunicationContext::Duplicate(MPI_COMM_WORLD);
    const auto order = D::SfcOrdering::Morton;
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 4, 0, order);
    const auto space = Space(tree);
    const C::CartesianRoot<2> root;
    const auto epoch = std::make_shared<int>(1);
    const auto stale = tree.Rank() == 0 ? std::make_shared<int>(1) : epoch;
    const std::vector<C::LeafRequest> targets(size_t(tree.OwnedCount()), {2, C::CoarseningVote::Permit});
    const C::AdaptationRequests requests(space, 3, targets, epoch);
    CHECK_THROWS(requests.Bind(tree, root, 3, 4, stale));
    CHECK_THROWS(requests.Bind(tree, root, 3, 4));
    CHECK_THROWS(requests.Bind(tree, root, 4, 4, epoch));
    CHECK_THROWS(requests.Bind(tree, root, 3, 1, epoch));
    auto shifted = root;
    if (!tree.Rank())
        shifted.origin[0] = 1.;
    CHECK_THROWS(requests.Bind(tree, shifted, 3, 4, epoch));
    const C::AdaptationRequests missing(space, 3, {}, epoch);
    CHECK_THROWS(missing.Bind(tree, root, 3, 4, epoch));
    const auto other = D::DistributedDyadicTree<3>::Uniform(context, 4, 0, order);
    CHECK_THROWS(requests.Bind(other, C::CartesianRoot<3>{}, 3, 4, epoch));

    const auto binding = requests.Bind(tree, root, 3, 4, epoch);
    std::vector<DNDS::real> caps;
    CHECK_THROWS(binding.Apply(tree, caps));
    const auto foreign = D::DistributedDyadicTree<2>::Uniform(R::CommunicationContext::Duplicate(MPI_COMM_WORLD), 4, 0, order);
    caps.assign(size_t(foreign.OwnedCount()), 1.);
    CHECK_THROWS(binding.Apply(foreign, caps));
    const auto next = tree.RefineOwned(std::vector<uint8_t>(targets.size(), 1));
    CHECK_THROWS(requests.Bind(next, root, 3, 4, epoch));
    caps.assign(size_t(next.OwnedCount()), 1.);
    CHECK_NOTHROW(binding.Apply(next, caps));
    for (auto cap : caps)
        CHECK(cap == .25);
}

TEST_CASE("Frozen refinement targets move and coarsening vetoes cross ownership cuts")
{
    const auto context = R::CommunicationContext::Duplicate(MPI_COMM_WORLD);
    const C::CartesianRoot<2> root;
    auto tree = D::DistributedDyadicTree<2>::Uniform(context, 6, 1, D::SfcOrdering::Hilbert);
    C::SizeUpdateSettings settings;
    settings.minimumSide = 1. / 64;
    settings.maximumLevel = 6;
    settings.balanceRoundLimit = 6;
    settings.redistributeRefinement = true;
    auto space = Space(tree);
    std::vector<C::LeafRequest> votes(size_t(tree.OwnedCount()));
    for (Row row = 0; row < tree.OwnedCount(); ++row)
        if (!tree.Codec().Interval(tree.OwnedNode(row)).begin)
            votes[row].coarsening = C::CoarseningVote::Veto;
    const C::AdaptationRequests hold(space, 1, votes);
    CHECK_THROWS(C::PrepareDistributedSizeUpdate(tree, root, {}, 1., 2, settings, nullptr, {}, &hold));
    auto same = C::PrepareDistributedSizeUpdate(tree, root, {}, 1., 1, settings, nullptr, {}, &hold);
    CHECK(same.Generation() == tree.Generation());
    for (int step = 0; step < 2; ++step)
    {
        std::vector<C::LeafRequest> targets;
        for (Row row = 0; row < tree.OwnedCount(); ++row)
        {
            const auto key = tree.OwnedNode(row);
            const bool selected = (key.anchor[0] < 32) == (step == 0);
            targets.push_back({selected ? 4u : 1u, C::CoarseningVote::Permit});
        }
        C::AdaptationRequests request(space, step, targets);
        C::DistributedSizeUpdateCounters counters;
        auto next = C::PrepareDistributedSizeUpdate(tree, root, {}, 1., step, settings, &counters, {}, &request);
        CHECK(next.IsBalanced(D::BalanceMode::Face));
        CHECK(counters.tree.refinementRounds > 0);
        if (step)
            CHECK(counters.tree.coarseningRounds > 0);
        for (Row row = 0; row < next.OwnedCount(); ++row)
        {
            const auto key = next.OwnedNode(row);
            if ((key.anchor[0] < 32) == (step == 0))
                CHECK(key.level == 4);
        }
        const auto adapted = Space(next);
        const C::CartesianTransition<2> transition(space, adapted);
        const auto decisions = request.Decisions(transition);
        for (size_t i = 0; i < targets.size(); ++i)
        {
            CHECK(decisions[i].minimumFinalLevel >= targets[i].minimumLevel);
            CHECK(decisions[i].maximumFinalLevel <= 4);
        }
        CheckRoute(transition.Forward(), tree, next);
        CheckRoute(transition.Inverse(), next, tree);
        CHECK_THROWS(C::PrepareDistributedSizeUpdate(next, root, {}, 1., step, settings, nullptr, {}, &request));
        tree = next;
        space = adapted;
    }
}

// Detect regressions to collective tree publication, rank discovery or
// rebuilding the ghost map inside the local owner-prefix projection.
static thread_local size_t prefixCollectives = 0;
extern "C" int MPI_Allreduce(const void *source, void *destination, int count, MPI_Datatype type, MPI_Op op, MPI_Comm comm)
{
    ++prefixCollectives;
    return PMPI_Allreduce(source, destination, count, type, op, comm);
}
extern "C" int MPI_Allgather(const void *source, int send, MPI_Datatype sourceType, void *destination, int receive,
                             MPI_Datatype destinationType, MPI_Comm comm)
{
    ++prefixCollectives;
    return PMPI_Allgather(source, send, sourceType, destination, receive, destinationType, comm);
}
extern "C" int MPI_Alltoall(const void *source, int send, MPI_Datatype sourceType, void *destination, int receive,
                            MPI_Datatype destinationType, MPI_Comm comm)
{
    ++prefixCollectives;
    return PMPI_Alltoall(source, send, sourceType, destination, receive, destinationType, comm);
}

template <int dim>
static void CheckOwnerPrefix(D::SfcOrdering order)
{
    using Batch = C::CartesianSpaceBatch;
    const DNDS::MPIInfo world(MPI_COMM_WORLD);
    // Coupling rank zero is the last world rank. Prefix always refers to
    // coupling order, including when those ranks are physically dislocated.
    MPI_Comm coupling = MPI_COMM_NULL;
    MPI_Comm_split(world.comm, 0, -world.rank, &coupling);
    const auto control = R::CommunicationContext::Duplicate(coupling);
    MPI_Comm_free(&coupling);
    const DNDS::MPIInfo ranks(control->Communicator());
    const int owners = std::max(1, ranks.size - 1);
    MPI_Comm prefix = MPI_COMM_NULL;
    MPI_Comm_split(ranks.comm, ranks.rank < owners ? 0 : MPI_UNDEFINED, ranks.rank, &prefix);
    const auto full = D::DistributedDyadicTree<dim>::Uniform(control, 6, 2, order);
    auto cuts = full.Directory().Cuts();
    cuts[owners] = full.Topology().RootEnd();
    const auto restricted = full.Repartition(cuts);
    C::PeriodicAxes<dim> periodic;
    periodic.enabled[0] = true;
    C::CartesianRoot<dim> root;
    root.origin[0] = -1;
    root.side = 2;
    std::array<int32_t, 2 * dim> zones;
    zones.fill(7);
    const auto space = C::CartesianCellSpace<dim>::Build(C::CartesianTreeMesh<dim>::Build(restricted, root, nullptr, zones, periodic));
    const auto original = Space(full);
    const auto reversed = R::CommunicationContext::Duplicate(world.comm);
    const auto before = prefixCollectives;
    CHECK_THROWS(Batch::OwnerPrefix(space, {}));
    CHECK(Batch::OwnerPrefix(space, control).Publication() == space.Publication());
    if (ranks.size > 1)
        CHECK_THROWS(Batch::OwnerPrefix(space, reversed));
    CHECK(prefixCollectives == before);

    if (prefix == MPI_COMM_NULL)
    {
        CHECK(space.Cells().NumLocal() == 0);
        return;
    }
    const auto destination = R::CommunicationContext::Duplicate(prefix);
    MPI_Comm_free(&prefix);
    const auto count = prefixCollectives;
    if (owners < ranks.size && full.RankLeafCount(owners))
        CHECK_THROWS(Batch::OwnerPrefix(original, destination));
    const auto result = Batch::OwnerPrefix(space, destination);
    CHECK(prefixCollectives == count);
    const auto &tree = result.Mesh().Topology();
    const auto &cells = result.Cells();
    CHECK(tree.Context() == destination);
    CHECK(cells.Communication() == destination);
    CHECK(tree.Size() == owners);
    CHECK(tree.Rank() == ranks.rank);
    CHECK(tree.Generation() == restricted.Generation());
    CHECK(tree.Codec().Ordering() == order);
    CHECK(tree.OwnedKeys().Identity() == restricted.OwnedKeys().Identity());
    CHECK(tree.Directory().Cuts() == std::vector<uint64_t>(cuts.begin(), cuts.begin() + owners + 1));
    CHECK(result.Mesh().BoundaryZones() == zones);
    CHECK(result.Mesh().Periodic().Mask() == periodic.Mask());
    CHECK(result.Mesh().Root().origin == root.origin);
    CHECK(result.Mesh().Root().side == root.side);
    CHECK(cells.NumGlobal() == space.Cells().NumGlobal());
    CHECK(cells.NumLocal() == space.Cells().NumLocal());
    CHECK_FALSE(cells.SameOrder(space.Cells()));
    CHECK_THROWS(result.ValidateFor(space.Mesh()));
    CHECK(space.Mesh().Topology().Size() == ranks.size);
    CHECK(space.Cells().Communication() == control);

    const auto a = space.Mesh().AcquireRead(), b = result.Mesh().AcquireRead();
    const auto previous = a.HostView(), projected = b.HostView();
    CHECK(previous.cellKeys.data == projected.cellKeys.data);
    CHECK(previous.cellOwners.data == projected.cellOwners.data);
    CHECK(previous.faceOwners.data == projected.faceOwners.data);
    CHECK(previous.faceCells.data == projected.faceCells.data);
    CHECK(previous.faceKeys.data == projected.faceKeys.data);
    CHECK(previous.parentMaps.data == projected.parentMaps.data);
    CHECK(previous.cellFaces.data == projected.cellFaces.data);
    CHECK(previous.cellFaces.offsets == projected.cellFaces.offsets);
    CHECK(previous.cellFaceBits.data == projected.cellFaceBits.data);
    for (Row i = 0; i < cells.NumLocal(); ++i)
    {
        const auto global = cells.LocalToGlobal(i);
        CHECK(global == space.Cells().LocalToGlobal(i));
        CHECK(cells.Owner(global) == projected.cellOwners(i, 0));
        CHECK(cells.OwnerLocalRow(global) == projected.cellOwners(i, 1));
    }

    // The ordinary Runtime halo must now reach only the new prefix peers.
    const auto payload = R::BuildArrayRows<Row>(size_t(cells.NumOwned()), [](size_t)
                                                { return size_t(1); }, [&](size_t i, auto out)
                                                { out[0] = cells.LocalToGlobal(Row(i)); }, 1);
    const auto route = cells.BuildRowTransferPlan();
    CHECK(route.Context() == destination);
    const auto ghosts = DNDS::Geom::Setup::Transfer(route, payload);
    const auto read = ghosts.Read();
    CHECK(ghosts.RowCount() == cells.NumGhost());
    for (Row i = 0; i < cells.NumGhost(); ++i)
        CHECK(read.View()(i, 0) == cells.LocalToGlobal(i + cells.NumOwned()));
}

TEST_CASE("Cartesian coupling publication projects locally onto an ordered owner prefix")
{
    CheckOwnerPrefix<2>(D::SfcOrdering::Hilbert);
    CheckOwnerPrefix<3>(D::SfcOrdering::Morton);
}
