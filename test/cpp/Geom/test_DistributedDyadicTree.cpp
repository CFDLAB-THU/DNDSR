#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Geom/DyadicTree/DistributedDyadicTree.hpp"
#include "Geom/DyadicTree/LeafContacts.hpp"
#include "Geom/Setup/MeshCredits.hpp"
#include "Geom/DyadicTree/LeafRepartition.hpp"
#include "DNDS/Runtime/Communication/DynamicRowTransfer.hpp"
#include <set>

namespace D = DNDS::Geom::DyadicTree;
namespace R = DNDS::Runtime;
static DNDS::MPIInfo mpi;

TEST_CASE("Tiny remote tree batches preserve all owner rows and explicit empty-rank service")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 12, 3, D::SfcOrdering::Hilbert);
    std::vector<D::LatticeBox<2>> boxes;
    if (!mpi.rank)
        boxes.push_back({{0, 0}, {4096, 4096}});
    const auto rows = tree.IntersectBoxes(boxes, 48, 40);
    if (!mpi.rank)
    {
        auto read = rows.leaves.Read();
        const auto hits = read.BorrowRow(0);
        REQUIRE(hits.size() == 64);
        for (size_t i = 0; i < hits.size(); ++i)
            CHECK(tree.Codec().Interval(hits[i].key).begin == (i << 18));
    }
    if (mpi.size > 1)
        CHECK(rows.rounds > 1);
    CHECK_THROWS(tree.IntersectBoxes(boxes, 48, 39));
    CHECK_NOTHROW(tree.IntersectBoxes(boxes));
}

static int UniformOwner(uint64_t ordinal, uint64_t count)
{
    const auto quotient = count / uint64_t(mpi.size), remainder = count % uint64_t(mpi.size);
    const auto extra = (quotient + 1) * remainder;
    return ordinal < extra ? int(ordinal / (quotient + 1)) : int(remainder + (ordinal - extra) / quotient);
}

template <int dim>
static void CheckUniformQueries(unsigned level, D::SfcOrdering ordering)
{
    constexpr unsigned height = 4;
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<dim>::Uniform(context, height, level, ordering);
    const uint64_t global = uint64_t(1) << (dim * level);
    CHECK(tree.OwnedCount() == DNDS::index(global / mpi.size + (uint64_t(mpi.rank) < global % mpi.size)));
    CHECK(tree.Directory().Cuts().size() == size_t(mpi.size + 1));
    auto alias = tree.OwnedKeys();
    CHECK_THROWS(alias.Write());
    CHECK(alias.Layout().Stride() == dim + 1);

    // Exercise the host-only external table contract, including empty ranks.
    // Nonlogical padding must never become a key or change the stored order.
    R::Array<uint32_t> pitched(R::RowLayout::Dense(tree.OwnedCount(), dim + 1, dim + 3));
    {
        auto write = pitched.Write();
        auto out = write.template View<R::FixedRows<dim + 1, dim + 3>>();
        for (DNDS::index i = 0; i < tree.OwnedCount(); ++i)
        {
            const auto key = tree.OwnedNode(i);
            for (int d = 0; d < dim; ++d)
                out(i, d) = key.anchor[d];
            out(i, dim) = key.level;
        }
    }
    const auto imported = D::DistributedDyadicTree<dim>::FromOwnedArray(context, height, ordering, pitched);
    CHECK(imported.OwnedKeys().Identity() == pitched.Identity());
    CHECK_THROWS(pitched.Write());
    REQUIRE(imported.OwnedCount() == tree.OwnedCount());
    for (DNDS::index i = 0; i < tree.OwnedCount(); ++i)
        CHECK(imported.OwnedNode(i) == tree.OwnedNode(i));

    std::vector<std::array<uint32_t, dim>> points;
    // Include ranks serving geometry without issuing any local query.
    if (mpi.rank % 2 || mpi.rank == mpi.size - 1)
        for (uint32_t value : {0u, 1u, 3u, 4u, 7u, 8u, 12u, 15u})
        {
            std::array<uint32_t, dim> point;
            point.fill(value);
            points.push_back(point);
        }
    const auto locations = tree.LocateLeaves(points);
    CHECK_NOTHROW(tree.ValidateFor(locations));
    const auto separate = D::DistributedDyadicTree<dim>::Uniform(context, height, level, ordering);
    CHECK_THROWS(separate.ValidateFor(locations));
    auto pointRead = locations.leaves.Read();
    CHECK(locations.generation == tree.Generation());
    CHECK(locations.leaves.RowCount() == DNDS::index(points.size()));
    const uint64_t side = uint64_t(1) << (height - level);
    for (size_t query = 0; query < points.size(); ++query)
    {
        REQUIRE(pointRead.View()[DNDS::index(query)].size() == 1);
        const auto found = pointRead.View()(DNDS::index(query), 0);
        CHECK(found.key.level == level);
        for (int axis = 0; axis < dim; ++axis)
            CHECK(found.key.anchor[axis] == (points[query][axis] / side) * side);
        const auto ordinal = tree.Codec().Encode(points[query]) >> (dim * (height - level));
        CHECK(found.owner == UniformOwner(ordinal, global));
    }

    std::vector<D::LatticeBox<dim>> boxes;
    if (mpi.rank % 2 == 0)
    {
        D::LatticeBox<dim> whole;
        whole.upper.fill(16);
        boxes.push_back(whole);
        for (auto range : {std::array<uint64_t, 2>{0, 0}, {4, 4}, {3, 9}, {16, 16}})
        {
            D::LatticeBox<dim> box;
            box.lower.fill(range[0]);
            box.upper.fill(range[1]);
            boxes.push_back(box);
        }
        D::LatticeBox<dim> plane = whole;
        plane.lower[0] = plane.upper[0] = 8;
        boxes.push_back(plane);
    }
    const auto matches = tree.IntersectBoxes(boxes);
    const auto read = matches.leaves.Read();
    for (size_t query = 0; query < boxes.size(); ++query)
    {
        std::set<D::DyadicNodeKey<dim>> expected, actual;
        // Small independent Cartesian oracle in the test only. Production
        // queries never enumerate global leaves on a requesting rank.
        for (uint64_t lex = 0; lex < global; ++lex)
        {
            D::DyadicNodeKey<dim> key;
            key.level = uint8_t(level);
            auto digits = lex;
            bool intersects = true;
            for (int axis = 0; axis < dim; ++axis)
            {
                key.anchor[axis] = uint32_t((digits % (uint64_t(1) << level)) * side);
                digits >>= level;
                intersects = intersects && key.anchor[axis] <= boxes[query].upper[axis] &&
                             uint64_t(key.anchor[axis]) + side >= boxes[query].lower[axis];
            }
            if (intersects)
                expected.insert(key);
        }
        for (const auto &found : read.View()[DNDS::index(query)])
        {
            CHECK(found.owner == UniformOwner(tree.Codec().Interval(found.key).begin >> (dim * (height - level)), global));
            CHECK(actual.insert(found.key).second);
        }
        CHECK(actual == expected);
    }
    const auto sent = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(matches.counters.exchange.sentBytes, context->Communicator());
    const auto received = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(matches.counters.exchange.receivedBytes, context->Communicator());
    CHECK(sent == received);
    const auto empty = tree.IntersectBoxes({});
    CHECK(empty.leaves.RowCount() == 0);
    CHECK(empty.counters.exchange.sentRows == 0);
}

TEST_CASE("Distributed dyadic queries match independent closed-box and half-open point oracles")
{
    for (const auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        CheckUniformQueries<2>(0, order);
        CheckUniformQueries<2>(2, order);
        CheckUniformQueries<3>(2, order);
    }
}

template <int dim>
static void CheckLogicalDepthIndependence(D::SfcOrdering ordering)
{
    using Tree = D::DistributedDyadicTree<dim>;
    constexpr unsigned referenceHeight = 4;
    constexpr unsigned extraBits = D::DyadicTopology<dim>::MaxHeight - referenceHeight;
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    auto make = [&](unsigned height)
    {
        auto tree = Tree::Uniform(context, height, 1, ordering);
        std::array<uint32_t, dim> point;
        point.fill(uint32_t(7) << (height - referenceHeight));
        for (unsigned step = 0; step < 3; ++step)
        {
            std::vector<uint8_t> selected(size_t(tree.OwnedCount()), 0);
            const auto code = tree.Codec().Encode(point);
            for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
                selected[size_t(row)] = tree.Codec().Interval(tree.OwnedNode(row)).Contains(code);
            tree = tree.RefineOwned(selected);
        }
        return tree.Repartition(tree.WeightedCuts(std::vector<double>(size_t(tree.OwnedCount()), 1.)));
    };
    const auto shallow = make(referenceHeight);
    const auto deep = make(D::DyadicTopology<dim>::MaxHeight);
    CHECK(shallow.OwnedCount() == deep.OwnedCount());
    // Only the coordinate/code precision changes. The actual adaptive tree,
    // partition and queries have exactly the same physical geometry.
    auto normalized = [](D::DyadicNodeKey<dim> key)
    {
        for (auto &coordinate : key.anchor)
            coordinate >>= extraBits;
        return key;
    };
    for (DNDS::index row = 0; row < shallow.OwnedCount(); ++row)
        CHECK(shallow.OwnedNode(row) == normalized(deep.OwnedNode(row)));
    auto check = [&](const D::LeafQueryResult<dim> &a, const D::LeafQueryResult<dim> &b)
    {
        REQUIRE(a.leaves.RowCount() == b.leaves.RowCount());
        const auto ar = a.leaves.Read(), br = b.leaves.Read();
        for (DNDS::index row = 0; row < a.leaves.RowCount(); ++row)
        {
            REQUIRE(ar.View()[row].size() == br.View()[row].size());
            for (size_t slot = 0; slot < ar.View()[row].size(); ++slot)
            {
                const auto &left = ar.View()[row][slot], &right = br.View()[row][slot];
                CHECK(left.key == normalized(right.key));
                CHECK(left.owner == right.owner);
                CHECK(left.local == right.local);
            }
        }
        CHECK(a.counters.routeNodeVisits == b.counters.routeNodeVisits);
        CHECK(a.counters.localNodeVisits == b.counters.localNodeVisits);
        CHECK(a.counters.servedQueries == b.counters.servedQueries);
        CHECK(a.counters.exchange.sentRows == b.counters.exchange.sentRows);
        CHECK(a.counters.exchange.receivedRows == b.counters.exchange.receivedRows);
    };
    std::vector<std::array<uint32_t, dim>> shallowPoints, deepPoints;
    std::vector<D::LatticeBox<dim>> shallowBoxes, deepBoxes;
    if (mpi.rank % 2 || mpi.rank == mpi.size - 1)
        for (uint32_t value : {0u, 1u, 4u, 7u, 8u, 15u})
        {
            std::array<uint32_t, dim> point;
            point.fill(value);
            shallowPoints.push_back(point);
            point.fill(value << extraBits);
            deepPoints.push_back(point);
        }
    if (mpi.rank % 2 == 0)
        for (auto range : {std::array<uint64_t, 2>{0, 16}, {0, 0}, {4, 4}, {3, 9}, {16, 16}})
        {
            D::LatticeBox<dim> box;
            box.lower.fill(range[0]);
            box.upper.fill(range[1]);
            shallowBoxes.push_back(box);
            box.lower.fill(range[0] << extraBits);
            box.upper.fill(range[1] << extraBits);
            deepBoxes.push_back(box);
        }
    check(shallow.LocateLeaves(shallowPoints), deep.LocateLeaves(deepPoints));
    check(shallow.IntersectBoxes(shallowBoxes), deep.IntersectBoxes(deepBoxes));
    std::vector<D::FaceNeighborQuery<dim>> shallowFaces, deepFaces;
    for (DNDS::index row = 0; row < shallow.OwnedCount(); ++row)
        for (unsigned axis = 0; axis < unsigned(dim); ++axis)
            for (bool upper : {false, true})
            {
                shallowFaces.push_back({shallow.OwnedNode(row), axis, upper});
                deepFaces.push_back({deep.OwnedNode(row), axis, upper});
            }
    check(shallow.FaceLeafNeighbors(shallowFaces), deep.FaceLeafNeighbors(deepFaces));
}

TEST_CASE("Batched tree queries preserve local and remote order and accounting across setup workers")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 7, 3, D::SfcOrdering::Hilbert);
    std::vector<D::LatticeBox<2>> pattern;
    for (unsigned i = 0; i < 32; ++i)
    {
        D::LatticeBox<2> box;
        box.lower = {i * 4u, 48};
        box.upper = {i * 4u + 4, 64};
        pattern.push_back(box);
    }
    const auto small = tree.IntersectBoxes(pattern);
    constexpr size_t copies = 137;
    std::vector<D::LatticeBox<2>> large;
    for (size_t i = 0; i < copies; ++i)
        large.insert(large.end(), pattern.begin(), pattern.end());
    const auto batch = tree.IntersectBoxes(large);
    CHECK(batch.localOnly == copies * small.localOnly);
    CHECK(batch.counters.servedQueries == copies * small.counters.servedQueries);
    CHECK(batch.counters.localNodeVisits == copies * small.counters.localNodeVisits);
    CHECK(batch.counters.routeNodeVisits == copies * small.counters.routeNodeVisits);
    const auto expected = small.leaves.Read(), actual = batch.leaves.Read();
    for (size_t i = 0; i < large.size(); ++i)
    {
        const auto lhs = expected.BorrowRow(i % pattern.size());
        const auto rhs = actual.BorrowRow(i);
        REQUIRE(lhs.size() == rhs.size());
        for (size_t j = 0; j < lhs.size(); ++j)
        {
            CHECK(lhs[j].key == rhs[j].key);
            CHECK(lhs[j].local == rhs[j].local);
            CHECK(lhs[j].owner == rhs[j].owner);
        }
    }
    if (mpi.rank == 0)
        large.back().upper[1] = 129;
    CHECK_THROWS(tree.IntersectBoxes(large));
}

TEST_CASE("Logical maximum depth does not rasterize sparse tree queries")
{
    for (const auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        CheckLogicalDepthIndependence<2>(order);
        CheckLogicalDepthIndependence<3>(order);
    }
}

TEST_CASE("Distributed tree rejects local input failure collectively and remains usable")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    using Tree = D::DistributedDyadicTree<2>;
    const auto tree = Tree::Uniform(context, 4, 2, D::SfcOrdering::Morton);
    std::vector<D::LatticeBox<2>> boxes;
    if (!mpi.rank)
        boxes.push_back({{0, 0}, {17, 1}});
    CHECK_THROWS(tree.IntersectBoxes(boxes));
    std::vector<std::array<uint32_t, 2>> points;
    if (mpi.rank == mpi.size - 1)
        points.push_back({16, 0});
    CHECK_THROWS(tree.LocateLeaves(points));
    CHECK_NOTHROW(tree.IntersectBoxes({}));

    std::vector<D::DyadicNodeKey<2>> invalid;
    for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
        invalid.push_back(tree.OwnedNode(row));
    if (!mpi.rank)
        invalid.push_back(invalid.front());
    CHECK_THROWS(Tree::FromOwned(context, 4, D::SfcOrdering::Morton, invalid));
    if (mpi.size > 1)
    {
        std::vector<D::DyadicNodeKey<2>> root;
        if (!mpi.rank)
            root.push_back({});
        CHECK_THROWS(Tree::FromOwned(context, 4, mpi.rank ? D::SfcOrdering::Hilbert : D::SfcOrdering::Morton, root));
    }
}

template <int dim>
static void CheckTransitions(D::SfcOrdering ordering)
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    using Tree = D::DistributedDyadicTree<dim>;
    auto tree = Tree::Uniform(context, 4, 0, ordering);
    D::TreeCellProvenance<dim> refineSources;
    tree = tree.RefineOwned(std::vector<uint8_t>(size_t(tree.OwnedCount()), 1), &refineSources);
    CHECK(tree.Generation() == 2);
    CHECK(refineSources.sourceGeneration == 1);
    CHECK(refineSources.sourcePublication);
    {
        const auto sources = refineSources.sources.Read();
        for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
        {
            CHECK(sources.View()[row].size() == 1);
            CHECK(sources.View()(row, 0).key.level == 0);
            CHECK(sources.View()(row, 0).owner == 0);
        }
    }
    R::Array<double> values(R::RowLayout::Dense(size_t(tree.OwnedCount()), 2, 5));
    {
        auto write = values.Write();
        for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
        {
            write.View()(row, 0) = double(tree.Codec().Interval(tree.OwnedNode(row)).begin);
            write.View()(row, 1) = 17;
        }
    }
    const auto cuts = tree.WeightedCuts(std::vector<double>(size_t(tree.OwnedCount()), 1.));
    std::optional<R::RowTransferPlan> route;
    const auto distributed = tree.Repartition(cuts, &route);
    if (route)
    {
        R::DynamicRowTransfer transfer(*route, values.SharedStorage(), R::ElementSchema::For<double>());
        transfer.Wait();
        values = R::Array<double>::FromSharedStorage(transfer.Commit());
    }
    CHECK(values.Layout().Kind() == R::RowLayoutKind::Table);
    CHECK(values.Layout().Width() == 2);
    CHECK(values.Layout().Stride() == 5);
    CHECK(values.RowCount() == distributed.OwnedCount());
    {
        const auto read = values.Read();
        for (DNDS::index row = 0; row < distributed.OwnedCount(); ++row)
        {
            CHECK(read.View()(row, 0) == double(distributed.Codec().Interval(distributed.OwnedNode(row)).begin));
            CHECK(read.View()(row, 1) == 17);
        }
    }
    D::TreeCellProvenance<dim> coarseSources;
    auto coarse = distributed.CoarsenOwned(std::vector<uint8_t>(size_t(distributed.OwnedCount()), 1), &coarseSources);
    CHECK(coarse.OwnedCount() == (mpi.rank == 0 ? 1 : 0));
    if (!mpi.rank)
    {
        CHECK(coarse.OwnedNode(0) == coarse.Topology().Root());
        const auto read = coarseSources.sources.Read();
        CHECK(read.View()[0].size() == size_t(1u << dim));
        std::set<D::DyadicNodeKey<dim>> children;
        for (const auto &child : read.View()[0])
            CHECK(children.insert(child.key).second);
    }
    // One missing vote must preserve the entire family and its distribution.
    std::vector<uint8_t> incomplete(size_t(distributed.OwnedCount()), 1);
    if (!mpi.rank)
        incomplete.front() = 0;
    const auto unchanged = distributed.CoarsenOwned(incomplete);
    CHECK(unchanged.Generation() == distributed.Generation());
    CHECK(unchanged.OwnedKeys().Identity() == distributed.OwnedKeys().Identity());
    auto invalidWeights = std::vector<double>(size_t(distributed.OwnedCount()), 1.);
    if (!mpi.rank)
        invalidWeights.front() = 0;
    CHECK_THROWS(distributed.WeightedCuts(invalidWeights));
}

TEST_CASE("Distributed refine, sibling coarsen and weighted migration preserve geometry and field layout")
{
    for (const auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        CheckTransitions<2>(order);
        CheckTransitions<3>(order);
    }
}

template <int dim>
static void CheckBalance(D::SfcOrdering ordering)
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    using Tree = D::DistributedDyadicTree<dim>;
    auto tree = Tree::Uniform(context, 4, 1, ordering);
    // Refine one chain crossing the middle plane. Other root children stay
    // coarse, making the face-2:1 violation independently known.
    std::array<uint32_t, dim> point;
    point.fill(7);
    for (unsigned step = 0; step < 3; ++step)
    {
        std::vector<uint8_t> marked(size_t(tree.OwnedCount()), 0);
        const auto code = tree.Codec().Encode(point);
        for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
            marked[size_t(row)] = tree.Codec().Interval(tree.OwnedNode(row)).Contains(code);
        tree = tree.RefineOwned(marked);
    }
    CHECK_THROWS(tree.Balance(0));
    D::BalanceCounters counts;
    const auto balanced = tree.Balance(4, &counts);
    CHECK(counts.rounds > 0);
    CHECK(counts.rounds <= 4);
    std::vector<D::FaceNeighborQuery<dim>> faces;
    for (DNDS::index row = 0; row < balanced.OwnedCount(); ++row)
        for (unsigned axis = 0; axis < dim; ++axis)
            for (bool upper : {false, true})
                faces.push_back({balanced.OwnedNode(row), axis, upper});
    const auto adjacent = balanced.FaceLeafNeighbors(faces);
    const auto read = adjacent.leaves.Read();
    for (size_t query = 0; query < faces.size(); ++query)
    {
        const auto &face = faces[query];
        const auto box = balanced.Bounds(face.node);
        const bool boundary = face.upper ? box.upper[face.axis] == balanced.Topology().LatticeSize() : box.lower[face.axis] == 0;
        CHECK(read.View()[DNDS::index(query)].size() <= size_t(1u << (dim - 1)));
        CHECK((read.View()[DNDS::index(query)].size() == 0) == boundary);
        uint64_t area = 0;
        for (const auto &neighbor : read.View()[DNDS::index(query)])
        {
            CHECK(std::abs(int(neighbor.key.level) - int(face.node.level)) <= 1);
            const auto other = balanced.Bounds(neighbor.key);
            uint64_t patch = 1;
            for (unsigned axis = 0; axis < dim; ++axis)
                if (axis != face.axis)
                    patch *= std::min(box.upper[axis], other.upper[axis]) - std::max(box.lower[axis], other.lower[axis]);
            area += patch;
        }
        uint64_t sideArea = 1;
        for (int axis = 1; axis < dim; ++axis)
            sideArea *= balanced.Topology().Side(face.node);
        CHECK(area == (boundary ? 0 : sideArea));
    }
    const auto unchanged = balanced.Balance(0);
    CHECK(unchanged.OwnedKeys().Identity() == balanced.OwnedKeys().Identity());
}

TEST_CASE("Nearest weighted cuts bound prefix discrepancies and take the earlier midpoint")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 1, 1, order);
        for (auto weights : {std::array<double, 4>{49, 15, 18, 18}, {40, 20, 20, 20}, {97, 1, 1, 1}})
        {
            std::vector<double> local;
            for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
                local.push_back(weights.at(tree.Codec().Interval(tree.OwnedNode(row)).begin));
            const auto cuts = tree.WeightedCuts(local, D::CutRule::NearestPrefix);
            const auto first = tree.WeightedCuts(local, D::CutRule::FirstCrossing);
            CHECK(std::is_sorted(cuts.begin(), cuts.end()));
            for (int rank = 1; rank < mpi.size; ++rank)
            {
                const auto target = 100. * rank / mpi.size;
                double best = target, prefix = 0;
                size_t edge = 0;
                for (size_t i = 0; i < weights.size(); ++i)
                {
                    prefix += weights[i];
                    if (std::abs(prefix - target) < best)
                    {
                        best = std::abs(prefix - target);
                        edge = i + 1;
                    }
                }
                CHECK(cuts[rank] == edge);
                CHECK(best <= *std::max_element(weights.begin(), weights.end()) / 2);
            }
            if (mpi.size == 2 && weights[0] != 97)
            {
                CHECK(first[1] == 2);
                CHECK(cuts[1] == 1);
            }
            const auto migrated = tree.Repartition(cuts);
            CHECK(uint64_t(migrated.OwnedCount()) == cuts[mpi.rank + 1] - cuts[mpi.rank]);
        }
    }
}

TEST_CASE("Distributed face balance repairs cross-rank level jumps without truncating neighbors")
{
    for (const auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        CheckBalance<2>(order);
        CheckBalance<3>(order);
    }
}

// These fixtures are deliberately tiny. The independent all-pairs oracle is
// test-only; the implementation stores only local/requested boundary rows.
template <int dim>
static void CheckContactModes(D::SfcOrdering order, bool edgeFixture, unsigned height)
{
    using Tree = D::DistributedDyadicTree<dim>;
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    auto tree = Tree::Uniform(context, height, 1, order);
    const uint32_t half = uint32_t(1) << (height - 1);
    for (unsigned step = 0; step < 2; ++step)
    {
        std::vector<uint8_t> flags(size_t(tree.OwnedCount()), 0);
        for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
        {
            const auto key = tree.OwnedNode(row);
            if (step == 0)
            {
                bool nonzero = false;
                for (auto v : key.anchor)
                    nonzero = nonzero || v != 0;
                flags[size_t(row)] = nonzero && (!edgeFixture || key.anchor[dim - 1] == 0);
            }
            else
            {
                bool chosen = key.level == 2;
                for (int axis = 0; axis < dim; ++axis)
                    chosen = chosen && key.anchor[axis] == (edgeFixture && axis == dim - 1 ? 0 : half);
                flags[size_t(row)] = chosen;
            }
        }
        tree = tree.RefineOwned(flags);
    }
    CHECK(tree.IsBalanced(D::BalanceMode::Face));
    CHECK(tree.IsBalanced(D::BalanceMode::FaceEdge) == (!edgeFixture && dim == 3));
    CHECK_FALSE(tree.IsBalanced(D::BalanceMode::Full));
    const auto originalGeneration = tree.Generation();
    const auto originalKeys = tree.OwnedKeys().Identity();
    std::vector<D::LatticeBox<dim>> whole(1);
    whole[0].upper.fill(tree.Topology().LatticeSize());
    const auto global = tree.IntersectBoxes(whole);
    const auto all = global.leaves.Read();
    for (auto mode : {D::BalanceMode::Face, D::BalanceMode::FaceEdge, D::BalanceMode::Full})
    {
        std::vector<D::DyadicNodeKey<dim>> queries;
        for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
            queries.push_back(tree.OwnedNode(row));
        // Include a virtual parent to catch accidental interior descendants.
        queries.push_back(tree.Topology().Root());
        const auto actual = tree.BoundaryLeafNeighbors(queries, mode);
        const auto read = actual.leaves.Read();
        for (size_t row = 0; row < queries.size(); ++row)
        {
            std::set<D::DyadicNodeKey<dim>> expected, found;
            const auto a = tree.Bounds(queries[row]);
            for (const auto &leaf : all.View()[0])
            {
                const auto b = tree.Bounds(leaf.key);
                unsigned contacts = 0;
                bool intersects = true;
                for (int axis = 0; axis < dim; ++axis)
                {
                    intersects = intersects && a.lower[axis] <= b.upper[axis] && b.lower[axis] <= a.upper[axis];
                    contacts += a.lower[axis] == b.upper[axis] || a.upper[axis] == b.lower[axis];
                }
                if (intersects && contacts && contacts <= unsigned(mode))
                    expected.insert(leaf.key);
            }
            for (const auto &leaf : read.View()[DNDS::index(row)])
                found.insert(leaf.key);
            CHECK(found == expected);
            CHECK(found.size() == read.View()[DNDS::index(row)].size());
        }
        if (!tree.IsBalanced(mode))
            CHECK_THROWS(tree.Balance(mode, 0));
        D::BalanceCounters counts;
        const auto repaired = tree.Balance(mode, height, &counts, true);
        CHECK(repaired.IsBalanced(mode));
        CHECK(counts.mode == mode);
        CHECK(repaired.Balance(mode, 0).OwnedKeys().Identity() == repaired.OwnedKeys().Identity());
        CHECK(tree.Generation() == originalGeneration);
        CHECK(tree.OwnedKeys().Identity() == originalKeys);
    }
    CHECK_THROWS(tree.IsBalanced(static_cast<D::BalanceMode>(0)));
    if (mpi.size > 1)
        CHECK_THROWS(tree.Balance(mpi.rank ? D::BalanceMode::Face : D::BalanceMode::Full, height));
}

TEST_CASE("Contact balance distinguishes faces edges and corners at arbitrary logical depth")
{
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
        for (unsigned height : {3u, 20u})
        {
            CheckContactModes<2>(order, false, height);
            CheckContactModes<3>(order, true, height);
            CheckContactModes<3>(order, false, height);
        }
}

namespace
{
    thread_local MPI_Comm leafGroup = MPI_COMM_NULL, secondGroup = MPI_COMM_NULL;
    thread_local int memberVotes = 0;
    struct LeafGroupProbe
    {
        explicit LeafGroupProbe(MPI_Comm group, MPI_Comm second = MPI_COMM_NULL)
        {
            leafGroup = group;
            secondGroup = second;
            memberVotes = 0;
        }
        ~LeafGroupProbe() { leafGroup = secondGroup = MPI_COMM_NULL; }
    };

    template <int dim>
    void CompareRecut(const D::DistributedDyadicTree<dim> &source, const std::vector<uint64_t> &cuts,
                      const D::LeafRepartition::Output &result)
    {
        std::optional<R::RowTransferPlan> route;
        const auto reference = source.Repartition(cuts, &route);
        const auto &moved = std::get<D::LeafRepartition::Result<dim>>(result);
        REQUIRE(route);
        CHECK(moved.leaves.Context() == source.Context());
        CHECK(moved.leaves.SendRows() == route->SendRows());
        CHECK(moved.leaves.ReceiveRows() == route->ReceiveRows());
        CHECK(moved.tree.Context() == source.Context());
        CHECK(moved.tree.Generation() == reference.Generation());
        CHECK(moved.tree.Directory().Cuts() == cuts);
        for (int r = 0; r < source.Size(); ++r)
            CHECK(moved.tree.RankLeafCount(r) == reference.RankLeafCount(r));
        REQUIRE(moved.tree.OwnedCount() == reference.OwnedCount());
        for (DNDS::index row = 0; row < reference.OwnedCount(); ++row)
            CHECK(moved.tree.OwnedNode(row) == reference.OwnedNode(row));
    }
}

extern "C" int MPI_Allreduce(const void *send, void *receive, int count, MPI_Datatype type, MPI_Op operation, MPI_Comm comm)
{
    if (comm == leafGroup || comm == secondGroup)
        ++memberVotes;
    return PMPI_Allreduce(send, receive, count, type, operation, comm);
}

extern "C" int MPI_Alltoall(const void *source, int send, MPI_Datatype sourceType, void *destination, int receive,
                            MPI_Datatype destinationType, MPI_Comm comm)
{
    if (comm == leafGroup || comm == secondGroup)
        ++memberVotes;
    return PMPI_Alltoall(source, send, sourceType, destination, receive, destinationType, comm);
}

template <int dim>
static void CompareContacts(const D::LeafContacts::Input<dim> &input)
{
    D::LeafFaceContacts<dim> expected;
    D::BalanceCounters stats;
    input.tree.Balance(input.mode, 0, &stats, false, input.periodicMask, &expected, input.budget);
    CHECK(input.refine == std::vector<uint8_t>(size_t(input.tree.OwnedCount()), 0));
    const auto &actual = *input.faces;
    CHECK(actual.Matches(input.tree, input.periodicMask));
    REQUIRE(actual.SideCount() == expected.SideCount());
    for (size_t side = 0; side < expected.SideCount(); ++side)
    {
        REQUIRE(actual[side].count == expected[side].count);
        for (unsigned i = 0; i < expected[side].count; ++i)
        {
            const auto &a = actual[side].neighbors[i], &b = expected[side].neighbors[i];
            CHECK(a.key == b.key);
            CHECK(a.owner == b.owner);
            CHECK(a.local == b.local);
        }
    }
    const auto &q = input.counters;
    CHECK(q.probes == stats.queries.probes);
    CHECK(q.remoteProbes == stats.queries.remoteProbes);
    CHECK(q.servedQueries == stats.queries.servedQueries);
    CHECK(q.peakPending <= input.budget);
    CHECK(q.peakReceived <= input.budget);
    // Control packets and envelopes depend on how many slots share
    // the window. Check the physical traffic bounds and the exact logical
    // request/reply counts independently of that batching.
    const auto probes = q.remoteProbes;
    const auto received = q.servedQueries - (q.probes - probes);
    uint64_t remoteNeighbors = 0;
    for (size_t side = 0; side < actual.SideCount(); ++side)
        for (unsigned i = 0; i < actual[side].count; ++i)
            remoteNeighbors += actual[side].neighbors[i].owner != input.tree.Rank();
    CHECK(q.exchange.sentRows >= probes);
    CHECK(q.exchange.receivedRows >= received);
    CHECK(q.exchange.sentRows + q.exchange.receivedRows >= probes + received + remoteNeighbors);
    CHECK(q.exchange.sentBytes >= probes * (dim + 3) * sizeof(DNDS::index));
    CHECK(q.exchange.receivedBytes >= received * (dim + 3) * sizeof(DNDS::index));
}

TEST_CASE("Mesh credit pool bounds all-to-one probes, retries and replies across more slots than credits")
{
    namespace S = DNDS::Geom::Setup;
    struct Lane : S::MeshMember
    {
        struct Packet
        {
            int peer;
            size_t id;
        };
        std::vector<Packet> pending;
        size_t row = 0, accepted = 0;
        explicit Lane(DNDS::MPIInfo group) : MeshMember(group) {}
        std::string Describe() const { return "pooled"; }
        S::MeshCreditLimit Capacity(bool mixed) const
        {
            if (!mixed)
                return 1;
            return slot == 1 ? S::MeshCreditLimit{1, 3} : S::MeshCreditLimit{3};
        }
        std::optional<Packet> Next(bool)
        {
            if (row == 4)
                return {};
            return Packet{mpi.size - 1, row++};
        }
    };
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    std::vector<std::optional<DNDS::MPIInfo>> inputs(6, mpi);
    inputs[2].reset();
    for (bool mixed : {false, true})
    {
        S::MeshGroup<Lane> group(mpi, context, inputs);
        const size_t budget = mixed ? 3 : 1;
        uint64_t round = 0;
        for (;; ++round)
        {
            S::MeshCredits<Lane> credits;
            if (!credits.Prepare(group, round, mixed))
                break;
            REQUIRE(round < 20 * uint64_t(mpi.size));
            uint64_t held = 0, sent = 0;
            for (Lane &lane : group.members)
            {
                const auto limit = lane.Capacity(mixed);
                CHECK(lane.pending.size() <= limit.rows);
                held += lane.pending.size() * limit.units;
                credits.Pack(lane, [&](const auto &packet)
                             {
                    CHECK(packet.id == lane.accepted);
                    ++lane.accepted;
                    sent += limit.units; });
            }
            CHECK(held <= budget);
            const auto received = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(sent, mpi.comm);
            CHECK(received > 0);
            CHECK(received <= budget);
            // With a one-record pool even the last lane must get a turn.
            if (!mixed && mpi.size == 1 && round == group.members.size() - 1)
                for (Lane &lane : group.members)
                    CHECK(lane.accepted == 1);
        }
        for (Lane &lane : group.members)
        {
            CHECK(lane.pending.empty());
            CHECK(lane.accepted == 4);
        }
    }
}

TEST_CASE("Grouped leaf contacts preserve periodic incidences, refinement and bounded traffic on overlapping subsets")
{
    using Batch = D::LeafContacts;
    const auto control = R::CommunicationContext::Duplicate(mpi.comm);
    std::vector<Batch::Slot> slots(5);
    CHECK_NOTHROW(Batch::Build(control, slots));
    // Ranks 1,0 in reversed order and ranks 1,2 in natural order. Rank
    // three participates only on control. At np=2 both groups are full.
    MPI_Comm a = MPI_COMM_NULL, b = MPI_COMM_NULL;
    MPI_Comm_split(mpi.comm, mpi.rank < 2 ? 0 : MPI_UNDEFINED, -mpi.rank, &a);
    MPI_Comm_split(mpi.comm, mpi.size <= 2 || mpi.rank == 1 || mpi.rank == 2 ? 0 : MPI_UNDEFINED, mpi.rank, &b);
    std::optional<D::DistributedDyadicTree<2>> plane, unbalanced;
    std::optional<D::DistributedDyadicTree<3>> volume, root;
    D::LeafFaceContacts<2> edges;
    D::LeafFaceContacts<3> faces, rootFaces;
    std::array<D::TreeQueryCounters, 5> counters;
    std::array<std::vector<uint8_t>, 5> marks;
    if (a != MPI_COMM_NULL)
    {
        const auto context = R::CommunicationContext::Adopt(a);
        auto tree = D::DistributedDyadicTree<2>::Uniform(context, 6, 1, D::SfcOrdering::Hilbert);
        const auto splitCorner = [](const auto &in)
        {
            std::vector<uint8_t> split(size_t(in.OwnedCount()));
            for (DNDS::index i = 0; i < in.OwnedCount(); ++i)
                split[i] = in.OwnedNode(i).anchor == std::array<uint32_t, 2>{0, 0};
            return in.RefineOwned(split);
        };
        plane.emplace(splitCorner(tree));
        unbalanced.emplace(splitCorner(*plane));
        marks[0] = {7};
        slots[0].emplace(Batch::Input<2>{*plane, D::BalanceMode::Full, 3, 1, counters[0], marks[0], std::ref(edges)});
        slots[3].emplace(Batch::Input<2>{*unbalanced, D::BalanceMode::Face, 1, 2, counters[3], marks[3]});
    }
    if (b != MPI_COMM_NULL)
    {
        const auto context = R::CommunicationContext::Adopt(b);
        volume.emplace(D::DistributedDyadicTree<3>::Uniform(context, 5, 1, D::SfcOrdering::Morton));
        root.emplace(D::DistributedDyadicTree<3>::Uniform(context, 5, 0, D::SfcOrdering::Hilbert));
        slots[2].emplace(Batch::Input<3>{*volume, D::BalanceMode::FaceEdge, 5, 8, counters[2], marks[2], std::ref(faces)});
        slots[4].emplace(Batch::Input<3>{*root, D::BalanceMode::Face, 7, 1, counters[4], marks[4], std::ref(rootFaces)});
    }
    auto bad = slots;
    if (!mpi.rank)
        std::get<Batch::Input<2>>(*bad[0]).budget = 0;
    CHECK_THROWS(Batch::Build(control, bad));
    if (plane)
        CHECK(marks[0] == std::vector<uint8_t>{7});
    {
        const LeafGroupProbe probe(plane ? plane->Context()->Communicator() : MPI_COMM_NULL,
                                   volume ? volume->Context()->Communicator() : MPI_COMM_NULL);
        Batch::Build(control, slots);
        CHECK(memberVotes == 0);
    }
    if (plane)
    {
        CompareContacts(std::get<Batch::Input<2>>(*slots[0]));
        // Only the coarse bottom right leaf touches a level-three leaf
        // across the x seam. This slot has no face reply phase of its own.
        REQUIRE(marks[3].size() == size_t(unbalanced->OwnedCount()));
        for (DNDS::index i = 0; i < unbalanced->OwnedCount(); ++i)
        {
            const auto anchor = unbalanced->OwnedNode(i).anchor;
            CHECK(marks[3][i] == uint8_t(anchor[0] == 32 && anchor[1] == 0));
        }
        CHECK(counters[3].peakReceived <= 2);
        CHECK(counters[3].peakPending <= 2);
    }
    if (volume)
    {
        CompareContacts(std::get<Batch::Input<3>>(*slots[2]));
        CompareContacts(std::get<Batch::Input<3>>(*slots[4]));
    }
    for (const auto &q : counters)
    {
        const auto sent = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(q.exchange.sentBytes, mpi.comm);
        const auto received = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(q.exchange.receivedBytes, mpi.comm);
        CHECK(sent == received);
    }
}

TEST_CASE("Grouped leaf recuts preserve standalone key order on empty and permuted ranks")
{
    using Batch = D::LeafRepartition;
    const auto control = R::CommunicationContext::Duplicate(mpi.comm);
    std::vector<std::optional<Batch::Input>> inputs(3);
    const auto empty = Batch::PrepareBatch(mpi, control, inputs);
    REQUIRE(empty.size() == inputs.size());
    CHECK_FALSE(empty[0]);
    if (mpi.size == 1)
        return;

    // Two dimensions share one reversed communicator, with an idle control
    // rank when possible. Both changed cuts include empty destinations.
    const bool member = mpi.size == 2 || mpi.rank + 1 < mpi.size;
    MPI_Comm comm = MPI_COMM_NULL;
    MPI_Comm_split(mpi.comm, member ? 0 : MPI_UNDEFINED, -mpi.rank, &comm);
    std::shared_ptr<R::CommunicationContext> domain;
    std::optional<D::DistributedDyadicTree<2>> plane;
    std::optional<D::DistributedDyadicTree<3>> volume;
    std::vector<uint64_t> first, second;
    if (member)
    {
        domain = R::CommunicationContext::Adopt(comm);
        const auto grid = D::DistributedDyadicTree<2>::Uniform(domain, 6, 2, D::SfcOrdering::Hilbert);
        std::vector<uint8_t> flags(size_t(grid.OwnedCount()), 0);
        if (!grid.Rank())
            flags.front() = 1;
        plane.emplace(grid.RefineOwned(flags));
        volume.emplace(D::DistributedDyadicTree<3>::Uniform(domain, 5, 1, D::SfcOrdering::Morton));
        first.assign(size_t(grid.Size()) + 1, 0);
        first.back() = plane->Topology().RootEnd();
        second.assign(first.size(), volume->Topology().RootEnd());
        second.front() = 0;
        inputs[0].emplace(Batch::Request<2>{*plane, first});
        inputs[2].emplace(Batch::Request<3>{*volume, second});
    }
    if (member)
        first[first.size() - 2] = 1; // Not a leaf edge.
    CHECK_THROWS(Batch::PrepareBatch(mpi, control, inputs));
    if (member)
        first[first.size() - 2] = 0;
    auto incomplete = inputs;
    if (mpi.rank == 0)
        incomplete[2].reset();
    CHECK_THROWS(Batch::PrepareBatch(mpi, control, incomplete));

    std::vector<std::optional<Batch::Output>> results;
    {
        const LeafGroupProbe probe(member ? domain->Communicator() : MPI_COMM_NULL);
        results = Batch::PrepareBatch(mpi, control, inputs);
        CHECK(memberVotes == 0);
    }
    REQUIRE(results.size() == inputs.size());
    CHECK_FALSE(results[1]);
    REQUIRE(bool(results[0]) == member);
    REQUIRE(bool(results[2]) == member);
    if (member)
    {
        CompareRecut(*plane, first, *results[0]);
        CompareRecut(*volume, second, *results[2]);
        // Re-expand from the two single owners. Every interior cut now
        // splits a sender's row range, and several old ranks have no keys.
        inputs[0].emplace(Batch::Request<2>{std::get<Batch::Result<2>>(*results[0]).tree, plane->Directory().Cuts()});
        inputs[2].emplace(Batch::Request<3>{std::get<Batch::Result<3>>(*results[2]).tree, volume->Directory().Cuts()});
    }
    const auto restored = Batch::PrepareBatch(mpi, control, inputs);
    if (member)
    {
        CompareRecut(std::get<Batch::Result<2>>(*results[0]).tree, plane->Directory().Cuts(), restored[0].value());
        CompareRecut(std::get<Batch::Result<3>>(*results[2]).tree, volume->Directory().Cuts(), restored[2].value());
    }
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    mpi.setWorld();
    int result;
    {
        doctest::Context context(argc, argv);
        result = context.run();
    }
    DNDS::MPI::Finalize();
    return result;
}
