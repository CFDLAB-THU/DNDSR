#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Geom/DyadicTree/DistributedDyadicTree.hpp"
#include "DNDS/Runtime/Communication/DynamicRowTransfer.hpp"
#include <set>

namespace D = DNDS::Geom::DyadicTree;
namespace R = DNDS::Runtime;
static DNDS::MPIInfo mpi;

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
