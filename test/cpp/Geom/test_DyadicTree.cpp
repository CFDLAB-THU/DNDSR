#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"
#include "Geom/DyadicTree/Sfc.hpp"
#include <random>
#include <set>

using namespace DNDS::Geom::DyadicTree;

template <int dim>
static void CheckCodec(unsigned height, SfcOrdering ordering)
{
    const SfcCodec<dim> codec(height, ordering);
    const auto &topology = codec.Topology();
    std::array<uint32_t, dim> previous{};
    for (uint64_t code = 0; code < topology.RootEnd(); ++code)
    {
        const auto point = codec.Decode(code);
        CHECK(codec.Encode(point) == code);
        if (code && ordering == SfcOrdering::Hilbert)
        {
            uint64_t distance = 0;
            for (int axis = 0; axis < dim; ++axis)
                distance += uint64_t(std::abs(int64_t(point[axis]) - previous[axis]));
            CHECK(distance == 1);
        }
        previous = point;
        for (unsigned level = 0; level <= height; ++level)
        {
            const auto node = codec.NodeAt(code, level);
            const auto span = codec.Interval(node);
            CHECK(span.Contains(code));
            CHECK(span.end - span.begin == (uint64_t(1) << (dim * (height - level))));
            const uint64_t side = topology.Side(node);
            for (int axis = 0; axis < dim; ++axis)
            {
                CHECK(point[axis] >= node.anchor[axis]);
                CHECK(uint64_t(point[axis]) < uint64_t(node.anchor[axis]) + side);
            }
        }
    }
    // Every geometric child tiles exactly one complete curve interval.
    for (unsigned level = 0; level < height; ++level)
    {
        const uint64_t stride = uint64_t(1) << (dim * (height - level));
        for (uint64_t first = 0; first < topology.RootEnd(); first += stride)
        {
            const auto parent = codec.NodeAt(first, level);
            std::set<unsigned> octants;
            for (unsigned ordinal = 0; ordinal < topology.ChildCount; ++ordinal)
            {
                const auto octant = codec.GeometricChild(parent, ordinal);
                CHECK(codec.CurveChild(parent, octant) == ordinal);
                octants.insert(octant);
                const auto child = topology.Child(parent, octant);
                CHECK(*topology.Parent(child) == parent);
                CHECK(topology.IsAncestor(parent, child));
                CHECK(codec.Interval(child).begin == first + ordinal * (stride >> dim));
                CHECK(codec.Interval(child).end == first + (ordinal + 1) * (stride >> dim));
            }
            CHECK(octants.size() == topology.ChildCount);
        }
    }
}

TEST_CASE("Dyadic codecs exhaustively preserve geometry, prefixes and Hilbert adjacency")
{
    for (unsigned height = 0; height <= 4; ++height)
        for (auto ordering : {SfcOrdering::Morton, SfcOrdering::Hilbert})
        {
            CAPTURE(height);
            CAPTURE(int(ordering));
            CheckCodec<2>(height, ordering);
            CheckCodec<3>(height, ordering);
        }
}

TEST_CASE("Dyadic Hilbert convention has pinned geometric orientation")
{
    const SfcCodec<2> codec(2, SfcOrdering::Hilbert);
    const std::array<std::array<uint32_t, 2>, 16> expected{{{0, 0}, {1, 0}, {1, 1}, {0, 1}, {0, 2}, {0, 3}, {1, 3}, {1, 2}, {2, 2}, {2, 3}, {3, 3}, {3, 2}, {3, 1}, {2, 1}, {2, 0}, {3, 0}}};
    for (size_t i = 0; i < expected.size(); ++i)
        CHECK(codec.Decode(i) == expected[i]);
    const SfcCodec<3> cube(1, SfcOrdering::Hilbert);
    const std::array<std::array<uint32_t, 3>, 8> corners{{{0, 0, 0}, {0, 0, 1}, {0, 1, 1}, {0, 1, 0}, {1, 1, 0}, {1, 1, 1}, {1, 0, 1}, {1, 0, 0}}};
    for (size_t i = 0; i < corners.size(); ++i)
        CHECK(cube.Decode(i) == corners[i]);
    CHECK(codec.Topology().Children(codec.Topology().Root()) ==
          SfcCodec<2>(2, SfcOrdering::Morton).Topology().Children({}));
}

template <int dim>
static void CheckDeepCodec()
{
    constexpr auto height = DyadicTopology<dim>::MaxHeight;
    std::mt19937_64 random(7231 + dim);
    for (auto order : {SfcOrdering::Morton, SfcOrdering::Hilbert})
    {
        const SfcCodec<dim> codec(height, order);
        const auto &topology = codec.Topology();
        for (unsigned sample = 0; sample < 2048; ++sample)
        {
            std::array<uint32_t, dim> point{};
            for (auto &coordinate : point)
                coordinate = uint32_t(random() & (topology.LatticeSize() - 1));
            const auto code = codec.Encode(point);
            CHECK(codec.Decode(code) == point);
            const auto level = unsigned(random() % (height + 1));
            const auto node = codec.NodeAt(code, level);
            CHECK(topology.Valid(node));
            CHECK(codec.Interval(node).Contains(code));
        }
        CHECK(codec.Interval({}).end == topology.RootEnd());
        CHECK_THROWS(codec.Decode(topology.RootEnd()));
        std::array<uint32_t, dim> outside{};
        outside[0] = uint32_t(topology.LatticeSize());
        CHECK_THROWS(codec.Encode(outside));
    }
}

TEST_CASE("Dyadic codecs enforce machine-depth and endpoint contracts")
{
    CheckDeepCodec<2>();
    CheckDeepCodec<3>();
    CHECK_THROWS(DyadicTopology<2>(32));
    CHECK_THROWS(DyadicTopology<3>(22));
    CHECK_THROWS(SfcCodec<2>(2, SfcOrdering(7)));
    const DyadicTopology<2> topology(3);
    CHECK_FALSE(topology.Valid({{1, 0}, 1}));
    CHECK_FALSE(topology.Valid({{8, 0}, 3}));
    CHECK_FALSE(topology.Valid({{0, 0}, 4}));
    CHECK_FALSE(topology.Parent({}));
    CHECK_THROWS(topology.Child({{0, 0}, 3}, 0));
    CHECK_THROWS(topology.Child({}, 4));
    CHECK_THROWS(topology.Sibling({}, 0));
    CHECK_THROWS(topology.FaceNeighborNode({}, 2, false));
    CHECK_THROWS(topology.NeighborNode({}, {2, 0}));
}

template <int dim>
static void CheckNeighbors()
{
    const DyadicTopology<dim> topology(3);
    DyadicNodeKey<dim> key;
    key.level = 2;
    key.anchor.fill(2);
    CHECK(topology.NeighborNodes(key, 1).size() == 2 * dim);
    CHECK(topology.NeighborNodes(key, 2).size() == (dim == 2 ? 4 : 12));
    if constexpr (dim == 3)
        CHECK(topology.NeighborNodes(key, 3).size() == 8);
    for (unsigned axis = 0; axis < dim; ++axis)
    {
        const auto neighbor = topology.FaceNeighborNode(key, axis, true);
        REQUIRE(neighbor);
        CHECK(*topology.FaceNeighborNode(*neighbor, axis, false) == key);
        CHECK(topology.CommonAncestor(key, *neighbor).level < key.level);
        CHECK_FALSE(topology.FaceNeighborNode({}, axis, true));
        CHECK_FALSE(topology.FaceNeighborNode({}, axis, false));
    }
    const auto child = topology.Child(key, 0);
    CHECK(topology.CommonAncestor(child, key) == key);
    CHECK(topology.CommonAncestor(key, key) == key);
    CHECK(topology.Sibling(child, topology.ChildCount - 1) == topology.Child(key, topology.ChildCount - 1));
}

TEST_CASE("Dyadic virtual neighbors and ancestors retain geometric identities")
{
    CheckNeighbors<2>();
    CheckNeighbors<3>();
}

TEST_CASE("SFC rank directory handles empty ranks without owning the end sentinel")
{
    const SfcPartition partition({0, 0, 7, 7, 12, 16, 16}, 16);
    for (uint64_t code = 0; code < 16; ++code)
    {
        const int owner = partition.Owner(code);
        CHECK(owner == (code < 7 ? 1 : code < 12 ? 3
                                                 : 4));
        CHECK(partition.RankInterval(owner).Contains(code));
    }
    CHECK_THROWS(partition.Owner(16));
    CHECK_THROWS(partition.RankInterval(-1));
    CHECK_THROWS(partition.RankInterval(6));
    CHECK_THROWS(SfcPartition({0, 8, 7, 16}, 16));
    CHECK_THROWS(SfcPartition({1, 16}, 16));
}
