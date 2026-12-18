#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Geom/DyadicTree/DistributedDyadicTree.hpp"
#include "Geom/Cartesian/RootQueryGeometry.hpp"
#include <set>

namespace G = DNDS::Geom;
namespace D = G::DyadicTree;
namespace Q = G::ElementsGeometry;
namespace R = DNDS::Runtime;
using I = DNDS::index;
static DNDS::MPIInfo mpi;

namespace
{
    template <int dim>
    G::tSmallCoords PlaneCoordinates()
    {
        G::tSmallCoords result = G::tSmallCoords::Zero(3, dim);
        for (int node = 0; node < dim; ++node)
            result(node, node) = 1;
        return result;
    }

    template <int dim>
    D::LatticeBox<dim> WholeBox(const D::DistributedDyadicTree<dim> &tree)
    {
        D::LatticeBox<dim> result;
        result.upper.fill(tree.Topology().LatticeSize());
        return result;
    }

    template <int dim>
    std::pair<std::set<I>, D::TreePredicateQueryCounters> PlaneQuery(const D::DistributedDyadicTree<dim> &tree)
    {
        const auto coordinates = PlaneCoordinates<dim>();
        const Q::P1GeometryView simplex(dim == 2 ? G::Elem::Line2 : G::Elem::Tri3, coordinates.data(), dim);
        const G::Cartesian::RootQueryGeometry<dim> world({}, tree.Topology().Height());
        const auto predicate = [&](const auto &key)
        { return simplex.ClipCellBox(world.CellBounds(key)).HasContact(); };
        std::set<I> selected, expected;
        D::TreePredicateQueryCounters counters;
        tree.VisitOwnedLeaves(WholeBox(tree), predicate, [&](I row)
                              { CHECK(selected.insert(row).second); }, &counters);
        for (I row = 0; row < tree.OwnedCount(); ++row)
        {
            // Independent exact integer oracle for the positive-coordinate
            // simplex x+y(+z)=1 within the unit root.
            const auto key = tree.OwnedNode(row);
            uint64_t lower = 0;
            for (const auto coordinate : key.anchor)
                lower += coordinate;
            const uint64_t upper = lower + dim * tree.Topology().Side(key);
            if (lower <= tree.Topology().LatticeSize() && upper >= tree.Topology().LatticeSize())
                expected.insert(row);
        }
        CHECK(selected == expected);
        CHECK(counters.emittedLeaves == selected.size());
        std::vector<int> ranks;
        tree.VisitIntersectingRanks(WholeBox(tree), predicate, [&](int rank)
                                    { ranks.push_back(rank); }, &counters);
        CHECK(std::is_sorted(ranks.begin(), ranks.end()));
        CHECK(std::adjacent_find(ranks.begin(), ranks.end()) == ranks.end());
        const auto hasLeaves = G::Setup::GatherRankMetadata(tree.Context(), std::array<uint64_t, 1>{!selected.empty()});
        for (size_t rank = 0; rank < hasLeaves.size(); ++rank)
            if (hasLeaves[rank][0])
                CHECK(std::binary_search(ranks.begin(), ranks.end(), int(rank)));
        CHECK(counters.emittedRanks == ranks.size());
        return {std::move(selected), counters};
    }

    template <int dim>
    void CheckOblique(D::SfcOrdering order)
    {
        const auto context = R::CommunicationContext::Duplicate(mpi.comm);
        constexpr unsigned level = 4;
        const auto shallow = D::DistributedDyadicTree<dim>::Uniform(context, level, level, order);
        const auto deep = D::DistributedDyadicTree<dim>::Uniform(context, D::DyadicTopology<dim>::MaxHeight, level, order);
        const auto a = PlaneQuery(shallow), b = PlaneQuery(deep);
        CHECK(a.first == b.first);
        CHECK(a.second.tree.routeNodeVisits == b.second.tree.routeNodeVisits);
        CHECK(a.second.tree.localNodeVisits == b.second.tree.localNodeVisits);
        CHECK(a.second.rankPredicateTests == b.second.rankPredicateTests);
        CHECK(a.second.localPredicateTests == b.second.localPredicateTests);
        const uint64_t globalLeaves = uint64_t(1) << (dim * level);
        const auto tests = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(a.second.localPredicateTests, mpi.comm);
        const auto emitted = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(a.second.emittedLeaves, mpi.comm);
        // The facet AABB is the whole root. A containment shortcut or volume
        // raster would visit/emit all globalLeaves instead of this thin set.
        CHECK(emitted < globalLeaves / 2);
        CHECK(tests < globalLeaves);
    }

    template <int dim>
    void CheckDeepAdaptive(D::SfcOrdering order)
    {
        const auto context = R::CommunicationContext::Duplicate(mpi.comm);
        constexpr unsigned height = D::DyadicTopology<dim>::MaxHeight;
        auto tree = D::DistributedDyadicTree<dim>::Uniform(context, height, 0, order);
        for (unsigned level = 0; level < height; ++level)
        {
            std::vector<uint8_t> flags(size_t(tree.OwnedCount()));
            for (I row = 0; row < tree.OwnedCount(); ++row)
            {
                const auto key = tree.OwnedNode(row);
                flags[size_t(row)] = std::all_of(key.anchor.begin(), key.anchor.end(), [](uint32_t x)
                                                 { return x == 0; });
            }
            tree = tree.RefineOwned(flags);
        }
        tree = tree.Repartition(tree.WeightedCuts(std::vector<double>(size_t(tree.OwnedCount()), 1)));
        const auto result = PlaneQuery(tree);
        const auto localVisits = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(result.second.tree.localNodeVisits, mpi.comm);
        const auto globalLeaves = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(tree.OwnedCount()), mpi.comm);
        CHECK(globalLeaves == 1 + height * ((1u << dim) - 1));
        CHECK(localVisits <= 16 * (globalLeaves + uint64_t(mpi.size)));
    }
}

TEST_CASE("Predicate tree queries prune coarse oblique facets independently of logical height")
{
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        CheckOblique<2>(order);
        CheckOblique<3>(order);
        CheckDeepAdaptive<2>(order);
        CheckDeepAdaptive<3>(order);
    }
}

TEST_CASE("Raw predicate queries preserve empty ranks callback failure and immutable source lifetime")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    auto tree = D::DistributedDyadicTree<2>::Uniform(context, 31, 2, D::SfcOrdering::Hilbert);
    const auto emptyRankTree = D::DistributedDyadicTree<2>::Uniform(context, 31, 0, D::SfcOrdering::Morton);
    std::vector<I> expected;
    for (I row = 0; row < tree.OwnedCount(); ++row)
        if (tree.OwnedNode(row).anchor[0] == 0)
            expected.push_back(row);
    const auto selectColumn = [](const auto &key)
    { return key.level < 2 || key.anchor[0] == 0; };
    std::vector<I> actual;
    tree.VisitOwnedLeaves(WholeBox(tree), selectColumn, [&](I row)
                          { actual.push_back(row); });
    CHECK(actual == expected);
    D::TreePredicateQueryCounters rejected;
    tree.VisitOwnedLeaves(WholeBox(tree), [](const auto &)
                          { return false; }, [](I)
                          { FAIL("root rejection emitted a leaf"); }, &rejected);
    CHECK(rejected.emittedLeaves == 0);
    CHECK(rejected.localPredicateTests == uint64_t(tree.OwnedCount() != 0));
    CHECK_THROWS(tree.VisitOwnedLeaves(WholeBox(tree), [](const auto &) -> bool
                                       { throw std::runtime_error("predicate failure"); }, [](I) {}));
    if (tree.OwnedCount())
        CHECK_THROWS(tree.VisitOwnedLeaves(WholeBox(tree), [](const auto &)
                                           { return true; }, [](I)
                                           { throw std::runtime_error("visitor failure"); }));
    auto invalid = WholeBox(tree);
    ++invalid.upper[0];
    CHECK_THROWS(tree.VisitOwnedLeaves(invalid, [](const auto &)
                                       { return true; }, [](I) {}));
    CHECK_THROWS(tree.VisitIntersectingRanks(invalid, [](const auto &)
                                             { return true; }, [](int) {}));
    uint64_t count = 0;
    emptyRankTree.VisitOwnedLeaves(WholeBox(emptyRankTree), [](const auto &)
                                   { return true; }, [&](I)
                                   { ++count; });
    CHECK(count == uint64_t(emptyRankTree.OwnedCount()));
    // Deliberately call on one rank only: these raw query APIs contain no MPI.
    if (mpi.rank == 0)
    {
        std::vector<int> peers;
        tree.VisitIntersectingRanks(WholeBox(tree), [](const auto &)
                                    { return true; }, [&](int rank)
                                    { peers.push_back(rank); });
        CHECK_FALSE(peers.empty());
    }
    DNDS_check_throw_info(MPI_Barrier(mpi.comm) == MPI_SUCCESS, "predicate-query test barrier failed");
    actual.clear();
    tree.VisitOwnedLeaves(WholeBox(tree), selectColumn, [&](I row)
                          {
        actual.push_back(row);
        tree = emptyRankTree; });
    CHECK(actual == expected);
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
    MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_INT, MPI_MAX, mpi.comm);
    DNDS::MPI::Finalize();
    return result;
}
