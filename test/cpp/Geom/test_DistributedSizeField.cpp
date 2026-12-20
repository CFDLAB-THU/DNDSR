#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "NativeMeshOverlapFixture.hpp"
#include "Geom/Cartesian/DistributedSizeField.hpp"
#include "Geom/Cartesian/CartesianTreeMesh.hpp"

namespace C = DNDS::Geom::Cartesian;
namespace D = DNDS::Geom::DyadicTree;
namespace G = DNDS::Geom;
namespace R = DNDS::Runtime;
static DNDS::MPIInfo mpi;

template <int dim>
static void Compare(const D::DistributedDyadicTree<dim> &a, const D::DistributedDyadicTree<dim> &b)
{
    std::vector<std::array<uint32_t, dim>> points;
    for (size_t linear = size_t(mpi.rank); linear < (size_t(1) << (4 * dim)); linear += size_t(mpi.size))
    {
        std::array<uint32_t, dim> point;
        size_t value = linear;
        for (int axis = 0; axis < dim; ++axis)
        {
            point[axis] = uint32_t(4 * (value % 16) + 2);
            value /= 16;
        }
        points.push_back(point);
    }
    const auto aa = a.LocateLeaves(points), bb = b.LocateLeaves(points);
    const auto ra = aa.leaves.Read(), rb = bb.leaves.Read();
    for (size_t row = 0; row < points.size(); ++row)
        CHECK(ra.View()(row, 0).key == rb.View()(row, 0).key);
}

TEST_CASE("Certified constant sizing preserves opaque provider placement and avoids world boxes")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    C::CartesianRoot<2> root;
    root.side = 10;
    root.origin = {-5., -5.};
    root.axes = {{{.8, -.6}, {.6, .8}}};
    C::SizeUpdateSettings settings{.625, 4, false, true, 4};
    const auto field = C::MinimumSizeField<2>({C::ConstantSize<2>(2.), C::ConstantSize<2>(1.25)}, 7);
    C::SizeField<2> opaque = [field](const auto &box)
    { return field(box); };
    REQUIRE(G::Sizing::ConstantEnvelope<2>(field).has_value());
    CHECK_FALSE(G::Sizing::ConstantEnvelope<2>(C::MinimumSizeField<2>({field, opaque}, 7)).has_value());
    for (auto order : {D::SfcOrdering::Hilbert, D::SfcOrdering::Morton})
    {
        C::SizeUpdateCounters known, general, dirty;
        std::optional<C::SizeEvaluation<2>> final;
        const auto a = C::InitializeTree<2>(context, 6, order, root, field, 7, settings, &known, {}, &final);
        const auto b = C::InitializeTree<2>(context, 6, order, root, opaque, 7, settings, &general);
        REQUIRE(final.has_value());
        CHECK_NOTHROW(final->ValidateFor(a, root, 7));
        CHECK(known.localWorldBoxes == 0);
        CHECK(known.localConstantEvaluations == general.localProviderCalls);
        CHECK(general.localWorldBoxes == general.localProviderCalls);
        CHECK(a.Generation() == b.Generation());
        CHECK(a.Directory().Cuts() == b.Directory().Cuts());
        REQUIRE(a.OwnedCount() == b.OwnedCount());
        for (DNDS::index row = 0; row < a.OwnedCount(); ++row)
            CHECK(a.OwnedNode(row) == b.OwnedNode(row));
        settings.fullScan = false;
        C::PrepareSizeUpdate<2>(a, root, opaque, 7, settings, {{{-1., -1.}, {1., 1.}}}, &dirty);
        CHECK(dirty.localWorldBoxes == uint64_t(a.OwnedCount()));
        CHECK_THROWS(C::InitializeTree<2>(context, 6, order, root, field, 8, settings));
    }
}

TEST_CASE("Cartesian mesh and size providers agree on signed zero in root coordinates")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 4, 0, D::SfcOrdering::Morton);
    C::CartesianRoot<2> root;
    if (mpi.rank)
        root.origin[0] = root.axes[0][1] = -0.;
    C::SizeUpdateSettings settings;
    settings.minimumSide = 1. / 16;
    settings.maximumLevel = 4;
    CHECK_NOTHROW(C::CartesianTreeMesh<2>::Build(tree, root));
    CHECK_NOTHROW(C::PrepareSizeUpdate<2>(tree, root, C::ConstantSize<2>(1.), 1, settings));
    CHECK_NOTHROW(C::PrepareDistributedSizeUpdate(tree, root, {}, 1., 1, settings));
}

template <int dim>
static void CheckDistributedSizes(D::SfcOrdering order, D::BalanceMode mode)
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const C::CartesianRoot<dim> root;
    auto original = D::DistributedDyadicTree<dim>::Uniform(context, 6, 0, order);
    C::SizeUpdateSettings settings;
    settings.minimumSide = 1. / 16;
    settings.maximumLevel = 4;
    settings.balanceRoundLimit = 6;
    settings.allowCoarsening = false;
    settings.redistributeRefinement = true;
    settings.balanceMode = mode;
    C::SizeContribution region;
    for (int axis = 0; axis < dim; ++axis)
    {
        region.support.lower[axis] = .125;
        region.support.upper[axis] = .375;
    }
    region.cap = 1. / 16;
    auto owned = mpi.rank == mpi.size - 1 ? std::vector<C::SizeContribution>{region} : std::vector<C::SizeContribution>{};
    C::DistributedSizeUpdateCounters initialStats;
    const auto initial = C::PrepareDistributedSizeUpdate(original, root, owned, .25, 1, settings, &initialStats);
    auto analytic = [&](const C::SizeContribution &part)
    {
        C::Box<dim> box;
        for (int axis = 0; axis < dim; ++axis)
        {
            box.lower[axis] = part.support.lower[axis];
            box.upper[axis] = part.support.upper[axis];
        }
        return C::BoxSize<dim>(box, part.cap, .25, 1);
    };
    const auto independentlyBuilt = C::InitializeTree<dim>(context, 6, order, root, analytic(region), 1, settings);
    Compare(initial, independentlyBuilt);
    CHECK(initial.IsBalanced(mode));
    CHECK(initialStats.tree.balance.mode == mode);
    CHECK_NOTHROW(C::CartesianTreeMesh<dim>::Build(initial, root));
    CHECK(initialStats.tree.refinementRounds > 0);
    CHECK(initialStats.field.evaluations > 1);
    const auto sent = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(initialStats.field.exchange.sentBytes, mpi.comm);
    const auto received = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(initialStats.field.exchange.receivedBytes, mpi.comm);
    CHECK(sent == received);
    const auto global = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(initial.OwnedCount()), mpi.comm);
    CHECK(initialStats.tree.peakLocalLeaves <= (1u << dim) * ((global + uint64_t(mpi.size) - 1) / uint64_t(mpi.size)));
    settings.allowCoarsening = true;
    C::DistributedSizeUpdateCounters unchangedStats;
    const auto unchanged = C::PrepareDistributedSizeUpdate(initial, root, owned, .25, 1, settings, &unchangedStats);
    CHECK(unchanged.Generation() == initial.Generation());
    CHECK(unchangedStats.tree.refinementRounds == 0);
    CHECK(unchangedStats.tree.coarseningRounds == 0);
    region.support.lower[0] += .5;
    region.support.upper[0] += .5;
    owned = mpi.rank == 0 ? std::vector<C::SizeContribution>{region} : std::vector<C::SizeContribution>{};
    C::DistributedSizeUpdateCounters movedStats;
    const auto moved = C::PrepareDistributedSizeUpdate(initial, root, owned, .25, 2, settings, &movedStats);
    const auto rebuilt = C::InitializeTree<dim>(context, 6, order, root, analytic(region), 1, settings);
    Compare(moved, rebuilt);
    CHECK(moved.IsBalanced(mode));
    CHECK(movedStats.tree.coarseningRounds > 0);
    CHECK(movedStats.tree.refinementRounds > 0);
    CHECK_NOTHROW(C::CartesianTreeMesh<dim>::Build(moved, root));
    const auto cleared = C::PrepareDistributedSizeUpdate(moved, root, {}, .25, 3, settings);
    const auto clearedCount = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(uint64_t(cleared.OwnedCount()), mpi.comm);
    CHECK(clearedCount == (uint64_t(1) << (2 * dim)));
    if (mpi.rank == 0)
        owned[0].cap = 1. / 32;
    CHECK_THROWS(C::PrepareDistributedSizeUpdate(moved, root, owned, .25, 4, settings));
    // Failed replacement did not mutate the previous input publication.
    Compare(moved, rebuilt);
}

TEST_CASE("Analytic and distributed sizing retain a rotated root sliver through dirty updates")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    C::CartesianRoot<2> root;
    root.origin = {-1.3, 0};
    root.axes = {{{5. / 13, 12. / 13}, {-12. / 13, 5. / 13}}};
    const C::Box<2> region{{.0076923076923077, -1}, {1, 1}};
    C::SizeContribution source;
    source.support.lower = {region.lower[0], -1, 0};
    source.support.upper = {1, 1, 0};
    source.cap = .5;
    std::vector<C::SizeContribution> owned;
    if (mpi.rank == mpi.size - 1)
        owned.push_back(source);
    C::SizeUpdateSettings settings;
    settings.maximumLevel = 1;
    settings.minimumSide = .5;
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 6, 0, D::SfcOrdering::Morton);
    const auto field = C::BoxSize<2>(region, .5, 1);
    const auto distributed = C::PrepareDistributedSizeUpdate(tree, root, owned, 1., 1, settings);
    for (bool full : {true, false})
    {
        settings.fullScan = full;
        auto refined = C::PrepareSizeUpdate<2>(tree, root, field, 1, settings, {region});
        Compare(distributed, refined);
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(refined.OwnedCount(), mpi.comm) == 4);
        C::SizeUpdateCounters counters;
        auto retained = C::PrepareSizeUpdate<2>(refined, root, field, 1, settings, {region}, &counters);
        CHECK(counters.coarseningRounds == 0);
        CHECK(retained.Generation() == refined.Generation());
    }
}

TEST_CASE("Distributed box size fields follow moving support with bounded local growth")
{
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
        for (auto mode : {D::BalanceMode::Face, D::BalanceMode::FaceEdge, D::BalanceMode::Full})
        {
            CheckDistributedSizes<2>(order, mode);
            CheckDistributedSizes<3>(order, mode);
        }
}

TEST_CASE("Native P1 cell size fields become distributed contributions through exact EntitySpace association")
{
    auto fixture = G::OverlapTest::BuildNativeFixture(mpi, true, 8);
    const auto cells = fixture.mesh->Entities(G::EntityKind::Cell);
    R::Array<double> values(R::RowLayout::Dense(size_t(cells.NumOwned()), 1, 3));
    {
        const auto read = fixture.mesh->AcquireRead();
        auto write = values.Write();
        G::tSmallCoords coordinates;
        for (DNDS::index row = 0; row < cells.NumOwned(); ++row)
        {
            read.HostView().GetCoordsOnCell(row, coordinates);
            write.View()(size_t(row), 0) = coordinates.row(0).mean() < .5 ? .125 : .25;
        }
    }
    G::EntityField<double> size(cells, values);
    const auto contributions = C::NativeSizeContributions(*fixture.mesh, size);
    REQUIRE(contributions.size() == size_t(cells.NumOwned()));
    auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 6, 4, D::SfcOrdering::Morton);
    const auto caps = C::EvaluateDistributedSize(tree, {}, contributions, 1, 1);
    const C::RootQueryGeometry<2> geometry({}, 6);
    for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
        CHECK(caps[size_t(row)] == (geometry.CellBounds(tree.OwnedNode(row)).lower[0] <= .5 ? .125 : .25));
    const auto wrongSpace = fixture.mesh->Entities(G::EntityKind::Node);
    G::EntityField<double> wrong(wrongSpace, R::Array<double>(R::RowLayout::Dense(size_t(wrongSpace.NumOwned()), 1)));
    CHECK_THROWS(C::NativeSizeContributions(*fixture.mesh, wrong));
    CHECK_THROWS(C::NativeSizeContributions(*fixture.mesh, size, -1));
}

TEST_CASE("Repeated size supports reduce to one minimum per source and BG leaf")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
        for (bool transformed : {false, true})
        {
            // Sparse actual level four at logical height twenty. A closed
            // strip touches exactly six columns, including both endpoints.
            const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 20, 4, order);
            C::CartesianRoot<2> root;
            C::SizeContribution strip;
            strip.support.lower = G::tPoint(.125, 0, 0);
            strip.support.upper = G::tPoint(.375, 1, 0);
            if (transformed)
            {
                root.origin = {.25, -.5};
                root.side = 2;
                root.axes = {{{0, -1}, {1, 0}}};
                strip.support.lower = G::tPoint(-1.75, -.25, 0);
                strip.support.upper = G::tPoint(.25, .25, 0);
            }
            strip.cap = 1. / (16 + mpi.rank);
            std::vector<C::SizeContribution> contributions(8, strip);
            // Valid but ineffective caps are still validated, then skipped.
            auto ineffective = strip;
            ineffective.cap = 2;
            contributions.push_back(ineffective);
            C::DistributedSizeCounters stats;
            const auto caps = C::EvaluateDistributedSize(tree, root, contributions, 1, 1, &stats);
            const auto latticeSide = tree.Topology().LatticeSize();
            for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
            {
                const auto key = tree.OwnedNode(row);
                const auto column = key.anchor[0] / (latticeSide / 16);
                CHECK(caps[size_t(row)] == ((column >= 1 && column <= 6) ? 1. / (15 + mpi.size) : 1.));
            }
            CHECK(stats.issuedMinima == 96);
            CHECK(stats.routedCandidates == 8 * 96);
            CHECK(stats.boxTests == stats.routedCandidates);
            CHECK(stats.ownedContributions == 9);
            const auto received = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(stats.receivedCandidates, mpi.comm);
            CHECK(received == 96 * uint64_t(mpi.size));
            if (mpi.rank == 0)
                contributions.back().support.lower[0] = contributions.back().support.upper[0] + 1;
            CHECK_THROWS(C::EvaluateDistributedSize(tree, root, contributions, 1, 2));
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
