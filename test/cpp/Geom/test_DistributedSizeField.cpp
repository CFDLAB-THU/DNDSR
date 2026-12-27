#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "NativeMeshOverlapFixture.hpp"
#include "Geom/Cartesian/DistributedSizeField.hpp"
#include "Geom/Cartesian/SizeContributionBatch.hpp"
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

TEST_CASE("Construction policy threshold and memory budget")
{
    D::ConstructionPolicy policy;
    CHECK_FALSE(policy.NeedsCut(140, 100));
    CHECK(policy.NeedsCut(141, 100));
    policy.imbalanceTolerance = .2;
    CHECK_FALSE(policy.NeedsCut(120, 100));
    CHECK(policy.NeedsCut(121, 100));
    policy.imbalanceTolerance = 0;
    CHECK_FALSE(policy.NeedsCut(100, 100));
    CHECK(policy.NeedsCut(101, 100));
    policy.imbalanceTolerance = .4;
    CHECK_FALSE(policy.NeedsCut(14, 10));
    CHECK(policy.NeedsCut(15, 10));
    policy.mode = D::ConstructionMode::Always;
    CHECK(policy.NeedsCut(10, 10));
    policy.mode = D::ConstructionMode::Never;
    CHECK_FALSE(policy.NeedsCut(15, 10));
    policy.maximumLocalLeaves = 0;
    CHECK_FALSE(policy.NeedsCut(15, 10));
}

TEST_CASE("Construction migrates marked parents before expansion and validates the rank policy")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    auto tree = D::DistributedDyadicTree<2>::Uniform(context, 6, 2, D::SfcOrdering::Hilbert);
    D::ConstructionPolicy policy;
    for (double bad : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
    {
        policy.imbalanceTolerance = bad;
        CHECK_THROWS(policy.Validate(tree));
    }
    policy.imbalanceTolerance = mpi.rank ? .4 : .2;
    if (mpi.size > 1)
        CHECK_THROWS(policy.Validate(tree));
    policy.imbalanceTolerance = .4;
    if (mpi.size < 2)
        return;
    std::vector<uint64_t> cuts(mpi.size + 1, tree.Topology().RootEnd());
    cuts.front() = 0;
    tree = tree.Repartition(cuts);
    std::vector<uint8_t> marks(tree.OwnedCount());
    for (size_t i = 0; i < marks.size(); ++i)
        marks[i] = (i % 2 == 0);
    policy.maximumLocalLeaves = 24;
    G::Setup::ExchangeCounters counters;
    std::vector<D::ConstructionRound> history;
    const auto refined = D::ConstructionSplit(tree, marks, policy, counters, history);
    REQUIRE(history.size() == 1);
    CHECK(history[0].precut);
    CHECK(history[0].total == 40);
    CHECK(history[0].postPeak <= history[0].ceiling);
    for (DNDS::index row = 0; row < refined.OwnedCount(); ++row)
    {
        const auto key = refined.OwnedNode(row);
        const auto parentOrdinal = refined.Codec().Interval(key).begin >> 8;
        CHECK(key.level == (parentOrdinal % 2 ? 2 : 3));
    }
    policy.mode = D::ConstructionMode::Never;
    CHECK_THROWS(D::ConstructionSplit(tree, marks, policy, counters, history));
}

TEST_CASE("Rotated 3D parent is rechecked after child coarsening votes")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    C::CartesianRoot<3> root;
    root.side = 40;
    root.origin = {-30., -30., -30.};
    root.axes = {{{-1. / 3, 2. / 3, 2. / 3}, {2. / 3, -1. / 3, 2. / 3}, {2. / 3, 2. / 3, -1. / 3}}};
    C::SizeContribution source;
    source.support.lower = {-17., 13., -10.};
    source.support.upper = {-13., 17., 10.};
    source.cap = 10.;
    const auto owned = mpi.rank == mpi.size - 1 ? std::vector<C::SizeContribution>{source} : std::vector<C::SizeContribution>{};
    C::SizeUpdateSettings settings;
    settings.minimumSide = 10.;
    settings.maximumLevel = 2;
    settings.allowCoarsening = true;
    settings.redistributeRefinement = true;
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
        for (auto route : {C::SizingRoute::Source, C::SizingRoute::BackgroundOwner})
        {
            settings.sizingRoute = route;
            const auto tree = D::DistributedDyadicTree<3>::Uniform(context, 6, 2, order);
            const auto result = C::PrepareDistributedSizeUpdate(tree, root, owned, 40., 1, settings);
            const auto located = result.LocateLeaves({std::array<uint32_t, 3>{49, 49, 49}});
            const auto leaves = located.leaves.Read();
            CHECK(leaves.View()(0, 0).key.level == 2);
        }
}

TEST_CASE("Sizing routes honor bounded exchanges and collective controls")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const C::CartesianRoot<2> root;
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 6, 2, D::SfcOrdering::Morton);
    C::SizeContribution part;
    part.support.lower = {.125, .125, 0};
    part.support.upper = {.625, .625, 0};
    part.cap = .125;
    const auto owned = mpi.rank == mpi.size - 1 ? std::vector<C::SizeContribution>{part} : std::vector<C::SizeContribution>{};
    const auto reference = C::EvaluateDistributedSize(tree, root, owned, 1., 1, nullptr, false, C::SizingRoute::Source);
    for (auto route : {C::SizingRoute::Source, C::SizingRoute::BackgroundOwner})
    {
        CHECK(C::EvaluateDistributedSize(tree, root, owned, 1., 1, nullptr, false, route, 128) == reference);
        CHECK_THROWS(C::EvaluateDistributedSize(tree, root, owned, 1., 1, nullptr, false, route, 127));
    }
    if (mpi.size > 1)
        CHECK_THROWS(C::EvaluateDistributedSize(tree, root, owned, 1., 1, nullptr, false,
                                                mpi.rank == 0 ? C::SizingRoute::Source : C::SizingRoute::BackgroundOwner));
}

TEST_CASE("Construction modes preserve sized leaves and reject invalid ownership or limits")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const C::CartesianRoot<2> root;
    C::SizeContribution part;
    part.support.lower = {.125, .125, 0};
    part.support.upper = {.375, .375, 0};
    part.cap = .125;
    const auto owned = mpi.rank == mpi.size - 1 ? std::vector<C::SizeContribution>{part} : std::vector<C::SizeContribution>{};
    C::SizeUpdateSettings settings;
    settings.minimumSide = .125;
    settings.maximumLevel = 3;
    settings.balanceRoundLimit = 6;
    settings.allowCoarsening = false;
    settings.redistributeRefinement = true;
    const C::Box<2> box{{.125, .125}, {.375, .375}};
    const auto field = C::BoxSize<2>(box, .125, .5, 1);
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        const auto initial = D::DistributedDyadicTree<2>::Uniform(context, 6, 0, order);
        const auto reference = C::InitializeTree<2>(context, 6, order, root, field, 1, settings);
        for (auto mode : {D::ConstructionMode::Adaptive, D::ConstructionMode::Always, D::ConstructionMode::Never})
            for (auto route : {C::SizingRoute::Source, C::SizingRoute::BackgroundOwner})
            {
                settings.construction.mode = mode;
                settings.sizingRoute = route;
                const auto result = C::PrepareDistributedSizeUpdate(initial, root, owned, .5, 1, settings);
                Compare(result, reference);
                settings.construction.maximumLocalLeaves = 1;
                CHECK_THROWS(C::PrepareDistributedSizeUpdate(initial, root, owned, .5, 1, settings));
                settings.construction.maximumLocalLeaves = 0;
            }
        if (mpi.size > 1)
        {
            const auto dislocated = D::DistributedDyadicTree<2>::Uniform(context, 6, 2, order);
            settings.construction.eligibleRanks = 1;
            CHECK_THROWS(C::PrepareDistributedSizeUpdate(dislocated, root, owned, .5, 1, settings));
            settings.construction.eligibleRanks = mpi.rank == 0 ? 1 : mpi.size;
            CHECK_THROWS(C::PrepareDistributedSizeUpdate(initial, root, owned, .5, 1, settings));
            settings.construction.eligibleRanks = 0;
        }
    }
}

TEST_CASE("Octree sizing respects each source containment policy and periodic boundaries on both routes")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    C::CartesianRoot<3> root;
    C::SizeUpdateSettings settings;
    settings.minimumSide = .125;
    settings.maximumLevel = 3;
    settings.balanceRoundLimit = 6;
    settings.allowCoarsening = false;
    settings.redistributeRefinement = true;
    C::SizeContribution required, passive;
    required.support.lower = {.125, .125, .125};
    required.support.upper = {.375, .375, .375};
    required.cap = .125;
    required.requireContained = true;
    passive.support.lower = {-.2, .125, .125};
    passive.support.upper = {.125, .375, .375};
    passive.cap = .125;
    C::Box<3> region{{0, .125, .125}, {.375, .375, .375}};
    const auto field = C::BoxSize<3>(region, .125, .5, 1);
    const auto owned = mpi.rank == mpi.size - 1 ? std::vector<C::SizeContribution>{required, passive} : std::vector<C::SizeContribution>{};
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        auto seed = D::DistributedDyadicTree<3>::Uniform(context, 6, 0, order);
        auto reference = C::InitializeTree<3>(context, 6, order, root, field, 1, settings);
        for (auto mode : {D::ConstructionMode::Adaptive, D::ConstructionMode::Always, D::ConstructionMode::Never})
            for (auto route : {C::SizingRoute::Source, C::SizingRoute::BackgroundOwner})
            {
                settings.construction.mode = mode;
                settings.sizingRoute = route;
                const auto result = C::PrepareDistributedSizeUpdate(seed, root, owned, .5, 1, settings);
                Compare(result, reference);
                C::PeriodicAxes<3> periodic;
                periodic.enabled[0] = true;
                CHECK_THROWS(C::PrepareDistributedSizeUpdate<3>(seed, root, owned, .5, 1, settings, nullptr, {}, nullptr, {}, periodic));
                auto invalid = owned;
                if (!invalid.empty())
                    invalid.back().requireContained = true;
                CHECK_THROWS(C::PrepareDistributedSizeUpdate(seed, root, invalid, .5, 1, settings));
            }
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
            const auto caps = C::EvaluateDistributedSize(tree, root, contributions, 1, 1, &stats, false, C::SizingRoute::Source);
            const auto latticeSide = tree.Topology().LatticeSize();
            for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
            {
                const auto key = tree.OwnedNode(row);
                const auto column = key.anchor[0] / (latticeSide / 16);
                CHECK(caps[size_t(row)] == ((column >= 1 && column <= 6) ? 1. / (15 + mpi.size) : 1.));
            }
            CHECK(stats.issuedMinima + stats.acceptedLocal / 8 == 96);
            CHECK(stats.accepted == 8 * 96);
            CHECK(stats.issuedMinima == stats.exchange.sentRows);
            CHECK(stats.routedSupports == 8);
            CHECK(stats.routedCandidates == 8 * 96);
            CHECK(stats.boxTests == stats.routedCandidates);
            CHECK(stats.ownedContributions == 9);
            const auto received = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(stats.receivedCandidates, mpi.comm);
            CHECK(received == 96 * uint64_t(mpi.size - 1));
            if (mpi.rank == 0)
                contributions.back().support.lower[0] = contributions.back().support.upper[0] + 1;
            CHECK_THROWS(C::EvaluateDistributedSize(tree, root, contributions, 1, 2));
        }
}

template <int dim>
static void CheckRotatedOracle(D::SfcOrdering order)
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<dim>::Uniform(context, 5, 3, order);
    C::CartesianRoot<dim> root;
    const double s = std::sqrt(.5);
    root.origin[1] = -s;
    root.axes[0][0] = root.axes[1][1] = root.axes[1][0] = s;
    root.axes[0][1] = -s;
    const C::RootQueryGeometry<dim> geometry(root, 5);
    std::vector<C::SizeContribution> sources(3);
    // Outside in root coordinates, tangent at the center and an asymmetric
    // partial overlap. Only one coupling member holds the source collection.
    sources[0].support.lower = G::tPoint(.599, .599, 0);
    sources[0].support.upper = G::tPoint(.601, .601, 0);
    sources[1].support.lower = sources[1].support.upper = G::tPoint::Zero();
    sources[2].support.lower = G::tPoint(.053, -.181, 0);
    sources[2].support.upper = G::tPoint(.236, -.062, 0);
    if constexpr (dim == 3)
        for (auto &source : sources)
            source.support.lower[2] = source.support.upper[2] = .5;
    for (size_t i = 0; i < sources.size(); ++i)
        sources[i].cap = .125 * (i + 1);
    C::DistributedSizeCounters totals;
    const auto caps = C::EvaluateDistributedSize(tree, root, mpi.rank ? std::vector<C::SizeContribution>{} : sources, 1, 1, &totals);
    CHECK(C::EvaluateDistributedSize(tree, root, mpi.rank ? std::vector<C::SizeContribution>{} : sources, 1, 1, nullptr, false, C::SizingRoute::Source) == caps);
    // Compare both grouped transports with the full leaf oracle below.
    const auto local = mpi.rank ? std::vector<C::SizeContribution>{} : sources;
    std::vector<double> fromSource, fromOwner;
    using Batch = C::SizeContributionBatch;
    Batch::Run(context, {Batch::Input<dim>{tree, root, local, 1, false, C::SizingRoute::Source, fromSource},
                         Batch::Input<dim>{tree, root, local, 1, false, C::SizingRoute::BackgroundOwner, fromOwner}});
    CHECK(fromSource == caps);
    CHECK(fromOwner == caps);
    for (DNDS::index row = 0; row < tree.OwnedCount(); ++row)
    {
        const auto key = tree.OwnedNode(row);
        const auto leaf = geometry.NormalizedCellBounds(key), world = geometry.CellBounds(key);
        double expected = 1;
        for (const auto &source : sources)
        {
            const auto q = geometry.NormalizedBounds(source.support);
            bool hit = true;
            for (int i = 0; i < dim; ++i)
                hit &= q.lower[i] <= leaf.upper[i] && q.upper[i] >= leaf.lower[i] &&
                       source.support.lower[i] <= world.upper[i] && source.support.upper[i] >= world.lower[i];
            if (hit)
                expected = std::min(expected, source.cap);
        }
        CHECK(caps[row] == expected);
        CHECK(caps[row] != sources[0].cap);
    }
    CHECK(totals.routedSupports == (mpi.rank ? 0 : 2));
    CHECK_THROWS(C::EvaluateDistributedSize(tree, root, sources, 1, 1, nullptr, true));
}

TEST_CASE("World and normalized closed-box caps agree with exhaustive leaf tests")
{
    for (const auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        CheckRotatedOracle<2>(order);
        CheckRotatedOracle<3>(order);
    }
}

TEST_CASE("Grouped 3D sizing continues long hit lists across empty senders")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    using Batch = C::SizeContributionBatch;
    const auto tree = D::DistributedDyadicTree<3>::Uniform(context, 21, 4, D::SfcOrdering::Hilbert);
    const C::CartesianRoot<3> root;
    std::vector<C::SizeContribution> sources;
    if (mpi.rank == mpi.size - 1)
        sources.push_back({{G::tPoint::Zero(), G::tPoint::Ones()}, .0625});
    std::vector<double> reduced, direct;
    std::vector<Batch::Slot> inputs{
        Batch::Input<3>{tree, root, sources, 1, true, C::SizingRoute::Source, reduced},
        Batch::Input<3>{tree, root, sources, 1, true, C::SizingRoute::BackgroundOwner, direct}};
    // A failure on the only source must be visible to the receive-only
    // ranks. Retry on the same control and input buffers.
    if (!sources.empty())
        sources.front().support.lower[0] = -.1;
    CHECK_THROWS(Batch::Run(context, inputs));
    if (!sources.empty())
        sources.front().support.lower[0] = 0;
    Batch::Run(context, inputs);
    CHECK(reduced == std::vector<double>(size_t(tree.OwnedCount()), .0625));
    CHECK(direct == reduced);
}

TEST_CASE("A local lattice support has no outgoing payload and rounding alone cannot set a cap")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    const auto tree = D::DistributedDyadicTree<2>::Uniform(context, 6, 2, D::SfcOrdering::Hilbert);
    const C::RootQueryGeometry<2> geometry({}, 6);
    std::vector<C::SizeContribution> sources;
    if (tree.OwnedCount())
    {
        auto box = geometry.CellBounds(tree.OwnedNode(0));
        box.lower = box.upper = .5 * (box.lower + box.upper).eval();
        sources.push_back({box, .125});
    }
    C::DistributedSizeCounters local;
    C::EvaluateDistributedSize(tree, {}, sources, 1, 1, &local);
    CHECK(local.localOnly == sources.size());
    CHECK(local.queries.exchange.sentBytes + local.exchange.sentBytes == 0);
    sources.clear();
    if (mpi.rank == 0)
    {
        C::SizeContribution point;
        point.support.lower = point.support.upper = G::tPoint(.4999, .4999, 0);
        point.cap = .125;
        sources.push_back(point);
    }
    C::DistributedSizeCounters rounded;
    C::EvaluateDistributedSize(tree, {}, sources, 1, 2, &rounded, false, C::SizingRoute::Source);
    CHECK(rounded.routedCandidates == 4 * sources.size());
    CHECK(rounded.accepted == sources.size());
    CHECK(rounded.issuedMinima + rounded.acceptedLocal == sources.size());
    if (mpi.size > 1 && !mpi.rank)
        CHECK(rounded.requests.sentRows > rounded.issuedMinima);
}

TEST_CASE("A posed material contribution composes with an independent analytical provider")
{
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    auto tree = D::DistributedDyadicTree<2>::Uniform(context, 6, 1, D::SfcOrdering::Morton);
    G::tSmallCoords vertices(3, 3);
    vertices << 0., .1, 0., 0., 0., .03, 0., 0., 0.;
    const G::ElementsGeometry::P1GeometryView tri(G::Elem::Tri3, vertices.data(), 3);
    C::MeshSizeSource spec;
    spec.pose = G::ElementsGeometry::RigidPose::FromQuaternion({1, 0, 0, .4}, G::tPoint(.25, .25, 0));
    spec.padding = .01;
    spec.multiplier = .75;
    const auto cell = C::P1SizeContribution(tri, spec);
    const G::tSmallCoords world = (spec.pose.Rotation() * vertices).colwise() + G::tPoint(.25, .25, 0);
    for (int axis = 0; axis < 2; ++axis)
    {
        CHECK(cell.support.lower[axis] == doctest::Approx(world.row(axis).minCoeff() - .01));
        CHECK(cell.support.upper[axis] == doctest::Approx(world.row(axis).maxCoeff() + .01));
    }
    CHECK(cell.cap == doctest::Approx(.75 * std::hypot(.1, .03)));
    CHECK(C::P1SizeContribution(tri, spec, .125).cap == .75 * .125);
    C::SizeUpdateSettings settings;
    settings.balanceRoundLimit = 6;
    settings.maximumLevel = 4;
    settings.minimumSide = 1. / 16;
    const auto analytic = C::BoxSize<2>({{.75, .75}, {.9, .9}}, .125, .5, 2);
    const std::vector<C::SizeContribution> own = mpi.rank ? std::vector<C::SizeContribution>{} : std::vector<C::SizeContribution>{cell};
    C::DistributedSizeUpdateCounters count;
    tree = C::PrepareDistributedSizeUpdate<2>(tree, {}, own, .5, 2, settings, &count, {}, nullptr, {}, {}, analytic);
    CHECK(count.maxSideOverCap <= 1.);
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(count.extraRefineVotes, mpi.comm) > 0);
    const auto reference = C::MinimumSizeField<2>({analytic, C::BoxSize<2>(
                                                                 {{cell.support.lower[0], cell.support.lower[1]}, {cell.support.upper[0], cell.support.upper[1]}}, cell.cap, .5, 2)},
                                                  2);
    Compare(tree, C::PrepareSizeUpdate<2>(tree, {}, reference, 2, settings));
    const auto cleared = C::PrepareDistributedSizeUpdate<2>(tree, {}, {}, .5, 2, settings, nullptr, {}, nullptr, {}, {}, analytic);
    Compare(cleared, C::PrepareSizeUpdate<2>(tree, {}, analytic, 2, settings));
    CHECK_THROWS(C::PrepareDistributedSizeUpdate<2>(tree, {}, own, .5, 3, settings, nullptr, {}, nullptr, {}, {}, analytic));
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
