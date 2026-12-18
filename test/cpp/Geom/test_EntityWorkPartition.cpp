#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Geom/Access/EntityWorkPartition.hpp"
#include "NativeMeshOverlapFixture.hpp"

using namespace DNDS::Geom;
using I = DNDS::index;
static DNDS::MPIInfo mpi;

TEST_CASE("Node-star work sets match an independent Cartesian ownership oracle")
{
    for (bool emptyPeer : {false, true})
    {
        auto fixture = OverlapTest::BuildNativeFixture(mpi, emptyPeer);
        auto &mesh = *fixture.mesh;
        auto partition = EntityWorkPartition::CellNodeCell(mesh);
        auto traversed = EntityWorkPartition::Build(mesh, EntityKind::Cell, {{Adj::Cell2Node, Adj::Node2Cell}});
        CHECK(partition.Core() == traversed.Core());
        CHECK(partition.HaloDependent() == traversed.HaloDependent());
        const int active = emptyPeer && mpi.size > 1 ? mpi.size - 1 : mpi.size;
        const auto rows = mpi.rank < active ? DNDS::EvenSplitRange(mpi.rank, active, I(10)) : std::pair<I, I>{10, 10};
        std::vector<I> expectedCore, expectedDependent;
        const auto nCell = partition.Outputs().NumOwned();
        for (I iCell = 0; iCell < nCell; ++iCell)
        {
            const I original = mesh.OriginalEntityId(EntityKind::Cell, iCell), y = original / 10;
            // Node-star neighbors occupy the immediately adjacent grid rows.
            // At a physical boundary the absent row contributes no dependency.
            const bool core = (y == 0 || y - 1 >= rows.first) && (y == 9 || y + 1 < rows.second);
            (core ? expectedCore : expectedDependent).push_back(iCell);
        }
        CHECK(partition.Core() == expectedCore);
        CHECK(partition.HaloDependent() == expectedDependent);
        CHECK(partition.Core().size() + partition.HaloDependent().size() == size_t(nCell));

        auto nodeInput = EntityWorkPartition::Build(mesh, EntityKind::Cell, {{Adj::Cell2Node}});
        const auto nodeRows = mpi.rank < active ? DNDS::EvenSplitRange(mpi.rank, active, I(121)) : std::pair<I, I>{121, 121};
        expectedCore.clear();
        for (I iCell = 0; iCell < nCell; ++iCell)
        {
            const I original = mesh.OriginalEntityId(EntityKind::Cell, iCell), x = original % 10, y = original / 10;
            const I first = 11 * y + x, last = first + 12;
            if (first >= nodeRows.first && last < nodeRows.second)
                expectedCore.push_back(iCell);
        }
        CHECK(nodeInput.Core() == expectedCore);
        CHECK_THROWS(EntityWorkPartition::Build(mesh, EntityKind::Cell, {{Adj::Node2Cell}}));
        CHECK_THROWS(EntityWorkPartition::Build(mesh, EntityKind::Cell, {{}}));
        CHECK_NOTHROW(partition.Validate());
        // Pure geometry generations do not change this topological partition.
        {
            auto edit = mesh.versions.BeginMutation(DNDS::Runtime::Change::Geometry);
            edit.Commit();
        }
        CHECK_NOTHROW(partition.Validate());
        {
            auto edit = mesh.versions.BeginMutation(DNDS::Runtime::Change::Layout);
            edit.Commit();
        }
        CHECK_THROWS(partition.Validate());
    }
}

TEST_CASE("Work classification rejects missing deeper closure without fetching rows")
{
    auto fixture = OverlapTest::BuildNativeFixture(mpi);
    std::vector<AdjacencyDescriptor> path(20, Adj::Cell2Cell);
    if (mpi.size > 1)
        CHECK_THROWS(EntityWorkPartition::Build(*fixture.mesh, EntityKind::Cell, {path}));
    else
        CHECK_NOTHROW(EntityWorkPartition::Build(*fixture.mesh, EntityKind::Cell, {path}));
}

TEST_CASE("Explicit work dependencies classify input families and preserve empty ranks")
{
    for (bool emptyPeer : {false, true})
    {
        const int active = emptyPeer && mpi.size > 1 ? mpi.size - 1 : mpi.size;
        const I owned = mpi.rank < active ? 3 : 0;
        const auto cells = EntitySpace::CreateOwned(EntityKind::Cell, mpi, owned);
        const auto ownedNodes = cells.CreateSibling(EntityKind::Node, owned ? 2 : 0);
        std::vector<I> ghosts;
        if (owned && active > 1)
            ghosts.push_back(2 * ((mpi.rank + 1) % active));
        const auto nodes = ownedNodes.WithGhosts(ghosts);
        auto state = std::make_shared<const int>(17);
        std::vector<EntityWorkPartition::DependencyRows> dependencies{
            {nodes, std::vector<std::vector<I>>(size_t(owned))},
            {cells, std::vector<std::vector<I>>(size_t(owned))}};
        std::vector<I> core, dependent;
        for (I row = 0; row < owned; ++row)
        {
            dependencies[1].rows[size_t(row)] = {row};
            if (row == 0)
                dependencies[0].rows[0] = {0, 0};
            if (row == 1)
            {
                const I input = nodes.NumGhost() ? nodes.NumOwned() : 1;
                dependencies[0].rows[1] = {input, input};
            }
            (row == 1 && nodes.NumGhost() ? dependent : core).push_back(row);
        }
        auto partition = EntityWorkPartition::Build(cells, dependencies, state, [] {});
        CHECK(partition.Core() == core);
        CHECK(partition.HaloDependent() == dependent);
        CHECK_NOTHROW(partition.ValidateFor(cells));
        // Rows are setup inputs, not a borrowed mutable dependency container.
        dependencies.clear();
        CHECK(partition.Core() == core);
        CHECK(partition.HaloDependent() == dependent);

        const auto independent = EntityWorkPartition::Build(cells, {}, state, [] {});
        CHECK(independent.Core().size() == size_t(owned));
        CHECK(independent.HaloDependent().empty());
        // A new canonical mapping is not interchangeable merely by row count.
        const auto replacement = cells.WithGhosts({});
        CHECK_FALSE(cells.SameOrder(replacement));
        CHECK_THROWS(partition.ValidateFor(replacement));
    }
}

TEST_CASE("Explicit work dependencies reject malformed local rows and foreign domains")
{
    const auto cells = EntitySpace::CreateOwned(EntityKind::Cell, mpi, 2);
    const auto nodes = cells.CreateSibling(EntityKind::Node, 2);
    const auto foreign = EntitySpace::CreateOwned(EntityKind::Node, mpi, 2);
    auto state = std::make_shared<const int>(23);
    const std::vector<EntityWorkPartition::DependencyRows> valid{{nodes, {{0}, {1}}}};
    CHECK_THROWS(EntityWorkPartition::Build(cells, valid, {}, [] {}));
    CHECK_THROWS(EntityWorkPartition::Build(cells, valid, state, {}));
    CHECK_THROWS(EntityWorkPartition::Build(cells, {{nodes, {{0}}}}, state, [] {}));
    CHECK_THROWS(EntityWorkPartition::Build(cells, {{nodes, {{0}, {1}, {}}}}, state, [] {}));
    CHECK_THROWS(EntityWorkPartition::Build(cells, {{nodes, {{0, -1}, {1}}}}, state, [] {}));
    CHECK_THROWS(EntityWorkPartition::Build(cells, {{nodes, {{nodes.NumLocal()}, {1}}}}, state, [] {}));
    CHECK_THROWS(EntityWorkPartition::Build(cells, {{foreign, {{0}, {1}}}}, state, [] {}));
    if (mpi.size > 1)
    {
        const auto haloNodes = nodes.WithGhosts({2 * ((mpi.rank + 1) % mpi.size)});
        // Finding one ghost must not stop validation of subsequent inputs.
        CHECK_THROWS(EntityWorkPartition::Build(cells, {{haloNodes, {{haloNodes.NumOwned(), haloNodes.NumLocal()}, {}}}}, state, [] {}));
    }
    CHECK_NOTHROW(EntityWorkPartition::Build(cells, valid, state, [] {}));
}

TEST_CASE("Explicit work dependencies retain and validate their producer publication")
{
    struct DependencyState
    {
        DNDS::Runtime::VersionTracker versions;
    };
    const auto cells = EntitySpace::CreateOwned(EntityKind::Cell, mpi, mpi.rank == 0 ? 1 : 0);
    auto state = std::make_shared<DependencyState>();
    std::weak_ptr<DependencyState> lifetime = state;
    const auto stamp = state->versions.Stamp(DNDS::Runtime::Change::Topology);
    std::optional<EntityWorkPartition> partition(EntityWorkPartition::Build(cells, {}, state, [stamp]
                                                                            { stamp.Validate(); }));
    state.reset();
    REQUIRE_FALSE(lifetime.expired());
    CHECK_NOTHROW(partition->Validate());
    {
        const auto retained = lifetime.lock();
        auto edit = retained->versions.BeginMutation(DNDS::Runtime::Change::Topology);
        edit.Commit();
    }
    CHECK_THROWS(partition->Validate());
    CHECK_THROWS(EntityWorkPartition::Build(cells, {}, lifetime.lock(), [stamp]
                                            { stamp.Validate(); }));
    partition.reset();
    CHECK(lifetime.expired());

    // Explicit rows using an Unstructured publication also observe its entity
    // epoch, even if a producer's separate immutable token needs no extra check.
    auto fixture = OverlapTest::BuildNativeFixture(mpi);
    auto immutable = std::make_shared<const int>(31);
    const auto retained = EntityWorkPartition::Build(fixture.mesh->Entities(EntityKind::Cell), {}, immutable, [] {});
    {
        auto edit = fixture.mesh->versions.BeginMutation(DNDS::Runtime::Change::Layout);
        edit.Commit();
    }
    CHECK_THROWS(retained.Validate());
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    mpi.setWorld();
    int result;
    {
        doctest::Context context(argc, argv);
        result = context.run();
    }
    MPI_Finalize();
    return result;
}
