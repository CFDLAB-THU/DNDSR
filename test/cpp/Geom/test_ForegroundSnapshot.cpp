#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "NativeMeshOverlapFixture.hpp"
#include "Geom/TreeOverset/ForegroundSnapshot.hpp"

namespace G = DNDS::Geom;
namespace O = DNDS::Geom::TreeOverset;
namespace R = DNDS::Runtime;
static DNDS::MPIInfo mpi;

TEST_CASE("Foreground capture reuses native material fields with exact association and sparse node ghosts")
{
    auto fixture = G::OverlapTest::BuildNativeFixture(mpi, true, 8);
    auto &mesh = *fixture.mesh;
    const auto nodes = mesh.Entities(G::EntityKind::Node), cells = mesh.Entities(G::EntityKind::Cell);
    R::Array<double> values(R::RowLayout::Dense(size_t(nodes.NumOwned()), 2, 5));
    R::Array<double> errors(R::RowLayout::Dense(size_t(cells.NumOwned()), 1));
    {
        auto read = mesh.AcquireRead();
        auto write = values.Write(), error = errors.Write();
        for (DNDS::index row = 0; row < nodes.NumOwned(); ++row)
        {
            const auto point = read.HostView().Coord(row);
            write.View()(size_t(row), 0) = 3 * point[0] - 2 * point[1];
            write.View()(size_t(row), 1) = .125;
        }
        for (DNDS::index row = 0; row < cells.NumOwned(); ++row)
            error.View()(size_t(row), 0) = .25;
    }
    G::EntityField<double> nodal(nodes, values), cellError(cells, errors);
    const auto captured = O::ForegroundSnapshot::Capture(mesh, 17, nodal, cellError, 31);
    CHECK(captured.source == mesh.CurrentNativeState());
    CHECK(captured.cellSpace.SameOrder(cells));
    CHECK(captured.fieldVersion == 31);
    REQUIRE(captured.cells.size() == size_t(cells.NumOwned()));
    for (size_t row = 0; row < captured.cells.size(); ++row)
    {
        const auto &cell = captured.cells[row];
        CHECK(cell.body == 17);
        CHECK(cell.persistentId == captured.source->OriginalEntityId(G::EntityKind::Cell, DNDS::index(row)));
        CHECK(cell.type == G::Elem::Quad4);
        CHECK(cell.role == O::MaterialRole::Foreground);
        CHECK(cell.interpolationError == .25);
        const auto coordinates = cell.Geometry().Coordinates();
        for (int node = 0; node < 4; ++node)
        {
            CHECK(cell.distance[node] == 3 * coordinates(0, node) - 2 * coordinates(1, node));
            CHECK(cell.nodalError[node] == .125);
        }
    }
    // Cell values cannot stand in for a nodal descriptor despite sharing a mesh.
    CHECK_THROWS(O::ForegroundSnapshot::Capture(mesh, 17, cellError, cellError, 31));
    {
        auto write = nodal.Write(nodes);
        if (mpi.rank == 0 && nodes.NumOwned())
            write.View()(0, 1) = -1;
    }
    CHECK_THROWS(O::ForegroundSnapshot::Capture(mesh, 17, nodal, cellError, 31));
    // Detached capture remains the same material data after later field edits.
    if (!captured.cells.empty())
        CHECK(captured.cells[0].nodalError[0] == .125);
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
