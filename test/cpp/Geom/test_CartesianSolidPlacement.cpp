#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CartesianSolidPlacementFixture.hpp"
#include "NativeMeshOverlapFixture.hpp"
#include <type_traits>

namespace T = SolidPlacementTest;
namespace C = DNDS::Geom::Cartesian;
namespace D = DNDS::Geom::DyadicTree;
namespace R = DNDS::Runtime;
using I = DNDS::index;
static_assert(std::is_nothrow_move_constructible_v<DNDS::Geom::EntitySpace>);
static_assert(std::is_nothrow_move_constructible_v<R::VersionTracker::ReadLease>);
static_assert(std::is_nothrow_move_constructible_v<DNDS::Geom::EntitySpace::NumberingRead>);

template <int dim>
static void CheckMetadata(DNDS::MPIInfo mpi, T::Case kind, D::SfcOrdering ordering)
{
    const auto space = T::Space<dim>(mpi, kind, ordering);
    const auto mask = T::Mask(space, kind);
    CHECK(mask.GetDevice() == R::Device::Host());
    const auto same = mask.Placed(R::Device::Host(), R::ExecutionContext::Host());
    CHECK(same.Publication() == mask.Publication());
    CHECK(same.Faces().Publication() == mask.Faces().Publication());
    CHECK(same.Activity().Publication() == mask.Activity().Publication());
    CHECK_NOTHROW(same.ValidateFor(space));
    CHECK_NOTHROW(same.Faces().ValidateFor(space.Cells(), space.Mesh().Publication(), mask.Publication()));
    auto read = mask.AcquireRead();
    const auto view = read.HostView();
    CHECK(view.publicationIdentity == mask.Publication().get());
    CHECK(view.generation == 73);
    CHECK(view.records.RowCount() == space.Cells().NumLocal());
    CHECK(view.activity.flags.RowCount() == space.Cells().NumOwned());
    CHECK(view.faces.receivers.RowCount() == 0);
    for (I cell = 0; cell < view.faces.localCells; ++cell)
    {
        const auto probe = T::Probe(view, cell);
        CHECK(probe.active == probe.faceActive);
        CHECK(probe.chi == (probe.kind == uint8_t(C::SolidCellKind::ForcingBand) ? 1 : 0));
        if (kind != T::Case::Mixed)
        {
            const auto expected = kind == T::Case::Fluid ? C::SolidCellKind::Fluid : kind == T::Case::Hole ? C::SolidCellKind::Hole
                                                                                                           : C::SolidCellKind::ForcingBand;
            CHECK(probe.kind == uint8_t(expected));
            CHECK(probe.body == (kind == T::Case::Fluid ? DNDS::UnInitIndex : 17));
            CHECK(probe.zone == (kind == T::Case::Fluid ? 0 : 5));
        }
        if (cell >= view.faces.ownedCells)
            continue;
        CHECK(probe.ownedActive == probe.active);
        CHECK(mask.Activity().Flags()[size_t(cell)] == probe.active);
        CHECK(probe.incidences == (probe.active ? 2 * dim : 0));
        for (const auto &face : view.faces.CellFaces(cell))
        {
            CHECK_FALSE(face.IsOverset());
            if (face.kind == DNDS::Geom::TreeOverset::ActiveFaceKind::PhysicalSolid)
            {
                CHECK(face.zone == 5);
                CHECK(face.neighbor == DNDS::UnInitIndex);
            }
        }
    }
    const auto changedOrder = space.Cells().WithGhosts({});
    CHECK_THROWS(mask.Activity().ValidateFor(changedOrder));
    CHECK_THROWS(mask.Faces().ValidateFor(changedOrder, space.Mesh().Publication(), mask.Publication()));
    read.Complete(R::Completion::Record(R::ExecutionContext::Host()));
    CHECK_THROWS(read.View());
    CHECK_THROWS(read.Complete(R::Completion::Record(R::ExecutionContext::Host())));
    read.Wait();

    auto survivor = [&]
    {
        auto temporary = T::Mask(space, kind);
        return temporary.AcquireRead();
    }();
    auto moved = std::move(survivor);
    CHECK_THROWS(survivor.View());
    CHECK(moved.View().records.RowCount() == view.faces.localCells);
    moved.Wait();
}

TEST_CASE("Static solid CPU reads preserve masks identity closure and empty ranks")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    for (const auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
        for (const auto kind : {T::Case::Fluid, T::Case::Hole, T::Case::Band, T::Case::Mixed})
        {
            CheckMetadata<2>(mpi, kind, order);
            CheckMetadata<3>(mpi, kind, order);
        }
}

TEST_CASE("Static solid source checks reject stale entry without invalidating acquired views")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    const auto space = T::Space<2>(mpi, T::Case::Band, D::SfcOrdering::Morton);
    const auto ready = std::make_shared<bool>(true);
    auto bodies = T::Bodies<2>(T::Case::Band, ready);
    const auto mask = C::CartesianSolidMask<2>::Prepare(space, bodies);
    const auto identity = mask.Publication();
    auto retained = mask.AcquireRead();
    *ready = false;
    CHECK_THROWS(mask.AcquireRead());
    CHECK_THROWS(mask.Faces().AcquireRead());
    CHECK_THROWS(mask.Placed(R::Device::Host(), R::ExecutionContext::Host()));
    CHECK(retained.View().publicationIdentity == identity.get());
    *ready = true;
    auto invalid = bodies;
    if (mpi.rank == 0)
        invalid[0].zone = 0;
    CHECK_THROWS(C::CartesianSolidMask<2>::Prepare(space, invalid));
    CHECK_NOTHROW(C::CartesianSolidMask<2>::Prepare(space, bodies));
    CHECK(mask.Publication() == identity);
    CHECK_NOTHROW(mask.Validate());
}

TEST_CASE("Activity reads pin numbering and reject stale entity epochs")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    auto fixture = DNDS::Geom::OverlapTest::BuildNativeFixture(mpi);
    const auto cells = fixture.mesh->Entities(DNDS::Geom::EntityKind::Cell);
    const C::CellActivity activity(cells, std::vector<uint8_t>(size_t(cells.NumOwned()), 1));
    {
        auto moved = [&]
        {
            auto original = cells.ReadNumbering();
            return std::make_unique<DNDS::Geom::EntitySpace::NumberingRead>(std::move(original));
        }();
        CHECK_THROWS(fixture.mesh->versions.BeginMutation(R::Change::Layout));
        if (cells.NumOwned())
            CHECK(moved->LocalToGlobal(0) == cells.LocalToGlobal(0));
    }
    {
        auto read = activity.AcquireRead();
        CHECK_THROWS(fixture.mesh->versions.BeginMutation(R::Change::Layout));
        CHECK(read.View().flags.RowCount() == cells.NumOwned());
    }
    {
        auto mutation = fixture.mesh->versions.BeginMutation(R::Change::Layout);
        mutation.Commit();
    }
    CHECK_THROWS(activity.AcquireRead());
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    const int result = doctest::Context(argc, argv).run();
    MPI_Finalize();
    return result;
}
