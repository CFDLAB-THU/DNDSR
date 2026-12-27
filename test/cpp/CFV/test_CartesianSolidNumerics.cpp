#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CartesianSolidNumericsFixture.hpp"
#include "Geom/Cartesian/CartesianActiveSpace.hpp"
#include "CFV/Plans/CartesianNumericalTopology.hpp"

namespace CartesianSolidNumericsTest
{
    R::Device TestDevice() { return R::Device::Host(); }
}
namespace
{
    namespace S = CartesianSolidNumericsTest;
    namespace C = S::C;
    namespace F = S::F;
    namespace G = S::G;
    namespace R = S::R;
    namespace O = G::TreeOverset;
    using I = DNDS::index;

    template <int dim>
    void CheckProjectedTopology(S::SolidCase kind, bool useUnion)
    {
        S::Fixture<dim> fixture(S::T::D::SfcOrdering::Morton, true, kind, false);
        const auto numbering = useUnion
                                   ? C::CartesianCellNumbering::Build(fixture.space.Cells(), std::vector<uint8_t>(size_t(fixture.space.Cells().NumOwned()), 1))
                                   : C::CartesianCellNumbering::Build(fixture.mask.Faces());
        const auto mesh = C::CartesianActiveSpace<dim>::Build(fixture.space, numbering);
        const auto faces = fixture.mask.Faces().Project(numbering);
        const auto meshRead = mesh.AcquireRead();
        const auto faceRead = faces.AcquireRead();
        F::CartesianNumericalTopologyView<dim> topology{meshRead.View(), faceRead.View(), false};
        CHECK_NOTHROW(topology.ValidateHostIncidences());
        bool expectedAll = true;
        for (I cell = 0; cell < topology.mesh.localCells; ++cell)
            expectedAll = expectedAll && topology.activeFaces.active(cell, 0) != 0;
        CHECK(topology.activeFaces.allLocalActive == expectedAll);
        if (!useUnion)
            CHECK(topology.activeFaces.allLocalActive);
        I holeParent[2] = {0, 0};
        for (I face = 0; face < topology.mesh.localFaces; ++face)
        {
            const auto raw = topology.mesh.FaceCells(face);
            const auto numeric = topology.FaceCells(face);
            for (unsigned p = 0; p < 2; ++p)
            {
                const bool active = raw[p] != DNDS::UnInitIndex && topology.IsActive(raw[p]);
                CHECK(numeric[p] == (active ? raw[p] : DNDS::UnInitIndex));
                if (raw[p] != DNDS::UnInitIndex && !active && raw[1 - p] != DNDS::UnInitIndex && topology.IsActive(raw[1 - p]))
                    ++holeParent[p];
            }
        }
        I totals[2] = {holeParent[0], holeParent[1]};
        MPI_Allreduce(MPI_IN_PLACE, totals, 2, DNDS::DNDS_MPI_INDEX, MPI_SUM, MPI_COMM_WORLD);
        if (kind != S::SolidCase::All)
            CHECK(totals[kind == S::SolidCase::Low ? 0 : 1] > 0);

        const auto original = topology.activeFaces.faces;
        std::vector<size_t> sizes(size_t(topology.mesh.ownedCells));
        I chosen = DNDS::UnInitIndex, chosenSlot = DNDS::UnInitIndex;
        for (I cell = 0; cell < topology.mesh.ownedCells; ++cell)
        {
            sizes[size_t(cell)] = original[cell].size();
            if (chosen == DNDS::UnInitIndex && sizes[size_t(cell)])
            {
                chosen = cell;
                chosenSlot = 0;
            }
        }
        // Each bad descriptor points to a private CSR copy whose lease stays
        // live through validation. Never alter the retained publication.
        if (chosen != DNDS::UnInitIndex)
            for (int fault = 0; fault < 5; ++fault)
            {
                R::Array<O::ActiveFaceIncidence> copy(R::RowLayout::Ragged(sizes));
                {
                    auto write = copy.Write();
                    auto out = write.View<R::CSRRows>();
                    for (I cell = 0; cell < topology.mesh.ownedCells; ++cell)
                        for (I slot = 0; slot < I(sizes[size_t(cell)]); ++slot)
                            out(cell, slot) = original(cell, slot);
                    auto &bad = out(chosen, chosenSlot);
                    switch (fault)
                    {
                    case 0:
                        bad.slot = DNDS::rowsize(bad.slot + 1);
                        break;
                    case 1:
                        bad.face = topology.mesh.localFaces;
                        break;
                    case 2:
                        bad.back = !bad.back;
                        break;
                    case 3:
                        bad.kind = O::ActiveFaceKind::Neighbor;
                        bad.neighbor = topology.mesh.localCells;
                        break;
                    case 4:
                        bad.kind = O::ActiveFaceKind::PhysicalSolid;
                        bad.neighbor = chosen;
                        break;
                    }
                }
                const auto read = copy.Read();
                auto malformed = topology;
                malformed.activeFaces.faces = G::ReadIncidenceRows(read);
                CHECK_THROWS(malformed.ValidateHostIncidences());
            }
        auto badExtent = topology;
        ++badExtent.activeFaces.localCells;
        CHECK_THROWS(badExtent.ValidateHostIncidences());
        CHECK_NOTHROW(topology.ValidateHostIncidences());
    }

    template <int dim>
    void CheckSelfPeriodicSlots()
    {
        const auto context = R::CommunicationContext::Duplicate(MPI_COMM_WORLD);
        auto tree = S::T::D::DistributedDyadicTree<dim>::Uniform(context, 4, 0, S::T::D::SfcOrdering::Morton);
        C::PeriodicAxes<dim> axes;
        axes.enabled.fill(true);
        const auto space = C::CartesianCellSpace<dim>::Build(C::CartesianTreeMesh<dim>::Build(tree, {}, nullptr, {}, axes));
        const auto mask = C::CartesianSolidMask<dim>::Prepare(space, {});
        const auto meshRead = space.Mesh().AcquireRead();
        const auto faceRead = mask.Faces().AcquireRead();
        F::CartesianNumericalTopologyView<dim> topology{meshRead.View(), faceRead.View(), false};
        CHECK(topology.activeFaces.allLocalActive); // Vacuously true on empty ranks.
        CHECK_NOTHROW(topology.ValidateHostIncidences());
        for (I cell = 0; cell < topology.mesh.ownedCells; ++cell)
        {
            const auto row = topology.activeFaces.CellFaces(cell);
            REQUIRE(row.size() == 2 * dim);
            for (I slot = 0; slot < I(row.size()); ++slot)
            {
                const auto item = row[slot];
                CHECK(item.slot == slot);
                CHECK(item.neighbor == cell);
                const auto pair = topology.FaceCells(item.face);
                CHECK(pair[0] == cell);
                CHECK(pair[1] == cell);
                bool reverse = false;
                for (I other = 0; other < I(row.size()); ++other)
                    reverse |= other != slot && row[other].face == item.face && row[other].back != item.back;
                CHECK(reverse);
            }
        }
    }
}

TEST_CASE("Cartesian numerical topology validates compact and union incidences without changing publications")
{
    for (const auto kind : {S::SolidCase::Low, S::SolidCase::High, S::SolidCase::All})
        for (bool unionSpace : {false, true})
        {
            CheckProjectedTopology<2>(kind, unionSpace);
            CheckProjectedTopology<3>(kind, unionSpace);
        }
    CheckSelfPeriodicSlots<2>();
    CheckSelfPeriodicSlots<3>();
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    int result = doctest::Context(argc, argv).run();
    MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    DNDS::MPI::Finalize();
    return result;
}
