#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "TreeOversetFixture.hpp"
#include "Geom/Cartesian/MaterialSizing.hpp"
#include <limits>
#include <cmath>

// Four quads: a three-cell chain and a disconnected stretched quad.
// Cells and nodes are independently block distributed, including empty ranks.
static DNDS::ssp<G::UnstructuredMesh> QuadChain(const DNDS::MPIInfo &mpi)
{
    using I = DNDS::index;
    const auto nr = DNDS::EvenSplitRange(mpi.rank, mpi.size, 12);
    const auto cr = DNDS::EvenSplitRange(mpi.rank, mpi.size, 4);
    const auto br = DNDS::EvenSplitRange(mpi.rank, mpi.size, 12);
    const auto nodes = G::EntitySpace::CreateOwned(G::EntityKind::Node, mpi, nr.second - nr.first);
    const auto cells = nodes.CreateSibling(G::EntityKind::Cell, cr.second - cr.first);
    const auto bnd = nodes.CreateSibling(G::EntityKind::Bnd, br.second - br.first);
    const I cn[4][4]{{0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {8, 9, 11, 10}};
    const I bn[12][2]{{0, 1}, {1, 2}, {2, 3}, {3, 7}, {7, 6}, {6, 5}, {5, 4}, {4, 0}, {8, 9}, {9, 11}, {11, 10}, {10, 8}};
    auto cones = R::BuildArrayRows<I>(size_t(cells.NumOwned()), [](size_t)
                                      { return size_t(4); }, [&](size_t row, auto out)
                                      { for(int j=0;j<4;++j) out[j]=cn[cr.first+I(row)][j]; }, 4);
    auto boundaries = R::BuildArrayRows<I>(size_t(bnd.NumOwned()), [](size_t)
                                           { return size_t(2); }, [&](size_t row, auto out)
                                           { for(int j=0;j<2;++j) out[j]=bn[br.first+I(row)][j]; }, 2);
    auto coords = R::BuildArrayRows<double>(size_t(nodes.NumOwned()), [](size_t)
                                            { return size_t(3); }, [&](size_t row, auto out)
                                            {
        const I n=nr.first+I(row);
        out[0]=n<8 ? double(n%4) : 10. + 4.*double((n-8)%2);
        out[1]=n<8 ? double(n/4) : double((n-8)/2);
        out[2]=0; }, 3);
    auto ci = R::BuildArrayRows<G::ElemInfo>(size_t(cells.NumOwned()), [](size_t)
                                             { return size_t(1); }, [](size_t, auto out)
                                             { out[0] = {G::Elem::Quad4, G::INTERNAL_ZONE}; }, 1);
    auto bi = R::BuildArrayRows<G::ElemInfo>(size_t(bnd.NumOwned()), [](size_t)
                                             { return size_t(1); }, [](size_t, auto out)
                                             { out[0] = {G::Elem::Line2, G::BC_ID_DEFAULT_FAR}; }, 1);
    G::NativeMeshInput input{mpi, 2, cells, nodes, bnd, cones, boundaries, coords, ci, bi, {}};
    auto state = G::ConstructNativeMesh(std::move(input));
    state = G::PrepareNativeMeshTopology(*state, mpi, true, false);
    return G::UnstructuredMesh::FromNative(mpi, std::move(state));
}

TEST_CASE("Material sizes use actual edges and synchronous unique neighbors")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    auto mesh = QuadChain(mpi);
    const auto cells = mesh->Entities(G::EntityKind::Cell);
    auto volume = G::Cartesian::PrepareMaterialSize(*mesh, "volume", 0);
    auto edge = G::Cartesian::PrepareMaterialSize(*mesh, "maximumEdge", 0);
    auto v = volume->Read(cells), e = edge->Read(cells);
    for (DNDS::index row = 0; row < cells.NumOwned(); ++row)
    {
        const auto id = mesh->OriginalEntityId(G::EntityKind::Cell, row);
        CHECK(v.View()(row, 0) == doctest::Approx(id == 3 ? 2 : 1));
        CHECK(e.View()(row, 0) == doctest::Approx(id == 3 ? 4 : 1));
    }
    R::Array<DNDS::real> values(R::RowLayout::Dense(size_t(cells.NumOwned()), 1));
    G::EntityField<DNDS::real> field(cells, values);
    {
        auto w = field.Write(cells);
        for (DNDS::index row = 0; row < cells.NumOwned(); ++row)
            w.View()(row, 0) = mesh->OriginalEntityId(G::EntityKind::Cell, row) == 0 ? 1 : 4;
    }
    const auto context = R::CommunicationContext::Duplicate(mpi.comm);
    using Input = G::Cartesian::MaterialSizeInput;
    std::vector<std::optional<Input>> requests{
        Input{*mesh, "volume", 1, &field}, std::nullopt, Input{*mesh, "maximumEdge", 2, &field},
        Input{*mesh, "volume", 4, &field}};
    if (mpi.size > 1)
    {
        requests[2]->passes = mpi.rank == 0 ? 3 : 2;
        CHECK_THROWS(G::Cartesian::PrepareMaterialSizes(context, requests));
        requests[2]->passes = 2;
    }
    auto joint = G::Cartesian::PrepareMaterialSizes(context, requests);
    CHECK_FALSE(joint[1]);
    for (int pass : {1, 2, 4})
    {
        auto result = G::Cartesian::PrepareMaterialSize(*mesh, "volume", pass, &field);
        auto r = result->Read(cells);
        auto batched = joint[pass == 1 ? 0 : pass == 2 ? 2
                                                       : 3]
                           ->Read(cells);
        const double expected[2][4]{{1, 3, 4, 4}, {1, 8. / 3, 3.5, 4}};
        for (DNDS::index row = 0; row < cells.NumOwned(); ++row)
        {
            CHECK(batched.View()(row, 0) == r.View()(row, 0));
            if (pass <= 2)
                CHECK(r.View()(row, 0) == doctest::Approx(expected[pass - 1][mesh->OriginalEntityId(G::EntityKind::Cell, row)]));
        }
    }
}

TEST_CASE("Prism material volume and longest edge exclude diagonals")
{
    using I = DNDS::index;
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    const auto nr = DNDS::EvenSplitRange(mpi.rank, mpi.size, 6), br = DNDS::EvenSplitRange(mpi.rank, mpi.size, 5);
    const auto nodes = G::EntitySpace::CreateOwned(G::EntityKind::Node, mpi, nr.second - nr.first);
    const auto cells = nodes.CreateSibling(G::EntityKind::Cell, mpi.rank == 0 ? 1 : 0);
    const auto bnd = nodes.CreateSibling(G::EntityKind::Bnd, br.second - br.first);
    auto cones = R::BuildArrayRows<I>(size_t(cells.NumOwned()), [](size_t)
                                      { return size_t(6); }, [](size_t, auto out)
                                      {for(I i=0;i<6;++i) out[i]=i; }, 6);
    G::Elem::Element prism{G::Elem::Prism6};
    const std::array<I, 6> ids{{0, 1, 2, 3, 4, 5}};
    auto boundaries = R::BuildArrayRows<I>(size_t(bnd.NumOwned()), [&](size_t row)
                                           { return size_t(G::Elem::GetFaceType(G::Elem::Prism6, int(br.first + I(row))) == G::Elem::Tri3 ? 3 : 4); }, [&](size_t row, auto out)
                                           { prism.ExtractFaceNodes(int(br.first + I(row)), ids, out); });
    const double xyz[6][3]{{0, 0, 0}, {4, 0, 0}, {0, 1, 0}, {0, 0, 2}, {4, 0, 2}, {0, 1, 2}};
    auto coords = R::BuildArrayRows<double>(size_t(nodes.NumOwned()), [](size_t)
                                            { return size_t(3); }, [&](size_t row, auto out)
                                            {for(int j=0;j<3;++j) out[j]=xyz[nr.first+I(row)][j]; }, 3);
    auto ci = R::BuildArrayRows<G::ElemInfo>(size_t(cells.NumOwned()), [](size_t)
                                             { return size_t(1); }, [](size_t, auto out)
                                             { out[0] = {G::Elem::Prism6, G::INTERNAL_ZONE}; }, 1);
    auto bi = R::BuildArrayRows<G::ElemInfo>(size_t(bnd.NumOwned()), [](size_t)
                                             { return size_t(1); }, [&](size_t row, auto out)
                                             { out[0] = {G::Elem::GetFaceType(G::Elem::Prism6, int(br.first + I(row))), G::BC_ID_DEFAULT_FAR}; }, 1);
    G::NativeMeshInput input{mpi, 3, cells, nodes, bnd, cones, boundaries, coords, ci, bi, {}};
    auto state = G::ConstructNativeMesh(std::move(input));
    state = G::PrepareNativeMeshTopology(*state, mpi, true, false);
    auto mesh = G::UnstructuredMesh::FromNative(mpi, std::move(state));
    const auto space = mesh->Entities(G::EntityKind::Cell);
    auto volume = G::Cartesian::PrepareMaterialSize(*mesh, "volume", 0);
    auto edge = G::Cartesian::PrepareMaterialSize(*mesh, "maximumEdge", 0);
    auto v = volume->Read(space), e = edge->Read(space);
    for (I row = 0; row < space.NumOwned(); ++row)
    {
        CHECK(v.View()(row, 0) == doctest::Approx(std::cbrt(4.)));
        CHECK(e.View()(row, 0) == doctest::Approx(std::sqrt(17.)));
    }
}

TEST_CASE("Material sizing validates the field and preserves a constant through smoothing")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    auto fixture = Fixture(mpi);
    auto &mesh = *fixture.mesh;
    const auto cells = mesh.Entities(G::EntityKind::Cell);
    R::Array<DNDS::real> values(R::RowLayout::Dense(size_t(cells.NumOwned()), 1));
    G::EntityField<DNDS::real> supplied(cells, values);
    {
        auto out = supplied.Write(cells);
        for (DNDS::index row = 0; row < cells.NumOwned(); ++row)
            out.View()(row, 0) = 4;
    }
    const auto result = G::Cartesian::PrepareMaterialSize(mesh, "volume", 2, &supplied);
    {
        auto in = result->Read(cells);
        for (DNDS::index row = 0; row < cells.NumOwned(); ++row)
            CHECK(in.View()(row, 0) == doctest::Approx(4));
    }
    CHECK_THROWS(G::Cartesian::PrepareMaterialSize(mesh, "volume", -1, &supplied));
    CHECK_THROWS(G::Cartesian::PrepareMaterialSize(mesh, "not-a-metric", 0));
    {
        auto out = supplied.Write(cells);
        for (DNDS::index row = 0; row < cells.NumOwned(); ++row)
            out.View()(row, 0) = -1;
    }
    CHECK_THROWS(G::Cartesian::PrepareMaterialSize(mesh, "volume", 0, &supplied));
    {
        auto out = supplied.Write(cells);
        for (DNDS::index row = 0; row < cells.NumOwned(); ++row)
            out.View()(row, 0) = std::numeric_limits<DNDS::real>::quiet_NaN();
    }
    CHECK_THROWS(G::Cartesian::PrepareMaterialSize(mesh, "volume", 0, &supplied));
    auto other = Fixture(mpi);
    CHECK_THROWS(G::Cartesian::PrepareMaterialSize(*other.mesh, "volume", 0, &supplied));
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    int result;
    {
        doctest::Context context(argc, argv);
        result = context.run();
    }
    MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    DNDS::MPI::Finalize();
    return result;
}
