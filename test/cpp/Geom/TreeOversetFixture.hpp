#pragma once

#include "Geom/TreeOverset/TreeOversetManager.hpp"
#include "Geom/Unstructured/NativeMeshBuilder.hpp"
#include "Geom/Connectivity/NativeMeshTopology.hpp"
#include "Geom/Interface/BoundaryCondition.hpp"

namespace G = DNDS::Geom;
namespace O = G::TreeOverset;
namespace D = G::DyadicTree;
namespace R = DNDS::Runtime;

struct NativeFixture
{
    DNDS::ssp<G::UnstructuredMesh> mesh;
    O::NativeFieldBundle fields;
};

static NativeFixture WithFields(DNDS::ssp<G::UnstructuredMesh> mesh)
{
    NativeFixture result;
    result.mesh = std::move(mesh);
    const auto ns = result.mesh->Entities(G::EntityKind::Node), cs = result.mesh->Entities(G::EntityKind::Cell);
    R::Array<double> nodal(R::RowLayout::Dense(size_t(ns.NumOwned()), 2, 5));
    R::Array<double> error(R::RowLayout::Dense(size_t(cs.NumOwned()), 1));
    R::Array<double> values(R::RowLayout::Dense(size_t(cs.NumOwned()), 3, 7));
    {
        auto n = nodal.Write(), e = error.Write(), v = values.Write();
        for (DNDS::index row = 0; row < ns.NumOwned(); ++row)
        {
            n.View()(size_t(row), 0) = double(result.mesh->OriginalEntityId(G::EntityKind::Node, row)) / 128;
            n.View()(size_t(row), 1) = .125;
        }
        for (DNDS::index row = 0; row < cs.NumOwned(); ++row)
        {
            const auto id = result.mesh->OriginalEntityId(G::EntityKind::Cell, row);
            e.View()(size_t(row), 0) = .25;
            v.View()(size_t(row), 0) = double(uint64_t(id) >> 32);
            v.View()(size_t(row), 1) = 0x1p32 + double(uint32_t(id));
            v.View()(size_t(row), 2) = 0x1p33;
        }
    }
    result.fields.Add(*result.mesh, "distance", G::EntityKind::Node, std::make_shared<G::EntityField<double>>(ns, nodal));
    result.fields.Add(*result.mesh, "error", G::EntityKind::Cell, std::make_shared<G::EntityField<double>>(cs, error));
    result.fields.Add(*result.mesh, "state", G::EntityKind::Cell, std::make_shared<G::EntityField<double>>(cs, values));
    return result;
}

static NativeFixture Fixture(const DNDS::MPIInfo &mpi, const std::shared_ptr<R::CommunicationContext> &context = {})
{
    // Nodes and exterior faces are independently block distributed. Initial
    // cells all reside on domain rank zero, including with reversed rank order.
    constexpr DNDS::index width = 4, totalNodes = 25, totalCells = 32;
    const auto nr = DNDS::EvenSplitRange(mpi.rank, mpi.size, totalNodes);
    const auto br = DNDS::EvenSplitRange(mpi.rank, mpi.size, 4 * width);
    const auto nodes = G::EntitySpace::CreateOwned(G::EntityKind::Node, mpi, nr.second - nr.first);
    const auto cells = nodes.CreateSibling(G::EntityKind::Cell, mpi.rank == 0 ? totalCells : 0);
    const auto boundaries = nodes.CreateSibling(G::EntityKind::Bnd, br.second - br.first);
    auto node = [](DNDS::index x, DNDS::index y)
    { return 5 * y + x; };
    auto cones = R::BuildArrayRows<DNDS::index>(size_t(cells.NumOwned()), [](size_t)
                                                { return size_t(3); }, [&](size_t row, auto out)
                                                {
            const auto square = DNDS::index(row)/2, x = square%width, y = square/width;
            out[0] = node(x,y); out[1] = row%2 ? node(x+1,y+1) : node(x+1,y);
            out[2] = row%2 ? node(x,y+1) : node(x+1,y+1); }, 3);
    auto bcones = R::BuildArrayRows<DNDS::index>(size_t(boundaries.NumOwned()), [](size_t)
                                                 { return size_t(2); }, [&](size_t row, auto out)
                                                 {
            const auto global = br.first + DNDS::index(row), side = global/width, k = global%width;
            if (side == 0) { out[0] = node(k,0); out[1] = node(k+1,0); }
            if (side == 1) { out[0] = node(width,k); out[1] = node(width,k+1); }
            if (side == 2) { out[0] = node(width-k,width); out[1] = node(width-k-1,width); }
            if (side == 3) { out[0] = node(0,width-k); out[1] = node(0,width-k-1); } }, 2);
    auto coordinates = R::BuildArrayRows<double>(size_t(nodes.NumOwned()), [](size_t)
                                                 { return size_t(3); }, [&](size_t row, auto out)
                                                 {
            const auto global = nr.first + DNDS::index(row);
            out[0] = .125 + .75*(global%5)/width; out[1] = .125 + .75*(global/5)/width; out[2] = 0; }, 3);
    auto cellInfo = R::BuildArrayRows<G::ElemInfo>(size_t(cells.NumOwned()), [](size_t)
                                                   { return size_t(1); }, [](size_t, auto out)
                                                   { out[0] = G::ElemInfo{G::Elem::Tri3, G::INTERNAL_ZONE}; }, 1);
    auto bndInfo = R::BuildArrayRows<G::ElemInfo>(size_t(boundaries.NumOwned()), [](size_t)
                                                  { return size_t(1); }, [](size_t, auto out)
                                                  { out[0] = G::ElemInfo{G::Elem::Line2, G::BC_ID_DEFAULT_FAR}; }, 1);
    G::NativeMeshInput input{mpi, 2, cells, nodes, boundaries, cones, bcones, coordinates, cellInfo, bndInfo, {}};
    for (const auto &space : {nodes, cells, boundaries})
        input.ids.emplace(space.Kind(), R::BuildArrayRows<DNDS::index>(size_t(space.NumOwned()), [](size_t)
                                                                       { return size_t(1); }, [&](size_t row, auto out)
                                                                       { out[0] = 100 + space.LocalToGlobal(DNDS::index(row)); }, 1));
    G::NativeMeshBuildOptions options;
    options.communication = context;
    auto state = G::ConstructNativeMesh(std::move(input), options);
    state = G::PrepareNativeMeshTopology(*state, mpi, true, false);
    return WithFields(G::UnstructuredMesh::FromNative(mpi, std::move(state)));
}
