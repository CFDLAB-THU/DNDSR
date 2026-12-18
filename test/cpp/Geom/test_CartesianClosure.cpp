#include "doctest.h"
#include "Geom/Cartesian/CartesianBoundary.hpp"
#include "Geom/Cartesian/CartesianFaceSpace.hpp"

namespace C = DNDS::Geom::Cartesian;
namespace D = DNDS::Geom::DyadicTree;
namespace R = DNDS::Runtime;
using Row = DNDS::index;

template <int dim>
static void CheckClosure(D::SfcOrdering order)
{
    const auto context = R::CommunicationContext::Duplicate(MPI_COMM_WORLD);
    const auto tree = D::DistributedDyadicTree<dim>::Uniform(context, 5, 2, order);
    std::array<int32_t, 2 * dim> zones;
    zones.fill(1);
    const auto mesh = C::CartesianTreeMesh<dim>::Build(tree, {}, nullptr, zones);
    const auto cells = C::CartesianCellSpace<dim>::Build(mesh);
    const auto read = mesh.AcquireRead();
    const auto view = read.HostView();
    const C::CartesianClosure<dim> direct(cells, D::BalanceMode::Face, 1);
    CHECK(direct.Cells().SameOrder(cells.Cells()));
    for (auto mode : {D::BalanceMode::Face, D::BalanceMode::Full})
    {
        const unsigned depth = mode == D::BalanceMode::Face ? 2 : 1;
        const C::CartesianClosure<dim> closure(cells, mode, depth);
        const auto rows = closure.ReadNeighbors();
        for (Row row = 0; row < view.localCells; ++row)
            CHECK(view.CellKey(row) == closure.CellKey(closure.FromBase(row)));
        for (Row row = 0; row < view.ownedCells; ++row)
        {
            std::map<D::DyadicNodeKey<dim>, unsigned> expected;
            const auto key = tree.OwnedNode(row);
            // Independent uniform lattice oracle, including contacts across MPI ranks.
            for (uint64_t i = 0; i < (1u << (2 * dim)); ++i)
            {
                auto other = key;
                unsigned distance = 0, maximum = 0;
                for (int axis = 0; axis < dim; ++axis)
                {
                    other.anchor[axis] = ((i >> (2 * axis)) & 3u) * 8;
                    const unsigned diff = std::abs(int(key.anchor[axis]) - int(other.anchor[axis])) / 8;
                    distance += diff;
                    maximum = std::max(maximum, diff);
                }
                const auto hop = mode == D::BalanceMode::Face ? distance : maximum;
                if (hop && hop <= depth)
                    expected.emplace(other, hop);
            }
            for (const auto &entry : rows.View()[row])
            {
                const auto &other = closure.CellKey(entry.cell);
                CHECK(expected.at(other) == entry.hop);
                expected.erase(other);
            }
            CHECK(expected.empty());
        }
    }
    const C::CartesianFaceSpace<dim> fieldSpace(cells);
    const auto &faces = fieldSpace.Faces();
    DNDS::Geom::EntityField<uint32_t> field(faces, R::Array<uint32_t>(R::RowLayout::Dense(faces.NumOwned(), dim + 1)));
    {
        auto values = field.Write(faces);
        for (Row face = 0; face < view.ownedFaces; ++face)
        {
            const auto key = view.IntegrationFaceKey(face);
            for (int i = 0; i < dim; ++i)
                values.View()(face, i) = key.anchor[i];
            values.View()(face, dim) = key.axis;
        }
    }
    const auto route = field.BuildHaloRoute(faces);
    auto binding = route.Bind(field, faces);
    binding.Begin().Wait();
    const auto ghosts = binding.GhostValues().Read();
    for (Row face = view.ownedFaces; face < view.localFaces; ++face)
    {
        const auto row = fieldSpace.FieldRow(face);
        CHECK(fieldSpace.MeshFace(row) == face);
        const auto key = view.IntegrationFaceKey(face);
        for (int i = 0; i < dim; ++i)
            CHECK(ghosts.View()(row - faces.NumOwned(), i) == key.anchor[i]);
        CHECK(ghosts.View()(row - faces.NumOwned(), dim) == key.axis);
    }

    C::PeriodicAxes<dim> periodic;
    periodic.enabled[0] = true;
    C::BoundaryTag<dim> tag{};
    tag.side = 2;
    tag.zone = 7;
    tag.upper.fill(32);
    tag.upper[0] = 16;
    const C::CartesianBoundary<dim> boundary(cells, periodic, {tag});
    uint64_t tagged = 0;
    for (const auto &[zone, patches] : boundary.Physical())
        if (zone == 7)
            tagged += patches.size();
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(tagged, MPI_COMM_WORLD) == (dim == 2 ? 2 : 8));
    tag.upper[0] = 15;
    CHECK_THROWS(C::CartesianBoundary<dim>(cells, periodic, {tag}));
}

template <int dim>
static void CheckSeam()
{
    const auto context = R::CommunicationContext::Duplicate(MPI_COMM_WORLD);
    auto tree = D::DistributedDyadicTree<dim>::Uniform(context, 5, 0, D::SfcOrdering::Hilbert);
    C::PeriodicAxes<dim> periodic;
    periodic.enabled.fill(true);
    const auto single = C::CartesianCellSpace<dim>::Build(C::CartesianTreeMesh<dim>::Build(tree, {}));
    const C::CartesianClosure<dim> images(single, D::BalanceMode::Full, 1, periodic);
    if (tree.OwnedCount())
    {
        const auto rows = images.ReadNeighbors();
        CHECK(rows.View()[0].size() == (dim == 2 ? 8 : 26));
        CHECK(images.Cells().NumGhost() == 0);
    }
    periodic.enabled.fill(false);
    periodic.enabled[0] = true;
    for (int step = 0; step < 4; ++step)
    {
        std::vector<uint8_t> flags(size_t(tree.OwnedCount()));
        for (Row i = 0; i < tree.OwnedCount(); ++i)
            flags[i] = tree.OwnedNode(i).anchor[0] == 0;
        tree = tree.RefineOwned(flags);
    }
    tree = tree.Repartition(tree.WeightedCuts(std::vector<double>(size_t(tree.OwnedCount()), 1.)));
    const auto before = C::CartesianCellSpace<dim>::Build(C::CartesianTreeMesh<dim>::Build(tree, {}));
    CHECK_THROWS(C::CartesianBoundary<dim>(before, periodic, {}, false));
    tree = periodic.Balance(tree, D::BalanceMode::Face, 6);
    C::CartesianRoot<dim> root;
    std::swap(root.axes[0], root.axes[1]);
    const auto cells = C::CartesianCellSpace<dim>::Build(C::CartesianTreeMesh<dim>::Build(tree, root));
    const C::CartesianBoundary<dim> boundary(cells, periodic, {}, false);
    double area = 0;
    uint64_t split = 0;
    for (const auto &[face, patches] : boundary.Paired())
    {
        split += patches.size() > 1;
        for (const auto &patch : patches)
        {
            C::Point<dim - 1> eta;
            eta.fill(.3125);
            const auto a = boundary.PointOnSide(patch, eta);
            const auto b = boundary.PointOnSide(patch, eta, true);
            const auto shift = boundary.Translation(patch);
            for (int i = 0; i < dim; ++i)
                CHECK(a[i] == doctest::Approx(b[i] + shift[i]));
            area += std::ldexp(1., -(dim - 1) * int(patch.key.level));
        }
    }
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(area, MPI_COMM_WORLD) == doctest::Approx(2.));
    CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(split, MPI_COMM_WORLD) > 0);
}

TEST_CASE("Cartesian extended rings, distributed face fields and aligned physical patches")
{
    for (auto order : {D::SfcOrdering::Morton, D::SfcOrdering::Hilbert})
    {
        CheckClosure<2>(order);
        CheckClosure<3>(order);
    }
}

TEST_CASE("Periodic image closure preserves self contacts and balances split seams")
{
    CheckSeam<2>();
    CheckSeam<3>();
}
