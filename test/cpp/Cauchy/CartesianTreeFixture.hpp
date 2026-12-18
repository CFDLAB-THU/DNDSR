#pragma once

#include "doctest.h"
#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"
#include "Cauchy/Core/DomainExecutionContext.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"
#include "Geom/Cartesian/CartesianSolid.hpp"
#include "../CFV/CartesianGradientFixture.hpp"
#include "../Geom/NativePeriodicFixtures.hpp"
#include <Eigen/Geometry>
#include <limits>

namespace CartesianTreeCauchyTest
{
    namespace C = DNDS::Cauchy;
    namespace G = DNDS::Geom;
    namespace T = G::Cartesian;
    namespace D = G::DyadicTree;
    namespace R = DNDS::Runtime;
    namespace P = CartesianGradientTest;
    using I = DNDS::index;
    using Matrix = Eigen::MatrixXd;
    using Point = Eigen::Vector3d;
    constexpr int WallZone = 23;
    constexpr double Sentinel = -731.25;
    enum class Solid
    {
        None,
        Low,
        All
    };
    R::Device TestDevice();

    struct Geometry
    {
        P::Geometry physical;
        std::vector<uint8_t> active;
        std::vector<I> ghostOnlyActiveFaces;
        I parentOneWalls = 0, splitWalls = 0, ownedHoleGhostActive = 0;
    };

    template <int dim>
    struct Fixture
    {
        T::CartesianCellSpace<dim> space;
        T::CartesianSolidMask<dim> mask;
        Geometry geometry;
        Fixture(bool adaptive, Solid solid, int axis = 0, bool rotated = false, bool reflected = false,
                unsigned level = 2, D::SfcOrdering order = D::SfcOrdering::Morton, bool zeroZones = false)
            : space(BuildSpace(adaptive, rotated, reflected, level, order, zeroZones)),
              mask(BuildMask(space, solid, axis)), geometry(BuildGeometry(space, solid, axis)) {}

        static T::CartesianCellSpace<dim> BuildSpace(bool adaptive, bool rotated, bool reflected, unsigned level,
                                                     D::SfcOrdering order, bool zeroZones)
        {
            const auto context = R::CommunicationContext::Duplicate(MPI_COMM_WORLD);
            auto tree = D::DistributedDyadicTree<dim>::Uniform(context, 5, adaptive ? 1 : level, order);
            if (adaptive)
            {
                std::vector<uint8_t> refine(size_t(tree.OwnedCount()));
                for (I row = 0; row < tree.OwnedCount(); ++row)
                    refine[size_t(row)] = tree.OwnedNode(row).anchor[0] == 0;
                tree = tree.RefineOwned(refine).Balance(5);
            }
            T::CartesianRoot<dim> root;
            root.side = 1.8;
            root.origin.fill(-.6);
            Eigen::Matrix3d axes = Eigen::Matrix3d::Identity();
            if (rotated)
            {
                axes = Eigen::AngleAxisd(.37, Point::UnitZ()).toRotationMatrix();
                if constexpr (dim == 3)
                    axes = Eigen::AngleAxisd(.29, Point::UnitX()).toRotationMatrix() *
                           Eigen::AngleAxisd(-.23, Point::UnitY()).toRotationMatrix() * axes;
            }
            if (reflected)
                axes.col(0) = -axes.col(0);
            for (int a = 0; a < dim; ++a)
                for (int b = 0; b < dim; ++b)
                    root.axes[a][b] = axes(a, b);
            std::array<int32_t, 2 * dim> zones;
            for (int side = 0; side < 2 * dim; ++side)
                zones[size_t(side)] = zeroZones ? 0 : 7 + side;
            return T::CartesianCellSpace<dim>::Build(T::CartesianTreeMesh<dim>::Build(tree, root, nullptr, zones));
        }

        static std::pair<Point, Point> Bounds(const T::CartesianCellSpace<dim> &source, Solid solid, int axis)
        {
            Point lower = Point::Zero(), upper = Point::Zero();
            for (int a = 0; a < dim; ++a)
            {
                lower[a] = -20;
                upper[a] = 20;
            }
            if (solid == Solid::Low)
            {
                const auto &root = source.Mesh().Root();
                double cut = root.origin[size_t(axis)] + .031 * root.side;
                for (int a = 0; a < dim; ++a)
                    cut += .5 * root.side * root.axes[size_t(axis)][size_t(a)];
                upper[axis] = cut;
            }
            return {lower, upper};
        }

        static T::CartesianSolidMask<dim> BuildMask(const T::CartesianCellSpace<dim> &source, Solid solid, int axis)
        {
            if (solid == Solid::None)
                return T::CartesianSolidMask<dim>::Prepare(source, {});
            const auto bounds = Bounds(source, solid, axis);
            G::AnalyticFrame frame;
            frame.origin = .5 * (bounds.first + bounds.second);
            return T::CartesianSolidMask<dim>::Prepare(source, {T::SolidBodyCertificate::Analytic(
                                                                   37, WallZone, G::AnalyticRegion::Box(dim, .5 * (bounds.second - bounds.first), frame))});
        }

        static Geometry BuildGeometry(const T::CartesianCellSpace<dim> &source, Solid solid, int axis)
        {
            Geometry result;
            // This helper constructs points, areas and outward normals directly
            // from integer cell/patch keys and the root affine map. It does not
            // consume FV metrics, solid records or numerical active-face lists.
            result.physical = P::MakeGeometry(source);
            auto &g = result.physical;
            const auto bounds = Bounds(source, solid, axis);
            result.active.resize(g.centers.size(), 1);
            for (size_t cell = 0; cell < g.centers.size(); ++cell)
            {
                bool inside = solid != Solid::None;
                for (int vertex = 0; vertex < (1 << dim); ++vertex)
                {
                    Point point = g.centers[cell];
                    for (int a = 0; a < dim; ++a)
                        point += (((vertex >> a) & 1) ? .5 : -.5) * g.side[cell] * g.axes.col(a);
                    for (int a = 0; a < dim; ++a)
                        inside = inside && point[a] >= bounds.first[a] && point[a] <= bounds.second[a];
                }
                result.active[cell] = !inside;
            }
            const auto read = source.Mesh().AcquireRead();
            const auto mesh = read.HostView();
            for (I cell = 0; cell < g.owned; ++cell)
            {
                if (!result.active[size_t(cell)])
                {
                    for (const auto &face : g.cells[size_t(cell)])
                        if (face.other != DNDS::UnInitIndex && face.other >= g.owned && result.active[size_t(face.other)])
                        {
                            ++result.ownedHoleGhostActive;
                            result.ghostOnlyActiveFaces.push_back(face.id);
                        }
                    g.cells[size_t(cell)].clear();
                    continue;
                }
                for (auto &face : g.cells[size_t(cell)])
                    if (face.other != DNDS::UnInitIndex && !result.active[size_t(face.other)])
                    {
                        result.parentOneWalls += mesh.FaceCells(face.id)[1] == cell;
                        result.splitWalls += g.side[size_t(cell)] != g.side[size_t(face.other)];
                        face.other = DNDS::UnInitIndex;
                        face.zone = WallZone;
                    }
            }
            return result;
        }
    };

    /// Real conforming P1 baseline. Uniform tree cells are retained exactly;
    /// there is no unstructured representation of a hanging tree patch here.
    template <int dim>
    std::shared_ptr<G::UnstructuredMesh> ActiveBoxes(const Fixture<dim> &fixture)
    {
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        constexpr I n = 5;
        const auto node = [](I x, I y, I z)
        { return x + n * (y + n * z); };
        const auto grid = [](I id)
        { return std::array<I, 3>{id % n, (id / n) % n, id / (n * n)}; };
        std::vector<std::vector<I>> cones, boundaries;
        std::vector<int> zones;
        const auto read = fixture.space.Mesh().AcquireRead();
        const auto view = read.HostView();
        G::Elem::Element element{dim == 2 ? G::Elem::Quad4 : G::Elem::Hex8};
        for (I cell = 0; cell < view.ownedCells; ++cell)
            if (fixture.geometry.active[size_t(cell)])
            {
                const auto key = view.CellKey(cell);
                REQUIRE(key.level == 2);
                const I step = I(1) << (view.height - key.level);
                const I x = key.anchor[0] / step, y = key.anchor[1] / step, z = dim == 3 ? key.anchor[2] / step : 0;
                cones.push_back({node(x, y, z), node(x + 1, y, z), node(x + 1, y + 1, z), node(x, y + 1, z)});
                if constexpr (dim == 3)
                    cones.back().insert(cones.back().end(), {node(x, y, z + 1), node(x + 1, y, z + 1), node(x + 1, y + 1, z + 1), node(x, y + 1, z + 1)});
                for (int slot = 0; slot < element.GetNumFaces(); ++slot)
                {
                    std::vector<I> face(dim == 2 ? 2 : 4);
                    element.ExtractFaceNodes(slot, cones.back(), face);
                    int side = -1;
                    for (int axis = 0; axis < dim; ++axis)
                        if (std::all_of(face.begin(), face.end(), [&](I id)
                                        { return grid(id)[size_t(axis)] == grid(face[0])[size_t(axis)]; }))
                            side = 2 * axis + (grid(face[0])[size_t(axis)] != std::array<I, 3>{x, y, z}[size_t(axis)]);
                    const auto &faces = fixture.geometry.physical.cells[size_t(cell)];
                    const auto found = std::find_if(faces.begin(), faces.end(), [&](const auto &value)
                                                    { return value.side == side; });
                    REQUIRE(found != faces.end());
                    if (found->other == DNDS::UnInitIndex)
                    {
                        boundaries.push_back(std::move(face));
                        zones.push_back(found->zone);
                    }
                }
            }
        auto nodes = G::EntitySpace::CreateOwned(G::EntityKind::Node, mpi, mpi.rank == 0 ? (dim == 2 ? 25 : 125) : 0);
        auto cells = nodes.CreateSibling(G::EntityKind::Cell, I(cones.size()));
        auto boundary = nodes.CreateSibling(G::EntityKind::Bnd, I(boundaries.size()));
        G::NativeMeshInput input{mpi, dim, cells, nodes, boundary, NativePeriodicFixtures::Rows(cones), NativePeriodicFixtures::Rows(boundaries),
                                 R::Array<double>(R::RowLayout::Dense(nodes.NumOwned(), 3)), R::Array<G::ElemInfo>(R::RowLayout::Dense(cells.NumOwned(), 1)),
                                 R::Array<G::ElemInfo>(R::RowLayout::Dense(boundary.NumOwned(), 1))};
        {
            auto coordinates = input.coordinates.Write();
            const auto &root = fixture.space.Mesh().Root();
            for (I id = 0; id < nodes.NumOwned(); ++id)
                for (int axis = 0; axis < 3; ++axis)
                {
                    double value = axis < dim ? root.origin[size_t(axis)] : 0;
                    if (axis < dim)
                        for (int col = 0; col < dim; ++col)
                            value += root.side * root.axes[size_t(axis)][size_t(col)] * double(grid(id)[size_t(col)]) / 4;
                    coordinates.View()(id, axis) = value;
                }
            auto info = input.cellInfo.Write(), bnd = input.boundaryInfo.Write();
            for (I cell = 0; cell < cells.NumOwned(); ++cell)
                info.View()(cell, 0) = {element.type, G::INTERNAL_ZONE};
            for (I face = 0; face < boundary.NumOwned(); ++face)
                bnd.View()(face, 0) = {dim == 2 ? G::Elem::Line2 : G::Elem::Quad4, zones[size_t(face)]};
        }
        auto mesh = G::UnstructuredMesh::FromNative(mpi, G::ConstructNativeMesh(std::move(input)));
        mesh->PrepareNativeTopology();
        return mesh;
    }

    C::DomainSettings Settings(const Geometry &, bool acm, bool closed = false, int variant = 0);
    Eigen::VectorXd State(const Point &, bool acm, int pass, bool constant = false, bool rest = false);
    Eigen::VectorXd Flux(const Eigen::VectorXd &, const Eigen::VectorXd &, const Point &, bool acm);
    Matrix Expected(const Geometry &, bool acm, int pass, bool constant = false, bool rest = false, bool closed = false);
    void Check(const Matrix &, const Matrix &, double tolerance = 4e-11);
    void CheckBoundary(const C::FiniteVolume &, const Geometry &);
    struct Result
    {
        std::vector<Matrix> residual;
    };
    Result Run(const C::FiniteVolume &, const std::vector<Point> &, const std::vector<uint8_t> &,
               bool acm, int layout, int backend, bool capture, bool auxiliary,
               bool constant = false, bool rest = false);
    std::vector<Point> Centers(const C::FiniteVolume &);
    I Global(I value);
}
