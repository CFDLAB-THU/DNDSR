#pragma once

#include "doctest.h"
#include "Geom/Cartesian/CartesianCellSpace.hpp"
#include "Geom/Cartesian/CartesianFaceSpace.hpp"
#include "Geom/Cartesian/CartesianSolid.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "NativePeriodicFixtures.hpp"
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <map>
#include <set>

namespace CartesianPeriodicTest
{
    namespace C = DNDS::Geom::Cartesian;
    namespace D = DNDS::Geom::DyadicTree;
    namespace G = DNDS::Geom;
    namespace R = DNDS::Runtime;
    using I = DNDS::index;
    using Point = Eigen::Vector3d;
    using Matrix = Eigen::MatrixXd;
    constexpr unsigned Height = 6;
    constexpr int WallZone = 23;

    inline I Global(I local)
    {
        MPI_Allreduce(MPI_IN_PLACE, &local, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
        return local;
    }
    template <int dim>
    using Key = D::DyadicNodeKey<dim>;
    template <int dim>
    std::vector<Key<dim>> Keys(const D::DistributedDyadicTree<dim> &tree)
    {
        // Tiny maintained fixtures only: a global key list is the independent
        // brute-force oracle, never a production search or setup facility.
        const DNDS::MPIInfo mpi(tree.Context()->Communicator());
        std::vector<uint32_t> local;
        for (I row = 0; row < tree.OwnedCount(); ++row)
        {
            const auto key = tree.OwnedNode(row);
            local.insert(local.end(), key.anchor.begin(), key.anchor.end());
            local.push_back(key.level);
        }
        const int count = int(local.size());
        std::vector<int> counts(size_t(mpi.size)), starts(size_t(mpi.size));
        MPI_Allgather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, mpi.comm);
        int total = 0;
        for (int rank = 0; rank < mpi.size; ++rank)
        {
            starts[size_t(rank)] = total;
            total += counts[size_t(rank)];
        }
        std::vector<uint32_t> all(size_t(total), 0);
        MPI_Allgatherv(local.data(), count, MPI_UINT32_T, all.data(), counts.data(), starts.data(), MPI_UINT32_T, mpi.comm);
        std::vector<Key<dim>> result;
        for (size_t at = 0; at < all.size(); at += dim + 1)
        {
            Key<dim> key;
            std::copy_n(all.begin() + at, dim, key.anchor.begin());
            key.level = uint8_t(all[at + dim]);
            result.push_back(key);
        }
        std::sort(result.begin(), result.end());
        return result;
    }
    template <int dim>
    Eigen::Matrix3d Axes(const C::CartesianRoot<dim> &root)
    {
        Eigen::Matrix3d result = Eigen::Matrix3d::Identity();
        for (int i = 0; i < dim; ++i)
            for (int j = 0; j < dim; ++j)
                result(i, j) = root.axes[i][j];
        return result;
    }
    template <int dim>
    Point World(const C::CartesianRoot<dim> &root, const Point &normalized)
    {
        Point result = root.side * Axes(root) * normalized;
        for (int i = 0; i < dim; ++i)
            result[i] += root.origin[i];
        return result;
    }
    template <int dim>
    Point Center(const C::CartesianRoot<dim> &root, const Key<dim> &key, unsigned height = Height)
    {
        Point normalized = Point::Zero();
        for (int axis = 0; axis < dim; ++axis)
            normalized[axis] = std::ldexp(double(key.anchor[axis]), -int(height)) + std::ldexp(.5, -int(key.level));
        return World(root, normalized);
    }
    template <int dim>
    struct Contact
    {
        Key<dim> other;
        std::array<int, dim> image{};
        std::array<int64_t, dim> lower{}, upper{};
        unsigned side = 0, level = 0;
        bool Periodic() const
        {
            return std::any_of(image.begin(), image.end(), [](int value)
                               { return value != 0; });
        }
        double Area(const C::CartesianRoot<dim> &root, unsigned height = Height) const
        {
            return std::pow(std::ldexp(root.side, -int(height)) * (upper[(side / 2 + 1) % dim] - lower[(side / 2 + 1) % dim]), dim - 1);
        }
        Point PointAt(const C::CartesianRoot<dim> &root, const Point &eta = Point::Zero(), unsigned height = Height) const
        {
            Point normalized = Point::Zero();
            int tangent = 0;
            for (int axis = 0; axis < dim; ++axis)
                normalized[axis] = std::ldexp(double(lower[axis]) + (axis == int(side / 2) ? 0 : .5 * (1 + eta[tangent++]) * double(upper[axis] - lower[axis])), -int(height));
            return World(root, normalized);
        }
    };
    template <int dim>
    std::vector<Contact<dim>> Contacts(const Key<dim> &source, const std::vector<Key<dim>> &keys,
                                       C::PeriodicAxes<dim> periodic, unsigned height = Height)
    {
        std::vector<Contact<dim>> result;
        const int64_t n = int64_t(1) << height, span = int64_t(1) << (height - source.level);
        unsigned images = 1;
        for (int a = 0; a < dim; ++a)
            images *= 3;
        for (const auto &other : keys)
            for (unsigned ordinal = 0; ordinal < images; ++ordinal)
            {
                Contact<dim> face;
                face.other = other;
                face.level = std::max(source.level, other.level);
                unsigned code = ordinal;
                bool valid = true;
                int touching = 0;
                for (int axis = 0; axis < dim; ++axis)
                {
                    face.image[axis] = int(code % 3) - 1;
                    code /= 3;
                    if (!periodic.enabled[axis] && face.image[axis])
                        valid = false;
                    const int64_t lo = source.anchor[axis], hi = lo + span;
                    const int64_t otherLo = other.anchor[axis] + n * face.image[axis];
                    const int64_t otherHi = otherLo + (int64_t(1) << (height - other.level));
                    face.lower[axis] = std::max(lo, otherLo);
                    face.upper[axis] = std::min(hi, otherHi);
                    if (hi == otherLo || lo == otherHi)
                    {
                        ++touching;
                        face.side = 2 * axis + (hi == otherLo);
                    }
                    else if (face.lower[axis] >= face.upper[axis])
                        valid = false;
                }
                if (valid && touching == 1)
                    result.push_back(face);
            }
        return result;
    }

    template <int dim>
    struct Fixture
    {
        C::CartesianCellSpace<dim> space;
        std::vector<Key<dim>> keys;
        explicit Fixture(D::SfcOrdering ordering, unsigned level = 2, bool adaptive = false, bool rotated = false,
                         unsigned mask = (1u << dim) - 1, MPI_Comm communicator = MPI_COMM_WORLD)
            : space(Build(ordering, level, adaptive, rotated, mask, communicator)), keys(Keys(space.Mesh().Topology())) {}
        static C::CartesianCellSpace<dim> Build(D::SfcOrdering ordering, unsigned level, bool adaptive, bool rotated, unsigned mask,
                                                MPI_Comm communicator = MPI_COMM_WORLD)
        {
            const auto context = R::CommunicationContext::Duplicate(communicator);
            auto tree = D::DistributedDyadicTree<dim>::Uniform(context, Height, level, ordering);
            if (adaptive)
            {
                std::vector<uint8_t> flags(size_t(tree.OwnedCount()));
                for (I row = 0; row < tree.OwnedCount(); ++row)
                    flags[size_t(row)] = tree.OwnedNode(row).anchor[0] == 0 && tree.OwnedNode(row).anchor[1] == 0;
                tree = tree.RefineOwned(flags);
            }
            C::CartesianRoot<dim> root;
            root.origin.fill(-.31);
            root.side = 1.7;
            Eigen::Matrix3d axes = Eigen::Matrix3d::Identity();
            if (rotated)
            {
                axes = Eigen::AngleAxisd(.31, Point::UnitZ()).toRotationMatrix();
                if constexpr (dim == 3)
                    axes = Eigen::AngleAxisd(-.23, Point::UnitX()).toRotationMatrix() * Eigen::AngleAxisd(.19, Point::UnitY()).toRotationMatrix() * axes;
            }
            for (int i = 0; i < dim; ++i)
                for (int j = 0; j < dim; ++j)
                    root.axes[i][j] = axes(i, j);
            C::PeriodicAxes<dim> periodic;
            for (int axis = 0; axis < dim; ++axis)
                periodic.enabled[axis] = mask & (1u << axis);
            tree = periodic.Balance(std::move(tree), D::BalanceMode::Full, Height + 1);
            std::array<int32_t, 2 * dim> zones;
            zones.fill(7);
            return C::CartesianCellSpace<dim>::Build(C::CartesianTreeMesh<dim>::Build(std::move(tree), root, nullptr, zones, periodic));
        }
    };

    /// Genuine conforming P1 torus with the tree's owned-cell order but its own
    /// canonical node numbering and image cones. No tree face metadata is used.
    template <int dim>
    std::shared_ptr<G::UnstructuredMesh> Unstructured(const Fixture<dim> &fixture)
    {
        const auto &tree = fixture.space.Mesh().Topology();
        const DNDS::MPIInfo mpi(tree.Context()->Communicator());
        REQUIRE(!fixture.keys.empty());
        const unsigned level = fixture.keys.front().level;
        for (const auto &key : fixture.keys)
            REQUIRE(key.level == level);
        REQUIRE(fixture.space.Mesh().Periodic().Mask() == (1u << dim) - 1);
        const I width = I(1) << level;
        I totalNodes = 1;
        for (int axis = 0; axis < dim; ++axis)
            totalNodes *= width;
        auto nodes = G::EntitySpace::CreateOwned(G::EntityKind::Node, mpi, mpi.rank == 0 ? totalNodes : 0);
        auto cells = nodes.CreateSibling(G::EntityKind::Cell, tree.OwnedCount());
        const auto id = [width](const std::array<I, 3> &point)
        {
            I result = 0, stride = 1;
            for (int axis = 0; axis < dim; ++axis)
            {
                result += (point[axis] % width) * stride;
                stride *= width;
            }
            return result;
        };
        const std::array<std::array<I, 3>, 8> vertices{{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}};
        G::Elem::Element element{dim == 2 ? G::Elem::Quad4 : G::Elem::Hex8};
        std::vector<std::vector<I>> cones, boundaries;
        std::vector<std::vector<G::NodePeriodicBits>> bits, boundaryBits;
        std::vector<int> zones;
        const std::array<int, 3> lowerZone{G::BC_ID_PERIODIC_1, G::BC_ID_PERIODIC_2, G::BC_ID_PERIODIC_3};
        const std::array<int, 3> upperZone{G::BC_ID_PERIODIC_1_DONOR, G::BC_ID_PERIODIC_2_DONOR, G::BC_ID_PERIODIC_3_DONOR};
        for (I row = 0; row < tree.OwnedCount(); ++row)
        {
            const auto key = tree.OwnedNode(row);
            std::array<I, 3> cell{};
            for (int axis = 0; axis < dim; ++axis)
                cell[axis] = key.anchor[axis] >> (Height - level);
            cones.emplace_back();
            bits.emplace_back();
            std::vector<I> localVertices;
            for (int vertex = 0; vertex < (1 << dim); ++vertex)
            {
                auto point = cell;
                uint8_t image = 0;
                for (int axis = 0; axis < dim; ++axis)
                {
                    point[axis] += vertices[size_t(vertex)][axis];
                    if (point[axis] == width)
                        image |= 1u << axis;
                }
                cones.back().push_back(id(point));
                bits.back().push_back(G::NodePeriodicBits{image});
                localVertices.push_back(vertex);
            }
            for (int face = 0; face < element.GetNumFaces(); ++face)
            {
                std::vector<I> local(dim == 2 ? 2 : 4), faceNodes(local.size());
                std::vector<G::NodePeriodicBits> faceBits(local.size());
                element.ExtractFaceNodes(face, localVertices, local);
                for (int axis = 0; axis < dim; ++axis)
                    for (int upper = 0; upper < 2; ++upper)
                        if ((cell[axis] + upper == (upper ? width : 0)) && std::all_of(local.begin(), local.end(), [&](I vertex)
                                                                                       { return vertices[size_t(vertex)][axis] == upper; }))
                        {
                            element.ExtractFaceNodes(face, cones.back(), faceNodes);
                            element.ExtractFaceNodes(face, bits.back(), faceBits);
                            boundaries.push_back(faceNodes);
                            boundaryBits.push_back(faceBits);
                            zones.push_back(upper ? upperZone[axis] : lowerZone[axis]);
                        }
            }
        }
        auto bnd = nodes.CreateSibling(G::EntityKind::Bnd, I(boundaries.size()));
        G::NativeMeshInput input{mpi, dim, cells, nodes, bnd, NativePeriodicFixtures::Rows(cones), NativePeriodicFixtures::Rows(boundaries),
                                 R::Array<double>(R::RowLayout::Dense(nodes.NumOwned(), 3)), R::Array<G::ElemInfo>(R::RowLayout::Dense(cells.NumOwned(), 1)), R::Array<G::ElemInfo>(R::RowLayout::Dense(bnd.NumOwned(), 1))};
        input.periodic = true;
        input.cellNodesPbi = NativePeriodicFixtures::Rows(bits);
        input.boundaryNodesPbi = NativePeriodicFixtures::Rows(boundaryBits);
        const auto &root = fixture.space.Mesh().Root();
        for (int axis = 0; axis < dim; ++axis)
            input.periodicInfo.translation[axis + 1].map() = root.side * Axes(root).col(axis);
        {
            auto coordinates = input.coordinates.Write();
            for (I row = 0; row < nodes.NumOwned(); ++row)
            {
                I code = row;
                Point normalized = Point::Zero();
                for (int axis = 0; axis < dim; ++axis)
                {
                    normalized[axis] = double(code % width) / width;
                    code /= width;
                }
                const auto point = World(root, normalized);
                for (int axis = 0; axis < 3; ++axis)
                    coordinates.View()(row, axis) = point[axis];
            }
            auto ci = input.cellInfo.Write(), bi = input.boundaryInfo.Write();
            for (I row = 0; row < cells.NumOwned(); ++row)
                ci.View()(row, 0) = {element.type, G::INTERNAL_ZONE};
            for (I row = 0; row < bnd.NumOwned(); ++row)
                bi.View()(row, 0) = {dim == 2 ? G::Elem::Line2 : G::Elem::Quad4, zones[size_t(row)]};
        }
        auto result = G::UnstructuredMesh::FromNative(mpi, G::ConstructNativeMesh(std::move(input)));
        result->PrepareNativeTopology();
        return result;
    }
}
