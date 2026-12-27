#pragma once

#include "doctest.h"
#include "Cauchy/Geometry/PrepareCartesianDomainGeometry.hpp"
#include "Cauchy/Core/Simulation.hpp"
#include "CartesianFixture.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "../Geom/BoundaryWallFixture.hpp"
#include <set>

namespace CartesianGeometryTest
{
    namespace C = DNDS::Cauchy;
    namespace G = DNDS::Geom;
    namespace T = G::Cartesian;
    namespace R = DNDS::Runtime;
    using I = DNDS::index;
    using Point = Eigen::Vector3d;

    // Test data are assembled in physical leaf order; production numerical
    // arrays use the compact cell order, with owned rows followed by ghosts.
    inline Eigen::MatrixXd CompactRows(const Eigen::MatrixXd &leaves,
                                       const T::CartesianCellNumbering &numbering, bool ghosts = false)
    {
        const I owned = numbering.Cells().NumOwned();
        const I count = ghosts ? numbering.Cells().NumGhost() : owned;
        Eigen::MatrixXd result(count, leaves.cols());
        for (I row = 0; row < count; ++row)
        {
            const I leaf = numbering.CellToLeaf(row + (ghosts ? owned : 0));
            REQUIRE(leaf >= 0);
            REQUIRE(leaf < leaves.rows());
            result.row(row) = leaves.row(leaf);
        }
        return result;
    }
    inline std::vector<Point> CompactCenters(const C::FiniteVolume &fv)
    {
        const auto read = fv.PreparedGeometry().MeshFacade().AcquireRead();
        const auto mesh = read.HostView();
        std::vector<Point> result;
        for (I cell = 0; cell < fv.Metrics().NumCellProc(); ++cell)
        {
            const I leaf = fv.Metrics().IsCartesian() ? fv.Metrics().CartesianNumbering().CellToLeaf(cell) : cell;
            const G::Elem::Quadrature rule(G::Elem::Element{mesh.CellType(leaf)}, 1);
            result.push_back(mesh.CellMap(leaf, std::get<0>(rule.GetQuadraturePointInfo(0))).point);
        }
        return result;
    }

    inline std::shared_ptr<R::CommunicationContext> Communication()
    {
        return R::CommunicationContext::Duplicate(MPI_COMM_WORLD);
    }
    inline uint64_t Global(uint64_t value)
    {
        MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
        return value;
    }
    inline C::CartesianMeshSettings Settings()
    {
        C::CartesianMeshSettings settings;
        settings.height = 6;
        settings.maximumLevel = 4;
        settings.baseSize = .5;
        // Deliberately keep minimumSide=0: the ingress owns the documented
        // automatic floor, whereas the underlying adaptivity requires >0.
        return settings;
    }
    inline C::CartesianRegionSettings Box(int dim, double lower, double upper)
    {
        C::CartesianRegionSettings region;
        region.kind = "box";
        for (int a = 0; a < dim; ++a)
        {
            region.center[size_t(a)] = .5 * (lower + upper);
            region.halfExtents[size_t(a)] = .5 * (upper - lower);
        }
        return region;
    }
    template <int dim, class Function>
    void Visit(const C::PreparedDomainGeometry &geometry, Function &&function)
    {
        geometry.VisitSource([&](const auto &source)
                             {
            if constexpr (std::is_same_v<std::decay_t<decltype(source)>, C::CartesianDomainSource<dim>>)
                function(source);
            else FAIL("unexpected prepared source type"); });
    }
    struct Leaf
    {
        Point lower = Point::Zero(), upper = Point::Zero();
        unsigned level = 0;
        T::SolidCellRecord solid;
    };
    template <int dim>
    std::vector<Leaf> Leaves(const C::PreparedDomainGeometry &geometry)
    {
        std::vector<Leaf> result;
        Visit<dim>(geometry, [&](const auto &source)
                   {
            const auto &tree = source.space.Mesh().Topology();
            const auto read = source.solid.AcquireRead();
            const auto mask = read.HostView();
            for (I row = 0; row < tree.OwnedCount(); ++row)
            {
                const auto key = tree.OwnedNode(row);
                Leaf leaf;
                leaf.level = key.level;
                leaf.solid = mask.Record(row);
                for (int a = 0; a < dim; ++a)
                {
                    leaf.lower[a] = std::ldexp(double(key.anchor[size_t(a)]), -int(tree.Topology().Height()));
                    leaf.upper[a] = leaf.lower[a] + std::ldexp(1., -int(key.level));
                }
                result.push_back(leaf);
            } });
        return result;
    }
    template <int dim>
    void Uniform(const C::PreparedDomainGeometry &geometry, unsigned level, const C::CartesianMeshSettings &settings)
    {
        REQUIRE(geometry.IsCurrent());
        CHECK(geometry.IsCartesian());
        CHECK(geometry.Dimension() == dim);
        CHECK_THROWS(geometry.UnstructuredOwner());
        Visit<dim>(geometry, [&](const auto &source)
                   {
            const auto &tree = source.space.Mesh().Topology();
            CHECK(tree.Codec().Ordering() == (settings.ordering == "morton" ? G::DyadicTree::SfcOrdering::Morton : G::DyadicTree::SfcOrdering::Hilbert));
            CHECK(tree.Topology().Height() == unsigned(settings.height));
            CHECK(Global(uint64_t(tree.OwnedCount())) == (uint64_t(1) << (dim * level)));
            uint64_t previous = 0;
            for (I row = 0; row < tree.OwnedCount(); ++row)
            {
                const auto key = tree.OwnedNode(row);
                CHECK(key.level == level);
                const auto interval = tree.Codec().Interval(key);
                if (row) CHECK(interval.begin == previous);
                previous = interval.end;
            }
            const auto &root = source.space.Mesh().Root();
            CHECK(root.side == settings.side);
            for (int a = 0; a < dim; ++a)
            {
                CHECK(root.origin[size_t(a)] == settings.origin[size_t(a)]);
                for (int b = 0; b < dim; ++b) CHECK(root.axes[size_t(a)][size_t(b)] == settings.axes[size_t(a)][size_t(b)]);
                CHECK(source.space.Mesh().BoundaryZones()[size_t(2 * a)] == settings.boundaryZones[size_t(2 * a)]);
                CHECK(source.space.Mesh().BoundaryZones()[size_t(2 * a + 1)] == settings.boundaryZones[size_t(2 * a + 1)]);
            } });
    }
    inline C::DomainSettings SpatialSettings(int dim)
    {
        C::DomainSettings settings;
        settings.mesh.kind = "cartesian";
        settings.mesh.dimension = dim;
        settings.numerics.reconstruction = "constant";
        settings.numerics.limiter = "none";
        settings.numerics.p1Limiter = "none";
        settings.implicit.nIterCellSmoothScale = 0;
        settings.equation.transport = "inviscid";
        settings.equation.source = "none";
        settings.boundaries["2"].kind = "slipWall";
        return settings;
    }
}
