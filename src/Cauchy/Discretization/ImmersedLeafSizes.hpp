#pragma once

#include "ImmersedWall.hpp"
#include "Geom/Cartesian/ImmersedSurface.hpp"
#include "DNDS/Core/OMP.hpp"

namespace DNDS::Cauchy::ImmersedDetail
{
    struct WallQuadrature
    {
        std::vector<Geom::Cartesian::WallIntercept> rule;
        std::vector<size_t> owners;
    };

    /// Preserve body and owner-row order, including when this rank owns
    /// no sites for a selected body. The caller admits local preparation.
    inline WallQuadrature Quadrature(const ImmersedWall &wall, const std::vector<ImmersedWall::Stage> &poses,
                                     std::optional<index> body = {})
    {
        WallQuadrature result;
        bool found = false;
        for (size_t b = 0; b < wall.bodies.size(); ++b)
        {
            const auto &surface = wall.bodies[b].surface;
            if (body && *body != surface.Body())
                continue;
            found = true;
            auto rule = wall.stationary ? wall.stationary->Quadrature() : surface.Quadrature(poses.at(b).pose);
            result.owners.insert(result.owners.end(), rule.size(), b);
            std::move(rule.begin(), rule.end(), std::back_inserter(result.rule));
        }
        DNDS_check_throw_info(found, "unknown immersed load body ID");
        return result;
    }

    template <int dim>
    std::vector<real> LeafSizes(const Geom::Cartesian::CartesianCellSpace<dim> &space, const std::vector<Geom::Cartesian::WallIntercept> &rule)
    {
        const auto &tree = space.Mesh().Topology();
        const auto &root = space.Mesh().Root();
        std::vector<std::array<uint32_t, dim>> cells(rule.size());
        tree.Context()->LocalStage([&]
                                   { OMP::ForSetupRows(0, index(rule.size()), [&](index i)
                                                       {
                    Geom::Cartesian::Point<dim> p;
                    std::copy_n(rule[i].point.data(), dim, p.begin());
                    const auto q = root.Normalized(p);
                    for (int j = 0; j < dim; ++j)
                    {
                        DNDS_check_throw_info(q[j] > 0 && q[j] < 1, "immersed force point outside tree");
                        cells[i][j] = uint32_t(q[j] * tree.Topology().LatticeSize());
                    } }); });
        const auto hits = tree.LocateLeaves(cells);
        std::vector<real> sizes;
        tree.Context()->LocalStage([&]
                                   {
                const auto read = hits.leaves.Read();
                const auto rows = read.View();
                sizes.resize(rule.size());
                OMP::ForSetupRows(0, index(rule.size()), [&](index i)
                                  {
                    const auto leaves = rows[i];
                    DNDS_check_throw_info(leaves.size() == 1, "missing immersed force leaf");
                    sizes[size_t(i)] = std::ldexp(root.side, -int(leaves[0].key.level));
                }); });
        return sizes;
    }
}
