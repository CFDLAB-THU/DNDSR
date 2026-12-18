#pragma once

#include "CartesianAdjacency.hpp"
#include "CartesianClosure.hpp"

namespace DNDS::Geom::Cartesian
{
    /// Tangential bounds in finest-lattice units, increasing root-axis order.
    template <int dim>
    struct BoundaryTag
    {
        unsigned side;
        std::array<uint64_t, dim - 1> lower, upper;
        int32_t zone;
    };

    template <int dim>
    struct PeriodicPatch
    {
        index cell, face, neighbor; // closure cell rows and original root face
        FaceKey<dim> key;           // canonical key on the lower side of the root
        FaceParentMap parent, opposite;
        typename PeriodicAxes<dim>::Image image;
    };

    /// Boundary queries over retained canonical faces. Explicit periodicity
    /// on a nonperiodic source keeps the legacy diagnostic overlay semantics;
    /// it never changes that source's numerical topology. On a periodic source,
    /// Paired contains each owned canonical seam once, from parent zero.
    template <int dim>
    class CartesianBoundary
    {
        CartesianClosure<dim> _closure;
        std::map<int32_t, std::vector<BoundaryPatch>> _physical;
        std::map<index, std::vector<PeriodicPatch<dim>>> _periodic;

        static FaceParentMap Parent(const DyadicTree::DyadicNodeKey<dim> &cell, unsigned side, const FaceKey<dim> &patch)
        {
            FaceParentMap result{uint8_t(side), 0, int8_t(side % 2 ? 1 : -1)};
            if (patch.level == cell.level)
                return result;
            DNDS_check_throw_info(patch.level == cell.level + 1, "periodic seam requires 2:1 balance");
            result.subface = 1;
            unsigned bit = 0;
            for (int axis = 0; axis < dim; ++axis)
                if (axis != patch.axis)
                {
                    if (patch.anchor[axis] != cell.anchor[axis])
                        result.subface += uint8_t(1u << bit);
                    ++bit;
                }
            return result;
        }

    public:
        CartesianBoundary(CartesianCellSpace<dim> space, PeriodicAxes<dim> periodic = {},
                          const std::vector<BoundaryTag<dim>> &tags = {}, bool requireZones = true)
            : _closure(space, DyadicTree::BalanceMode::Face, 1, periodic)
        {
            periodic = _closure.Periodic();
            const auto &tree = space.Mesh().Topology();
            const auto context = tree.Context();
            const auto extent = tree.Topology().LatticeSize();
            Setup::AgreeControl(context, std::array<uint64_t, 2>{tags.size(), requireZones});
            for (const auto &tag : tags)
            {
                std::array<uint64_t, 2 * dim> data{tag.side, uint64_t(tag.zone)};
                std::copy(tag.lower.begin(), tag.lower.end(), data.begin() + 2);
                std::copy(tag.upper.begin(), tag.upper.end(), data.begin() + 1 + dim);
                Setup::AgreeControl(context, data);
            }
            context->LocalStage([&]
                                {
                for (const auto &tag : tags)
                {
                    DNDS_check_throw_info(tag.side < 2 * dim && !periodic.enabled[tag.side / 2] && tag.zone > 0,
                                          "invalid or periodic physical tag");
                    for (int i = 0; i < dim - 1; ++i)
                        DNDS_check_throw_info(tag.lower[i] < tag.upper[i] && tag.upper[i] <= extent, "invalid tag bounds");
                }
                const auto read = space.Mesh().AcquireRead();
                const auto mesh = read.HostView();
                const auto neighbors = _closure.ReadNeighbors();
                for (index face = 0; face < mesh.ownedFaces; ++face)
                {
                    const auto parents = mesh.FaceCells(face);
                    if (mesh.IsPeriodicFace(face))
                    {
                        _periodic[face].push_back({_closure.FromBase(parents[0]), face, _closure.FromBase(parents[1]),
                            mesh.IntegrationFaceKey(face), mesh.FaceInParent(face, 0), mesh.FaceInParent(face, 1), mesh.NeighborImage(face, 0)});
                        continue;
                    }
                    if (parents[1] != UnInitIndex) continue;
                    const index cell = parents[0];
                    const auto key = mesh.CellKey(cell);
                    const auto map = mesh.FaceInCell(cell, face);
                    const int axis = map.boxSide / 2;
                    if (periodic.enabled[axis])
                    {
                        auto &row = _periodic[face];
                        for (const auto &entry : neighbors.BorrowRow(cell))
                        {
                            if (entry.image[axis] != (map.boxSide % 2 ? 1 : -1)) continue;
                            const auto &other = _closure.CellKey(entry.cell);
                            FaceKey<dim> patch{};
                            patch.axis = uint8_t(axis);
                            patch.level = std::max(key.level, other.level);
                            for (int i = 0; i < dim; ++i)
                                if (i != axis) patch.anchor[i] = std::max(key.anchor[i], other.anchor[i]);
                            row.push_back({cell, face, entry.cell, patch, Parent(key, map.boxSide, patch),
                                           Parent(other, map.boxSide ^ 1, patch), entry.image});
                        }
                        DNDS_check_throw_info(!row.empty(), "missing periodic face coverage");
                        const auto count = row.front().parent.subface ? 1u << (dim - 1) : 1u;
                        DNDS_check_throw_info(row.size() == count, "incomplete periodic patch partition");
                        std::sort(row.begin(), row.end(), [](const auto &a, const auto &b)
                            { return a.parent.subface < b.parent.subface; });
                        continue;
                    }
                    const auto bounds = tree.Bounds(key);
                    int32_t zone = mesh.faceInfo(face, 0).zone;
                    bool assigned = false;
                    for (const auto &tag : tags)
                    {
                        if (tag.side != map.boxSide) continue;
                        unsigned j = 0;
                        bool intersects = true, contains = true;
                        for (int i = 0; i < dim; ++i)
                            if (i != axis)
                            {
                                intersects &= bounds.upper[i] > tag.lower[j] && bounds.lower[i] < tag.upper[j];
                                contains &= bounds.lower[i] >= tag.lower[j] && bounds.upper[i] <= tag.upper[j];
                                ++j;
                            }
                        if (!intersects) continue;
                        DNDS_check_throw_info(contains && !assigned, "overlapping tag or tag edge inside a root face");
                        assigned = true;
                        zone = tag.zone;
                    }
                    DNDS_check_throw_info(!requireZones || zone > 0, "unassigned physical boundary");
                    _physical[zone].push_back({face, cell, map});
                } });
        }
        const auto &Closure() const { return _closure; }
        const auto &Physical() const { return _physical; }
        const auto &Paired() const { return _periodic; }
        Point<dim> Translation(const PeriodicPatch<dim> &patch) const
        {
            return _closure.Periodic().Translation(_closure.Base().Mesh().Root(), patch.image);
        }
        /// Map a patch sample in either parent's actual world frame.
        Point<dim> PointOnSide(const PeriodicPatch<dim> &patch, const Point<dim - 1> &eta, bool opposite = false) const
        {
            const auto &mesh = _closure.Base().Mesh();
            const int height = int(mesh.Topology().Topology().Height());
            const auto side = opposite ? patch.opposite.boxSide : patch.parent.boxSide;
            auto normalized = ReferencePatch<dim>(patch.key, height).Map(eta);
            normalized[patch.key.axis] = side % 2;
            return mesh.Root().World(normalized);
        }
    };
}
