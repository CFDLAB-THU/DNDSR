#pragma once

#include "CartesianCellSpace.hpp"
#include <map>

namespace DNDS::Geom::Cartesian
{
    struct BoundaryPatch
    {
        index face, cell;
        FaceParentMap map;
    };

    /// Owned integration faces, in the side/slot order of the base mesh.
    /// Optional cache entries are local cell numbers or the boundary sentinel.
    template <int dim>
    class CartesianAdjacency
    {
        CartesianCellSpace<dim> _space;
        std::vector<index> _core, _dependent;
        std::map<int32_t, std::vector<BoundaryPatch>> _boundaries;
        std::optional<Runtime::Array<index>> _neighbors;

    public:
        explicit CartesianAdjacency(CartesianCellSpace<dim> space, bool cache = false, bool requireZones = false)
            : _space(std::move(space))
        {
            const auto read = _space.Mesh().AcquireRead();
            const auto mesh = read.HostView();
            if (requireZones)
                for (unsigned side = 0; side < 2u * dim; ++side)
                    DNDS_check_throw_info(_space.Mesh().Periodic().enabled[side / 2] || _space.Mesh().BoundaryZones()[side] > 0,
                                          "unassigned Cartesian root boundary");
            for (index cell = 0; cell < mesh.ownedCells; ++cell)
            {
                bool remote = false;
                const auto faces = mesh.CellFaces(cell);
                for (index slot = 0; slot < index(faces.size()); ++slot)
                {
                    const auto face = faces[slot];
                    const auto other = mesh.OtherCell(cell, face, slot);
                    if (other == UnInitIndex)
                        _boundaries[mesh.faceInfo(face, 0).zone].push_back({face, cell, mesh.FaceInCell(cell, face, slot)});
                    else
                        remote |= other >= mesh.ownedCells;
                }
                (remote ? _dependent : _core).push_back(cell);
            }
            if (cache)
                _neighbors.emplace(Runtime::BuildArrayRows<index>(mesh.ownedCells, [&](size_t cell)
                                                                  { return mesh.CellFaces(cell).size(); }, [&](size_t cell, auto out)
                                                                  {
                        const auto faces = mesh.CellFaces(cell);
                        for (size_t i = 0; i < faces.size(); ++i)
                            out[i] = mesh.OtherCell(cell, faces[i], index(i)); }));
        }

        const auto &Space() const { return _space; }
        const auto &Core() const { return _core; }
        const auto &HaloDependent() const { return _dependent; }
        const auto &Boundaries() const { return _boundaries; }
        size_t NeighborCacheBytes() const
        {
            size_t bytes = 0;
            if (_neighbors)
                _neighbors->SharedStorage()->VisitAllocations([&](uint64_t, size_t size, Runtime::Device)
                                                              { bytes += size; });
            return bytes;
        }
        std::pair<index, index> WorkRange(bool dependent, int worker, int workers) const
        {
            DNDS_check_throw_info(worker >= 0 && worker < workers, "invalid Cartesian work range");
            return EvenSplitRange(worker, workers, index(dependent ? _dependent.size() : _core.size()));
        }
        class Read
        {
            typename CartesianTreeMesh<dim>::Read _mesh;
            std::optional<Runtime::Array<index>::ReadLease> _neighbors;

        public:
            explicit Read(const CartesianAdjacency &adjacency) : _mesh(adjacency.Space().Mesh().AcquireRead())
            {
                if (adjacency._neighbors)
                    _neighbors.emplace(adjacency._neighbors->Read());
            }
            CellFaceIncidenceView Incidence() const
            {
                auto view = _mesh.HostView().Incidence();
                if (_neighbors)
                    view.cellFaceNeighbors.owned = _neighbors->View();
                return view;
            }
        };
        Read AcquireRead() const { return Read(*this); }
    };
}
