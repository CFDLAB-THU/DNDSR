#include "DNDS/Core/IndexBounds.hpp"
#include "Cauchy/Implicit/JacobianGeometry.hpp"
#include "Cauchy/Implicit/LinearPattern.hpp"

namespace DNDS::Cauchy
{
    JacobianGeometryStorage::JacobianGeometryStorage(FiniteVolumeStencilStorage::ReadAccess stencil,
                                                     const std::vector<std::vector<index>> &columns)
        : _stencil(std::move(stencil))
    {
        _stencil.VisitTyped([&](const auto &view)
                            {
            view.ValidateDevice(Runtime::Device::Host());
            DNDS_check_throw_info(view.jacobianOffsets.RowCount() == index(columns.size()) + 1,
                                  "Jacobian symbolic columns differ from owned stencil rows");
            sameComponentFrames = true;
            for (index iCell = 0; iCell < index(columns.size()); ++iCell)
                for (const auto iFace : view.topology.CellFaces(iCell))
                    sameComponentFrames = sameComponentFrames && !view.metric.periodic.Rotates(iFace);
            Build(columns, view.topology, view.jacobianOffsets, Runtime::ExecutionContext::Host()); });
    }
    JacobianGeometryStorage::JacobianGeometryStorage(FiniteVolumeStencilStorage::ReadAccess stencil,
                                                     const std::vector<std::vector<index>> &columns,
                                                     Geom::CellFaceIncidenceView symbolicTopology,
                                                     bool sameFrames, Runtime::ExecutionContext context)
        : _stencil(std::move(stencil)), sameComponentFrames(sameFrames)
    {
        // Compatibility for callers supplying the historical all-active raw
        // topology. Production setup supplies its numerical topology and prefix.
        symbolicTopology.ValidateDevice(Runtime::Device::Host());
        DNDS_check_throw_info(symbolicTopology.cellFaces.RowCount() >= index(columns.size()),
                              "Jacobian symbolic topology has too few owned rows");
        Runtime::Array<CFV::LocalIndex> prefix(Runtime::RowLayout::Dense(index(columns.size()) + 1, 1));
        {
            auto write = prefix.Write();
            index offset = 0;
            for (index cell = 0; cell < index(columns.size()); ++cell)
            {
                write.At(cell, 0) = IndexBounds::Cast<CFV::LocalIndex>(offset, "Jacobian symbolic incidence offset");
                offset = IndexBounds::Add<CFV::LocalIndex>(offset, symbolicTopology.CellFaces(cell).size(), "Jacobian symbolic incidence offset");
            }
            write.At(index(columns.size()), 0) = IndexBounds::Cast<CFV::LocalIndex>(offset, "Jacobian symbolic incidence offset");
        }
        const auto read = prefix.Read();
        Build(columns, symbolicTopology, Geom::ReadGeometryRows<1>(read), context);
    }
    template <class Topology>
    JacobianGeometryStorage::JacobianGeometryStorage(FiniteVolumeStencilStorage::ReadAccess stencil,
                                                     std::shared_ptr<const LinearPatternStorage> columns, const Topology &topology,
                                                     Geom::GeometryRows<CFV::LocalIndex, 1> offsets,
                                                     bool sameFrames, Runtime::ExecutionContext context)
        : _stencil(std::move(stencil)), _symbolic(std::move(columns)), sameComponentFrames(sameFrames)
    {
        DNDS_check_throw_info(_symbolic, "missing symbolic Jacobian column pattern");
        Build(_symbolic->CopyColumns(), topology, offsets, context);
    }
    template <class Topology>
    void JacobianGeometryStorage::Build(const std::vector<std::vector<index>> &columns,
                                        const Topology &topology,
                                        Geom::GeometryRows<CFV::LocalIndex, 1> jacobianOffsets,
                                        Runtime::ExecutionContext context)
    {
        topology.ValidateDevice(Runtime::Device::Host());
        jacobianOffsets.ValidateDevice(Runtime::Device::Host());
        DNDS_check_throw_info(jacobianOffsets.RowCount() == index(columns.size()) + 1 && jacobianOffsets(0, 0) == 0,
                              "Jacobian symbolic incidence offsets differ from owned rows");
        _stencil.VisitTyped([&](const auto &view)
                            { DNDS_check_throw_info((std::is_same_v<std::decay_t<decltype(view.topology)>, Topology>) &&
                                                        view.routing.GetDevice() == context.device &&
                                                        view.jacobianOffsets.RowCount() == jacobianOffsets.RowCount(),
                                                    "Jacobian symbolic routing and retained stencil kinds/row spaces/devices differ"); });
        if constexpr (std::is_same_v<Topology, Geom::CellFaceIncidenceView>)
            DNDS_check_throw_info(topology.cellFaces.RowCount() >= index(columns.size()), "Jacobian topology has too few cell rows");
        else
            DNDS_check_throw_info(topology.numerical.mesh.ownedCells == index(columns.size()), "Jacobian numerical topology owned row count differs");
        std::vector<size_t> columnLengths;
        index blocks = 0;
        for (const auto &row : columns)
        {
            DNDS_check_throw_info(std::is_sorted(row.begin(), row.end()) &&
                                      std::adjacent_find(row.begin(), row.end()) == row.end(),
                                  "Jacobian symbolic columns must be sorted and unique");
            columnLengths.push_back(row.size());
            blocks = IndexBounds::Add<LocalIndex>(blocks, row.size(), "Cauchy Jacobian block offsets");
        }
        _columns = Runtime::Array<LocalIndex>(Runtime::RowLayout::Ragged(columnLengths));
        _blockOffsets = Runtime::Array<LocalIndex>(Runtime::RowLayout::Dense(index(columns.size()) + 1, 1));
        std::vector<size_t> lengths(blocks, 0);
        const auto columnSlot = [&](index iCell, index other)
        {
            const auto &row = columns[iCell];
            const auto found = std::lower_bound(row.begin(), row.end(), other);
            DNDS_check_throw_info(found != row.end() && *found == other,
                                  "Jacobian symbolic incidence has no sparse column");
            return index(found - row.begin());
        };
        {
            auto columnWrite = _columns.Write(), offsetWrite = _blockOffsets.Write();
            const auto c = columnWrite.View<Runtime::CSRRows>();
            const auto offsets = offsetWrite.View<Runtime::FixedRows<1, 1>>();
            index first = 0;
            for (index iCell = 0; iCell < index(columns.size()); ++iCell)
            {
                offsets(iCell, 0) = first;
                for (index j = 0; j < index(columns[iCell].size()); ++j)
                    c(iCell, j) = IndexBounds::Cast<LocalIndex>(columns[iCell][j], "Cauchy Jacobian column");
                const auto faces = topology.CellFaces(iCell);
                if constexpr (!std::is_same_v<Topology, Geom::CellFaceIncidenceView>)
                    DNDS_check_throw_info(topology.IsActive(iCell) || columns[iCell].empty(), "Jacobian hole row must have no off-diagonal columns");
                DNDS_check_throw_info(jacobianOffsets(iCell + 1, 0) >= jacobianOffsets(iCell, 0) &&
                                          jacobianOffsets(iCell + 1, 0) - jacobianOffsets(iCell, 0) == faces.size(),
                                      "Jacobian numerical incidence prefix differs from cell faces");
                for (rowsize slot = 0; slot < faces.size(); ++slot)
                {
                    const index other = topology.CellFaceOther(iCell, faces[slot], slot);
                    if (other != UnInitIndex && other != iCell)
                        ++lengths[first + columnSlot(iCell, other)];
                }
                first += c.RowSize(iCell);
            }
            offsets(index(columns.size()), 0) = first;
        }
        _incidences = Runtime::Array<LocalIndex>(Runtime::RowLayout::Ragged(lengths));
        {
            const auto offsetsRead = _blockOffsets.Read();
            const auto offsets = Geom::ReadGeometryRows<1>(offsetsRead);
            auto write = _incidences.Write();
            const auto incidences = write.View<Runtime::CSRRows>();
            std::vector<index> next(blocks, 0);
            for (index iCell = 0; iCell < index(columns.size()); ++iCell)
            {
                const auto faces = topology.CellFaces(iCell);
                for (rowsize slot = 0; slot < faces.size(); ++slot)
                {
                    const index other = topology.CellFaceOther(iCell, faces[slot], slot);
                    if (other == UnInitIndex || other == iCell)
                        continue;
                    const index iBlock = offsets(iCell, 0) + columnSlot(iCell, other);
                    incidences(iBlock, next[iBlock]++) = IndexBounds::Add<LocalIndex>(jacobianOffsets(iCell, 0), slot, "Jacobian incidence route");
                }
            }
        }
        if (context.device != Runtime::Device::Host())
        {
            _columns = _columns.To(context.device, context);
            _blockOffsets = _blockOffsets.To(context.device, context);
            _incidences = _incidences.To(context.device, context);
        }
        _columns.SetName("Cauchy/linear/jacobianGeometry/columns", DNDS_ALLOCATION_SITE());
        _blockOffsets.SetName("Cauchy/linear/jacobianGeometry/blockOffsets", DNDS_ALLOCATION_SITE());
        _incidences.SetName("Cauchy/linear/jacobianGeometry/incidences", DNDS_ALLOCATION_SITE());
    }
#define DNDS_INSTANTIATE_JACOBIAN_TOPOLOGY(Topology) \
    template JacobianGeometryStorage::JacobianGeometryStorage(FiniteVolumeStencilStorage::ReadAccess, std::shared_ptr<const LinearPatternStorage>, const Topology &, Geom::GeometryRows<CFV::LocalIndex, 1>, bool, Runtime::ExecutionContext);
    DNDS_INSTANTIATE_JACOBIAN_TOPOLOGY(Geom::CellFaceIncidenceView)
    DNDS_INSTANTIATE_JACOBIAN_TOPOLOGY(CartesianStencilTopologyView<2>)
    DNDS_INSTANTIATE_JACOBIAN_TOPOLOGY(CartesianStencilTopologyView<3>)
#undef DNDS_INSTANTIATE_JACOBIAN_TOPOLOGY
    bool JacobianGeometryStorage::MatchesColumns(const LinearPatternStorage &pattern) const
    {
        return _symbolic.get() == &pattern || CopyColumns() == pattern.CopyColumns();
    }
    std::vector<std::vector<index>> JacobianGeometryStorage::CopyColumns() const
    {
        if (_symbolic)
            return _symbolic->CopyColumns();
        const auto host = _columns.GetDevice() == Runtime::Device::Host() ? _columns : _columns.To(Runtime::Device::Host());
        const auto read = host.Read();
        const auto view = read.View<Runtime::CSRRows>();
        std::vector<std::vector<index>> result(view.RowCount());
        for (index iRow = 0; iRow < view.RowCount(); ++iRow)
            for (const auto column : view[iRow])
                result[iRow].push_back(column);
        return result;
    }
}
