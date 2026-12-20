#include "CFV/Plans/LimitedVRPlan.hpp"
#include "CFV/Detail/ReconstructionData.hpp"
#include "CFV/Detail/LimitedVRKernels.hpp"
#include "DNDS/Core/OMP.hpp"

namespace DNDS::CFV
{
    LimitedVRPlan LimitedVRPlan::Prepare(FiniteVolumePlan metrics)
    {
        LimitedVRPlan result(std::move(metrics));
        DNDS_check_throw_info(result.Device() == Runtime::Device::Host(), "LVR topology preparation requires host metrics");
        if (result._metrics.IsCartesian())
        {
            // The FV work partition certifies this direct face stencil. Keep
            // the native split-face incidence and its multiplicity intact.
            const auto read = result._metrics.AcquireRead();
            read.VisitTyped([&](const auto &metric)
                            {
                if constexpr (!std::is_same_v<std::decay_t<decltype(metric)>, FiniteVolumeHostView>)
                {
                    const Detail::CartesianLimitedVRStencilView stencil{metric.activeFaces.active, metric.activeFaces.faces};
                    OMP::ForSetupRows(0, result._metrics.NumCell(), [&](index cell)
                    {
                        for (index slot = 0; slot < stencil.FaceCount(cell); ++slot)
                        {
                            const index other = stencil.Neighbor(cell, slot);
                            DNDS_check_throw_info(other == UnInitIndex || (other >= 0 && other < result._metrics.NumCellProc()),
                                                  "LVR requires complete face-neighbor ghosts");
                        }
                    });
                    const auto &core = result._partition.Core();
                    OMP::ForSetupRows(0, index(core.size()), [&](index row)
                    {
                        const index cell = core[size_t(row)];
                        for (index slot = 0; slot < stencil.FaceCount(cell); ++slot)
                            DNDS_check_throw_info(stencil.Neighbor(cell, slot) == UnInitIndex ||
                                stencil.Neighbor(cell, slot) < result._metrics.NumCell(), "LVR core depends on ghost input");
                    });
                } });
            result._neighbors = Runtime::Array<index>(Runtime::RowLayout::Dense(0, 1));
            result._boundary = Runtime::Array<uint8_t>(Runtime::RowLayout::Dense(0, 1));
            return result;
        }
        auto read = result._metrics._data->Unstructured().mesh->AcquireRead(Geom::MeshReadRequirements::CellFlux());
        const auto mesh = read.HostView();
        const auto offsets = result._metrics.CellFaceOffsets().Read();
        const auto o = offsets.View<Runtime::FixedRows<1>>();
        const index count = o(result._metrics.NumCell(), 0);
        result._neighbors = result._metrics.PackedFaceNeighbors(count);
        result._boundary = Runtime::Array<std::uint8_t>(Runtime::RowLayout::Dense(result._metrics.NumCell(), 1));
        result._boundary.SetName("CFV/limitedVR/boundaryMask", DNDS_ALLOCATION_SITE());
        const auto neighborRead = result._neighbors.Read();
        auto boundary = result._boundary.Write();
        const auto n = neighborRead.View<Runtime::FixedRows<1>>();
        const auto b = boundary.View<Runtime::FixedRows<1>>();
        std::vector<uint8_t> valid(size_t(result._metrics.NumCell()), 1);
        OMP::ForRows(0, result._metrics.NumCell(), [&](index iCell)
                     {
            index position = o(iCell, 0);
            b(iCell, 0) = 0;
            for (; position < o(iCell+1,0); ++position)
            {
                const auto other = n(position,0);
                valid[iCell] &= other == UnInitIndex || (other >= 0 && other < result._metrics.NumCellProc());
                b(iCell, 0) |= other == UnInitIndex;
            } });
        OMP::ForSetupRows(0, result._metrics.NumCell(), [&](index iCell)
                          { DNDS_check_throw_info(valid[iCell], "LVR requires complete face-neighbor ghosts"); });
        const auto &core = result._partition.Core();
        OMP::ForSetupRows(0, index(core.size()), [&](index iRow)
                          {
            const index iCell = core[iRow];
            for (index entry = o(iCell, 0); entry < o(iCell + 1, 0); ++entry)
                DNDS_check_throw_info(n(entry, 0) == UnInitIndex || n(entry, 0) < result._metrics.NumCell(), "LVR core depends on ghost input"); });
        return result;
    }
}
