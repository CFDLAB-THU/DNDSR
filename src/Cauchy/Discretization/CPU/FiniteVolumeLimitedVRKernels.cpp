#include "Cauchy/Discretization/CPU/FiniteVolumeLimitedVRKernels.hpp"
#include "DNDS/Core/OMP.hpp"
namespace DNDS::Cauchy::CPU
{
    template <class Cells>
    void PrepareLVRScalars(Cells cells, RHSScalarView means, RHSOutputView scalars,
                           const PerfectGas &gas, index flowFirst, index firstCell)
    {
        cells.ValidateDevice(Runtime::Device::Host());
        DNDS_check_throw_info(firstCell >= 0 && firstCell <= cells.NumCellProc() &&
                                  means.RowCount() <= cells.NumCellProc() - firstCell &&
                                  scalars.RowCount() == means.RowCount() && scalars.Width() == 2 &&
                                  flowFirst >= 0 && flowFirst + 5 <= means.Width(),
                              "LVR scalar activity or field shape differs");
        OMP::ForRows(0, means.RowCount(), [&](index cell)
                     {
            if (!cells.IsActive(firstCell + cell))
            {
                scalars(cell, 0) = scalars(cell, 1) = 0;
                return;
            }
            FlowState flow{};
            for (int component = 0; component < 5; ++component)
                flow[component] = means(cell, flowFirst + component);
            scalars(cell, 0) = gas.Pressure(flow);
            scalars(cell, 1) = flow[0]; });
    }
    void PrepareLVRScalarsAndTarget(CFV::Detail::GradientCellGeometry cells, RHSScalarView means,
                                    RHSScalarView gradients, RHSOutputView scalars, RHSOutputView target,
                                    const PerfectGas &gas, int dimension, index modes, index flowFirst)
    {
        OMP::ForRows(0, means.RowCount(), [&](index cell)
                     {
            FlowState flow{};
            for (int component = 0; component < 5; ++component)
                flow[component] = means(cell, flowFirst + component);
            scalars(cell, 0) = gas.Pressure(flow);
            scalars(cell, 1) = flow[0];
            if (modes)
                CFV::Math::ConvertGradientRow(cells, gradients, target, cell, 0, dimension, modes, true); });
    }
    template <class Stencil>
    NumericalStatus BuildLVRFaceSensors(Stencil stencil, RHSFieldView means,
                                        RHSFieldView gradients, RHSFieldView raw, int dimension, index flowFirst,
                                        const PerfectGas &gas, const ThermalBounds &bounds,
                                        const CFV::LimitedVRKernelParameters &settings,
                                        RHSOutputView sensors, LocalRowSelection selection) noexcept
    {
        return OMP::ForRowsStatus(0, selection.RowCount(), [&](index row) -> NumericalStatus
                                  { return EvaluateLVRFaceSignals(stencil, means, gradients, raw, sensors, selection.RowAt(row),
                                                                  dimension, flowFirst, gas, bounds, settings); });
    }
    template <class Stencil>
    void GatherLVRBranches(Stencil stencil, RHSScalarView sensors, RHSOutputView branches,
                           Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::FixedRows<2>> base)
    {
        DNDS_assert(base.RowCount() == branches.RowCount());
        OMP::ForRows(0, branches.RowCount(), [&](index iCell)
                     {
            std::array<real, 4> values{};
            if (stencil.IsActive(iCell))
            {
                for (const index iFace : stencil.topology.CellFaces(iCell))
                {
                    const index iAux = stencil.routing(iFace, 0).auxiliaryFace;
                    for (int j = 0; j < branches.Width(); ++j)
                        values[j] = std::max(values[j], sensors(iAux, j));
                }
            }
            for (int j = 0; j < branches.Width(); ++j)
                branches(iCell, j) = values[j];
            for (int j = 0; j < 2; ++j)
                base(iCell, j) = values[j]; });
    }
    void MergeLVRBase(Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::FixedRows<2>> b,
                      RHSOutputView s, int column)
    {
        OMP::ForRows(0, s.RowCount(), [&](index iCell)
                     { s(iCell, column) = std::max(s(iCell, column), b(iCell, column)); });
    }
    template <class Cells>
    void MergeLVRBase(Cells cells, Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::FixedRows<2>> b,
                      RHSOutputView s, int column)
    {
        Runtime::ValidateViewDevices(Runtime::Device::Host(), cells, b, s);
        DNDS_check_throw_info(s.RowCount() == cells.NumCell() && b.RowCount() == s.RowCount() &&
                                  (column == 0 || column == 1) && s.Width() > column,
                              "LVR base activity or field shape differs");
        OMP::ForRows(0, s.RowCount(), [&](index cell)
                     {
            if (!cells.IsActive(cell))
            {
                s(cell, column) = 0;
                return;
            }
            s(cell, column) = std::max(s(cell, column), b(cell, column)); });
    }
    void PublishLVRPenalty(RHSScalarView g,
                           Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows> h,
                           Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> a, CFV::LimitedVRTemporalUpdate update)
    {
        OMP::ForRows(0, g.RowCount(), [&](index iCell)
                     { a(iCell, 0) = CFV::Math::PublishLimitedVRCell(g, h, iCell, update); });
    }
    template <class Cells>
    void PublishLVRPenalty(Cells cells, RHSScalarView g,
                           Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows> h,
                           Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> a, CFV::LimitedVRTemporalUpdate update)
    {
        Runtime::ValidateViewDevices(Runtime::Device::Host(), cells, g, h, a);
        DNDS_check_throw_info(g.RowCount() == cells.NumCell() && h.RowCount() == g.RowCount() &&
                                  a.RowCount() == g.RowCount() && g.Width() == h.Width() + 1,
                              "LVR penalty activity or field shape differs");
        OMP::ForRows(0, g.RowCount(), [&](index cell)
                     {
            if (!cells.IsActive(cell))
            {
                a(cell, 0) = 0;
                return;
            }
            a(cell, 0) = CFV::Math::PublishLimitedVRCell(g, h, cell, update); });
    }

    NumericalStatus BuildLVRFaceSensors(FiniteVolumeStencilView stencil, RHSFieldView means,
                                        RHSFieldView gradients, RHSFieldView raw, int dimension, index flowFirst,
                                        const PerfectGas &gas, const ThermalBounds &bounds,
                                        const CFV::LimitedVRKernelParameters &settings,
                                        RHSOutputView sensors, LocalRowSelection selection) noexcept
    {
        return BuildLVRFaceSensors<FiniteVolumeStencilView>(stencil, means, gradients, raw, dimension, flowFirst,
                                                            gas, bounds, settings, sensors, selection);
    }
    void GatherLVRBranches(FiniteVolumeStencilView stencil, RHSScalarView sensors, RHSOutputView branches,
                           Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::FixedRows<2>> base)
    {
        GatherLVRBranches<FiniteVolumeStencilView>(stencil, sensors, branches, base);
    }
#define DNDS_LVR_STENCIL_INSTANTIATE(T)                                                                                                                                                                                                  \
    template NumericalStatus BuildLVRFaceSensors(T, RHSFieldView, RHSFieldView, RHSFieldView, int, index, const PerfectGas &, const ThermalBounds &, const CFV::LimitedVRKernelParameters &, RHSOutputView, LocalRowSelection) noexcept; \
    template void GatherLVRBranches(T, RHSScalarView, RHSOutputView, Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::FixedRows<2>>);
    DNDS_LVR_STENCIL_INSTANTIATE(FiniteVolumeStencilView)
    DNDS_LVR_STENCIL_INSTANTIATE(CartesianFiniteVolumeStencilView<2>)
    DNDS_LVR_STENCIL_INSTANTIATE(CartesianFiniteVolumeStencilView<3>)
#undef DNDS_LVR_STENCIL_INSTANTIATE
#define DNDS_LVR_CELLS_INSTANTIATE(T)                                                                                                      \
    template void PrepareLVRScalars(T, RHSScalarView, RHSOutputView, const PerfectGas &, index, index);                                    \
    template void MergeLVRBase(T, Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::FixedRows<2>>, RHSOutputView, int); \
    template void PublishLVRPenalty(T, RHSScalarView, Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>, Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>, CFV::LimitedVRTemporalUpdate);
    DNDS_LVR_CELLS_INSTANTIATE(CFV::StoredFiniteVolumeCellView)
    DNDS_LVR_CELLS_INSTANTIATE(CFV::CartesianFiniteVolumeCellView<2>)
    DNDS_LVR_CELLS_INSTANTIATE(CFV::CartesianFiniteVolumeCellView<3>)
#undef DNDS_LVR_CELLS_INSTANTIATE
}
