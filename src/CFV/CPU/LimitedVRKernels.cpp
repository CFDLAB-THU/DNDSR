#include "CFV/Detail/LimitedVRKernels.hpp"
#include "CFV/Math/LimitedVRStencil.hpp"
#include "DNDS/Core/OMP.hpp"

namespace DNDS::CFV::Detail
{
    template <class Stencil>
    void BuildLimitedVRSeeds(Stencil stencil, LocalRowSelection selection, LVRField scalars, LVRField gates,
                             LVRInput previous, LVROutput output, LimitedVRKernelParameters settings)
    {
        Runtime::ValidateViewDevices(Runtime::Device::Host(), stencil, selection, scalars, gates, previous, output);
        OMP::ForRows(0, selection.RowCount(), [&](index iWork) noexcept
                     { Math::BuildLimitedVRSeedCell(stencil, scalars, gates, previous, output, settings, selection.RowAt(iWork)); });
    }
    template <class Stencil>
    void LimitedVRMaximum(Stencil stencil, LocalRowSelection selection, LVRField input, LVROutput output,
                          std::array<bool, 4> active, bool excludeBoundary, bool saturatedOnly, std::array<real, 4> caps, LVRInput base, unsigned mergeMask)
    {
        Runtime::ValidateViewDevices(Runtime::Device::Host(), stencil, selection, input, output, base);
        OMP::ForRows(0, selection.RowCount(), [&](index iWork) noexcept
                     { Math::LimitedVRMaximumCell(stencil, input, output, selection.RowAt(iWork), active, excludeBoundary, saturatedOnly, caps, base, mergeMask); });
    }
    template <class Stencil>
    void PublishLimitedVRMaximum(Stencil stencil, LocalRowSelection selection,
                                 LVRField input, std::array<bool, 4> active,
                                 bool excludeBoundary, bool saturatedOnly, std::array<real, 4> caps,
                                 LVRInput base, unsigned mergeMask, LVRHistory history,
                                 LVRPenalty penalty, LimitedVRTemporalUpdate update)
    {
        Runtime::ValidateViewDevices(Runtime::Device::Host(), stencil, selection, input, base, history, penalty);
        OMP::ForRows(0, selection.RowCount(), [&](index iWork) noexcept
                     {
                         const index cell = selection.RowAt(iWork);
                         if (!stencil.IsActive(cell))
                             return;
                         penalty(cell, 0) = Math::PublishLimitedVRMaximumCell(stencil, input, history, cell, active,
                             excludeBoundary, saturatedOnly, caps, base, mergeMask, update); });
    }
    template void BuildLimitedVRSeeds(LimitedVRStencilView, LocalRowSelection, LVRField, LVRField, LVRInput, LVROutput, LimitedVRKernelParameters);
    template void BuildLimitedVRSeeds(CartesianLimitedVRStencilView, LocalRowSelection, LVRField, LVRField, LVRInput, LVROutput, LimitedVRKernelParameters);
    template void LimitedVRMaximum(LimitedVRStencilView, LocalRowSelection, LVRField, LVROutput, std::array<bool, 4>, bool, bool, std::array<real, 4>, LVRInput, unsigned);
    template void LimitedVRMaximum(CartesianLimitedVRStencilView, LocalRowSelection, LVRField, LVROutput, std::array<bool, 4>, bool, bool, std::array<real, 4>, LVRInput, unsigned);
    template void PublishLimitedVRMaximum(LimitedVRStencilView, LocalRowSelection, LVRField, std::array<bool, 4>, bool, bool, std::array<real, 4>, LVRInput, unsigned, LVRHistory, LVRPenalty, LimitedVRTemporalUpdate);
    template void PublishLimitedVRMaximum(CartesianLimitedVRStencilView, LocalRowSelection, LVRField, std::array<bool, 4>, bool, bool, std::array<real, 4>, LVRInput, unsigned, LVRHistory, LVRPenalty, LimitedVRTemporalUpdate);
}
