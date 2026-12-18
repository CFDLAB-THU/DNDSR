#include "CFV/Detail/GradientKernels.hpp"
#include "CFV/Math/GradientEvaluation.hpp"
#include "CFV/Math/GradientLimiting.hpp"
#include "CFV/Math/GradientBarth.hpp"
#include "DNDS/Core/OMP.hpp"

namespace DNDS::CFV::Detail
{
    void EvaluateGradient(GradientKernelView plan, LocalRowSelection selection, GradientVectorRanges vectors,
                          GradientField mean, GradientInput boundary, GradientOutput output)
    {
        Runtime::ValidateViewDevices(Runtime::Device::Host(), plan, selection, mean, boundary, output);
        OMP::ForRows(0, selection.RowCount(), [&](index iWork) noexcept
                     { Math::EvaluateGradientCell(plan, vectors, mean, boundary, output, selection.RowAt(iWork), mean.owned.Width()); });
    }
    void EvaluateGradientBarth(GradientKernelView plan, GradientBarthGeometry geometry, LocalRowSelection selection,
                               GradientVectorRanges vectors, GradientField mean, GradientInput boundary,
                               GradientOutput raw, GradientOutput limited)
    {
        Runtime::ValidateViewDevices(Runtime::Device::Host(), plan, geometry, selection, mean, boundary, raw, limited);
        const auto apply = [&](auto components, auto dimension)
        {
            OMP::ForRows(0, selection.RowCount(), [&](index row) noexcept
                         { Math::EvaluateGradientBarthCell<decltype(components)::value, decltype(dimension)::value>(
                               plan, geometry, vectors, mean, boundary, raw, limited, selection.RowAt(row)); });
        };
        const auto dimension = [&](auto components)
        {
            if (plan.dimension == 3)
                apply(components, std::integral_constant<int, 3>{});
            else
                apply(components, std::integral_constant<int, 2>{});
        };
        switch (mean.owned.Width())
        {
        case 4:
            dimension(std::integral_constant<int, 4>{});
            break;
        case 5:
            dimension(std::integral_constant<int, 5>{});
            break;
        case 6:
            dimension(std::integral_constant<int, 6>{});
            break;
        default:
            DNDS_check_throw_info(false, "unsupported fused gradient width");
        }
    }
    void ConvertGradient(GradientCellGeometry cells, GradientInput input, GradientOutput output,
                         index firstCell, int dimension, index modes, bool toCoefficients, index firstComponent, index componentCount)
    {
        Runtime::ValidateViewDevices(Runtime::Device::Host(), cells, input, output);
        OMP::ForRows(0, output.RowCount(), [&](index iRow) noexcept
                     { Math::ConvertGradientRow(cells, input, output, iRow, firstCell, dimension, modes, toCoefficients, firstComponent, componentCount); });
    }
    void LimitGradient(GradientLimiterView plan, LocalRowSelection selection, GradientVectorRanges vectors,
                       GradientLimiterValues values, GradientOutput output, GradientOutput scratch)
    {
        Runtime::ValidateViewDevices(Runtime::Device::Host(), plan, selection, values, output, scratch);
        DNDS_check_throw_info(scratch.RowCount() > 0 && scratch.Width() >= 6 * output.Width() &&
                                  scratch.kind == Runtime::RowLayoutKind::Table,
                              "CPU gradient limiter scratch is incomplete");
        // A logical scratch slot belongs to one independent loop chunk. No
        // dependency on worker thread IDs or mutable OpenMP team size exists.
        const index slots = std::min(scratch.RowCount(), selection.RowCount());
        OMP::ForRows(0, slots, [&](index slot) noexcept
                     {
            const auto row = scratch[slot];
            for (index iWork = slot; iWork < selection.RowCount(); iWork += slots)
                Math::LimitGradientCell(plan, vectors, values, output, selection.RowAt(iWork), {row.data(), row.size()}); });
    }
}
