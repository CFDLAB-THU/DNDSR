#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "Cauchy/Implicit/CUDA/NonlinearKernels_Detail.hpp"
#include <limits>

namespace DNDS::Cauchy::CUDA
{
    namespace R = Runtime;
    namespace D = NonlinearDetail;
    namespace
    {
        __global__ void ReduceSummary(NonlinearSummaryInput input, NonlinearSummaryOutput output)
        {
            NonlinearSummary value;
            for (index i = threadIdx.x; i < input.RowCount(); i += blockDim.x)
                value = D::Merge{}(value, input(i, 0));
            D::PublishBlock(value, output);
        }
        template <PhysicalAccumulationKind Accumulation, int Width, class Cells>
        __global__ void Defect(Cells cells, LinearReadRows mean, LinearReadRows residual, LinearReadRows constant,
                               LinearWriteRows output, NonlinearSelection selection, real inverseDt, real rhsScale, int order, bool measure, NonlinearSummaryOutput scratch)
        {
            NonlinearSummary local;
            const index n = Width ? Width : mean.Width();
            for (index iCell = index(blockIdx.x) * blockDim.x + threadIdx.x; iCell < mean.RowCount(); iCell += index(gridDim.x) * blockDim.x)
            {
                if (!cells.IsActive(iCell))
                {
                    for (index j = 0; j < n; ++j)
                        output(iCell, j) = 0;
                    continue;
                }
                const real volume = cells.GetCellVol(iCell);
                if (measure)
                {
                    local.norms[n] += volume;
                    if constexpr (Accumulation == PhysicalAccumulationKind::ConstantDensityVelocityPressure)
                    {
                        const real continuity = residual(iCell, 3);
                        local.norms[n + 1] += continuity * continuity / volume;
                    }
                }
                for (index j = 0; j < n; ++j)
                {
                    if (selection.wall.Prescribed(iCell, j))
                    {
                        output(iCell, j) = 0;
                        continue;
                    }
                    const real value = Accumulation == PhysicalAccumulationKind::ConstantDensityVelocityPressure && j == 3
                                           ? rhsScale * residual(iCell, j) + volume * constant(iCell, j)
                                           : rhsScale * residual(iCell, j) + volume * (constant(iCell, j) - inverseDt * mean(iCell, j));
                    if ((!std::isfinite(value) || !(volume > 0)) && local.status)
                        local.status = NumericalStatus{NumericalError::InvalidState, 1, iCell};
                    output(iCell, j) = selection.active[j] ? value : 0;
                    if (measure)
                        local.norms[j] += order == 1 ? std::abs(value) : value * value / volume;
                }
            }
            D::PublishBlock(local, scratch);
        }
        template <class Cells>
        __global__ void GaugeSum(Cells cells, LinearReadRows candidate, NonlinearSummaryOutput scratch)
        {
            NonlinearSummary local;
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < candidate.RowCount(); i += index(gridDim.x) * blockDim.x)
            {
                if (!cells.IsActive(i))
                    continue;
                const real volume = cells.GetCellVol(i);
                local.norms[0] += volume * candidate(i, 3);
                local.norms[1] += volume;
            }
            D::PublishBlock(local, scratch);
        }
        template <class Cells>
        __global__ void GaugeShift(Cells cells, LinearWriteRows target, real offset, LinearReadRows integral)
        {
            if (integral.data)
                offset = integral(0, 1) > 0 ? offset - integral(0, 0) / integral(0, 1) : std::numeric_limits<real>::quiet_NaN();
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < target.RowCount(); i += index(gridDim.x) * blockDim.x)
                if (cells.IsActive(i))
                    target(i, 3) += offset;
        }
        template <class Cells>
        __global__ void MeanScale(Cells cells, LinearReadRows mean, NonlinearSummaryOutput scratch)
        {
            NonlinearSummary local;
            const index n = mean.Width();
            for (index iCell = index(blockIdx.x) * blockDim.x + threadIdx.x; iCell < mean.RowCount(); iCell += index(gridDim.x) * blockDim.x)
            {
                if (!cells.IsActive(iCell))
                    continue;
                const real volume = cells.GetCellVol(iCell);
                local.norms[n] += volume;
                for (index j = 0; j < n; ++j)
                {
                    const real value = volume * std::abs(mean(iCell, j));
                    if ((!std::isfinite(value) || !(volume > 0)) && local.status)
                        local.status = NumericalStatus{NumericalError::InvalidState, 1, iCell};
                    local.norms[j] += value;
                }
            }
            D::PublishBlock(local, scratch);
        }
        template <class Cells>
        __global__ void Rate(Cells cells, LinearReadRows input, LinearWriteRows output, bool multiply)
        {
            for (index iCell = index(blockIdx.x) * blockDim.x + threadIdx.x; iCell < input.RowCount(); iCell += index(gridDim.x) * blockDim.x)
            {
                if (!cells.IsActive(iCell))
                {
                    for (index j = 0; j < input.Width(); ++j)
                        output(iCell, j) = 0;
                    continue;
                }
                const real factor = multiply ? cells.GetCellVol(iCell) : 1 / cells.GetCellVol(iCell);
                for (index j = 0; j < input.Width(); ++j)
                    output(iCell, j) = factor * input(iCell, j);
            }
        }
        template <bool MeasureContinuity, class Cells>
        __global__ void RateNorm(Cells cells, LinearReadRows rate, LinearReadRows reference, LinearReadRows spatial, int order, NonlinearSummaryOutput scratch, WallConstraintView wall)
        {
            NonlinearSummary local;
            for (index iCell = index(blockIdx.x) * blockDim.x + threadIdx.x; iCell < rate.RowCount(); iCell += index(gridDim.x) * blockDim.x)
            {
                if (!cells.IsActive(iCell))
                    continue;
                const real volume = cells.GetCellVol(iCell);
                local.norms[rate.Width()] += volume;
                if constexpr (MeasureContinuity)
                {
                    const real continuity = spatial(iCell, 3);
                    local.norms[rate.Width() + 1] += volume * continuity * continuity;
                }
                for (index j = 0; j < rate.Width(); ++j)
                {
                    if (wall.Prescribed(iCell, j))
                        continue;
                    const real value = rate(iCell, j) - (reference.RowCount() ? reference(iCell, j) : 0);
                    if ((!std::isfinite(value) || !(volume > 0)) && local.status)
                        local.status = {NumericalError::InvalidState, 1, iCell};
                    local.norms[j] += order == 1 ? volume * std::abs(value) : volume * value * value;
                }
            }
            D::PublishBlock(local, scratch);
        }
        template <StageAssembly Op, PhysicalAccumulationKind Accumulation, int Width, class Cells>
        __global__ void Equation(Cells cells, LinearReadRows mean, LinearReadRows residual,
                                 LinearWriteRows output, LinearWriteRows rate, real inverseDt, real rhsScale)
        {
            for (index iCell = index(blockIdx.x) * blockDim.x + threadIdx.x; iCell < mean.RowCount(); iCell += index(gridDim.x) * blockDim.x)
            {
                const index components = Width ? Width : mean.Width();
                if (!cells.IsActive(iCell))
                {
                    for (index j = 0; j < components; ++j)
                    {
                        output(iCell, j) = 0;
                        if constexpr (Op == StageAssembly::EquationAndRate)
                            rate(iCell, j) = 0;
                    }
                    continue;
                }
                const real volume = cells.GetCellVol(iCell);
                for (index j = 0; j < components; ++j)
                {
                    output(iCell, j) = Accumulation == PhysicalAccumulationKind::ConstantDensityVelocityPressure && j == 3 ? -rhsScale * residual(iCell, j) / volume : inverseDt * mean(iCell, j) - rhsScale * residual(iCell, j) / volume;
                    if constexpr (Op == StageAssembly::EquationAndRate)
                        rate(iCell, j) = residual(iCell, j) / volume;
                }
            }
        }
    }
    index NonlinearScratchRows(index rows)
    {
        DNDS_check_throw_info(rows >= 0, "negative nonlinear reduction row count");
        return std::max<index>(1, std::min<index>(256, rows / D::Threads + (rows % D::Threads != 0)));
    }
    void D::Finish(R::ExecutionContext context, NonlinearSummaryOutput scratch, NonlinearSummaryOutput result)
    {
        CheckLaunch();
        ReduceSummary<<<1, Threads, 0, ::DNDS::Runtime::CUDAStream(context)>>>(scratch.ConstView(), result);
        CheckLaunch();
    }
    template <class Cells>
    void AssembleDefect(R::ExecutionContext context, Cells cells, LinearReadRows mean, LinearReadRows residual,
                        LinearReadRows constant, LinearWriteRows output, NonlinearSelection selection, real inverseDt, real rhsScale,
                        int normOrder, bool measureNorm, NonlinearSummaryOutput scratch, NonlinearSummaryOutput result, PhysicalAccumulationKind accumulation)
    {
        D::CheckInput(context, mean);
        D::CheckCells(context, cells, mean.RowCount());
        D::CheckRows(context, residual, mean.RowCount(), mean.Width());
        D::CheckRows(context, constant, mean.RowCount(), mean.Width());
        D::CheckRows(context, output, mean.RowCount(), mean.Width());
        D::CheckSummary(context, mean.RowCount(), scratch, result);
        DNDS_check_throw_info(std::isfinite(inverseDt) && inverseDt >= 0 && std::isfinite(rhsScale) && rhsScale >= 0 && (normOrder == 1 || normOrder == 2) &&
                                  (accumulation == PhysicalAccumulationKind::Identity || (mean.Width() >= 4 && mean.Width() <= 6)) &&
                                  (!output.data || (output.data != mean.data && output.data != residual.data && output.data != constant.data && !CellKernelDetail::Aliases(cells, output.data))),
                              "invalid CUDA defect coefficients or alias");
        R::CheckKernelArgumentBudget<Cells, LinearReadRows, LinearReadRows, LinearReadRows, LinearWriteRows,
                                     NonlinearSelection, real, real, int, bool, NonlinearSummaryOutput>();
        const auto launch = [&](auto tag, auto width)
        {
            Defect<decltype(tag)::value, decltype(width)::value><<<unsigned(scratch.RowCount()), D::Threads, 0, R::CUDAStream(context)>>>(
                cells, mean, residual, constant, output, selection, inverseDt, rhsScale, normOrder, measureNorm, scratch);
        };
        DispatchStageShape(accumulation, mean.Width(), launch);
        D::Finish(context, scratch, result);
    }
    template <class Cells>
    void PressureGaugeSum(R::ExecutionContext context, Cells cells, LinearReadRows candidate,
                          NonlinearSummaryOutput scratch, NonlinearSummaryOutput result)
    {
        D::CheckInput(context, candidate);
        DNDS_check_throw_info(candidate.Width() >= 4 && candidate.Width() <= 6, "CUDA pressure gauge needs an ACM row");
        D::CheckCells(context, cells, candidate.RowCount());
        D::CheckSummary(context, candidate.RowCount(), scratch, result);
        R::CheckKernelArgumentBudget<Cells, LinearReadRows, NonlinearSummaryOutput>();
        GaugeSum<<<unsigned(scratch.RowCount()), D::Threads, 0, R::CUDAStream(context)>>>(cells, candidate, scratch);
        D::Finish(context, scratch, result);
    }
    template <class Cells>
    void ShiftPressure(R::ExecutionContext context, Cells cells, LinearWriteRows target, real offset, LinearReadRows integral)
    {
        D::CheckCells(context, cells, target.RowCount());
        D::CheckInput(context, target.ConstView());
        DNDS_check_throw_info(target.Width() >= 4 && target.Width() <= 6, "CUDA pressure gauge needs an ACM row");
        DNDS_check_throw_info(std::isfinite(offset) && !CellKernelDetail::Aliases(cells, target.data), "invalid pressure offset or aliased activity");
        if (integral.data)
            D::CheckRows(context, integral, 1, 2);
        if (!target.RowCount())
            return;
        R::CheckKernelArgumentBudget<Cells, LinearWriteRows, real, LinearReadRows>();
        GaugeShift<<<unsigned(NonlinearScratchRows(target.RowCount())), D::Threads, 0, R::CUDAStream(context)>>>(cells, target, offset, integral);
        D::CheckLaunch();
    }
    template <class Cells>
    void MeasureMeanState(R::ExecutionContext context, Cells cells, LinearReadRows mean,
                          NonlinearSummaryOutput scratch, NonlinearSummaryOutput result)
    {
        D::CheckInput(context, mean);
        D::CheckCells(context, cells, mean.RowCount());
        D::CheckSummary(context, mean.RowCount(), scratch, result);
        R::CheckKernelArgumentBudget<Cells, LinearReadRows, NonlinearSummaryOutput>();
        MeanScale<<<unsigned(scratch.RowCount()), D::Threads, 0, ::DNDS::Runtime::CUDAStream(context)>>>(cells, mean, scratch);
        D::Finish(context, scratch, result);
    }
    template <class Cells>
    void ScaleRateByVolume(R::ExecutionContext context, Cells cells, LinearReadRows input, LinearWriteRows output, bool multiply)
    {
        D::CheckInput(context, input);
        D::CheckCells(context, cells, input.RowCount());
        D::CheckRows(context, output, input.RowCount(), input.Width());
        DNDS_check_throw_info(!output.data || (output.data != input.data && !CellKernelDetail::Aliases(cells, output.data)), "CUDA rate output aliases input");
        R::CheckKernelArgumentBudget<Cells, LinearReadRows, LinearWriteRows, bool>();
        if (!input.RowCount())
            return;
        Rate<<<unsigned(NonlinearScratchRows(input.RowCount())), D::Threads, 0, ::DNDS::Runtime::CUDAStream(context)>>>(cells, input, output, multiply);
        D::CheckLaunch();
    }
    template <class Cells>
    void MeasureRateNorm(R::ExecutionContext context, Cells cells, LinearReadRows rate,
                         LinearReadRows reference, int normOrder, NonlinearSummaryOutput scratch, NonlinearSummaryOutput result, LinearReadRows rawACMRate, WallConstraintView wall)
    {
        D::CheckInput(context, rate);
        D::CheckCells(context, cells, rate.RowCount());
        D::CheckSummary(context, rate.RowCount(), scratch, result);
        if (reference.RowCount())
            D::CheckRows(context, reference, rate.RowCount(), rate.Width());
        DNDS_check_throw_info(normOrder == 1 || normOrder == 2, "invalid CUDA rate norm order");
        R::CheckKernelArgumentBudget<Cells, LinearReadRows, LinearReadRows, LinearReadRows, int, NonlinearSummaryOutput, WallConstraintView>();
        const auto stream = R::CUDAStream(context);
        if (rawACMRate.RowCount())
        {
            DNDS_check_throw_info(rate.Width() >= 4 && rate.Width() <= 6, "CUDA continuity observation needs an ACM row");
            D::CheckRows(context, rawACMRate, rate.RowCount(), rate.Width());
            RateNorm<true><<<unsigned(scratch.RowCount()), D::Threads, 0, stream>>>(cells, rate, reference, rawACMRate, normOrder, scratch, wall);
        }
        else
            RateNorm<false><<<unsigned(scratch.RowCount()), D::Threads, 0, stream>>>(cells, rate, reference, {}, normOrder, scratch, wall);
        D::Finish(context, scratch, result);
    }
    template <class Cells>
    void AssembleEquation(R::ExecutionContext context, Cells cells, LinearReadRows mean, LinearReadRows residual,
                          LinearWriteRows output, LinearWriteRows rate, real inverseDt, real rhsScale, PhysicalAccumulationKind accumulation)
    {
        D::CheckInput(context, mean);
        D::CheckCells(context, cells, mean.RowCount());
        D::CheckRows(context, residual, mean.RowCount(), mean.Width());
        D::CheckRows(context, output, mean.RowCount(), mean.Width());
        if (rate.RowCount())
            D::CheckRows(context, rate, mean.RowCount(), mean.Width());
        DNDS_check_throw_info(std::isfinite(inverseDt) && inverseDt >= 0 && std::isfinite(rhsScale) && rhsScale >= 0, "invalid CUDA stage equation coefficients");
        for (const auto target : {output, rate})
            DNDS_check_throw_info(!target.data || (target.data != mean.data && target.data != residual.data && !CellKernelDetail::Aliases(cells, target.data)),
                                  "CUDA stage equation output aliases input");
        DNDS_check_throw_info(!rate.data || output.data != rate.data, "CUDA stage equation outputs alias");
        R::CheckKernelArgumentBudget<Cells, LinearReadRows, LinearReadRows, LinearWriteRows, LinearWriteRows, real, real>();
        if (!mean.RowCount())
            return;
        DispatchStageShape(accumulation, mean.Width(), [&](auto kind, auto width)
                           {
            const auto launch = [&](auto operation)
            {
                Equation<decltype(operation)::value, decltype(kind)::value, decltype(width)::value>
                    <<<unsigned(NonlinearScratchRows(mean.RowCount())), D::Threads, 0, R::CUDAStream(context)>>>(
                        cells, mean, residual, output, rate, inverseDt, rhsScale);
            };
            if (rate.RowCount())
                launch(std::integral_constant<StageAssembly, StageAssembly::EquationAndRate>{});
            else
                launch(std::integral_constant<StageAssembly, StageAssembly::Equation>{}); });
        D::CheckLaunch();
    }
    void AssembleDefect(R::ExecutionContext context, NonlinearCells cells, LinearReadRows mean, LinearReadRows residual,
                        LinearReadRows constant, LinearWriteRows output, NonlinearSelection selection, real inverseDt, real rhsScale,
                        int normOrder, bool measureNorm, NonlinearSummaryOutput scratch, NonlinearSummaryOutput result, PhysicalAccumulationKind accumulation)
    {
        AssembleDefect(context, CFV::StoredFiniteVolumeCellView{cells, cells.RowCount()}, mean, residual, constant, output, selection, inverseDt, rhsScale, normOrder, measureNorm, scratch, result, accumulation);
    }
    void PressureGaugeSum(R::ExecutionContext context, NonlinearCells cells, LinearReadRows candidate,
                          NonlinearSummaryOutput scratch, NonlinearSummaryOutput result)
    {
        PressureGaugeSum(context, CFV::StoredFiniteVolumeCellView{cells, cells.RowCount()}, candidate, scratch, result);
    }
    void ShiftPressure(R::ExecutionContext context, LinearWriteRows target, real offset, LinearReadRows integral)
    {
        ShiftPressure(context, CellKernelDetail::SelectedRows{{}, target.RowCount()}, target, offset, integral);
    }
    void ScaleRateByVolume(R::ExecutionContext context, NonlinearCells cells, LinearReadRows input, LinearWriteRows output, bool multiply)
    {
        ScaleRateByVolume(context, CFV::StoredFiniteVolumeCellView{cells, cells.RowCount()}, input, output, multiply);
    }
    void AssembleEquation(R::ExecutionContext context, NonlinearCells cells, LinearReadRows mean, LinearReadRows residual,
                          LinearWriteRows output, LinearWriteRows rate, real inverseDt, real rhsScale, PhysicalAccumulationKind accumulation)
    {
        AssembleEquation(context, CFV::StoredFiniteVolumeCellView{cells, cells.RowCount()}, mean, residual, output, rate, inverseDt, rhsScale, accumulation);
    }
    void MeasureMeanState(R::ExecutionContext context, NonlinearCells cells, LinearReadRows mean,
                          NonlinearSummaryOutput scratch, NonlinearSummaryOutput result)
    {
        MeasureMeanState(context, CFV::StoredFiniteVolumeCellView{cells, cells.RowCount()}, mean, scratch, result);
    }
    void MeasureRateNorm(R::ExecutionContext context, NonlinearCells cells, LinearReadRows rate,
                         LinearReadRows reference, int normOrder, NonlinearSummaryOutput scratch, NonlinearSummaryOutput result, LinearReadRows rawACMRate, WallConstraintView wall)
    {
        MeasureRateNorm(context, CFV::StoredFiniteVolumeCellView{cells, cells.RowCount()}, rate, reference, normOrder, scratch, result, rawACMRate, wall);
    }
    template void AssembleDefect(R::ExecutionContext context, CFV::StoredFiniteVolumeCellView cells, LinearReadRows mean, LinearReadRows residual,
                                 LinearReadRows constant, LinearWriteRows output, NonlinearSelection selection, real inverseDt, real rhsScale,
                                 int normOrder, bool measureNorm, NonlinearSummaryOutput scratch, NonlinearSummaryOutput result, PhysicalAccumulationKind accumulation);
    template void AssembleDefect(R::ExecutionContext context, CFV::CartesianFiniteVolumeCellView<2> cells, LinearReadRows mean, LinearReadRows residual,
                                 LinearReadRows constant, LinearWriteRows output, NonlinearSelection selection, real inverseDt, real rhsScale,
                                 int normOrder, bool measureNorm, NonlinearSummaryOutput scratch, NonlinearSummaryOutput result, PhysicalAccumulationKind accumulation);
    template void AssembleDefect(R::ExecutionContext context, CFV::CartesianFiniteVolumeCellView<3> cells, LinearReadRows mean, LinearReadRows residual,
                                 LinearReadRows constant, LinearWriteRows output, NonlinearSelection selection, real inverseDt, real rhsScale,
                                 int normOrder, bool measureNorm, NonlinearSummaryOutput scratch, NonlinearSummaryOutput result, PhysicalAccumulationKind accumulation);
    template void PressureGaugeSum(R::ExecutionContext context, CFV::StoredFiniteVolumeCellView cells, LinearReadRows candidate,
                                   NonlinearSummaryOutput scratch, NonlinearSummaryOutput result);
    template void PressureGaugeSum(R::ExecutionContext context, CFV::CartesianFiniteVolumeCellView<2> cells, LinearReadRows candidate,
                                   NonlinearSummaryOutput scratch, NonlinearSummaryOutput result);
    template void PressureGaugeSum(R::ExecutionContext context, CFV::CartesianFiniteVolumeCellView<3> cells, LinearReadRows candidate,
                                   NonlinearSummaryOutput scratch, NonlinearSummaryOutput result);
    template void ShiftPressure(R::ExecutionContext context, CFV::StoredFiniteVolumeCellView cells, LinearWriteRows target, real offset, LinearReadRows integral);
    template void ShiftPressure(R::ExecutionContext context, CFV::CartesianFiniteVolumeCellView<2> cells, LinearWriteRows target, real offset, LinearReadRows integral);
    template void ShiftPressure(R::ExecutionContext context, CFV::CartesianFiniteVolumeCellView<3> cells, LinearWriteRows target, real offset, LinearReadRows integral);
    template void ShiftPressure(R::ExecutionContext context, CellKernelDetail::SelectedRows cells, LinearWriteRows target, real offset, LinearReadRows integral);
    template void ScaleRateByVolume(R::ExecutionContext context, CFV::StoredFiniteVolumeCellView cells, LinearReadRows input, LinearWriteRows output, bool multiply);
    template void ScaleRateByVolume(R::ExecutionContext context, CFV::CartesianFiniteVolumeCellView<2> cells, LinearReadRows input, LinearWriteRows output, bool multiply);
    template void ScaleRateByVolume(R::ExecutionContext context, CFV::CartesianFiniteVolumeCellView<3> cells, LinearReadRows input, LinearWriteRows output, bool multiply);
    template void AssembleEquation(R::ExecutionContext context, CFV::StoredFiniteVolumeCellView cells, LinearReadRows mean, LinearReadRows residual,
                                   LinearWriteRows output, LinearWriteRows rate, real inverseDt, real rhsScale, PhysicalAccumulationKind accumulation);
    template void AssembleEquation(R::ExecutionContext context, CFV::CartesianFiniteVolumeCellView<2> cells, LinearReadRows mean, LinearReadRows residual,
                                   LinearWriteRows output, LinearWriteRows rate, real inverseDt, real rhsScale, PhysicalAccumulationKind accumulation);
    template void AssembleEquation(R::ExecutionContext context, CFV::CartesianFiniteVolumeCellView<3> cells, LinearReadRows mean, LinearReadRows residual,
                                   LinearWriteRows output, LinearWriteRows rate, real inverseDt, real rhsScale, PhysicalAccumulationKind accumulation);
    template void MeasureMeanState(R::ExecutionContext context, CFV::StoredFiniteVolumeCellView cells, LinearReadRows mean,
                                   NonlinearSummaryOutput scratch, NonlinearSummaryOutput result);
    template void MeasureMeanState(R::ExecutionContext context, CFV::CartesianFiniteVolumeCellView<2> cells, LinearReadRows mean,
                                   NonlinearSummaryOutput scratch, NonlinearSummaryOutput result);
    template void MeasureMeanState(R::ExecutionContext context, CFV::CartesianFiniteVolumeCellView<3> cells, LinearReadRows mean,
                                   NonlinearSummaryOutput scratch, NonlinearSummaryOutput result);
    template void MeasureRateNorm(R::ExecutionContext context, CFV::StoredFiniteVolumeCellView cells, LinearReadRows rate,
                                  LinearReadRows reference, int normOrder, NonlinearSummaryOutput scratch, NonlinearSummaryOutput result, LinearReadRows rawACMRate, WallConstraintView wall);
    template void MeasureRateNorm(R::ExecutionContext context, CFV::CartesianFiniteVolumeCellView<2> cells, LinearReadRows rate,
                                  LinearReadRows reference, int normOrder, NonlinearSummaryOutput scratch, NonlinearSummaryOutput result, LinearReadRows rawACMRate, WallConstraintView wall);
    template void MeasureRateNorm(R::ExecutionContext context, CFV::CartesianFiniteVolumeCellView<3> cells, LinearReadRows rate,
                                  LinearReadRows reference, int normOrder, NonlinearSummaryOutput scratch, NonlinearSummaryOutput result, LinearReadRows rawACMRate, WallConstraintView wall);
}
