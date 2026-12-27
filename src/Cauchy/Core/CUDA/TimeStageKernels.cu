#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "Cauchy/Discretization/CellKernelViews.hpp"
#include "Cauchy/Core/CUDA/TimeStageKernels.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <climits>

namespace DNDS::Cauchy::CUDA
{
    namespace R = Runtime;
    namespace
    {
        constexpr int Threads = 128;
        struct Merge
        {
            __device__ TimeStageSummary operator()(TimeStageSummary a, const TimeStageSummary &b) const
            {
                a.blend.alpha = std::min(a.blend.alpha, b.blend.alpha);
                a.blend.limited += b.blend.limited;
                for (int j = 0; j < 2; ++j)
                    a.blend.safe[j] &= b.blend.safe[j];
                if (!b.status && (a.status || b.status.row < a.status.row))
                    a.status = b.status;
                return a;
            }
        };
        __device__ void Publish(TimeStageSummary value, TimeStageSummaryOutput out)
        {
            using Reduce = cub::BlockReduce<TimeStageSummary, Threads, cub::BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY>;
            __shared__ typename Reduce::TempStorage scratch;
            const auto result = Reduce(scratch).Reduce(value, Merge{});
            if (!threadIdx.x)
                out(blockIdx.x, 0) = result;
        }
        __global__ void Finish(TimeStageSummaryOutput partial, TimeStageSummaryOutput result)
        {
            TimeStageSummary value;
            for (index iRow = threadIdx.x; iRow < partial.RowCount(); iRow += Threads)
                value = Merge{}(value, partial(iRow, 0));
            Publish(value, result);
        }
        template <class Cells>
        __global__ void Blend(Cells cells, TimeStageInput initial, TimeStageInput stage,
                              TimeStageInput high, TimeStageInput low, ThermalBounds bounds, ExplicitStageCoefficients c,
                              TimeStageSummaryOutput partial)
        {
            TimeStageSummary value;
            for (index iCell = index(blockIdx.x) * Threads + threadIdx.x; iCell < stage.RowCount(); iCell += index(gridDim.x) * Threads)
            {
                if (!cells.IsActive(iCell))
                    continue;
                const real volume = cells.GetCellVol(iCell);
                FlowState base, target;
                bool finite = true;
                for (int j = 0; j < 5; ++j)
                {
                    const real constant = c.historyWeight * initial(iCell, j) + c.stageWeight * stage(iCell, j);
                    base[j] = constant + c.stageWeight * c.dt * low(iCell, j) / volume;
                    target[j] = constant + c.stageWeight * c.dt * high(iCell, j) / volume;
                    finite &= std::isfinite(base[j]) && std::isfinite(target[j]);
                }
                if (!finite)
                {
                    if (value.status)
                        value.status = {NumericalError::InvalidState, 1, iCell};
                    continue;
                }
                value.blend.safe[0] &= ThermallyAdmissible(target, bounds);
                const bool lowSafe = ThermallyAdmissible(base, bounds);
                value.blend.safe[1] &= lowSafe;
                const real alpha = lowSafe ? AdmissibleFraction(base, target, bounds) : real(1);
                if (alpha < 1)
                {
                    ++value.blend.limited;
                    value.blend.alpha = std::min(value.blend.alpha, alpha);
                }
            }
            Publish(value, partial);
        }
        template <class Cells>
        __global__ void Flow(Cells cells, TimeStageInput initial, TimeStageInput rhs,
                             TimeStageInput low, TimeStageOutput stage, real alpha, ExplicitStageCoefficients c)
        {
            const index iCell = index(blockIdx.x) * Threads + threadIdx.x;
            if (iCell >= stage.RowCount())
                return;
            if (!cells.IsActive(iCell))
            {
                for (int j = 0; j < 5; ++j)
                    stage(iCell, j) = initial(iCell, j);
                return;
            }
            const real volume = cells.GetCellVol(iCell);
            for (int j = 0; j < 5; ++j)
            {
                const real residual = alpha == 1 ? rhs(iCell, j) : (1 - alpha) * low(iCell, j) + alpha * rhs(iCell, j);
                stage(iCell, j) = c.historyWeight * initial(iCell, j) + c.stageWeight * (stage(iCell, j) + c.dt * residual / volume);
            }
        }
        struct StepIncrement
        {
            const TimeStageInput &values;
            index row;
            real dtScale, volume;
            __device__ real operator[](index j) const { return dtScale * values(row, j) / volume; }
        };
        template <class Cells>
        __global__ void PhysicalStep(const __grid_constant__ Cells cells, const __grid_constant__ TimeStageInput mean, const __grid_constant__ TimeStageInput rhs,
                                     const __grid_constant__ ThermalView thermal, real dt, real relax, real scale, int power, TimeStageSummaryOutput partial)
        {
            TimeStageSummary result;
            for (index iCell = index(blockIdx.x) * Threads + threadIdx.x; iCell < mean.RowCount(); iCell += index(gridDim.x) * Threads)
            {
                if (!cells.IsActive(iCell))
                    continue;
                const ThermalAdmissibilityDetail::PointRow<TimeStageInput> row{mean, iCell};
                const StepIncrement delta{rhs, iCell, dt * scale, cells.GetCellVol(iCell)};
                int error = thermal.Admissible(row) ? 0 : 1;
                for (index j = 0; j < mean.Width() && !error; ++j)
                    if (!std::isfinite(delta[j]))
                        error = 2;
                real alpha = 1;
                if (!error)
                {
                    // Match CPU/Euler forecast: one thermal factor for dt,
                    // with no independent RANS scalar admissibility condition.
                    alpha = thermal.IncrementFraction(row, delta, relax, 1, power);
                    if (!(std::isfinite(alpha) && alpha >= 0 && alpha <= 1))
                        error = 3;
                }
                if (error)
                {
                    if (result.status)
                        result.status = {NumericalError::InvalidState, error, iCell};
                }
                else if (alpha < 1)
                {
                    ++result.blend.limited;
                    result.blend.alpha = std::min(result.blend.alpha, alpha);
                }
            }
            Publish(result, partial);
        }
        template <int N, class Cells>
        __global__ void Extended(Cells cells, TimeStageInput initial, TimeStageInput rhs,
                                 TimeStageOutput stage, RANSStateView rans, ExplicitStageCoefficients c, TimeStageSummaryOutput partial)
        {
            TimeStageSummary result;
            for (index iCell = index(blockIdx.x) * Threads + threadIdx.x; iCell < stage.RowCount(); iCell += index(gridDim.x) * Threads)
            {
                if (!cells.IsActive(iCell))
                {
                    for (int j = 0; j < N; ++j)
                        stage(iCell, j) = initial(iCell, j);
                    continue;
                }
                const real volume = cells.GetCellVol(iCell);
                // PP POLICY: flow keeps the conservative SSPRK increment.
                // Only the separate RANS block receives exponential repair.
                for (int j = 0; j < 5; ++j)
                    stage(iCell, j) = c.historyWeight * initial(iCell, j) + c.stageWeight * (stage(iCell, j) + c.dt * rhs(iCell, j) / volume);
                std::array<real, 2> old{}, change{}, next{};
                bool finite = true;
                for (int j = 0; j < N - 5; ++j)
                {
                    old[j] = stage(iCell, 5 + j);
                    change[j] = c.historyWeight * initial(iCell, 5 + j) + c.stageWeight * (old[j] + c.dt * rhs(iCell, 5 + j) / volume) - old[j];
                    finite &= std::isfinite(change[j]);
                }
                if (!finite)
                {
                    if (result.status)
                        result.status = {NumericalError::InvalidState, 1, iCell};
                    continue;
                }
                rans.RepairIncrement(old, change);
                for (int j = 0; j < N - 5; ++j)
                    next[j] = old[j] + change[j];
                rans.RepairMean(stage(iCell, 0), next);
                for (int j = 0; j < N - 5; ++j)
                    stage(iCell, 5 + j) = next[j];
            }
            Publish(result, partial);
        }
        template <class View>
        void CheckRows(R::ExecutionContext context, View view, index rows, index width)
        {
            view.ValidateDevice(context.device);
            DNDS_check_throw_info(view.kind == R::RowLayoutKind::Table && view.RowCount() == rows && view.Width() == width && (!rows || view.data),
                                  "explicit CUDA stage requires matching combined AoS rows");
        }
        template <class Cells>
        void Check(R::ExecutionContext context, Cells cells, TimeStageInput initial,
                   TimeStageInput rhs, ExplicitStageCoefficients c)
        {
            DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && initial.Width() >= 5 && initial.Width() <= 7 &&
                                      std::isfinite(c.dt) && c.dt > 0 && std::isfinite(c.historyWeight) && c.historyWeight >= 0 &&
                                      std::isfinite(c.stageWeight) && c.stageWeight >= 0,
                                  "invalid explicit CUDA coefficients or profile");
            CheckRows(context, initial, initial.RowCount(), initial.Width());
            CheckRows(context, rhs, initial.RowCount(), initial.Width());
            cells.ValidateDevice(context.device);
            DNDS_check_throw_info(cells.NumCell() >= initial.RowCount(), "explicit CUDA geometry lacks owned rows");
        }
        template <class Cells>
        void CheckStage(R::ExecutionContext context, Cells cells, TimeStageInput initial, TimeStageInput rhs, TimeStageOutput stage)
        {
            CheckRows(context, stage, initial.RowCount(), initial.Width());
            // Empty ranks may have null pointers for every operand.
            DNDS_check_throw_info(!stage.RowCount() || (!CellKernelDetail::Aliases(cells, stage.data) &&
                                                        stage.data != initial.data && stage.data != rhs.data),
                                  "explicit CUDA stage aliases an input");
        }
        void CheckSummary(R::ExecutionContext context, index rows, TimeStageSummaryOutput partial, TimeStageSummaryOutput result)
        {
            R::ValidateViewDevices(context.device, partial, result);
            DNDS_check_throw_info(partial.RowCount() == TimeStageScratchRows(rows) && result.RowCount() == 1 && partial.data != result.data,
                                  "explicit CUDA reduction needs distinct bounded scratch/result");
        }
        void CheckLaunch() { DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "explicit CUDA stage launch failed"); }
    }
    index TimeStageScratchRows(index rows) { return std::max(index(1), std::min(index(256), (rows + Threads - 1) / Threads)); }
    template <class Cells>
    void LimitPhysicalStep(R::ExecutionContext context, Cells cells, TimeStageInput mean, TimeStageInput rhs,
                           ThermalView thermal, real dt, real relax, real scale, int power, TimeStageSummaryOutput partial, TimeStageSummaryOutput result)
    {
        Check(context, cells, mean, rhs, {dt, 0, 1});
        CheckSummary(context, mean.RowCount(), partial, result);
        DNDS_check_throw_info(thermal.components == mean.Width() && thermal.flowFirst == 0 && thermal.independent == 0 &&
                                  thermal.speciesEnergies[0].empty() && thermal.speciesEnergies[1].empty() && std::isfinite(relax) && relax > 0 && relax <= 1 &&
                                  std::isfinite(scale) && scale > 0 && power > 0 && power <= INT_MAX / 2,
                              "CUDA physical-step forecast needs matching perfect-gas policy and valid controls");
        R::CheckKernelArgumentBudget<Cells, TimeStageInput, TimeStageInput, ThermalView, real, real, real, int, TimeStageSummaryOutput>();
        const auto stream = ::DNDS::Runtime::CUDAStream(context);
        PhysicalStep<<<unsigned(partial.RowCount()), Threads, 0, stream>>>(cells, mean, rhs, thermal, dt, relax, scale, power, partial);
        Finish<<<1, Threads, 0, stream>>>(partial, result);
        CheckLaunch();
    }
    template <class Cells>
    void MeasureExplicitBlend(R::ExecutionContext context, Cells cells, TimeStageInput initial,
                              TimeStageInput stage, TimeStageInput high, TimeStageInput low, ThermalBounds bounds, ExplicitStageCoefficients c,
                              TimeStageSummaryOutput partial, TimeStageSummaryOutput result)
    {
        Check(context, cells, initial, high, c);
        DNDS_check_throw_info(initial.Width() == 5, "explicit conservative blend is flow5 only");
        CheckRows(context, stage, initial.RowCount(), 5);
        CheckRows(context, low, initial.RowCount(), 5);
        CheckSummary(context, initial.RowCount(), partial, result);
        R::CheckKernelArgumentBudget<Cells, TimeStageInput, TimeStageInput, TimeStageInput, TimeStageInput,
                                     ThermalBounds, ExplicitStageCoefficients, TimeStageSummaryOutput>();
        const auto stream = ::DNDS::Runtime::CUDAStream(context);
        Blend<<<unsigned(partial.RowCount()), Threads, 0, stream>>>(cells, initial, stage, high, low, bounds, c, partial);
        Finish<<<1, Threads, 0, stream>>>(partial, result);
        CheckLaunch();
    }
    template <class Cells>
    void UpdateExplicitFlow(R::ExecutionContext context, Cells cells, TimeStageInput initial,
                            TimeStageInput rhs, TimeStageInput low, TimeStageOutput stage, real alpha, ExplicitStageCoefficients c)
    {
        Check(context, cells, initial, rhs, c);
        CheckStage(context, cells, initial, rhs, stage);
        DNDS_check_throw_info(initial.Width() == 5 && alpha >= 0 && alpha <= 1, "invalid explicit flow blend");
        if (alpha != 1)
        {
            CheckRows(context, low, initial.RowCount(), 5);
            DNDS_check_throw_info(!stage.RowCount() || stage.data != low.data, "explicit low residual aliases stage");
        }
        R::CheckKernelArgumentBudget<Cells, TimeStageInput, TimeStageInput, TimeStageInput, TimeStageOutput, real, ExplicitStageCoefficients>();
        if (stage.RowCount())
            Flow<<<unsigned((stage.RowCount() + Threads - 1) / Threads), Threads, 0,
                   ::DNDS::Runtime::CUDAStream(context)>>>(cells, initial, rhs, low, stage, alpha, c);
        CheckLaunch();
    }
    template <class Cells>
    void UpdateExplicitExtended(R::ExecutionContext context, Cells cells, TimeStageInput initial,
                                TimeStageInput rhs, TimeStageOutput stage, RANSStateView rans, ExplicitStageCoefficients c,
                                TimeStageSummaryOutput partial, TimeStageSummaryOutput result)
    {
        Check(context, cells, initial, rhs, c);
        CheckStage(context, cells, initial, rhs, stage);
        CheckSummary(context, initial.RowCount(), partial, result);
        DNDS_check_throw_info((initial.Width() == 6 || initial.Width() == 7) && rans.components == initial.Width() - 5,
                              "explicit extended CUDA profile differs");
        R::CheckKernelArgumentBudget<Cells, TimeStageInput, TimeStageInput, TimeStageOutput, RANSStateView, ExplicitStageCoefficients, TimeStageSummaryOutput>();
        const auto stream = ::DNDS::Runtime::CUDAStream(context);
        if (initial.Width() == 6)
            Extended<6><<<unsigned(partial.RowCount()), Threads, 0, stream>>>(cells, initial, rhs, stage, rans, c, partial);
        else
            Extended<7><<<unsigned(partial.RowCount()), Threads, 0, stream>>>(cells, initial, rhs, stage, rans, c, partial);
        Finish<<<1, Threads, 0, stream>>>(partial, result);
        CheckLaunch();
    }
    void LimitPhysicalStep(R::ExecutionContext context, TimeStageCells cells, TimeStageInput mean, TimeStageInput rhs,
                           ThermalView thermal, real dt, real relax, real scale, int power, TimeStageSummaryOutput partial, TimeStageSummaryOutput result)
    {
        LimitPhysicalStep(context, CFV::StoredFiniteVolumeCellView{cells, cells.RowCount()}, mean, rhs, thermal, dt, relax, scale, power, partial, result);
    }
    void MeasureExplicitBlend(R::ExecutionContext context, TimeStageCells cells, TimeStageInput initial,
                              TimeStageInput stage, TimeStageInput high, TimeStageInput low, ThermalBounds bounds, ExplicitStageCoefficients c,
                              TimeStageSummaryOutput partial, TimeStageSummaryOutput result)
    {
        MeasureExplicitBlend(context, CFV::StoredFiniteVolumeCellView{cells, cells.RowCount()}, initial, stage, high, low, bounds, c, partial, result);
    }
    void UpdateExplicitFlow(R::ExecutionContext context, TimeStageCells cells, TimeStageInput initial,
                            TimeStageInput rhs, TimeStageInput low, TimeStageOutput stage, real alpha, ExplicitStageCoefficients c)
    {
        UpdateExplicitFlow(context, CFV::StoredFiniteVolumeCellView{cells, cells.RowCount()}, initial, rhs, low, stage, alpha, c);
    }
    void UpdateExplicitExtended(R::ExecutionContext context, TimeStageCells cells, TimeStageInput initial,
                                TimeStageInput rhs, TimeStageOutput stage, RANSStateView rans, ExplicitStageCoefficients c,
                                TimeStageSummaryOutput partial, TimeStageSummaryOutput result)
    {
        UpdateExplicitExtended(context, CFV::StoredFiniteVolumeCellView{cells, cells.RowCount()}, initial, rhs, stage, rans, c, partial, result);
    }
    template void LimitPhysicalStep(Runtime::ExecutionContext, CFV::StoredFiniteVolumeCellView, TimeStageInput mean, TimeStageInput rhs,
                                    ThermalView, real dt, real relax, real scale, int compressionPower,
                                    TimeStageSummaryOutput partial, TimeStageSummaryOutput result);
    template void MeasureExplicitBlend(Runtime::ExecutionContext, CFV::StoredFiniteVolumeCellView, TimeStageInput initial,
                                       TimeStageInput stage, TimeStageInput high, TimeStageInput low, ThermalBounds, ExplicitStageCoefficients,
                                       TimeStageSummaryOutput partial, TimeStageSummaryOutput result);
    template void UpdateExplicitFlow(Runtime::ExecutionContext, CFV::StoredFiniteVolumeCellView, TimeStageInput initial,
                                     TimeStageInput rhs, TimeStageInput low, TimeStageOutput stage, real alpha, ExplicitStageCoefficients);
    template void UpdateExplicitExtended(Runtime::ExecutionContext, CFV::StoredFiniteVolumeCellView, TimeStageInput initial,
                                         TimeStageInput rhs, TimeStageOutput stage, RANSStateView, ExplicitStageCoefficients,
                                         TimeStageSummaryOutput partial, TimeStageSummaryOutput result);
    template void LimitPhysicalStep(Runtime::ExecutionContext, CFV::CartesianFiniteVolumeCellView<2>, TimeStageInput mean, TimeStageInput rhs,
                                    ThermalView, real dt, real relax, real scale, int compressionPower,
                                    TimeStageSummaryOutput partial, TimeStageSummaryOutput result);
    template void MeasureExplicitBlend(Runtime::ExecutionContext, CFV::CartesianFiniteVolumeCellView<2>, TimeStageInput initial,
                                       TimeStageInput stage, TimeStageInput high, TimeStageInput low, ThermalBounds, ExplicitStageCoefficients,
                                       TimeStageSummaryOutput partial, TimeStageSummaryOutput result);
    template void UpdateExplicitFlow(Runtime::ExecutionContext, CFV::CartesianFiniteVolumeCellView<2>, TimeStageInput initial,
                                     TimeStageInput rhs, TimeStageInput low, TimeStageOutput stage, real alpha, ExplicitStageCoefficients);
    template void UpdateExplicitExtended(Runtime::ExecutionContext, CFV::CartesianFiniteVolumeCellView<2>, TimeStageInput initial,
                                         TimeStageInput rhs, TimeStageOutput stage, RANSStateView, ExplicitStageCoefficients,
                                         TimeStageSummaryOutput partial, TimeStageSummaryOutput result);
    template void LimitPhysicalStep(Runtime::ExecutionContext, CFV::CartesianFiniteVolumeCellView<3>, TimeStageInput mean, TimeStageInput rhs,
                                    ThermalView, real dt, real relax, real scale, int compressionPower,
                                    TimeStageSummaryOutput partial, TimeStageSummaryOutput result);
    template void MeasureExplicitBlend(Runtime::ExecutionContext, CFV::CartesianFiniteVolumeCellView<3>, TimeStageInput initial,
                                       TimeStageInput stage, TimeStageInput high, TimeStageInput low, ThermalBounds, ExplicitStageCoefficients,
                                       TimeStageSummaryOutput partial, TimeStageSummaryOutput result);
    template void UpdateExplicitFlow(Runtime::ExecutionContext, CFV::CartesianFiniteVolumeCellView<3>, TimeStageInput initial,
                                     TimeStageInput rhs, TimeStageInput low, TimeStageOutput stage, real alpha, ExplicitStageCoefficients);
    template void UpdateExplicitExtended(Runtime::ExecutionContext, CFV::CartesianFiniteVolumeCellView<3>, TimeStageInput initial,
                                         TimeStageInput rhs, TimeStageOutput stage, RANSStateView, ExplicitStageCoefficients,
                                         TimeStageSummaryOutput partial, TimeStageSummaryOutput result);
}
