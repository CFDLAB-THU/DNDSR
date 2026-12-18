#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "Cauchy/Multigrid/CUDA/PolynomialMultigridKernels.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>

namespace DNDS::Cauchy::CUDA
{
    namespace R = Runtime;
    namespace
    {
        constexpr int Threads = 128;
        /// Keep the mathematical reduction independent of deprecated CUB
        /// functor aliases; supported with toolkit and pinned source headers.
        struct MinimumIndex
        {
            DNDS_DEVICE_CALLABLE index operator()(index left, index right) const noexcept
            {
                return right < left ? right : left;
            }
        };
        template <bool Final, class Cells>
        __global__ void Frozen(Cells cells, FASRead values, FASRead saved, FASSelection selection,
                               R::ArrayView<const index, R::AccessBoundsChecks, R::FixedRows<1>> input, FASIndexWrite output)
        {
            index first = INT64_MAX;
            const index count = Final ? input.RowCount() : values.RowCount();
            for (index iRow = index(blockIdx.x) * blockDim.x + threadIdx.x; iRow < count; iRow += index(gridDim.x) * blockDim.x)
                if constexpr (Final)
                    first = std::min(first, input(iRow, 0));
                else if (cells.IsActive(iRow))
                    for (index j = 0; j < values.Width(); ++j)
                        if (selection.active[j] == 0 && __double_as_longlong(values(iRow, j)) != __double_as_longlong(saved(iRow, j)))
                            first = std::min(first, iRow);
            using Reduce = cub::BlockReduce<index, Threads>;
            __shared__ typename Reduce::TempStorage storage;
            const index result = Reduce(storage).Reduce(first, MinimumIndex{});
            if (!threadIdx.x)
                output(blockIdx.x, 0) = Final && result == INT64_MAX ? -1 : result;
        }
        template <bool Add, class Cells>
        __global__ void Selected(Cells cells, FASWrite values, FASRead delta, FASSelection selection)
        {
            for (index iRow = index(blockIdx.x) * blockDim.x + threadIdx.x; iRow < values.RowCount(); iRow += index(gridDim.x) * blockDim.x)
            {
                if (!cells.IsActive(iRow))
                {
                    if constexpr (!Add)
                        for (index j = 0; j < values.Width(); ++j)
                            if (selection.active[j] != 2)
                                values(iRow, j) = 0;
                    continue;
                }
                for (index j = 0; j < values.Width(); ++j)
                    if constexpr (Add)
                    {
                        if (selection.active[j] == 1)
                            values(iRow, j) += delta(iRow, j);
                    }
                    else if (selection.active[j] == 0)
                        values(iRow, j) = 0;
            }
        }
        template <bool Add, class Cells>
        __global__ void Combine(Cells cells, FASWrite values, FASRead x, FASRead y, FASSelection selection, real a, real b)
        {
            for (index row = index(blockIdx.x) * blockDim.x + threadIdx.x; row < values.RowCount(); row += index(gridDim.x) * blockDim.x)
            {
                if (!cells.IsActive(row))
                {
                    if constexpr (!Add)
                        for (index j = 0; j < values.Width(); ++j)
                            if (selection.active[j] != 2)
                                values(row, j) = 0;
                    continue;
                }
                for (index j = 0; j < values.Width(); ++j)
                    if (selection.active[j] != 2)
                    {
                        if constexpr (Add)
                            values(row, j) += a * x(row, j);
                        else
                            values(row, j) = a * x(row, j) + b * y(row, j);
                    }
            }
        }
        template <class Cells>
        __global__ void CopyActive(Cells cells, FASRead input, FASWrite output)
        {
            for (index row = index(blockIdx.x) * blockDim.x + threadIdx.x; row < output.RowCount(); row += index(gridDim.x) * blockDim.x)
            {
                const bool active = cells.IsActive(row);
                for (index j = 0; j < output.Width(); ++j)
                    output(row, j) = active ? input(row, j) : 0;
            }
        }
        template <class View>
        void Check(R::ExecutionContext context, View values)
        {
            values.ValidateDevice(context.device);
            DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && values.kind == R::RowLayoutKind::Table &&
                                      values.Width() >= 4 && values.Width() <= 7,
                                  "CUDA FAS requires combined AoS flow5/SA/2EQ");
        }
        template <class Cells>
        void CheckCells(R::ExecutionContext context, Cells cells, FASWrite output)
        {
            cells.ValidateDevice(context.device);
            DNDS_check_throw_info(cells.NumCell() == output.RowCount() && !CellKernelDetail::Aliases(cells, output.data),
                                  "CUDA FAS cell extent or output alias differs");
        }
    }
    index FrozenCheckScratchRows(index rows)
    {
        DNDS_check_throw_info(rows >= 0, "negative FAS row count");
        return std::max<index>(1, std::min<index>(256, rows / Threads + (rows % Threads != 0)));
    }
    template <class Cells>
    void CheckFrozenRows(R::ExecutionContext context, Cells cells, FASRead values, FASRead saved, FASSelection selection, FASIndexWrite partial, FASIndexWrite result)
    {
        Check(context, values);
        Check(context, saved);
        R::ValidateViewDevices(context.device, cells, partial, result);
        DNDS_check_throw_info(values.RowCount() == saved.RowCount() && values.Width() == saved.Width() &&
                                  cells.NumCell() == values.RowCount() &&
                                  partial.RowCount() == FrozenCheckScratchRows(values.RowCount()) && result.RowCount() == 1 && partial.data != result.data,
                              "CUDA FAS frozen-check shape differs");
        R::CheckKernelArgumentBudget<Cells, FASRead, FASRead, FASSelection, decltype(partial.ConstView()), FASIndexWrite>();
        const auto stream = ::DNDS::Runtime::CUDAStream(context);
        Frozen<false><<<unsigned(partial.RowCount()), Threads, 0, stream>>>(cells, values, saved, selection, {}, partial);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA FAS frozen-check launch failed");
        Frozen<true><<<1, Threads, 0, stream>>>(cells, {}, {}, {}, partial.ConstView(), result);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA FAS frozen-check reduction failed");
    }
    template <class Cells>
    void UpdateSelectedRows(R::ExecutionContext context, Cells cells, FASWrite values, FASRead delta, FASSelection selection, bool add)
    {
        Check(context, values);
        CheckCells(context, cells, values);
        if (add)
        {
            Check(context, delta);
            DNDS_check_throw_info(values.RowCount() == delta.RowCount() && values.Width() == delta.Width() &&
                                      (!values.data || values.data != delta.data),
                                  "CUDA FAS selected-add shape or alias differs");
        }
        R::CheckKernelArgumentBudget<Cells, FASWrite, FASRead, FASSelection>();
        if (!values.RowCount())
            return;
        const auto blocks = unsigned(FrozenCheckScratchRows(values.RowCount()));
        const auto stream = R::CUDAStream(context);
        if (add)
            Selected<true><<<blocks, Threads, 0, stream>>>(cells, values, delta, selection);
        else
            Selected<false><<<blocks, Threads, 0, stream>>>(cells, values, delta, selection);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA FAS selected update failed");
    }
    template <class Cells>
    void CombineFASRows(R::ExecutionContext context, Cells cells, FASWrite values, FASRead x, FASRead y,
                        FASSelection selection, real a, real b, bool add)
    {
        Check(context, values);
        Check(context, x);
        CheckCells(context, cells, values);
        DNDS_check_throw_info(x.RowCount() == values.RowCount() && x.Width() == values.Width() &&
                                  (!values.data || values.data != x.data) && std::isfinite(a) && std::isfinite(b),
                              "CUDA FAS combination extent, alias or coefficient differs");
        if (!add)
        {
            Check(context, y);
            DNDS_check_throw_info(y.RowCount() == values.RowCount() && y.Width() == values.Width() &&
                                      (!values.data || values.data != y.data),
                                  "CUDA FAS second input differs");
        }
        R::CheckKernelArgumentBudget<Cells, FASWrite, FASRead, FASRead, FASSelection, real, real>();
        if (!values.RowCount())
            return;
        const auto blocks = unsigned(FrozenCheckScratchRows(values.RowCount()));
        if (add)
            Combine<true><<<blocks, Threads, 0, R::CUDAStream(context)>>>(cells, values, x, y, selection, a, b);
        else
            Combine<false><<<blocks, Threads, 0, R::CUDAStream(context)>>>(cells, values, x, y, selection, a, b);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA FAS combination failed");
    }
    template <class Cells>
    void CopyActiveFASRows(R::ExecutionContext context, Cells cells, FASRead input, FASWrite output)
    {
        Check(context, input);
        Check(context, output);
        CheckCells(context, cells, output);
        DNDS_check_throw_info(input.RowCount() == output.RowCount() && input.Width() == output.Width() &&
                                  (!output.data || output.data != input.data),
                              "CUDA FAS active copy extent or alias differs");
        R::CheckKernelArgumentBudget<Cells, FASRead, FASWrite>();
        if (!output.RowCount())
            return;
        CopyActive<<<unsigned(FrozenCheckScratchRows(output.RowCount())), Threads, 0, R::CUDAStream(context)>>>(cells, input, output);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA FAS active copy failed");
    }
    void CheckFrozenRows(R::ExecutionContext context, FASRead values, FASRead saved, FASSelection selection, FASIndexWrite partial, FASIndexWrite result)
    {
        CheckFrozenRows(context, CellKernelDetail::SelectedRows{{}, values.RowCount()}, values, saved, selection, partial, result);
    }
    void UpdateSelectedRows(R::ExecutionContext context, FASWrite values, FASRead delta, FASSelection selection, bool add)
    {
        UpdateSelectedRows(context, CellKernelDetail::SelectedRows{{}, values.RowCount()}, values, delta, selection, add);
    }
#define DNDS_INSTANTIATE_FAS_CELLS(Cells)                                                                                    \
    template void CheckFrozenRows(R::ExecutionContext, Cells, FASRead, FASRead, FASSelection, FASIndexWrite, FASIndexWrite); \
    template void UpdateSelectedRows(R::ExecutionContext, Cells, FASWrite, FASRead, FASSelection, bool);                     \
    template void CombineFASRows(R::ExecutionContext, Cells, FASWrite, FASRead, FASRead, FASSelection, real, real, bool);    \
    template void CopyActiveFASRows(R::ExecutionContext, Cells, FASRead, FASWrite)
    DNDS_INSTANTIATE_FAS_CELLS(CellKernelDetail::SelectedRows);
    DNDS_INSTANTIATE_FAS_CELLS(CFV::StoredFiniteVolumeCellView);
    DNDS_INSTANTIATE_FAS_CELLS(CFV::CartesianFiniteVolumeCellView<2>);
    DNDS_INSTANTIATE_FAS_CELLS(CFV::CartesianFiniteVolumeCellView<3>);
#undef DNDS_INSTANTIATE_FAS_CELLS
}
