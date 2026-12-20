#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "Cauchy/State/CUDA/FieldKernels.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <cmath>

namespace DNDS::Cauchy::CUDA
{
    namespace R = Runtime;
    namespace
    {
        constexpr int Threads = 128;
        template <PhysicalOperation Op, int Width>
        __global__ void AccumulateRows(index width, R::ArrayView<real> out, R::ArrayView<const real> x,
                                       R::ArrayView<const real> y, R::ArrayView<const real> z, real a, real b)
        {
            for (index row = index(blockIdx.x) * Threads + threadIdx.x; row < out.RowCount(); row += index(gridDim.x) * Threads)
                ApplyAccumulatedRow<Op, Width>(row, width, out, x, y, z, a, b);
        }
        struct Merge
        {
            __device__ NumericalStatus operator()(NumericalStatus a, NumericalStatus b) const
            {
                return !b && (a || b.row < a.row) ? b : a;
            }
        };
        template <bool Partial, class Cells>
        __global__ void Check(Cells cells, EquationBlockArrayView<const real> values, bool capped, std::array<real, 2> caps,
                              FieldCheckOutput partial, FieldCheckOutput result)
        {
            NumericalStatus status;
            const index rows = Partial ? values.RowCount() : partial.RowCount();
            for (index iRow = index(blockIdx.x) * Threads + threadIdx.x; iRow < rows; iRow += index(gridDim.x) * Threads)
                if constexpr (Partial)
                {
                    if (!cells.IsActive(iRow))
                        continue;
                    for (index j = 0; j < values.ComponentNumber(); ++j)
                    {
                        const real value = values(iRow, j);
                        if (!std::isfinite(value) || (capped && !(value >= 0 && value <= caps[j])))
                        {
                            if (status)
                                status = {NumericalError::InvalidState, 1, iRow};
                            break;
                        }
                    }
                }
                else
                    status = Merge{}(status, partial(iRow, 0));
            using Reduce = cub::BlockReduce<NumericalStatus, Threads, cub::BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY>;
            __shared__ typename Reduce::TempStorage scratch;
            const auto reduced = Reduce(scratch).Reduce(status, Merge{});
            if (!threadIdx.x)
                if constexpr (Partial)
                    partial(blockIdx.x, 0) = reduced;
                else
                    result(0, 0) = reduced;
        }
    }
    index FieldCheckScratchRows(index rows) { return std::max(index(1), std::min(index(256), (rows + Threads - 1) / Threads)); }
    void ApplyAccumulation(R::ExecutionContext context, PhysicalOperation op, index width,
                           R::ArrayView<real> out, R::ArrayView<const real> x,
                           R::ArrayView<const real> y, R::ArrayView<const real> z, real a, real b)
    {
        R::ValidateViewDevices(context.device, out, x);
        if (op == PhysicalOperation::Combination || op == PhysicalOperation::StateAndRate || op == PhysicalOperation::TimeResidual)
            R::ValidateViewDevices(context.device, y);
        if (op == PhysicalOperation::TimeResidual)
            R::ValidateViewDevices(context.device, z);
        if (out.RowCount() == 0)
            return;
        const auto stream = R::CUDAStream(context);
        DispatchPhysicalOperation(op, [&](auto operation)
                                  { DispatchAccumulationWidth(width, [&](auto shape)
                                                              { AccumulateRows<decltype(operation)::value, decltype(shape)::value>
                                                                    <<<unsigned(FieldCheckScratchRows(out.RowCount())), Threads, 0, stream>>>(width, out, x, y, z, a, b); }); });
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA accumulation launch failed");
    }
    template <class Cells>
    void CheckFieldRows(R::ExecutionContext context, Cells cells, EquationBlockArrayView<const real> values,
                        bool capped, std::array<real, 2> caps, FieldCheckOutput partial, FieldCheckOutput result)
    {
        R::ValidateViewDevices(context.device, cells, values, partial, result);
        DNDS_check_throw_info(cells.NumCell() == values.RowCount(), "field-check activity extent differs");
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && values.first >= 0 &&
                                  values.ComponentNumber() > 0 && values.first + values.ComponentNumber() <= values.parent.Width() &&
                                  (!capped || values.ComponentNumber() <= index(caps.size())) && partial.RowCount() == FieldCheckScratchRows(values.RowCount()) &&
                                  result.RowCount() == 1 && partial.data != result.data,
                              "invalid CUDA field-check shape or backend");
        if (capped)
            for (index j = 0; j < values.ComponentNumber(); ++j)
                DNDS_check_throw_info(std::isfinite(caps[j]) && caps[j] >= 0, "invalid field-check cap");
        R::CheckKernelArgumentBudget<Cells, EquationBlockArrayView<const real>, bool, std::array<real, 2>, FieldCheckOutput, FieldCheckOutput>();
        const auto stream = ::DNDS::Runtime::CUDAStream(context);
        Check<true><<<unsigned(partial.RowCount()), Threads, 0, stream>>>(cells, values, capped, caps, partial, result);
        Check<false><<<1, Threads, 0, stream>>>(cells, values, capped, caps, partial, result);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA field-check launch failed");
    }
    void CheckFieldRows(R::ExecutionContext c, EquationBlockArrayView<const real> v, bool capped, std::array<real, 2> caps,
                        FieldCheckOutput p, FieldCheckOutput r)
    {
        CheckFieldRows(c, CellKernelDetail::SelectedRows{{}, v.RowCount()}, v, capped, caps, p, r);
    }
#define DNDS_INSTANTIATE_CHECK(Cells) \
    template void CheckFieldRows(R::ExecutionContext, Cells, EquationBlockArrayView<const real>, bool, std::array<real, 2>, FieldCheckOutput, FieldCheckOutput);
    DNDS_INSTANTIATE_CHECK(CellKernelDetail::SelectedRows)
    DNDS_INSTANTIATE_CHECK(CFV::StoredFiniteVolumeCellView)
    DNDS_INSTANTIATE_CHECK(CFV::CartesianFiniteVolumeCellView<2>)
    DNDS_INSTANTIATE_CHECK(CFV::CartesianFiniteVolumeCellView<3>)
#undef DNDS_INSTANTIATE_CHECK
}
