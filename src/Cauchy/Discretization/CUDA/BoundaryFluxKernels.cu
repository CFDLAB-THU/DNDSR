#include "Cauchy/Discretization/CUDA/BoundaryFluxKernels.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include <climits>
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>

namespace DNDS::Cauchy::CUDA
{
    namespace
    {
        using namespace BoundaryOutputDetail;
        using Sum = cub::BlockReduce<real, int(BoundaryFluxThreads), cub::BLOCK_REDUCE_RAKING>;

        // One writer per partial and per zone. Reuse collective storage only
        // after every thread has finished the preceding component.
        __device__ void ReduceColumn(Sum::TempStorage &storage, real value, Output out, index column)
        {
            const real sum = Sum(storage).Sum(value);
            if (!threadIdx.x)
                out(blockIdx.x, column) = sum;
            __syncthreads();
        }

        template <class Normals>
        __global__ void BoundaryFluxPartials(const __grid_constant__ Rows rows, SpanView<const RowInterval> ranges, index zones,
                                             Values flux, const __grid_constant__ Momentum momentum, const __grid_constant__ Normals normals, Output partials)
        {
            __shared__ Sum::TempStorage storage;
            const auto tile = ranges[zones + blockIdx.x];
            const index i = tile.begin + threadIdx.x;
            const auto row = i < tile.end ? rows(i, 0) : BoundaryOutputRow{};
            ReduceColumn(storage, row.area, partials, 0);
            for (index j = 0; j < flux.Width(); ++j)
                ReduceColumn(storage, row.area ? flux(row.auxiliary, j) : real(0), partials, 1 + j);
            const auto tangent = BoundaryTangentialForce(row, momentum, normals);
            for (int d = 0; d < 3; ++d)
                ReduceColumn(storage, tangent[d], partials, 1 + flux.Width() + d);
        }

        __global__ void BoundaryFluxTotals(SpanView<const RowInterval> ranges, Values partials, Output totals)
        {
            __shared__ Sum::TempStorage storage;
            const auto zone = ranges[blockIdx.x];
            for (index j = 0; j < totals.Width(); ++j)
            {
                real value = 0;
                for (index i = zone.begin + threadIdx.x; i < zone.end; i += BoundaryFluxThreads)
                    value += partials(i, j);
                ReduceColumn(storage, value, totals, j);
            }
        }
    }

    template <class Normals>
    void AccumulateBoundaryFluxes(
        R::ExecutionContext context,
        R::ArrayView<const BoundaryOutputRow, R::AccessBoundsChecks, R::FixedRows<1>> rows,
        SpanView<const RowInterval> ranges,
        R::ArrayView<const real, R::AccessBoundsChecks, R::TableRows> faceFlux,
        R::ArrayView<const real, R::AccessBoundsChecks, R::FixedRows<3>> boundaryMomentum,
        Normals normals,
        BoundaryOutputDetail::Output partials,
        R::ArrayView<real, R::AccessBoundsChecks, R::TableRows> zoneTotals)
    {
        R::ValidateViewDevices(context.device, rows, faceFlux, boundaryMomentum, normals, partials, zoneTotals);
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA &&
                                  ranges.size() == zoneTotals.RowCount() + partials.RowCount() &&
                                  zoneTotals.RowCount() <= INT_MAX && partials.RowCount() <= INT_MAX &&
                                  partials.Width() == zoneTotals.Width() &&
                                  zoneTotals.Width() == faceFlux.Width() + 4,
                              "invalid CUDA boundary flux integration views");
        const auto stream = R::CUDAStream(context);
        DNDS_check_throw_info(cudaSetDevice(context.device.ordinal) == cudaSuccess,
                              "boundary flux integration device selection failed");
        if (!zoneTotals.RowCount())
            return;
        R::CheckKernelArgumentBudget<decltype(rows), decltype(ranges), index, decltype(faceFlux),
                                     decltype(boundaryMomentum), decltype(normals), decltype(partials)>();
        if (partials.RowCount())
        {
            BoundaryFluxPartials<<<unsigned(partials.RowCount()), BoundaryFluxThreads, 0, stream>>>(
                rows, ranges, zoneTotals.RowCount(), faceFlux, boundaryMomentum, normals, partials);
            DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA boundary flux partial reduction failed");
        }
        BoundaryFluxTotals<<<unsigned(zoneTotals.RowCount()), BoundaryFluxThreads, 0, stream>>>(ranges, partials.ConstView(), zoneTotals);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA boundary flux zone reduction failed");
    }

#define DNDS_BOUNDARY_FLUX_INSTANTIATE(Normals)                                        \
    template void AccumulateBoundaryFluxes<Normals>(                                   \
        R::ExecutionContext,                                                           \
        R::ArrayView<const BoundaryOutputRow, R::AccessBoundsChecks, R::FixedRows<1>>, \
        SpanView<const RowInterval>,                                                   \
        R::ArrayView<const real, R::AccessBoundsChecks, R::TableRows>,                 \
        R::ArrayView<const real, R::AccessBoundsChecks, R::FixedRows<3>>,              \
        Normals, BoundaryOutputDetail::Output, R::ArrayView<real, R::AccessBoundsChecks, R::TableRows>);
    DNDS_BOUNDARY_FLUX_INSTANTIATE(StoredBoundaryNormalView)
    DNDS_BOUNDARY_FLUX_INSTANTIATE(CartesianBoundaryNormalView<2>)
    DNDS_BOUNDARY_FLUX_INSTANTIATE(CartesianBoundaryNormalView<3>)
#undef DNDS_BOUNDARY_FLUX_INSTANTIATE
}
