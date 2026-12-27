#include "PressureProjection.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"

namespace DNDS::Cauchy::CUDA::Pressure
{
    namespace R = Runtime;
    namespace
    {
        constexpr int Threads = 128;
        unsigned Blocks(index n) { return unsigned(std::min<index>(65535, (n + Threads - 1) / Threads)); }
        void Check() { DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "pressure component launch failed"); }
        template <class Geometry>
        __global__ void Integrals(Geometry geometry, Fields<const real> means, Scalars<const index> keys, Pairs<real> sums)
        {
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < keys.RowCount(); i += index(gridDim.x) * blockDim.x)
            {
                const index k = keys(i, 0);
                if (k < 0)
                    continue;
                const real v = geometry.GetCellVol(i);
                atomicAdd(&sums(k, 0), v * means(i, 3));
                atomicAdd(&sums(k, 1), v);
            }
        }
        template <bool publish>
        __global__ void OwnerSums(Scalars<const index> keys, Pairs<real> values, Pairs<real> sums)
        {
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < keys.RowCount(); i += index(gridDim.x) * blockDim.x)
                for (int d = 0; d < 2; ++d)
                {
                    const auto k = keys(i, 0);
                    if constexpr (publish)
                        values(i, d) = sums(k, d);
                    else
                        atomicAdd(&sums(k, d), values(i, d));
                }
        }
        __global__ void Deltas(Pairs<const real> sums, Scalars<const real> targets, Scalars<real> offsets, Scalars<int> error)
        {
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < sums.RowCount(); i += index(gridDim.x) * blockDim.x)
            {
                const auto delta = targets(i, 0) - sums(i, 0) / sums(i, 1);
                if (!(sums(i, 1) > 0 && isfinite(delta)))
                    atomicExch(&error(0, 0), 1);
                offsets(i, 0) = delta;
            }
        }
        __global__ void Apply(Scalars<const index> keys, Scalars<const real> delta, Fields<real> means)
        {
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < keys.RowCount(); i += index(gridDim.x) * blockDim.x)
                if (const auto k = keys(i, 0); k >= 0)
                    means(i, 3) += delta(k, 0);
        }
    }
    void Clear(R::ExecutionContext context, Pairs<real> pairs)
    {
        pairs.ValidateDevice(context.device);
        DNDS_check_throw_info(pairs.stride == 2, "pressure sums require compact pairs");
        if (pairs.RowCount())
            DNDS_check_throw_info(cudaMemsetAsync(pairs.data, 0, pairs.RowCount() * 2 * sizeof(real), R::CUDAStream(context)) == cudaSuccess, "failed to reset pressure sums");
    }
    template <class Geometry>
    void Accumulate(R::ExecutionContext context, Geometry geometry, Fields<const real> means, Scalars<const index> keys, Pairs<real> sums)
    {
        R::ValidateViewDevices(context.device, means, keys, sums);
        geometry.ValidateDevice(context.device);
        DNDS_check_throw_info(means.Width() >= 4 && geometry.NumCell() == means.RowCount() && keys.RowCount() == means.RowCount(), "ACM component rows differ from geometry");
        R::CheckKernelArgumentBudget<Geometry, decltype(means), decltype(keys), decltype(sums)>();
        if (!keys.RowCount())
            return;
        Integrals<<<Blocks(keys.RowCount()), Threads, 0, R::CUDAStream(context)>>>(geometry, means, keys, sums);
        Check();
    }
    template void Accumulate(R::ExecutionContext, CFV::StoredFiniteVolumeCellView, Fields<const real>, Scalars<const index>, Pairs<real>);
    template void Accumulate(R::ExecutionContext, CFV::CartesianFiniteVolumeCellView<2>, Fields<const real>, Scalars<const index>, Pairs<real>);
    template void Accumulate(R::ExecutionContext, CFV::CartesianFiniteVolumeCellView<3>, Fields<const real>, Scalars<const index>, Pairs<real>);
    void Reduce(R::ExecutionContext context, Scalars<const index> keys, Pairs<real> values, Pairs<real> sums)
    {
        R::ValidateViewDevices(context.device, keys, values, sums);
        DNDS_check_throw_info(values.RowCount() == keys.RowCount(), "pressure component receive order differs");
        if (!keys.RowCount())
            return;
        Clear(context, sums);
        R::CheckKernelArgumentBudget<decltype(keys), decltype(values), decltype(sums)>();
        const auto stream = R::CUDAStream(context);
        OwnerSums<false><<<Blocks(keys.RowCount()), Threads, 0, stream>>>(keys, values, sums);
        OwnerSums<true><<<Blocks(keys.RowCount()), Threads, 0, stream>>>(keys, values, sums);
        Check();
    }
    void Compute(R::ExecutionContext context, Pairs<const real> sums, Scalars<const real> targets, Scalars<real> delta, Scalars<int> error)
    {
        R::ValidateViewDevices(context.device, sums, targets, delta, error);
        DNDS_check_throw_info(sums.RowCount() == targets.RowCount() && targets.RowCount() == delta.RowCount() && error.RowCount() == 1, "ACM target shape mismatch");
        const auto stream = R::CUDAStream(context);
        DNDS_check_throw_info(cudaMemsetAsync(error.data, 0, sizeof(int), stream) == cudaSuccess, "ACM pressure error reset failed");
        if (!sums.RowCount())
            return;
        R::CheckKernelArgumentBudget<decltype(sums), decltype(targets), decltype(delta), decltype(error)>();
        Deltas<<<Blocks(sums.RowCount()), Threads, 0, stream>>>(sums, targets, delta, error);
        Check();
    }
    void Offset(R::ExecutionContext context, Scalars<const index> keys, Scalars<const real> delta, Fields<real> means)
    {
        R::ValidateViewDevices(context.device, keys, delta, means);
        DNDS_check_throw_info(keys.RowCount() == means.RowCount() && means.Width() >= 4, "ACM pressure row shape mismatch");
        if (!keys.RowCount())
            return;
        R::CheckKernelArgumentBudget<decltype(keys), decltype(delta), decltype(means)>();
        Apply<<<Blocks(keys.RowCount()), Threads, 0, R::CUDAStream(context)>>>(keys, delta, means);
        Check();
    }
}
