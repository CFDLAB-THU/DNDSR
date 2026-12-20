#pragma once

#include "CFV/Detail/CartesianRegularJacobi.hpp"
#include "CFV/Operators/CUDA/ReconstructionSweepV2.cuh"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"

namespace DNDS::CFV::Detail::CartesianRegular
{
    // The scalar selector adds the source before each multiply-add chain.
    // V2 adds a completed product then the source, independently per face.
    template <int C, bool V2Order, bool MMA>
    __global__ void Sweep(CartesianRegularJacobi a, int *status)
    {
        constexpr int M = 9, width = M * C, parts = MMA ? 4 : (width + 31) / 32;
        const int lane = threadIdx.x % 32, group = lane / 4;
        const auto mode = [=](int t)
        { return MMA ? group + (t / 2) * 8 : (lane + t * 32) % M; };
        const auto component = [=](int t)
        { return MMA ? 2 * (lane % 4) + t % 2 : (lane + t * 32) / M; };
        for (index row = (index(blockIdx.x) * blockDim.x + threadIdx.x) / 32; row < a.count; row += index(gridDim.x) * blockDim.x / 32)
        {
            const index cell = a.selection ? a.selection[row] : row;
            const auto neighbors = a.faces[cell];
            real rhs[parts]{};
#pragma unroll 1
            for (int slot = 0; slot < 4; ++slot)
            {
                const index other = neighbors[slot].neighbor;
                const auto *mean = a.Row<C>(a.mean, a.ghostMean, other);
                const auto *x = a.Row<width>(a.input, a.ghostInput, other);
                const auto *matrix = a.matrix[slot];
                real product[parts]{};
                if constexpr (MMA)
                {
#pragma unroll
                    for (int k0 = 0; k0 < M; k0 += 4)
                    {
                        const int k = k0 + lane % 4;
                        const real b = k < M && group < C ? x[group * M + k] : 0;
#pragma unroll
                        for (int tile = 0; tile < 2; ++tile)
                        {
                            const int i = tile * 8 + group;
                            const real value = i < M && k < M ? matrix[k * M + i] : 0;
                            V2::MultiplyAddTile(value, b, product[2 * tile], product[2 * tile + 1]);
                        }
                    }
                }
#pragma unroll
                for (int t = 0; t < parts; ++t)
                {
                    const int i = mode(t), c = component(t);
                    if (i >= M || c >= C)
                        continue;
                    const real delta = mean[c] - a.mean[cell * C + c];
                    if constexpr (!V2Order)
                        rhs[t] += a.source[slot][i] * delta;
                    if constexpr (!MMA)
                    {
                        real value = V2Order ? 0 : rhs[t];
#pragma unroll
                        for (int k = 0; k < M; ++k)
                            value += matrix[k * M + i] * x[c * M + k];
                        product[t] = value;
                    }
                    if constexpr (V2Order)
                    {
                        rhs[t] += product[t];
                        rhs[t] += a.source[slot][i] * delta;
                    }
                    else
                        rhs[t] = product[t];
                }
            }
#pragma unroll
            for (int t = 0; t < parts; ++t)
            {
                const int i = mode(t), c = component(t);
                if (i >= M || c >= C)
                    continue;
                const index pos = cell * width + c * M + i;
                const real old = a.input[pos];
                const real value = V2Order ? (1 - a.relaxation) * old + a.relaxation * rhs[t]
                                           : a.relaxation * rhs[t] + (1 - a.relaxation) * old;
                if (!isfinite(value))
                    atomicExch(status, 1);
                a.output[pos] = value;
            }
        }
    }

    template <int dim>
    bool Launch(Runtime::ExecutionContext context, const CartesianReconstructionKernelView<dim> &view,
                Runtime::ArrayView<int> status, bool mma)
    {
        if (dim != 2 || view.bank.modes != 9 || (view.components != 4 && view.components != 5) ||
            !CartesianRegularJacobi::Supports(view))
            return false;
        Runtime::CheckKernelArgumentBudget<CartesianRegularJacobi, int *>();
        const bool v2 = IsV2Sweep(view.kernel);
        const int threads = v2 && view.cudaSweepThreads ? view.cudaSweepThreads : 128;
        DNDS_check_throw_info(threads >= 32 && threads <= 1024 && threads % 32 == 0, "Cartesian warp sweep requires whole warps");
        const int teams = threads / 32;
        const unsigned blocks = v2 && view.cudaSweepBlocks ? view.cudaSweepBlocks : unsigned(std::min<index>(256, (view.count + teams - 1) / teams));
        if (!view.count)
            return true;
        const CartesianRegularJacobi operands(view);
        const auto stream = Runtime::CUDAStream(context);
        const auto launch = [&](auto components)
        {
            constexpr int C = decltype(components)::value;
            if (mma)
                Sweep<C, true, true><<<blocks, threads, 0, stream>>>(operands, status.data);
            else if (v2)
                Sweep<C, true, false><<<blocks, threads, 0, stream>>>(operands, status.data);
            else
                Sweep<C, false, false><<<blocks, threads, 0, stream>>>(operands, status.data);
        };
        if (view.components == 4)
            launch(std::integral_constant<int, 4>{});
        else
            launch(std::integral_constant<int, 5>{});
        return true;
    }
}
