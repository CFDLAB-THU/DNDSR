#pragma once

#include "CFV/Detail/CartesianReconstructionKernels.hpp"
#include "CFV/Operators/CUDA/ReconstructionSweepV2.cuh"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"

namespace DNDS::CFV::Detail::CartesianFixed
{
    /// Contiguous FP64 field addresses. Routes and metadata are borrowed
    /// from the same placed publication as the ordinary sweep descriptor.
    struct Operands
    {
        const real *mean, *ghostMean, *input, *ghostInput, *target, *alpha;
        real *output;
        const real *matrices, *sources;
        const Geom::TreeOverset::ActiveFaceIncidence *faces;
        const size_t *offsets;
        const index *selection;
        CartesianSweepRoutes routes;
        CartesianRegularSweep uniform;
        index owned, count, sourceStride;
        real relaxation;

        explicit Operands(const CartesianReconstructionKernelView<3> &v)
            : mean(v.mean.owned.data), ghostMean(v.mean.ghost.data), input(v.coefficients.owned.data),
              ghostInput(v.coefficients.ghost.data), target(v.limited ? v.target.data : nullptr),
              alpha(v.limited ? v.alpha.data : nullptr), output(v.output.data), matrices(v.sweep.matrices.data),
              sources(v.sweep.sources.data), faces(v.geometry.activeFaces.faces.data),
              offsets(v.geometry.activeFaces.faces.offsets), selection(v.all ? nullptr : v.selected.data),
              routes(v.sweep.routes), uniform(v.regular), owned(v.mean.owned.rows), count(v.count),
              sourceStride(v.sweep.sources.stride), relaxation(v.relaxation) {}

        template <int Width>
        DNDS_HD_INLINE const real *Row(const real *local, const real *ghost, index cell) const
        {
            return cell < owned ? local + Width * cell : ghost + Width * (cell - owned);
        }
    };

    /// One warp owns a row. The existing scalar Jacobi scheme accumulates
    /// the source before each dot product. V2 finishes each face product
    /// first and adds the source last. Preserve both orders, including on
    /// the ordinary rows of an immersed domain.
    template <int M, bool MMA>
    __global__ void SweepInterior(const __grid_constant__ Operands a, int *status)
    {
        constexpr int C = 5, width = C * M, tiles = (M + 7) / 8;
        constexpr int parts = MMA ? 2 * tiles : (width + 31) / 32;
        const int lane = threadIdx.x % 32, group = lane / 4;
        if (__shfl_sync(0xffffffffu, lane == 0 ? atomicAdd(status, 0) : 0, 0))
            return;
        const auto mode = [=](int t)
        { return MMA ? group + (t / 2) * 8 : (lane + t * 32) % M; };
        const auto component = [=](int t)
        { return MMA ? 2 * (lane % 4) + t % 2 : (lane + t * 32) / M; };
        for (index work = (index(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
             work < a.count; work += index(gridDim.x) * blockDim.x / 32)
        {
            const auto cell = a.selection ? a.selection[work] : work;
            if (!a.uniform.enabled && !a.routes.Interior(cell))
                continue;
            const real penalty = a.alpha ? a.alpha[cell] : 0;
            const real scale = a.relaxation * (1 - penalty);
            real rhs[parts]{};
            if (scale != 0)
            {
                const auto start = a.offsets[cell];
                const int count = a.uniform.enabled ? 6 : int(a.offsets[cell + 1] - start);
                const index first = a.uniform.enabled ? 0 : a.routes.groups[a.routes.rows[cell]].first;
                for (int slot = 0; slot < count; ++slot)
                {
                    const auto other = a.faces[start + slot].neighbor;
                    const auto *mean = a.Row<C>(a.mean, a.ghostMean, other);
                    const auto *x = a.Row<width>(a.input, a.ghostInput, other);
                    const auto row = first + (a.uniform.enabled ? a.uniform.row[slot] : a.routes.ordinals[start + slot]);
                    const auto *matrix = a.matrices + row * M * M;
                    const auto *source = a.sources + row * a.sourceStride;
                    real product[parts]{};
                    if constexpr (MMA)
                    {
#pragma unroll
                        for (int k0 = 0; k0 < M; k0 += 4)
                        {
                            const int k = k0 + lane % 4;
                            const real b = k < M && group < C ? x[group * M + k] : 0;
#pragma unroll
                            for (int tile = 0; tile < tiles; ++tile)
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
                        if constexpr (MMA)
                            rhs[t] += product[t];
                        rhs[t] += source[i] * (mean[c] - a.mean[cell * C + c]);
                        if constexpr (!MMA)
                        {
#pragma unroll
                            for (int k = 0; k < M; ++k)
                                rhs[t] += matrix[k * M + i] * x[c * M + k];
                        }
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < parts; ++t)
            {
                const int i = mode(t), c = component(t);
                if (i >= M || c >= C)
                    continue;
                const index pos = cell * width + c * M + i;
                const auto old = a.input[pos];
                real value = MMA ? (1 - a.relaxation) * old + scale * rhs[t]
                                 : scale * rhs[t] + (1 - a.relaxation) * old;
                if (penalty > 0)
                    value += a.relaxation * penalty * a.target[pos];
                if (!isfinite(value))
                    atomicExch(status, 1);
                a.output[pos] = value;
            }
        }
    }

    /// True indicates that the interior has been submitted. The caller
    /// dispatches all remaining rows through their original numerical path.
    inline bool Launch(Runtime::ExecutionContext context, const CartesianReconstructionKernelView<3> &view,
                       Runtime::ArrayView<int> status)
    {
        using K = ReconstructionDeviceKernel;
        const auto compact = [](const auto &r)
        { return !r.rows || (r.kind == Runtime::RowLayoutKind::Table && r.stride == r.width && !r.offsets && !r.sizes); };
        if (view.sor || !view.count || view.components != 5 || (view.bank.modes != 9 && view.bank.modes != 19) ||
            (view.kernel != K::FP64 && view.kernel != K::FP64V2 && view.kernel != K::FP64V2MMA) ||
            (!view.regular.enabled && !view.sweep.routes.interiorCount) || !view.geometry.activeFaces.faces.offsets ||
            view.sweep.raw || view.sweep.matrices32.data || view.sweep.sources32.data ||
            !compact(view.sweep.matrices) || !compact(view.sweep.sources) ||
            !compact(view.mean.owned) || !compact(view.mean.ghost) || !compact(view.coefficients.owned) ||
            !compact(view.coefficients.ghost) || !compact(view.output) || (!view.all && !compact(view.selected)) ||
            (view.limited && (!compact(view.target) || !compact(view.alpha))))
            return false;
        const bool mma = view.kernel != K::FP64 && !view.immersed.rows.data;
        // Preserve V2 eligibility and the forced-kernel validation in
        // LaunchCooperative, even if the whole selection looks regular.
        if (mma && (view.sweep.triangle || view.quantizedSweepMaps || !compact(view.boundary) ||
                    !compact(view.target) || !compact(view.alpha) || !FP64TensorCoreAvailable(context.device)))
            return false;
        const int threads = view.cudaSweepThreads ? view.cudaSweepThreads : 128;
        if (threads < 32 || threads > 1024 || threads % 32)
            return false;
        const int teams = threads / 32;
        const unsigned blocks = view.cudaSweepBlocks ? view.cudaSweepBlocks : unsigned(std::min<index>(1024, (view.count + teams - 1) / teams));
        const auto stream = Runtime::CUDAStream(context);
        Runtime::CheckKernelArgumentBudget<Operands, int *>();
        const Operands operands(view);
        const auto launch = [&](auto modes)
        {
            if (mma)
                SweepInterior<decltype(modes)::value, true><<<blocks, threads, 0, stream>>>(operands, status.data);
            else
                SweepInterior<decltype(modes)::value, false><<<blocks, threads, 0, stream>>>(operands, status.data);
        };
        if (view.bank.modes == 9)
            launch(std::integral_constant<int, 9>{});
        else
            launch(std::integral_constant<int, 19>{});
        return true;
    }
}
