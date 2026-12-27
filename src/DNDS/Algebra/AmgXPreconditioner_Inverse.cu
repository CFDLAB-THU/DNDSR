#include "DNDS/Algebra/AmgXPreconditioner.hpp"
#include "DNDS/Algebra/AmgXPreconditioner_Inverse.hpp"
#include "DNDS/Algebra/ScaledBlockInverse.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <limits>
#include <new>

namespace DNDS::Algebra
{
    namespace
    {
        using namespace Direct::ScaledBlock;

        /// Independent power-of-two lane groups participate as one whole warp,
        /// including identity padding for the final incomplete group. Constant
        /// full-warp masks avoid lane-varying subgroup convergence machinery.
        /// Each lane owns one original matrix row in registers. The arithmetic
        /// order for accepted blocks matches AmgX's row-major Gauss-Jordan.
        template <int N>
        __global__ void GuardedGaussJordan(int rows, const int *diag, const double *values, double *output, int *record)
        {
            constexpr unsigned mask = 0xffffffffu;
            constexpr int groupSize = N <= 8 ? 8 : N <= 16 ? 16
                                                           : 32;
            static_assert(N >= 2 && N <= 32);
            constexpr double relativePivotFloor = N * std::numeric_limits<double>::epsilon();
            // The remaining Schur complement must not grow past 1/sqrt(eps)
            // times its original row scale. This is a growth screen, not rcond.
            constexpr double growthLimit = 67108864.;
            const int lane = threadIdx.x % groupSize, group = threadIdx.x % 32 / groupSize;
            const int first = ((blockIdx.x * blockDim.x + threadIdx.x) / 32) * (32 / groupSize);
            for (int start = first; start < rows; start += gridDim.x * blockDim.x / groupSize)
            {
                const int row = start + group;
                const bool valid = row < rows;
                const size_t source = valid ? size_t(diag[row]) * N * N : 0;
                double a[N]{}, scale = 0;
                unsigned reason = 0;
#pragma unroll
                for (int j = 0; j < N; ++j)
                {
                    a[j] = lane < N ? (valid ? values[source + lane * N + j] : double(lane == j)) : 0;
                    scale = fmax(scale, fabs(a[j]));
                    reason |= unsigned(!isfinite(a[j]));
                }
                const double growthBound = scale * growthLimit;
#pragma unroll
                for (int k = 0; k < N; ++k)
                {
                    double inv = 0;
                    // Only the pivot owner checks/divides; the whole group
                    // receive that same reciprocal before row elimination.
                    // Group reason bits are combined before any result store.
                    if (lane == k)
                    {
                        const double pivot = a[k];
                        const bool safe = isfinite(pivot) && fabs(pivot) >= 1e-12 &&
                                          scale > 0 && fabs(pivot) > relativePivotFloor * scale;
                        reason |= unsigned(!safe) * 2u;
                        inv = 1. / (safe ? pivot : 1.);
                    }
                    inv = __shfl_sync(mask, inv, k, groupSize);
                    const double column = a[k];
#pragma unroll
                    for (int j = 0; j < N; ++j)
                    {
                        const double normalized = __shfl_sync(mask, a[j], k, groupSize) * inv;
                        if (j != k)
                        {
                            a[j] = lane == k ? normalized : a[j] - column * normalized;
                            reason |= unsigned(lane < N && lane > k && j > k && fabs(a[j]) > growthBound) * 4u;
                        }
                    }
                    a[k] = lane == k ? inv : -column * inv;
                }
#pragma unroll
                for (int j = 0; j < N; ++j)
                    reason |= unsigned(lane < N && !isfinite(a[j])) * 8u;
#pragma unroll
                for (int offset = 1; offset < groupSize; offset *= 2)
                    reason |= __shfl_xor_sync(mask, reason, offset, groupSize);
                if (valid && !reason && lane < N)
                {
#pragma unroll
                    for (int j = 0; j < N; ++j)
                        output[(size_t(row) * N + lane) * N + j] = a[j];
                }
                if (valid && lane == 0 && reason)
                {
                    // One sentinel per exceptional block replaces an O(rows)
                    // flag array. Fast finite inverses can never equal this.
                    output[size_t(row) * N * N] = std::numeric_limits<double>::quiet_NaN();
                    atomicAdd(record, 1);
                    for (int bit = 0; bit < 4; ++bit)
                        if (reason & (1u << bit))
                            atomicAdd(record + 1 + bit, 1);
                }
            }
        }

        template <int N>
        __global__ void ReplayExceptionalRows(int rows, const int *diag, const double *values, double *output, int *record)
        {
            const auto row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (row >= size_t(rows) || !isnan(output[row * N * N]))
                return;
            InverseDetails details;
            // A small rejected diagonal must not itself become the divisor:
            // that can turn a well-conditioned permutation-like block into
            // an ill-conditioned normalized SVD problem. This fallback
            // uses row maxima for every equation system. The signed-diagonal
            // implementation remains in ScaledBlockInverse.hpp for comparison.
            // The sparse matrix and the output inverse are distinct arrays.
            const auto status = InvertBlock<N, RowNormalization::MaximumMagnitude, N == 19>(
                values + size_t(diag[row]) * N * N, output + row * N * N, &details);
            if (details.svd)
                atomicAdd(record + 5, 1);
            if (details.truncatedModes)
                atomicAdd(record + 6, details.truncatedModes);
            if (status != Success && atomicCAS(record + 7, -1, int(row)) == -1)
                record[8] = status;
        }

        // One sparse rejection can otherwise activate a 12 KiB private frame
        // on every resident thread. Use a half warp per 19x19 block. The
        // leader preserves the serial pivot, condition and Jacobi orders.
        constexpr int replayWidth = 19;
        constexpr int replayLanes = 16;
        constexpr int replayGroups = 4;
        struct ReplayWorkspace
        {
            Direct::SmallDenseMatrix<replayWidth> matrix, inverse, rotated;
            Direct::SmallPartialPivLU<replayWidth> lu;
            double divisor[replayWidth];
            bool useSVD;
            InverseStatus status;
        };
        static_assert(sizeof(ReplayWorkspace) * replayGroups <= 48 * 1024);
        static_assert(alignof(ReplayWorkspace) <= alignof(double));

        __global__ void ReplaySparseRows19(int rows, const int *diag, const double *values, double *output, int *record)
        {
            constexpr int N = replayWidth;
            const int group = threadIdx.x / replayLanes;
            const int lane = threadIdx.x % replayLanes;
            const unsigned mask = 0xffffu << ((group % 2) * replayLanes);
            const int row = int(blockIdx.x * replayGroups + group);
            if (row >= rows || !isnan(output[size_t(row) * N * N]))
                return;

            extern __shared__ double storage[];
            auto *slot = reinterpret_cast<ReplayWorkspace *>(storage) + group;
            if (!lane)
            {
                new (slot) ReplayWorkspace;
                slot->status = Success;
            }
            __syncwarp(mask);
            auto &work = *slot;
            const auto *input = values + size_t(diag[row]) * N * N;
            bool any = false, finite = true;
            for (int i = lane; i < N; i += replayLanes)
            {
                double largest = 0;
                for (int j = 0; j < N; ++j)
                {
                    const double x = input[i * N + j];
                    finite = finite && std::isfinite(x);
                    largest = std::fmax(largest, std::fabs(x));
                }
                any = any || largest > 0;
                const double divisor = largest > 0 ? largest : 1;
                work.divisor[i] = divisor;
                for (int j = 0; j < N; ++j)
                    work.matrix(i, j) = input[i * N + j] / divisor;
            }
            const bool empty = !__any_sync(mask, any);
            const bool bad = !__all_sync(mask, finite);
            __syncwarp(mask);
            if (!lane)
            {
                work.useSVD = false;
                if (bad)
                    work.status = NonfiniteInput;
                else if (empty)
                    atomicAdd(record + 6, N);
                else
                {
                    const double cond = work.lu.Factor(work.matrix) ? work.lu.ConditionReciprocal() : 0;
                    work.useSVD = !(std::isfinite(cond) && cond >= Direct::DiagonalLUConditionMinimum);
                }
            }
            __syncwarp(mask);
            bool ok = true;
            if (!bad && !empty && !work.useSVD)
                for (int j = lane; j < N; j += replayLanes)
                {
                    double v[N];
                    for (int i = 0; i < N; ++i)
                        v[i] = i == j ? 1 : 0;
                    work.lu.Solve(v);
                    for (int i = 0; i < N; ++i)
                    {
                        work.inverse(i, j) = v[i];
                        ok = ok && std::isfinite(v[i]);
                    }
                }
            const bool failed = !__all_sync(mask, ok);
            __syncwarp(mask);
            if (!lane && (failed || work.useSVD))
            {
                // All column solves have finished. Reuse the factors for V.
                atomicAdd(record + 5, 1);
                int discarded = 0;
                if (Direct::SmallSVDInverse<N, false>(work.matrix, work.inverse, discarded, work.rotated, work.lu.factors))
                    atomicAdd(record + 6, discarded);
                else
                    work.status = SVDNoConvergence;
            }
            __syncwarp(mask);
            auto *dst = output + size_t(row) * N * N;
            ok = true;
            if (work.status == Success)
                for (int j = lane; j < N; j += replayLanes)
                    for (int i = 0; i < N; ++i)
                    {
                        const double x = empty ? 0 : work.inverse(i, j) / work.divisor[j];
                        dst[i * N + j] = x;
                        ok = ok && std::isfinite(x);
                    }
            const bool invalid = !__all_sync(mask, ok);
            if (!lane && (invalid || work.status != Success) && atomicCAS(record + 7, -1, row) == -1)
                record[8] = invalid ? NonfiniteOutput : work.status;
        }

        template <int N>
        void LaunchGuarded(int rows, const int *diag, const double *values, double *output, int *record)
        {
            constexpr int groupSize = N <= 8 ? 8 : N <= 16 ? 16
                                                           : 32;
            constexpr int rowsPerBlock = 128 / groupSize;
            GuardedGaussJordan<N><<<std::min(4096, 1 + (rows - 1) / rowsPerBlock), 128>>>(rows, diag, values, output, record);
        }
        template <int N>
        void LaunchExceptional(int rows, const int *diag, const double *values, double *output, int *record)
        {
            ReplayExceptionalRows<N><<<(unsigned(rows) + 127) / 128, 128>>>(rows, diag, values, output, record);
        }

        template <bool Replay>
        void DispatchBlocks(int width, int rows, const int *diag, const double *values, double *output, int *record)
        {
            const auto launch = [&](auto size)
            {
                constexpr int N = decltype(size)::value;
                if constexpr (Replay)
                    LaunchExceptional<N>(rows, diag, values, output, record);
                else
                    LaunchGuarded<N>(rows, diag, values, output, record);
            };
            switch (width)
            {
            case 2:
                launch(std::integral_constant<int, 2>{});
                break;
            case 3:
                launch(std::integral_constant<int, 3>{});
                break;
            case 4:
                launch(std::integral_constant<int, 4>{});
                break;
            case 5:
                launch(std::integral_constant<int, 5>{});
                break;
            case 6:
                launch(std::integral_constant<int, 6>{});
                break;
            case 7:
                launch(std::integral_constant<int, 7>{});
                break;
            case 8:
                launch(std::integral_constant<int, 8>{});
                break;
            case 9:
                launch(std::integral_constant<int, 9>{});
                break;
            case 10:
                launch(std::integral_constant<int, 10>{});
                break;
            case 19:
                launch(std::integral_constant<int, 19>{});
                break;
            }
        }

        // AmgX's 1x1 BlockJacobi smoother stores the uninverted scalar diagonal
        // in Dinv and divides by it (x + omega * (b - y) / d), unlike width >= 2
        // which multiplies by the inverted block.
        __global__ void CopyScalarDiagonal(int rows, const int *diag, const double *values, double *output, int *failed)
        {
            const auto row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (row >= size_t(rows))
                return;
            const double d = values[size_t(diag[row])];
            if (!std::isfinite(d) || d == 0.0 || !std::isfinite(1.0 / d))
            {
                if (atomicCAS(failed, -1, int(row)) == -1)
                    failed[1] = !std::isfinite(d) ? NonfiniteInput : NonfiniteOutput;
                return;
            }
            output[row] = d;
        }
    }

    int ComputeGuardedAmgXBlockInverse(int rows, int width, const int *diag, const double *values, double *output,
                                       GuardedAmgXInverseStatistics *statistics)
    {
        if (statistics)
            *statistics = {};
        if (rows < 0 || !((width >= 1 && width <= 10) || width == 19))
            return 1;
        if (!rows)
            return 0;
        int host[9]{0, 0, 0, 0, 0, 0, 0, -1, -1};
        int *record = nullptr;
        if (cudaMalloc(&record, sizeof(host)) != cudaSuccess)
            return 1;
        int result = 1;
        if (cudaMemcpy(record, host, sizeof(host), cudaMemcpyHostToDevice) == cudaSuccess)
        {
            if (width == 1)
                CopyScalarDiagonal<<<1 + (unsigned(rows) - 1) / 128, 128>>>(rows, diag, values, output, record + 7);
            else
                DispatchBlocks<false>(width, rows, diag, values, output, record);
            if (cudaGetLastError() == cudaSuccess &&
                cudaMemcpy(host, record, sizeof(host), cudaMemcpyDeviceToHost) == cudaSuccess)
            {
                if (host[0])
                {
                    // Dense singular batches favor the original per-thread
                    // path. Reuse the guard count already available here.
                    if (width == replayWidth && host[0] <= 128)
                        ReplaySparseRows19<<<1 + (rows - 1) / replayGroups, replayGroups * replayLanes, replayGroups * sizeof(ReplayWorkspace)>>>(rows, diag, values, output, record);
                    else
                        DispatchBlocks<true>(width, rows, diag, values, output, record);
                    if (cudaGetLastError() == cudaSuccess &&
                        cudaMemcpy(host, record, sizeof(host), cudaMemcpyDeviceToHost) == cudaSuccess)
                        result = host[7] != -1;
                    std::fprintf(stderr, "AmgX guarded inverse: width=%d rows=%d fallback=%d input=%d pivot=%d growth=%d output=%d svd=%d truncated=%d failedRow=%d status=%d\n",
                                 width, rows, host[0], host[1], host[2], host[3], host[4], host[5], host[6], host[7], host[8]);
                }
                else
                    result = host[7] != -1;
            }
        }
        if (result && host[7] >= 0)
        {
            std::fprintf(stderr, "AmgX custom inverse failed on row %d of %d (width %d), status %d\n",
                         host[7], rows, width, host[8]);
            int block = 0;
            double entries[19 * 19];
            const size_t entryCount = size_t(width) * width;
            if (cudaMemcpy(&block, diag + host[7], sizeof(block), cudaMemcpyDeviceToHost) == cudaSuccess &&
                cudaMemcpy(entries, values + size_t(block) * entryCount, entryCount * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess)
            {
                std::fprintf(stderr, "AmgX diagonal block row-major:");
                for (size_t i = 0; i < entryCount; ++i)
                    std::fprintf(stderr, " %.17g", entries[i]);
                std::fputc('\n', stderr);
            }
        }
        if (statistics)
            *statistics = {host[0], host[1], host[2], host[3], host[4], host[5], host[6], host[7], host[8]};
        return cudaFree(record) == cudaSuccess ? result : 1;
    }

    int ComputeAmgXBlockInverse(int rows, int width, const int *diag, const double *values, double *output)
    {
        // One application-owned policy for mean and reconstruction hierarchies.
        // Keep both GJ and pivoted LU/SVD source algorithms, but instantiate
        // the latter only as the selected family's exceptional-row replay.
        return ComputeGuardedAmgXBlockInverse(rows, width, diag, values, output);
    }
}
