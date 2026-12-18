#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "CFV/Detail/ReconstructionDeviceKernels.hpp"
#include "CFV/Detail/ReconstructionSweepArguments.hpp"
#include "CFV/Math/WBAPScalar.hpp"
#include <cuda_runtime.h>
#include <cmath>

namespace DNDS::CFV::Detail
{
    namespace R = Runtime;
    __global__ void ValidateIndicator(R::ArrayView<const real> indicator, R::ArrayView<int> status)
    {
        for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < indicator.rows; i += index(gridDim.x) * blockDim.x)
            if (!isfinite(indicator(i, 0)))
                atomicExch(&status(0, 0), 1);
    }
    __global__ void ValidatePenalty(R::ArrayView<const real> alpha, R::ArrayView<int> status)
    {
        for (index iCell = index(blockIdx.x) * blockDim.x + threadIdx.x; iCell < alpha.rows; iCell += index(gridDim.x) * blockDim.x)
            if (!isfinite(alpha(iCell, 0)) || alpha(iCell, 0) < 0 || alpha(iCell, 0) > 1)
                atomicExch(&status(0, 0), 1);
    }
    // Stream-ordered after the update: never read and write status in the same
    // grid. Check only selected results, allowing unused FP64 inputs/rows to
    // exceed the narrower compute range. Commit remains guarded by this status.
    __global__ void ValidateJacobiResult(LocalRowSelection selection, R::ArrayView<const real> output, R::ArrayView<int> status)
    {
        for (index iWork = blockIdx.x; iWork < selection.RowCount(); iWork += gridDim.x)
            for (index i = threadIdx.x; i < output.width; i += blockDim.x)
                if (!isfinite(output(selection.RowAt(iWork), i)))
                    atomicExch(&status(0, 0), 1);
    }
    /// Limiter-only projection keeps unrelated raw/inverse/sweep tables out
    /// of the aggregate CUDA argument block.
    struct WBAPView
    {
        R::ArrayView<const LocalIndex> offsets, faces;
        R::ArrayView<const index> neighbors;
        BoundaryFaceFlagsView boundaryFlags;
        R::ArrayView<const real> secondary, rotation;
        R::ArrayView<const uint8_t> rotationActive;
        index n;
        real wbapCenterWeight;
        bool rotated;
        explicit WBAPView(const ReconstructionDeviceView &p)
            : offsets(p.offsets), faces(p.faces), neighbors(p.neighbors), boundaryFlags(p.boundaryFlags), secondary(p.secondary), rotation(p.rotation),
              rotationActive(p.rotationActive), n(p.n), wbapCenterWeight(p.wbapCenterWeight), rotated(p.rotated) {}
    };
    __global__ void WBAP(WBAPView plan, LocalRowSelection selection, DevicePeriodicBlocks vectors,
                         R::PairReadView<real> input, R::ArrayView<real> output, R::ArrayView<real> scratch,
                         DeviceCharacteristicView transform, R::ArrayView<const real> indicator, R::ArrayView<int> status,
                         index begin, index modes, real threshold, real epsilon)
    {
        const index components = output.width / plan.n, count = modes * components;
        const auto iBlock = index(blockIdx.x);
        for (index iWork = iBlock; iWork < selection.RowCount(); iWork += gridDim.x)
        {
            if (status(0, 0))
                return;
            const auto iCell = selection.RowAt(iWork);
            for (index i = threadIdx.x; i < output.width; i += blockDim.x)
                output(iCell, i) = input(iCell, i);
            __syncthreads();
            if (indicator.data && indicator(iCell, 0) < threshold)
                continue;
            // Six bounded scratch rows per active block, not per mesh cell.
            const index row = iBlock * 6;
            for (index i = threadIdx.x; i < count; i += blockDim.x)
            {
                scratch(row + 3, i) = plan.wbapCenterWeight;
                scratch(row + 4, i) = plan.wbapCenterWeight;
                scratch(row + 5, i) = 1;
            }
            __syncthreads();
            index boundaryOrdinal = 0;
            for (index entry = plan.offsets(iCell, 0); entry < plan.offsets(iCell + 1, 0); ++entry)
            {
                const index opposite = plan.neighbors(entry, 0);
                const bool mirror = opposite == UnInitIndex;
                if (mirror && !plan.boundaryFlags.MirrorsNext(iCell, boundaryOrdinal))
                    continue;
                const index neighbor = mirror ? iCell : opposite;
                const index face = plan.faces(entry, 0);
                for (index i = threadIdx.x; i < count; i += blockDim.x)
                {
                    const index mode = i % modes, component = i / modes;
                    scratch(row, i) = input(iCell, component * plan.n + begin + mode);
                    real value = 0;
                    for (index j = 0; j < plan.n; ++j)
                        value += plan.secondary(entry, j * plan.n + begin + mode) * input(neighbor, component * plan.n + j);
                    scratch(row + 1, i) = value;
                }
                __syncthreads();
                if (mirror || (plan.rotated && plan.rotationActive(entry, 0)))
                {
                    for (index i = threadIdx.x; i < count; i += blockDim.x)
                    {
                        const index mode = i % modes, component = i / modes, first = vectors.First(component);
                        real value = scratch(row + 1, i);
                        if (first >= 0)
                        {
                            value = 0;
                            for (index d = 0; d < 3; ++d)
                                value += scratch(row + 1, (first + d) * modes + mode) *
                                         (mirror ? plan.boundaryFlags.ReflectionEntry(face, component - first, d)
                                                 : plan.rotation(entry, d * 3 + component - first));
                        }
                        scratch(row + 2, i) = value;
                    }
                    __syncthreads();
                    for (index i = threadIdx.x; i < count; i += blockDim.x)
                        scratch(row + 1, i) = scratch(row + 2, i);
                    __syncthreads();
                }
                if (transform.count)
                {
                    for (index i = threadIdx.x; i < modes * transform.count; i += blockDim.x)
                    {
                        const index mode = i % modes, component = i / modes;
                        real value = 0;
                        for (index j = 0; j < transform.count; ++j)
                            value += scratch(row, (transform.first + j) * modes + mode) * transform.forward(face, j * transform.count + component);
                        scratch(row + 2, i) = value;
                    }
                    __syncthreads();
                    for (index i = threadIdx.x; i < modes * transform.count; i += blockDim.x)
                        scratch(row, transform.first * modes + i) = scratch(row + 2, i);
                    __syncthreads();
                    for (index i = threadIdx.x; i < modes * transform.count; i += blockDim.x)
                    {
                        const index mode = i % modes, component = i / modes;
                        real value = 0;
                        for (index j = 0; j < transform.count; ++j)
                            value += scratch(row + 1, (transform.first + j) * modes + mode) * transform.forward(face, j * transform.count + component);
                        scratch(row + 2, i) = value;
                    }
                    __syncthreads();
                    for (index i = threadIdx.x; i < modes * transform.count; i += blockDim.x)
                        scratch(row + 1, transform.first * modes + i) = scratch(row + 2, i);
                    __syncthreads();
                }
                for (index i = threadIdx.x; i < count; i += blockDim.x)
                    scratch(row + 2, i) = Math::WBAPBiway(scratch(row, i), scratch(row + 1, i));
                __syncthreads();
                if (transform.count)
                {
                    for (index i = threadIdx.x; i < modes * transform.count; i += blockDim.x)
                    {
                        const index mode = i % modes, component = i / modes;
                        real value = 0;
                        for (index j = 0; j < transform.count; ++j)
                            value += scratch(row + 2, (transform.first + j) * modes + mode) * transform.inverse(face, j * transform.count + component);
                        scratch(row + 1, i) = value;
                    }
                    __syncthreads();
                    for (index i = threadIdx.x; i < modes * transform.count; i += blockDim.x)
                        scratch(row + 2, transform.first * modes + i) = scratch(row + 1, i);
                    __syncthreads();
                }
                for (index i = threadIdx.x; i < count; i += blockDim.x)
                {
                    const index mode = i % modes, component = i / modes;
                    const real value = scratch(row + 2, i);
                    if (value == 0)
                    {
                        scratch(row + 5, i) = 0;
                        continue;
                    }
                    const real ratio = Math::WBAPClampedRatio(input(iCell, component * plan.n + begin + mode), value, epsilon);
                    const real r2 = ratio * ratio;
                    scratch(row + 3, i) += r2 * ratio;
                    scratch(row + 4, i) += r2 * r2;
                }
                __syncthreads();
            }
            for (index i = threadIdx.x; i < count; i += blockDim.x)
            {
                const index mode = i % modes, component = i / modes;
                const real v = scratch(row + 5, i);
                output(iCell, component * plan.n + begin + mode) =
                    v == 0 ? 0 : output(iCell, component * plan.n + begin + mode) * scratch(row + 3, i) / scratch(row + 4, i);
            }
            __syncthreads();
        }
    }
    // Publication copies logical owned entries, retaining allocation identity and
    // halo bindings. Future layout-specific coalescing/memcpyAsync comparisons
    // must preserve this device-status guard without a host status observation.
    // Physical memcpy is only equivalent for matching complete layouts/bytes;
    // it cannot blindly replace this conditional copy (plan 56, E3).
    __global__ void Commit(R::ArrayView<const real> input, R::ArrayView<real> output, R::ArrayView<const int> status)
    {
        if (status(0, 0))
            return;
        for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < output.rows * output.width; i += index(gridDim.x) * blockDim.x)
            output(i / output.width, i % output.width) = input(i / output.width, i % output.width);
    }
    void LaunchJacobi(R::ExecutionContext context, ReconstructionDeviceView plan, LocalRowSelection selection, DevicePeriodicBlocks blocks,
                      R::PairReadView<real> mean, R::PairReadView<real> input, R::ArrayView<const real> boundary, R::ArrayView<real> output, R::ArrayView<const int> status)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA, "CUDA Jacobi requires a CUDA context");
        R::ValidateViewDevices(context.device, plan, selection, blocks, mean, input, boundary, output, status);
        R::CheckKernelArgumentBudget<RawReconstructionSweepView, decltype(selection), decltype(blocks), decltype(mean),
                                     decltype(input), decltype(boundary), decltype(output), decltype(status),
                                     R::ArrayView<const real>, R::ArrayView<const real>>();
        if (!selection.RowCount())
            return;
        const GeneralSweepArguments args{context, plan, selection, blocks, mean, input, boundary, output, status, {}, {}};
        if (plan.quantized)
            LaunchStagedJacobi(context, plan, selection, blocks, mean, input, boundary, output, status, {}, ReconstructionSweepArithmetic::FP32Reference);
        else
            RunGeneralFP64(args);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA Jacobi launch failed");
    }
    void LaunchValidateJacobiResult(R::ExecutionContext context, LocalRowSelection selection,
                                    R::ArrayView<const real> output, R::ArrayView<int> status)
    {
        R::ValidateViewDevices(context.device, selection, output, status);
        if (selection.RowCount())
            ValidateJacobiResult<<<unsigned(std::min<index>(selection.RowCount(), 256)), 128, 0, ::DNDS::Runtime::CUDAStream(context)>>>(selection, output, status);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA Jacobi finite-result check failed");
    }
    void LaunchJacobiFullAccumulation(R::ExecutionContext context, ReconstructionDeviceView plan, LocalRowSelection selection,
                                      DevicePeriodicBlocks blocks, R::PairReadView<real> mean, R::PairReadView<real> input,
                                      R::ArrayView<const real> boundary, R::ArrayView<real> output, R::ArrayView<int> status, bool floatFloat)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && plan.quantized,
                              "full accumulation Jacobi requires a CUDA context and FP32 sweep maps");
#ifndef DNDS_USE_CCCL_COMPUTE
        DNDS_check_throw_info(!floatFloat, "float-float Jacobi requires DNDS_USE_CCCL_COMPUTE");
#endif
        R::ValidateViewDevices(context.device, plan, selection, blocks, mean, input, boundary, output, status);
        R::CheckKernelArgumentBudget<RawReconstructionSweepView, decltype(selection), decltype(blocks), decltype(mean),
                                     decltype(input), decltype(boundary), decltype(output), decltype(status),
                                     R::ArrayView<const real>, R::ArrayView<const real>>();
        if (!selection.RowCount())
            return;
        LaunchStagedJacobi(context, plan, selection, blocks, mean, input, boundary, output, status.ConstView(), {},
                           floatFloat ? ReconstructionSweepArithmetic::FP32FloatFloatAccumulation : ReconstructionSweepArithmetic::FP32FullAccumulation);
        LaunchValidateJacobiResult(context, selection, output.ConstView(), status);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "full accumulation CUDA Jacobi launch failed");
    }
    void LaunchJacobiMatrixShared(R::ExecutionContext context, ReconstructionDeviceView plan, LocalRowSelection selection,
                                  DevicePeriodicBlocks blocks, R::PairReadView<real> mean, R::PairReadView<real> input,
                                  R::ArrayView<const real> boundary, R::ArrayView<real> output, R::ArrayView<const int> status)
    {
        LaunchStagedJacobi(context, plan, selection, blocks, mean, input, boundary, output, status, {}, ReconstructionSweepArithmetic::FP64MatrixShared);
    }
    void LaunchLimitedJacobi(R::ExecutionContext context, ReconstructionDeviceView plan, LocalRowSelection selection,
                             DevicePeriodicBlocks blocks, R::PairReadView<real> mean, R::PairReadView<real> input,
                             R::ArrayView<const real> boundary, R::ArrayView<const real> target, R::ArrayView<const real> alpha,
                             R::ArrayView<real> output, R::ArrayView<int> status, bool pipeline, const ReconstructionSweepLaunch &options, ReconstructionSweepArithmetic arithmetic)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA, "CUDA limited Jacobi requires a CUDA context");
        R::ValidateViewDevices(context.device, plan, selection, blocks, mean, input, boundary, target, alpha, output, status);
        DNDS_check_throw_info(target.rows == output.rows && target.width == output.width && alpha.rows == output.rows && alpha.width == 1,
                              "CUDA limited Jacobi penalty/target shape mismatch");
        R::CheckKernelArgumentBudget<RawReconstructionSweepView, decltype(selection), decltype(blocks), decltype(mean), decltype(input),
                                     decltype(boundary), decltype(output), decltype(status), decltype(target), decltype(alpha)>();
        // A separate stream-ordered validation pass avoids a status read/write
        // race between cell blocks and prevents partial publication on error.
        if (alpha.rows)
            ValidatePenalty<<<unsigned(std::min<index>(256, (alpha.rows + 127) / 128)), 128, 0, ::DNDS::Runtime::CUDAStream(context)>>>(alpha, status);
        if (!selection.RowCount())
        {
            DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA limited Jacobi penalty validation failed");
            return;
        }
        if (pipeline)
            LaunchLimitedStagedJacobi(context, plan, selection, blocks, mean, input, boundary, output, status.ConstView(), target, alpha, options, arithmetic);
        else
            RunGeneralLimited({context, plan, selection, blocks, mean, input, boundary, output, status.ConstView(), target, alpha});
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA limited Jacobi launch failed");
    }
    void LaunchWBAP(R::ExecutionContext context, ReconstructionDeviceView plan, LocalRowSelection selection, DevicePeriodicBlocks blocks,
                    R::PairReadView<real> input, R::ArrayView<real> output, R::ArrayView<real> scratch, DeviceCharacteristicView transform,
                    R::ArrayView<const real> indicator, R::ArrayView<int> status, index begin, index modes, real threshold, index blocksCount)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA, "CUDA WBAP requires a CUDA context");
        R::ValidateViewDevices(context.device, plan, selection, blocks, input, output, scratch, transform, indicator, status);
        R::CheckKernelArgumentBudget<WBAPView, decltype(selection), decltype(blocks), decltype(input),
                                     decltype(output), decltype(scratch), decltype(transform), decltype(indicator),
                                     decltype(status), index, index, real, real>();
        const auto stream = ::DNDS::Runtime::CUDAStream(context);
        // Status persists through a queued segment; caller explicitly clears it
        // when recovering after an observed error. No host read per submission.
        if (indicator.rows)
            ValidateIndicator<<<unsigned(std::min<index>(256, (indicator.rows + 127) / 128)), 128, 0, stream>>>(indicator, status);
        if (selection.RowCount())
            WBAP<<<unsigned(blocksCount), 128, 0, stream>>>(WBAPView(plan), selection, blocks, input, output, scratch, transform, indicator, status, begin, modes, threshold, std::pow(verySmallReal, .25));
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA WBAP launch failed");
    }
    void LaunchCommit(R::ExecutionContext context, R::ArrayView<const real> input, R::ArrayView<real> output, R::ArrayView<const int> status)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA, "CUDA commit requires a CUDA context");
        R::ValidateViewDevices(context.device, input, output, status);
        R::CheckKernelArgumentBudget<decltype(input), decltype(output), decltype(status)>();
        // Investigate mapping and launch overhead by shape before selecting a
        // copy backend. No universal kernel-versus-memcpy speedup is assumed.
        if (!output.rows || !output.width)
            return;
        Commit<<<unsigned(std::min<index>(256, (output.rows * output.width + 255) / 256)), 256, 0, ::DNDS::Runtime::CUDAStream(context)>>>(input, output, status);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA reconstruction commit launch failed");
    }
}
