#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "CFV/Detail/LimitedVRKernels.hpp"
#include "CFV/Math/LimitedVRStencil.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include <cuda_runtime.h>

namespace DNDS::CFV::Detail
{
    namespace R = Runtime;
    namespace
    {
        template <class Stencil>
        __global__ void BuildLimitedVRSeedsKernel(Stencil stencil, LocalRowSelection selection, LVRField scalars, LVRField gates,
                                                  LVRInput previous, LVROutput output, LimitedVRKernelParameters settings)
        {
            for (index iWork = index(blockIdx.x) * blockDim.x + threadIdx.x; iWork < selection.RowCount(); iWork += index(gridDim.x) * blockDim.x)
                Math::BuildLimitedVRSeedCell(stencil, scalars, gates, previous, output, settings, selection.RowAt(iWork));
        }
        template <class Stencil>
        __global__ void LimitedVRMaximumKernel(Stencil stencil, LocalRowSelection selection, LVRField input, LVROutput output,
                                               std::array<bool, 4> active, bool excludeBoundary, bool saturatedOnly, std::array<real, 4> caps, LVRInput base, unsigned mergeMask)
        {
            for (index iWork = index(blockIdx.x) * blockDim.x + threadIdx.x; iWork < selection.RowCount(); iWork += index(gridDim.x) * blockDim.x)
                Math::LimitedVRMaximumCell(stencil, input, output, selection.RowAt(iWork), active, excludeBoundary, saturatedOnly, caps, base, mergeMask);
        }
        template <class Stencil>
        __global__ void PublishLimitedVRMaximumKernel(Stencil stencil, LocalRowSelection selection,
                                                      LVRField input, LVRHistory history,
                                                      LVRPenalty penalty, std::array<bool, 4> active,
                                                      bool excludeBoundary, bool saturatedOnly,
                                                      std::array<real, 4> caps, LVRInput base,
                                                      unsigned mergeMask, LimitedVRTemporalUpdate update)
        {
            for (index iWork = index(blockIdx.x) * blockDim.x + threadIdx.x; iWork < selection.RowCount(); iWork += index(gridDim.x) * blockDim.x)
            {
                const index cell = selection.RowAt(iWork);
                if (!stencil.IsActive(cell))
                    continue;
                penalty(cell, 0) = Math::PublishLimitedVRMaximumCell(stencil, input, history, cell, active,
                                                                     excludeBoundary, saturatedOnly, caps, base, mergeMask, update);
            }
        }
        template <class Stencil>
        void ValidateOutput(Stencil stencil, LVROutput output)
        {
            DNDS_check_throw_info(stencil.OwnedCells() == output.RowCount() && (output.Width() == 3 || output.Width() == 4),
                                  "LVR kernel stencil/output shape differs");
        }
        void ValidateInput(LVRField input, index rows, index width)
        {
            DNDS_check_throw_info(input.owned.RowCount() == rows && input.owned.Width() == width && (!input.ghost.RowCount() || input.ghost.Width() == width),
                                  "LVR kernel input shape differs");
        }
        unsigned Blocks(index rows) { return unsigned(std::min<index>((rows + 127) / 128, 1024)); }
    }
    template <class Stencil>
    void LaunchLimitedVRSeeds(R::ExecutionContext context, Stencil stencil, LocalRowSelection selection,
                              LVRField scalars, LVRField gates, LVRInput previous, LVROutput output, LimitedVRKernelParameters settings)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA, "CUDA LVR seeds require a CUDA context");
        R::ValidateViewDevices(context.device, stencil, selection, scalars, gates, previous, output);
        ValidateOutput(stencil, output);
        ValidateInput(scalars, output.RowCount(), 2);
        ValidateInput(gates, output.RowCount(), output.Width());
        DNDS_check_throw_info(previous.RowCount() == output.RowCount() && previous.Width() + 1 == output.Width(), "LVR previous seed shape differs");
        R::CheckKernelArgumentBudget<Stencil, LocalRowSelection, LVRField, LVRField, LVRInput, LVROutput, LimitedVRKernelParameters>();
        if (!selection.RowCount())
            return;
        BuildLimitedVRSeedsKernel<<<Blocks(selection.RowCount()), 128, 0, ::DNDS::Runtime::CUDAStream(context)>>>(stencil, selection, scalars, gates, previous, output, settings);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA LVR seed launch failed");
    }
    template <class Stencil>
    void LaunchLimitedVRMaximum(R::ExecutionContext context, Stencil stencil, LocalRowSelection selection,
                                LVRField input, LVROutput output, std::array<bool, 4> active, bool excludeBoundary,
                                bool saturatedOnly, std::array<real, 4> caps, LVRInput base, unsigned mergeMask)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA, "CUDA LVR maximum requires a CUDA context");
        R::ValidateViewDevices(context.device, stencil, selection, input, output, base);
        ValidateOutput(stencil, output);
        ValidateInput(input, output.RowCount(), output.Width());
        R::CheckKernelArgumentBudget<Stencil, LocalRowSelection, LVRField, LVROutput, std::array<bool, 4>, bool, bool, std::array<real, 4>, LVRInput, unsigned>();
        if (!selection.RowCount())
            return;
        LimitedVRMaximumKernel<<<Blocks(selection.RowCount()), 128, 0, ::DNDS::Runtime::CUDAStream(context)>>>(stencil, selection, input, output, active, excludeBoundary, saturatedOnly, caps, base, mergeMask);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA LVR maximum launch failed");
    }
    template <class Stencil>
    void LaunchPublishLimitedVRMaximum(R::ExecutionContext context, Stencil stencil,
                                       LocalRowSelection selection, LVRField input,
                                       std::array<bool, 4> active, bool excludeBoundary, bool saturatedOnly,
                                       std::array<real, 4> caps, LVRInput base, unsigned mergeMask,
                                       LVRHistory history, LVRPenalty penalty, LimitedVRTemporalUpdate update)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA, "CUDA terminal LVR maximum requires a CUDA context");
        R::ValidateViewDevices(context.device, stencil, selection, input, base, history, penalty);
        const index cells = penalty.RowCount();
        const index width = input.owned.Width();
        ValidateInput(input, cells, width);
        DNDS_check_throw_info((width == 3 || width == 4) && stencil.OwnedCells() == cells &&
                                  history.RowCount() == cells && history.Width() + 1 == width,
                              "CUDA terminal LVR publication shape differs");
        R::CheckKernelArgumentBudget<Stencil, LocalRowSelection, LVRField, LVRHistory,
                                     LVRPenalty, std::array<bool, 4>, bool, bool, std::array<real, 4>, LVRInput,
                                     unsigned, LimitedVRTemporalUpdate>();
        if (!selection.RowCount())
            return;
        PublishLimitedVRMaximumKernel<<<Blocks(selection.RowCount()), 128, 0,
                                        ::DNDS::Runtime::CUDAStream(context)>>>(stencil, selection, input,
                                                                                history, penalty, active,
                                                                                excludeBoundary, saturatedOnly,
                                                                                caps, base, mergeMask, update);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA terminal LVR maximum launch failed");
    }
    template void LaunchLimitedVRSeeds(R::ExecutionContext, LimitedVRStencilView, LocalRowSelection, LVRField, LVRField, LVRInput, LVROutput, LimitedVRKernelParameters);
    template void LaunchLimitedVRSeeds(R::ExecutionContext, CartesianLimitedVRStencilView, LocalRowSelection, LVRField, LVRField, LVRInput, LVROutput, LimitedVRKernelParameters);
    template void LaunchLimitedVRMaximum(R::ExecutionContext, LimitedVRStencilView, LocalRowSelection, LVRField, LVROutput, std::array<bool, 4>, bool, bool, std::array<real, 4>, LVRInput, unsigned);
    template void LaunchLimitedVRMaximum(R::ExecutionContext, CartesianLimitedVRStencilView, LocalRowSelection, LVRField, LVROutput, std::array<bool, 4>, bool, bool, std::array<real, 4>, LVRInput, unsigned);
    template void LaunchPublishLimitedVRMaximum(R::ExecutionContext, LimitedVRStencilView, LocalRowSelection, LVRField, std::array<bool, 4>, bool, bool, std::array<real, 4>, LVRInput, unsigned, LVRHistory, LVRPenalty, LimitedVRTemporalUpdate);
    template void LaunchPublishLimitedVRMaximum(R::ExecutionContext, CartesianLimitedVRStencilView, LocalRowSelection, LVRField, std::array<bool, 4>, bool, bool, std::array<real, 4>, LVRInput, unsigned, LVRHistory, LVRPenalty, LimitedVRTemporalUpdate);
}
