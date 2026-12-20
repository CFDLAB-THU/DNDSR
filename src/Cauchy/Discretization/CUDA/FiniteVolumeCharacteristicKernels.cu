#include "Cauchy/Discretization/GradientStencilGeometry.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeCharacteristicKernels.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include "DNDS/Algebra/CUDA/CountRows.cuh"
#include <cuda_runtime.h>

namespace DNDS::Cauchy::CUDA
{
    namespace R = Runtime;
    namespace
    {
        using Means = R::PairReadView<real, R::AccessBoundsChecks, R::TableRows>;
        using Status = R::ArrayView<NumericalStatus, R::AccessBoundsChecks, R::FixedRows<1>>;
        using Flags = R::ArrayView<int, R::AccessBoundsChecks, R::FixedRows<1>>;
        __device__ FlowState Load(Means mean, index iCell)
        {
            FlowState value{};
            for (int j = 0; j < 5; ++j)
                value[j] = mean(iCell, j);
            return value;
        }
        template <class Stencil>
        __global__ void Characteristics(CharacteristicGeometryT<Stencil> geometry, Means mean, PerfectGas gas,
                                        CharacteristicOutput forward, CharacteristicOutput inverse, Status status, Flags fallback,
                                        bool checkInverse)
        {
            const auto &stencil = geometry.stencil(0, 0);
            for (index iFace = index(blockIdx.x) * blockDim.x + threadIdx.x; iFace < status.RowCount(); iFace += index(gridDim.x) * blockDim.x)
            {
                if (forward.RowCount())
                    for (int j = 0; j < 25; ++j)
                        forward(iFace, j) = inverse(iFace, j) = (j % 6 == 0);
                status(iFace, 0) = {};
                fallback(iFace, 0) = 0;
                if (!GradientCharacteristicFaceUsed(stencil, iFace))
                    continue;
                const auto parents = stencil.topology.FaceCells(iFace);
                const int side = stencil.EvaluationSide(iFace);
                const index own = parents[side], other = parents[1 - side];
                const auto left = Load(mean, own);
                auto right = other == UnInitIndex ? left : Load(mean, other);
                const bool mirror = other == UnInitIndex && stencil.MirrorsBoundary(iFace);
                if (mirror || (other != UnInitIndex && stencil.metric.periodic.Rotates(iFace)))
                {
                    const auto rotation = mirror ? GradientBoundaryReflection(stencil, iFace) : stencil.metric.periodic.OtherRotation(iFace, side);
                    const auto original = right;
                    for (int i = 0; i < 3; ++i)
                    {
                        right[1 + i] = 0;
                        for (int j = 0; j < 3; ++j)
                            right[1 + i] += rotation(i, j) * original[1 + j];
                    }
                }
                const auto direction = stencil.FluxFaceNormal(iFace, side);
                const Vector3 normal{direction[0], direction[1], direction[2]};
                const auto result = TryPerfectGasCharacteristics(gas, left, right, normal, checkInverse);
                status(iFace, 0) = result.status.At(-1, iFace);
                if (!result)
                    continue;
                fallback(iFace, 0) = result.value.componentwiseFallback;
                if (forward.RowCount())
                    for (int j = 0; j < 25; ++j)
                    {
                        forward(iFace, j) = result.value.forward[j];
                        inverse(iFace, j) = result.value.inverse[j];
                    }
            }
        }
    }
    namespace
    {
        using Count = R::ArrayView<index, R::AccessBoundsChecks, R::FixedRows<1>>;
    }
    void ReduceCharacteristicFallbacks(R::ExecutionContext context,
                                       R::ArrayView<const int, R::AccessBoundsChecks, R::FixedRows<1>> flags,
                                       Count partial, Count result)
    {
        R::ValidateViewDevices(context.device, flags, partial, result);
        const index blocks = std::max<index>(1, std::min<index>(256, (flags.RowCount() + 127) / 128));
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && partial.RowCount() == blocks && result.RowCount() == 1,
                              "characteristic fallback reduction scratch differs");
        const auto stream = ::DNDS::Runtime::CUDAStream(context);
        Algebra::CUDA::CountRows<128, false><<<unsigned(blocks), 128, 0, stream>>>(flags, partial);
        Algebra::CUDA::CountRows<128, false><<<1, 128, 0, stream>>>(partial.ConstView(), result);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "characteristic fallback reduction launch failed");
    }
    template <class Stencil>
    void PrepareFaceCharacteristicMatrices(R::ExecutionContext context, CharacteristicGeometryT<Stencil> geometry, Means mean,
                                           PerfectGas gas, CharacteristicOutput forward, CharacteristicOutput inverse, Status status, Flags fallback,
                                           bool checkInverse)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA, "CUDA characteristics require a CUDA context");
        gas.Validate();
        R::ValidateViewDevices(context.device, geometry, mean, forward, inverse, status, fallback);
        DNDS_check_throw_info(mean.owned.kind == R::RowLayoutKind::Table && mean.owned.Width() >= 5 && mean.owned.Width() <= 7 &&
                                  (!mean.ghost.RowCount() || (mean.ghost.kind == R::RowLayoutKind::Table && mean.ghost.Width() == mean.owned.Width())) &&
                                  forward.kind == R::RowLayoutKind::Table && inverse.kind == R::RowLayoutKind::Table &&
                                  forward.Width() == 25 && inverse.Width() == 25 && forward.RowCount() == status.RowCount() && inverse.RowCount() == status.RowCount() &&
                                  geometry.stencil.RowCount() == 1 && fallback.RowCount() == status.RowCount(),
                              "CUDA characteristic field/geometry shape differs");
        R::CheckKernelArgumentBudget<CharacteristicGeometryT<Stencil>, Means, PerfectGas, CharacteristicOutput, CharacteristicOutput, Status, Flags, bool>();
        if (!status.RowCount())
            return;
        Characteristics<<<unsigned(std::min<index>(256, (status.RowCount() + 127) / 128)), 128, 0, ::DNDS::Runtime::CUDAStream(context)>>>(
            geometry, mean, gas, forward, inverse, status, fallback, checkInverse);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA characteristic producer launch failed");
    }
#define DNDS_INSTANTIATE_CHARACTERISTICS(Stencil) \
    template void PrepareFaceCharacteristicMatrices(R::ExecutionContext, CharacteristicGeometryT<Stencil>, Means, PerfectGas, CharacteristicOutput, CharacteristicOutput, Status, Flags, bool);
    DNDS_INSTANTIATE_CHARACTERISTICS(FiniteVolumeStencilView)
    DNDS_INSTANTIATE_CHARACTERISTICS(CartesianFiniteVolumeStencilView<2>)
    DNDS_INSTANTIATE_CHARACTERISTICS(CartesianFiniteVolumeStencilView<3>)
#undef DNDS_INSTANTIATE_CHARACTERISTICS

}
