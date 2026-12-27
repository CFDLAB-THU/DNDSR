#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "CFV/Detail/CharacteristicKernels.hpp"
#include <cuda_runtime.h>
#include <cmath>

namespace DNDS::CFV::Detail
{
    namespace R = Runtime;
    namespace
    {
        __global__ void ValidateCharacteristics(DeviceCharacteristicView transform, R::ArrayView<int> status)
        {
            for (index iFace = index(blockIdx.x) * blockDim.x + threadIdx.x; iFace < transform.forward.rows; iFace += index(gridDim.x) * blockDim.x)
                if (!CharacteristicPairValid(transform.forward, transform.inverse, iFace, transform.count))
                    atomicExch(&status(0, 0), 1);
        }
        template <size_t Width>
        __global__ void ValidateCartesianCharacteristics(DeviceCharacteristicView transform,
                                                         CartesianCharacteristicFacesView<Width> selection, R::ArrayView<int> status)
        {
            for (index cell = index(blockIdx.x) * blockDim.x + threadIdx.x; cell < selection.faces.RowCount(); cell += index(gridDim.x) * blockDim.x)
                if (selection.FirstInvalidFace(transform, cell) != UnInitIndex)
                    atomicExch(&status(0, 0), 1);
        }
    }
    void LaunchValidateCharacteristics(R::ExecutionContext context, DeviceCharacteristicView transform, R::ArrayView<int> status)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA, "queued characteristic validation requires CUDA");
        if (!transform.count)
            return;
        R::ValidateViewDevices(context.device, transform, status);
        DNDS_check_throw_info(transform.count > 0 && transform.count <= 64 && transform.first >= 0 &&
                                  transform.forward.rows == transform.inverse.rows && transform.forward.width == transform.count * transform.count &&
                                  transform.inverse.width == transform.forward.width && status.rows == 1 && status.width == 1,
                              "queued characteristic validation shape mismatch");
        R::CheckKernelArgumentBudget<DeviceCharacteristicView, R::ArrayView<int>>();
        if (!transform.forward.rows)
            return;
        ValidateCharacteristics<<<unsigned(std::min<index>(256, (transform.forward.rows + 127) / 128)), 128, 0,
                                  ::DNDS::Runtime::CUDAStream(context)>>>(transform, status);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "queued characteristic validation launch failed");
    }
    template <size_t Width>
    void LaunchValidateCharacteristics(R::ExecutionContext context, DeviceCharacteristicView transform,
                                       CartesianCharacteristicFacesView<Width> selection, R::ArrayView<int> status)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA, "queued characteristic validation requires CUDA");
        if (!transform.count)
            return;
        R::ValidateViewDevices(context.device, transform, selection, status);
        DNDS_check_throw_info(transform.count > 0 && transform.count <= 64 && transform.first >= 0 &&
                                  transform.forward.RowCount() == transform.inverse.RowCount() &&
                                  transform.forward.Width() == transform.count * transform.count &&
                                  transform.inverse.Width() == transform.forward.Width() && status.RowCount() == 1 && status.Width() == 1,
                              "queued Cartesian characteristic validation shape mismatch");
        R::CheckKernelArgumentBudget<DeviceCharacteristicView, CartesianCharacteristicFacesView<Width>, R::ArrayView<int>>();
        if (!selection.faces.RowCount())
            return;
        ValidateCartesianCharacteristics<<<unsigned(std::min<index>(256, (selection.faces.RowCount() + 127) / 128)), 128, 0,
                                           R::CUDAStream(context)>>>(transform, selection, status);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "queued Cartesian characteristic validation launch failed");
    }
    template void LaunchValidateCharacteristics(R::ExecutionContext, DeviceCharacteristicView, CartesianCharacteristicFacesView<2>, R::ArrayView<int>);
    template void LaunchValidateCharacteristics(R::ExecutionContext, DeviceCharacteristicView, CartesianCharacteristicFacesView<3>, R::ArrayView<int>);
}
