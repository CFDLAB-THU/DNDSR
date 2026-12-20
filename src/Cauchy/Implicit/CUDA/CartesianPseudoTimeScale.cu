#include "Cauchy/Implicit/CartesianPseudoTimeScaleKernels.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "DNDS/Runtime/Storage/Metadata.hpp"
#include <cuda_runtime.h>

namespace DNDS::Cauchy::Detail
{
    namespace
    {
        template <int dim>
        __global__ void ScaleRows(const CartesianPseudoTimeScaleView<dim> *request)
        {
            for (index row = index(blockIdx.x) * blockDim.x + threadIdx.x;
                 row < request->output.RowCount(); row += index(gridDim.x) * blockDim.x)
                request->Run(row);
        }
        template <int dim>
        void Launch(Runtime::ExecutionContext context, const CartesianPseudoTimeScaleView<dim> &request)
        {
            if (!request.output.RowCount())
                return;
            // One transient descriptor avoids the device argument limit. It
            // contains borrowed views only, never per-cell geometry payload.
            auto owner = Runtime::MetadataBuffer<CartesianPseudoTimeScaleView<dim>>({request}).CopyTo(context.device, context);
            const auto read = owner.Read(context);
            const unsigned blocks = unsigned(std::min<index>((request.output.RowCount() + 127) / 128, 1024));
            ScaleRows<dim><<<blocks, 128, 0, Runtime::CUDAStream(context)>>>(read.template View<CartesianPseudoTimeScaleView<dim>>().data);
            DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "Cartesian pseudo-time smoothing launch failed");
            Runtime::Completion::Record(context).Wait();
        }
    }
    void LaunchCartesianPseudoTimeScale(Runtime::ExecutionContext context, const CartesianPseudoTimeScaleView<2> &request) { Launch(context, request); }
    void LaunchCartesianPseudoTimeScale(Runtime::ExecutionContext context, const CartesianPseudoTimeScaleView<3> &request) { Launch(context, request); }
}
