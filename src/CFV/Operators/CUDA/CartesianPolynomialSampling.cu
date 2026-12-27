#include "CFV/Detail/CartesianPolynomialSamplingKernels.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include <cuda_runtime.h>

namespace DNDS::CFV::Detail
{
    namespace R = Runtime;
    namespace
    {
        template <int dim, bool IdentityFrame>
        __global__ void Sample(const __grid_constant__ CartesianPolynomialSamplingView<dim> plan,
                               const __grid_constant__ SamplingField mean, const __grid_constant__ SamplingField coefficients,
                               const __grid_constant__ SamplingOutput output, int derivative)
        {
            for (index query = index(blockIdx.x) * blockDim.x + threadIdx.x; query < plan.cells.RowCount();
                 query += index(gridDim.x) * blockDim.x)
                plan.template Evaluate<IdentityFrame>(query, mean, coefficients, output, derivative);
        }

        template <int dim>
        void Launch(R::ExecutionContext context, CartesianPolynomialSamplingView<dim> plan, SamplingField mean,
                    SamplingField coefficients, SamplingOutput output, int derivative)
        {
            DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA, "Cartesian sampling requires a CUDA stream");
            R::ValidateViewDevices(context.device, plan, mean, coefficients, output);
            R::CheckKernelArgumentBudget<CartesianPolynomialSamplingView<dim>, SamplingField, SamplingField, SamplingOutput, int>();
            DNDS_check_throw_info(plan.basis.modes >= dim && plan.basis.modes <= 19 && derivative >= 0 &&
                                      derivative < plan.basis.availableDerivatives && plan.points.RowCount() == plan.cells.RowCount() &&
                                      (plan.outputRows.RowCount() ? plan.outputRows.RowCount() == plan.cells.RowCount()
                                                                  : !plan.cells.RowCount() || output.RowCount() == plan.cells.RowCount()) &&
                                      coefficients.owned.Width() == mean.owned.Width() * plan.basis.modes && output.Width() == mean.owned.Width(),
                                  "Cartesian sampling descriptor shape mismatch");
            if (!plan.cells.RowCount())
                return;
            const auto blocks = unsigned(std::min<index>((plan.cells.RowCount() + 127) / 128, 1024));
            const auto stream = R::CUDAStream(context);
            if (plan.basis.identityAxes)
                Sample<dim, true><<<blocks, 128, 0, stream>>>(plan, mean, coefficients, output, derivative);
            else
                Sample<dim, false><<<blocks, 128, 0, stream>>>(plan, mean, coefficients, output, derivative);
            DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "Cartesian polynomial sampling launch failed");
        }
    }

    void LaunchCartesianPolynomialSamples(R::ExecutionContext context, CartesianPolynomialSamplingView<2> plan,
                                          SamplingField mean, SamplingField coefficients, SamplingOutput output, int derivative)
    {
        Launch(context, plan, mean, coefficients, output, derivative);
    }
    void LaunchCartesianPolynomialSamples(R::ExecutionContext context, CartesianPolynomialSamplingView<3> plan,
                                          SamplingField mean, SamplingField coefficients, SamplingOutput output, int derivative)
    {
        Launch(context, plan, mean, coefficients, output, derivative);
    }
}
