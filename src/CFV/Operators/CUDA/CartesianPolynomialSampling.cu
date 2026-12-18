#include "CFV/Detail/CartesianPolynomialSamplingKernels.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include <cuda_runtime.h>

namespace DNDS::CFV::Detail
{
    namespace R = Runtime;
    namespace
    {
        /// Point sampling needs cell keys only. Keep topology and reference
        /// rule arrays out of the CUDA launch descriptor, without copying or
        /// materializing cell metrics.
        template <int dim>
        struct SampleArguments
        {
            using Mesh = CartesianPointGeometryView<dim>;
            decltype(Mesh::cellKeys) keys;
            decltype(Mesh::root) root;
            unsigned height;
            index local;
            R::ArrayView<const Math::CartesianTaylorBasisParameters> parameters;
            R::ArrayView<const uint8_t> active;
            SamplingIndices cells, outputRows;
            SamplingFixedInput<3> points;
            SamplingField mean, coefficients;
            SamplingOutput output;
            int modes, derivatives;

            SampleArguments(const CartesianPolynomialSamplingView<dim> &plan, SamplingField means,
                            SamplingField reconstruction, SamplingOutput result)
                : keys(plan.basis.mesh.cellKeys), root(plan.basis.mesh.root), height(plan.basis.mesh.height),
                  local(plan.basis.mesh.localCells), parameters(plan.basis.parameters), active(plan.basis.active), cells(plan.cells),
                  outputRows(plan.outputRows), points(plan.points), mean(means), coefficients(reconstruction),
                  output(result), modes(plan.basis.modes), derivatives(plan.basis.availableDerivatives) {}

            DNDS_DEVICE_CALLABLE CartesianPolynomialSamplingView<dim> Expand() const
            {
                CartesianPolynomialSamplingView<dim> result;
                result.basis.mesh.cellKeys = keys;
                result.basis.mesh.root = root;
                result.basis.mesh.height = height;
                result.basis.mesh.localCells = local;
                result.basis.parameters = parameters;
                result.basis.active = active;
                result.basis.modes = modes;
                result.basis.availableDerivatives = derivatives;
                result.cells = cells;
                result.outputRows = outputRows;
                result.points = points;
                return result;
            }
        };

        template <int dim, bool IdentityFrame>
        __global__ void Sample(SampleArguments<dim> arguments, int derivative)
        {
            const auto plan = arguments.Expand();
            for (index query = index(blockIdx.x) * blockDim.x + threadIdx.x; query < plan.cells.RowCount();
                 query += index(gridDim.x) * blockDim.x)
                plan.template Evaluate<IdentityFrame>(query, arguments.mean, arguments.coefficients, arguments.output, derivative);
        }

        template <int dim>
        void Launch(R::ExecutionContext context, CartesianPolynomialSamplingView<dim> plan, SamplingField mean,
                    SamplingField coefficients, SamplingOutput output, int derivative)
        {
            DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA, "Cartesian sampling requires a CUDA stream");
            R::ValidateViewDevices(context.device, plan, mean, coefficients, output);
            R::CheckKernelArgumentBudget<SampleArguments<dim>, int>();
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
            const SampleArguments<dim> arguments(plan, mean, coefficients, output);
            if (plan.basis.identityAxes)
                Sample<dim, true><<<blocks, 128, 0, stream>>>(arguments, derivative);
            else
                Sample<dim, false><<<blocks, 128, 0, stream>>>(arguments, derivative);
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
