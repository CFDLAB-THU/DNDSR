#include "CFV/Detail/CartesianLinearKernels.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include <cuda_runtime.h>

namespace DNDS::CFV::Detail
{
    namespace R = Runtime;
    namespace
    {
        /// The immutable placed plan owns the same descriptor used by
        /// sweeps. Only current operands cross the launch ABI, even for the
        /// parameterized radial row. No upload or metric copy per operation.
        template <int dim>
        struct Arguments
        {
            R::ArrayView<const CartesianReconstructionLaunchView<dim>> descriptor;
            R::PairReadView<real> input;
            R::ArrayView<const real> rhs, boundary;
            R::ArrayView<real> output;
            index components, nq;
            explicit Arguments(const CartesianLinearView<dim> &v)
                : descriptor(v.launchDescriptor), input(v.input), rhs(v.rhs), boundary(v.boundary),
                  output(v.output), components(v.components), nq(v.nq) {}
            DNDS_DEVICE_CALLABLE CartesianLinearView<dim> Expand() const
            {
                const auto &shared = descriptor(0, 0);
                CartesianLinearView<dim> v;
                v.geometry = shared.geometry;
                v.bank = shared.bank;
                v.boundaryFaces = shared.boundaryFaces;
                v.radialParameters = shared.radialParameters;
                v.radialBoundaryWeights = shared.radialBoundaryWeights;
                v.input = input;
                v.rhs = rhs;
                v.boundary = boundary;
                v.output = output;
                v.components = components;
                v.nq = nq;
                return v;
            }
        };
        template <int dim, CartesianLinearOperation operation>
        __global__ void Evaluate(Arguments<dim> arguments, R::ArrayView<int> status)
        {
            const auto view = arguments.Expand();
            for (index row = index(blockIdx.x) * blockDim.x + threadIdx.x; row < view.geometry.mesh.ownedCells; row += index(gridDim.x) * blockDim.x)
                if (!view.template Evaluate<operation>(row))
                    atomicExch(&status(0, 0), 1);
        }
        template <int dim>
        void Launch(R::ExecutionContext context, CartesianLinearView<dim> view, CartesianLinearOperation operation, R::ArrayView<int> status)
        {
            DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA, "Cartesian linear operation requires a CUDA stream");
            view.geometry.mesh.ValidateDevice(context.device);
            view.geometry.activeFaces.ValidateDevice(context.device);
            view.bank.ValidateDevice(context.device);
            R::ValidateViewDevices(context.device, view.boundaryFaces, view.input, view.rhs, view.boundary, view.output,
                                   view.radialParameters, view.radialBoundaryWeights, view.geometry.faceRule, view.launchDescriptor, status);
            DNDS_check_throw_info(view.launchDescriptor.RowCount() == 1 && view.launchDescriptor.Width() == 1,
                                  "Cartesian linear operation requires its retained launch descriptor");
            R::CheckKernelArgumentBudget<Arguments<dim>, decltype(status)>();
            const auto stream = R::CUDAStream(context);
            DNDS_check_throw_info(cudaMemsetAsync(status.data, 0, sizeof(int), stream) == cudaSuccess, "Cartesian linear status initialization failed");
            if (!view.geometry.mesh.ownedCells)
                return;
            const auto blocks = unsigned(std::min<index>(1024, (view.geometry.mesh.ownedCells + 127) / 128));
            const Arguments<dim> arguments(view);
            switch (operation)
            {
            case CartesianLinearOperation::Apply:
                Evaluate<dim, CartesianLinearOperation::Apply><<<blocks, 128, 0, stream>>>(arguments, status);
                break;
            case CartesianLinearOperation::RightHandSide:
                Evaluate<dim, CartesianLinearOperation::RightHandSide><<<blocks, 128, 0, stream>>>(arguments, status);
                break;
            case CartesianLinearOperation::Residual:
                Evaluate<dim, CartesianLinearOperation::Residual><<<blocks, 128, 0, stream>>>(arguments, status);
                break;
            case CartesianLinearOperation::Inverse:
                Evaluate<dim, CartesianLinearOperation::Inverse><<<blocks, 128, 0, stream>>>(arguments, status);
                break;
            }
            DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "Cartesian linear operation launch failed");
        }
    }
    void LaunchCartesianLinear(R::ExecutionContext context, CartesianLinearView<2> view, CartesianLinearOperation operation, R::ArrayView<int> status)
    {
        Launch(context, view, operation, status);
    }
    void LaunchCartesianLinear(R::ExecutionContext context, CartesianLinearView<3> view, CartesianLinearOperation operation, R::ArrayView<int> status)
    {
        Launch(context, view, operation, status);
    }
}
