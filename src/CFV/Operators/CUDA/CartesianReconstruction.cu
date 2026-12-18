#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include "CFV/Detail/CartesianReconstructionKernels.hpp"
#include "CFV/Operators/CUDA/CartesianReconstructionStaged.cuh"
#include "CFV/Operators/CUDA/CartesianRegularJacobi.cuh"
#include <cuda_runtime.h>

namespace DNDS::CFV::Detail
{
    namespace R = Runtime;
    namespace
    {
        /// The retained plan descriptor pins topology, shared maps and radial
        /// recipes. Only operation-varying arrays cross the kernel boundary.
        template <int dim>
        struct SweepArguments
        {
            R::ArrayView<const CartesianReconstructionLaunchView<dim>> descriptor;
            R::ArrayView<const index> selected;
            R::PairReadView<real> mean, coefficients;
            R::ArrayView<const real> boundary, target, alpha;
            R::ArrayView<real> output;
            index components, count;
            real relaxation;
            bool all, resetStatus, coreFirst, core, limited, quantizedSweepMaps;

            explicit SweepArguments(const CartesianReconstructionKernelView<dim> &v)
                : descriptor(v.launchDescriptor), selected(v.selected), mean(v.mean), coefficients(v.coefficients),
                  boundary(v.boundary), target(v.target), alpha(v.alpha), output(v.output),
                  components(v.components), count(v.count), relaxation(v.relaxation), all(v.all),
                  resetStatus(v.resetStatus), coreFirst(v.coreFirst), core(v.core), limited(v.limited),
                  quantizedSweepMaps(v.quantizedSweepMaps) {}

            DNDS_DEVICE_CALLABLE CartesianReconstructionKernelView<dim> Expand() const
            {
                const auto &fixed = descriptor(0, 0);
                CartesianReconstructionKernelView<dim> v;
                v.geometry = fixed.geometry;
                v.bank = fixed.bank;
                v.sweep = fixed.sweep;
                v.boundaryFaces = fixed.boundaryFaces;
                v.basis = fixed.basis;
                v.radialParameters = fixed.radialParameters;
                v.radialBoundaryWeights = fixed.radialBoundaryWeights;
                v.workers = fixed.workers;
                v.coreFirstPosition = fixed.coreFirstPosition;
                v.coreCount = fixed.coreCount;
                v.selected = selected;
                v.mean = mean;
                v.coefficients = coefficients;
                v.boundary = boundary;
                v.target = target;
                v.alpha = alpha;
                v.output = output;
                v.components = components;
                v.count = count;
                v.relaxation = relaxation;
                v.all = all;
                v.resetStatus = resetStatus;
                v.coreFirst = coreFirst;
                v.core = core;
                v.limited = limited;
                v.quantizedSweepMaps = quantizedSweepMaps;
                return v;
            }
        };

        template <int dim>
        struct SampleArguments
        {
            using Mesh = Geom::Cartesian::CartesianMeshKernelView<dim>;
            decltype(Mesh::cellKeys) keys;
            decltype(Mesh::root) root;
            unsigned height;
            index local;
            R::ArrayView<const Math::CartesianTaylorBasisParameters> basis;
            R::ArrayView<const uint8_t> active;
            R::PairReadView<real> mean, coefficients;
            R::ArrayView<real> output;
            index components;
            bool axisymmetric;
            explicit SampleArguments(const CartesianReconstructionKernelView<dim> &v)
                : keys(v.geometry.mesh.cellKeys), root(v.geometry.mesh.root), height(v.geometry.mesh.height),
                  local(v.geometry.mesh.localCells), basis(v.basis), active(v.sampleActive), mean(v.mean), coefficients(v.coefficients),
                  output(v.output), components(v.components), axisymmetric(v.geometry.axisymmetric) {}
            DNDS_DEVICE_CALLABLE CartesianReconstructionKernelView<dim> Expand() const
            {
                CartesianReconstructionKernelView<dim> v;
                v.geometry.mesh.cellKeys = keys;
                v.geometry.mesh.root = root;
                v.geometry.mesh.height = height;
                v.geometry.mesh.localCells = local;
                v.geometry.axisymmetric = axisymmetric;
                v.basis = basis;
                v.sampleActive = active;
                v.mean = mean;
                v.coefficients = coefficients;
                v.output = output;
                v.components = components;
                return v;
            }
        };

        __global__ void ValidatePenalty(R::ArrayView<const uint8_t> active, R::ArrayView<const real> target, R::ArrayView<const real> alpha, R::ArrayView<int> status)
        {
            for (index cell = index(blockIdx.x) * blockDim.x + threadIdx.x; cell < target.RowCount(); cell += index(gridDim.x) * blockDim.x)
                if (active(cell, 0) && !CartesianPenaltyValid(target, alpha, cell))
                    atomicExch(&status(0, 0), 1);
        }
        __global__ void CommitActive(R::ArrayView<const uint8_t> active, R::ArrayView<const real> input,
                                     R::ArrayView<real> output, R::ArrayView<const int> status)
        {
            if (status(0, 0))
                return;
            const index width = output.Width();
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < output.RowCount() * width; i += index(gridDim.x) * blockDim.x)
            {
                if (!active.data && input.kind == R::RowLayoutKind::Table && output.kind == R::RowLayoutKind::Table &&
                    input.stride == width && output.stride == width)
                    output.data[i] = input.data[i];
                else if (!active.data || active(i / width, 0))
                    output(i / width, i % width) = input(i / width, i % width);
            }
        }
        template <int dim, bool Ordered, bool Limited, class Compute = real, bool FullAccumulation = false>
        __global__ void Sweep(SweepArguments<dim> arguments, R::ArrayView<int> status)
        {
            const auto view = arguments.Expand();
            // Earlier core failure leaves the entire sweep unusable. A stream
            // dependency makes that status visible before dependent execution.
            if constexpr (Ordered || Limited)
                if ((Limited || !view.resetStatus) && atomicAdd(&status(0, 0), 0))
                    return;
            // For SOR one thread processes one immutable logical worker at a
            // time. CUDA block dimensions do not change the mathematical order.
            for (index row = index(blockIdx.x) * blockDim.x + threadIdx.x; row < view.count; row += index(gridDim.x) * blockDim.x)
                if (!view.template Sweep<Ordered, Limited, Compute, FullAccumulation>(row))
                    atomicExch(&status(0, 0), 1);
        }
        template <int dim, bool IdentityFrame>
        __global__ void Sample(SampleArguments<dim> arguments, R::ArrayView<const index> cells,
                               R::ArrayView<const real> points, int derivative, R::ArrayView<int> status)
        {
            const auto view = arguments.Expand();
            for (index row = index(blockIdx.x) * blockDim.x + threadIdx.x; row < cells.RowCount(); row += index(gridDim.x) * blockDim.x)
                if (!view.template Sample<IdentityFrame>(row, cells, points, derivative))
                    atomicExch(&status(0, 0), 1);
        }
        template <int dim>
        bool LaunchCooperative(R::ExecutionContext context, const CartesianReconstructionKernelView<dim> &view,
                               R::ArrayView<int> status)
        {
            using K = ReconstructionDeviceKernel;
            if (view.sor)
            {
                DNDS_check_throw_info(view.kernel == K::FP64, "ordered Cartesian SOR requires its FP64 worker kernel");
                return false;
            }
            if (view.kernel == K::FP64)
                return CartesianRegular::Launch(context, view, status, false);
            const auto arguments = SweepArguments<dim>(view);
            const auto launch = [&](auto scalar, auto warp, auto tensor, auto tf32, auto pipeline, auto full)
            {
                CartesianStaged::Launch<dim, decltype(scalar), decltype(warp)::value, decltype(tensor)::value,
                                        decltype(tf32)::value, decltype(pipeline)::value, decltype(full)::value>(context, view, arguments, status);
            };
            const auto no = std::false_type{};
            const auto yes = std::true_type{};
            if (IsV2Sweep(view.kernel))
            {
                const auto compact = [](auto values)
                { return !values.rows || (values.kind == R::RowLayoutKind::Table && values.stride == values.width && !values.offsets && !values.sizes); };
                const bool eligible = view.components >= 4 && view.components <= 7 && !view.sweep.triangle &&
                                      !view.quantizedSweepMaps && (!view.limited || view.bank.modes >= 5) &&
                                      compact(view.mean.owned) && compact(view.mean.ghost) && compact(view.coefficients.owned) &&
                                      compact(view.coefficients.ghost) && compact(view.output) && compact(view.target) && compact(view.alpha) && compact(view.boundary);
                DNDS_check_throw_info(eligible || view.kernel == K::FP64V2,
                                      "forced Cartesian V2 needs compact C4..7 fields and full inverse; limited V2 needs M5 or higher");
                if (!eligible)
                    return false; // The automatic selector retains its documented generic fallback.
                const bool available = FP64TensorCoreAvailable(context.device);
                const bool preferM5 = (!view.sweep.matrices32.data || view.components == 7) && !(view.limited && view.components == 6);
                const bool mma = view.kernel == K::FP64V2MMA || (view.kernel == K::FP64V2 &&
                                                                 view.bank.modes >= 5 && (view.bank.modes != 5 || preferM5) && available);
                DNDS_check_throw_info(!mma || (view.bank.modes >= 5 && available), "Cartesian V2 MMA needs supported FP64 tensor hardware");
                if (CartesianRegular::Launch(context, view, status, mma))
                    return true;
                if (mma)
                    launch(real(0), yes, yes, no, no, no);
                else
                    launch(real(0), yes, no, no, no, no);
                return true;
            }
            switch (view.kernel)
            {
            case K::FP64Pipelined:
                launch(real(0), no, no, no, yes, no);
                return true;
            case K::FP64MatrixShared:
                launch(real(0), no, no, no, no, no);
                return true;
            case K::FP64TensorCoreAsync:
                DNDS_check_throw_info(FP64TensorCoreAvailable(context.device), "Cartesian FP64 tensor sweep needs supported hardware");
                launch(real(0), yes, yes, no, yes, no);
                return true;
            case K::TF32TensorCore:
                DNDS_check_throw_info(TF32TensorCoreAvailable(context.device), "Cartesian TF32 sweep needs supported hardware");
                launch(real(0), yes, yes, yes, no, no);
                return true;
            case K::TF32Pipelined:
                DNDS_check_throw_info(TF32TensorCoreAvailable(context.device), "Cartesian TF32 sweep needs supported hardware");
                launch(float(0), yes, yes, yes, yes, yes);
                return true;
            case K::FP32Pipelined:
                launch(float(0), no, no, no, yes, yes);
                return true;
#ifdef DNDS_USE_CCCL_COMPUTE
            case K::FloatFloatPipelined:
                launch(DNDS::Math::real_f32f32(0), no, no, no, yes, yes);
                return true;
#endif
            default:
                return false;
            }
        }
        template <int dim>
        void LaunchSweep(R::ExecutionContext context, const CartesianReconstructionKernelView<dim> &view, R::ArrayView<int> status)
        {
            R::CheckKernelArgumentBudget<SweepArguments<dim>, decltype(status)>();
            view.launchDescriptor.ValidateDevice(context.device);
            DNDS_check_throw_info(view.launchDescriptor.RowCount() == 1 && view.launchDescriptor.Width() == 1 && view.launchDescriptor.data,
                                  "Cartesian sweep requires its retained immutable launch descriptor");
            const auto stream = R::CUDAStream(context);
            if (view.resetStatus)
                DNDS_check_throw_info(cudaMemsetAsync(status.data, 0, sizeof(int), stream) == cudaSuccess, "Cartesian status initialization failed");
            if (view.limited && view.target.RowCount())
            {
                R::CheckKernelArgumentBudget<decltype(view.geometry.activeFaces.active), decltype(view.target), decltype(view.alpha), decltype(status)>();
                ValidatePenalty<<<unsigned(std::min<index>(256, (view.target.RowCount() + 127) / 128)), 128, 0, stream>>>(view.geometry.activeFaces.active, view.target, view.alpha, status);
            }
            const bool cooperative = LaunchCooperative(context, view, status);
            if (view.count && !cooperative)
            {
                const unsigned blocks = unsigned(std::min<index>(256, (view.count + 127) / 128));
                const auto launch = [&](auto ordered)
                {
                    const auto arithmetic = [&](auto tag, auto full)
                    {
                        using Compute = decltype(tag);
                        if (view.limited)
                            Sweep<dim, decltype(ordered)::value, true, Compute, decltype(full)::value><<<blocks, 128, 0, stream>>>(SweepArguments<dim>(view), status);
                        else
                            Sweep<dim, decltype(ordered)::value, false, Compute, decltype(full)::value><<<blocks, 128, 0, stream>>>(SweepArguments<dim>(view), status);
                    };
                    switch (view.kernel)
                    {
                    case ReconstructionDeviceKernel::FP64:
                    case ReconstructionDeviceKernel::FP64V2:
                        arithmetic(real(0), std::false_type{});
                        break;
                    case ReconstructionDeviceKernel::FP32:
                        arithmetic(float(0), std::false_type{});
                        break;
                    case ReconstructionDeviceKernel::FP32FullAccumulation:
                        arithmetic(float(0), std::true_type{});
                        break;
#ifdef DNDS_USE_CCCL_COMPUTE
                    case ReconstructionDeviceKernel::FP32FloatFloatAccumulation:
                        arithmetic(DNDS::Math::real_f32f32(0), std::true_type{});
                        break;
#endif
                    default:
                        DNDS_check_throw_info(false, "Cartesian sweep selector has no matching launch implementation");
                    }
                };
                if (view.sor)
                    launch(std::true_type{});
                else
                    launch(std::false_type{});
            }
            DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "Cartesian reconstruction CUDA launch failed");
        }
        template <int dim>
        void LaunchSample(R::ExecutionContext context, const CartesianReconstructionKernelView<dim> &view,
                          R::ArrayView<const index> cells, R::ArrayView<const real> points, int derivative,
                          bool identity, R::ArrayView<int> status)
        {
            R::CheckKernelArgumentBudget<SampleArguments<dim>, decltype(cells), decltype(points), int, decltype(status)>();
            const auto stream = R::CUDAStream(context);
            DNDS_check_throw_info(cudaMemsetAsync(status.data, 0, sizeof(int), stream) == cudaSuccess, "Cartesian sample status initialization failed");
            if (cells.RowCount())
            {
                const unsigned blocks = unsigned(std::min<index>(256, (cells.RowCount() + 127) / 128));
                if (identity)
                    Sample<dim, true><<<blocks, 128, 0, stream>>>(SampleArguments<dim>(view), cells, points, derivative, status);
                else
                    Sample<dim, false><<<blocks, 128, 0, stream>>>(SampleArguments<dim>(view), cells, points, derivative, status);
            }
            DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "Cartesian sampling CUDA launch failed");
        }
    }
    void LaunchCartesianSweep(R::ExecutionContext context, CartesianReconstructionKernelView<2> view, R::ArrayView<int> status)
    {
        LaunchSweep(context, view, status);
    }
    void LaunchCartesianSweep(R::ExecutionContext context, CartesianReconstructionKernelView<3> view, R::ArrayView<int> status)
    {
        LaunchSweep(context, view, status);
    }
    void LaunchCartesianCommit(R::ExecutionContext context, R::ArrayView<const uint8_t> active,
                               R::ArrayView<const real> input, R::ArrayView<real> output, R::ArrayView<const int> status)
    {
        R::ValidateViewDevices(context.device, active, input, output, status);
        R::CheckKernelArgumentBudget<decltype(active), decltype(input), decltype(output), decltype(status)>();
        if (output.RowCount())
            CommitActive<<<unsigned(std::min<index>(256, (output.RowCount() * output.Width() + 127) / 128)), 128, 0, R::CUDAStream(context)>>>(active, input, output, status);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "Cartesian active reconstruction commit launch failed");
    }
    void LaunchCartesianSample(R::ExecutionContext context, CartesianReconstructionKernelView<2> view,
                               R::ArrayView<const index> cells, R::ArrayView<const real> points, int derivative, bool identity, R::ArrayView<int> status)
    {
        LaunchSample(context, view, cells, points, derivative, identity, status);
    }
    void LaunchCartesianSample(R::ExecutionContext context, CartesianReconstructionKernelView<3> view,
                               R::ArrayView<const index> cells, R::ArrayView<const real> points, int derivative, bool identity, R::ArrayView<int> status)
    {
        LaunchSample(context, view, cells, points, derivative, identity, status);
    }
}
