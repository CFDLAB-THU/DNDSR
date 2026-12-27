#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include "CFV/Detail/CartesianReconstructionKernels.hpp"
#include "CFV/Operators/CUDA/CartesianReconstructionStaged.cuh"
#include "CFV/Operators/CUDA/CartesianRegularJacobi.cuh"
#include "CFV/Operators/CUDA/CartesianFixedJacobi.cuh"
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
            Geom::GeometryRows<CartesianReconstructionLaunchView<dim>, 1> descriptor;
            R::ArrayView<const index> selected;
            R::PairReadView<real> mean, coefficients;
            R::ArrayView<const real> boundary, target, alpha;
            R::ArrayView<real> output;
            index components, count;
            real relaxation;
            bool all, resetStatus, coreFirst, core, limited, quantizedSweepMaps;
            bool exceptionsOnly;

            explicit SweepArguments(const CartesianReconstructionKernelView<dim> &v, bool exceptions = false)
                : descriptor(v.launchDescriptor), selected(v.selected), mean(v.mean), coefficients(v.coefficients),
                  boundary(v.boundary), target(v.target), alpha(v.alpha), output(v.output),
                  components(v.components), count(v.count), relaxation(v.relaxation), all(v.all),
                  resetStatus(v.resetStatus), coreFirst(v.coreFirst), core(v.core), limited(v.limited),
                  quantizedSweepMaps(v.quantizedSweepMaps), exceptionsOnly(exceptions) {}

            __device__ __forceinline__ CartesianSweepOperands<dim> Borrow() const
            {
                return {descriptor(0, 0), *this};
            }
        };

        __global__ void ValidatePenalty(Geom::GeometryRows<uint8_t, 1> active, R::ArrayView<const real> target, R::ArrayView<const real> alpha, R::ArrayView<int> status)
        {
            const index first = index(blockIdx.x) * blockDim.x + threadIdx.x;
            const index stride = index(gridDim.x) * blockDim.x;
            if (!active.data && target.kind == R::RowLayoutKind::Table && target.stride == target.Width())
            {
                // Fully active dense tables can be checked as one linear span.
                // A zero penalty still requires a finite target.
                for (index cell = first; cell < target.RowCount(); cell += stride)
                {
                    const real weight = alpha(cell, 0);
                    if (!(weight >= 0 && weight <= 1))
                        atomicExch(&status(0, 0), 1);
                }
                for (index i = first; i < target.RowCount() * target.Width(); i += stride)
                    if (!std::isfinite(target.data[i]))
                        atomicExch(&status(0, 0), 1);
                return;
            }
            // Consecutive lanes read consecutive coefficients of one row.
            // Every invocation validates the complete active penalty field,
            // including rows outside the selected core or halo transaction.
            constexpr int Width = 32;
            const int lane = threadIdx.x % Width;
            for (index cell = first / Width; cell < target.RowCount(); cell += stride / Width)
            {
                if (active.data && !active(cell, 0))
                    continue;
                const real weight = alpha(cell, 0);
                bool valid = weight >= 0 && weight <= 1;
                for (index column = lane; column < target.Width(); column += Width)
                    valid = valid && std::isfinite(target(cell, column));
                if (!valid)
                    atomicExch(&status(0, 0), 1);
            }
        }
        __global__ void CommitActive(Geom::GeometryRows<uint8_t, 1> active, R::ArrayView<const real> input,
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
        // Each lane accumulates one output mode in the original summation
        // order. Only the constrained inverse needs the other modes' RHS.
        template <bool Limited>
        __global__ void SweepImmersed(const __grid_constant__ SweepArguments<3> arguments, int *status)
        {
            const auto k = arguments.Borrow();
            const int lane = threadIdx.x % 32;
            if (__shfl_sync(0xffffffffu, lane == 0 ? atomicAdd(status, 0) : 0, 0))
                return;
            __shared__ ImmersedSweepWork work[4];
            const auto count = k.all ? k.immersed.rows.RowCount() : k.count;
            for (index at = (index(blockIdx.x) * blockDim.x + threadIdx.x) / 32; at < count;
                 at += index(gridDim.x) * blockDim.x / 32)
            {
                const auto cell = k.all ? k.immersed.rows(at, 0).cell : k.selected(at, 0);
                const auto entry = k.all ? at : -2 - index(k.sweep.routes.rows[cell]);
                if (entry < 0)
                    continue;
                const real penalty = Limited ? k.alpha(cell, 0) : 0;
                const real scale = k.relaxation * (1 - penalty);
                // The generic exceptions worker already performs the target-only copy.
                if (Limited && scale == 0)
                    continue;
                const CartesianNumericalTopologyView<3, true> topology{k.geometry.mesh, k.geometry.activeFaces};
                if (!ImmersedSweepTeam<false, Limited, 32>(k, topology, entry, {}, scale, penalty, lane, work[threadIdx.x / 32]))
                    atomicExch(status, 1);
                __syncwarp();
            }
        }
        template <int dim, bool Ordered, bool Limited, class Compute, bool FullAccumulation, bool AllowRadial>
        __global__ void Sweep(const __grid_constant__ SweepArguments<dim> arguments, R::ArrayView<int> status)
        {
            const auto view = arguments.Borrow();
            // Earlier core failure leaves the entire sweep unusable. A stream
            // dependency makes that status visible before dependent execution.
            if constexpr (Ordered || Limited)
                if ((Limited || !view.resetStatus) && atomicAdd(&status(0, 0), 0))
                    return;
            // For SOR one thread processes one immutable logical worker at a
            // time. CUDA block dimensions do not change the mathematical order.
            for (index row = index(blockIdx.x) * blockDim.x + threadIdx.x; row < view.count; row += index(gridDim.x) * blockDim.x)
            {
                if constexpr (dim == 3 && !Ordered)
                    if (arguments.exceptionsOnly)
                    {
                        const auto cell = view.all ? row : view.selected(row, 0);
                        if (view.sweep.routes.Interior(cell))
                            continue;
                        if (view.sweep.routes.rows[cell] <= -2 && (!Limited || view.relaxation * (1 - view.alpha(cell, 0)) != 0))
                            continue;
                    }
                if (!view.template Sweep<Ordered, Limited, Compute, FullAccumulation, AllowRadial>(row))
                    atomicExch(&status(0, 0), 1);
            }
        }
        template <int dim, bool IdentityFrame>
        __global__ void Sample(const __grid_constant__ CartesianReconstructionSampleView<dim> view, R::ArrayView<const index> cells,
                               R::ArrayView<const real> points, int derivative, R::ArrayView<int> status)
        {
            for (index row = index(blockIdx.x) * blockDim.x + threadIdx.x; row < cells.RowCount(); row += index(gridDim.x) * blockDim.x)
                if (!view.template Sample<IdentityFrame>(row, cells, points, derivative))
                    atomicExch(&status(0, 0), 1);
        }
        template <int dim>
        bool LaunchCooperative(R::ExecutionContext context, const CartesianReconstructionKernelView<dim> &view,
                               R::ArrayView<int> status, bool exceptionsOnly)
        {
            using K = ReconstructionDeviceKernel;
            if (view.sor)
            {
                DNDS_check_throw_info(view.kernel == K::FP64, "ordered Cartesian SOR requires its FP64 worker kernel");
                return false;
            }
            if (view.kernel == K::FP64)
                return CartesianRegular::Launch(context, view, status, false);
            const auto arguments = SweepArguments<dim>(view, exceptionsOnly);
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
                const auto &activity = view.geometry.activeFaces;
                const bool full = activity.owned.RowCount() == activity.ownedCells;
                const auto active = full ? Geom::GeometryRows<uint8_t, 1>{} : activity.active;
                const unsigned blocks = unsigned(std::min<index>(2048, (view.target.RowCount() + 3) / 4));
                ValidatePenalty<<<blocks, 128, 0, stream>>>(active, view.target, view.alpha, status);
            }
            // Jacobi launches read the same frozen iterate. The core/halo
            // selections and transaction status are shared by both launches.
            bool split = false;
            if constexpr (dim == 3)
                split = CartesianFixed::Launch(context, view, status);
            if constexpr (dim == 3)
                if (split && view.immersed.rows.RowCount())
                {
                    const auto count = view.all ? view.immersed.rows.RowCount() : view.count;
                    const auto blocks = unsigned(std::min<index>(1024, (count + 3) / 4));
                    if (view.limited)
                        SweepImmersed<true><<<blocks, 128, 0, stream>>>(SweepArguments<3>(view), status.data);
                    else
                        SweepImmersed<false><<<blocks, 128, 0, stream>>>(SweepArguments<3>(view), status.data);
                }
            const bool complete = split && (view.regular.enabled || view.sweep.routes.interiorCount == view.mean.owned.rows);
            const bool cooperative = !complete && !view.immersed.rows.data && LaunchCooperative(context, view, status, split);
            if (view.count && !complete && !cooperative)
            {
                const unsigned blocks = unsigned(std::min<index>(256, (view.count + 127) / 128));
                const auto launch = [&](auto ordered, auto radial)
                {
                    const auto arithmetic = [&](auto tag, auto full)
                    {
                        using Compute = decltype(tag);
                        if (view.limited)
                            Sweep<dim, decltype(ordered)::value, true, Compute, decltype(full)::value, decltype(radial)::value><<<blocks, 128, 0, stream>>>(SweepArguments<dim>(view, split), status);
                        else
                            Sweep<dim, decltype(ordered)::value, false, Compute, decltype(full)::value, decltype(radial)::value><<<blocks, 128, 0, stream>>>(SweepArguments<dim>(view, split), status);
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
                const auto dispatch = [&](auto ordered)
                {
                    if constexpr (dim == 2)
                        if (view.geometry.axisymmetric)
                            return launch(ordered, std::true_type{});
                    launch(ordered, std::false_type{});
                };
                if (view.sor)
                    dispatch(std::true_type{});
                else
                    dispatch(std::false_type{});
            }
            DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "Cartesian reconstruction CUDA launch failed");
        }
        template <int dim>
        void LaunchSample(R::ExecutionContext context, const CartesianReconstructionSampleView<dim> &view,
                          R::ArrayView<const index> cells, R::ArrayView<const real> points, int derivative,
                          bool identity, R::ArrayView<int> status)
        {
            R::CheckKernelArgumentBudget<CartesianReconstructionSampleView<dim>, decltype(cells), decltype(points), int, decltype(status)>();
            const auto stream = R::CUDAStream(context);
            DNDS_check_throw_info(cudaMemsetAsync(status.data, 0, sizeof(int), stream) == cudaSuccess, "Cartesian sample status initialization failed");
            if (cells.RowCount())
            {
                const unsigned blocks = unsigned(std::min<index>(256, (cells.RowCount() + 127) / 128));
                if (identity)
                    Sample<dim, true><<<blocks, 128, 0, stream>>>(view, cells, points, derivative, status);
                else
                    Sample<dim, false><<<blocks, 128, 0, stream>>>(view, cells, points, derivative, status);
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
    void LaunchCartesianCommit(R::ExecutionContext context, Geom::GeometryRows<uint8_t, 1> active,
                               R::ArrayView<const real> input, R::ArrayView<real> output, R::ArrayView<const int> status)
    {
        R::ValidateViewDevices(context.device, active, input, output, status);
        R::CheckKernelArgumentBudget<decltype(active), decltype(input), decltype(output), decltype(status)>();
        if (output.RowCount())
            CommitActive<<<unsigned(std::min<index>(256, (output.RowCount() * output.Width() + 127) / 128)), 128, 0, R::CUDAStream(context)>>>(active, input, output, status);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "Cartesian active reconstruction commit launch failed");
    }
    void LaunchCartesianSample(R::ExecutionContext context, CartesianReconstructionSampleView<2> view,
                               R::ArrayView<const index> cells, R::ArrayView<const real> points, int derivative, bool identity, R::ArrayView<int> status)
    {
        LaunchSample(context, view, cells, points, derivative, identity, status);
    }
    void LaunchCartesianSample(R::ExecutionContext context, CartesianReconstructionSampleView<3> view,
                               R::ArrayView<const index> cells, R::ArrayView<const real> points, int derivative, bool identity, R::ArrayView<int> status)
    {
        LaunchSample(context, view, cells, points, derivative, identity, status);
    }
}
