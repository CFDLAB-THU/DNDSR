#include "Cauchy/Implicit/CUDA/ACMJacobianKernels.hpp"
#include "Cauchy/Implicit/ACMJacobianRow.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include <type_traits>

namespace DNDS::Cauchy::CUDA
{
    namespace R = Runtime;
    namespace
    {
        template <int Width, class T, class Policy>
        __device__ __forceinline__ auto TightRows(const R::ArrayView<T, R::AccessBoundsChecks, Policy> &source)
        {
            return R::ArrayView<T, R::AccessBoundsChecks, R::FixedRows<Width, Width>>{
                source.data, source.offsets, source.rows, source.width, source.stride, source.sizes, source.kind, source.device};
        }
        template <int C>
        struct FixedBlocks
        {
            R::ArrayView<real, R::AccessBoundsChecks, R::FixedRows<C * C, C * C>> values;
            const R::ArrayView<const index, R::AccessBoundsChecks, R::FixedRows<1>> &offsets;
            bool rowMajorBlocks;
            const Algebra::BlockColumnPartitionView &partition;
            __device__ index BlockNumber(index row) const { return offsets(row + 1, 0) - offsets(row, 0); }
            __device__ auto operator()(index row, index slot) const { return values[partition.Slot(row, offsets(row, 0), slot)]; }
            __device__ real &Element(index row, index slot, index i, index j) const
            {
                return (*this)(row, slot)[Algebra::DenseBlockEntry(i, j, C, rowMajorBlocks)];
            }
        };
        template <int C>
        struct FixedRowLayout
        {
            R::PairReadView<real, R::AccessBoundsChecks, R::FixedRows<C, C>> input;
            R::ArrayView<real, R::AccessBoundsChecks, R::FixedRows<C * C, C * C>> diagonal;
            FixedBlocks<C> offDiagonal;
            template <class Stencil>
            __device__ explicit FixedRowLayout(const ACMJacobianInputT<Stencil> &source)
                : input{TightRows<C>(source.input.owned), TightRows<C>(source.input.ghost)},
                  diagonal(TightRows<C * C>(source.diagonal)),
                  offDiagonal{TightRows<C * C>(source.offDiagonal.values), source.offDiagonal.offsets, source.offDiagonal.rowMajorBlocks, source.offDiagonal.partition} {}
        };
        // The four-variable 3D tree row benefits from six resident 64-thread
        // blocks on SM80. Other layouts keep the single-block register budget.
        template <int C, bool ScalarColumns = false, class Stencil>
        __global__ void __launch_bounds__(C == 4 ? 64 : 256, C == 4 && std::is_same_v<Stencil, CartesianFiniteVolumeStencilView<3>> ? 6 : 1)
            AssembleACMFluxJacobianRows(const __grid_constant__ ACMJacobianInputT<Stencil> request, const __grid_constant__ LocalRowSelection rows, const __grid_constant__ ACMJacobianStatusRows status, bool tight)
        {
            for (index slot = index(blockIdx.x) * blockDim.x + threadIdx.x; slot < rows.RowCount(); slot += index(blockDim.x) * gridDim.x)
            {
                const index cell = rows.RowAt(slot);
                const index target = request.mapping.Row(cell);
                if (target >= 0 && request.mapping && request.sourcePrepared)
                    for (int j = 0; j < C * C; ++j)
                        request.diagonal(target, j) = request.localSource(cell, j);
                if (tight)
                    status(cell, 0) = ACM::AssembleRowWithLayout<C, ScalarColumns>(request, FixedRowLayout<C>(request), request.stencil(0, 0), cell, request.mapping);
                else
                    status(cell, 0) = ACM::AssembleRow<C, ScalarColumns>(request, request.stencil(0, 0), cell, request.mapping);
            }
        }
    }
    template <class Stencil>
    void PrepareACMFluxJacobian(R::ExecutionContext context, const ACMJacobianInputT<Stencil> &q, LocalRowSelection rows, ACMJacobianStatusRows status)
    {
        const index cells = q.input.owned.RowCount(), width = q.input.owned.Width();
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && width >= 4 && width <= 6 &&
                                  q.diagonal.Width() == width * width && (q.mapping || q.diagonal.RowCount() == cells) &&
                                  q.input.ghost.Width() == width && q.offDiagonal.blockSize == width &&
                                  q.offDiagonal.RowNumber() == q.diagonal.RowCount() && q.offDiagonal.values.Width() == width * width &&
                                  q.tau.RowCount() == cells && q.radius.Width() == 2 && q.tau.Width() == 1 &&
                                  status.RowCount() == cells && q.stencil.RowCount() == 1 &&
                                  (width == 4 || q.wallMean.RowCount() >= cells),
                              "invalid CUDA ACM Jacobian layout");
        if (q.mapping && q.sourcePrepared)
        {
            q.localSource.ValidateDevice(context.device);
            DNDS_check_throw_info(q.localSource.RowCount() == cells && q.localSource.Width() == width * width, "invalid mapped ACM source");
        }
        R::ValidateViewDevices(context.device, q.input.owned, q.input.ghost, q.diagonal, q.offDiagonal, q.radius, q.tau, q.incoming, q.conditions.rows, q.stencil, status);
        DNDS_check_throw_info((q.profile == EquationPhysicsProfile::ACM && width == 4) ||
                                  (q.profile == EquationPhysicsProfile::ACMSA && width == 5) ||
                                  (q.profile == EquationPhysicsProfile::ACMTwoEquation && width == 6),
                              "CUDA ACM flux Jacobian component width differs from equation physics");
        if (width > 4)
            R::ValidateViewDevices(context.device, q.wallMean);
        rows.ValidateDevice(context.device);
        R::CheckKernelArgumentBudget<ACMJacobianInputT<Stencil>, LocalRowSelection, ACMJacobianStatusRows, bool>();
        if (!rows.RowCount())
            return;
        // Compact AoS uses compile-time row width and pitch; padded tables keep
        // the generic view. Neither path changes face order or block storage.
        const bool tight = q.input.owned.kind == R::RowLayoutKind::Table && q.input.ghost.kind == R::RowLayoutKind::Table &&
                           q.diagonal.kind == R::RowLayoutKind::Table && q.offDiagonal.values.kind == R::RowLayoutKind::Table &&
                           q.input.owned.stride == width && (!q.input.ghost.rows || q.input.ghost.stride == width) &&
                           q.diagonal.stride == width * width && q.offDiagonal.values.stride == width * width;
        const int threads = width == 4 ? 64 : width == 5 ? 128
                                                         : 256;
        const int blocks = int(std::min<index>(65535, 1 + (rows.RowCount() - 1) / threads));
        const auto stream = R::CUDAStream(context);
        if (q.profile == EquationPhysicsProfile::ACM)
            AssembleACMFluxJacobianRows<4><<<blocks, threads, 0, stream>>>(q, rows, status, tight);
        else if (q.profile == EquationPhysicsProfile::ACMSA)
            AssembleACMFluxJacobianRows<5, true><<<blocks, threads, 0, stream>>>(q, rows, status, tight);
        else if (q.sstScalarColumns)
            AssembleACMFluxJacobianRows<6, true><<<blocks, threads, 0, stream>>>(q, rows, status, tight);
        else
            AssembleACMFluxJacobianRows<6><<<blocks, threads, 0, stream>>>(q, rows, status, tight);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA ACM sparse assembly launch failed");
    }
    template void PrepareACMFluxJacobian(R::ExecutionContext, const ACMJacobianInputT<FiniteVolumeStencilView> &, LocalRowSelection, ACMJacobianStatusRows);
    template void PrepareACMFluxJacobian(R::ExecutionContext, const ACMJacobianInputT<CartesianFiniteVolumeStencilView<2>> &, LocalRowSelection, ACMJacobianStatusRows);
    template void PrepareACMFluxJacobian(R::ExecutionContext, const ACMJacobianInputT<CartesianFiniteVolumeStencilView<3>> &, LocalRowSelection, ACMJacobianStatusRows);
}
