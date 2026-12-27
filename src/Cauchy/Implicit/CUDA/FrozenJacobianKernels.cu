#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "DNDS/Algebra/BlockIndex.hpp"
#include "Cauchy/Implicit/CUDA/FrozenJacobianKernels.hpp"
#include "Cauchy/Implicit/CUDA/FrozenJacobianKernels_Point.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include <cuda_runtime.h>
#include <cuda_pipeline.h>

namespace DNDS::Cauchy::CUDA
{
    namespace R = Runtime;
    namespace
    {
        template <int N, class Stencil>
        __device__ NumericalStatus AddPoint(const FrozenJacobianInputT<Stencil> &s, index iCell,
                                            const JacobianPointRecord &point,
                                            const std::array<real, N> &input, std::array<real, N> &result)
        {
            std::array<real, N> state{}, derivative{};
            FlowState left{};
            Vector3 magnitudes{};
            for (int j = 0; j < N; ++j)
            {
                state[j] = s.means(point.other, j);
                derivative[j] = s.pressureDerivative(point.other, j);
            }
            if (s.parameters.roe)
            {
                for (int j = 0; j < 5; ++j)
                    left[j] = s.means(iCell, j);
                for (int j = 0; j < 3; ++j)
                    magnitudes[j] = s.magnitudes(point.sample, j);
            }
            return Detail::AddFrozenJacobianPoint<N>(s.parameters, iCell, point, left, state, derivative,
                                                     s.pressure(point.other, 0), s.radius(point.auxiliary, 0), s.radius(point.auxiliary, 1), magnitudes, input, result);
        }

        /// Load each single-incidence block's operands once, then write its
        /// analytic columns in their original order. General incidence sums,
        /// periodic frames and Roe dissipation retain the common action path.
        template <int N, class Stencil>
        __global__ void Assemble(FrozenJacobianInputT<Stencil> s, LocalRowSelection selected,
                                 Algebra::BlockMatrixArrayView<real> output, FrozenJacobianStatus status)
        {
            // Two private banks per thread overlap the next neighbor's fixed
            // state loads with this block's algebra. The odd FP64 stride avoids
            // even-stride bank aliasing; no persistent/global cache is added.
            constexpr int pitch = 2 * N + 1;
            extern __shared__ real cached[];
            const auto cacheRow = [&](int slot)
            { return cached + (index(slot) * blockDim.x + threadIdx.x) * pitch; };
            for (index iRow = index(blockIdx.x) * blockDim.x + threadIdx.x;
                 iRow < selected.RowCount(); iRow += index(gridDim.x) * blockDim.x)
            {
                const index cell = selected.RowAt(iRow);
                NumericalStatus checked{};
                if (!s.geometry.IsActive(cell))
                {
                    status(cell, 0) = checked;
                    continue;
                }
                const index blockCount = s.geometry.columns.RowSize(cell);
                const index firstIncidence = s.geometry.blockOffsets(cell, 0);
                const auto stage = [&](index nextBlock, int slot)
                {
                    if (nextBlock < blockCount)
                    {
                        const auto nextIncidences = s.geometry.incidences[firstIncidence + nextBlock];
                        if (nextIncidences.size() == 1)
                        {
                            // All incidences in a block share the symbolic column.
                            // Prefetch that row without evaluating face quadrature.
                            const index next = s.geometry.columns(cell, nextBlock);
                            const auto mean = s.means[next];
                            const auto derivative = s.pressureDerivative[next];
                            for (int j = 0; j < N; ++j)
                            {
                                __pipeline_memcpy_async(cacheRow(slot) + j, &mean[j], sizeof(real));
                                __pipeline_memcpy_async(cacheRow(slot) + N + j, &derivative[j], sizeof(real));
                            }
                        }
                    }
                    __pipeline_commit();
                };
                stage(0, 0);
                for (index block = 0; block < blockCount && checked; ++block)
                {
                    __pipeline_wait_prior(0);
                    stage(block + 1, int((block + 1) & 1));
                    const auto incidences = s.geometry.incidences[firstIncidence + block];
                    const auto destination = output(s.mapping.Row(cell), s.mapping.Slot(cell, block));
                    const auto store = [&](int i, int j, real value)
                    {
                        destination[Algebra::DenseBlockEntry<N>(i, j, N, output.rowMajorBlocks)] = value;
                    };
                    if (incidences.size() != 1)
                    {
                        for (int j = 0; j < N; ++j)
                        {
                            std::array<real, N> direction{}, product{};
                            direction[j] = 1;
                            for (const auto incidence : incidences)
                            {
                                checked = AddPoint<N>(s, cell, s.geometry.Point(cell, incidence), direction, product);
                                if (!checked)
                                    break;
                            }
                            for (int i = 0; i < N; ++i)
                                store(i, j, product[i]);
                            if (!checked)
                                break;
                        }
                        continue;
                    }
                    const auto point = s.geometry.Point(cell, incidences[0]);
                    std::array<real, N> state{}, dp{};
                    for (int i = 0; i < N; ++i)
                    {
                        state[i] = cacheRow(int(block & 1))[i];
                        dp[i] = cacheRow(int(block & 1))[N + i];
                    }
                    FlowState left{};
                    Vector3 magnitudes{};
                    if (s.parameters.roe)
                    {
                        for (int i = 0; i < 5; ++i)
                            left[i] = s.means(cell, i);
                        for (int i = 0; i < 3; ++i)
                            magnitudes[i] = s.magnitudes(point.sample, i);
                    }
                    const real pressure = s.pressure(point.other, 0);
                    const real convection = s.radius(point.auxiliary, 0), diffusion = s.radius(point.auxiliary, 1);
                    if (!point.changesFrame && !s.parameters.roe)
                    {
                        const auto grid = s.parameters.frame.GridVelocity(point.location);
                        Vector3 velocity{};
                        real normalVelocity = 0, normalGrid = 0, speed = 0;
                        for (int d = 0; d < 3; ++d)
                        {
                            velocity[d] = state[1 + d] / state[0];
                            normalVelocity += velocity[d] * point.normal[d];
                            normalGrid += grid[d] * point.normal[d];
                            speed += (velocity[d] - grid[d]) * point.normal[d];
                        }
                        const real relativeVelocity = normalVelocity - normalGrid;
                        const real factor = .5 * s.parameters.scale * point.weight, lambda = convection + diffusion;
                        for (int j = 0; j < N; ++j)
                        {
                            const bool active = s.parameters.active[j];
                            const real drho = active && j == 0 ? 1 : 0;
                            real du = 0, pressureDerivative = 0;
                            // Preserve the action's summation and zero-direction
                            // operations, including its nonfinite-input behavior.
                            for (int k = 0; k < N; ++k)
                                if (s.parameters.active[k])
                                    pressureDerivative += dp[k] * real(k == j);
                            for (int d = 0; d < 3; ++d)
                                du += (real(active && j == d + 1) - velocity[d] * drho) / state[0] * point.normal[d];
                            for (int i = 0; i < N; ++i)
                            {
                                real result = 0;
                                if (s.parameters.active[i])
                                {
                                    const real delta = active && i == j ? 1 : 0;
                                    real value;
                                    if (i == 0)
                                        value = drho * relativeVelocity + state[0] * du;
                                    else if (i < 4)
                                        value = delta * relativeVelocity + state[i] * du + pressureDerivative * point.normal[i - 1];
                                    else if (i == 4)
                                        value = delta * relativeVelocity + (state[4] + pressure) * du + pressureDerivative * normalVelocity;
                                    else
                                        value = real(i == j) * speed + state[i] * du;
                                    result += factor * (value - lambda * delta);
                                    if (!std::isfinite(result))
                                        checked = NumericalStatus{NumericalError::InvalidState, 2, cell, point.sample};
                                }
                                store(i, j, result);
                            }
                            if (!checked)
                                break;
                        }
                        continue;
                    }
                    for (int j = 0; j < N; ++j)
                    {
                        std::array<real, N> direction{}, product{};
                        direction[j] = 1;
                        checked = Detail::AddFrozenJacobianPoint<N>(s.parameters, cell, point, left, state, dp,
                                                                    pressure, convection, diffusion, magnitudes, direction, product);
                        for (int i = 0; i < N; ++i)
                            store(i, j, product[i]);
                        if (!checked)
                            break;
                    }
                }
                // A numerical failure can leave the next copy outstanding.
                // Drain it before this thread reuses its banks for another row.
                __pipeline_wait_prior(0);
                status(cell, 0) = checked;
            }
        }

        template <int N, bool Jacobi, class Stencil>
        __global__ void Apply(FrozenJacobianInputT<Stencil> s, LocalRowSelection selected, MatrixReadRows diagonal,
                              bool fullDiagonal, VectorReadRows rhs, VectorReadRows owned,
                              VectorReadRows ghost, LinearWriteRows output, FrozenJacobianStatus status, bool rowMajorBlocks)
        {
            for (index iRow = index(blockIdx.x) * blockDim.x + threadIdx.x;
                 iRow < selected.RowCount(); iRow += index(gridDim.x) * blockDim.x)
            {
                const index iCell = selected.RowAt(iRow);
                std::array<real, N> value{};
                NumericalStatus checked = status(iCell, 0);
                if (!checked)
                {
                    for (int i = 0; i < N; ++i)
                        output(iCell, i) = std::numeric_limits<real>::quiet_NaN();
                    continue;
                }
                if (!s.geometry.IsActive(iCell))
                {
                    for (int i = 0; i < N; ++i)
                        output(iCell, i) = Jacobi ? rhs(iCell, i) : owned(iCell, i);
                    continue;
                }
                for (int i = 0; i < N; ++i)
                    if constexpr (Jacobi)
                        value[i] = rhs(iCell, i);
                    else if (fullDiagonal)
                        for (int j = 0; j < N; ++j)
                            value[i] += diagonal(iCell, Algebra::DenseBlockEntry<N>(i, j, N, rowMajorBlocks)) * owned(iCell, j);
                    else
                        value[i] = diagonal(iCell, i) * owned(iCell, i);
                for (index iBlock = 0; iBlock < s.geometry.columns.RowSize(iCell) && checked; ++iBlock)
                {
                    const index column = s.geometry.columns(iCell, iBlock);
                    std::array<real, N> neighbor{}, product{};
                    for (int j = 0; j < N; ++j)
                        neighbor[j] = column < owned.RowCount() ? owned(column, j) : ghost(column - owned.RowCount(), j);
                    for (const auto incidence : s.geometry.Points(iCell, iBlock))
                    {
                        checked = AddPoint<N>(s, iCell, s.geometry.Point(iCell, incidence), neighbor, product);
                        if (!checked)
                            break;
                    }
                    for (int i = 0; i < N; ++i)
                        if constexpr (Jacobi)
                            value[i] -= product[i];
                        else
                            value[i] += product[i];
                }
                if (checked)
                    for (int i = 0; i < N; ++i)
                    {
                        real result = value[i];
                        if constexpr (Jacobi)
                        {
                            result = 0;
                            if (fullDiagonal)
                                for (int j = 0; j < N; ++j)
                                    result += diagonal(iCell, Algebra::DenseBlockEntry<N>(i, j, N, rowMajorBlocks)) * value[j];
                            else
                                result = diagonal(iCell, i) * value[i];
                        }
                        output(iCell, i) = result;
                        if (!std::isfinite(result))
                            checked = NumericalStatus{NumericalError::InvalidState, 3, iCell};
                    }
                // A deferred numerical observation must never mistake an old
                // finite output row for a successful current action. Status is
                // authoritative; poisoning also makes later norm/finite checks
                // reject an accidentally consumed failed result.
                if (!checked)
                    for (int i = 0; i < N; ++i)
                        output(iCell, i) = std::numeric_limits<real>::quiet_NaN();
                status(iCell, 0) = checked;
            }
        }
        template <class View>
        void Table(View view, index rows, index width)
        {
            DNDS_check_throw_info((view.kind == R::RowLayoutKind::Table || view.kind == R::RowLayoutKind::ColMajorTable || view.kind == R::RowLayoutKind::TiledColMajorTable) && view.RowCount() == rows && view.Width() == width,
                                  "frozen CUDA Jacobian requires matching AoS tables");
        }
        void Vector(VectorReadRows view, index rows, index width)
        {
            DNDS_check_throw_info(view.RowCount() == rows && view.Width() == width &&
                                      (view.kind == R::RowLayoutKind::Table ||
                                       (view.kind == R::RowLayoutKind::TiledColMajorTable && view.stride == 32)),
                                  "frozen CUDA vector requires matching AoS or tiled32 input");
        }
        template <class Stencil>
        void Check(R::ExecutionContext context, const FrozenJacobianInputT<Stencil> &s, LocalRowSelection selected, FrozenJacobianStatus status)
        {
            const auto &p = s.parameters;
            DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && p.components >= 5 && p.components <= 7 &&
                                      std::isfinite(p.scale) && p.scale >= 0 && (!p.roe || p.components == 5),
                                  "unsupported frozen CUDA Jacobian profile");
            s.geometry.ValidateDevice(context.device);
            R::ValidateViewDevices(context.device, s.means, s.pressure, s.pressureDerivative, s.radius, selected, status);
            Vector(s.means, s.means.RowCount(), p.components);
            Table(s.pressure, s.means.RowCount(), 1);
            Table(s.pressureDerivative, s.means.RowCount(), p.components);
            Table(s.radius, s.radius.RowCount(), 2);
            DNDS_check_throw_info(status.RowCount() == s.geometry.columns.RowCount() && s.means.RowCount() >= status.RowCount() &&
                                      s.geometry.blockOffsets.RowCount() == status.RowCount() + 1,
                                  "frozen CUDA Jacobian row spaces differ");
            if (p.roe)
            {
                s.magnitudes.ValidateDevice(context.device);
                Table(s.magnitudes, s.magnitudes.RowCount(), 3);
                p.gas.Validate();
            }
        }
    }
    template <class Stencil>
    void AssembleFrozenJacobian(R::ExecutionContext context, const FrozenJacobianInputT<Stencil> &s, LocalRowSelection selected,
                                Algebra::BlockMatrixArrayView<real> output, FrozenJacobianStatus status)
    {
        Check(context, s, selected, status);
        output.ValidateDevice(context.device);
        DNDS_check_throw_info((s.mapping || output.RowNumber() == s.geometry.columns.RowCount()) && output.blockSize == s.parameters.components,
                              "frozen CUDA Jacobian block shape differs");
        Table(output.values, s.mapping ? output.values.RowCount() : s.geometry.incidences.RowCount(), s.parameters.components * s.parameters.components);
        DNDS_check_throw_info(!output.values.data || (output.values.data != s.means.data && output.values.data != s.pressure.data &&
                                                      output.values.data != s.pressureDerivative.data && output.values.data != s.radius.data &&
                                                      output.values.data != s.magnitudes.data),
                              "frozen CUDA Jacobian blocks alias a snapshot input");
        R::CheckKernelArgumentBudget<FrozenJacobianInputT<Stencil>, LocalRowSelection, Algebra::BlockMatrixArrayView<real>, FrozenJacobianStatus>();
        if (!selected.RowCount())
            return;
        const unsigned blocks = unsigned(std::min<index>(65535, (selected.RowCount() + 63) / 64));
        const auto stream = ::DNDS::Runtime::CUDAStream(context);
        const size_t sharedBytes = size_t(2) * 64 * (2 * s.parameters.components + 1) * sizeof(real);
        if (s.parameters.components == 5)
            Assemble<5><<<blocks, 64, sharedBytes, stream>>>(s, selected, output, status);
        else if (s.parameters.components == 6)
            Assemble<6><<<blocks, 64, sharedBytes, stream>>>(s, selected, output, status);
        else
            Assemble<7><<<blocks, 64, sharedBytes, stream>>>(s, selected, output, status);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "frozen CUDA Jacobian assembly launch failed");
    }
    template <class Stencil>
    void ApplyFrozenJacobian(R::ExecutionContext context, const FrozenJacobianInputT<Stencil> &s, LocalRowSelection selected,
                             MatrixReadRows diagonal, bool fullDiagonal, VectorReadRows rhs, VectorReadRows owned,
                             VectorReadRows ghost, LinearWriteRows output, FrozenJacobianStatus status, bool jacobi, bool rowMajorBlocks)
    {
        Check(context, s, selected, status);
        R::ValidateViewDevices(context.device, diagonal, owned, output);
        const index rows = s.geometry.columns.RowCount(), n = s.parameters.components;
        Table(diagonal, rows, fullDiagonal ? n * n : n);
        Vector(owned, rows, n);
        Table(output, rows, n);
        if (ghost.RowCount())
        {
            ghost.ValidateDevice(context.device);
            Vector(ghost, s.means.RowCount() - rows, n);
        }
        if (jacobi)
        {
            rhs.ValidateDevice(context.device);
            Vector(rhs, rows, n);
        }
        DNDS_check_throw_info(!output.data || (output.data != diagonal.data && output.data != owned.data &&
                                               output.data != ghost.data && (!jacobi || output.data != rhs.data) && output.data != s.means.data &&
                                               output.data != s.pressure.data && output.data != s.pressureDerivative.data &&
                                               output.data != s.radius.data && output.data != s.magnitudes.data),
                              "frozen CUDA Jacobian output aliases an input");
        R::CheckKernelArgumentBudget<FrozenJacobianInputT<Stencil>, LocalRowSelection, MatrixReadRows, bool, VectorReadRows,
                                     VectorReadRows, VectorReadRows, LinearWriteRows, FrozenJacobianStatus, bool>();
        if (!selected.RowCount())
            return;
        const unsigned blocks = unsigned(std::min<index>(65535, (selected.RowCount() + 127) / 128));
        const auto stream = ::DNDS::Runtime::CUDAStream(context);
        if (jacobi)
        {
            if (n == 5)
                Apply<5, true><<<blocks, 128, 0, stream>>>(s, selected, diagonal, fullDiagonal, rhs, owned, ghost, output, status, rowMajorBlocks);
            else if (n == 6)
                Apply<6, true><<<blocks, 128, 0, stream>>>(s, selected, diagonal, fullDiagonal, rhs, owned, ghost, output, status, rowMajorBlocks);
            else
                Apply<7, true><<<blocks, 128, 0, stream>>>(s, selected, diagonal, fullDiagonal, rhs, owned, ghost, output, status, rowMajorBlocks);
        }
        else
        {
            if (n == 5)
                Apply<5, false><<<blocks, 128, 0, stream>>>(s, selected, diagonal, fullDiagonal, {}, owned, ghost, output, status, rowMajorBlocks);
            else if (n == 6)
                Apply<6, false><<<blocks, 128, 0, stream>>>(s, selected, diagonal, fullDiagonal, {}, owned, ghost, output, status, rowMajorBlocks);
            else
                Apply<7, false><<<blocks, 128, 0, stream>>>(s, selected, diagonal, fullDiagonal, {}, owned, ghost, output, status, rowMajorBlocks);
        }
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "frozen CUDA Jacobian action launch failed");
    }
#define DNDS_INSTANTIATE_FROZEN_JACOBIAN(Stencil)                                                                                                                                   \
    template void AssembleFrozenJacobian(R::ExecutionContext, const FrozenJacobianInputT<Stencil> &, LocalRowSelection, Algebra::BlockMatrixArrayView<real>, FrozenJacobianStatus); \
    template void ApplyFrozenJacobian(R::ExecutionContext, const FrozenJacobianInputT<Stencil> &, LocalRowSelection, MatrixReadRows, bool, VectorReadRows, VectorReadRows, VectorReadRows, LinearWriteRows, FrozenJacobianStatus, bool, bool);
    DNDS_INSTANTIATE_FROZEN_JACOBIAN(FiniteVolumeStencilView)
    DNDS_INSTANTIATE_FROZEN_JACOBIAN(CartesianFiniteVolumeStencilView<2>)
    DNDS_INSTANTIATE_FROZEN_JACOBIAN(CartesianFiniteVolumeStencilView<3>)
#undef DNDS_INSTANTIATE_FROZEN_JACOBIAN
}
