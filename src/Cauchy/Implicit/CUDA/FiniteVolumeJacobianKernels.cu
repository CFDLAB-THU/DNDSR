#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "Cauchy/Implicit/CUDA/FiniteVolumeJacobianKernels.hpp"
#include "Cauchy/Physics/PerfectGasPoint.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include <cuda_runtime.h>
#include <limits>

namespace DNDS::Cauchy::CUDA
{
    namespace R = Runtime;
    namespace
    {
        template <int N, class Cells>
        __global__ void Freeze(Cells cells, PerfectGas gas, VectorReadRows owned, VectorReadRows ghost,
                               R::ArrayView<real, R::AccessBoundsChecks, R::UniformTableRows> means, LinearWriteRows pressure, LinearWriteRows derivative, JacobianStatus status)
        {
            for (index iCell = index(blockIdx.x) * blockDim.x + threadIdx.x;
                 iCell < means.RowCount(); iCell += index(gridDim.x) * blockDim.x)
            {
                if (!cells.IsActive(iCell))
                {
                    pressure(iCell, 0) = 0;
                    for (int j = 0; j < N; ++j)
                    {
                        means(iCell, j) = 0;
                        derivative(iCell, j) = 0;
                    }
                    status(iCell, 0) = {};
                    continue;
                }
                FlowState flow{};
                NumericalStatus checked{};
                bool prepared = false;
                for (int j = 0; j < N; ++j)
                {
                    const real value = iCell < owned.RowCount() ? owned(iCell, j) : ghost(iCell - owned.RowCount(), j);
                    means(iCell, j) = value;
                    if (j < 5)
                        flow[j] = value;
                    if (!std::isfinite(value))
                        checked = NumericalStatus{NumericalError::InvalidState, 1, iCell};
                }
                if (checked)
                {
                    const auto point = TryPerfectGasPoint(gas, flow, false);
                    if (!point)
                        checked = point.status.At(iCell);
                    else
                    {
                        prepared = true;
                        pressure(iCell, 0) = point.value.thermo.pressure;
                        const auto dp = gas.PressureDerivative(flow);
                        for (int j = 0; j < N; ++j)
                        {
                            derivative(iCell, j) = j < 5 ? dp[j] : 0;
                            if (!std::isfinite(derivative(iCell, j)))
                                checked = NumericalStatus{NumericalError::InvalidState, 2, iCell};
                        }
                    }
                }
                // Preserve invalid-input outputs without initializing values
                // that a successful preparation immediately overwrites.
                if (!prepared)
                {
                    pressure(iCell, 0) = std::numeric_limits<real>::quiet_NaN();
                    for (int j = 0; j < N; ++j)
                        derivative(iCell, j) = std::numeric_limits<real>::quiet_NaN();
                }
                status(iCell, 0) = checked;
            }
        }
        template <class Cells>
        __global__ void FreezeSignal(Cells cells, LinearReadRows owned, LinearReadRows ghost, LinearWriteRows output)
        {
            for (index iCell = index(blockIdx.x) * blockDim.x + threadIdx.x;
                 iCell < output.RowCount(); iCell += index(gridDim.x) * blockDim.x)
                output(iCell, 0) = !cells.IsActive(iCell) ? 0 : iCell < owned.RowCount() ? owned(iCell, 0)
                                                                                         : ghost(iCell - owned.RowCount(), 0);
        }
        template <class Cells>
        __global__ void Initialize(Cells cells, LinearReadRows inverseTau,
                                   MatrixWriteRows diagonal, JacobianStatus status, LocalRowSelection selected,
                                   RigidFrameParameters frame, real physicalMass, real scale, int components, bool fullBlock, bool rowMajorBlocks)
        {
            const auto rotation = frame.NegativeSourceJacobian();
            real rotationBound = 0;
            for (int d = 0; d < 3; ++d)
                rotationBound += frame.angularVelocity[d] * frame.angularVelocity[d];
            rotationBound = std::sqrt(rotationBound);
            for (index iRow = index(blockIdx.x) * blockDim.x + threadIdx.x;
                 iRow < selected.RowCount(); iRow += index(gridDim.x) * blockDim.x)
            {
                const index iCell = selected.RowAt(iRow);
                if (!cells.IsActive(iCell))
                {
                    for (int j = 0; j < (fullBlock ? components * components : components); ++j)
                        diagonal(iCell, j) = fullBlock ? real(j / components == j % components) : real(1);
                    status(iCell, 0) = {};
                    continue;
                }
                const real volume = cells.GetCellVol(iCell), tau = inverseTau(iCell, 0);
                if (!(std::isfinite(volume) && volume > 0 && std::isfinite(tau) && tau >= 0))
                {
                    for (int j = 0; j < (fullBlock ? components * components : components); ++j)
                        diagonal(iCell, j) = std::numeric_limits<real>::quiet_NaN();
                    status(iCell, 0) = NumericalStatus{NumericalError::InvalidState, 1, iCell};
                    continue;
                }
                NumericalStatus checked{};
                const real mass = volume * (tau + physicalMass);
                for (int j = 0; j < (fullBlock ? components * components : components); ++j)
                {
                    const int i = fullBlock ? (rowMajorBlocks ? j / components : j % components) : j, k = fullBlock ? (rowMajorBlocks ? j % components : j / components) : j;
                    real value = i == k ? mass : 0;
                    if (frame.moving && i < 5 && k < 5)
                        value += fullBlock ? scale * volume * rotation[i + 5 * k] : scale * volume * rotationBound;
                    diagonal(iCell, j) = value;
                    if (!std::isfinite(value))
                        checked = NumericalStatus{NumericalError::InvalidState, 2, iCell};
                }
                status(iCell, 0) = checked;
            }
        }
        template <class View>
        void CheckTable(View view, index rows, index width)
        {
            DNDS_check_throw_info((view.kind == R::RowLayoutKind::Table || view.kind == R::RowLayoutKind::ColMajorTable || view.kind == R::RowLayoutKind::TiledColMajorTable) && view.RowCount() == rows && view.Width() == width,
                                  "CUDA Jacobian preparation requires matching combined AoS tables");
        }
        template <class View>
        void CheckVector(View view, index rows, index width)
        {
            DNDS_check_throw_info(view.RowCount() == rows && view.Width() == width &&
                                      (view.kind == R::RowLayoutKind::Table ||
                                       (view.kind == R::RowLayoutKind::TiledColMajorTable && view.stride == 32)),
                                  "Jacobian mean requires matching AoS or tiled32 input");
        }
        template <class Cells>
        void CheckLocalCells(R::ExecutionContext context, Cells cells, index rows)
        {
            cells.ValidateDevice(context.device);
            const index available = [&]
            {
                if constexpr (std::is_same_v<Cells, CellKernelDetail::SelectedRows>)
                    return cells.NumCell();
                else
                    return cells.NumCellProc();
            }();
            DNDS_check_throw_info(available >= rows, "Jacobian cell activity does not cover local rows");
        }
        unsigned Blocks(index rows) { return unsigned(std::min<index>(65535, (rows + 127) / 128)); }
    }
    template <class Cells>
    void FreezeJacobianMeans(R::ExecutionContext context, Cells cells, const PerfectGas &gas,
                             VectorReadRows owned, VectorReadRows ghost, R::ArrayView<real, R::AccessBoundsChecks, R::UniformTableRows> means,
                             LinearWriteRows pressure, LinearWriteRows derivative, JacobianStatus status)
    {
        const index n = owned.Width(), rows = owned.RowCount() + ghost.RowCount();
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && n >= 5 && n <= 7,
                              "CUDA Jacobian mean preparation requires a CUDA perfect-gas 5/6/7 profile");
        gas.Validate();
        CheckLocalCells(context, cells, rows);
        R::ValidateViewDevices(context.device, owned, means, pressure, derivative, status);
        CheckVector(owned, owned.RowCount(), n);
        if (ghost.RowCount())
        {
            ghost.ValidateDevice(context.device);
            CheckVector(ghost, ghost.RowCount(), n);
        }
        CheckVector(means, rows, n);
        CheckTable(pressure, rows, 1);
        CheckTable(derivative, rows, n);
        DNDS_check_throw_info(status.RowCount() == rows, "CUDA Jacobian mean status shape differs");
        for (const auto *output : {means.data, pressure.data, derivative.data})
            DNDS_check_throw_info(!output || (!CellKernelDetail::Aliases(cells, output) && output != owned.data && output != ghost.data),
                                  "CUDA Jacobian mean output aliases a live input");
        DNDS_check_throw_info(!means.data || (means.data != pressure.data && means.data != derivative.data && pressure.data != derivative.data),
                              "CUDA Jacobian mean outputs alias");
        R::CheckKernelArgumentBudget<Cells, PerfectGas, VectorReadRows, VectorReadRows, decltype(means), LinearWriteRows, LinearWriteRows, JacobianStatus>();
        if (!rows)
            return;
        const auto stream = ::DNDS::Runtime::CUDAStream(context);
        if (n == 5)
            Freeze<5><<<Blocks(rows), 128, 0, stream>>>(cells, gas, owned, ghost, means, pressure, derivative, status);
        else if (n == 6)
            Freeze<6><<<Blocks(rows), 128, 0, stream>>>(cells, gas, owned, ghost, means, pressure, derivative, status);
        else
            Freeze<7><<<Blocks(rows), 128, 0, stream>>>(cells, gas, owned, ghost, means, pressure, derivative, status);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA Jacobian mean preparation launch failed");
    }
    template <class Cells>
    void FreezeJacobianSignal(R::ExecutionContext context, Cells cells, LinearReadRows owned, LinearReadRows ghost, LinearWriteRows output)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA, "CUDA Jacobian signal requires CUDA");
        CheckLocalCells(context, cells, owned.RowCount() + ghost.RowCount());
        R::ValidateViewDevices(context.device, owned, ghost, output);
        CheckTable(owned, owned.RowCount(), 1);
        CheckTable(ghost, ghost.RowCount(), 1);
        CheckTable(output, owned.RowCount() + ghost.RowCount(), 1);
        DNDS_check_throw_info(!output.data || (!CellKernelDetail::Aliases(cells, output.data) && output.data != owned.data && output.data != ghost.data),
                              "CUDA Jacobian signal output aliases its input");
        R::CheckKernelArgumentBudget<Cells, LinearReadRows, LinearReadRows, LinearWriteRows>();
        if (!output.RowCount())
            return;
        FreezeSignal<<<Blocks(output.RowCount()), 128, 0, ::DNDS::Runtime::CUDAStream(context)>>>(cells, owned, ghost, output);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA Jacobian signal copy launch failed");
    }
    template <class Cells>
    void InitializePerfectGasFluxJacobianDiagonal(R::ExecutionContext context, Cells cells,
                                                  LinearReadRows inverseTau, MatrixWriteRows diagonal, JacobianStatus status,
                                                  LocalRowSelection selected, const RigidFrameParameters &frame,
                                                  real physicalMass, real scale, int components, bool fullBlock, bool rowMajorBlocks)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && components >= 5 && components <= 7 &&
                                  std::isfinite(physicalMass) && physicalMass >= 0 && std::isfinite(scale) && scale >= 0,
                              "unsupported CUDA Jacobian diagonal request");
        R::ValidateViewDevices(context.device, cells, inverseTau, diagonal, status, selected);
        CheckTable(inverseTau, diagonal.RowCount(), 1);
        CheckTable(diagonal, diagonal.RowCount(), fullBlock ? components * components : components);
        DNDS_check_throw_info(cells.NumCell() >= diagonal.RowCount() && status.RowCount() == diagonal.RowCount() &&
                                  (!diagonal.data || (diagonal.data != inverseTau.data && !CellKernelDetail::Aliases(cells, diagonal.data))),
                              "CUDA Jacobian diagonal shape or alias differs");
        R::CheckKernelArgumentBudget<Cells, LinearReadRows, MatrixWriteRows, JacobianStatus, LocalRowSelection,
                                     RigidFrameParameters, real, real, int, bool, bool>();
        if (!selected.RowCount())
            return;
        Initialize<<<Blocks(selected.RowCount()), 128, 0, ::DNDS::Runtime::CUDAStream(context)>>>(
            cells, inverseTau, diagonal, status, selected, frame, physicalMass, scale, components, fullBlock, rowMajorBlocks);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA Jacobian diagonal initialization launch failed");
    }
    void FreezeJacobianMeans(R::ExecutionContext context, const PerfectGas &gas,
                             VectorReadRows owned, VectorReadRows ghost, R::ArrayView<real, R::AccessBoundsChecks, R::UniformTableRows> means,
                             LinearWriteRows pressure, LinearWriteRows derivative, JacobianStatus status)
    {
        FreezeJacobianMeans(context, CellKernelDetail::SelectedRows{{}, owned.RowCount() + ghost.RowCount()}, gas, owned, ghost, means, pressure, derivative, status);
    }
    void FreezeJacobianSignal(R::ExecutionContext context, LinearReadRows owned, LinearReadRows ghost, LinearWriteRows output)
    {
        FreezeJacobianSignal(context, CellKernelDetail::SelectedRows{{}, owned.RowCount() + ghost.RowCount()}, owned, ghost, output);
    }
    void InitializePerfectGasFluxJacobianDiagonal(R::ExecutionContext context, JacobianCellMetrics cells,
                                                  LinearReadRows inverseTau, MatrixWriteRows diagonal, JacobianStatus status,
                                                  LocalRowSelection selected, const RigidFrameParameters &frame,
                                                  real physicalMass, real scale, int components, bool fullBlock, bool rowMajorBlocks)
    {
        InitializePerfectGasFluxJacobianDiagonal(context, CFV::StoredFiniteVolumeCellView{cells, cells.RowCount()}, inverseTau, diagonal, status, selected, frame, physicalMass, scale, components, fullBlock, rowMajorBlocks);
    }
    template void FreezeJacobianMeans(R::ExecutionContext context, CFV::StoredFiniteVolumeCellView cells, const PerfectGas &gas,
                                      VectorReadRows owned, VectorReadRows ghost, R::ArrayView<real, R::AccessBoundsChecks, R::UniformTableRows> means,
                                      LinearWriteRows pressure, LinearWriteRows derivative, JacobianStatus status);
    template void FreezeJacobianMeans(R::ExecutionContext context, CFV::CartesianFiniteVolumeCellView<2> cells, const PerfectGas &gas,
                                      VectorReadRows owned, VectorReadRows ghost, R::ArrayView<real, R::AccessBoundsChecks, R::UniformTableRows> means,
                                      LinearWriteRows pressure, LinearWriteRows derivative, JacobianStatus status);
    template void FreezeJacobianMeans(R::ExecutionContext context, CFV::CartesianFiniteVolumeCellView<3> cells, const PerfectGas &gas,
                                      VectorReadRows owned, VectorReadRows ghost, R::ArrayView<real, R::AccessBoundsChecks, R::UniformTableRows> means,
                                      LinearWriteRows pressure, LinearWriteRows derivative, JacobianStatus status);
    template void FreezeJacobianMeans(R::ExecutionContext context, CellKernelDetail::SelectedRows cells, const PerfectGas &gas,
                                      VectorReadRows owned, VectorReadRows ghost, R::ArrayView<real, R::AccessBoundsChecks, R::UniformTableRows> means,
                                      LinearWriteRows pressure, LinearWriteRows derivative, JacobianStatus status);
    template void FreezeJacobianSignal(R::ExecutionContext context, CFV::StoredFiniteVolumeCellView cells, LinearReadRows owned, LinearReadRows ghost, LinearWriteRows output);
    template void FreezeJacobianSignal(R::ExecutionContext context, CFV::CartesianFiniteVolumeCellView<2> cells, LinearReadRows owned, LinearReadRows ghost, LinearWriteRows output);
    template void FreezeJacobianSignal(R::ExecutionContext context, CFV::CartesianFiniteVolumeCellView<3> cells, LinearReadRows owned, LinearReadRows ghost, LinearWriteRows output);
    template void FreezeJacobianSignal(R::ExecutionContext context, CellKernelDetail::SelectedRows cells, LinearReadRows owned, LinearReadRows ghost, LinearWriteRows output);
    template void InitializePerfectGasFluxJacobianDiagonal(R::ExecutionContext context, CFV::StoredFiniteVolumeCellView cells,
                                                           LinearReadRows inverseTau, MatrixWriteRows diagonal, JacobianStatus status,
                                                           LocalRowSelection selected, const RigidFrameParameters &frame,
                                                           real physicalMass, real scale, int components, bool fullBlock, bool rowMajorBlocks);
    template void InitializePerfectGasFluxJacobianDiagonal(R::ExecutionContext context, CFV::CartesianFiniteVolumeCellView<2> cells,
                                                           LinearReadRows inverseTau, MatrixWriteRows diagonal, JacobianStatus status,
                                                           LocalRowSelection selected, const RigidFrameParameters &frame,
                                                           real physicalMass, real scale, int components, bool fullBlock, bool rowMajorBlocks);
    template void InitializePerfectGasFluxJacobianDiagonal(R::ExecutionContext context, CFV::CartesianFiniteVolumeCellView<3> cells,
                                                           LinearReadRows inverseTau, MatrixWriteRows diagonal, JacobianStatus status,
                                                           LocalRowSelection selected, const RigidFrameParameters &frame,
                                                           real physicalMass, real scale, int components, bool fullBlock, bool rowMajorBlocks);
}
