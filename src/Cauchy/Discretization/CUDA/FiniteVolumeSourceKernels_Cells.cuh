#pragma once
#include "Cauchy/Config/LocalRows.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeSourceKernels_Launch.hpp"
#include "Cauchy/Discretization/RANSReconstruction.hpp"
#include "DNDS/Algebra/BlockIndex.hpp"

namespace DNDS::Cauchy::CUDA::Detail
{
    template <int Width>
    DNDS_HD_INLINE auto CompactSourceRows(const SourceInput &input)
    {
        return Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::FixedRows<Width, Width>>{
            input.data, nullptr, input.rows, Width, Width, nullptr, Runtime::RowLayoutKind::Table, input.device};
    }
    /// Each cell thread integrates its own volume quadrature in stored order.
    /// TODO: compare CTA quadrature-point lanes and shared-memory reduction.
    template <VolumeSourceModel Model, int Components, int D, int Modes, class Request>
    __global__ void EvaluateVolumeSourceCells(Request published, LocalRowSelection selected)
    {
        const auto &request = published;
        constexpr bool Mechanical = Model == VolumeSourceModel::ACM;
        constexpr int flow = Mechanical ? 4 : 5;
        const auto means = CompactSourceRows<Components>(request.means);
        const auto &physics = [&]() -> const auto &
        {
            if constexpr (Mechanical)
                return request.acm(0, 0);
            else
                return request.parameters(0, 0);
        }();
        const bool mean = request.evaluation == SourceEvaluation::MeanDestruction;
        const bool jacobian = request.evaluation != SourceEvaluation::QuadratureResidual;
        const auto &geometry = SourceGeometry(request);
        for (index iRow = index(blockIdx.x) * blockDim.x + threadIdx.x; iRow < selected.RowCount(); iRow += index(gridDim.x) * blockDim.x)
        {
            const index iCell = selected.Visit([&](auto rows)
                                               { return rows(iRow); });
            NumericalStatus status;
            if (!geometry.IsActive(iCell))
            {
                request.status(iCell, 0) = {};
                if (request.preparedDerivative.data)
                    for (index k = 0; k < request.preparedDerivative.Width(); ++k)
                        request.preparedDerivative(iCell, k) = 0;
                continue;
            }
            if (physics.rans.ComponentNumber() + flow != Components || !physics.rans.Supported())
            {
                request.status(iCell, 0) = NumericalStatus{NumericalError::InvalidInput}.At(iCell);
                continue;
            }
            std::array<real, Components - flow> source{}, ransMean{}, destruction{};
            std::array<real, flow> force{};
            std::array<real, flow * flow> forceDerivative{};
            if (request.constitutive)
            {
                if constexpr (Components > flow)
                {
                    for (int j = 0; j < Components - flow; ++j)
                        ransMean[j] = means(iCell, flow + j);
                    const index begin = mean ? iCell : geometry.Begin(iCell);
                    const index end = mean ? iCell + 1 : geometry.End(iCell);
                    for (index iPoint = begin; iPoint < end; ++iPoint)
                    {
                        std::conditional_t<Mechanical, ACM::KernelPoint<Components>, PerfectGasKernelPoint<Components>> point;
                        constexpr int modes = Modes;
                        real basis[4][19];
                        if constexpr (modes > 0)
                            geometry.Fill(iCell, iPoint, 1 + D, basis);
                        for (int j = 0; j < Components; ++j)
                        {
                            if constexpr (modes > 0)
                            {
                                const auto coeff = CompactSourceRows<Components * Modes>(request.coefficients)[iCell];
                                point.values[j] = means(iCell, j);
                                for (int m = 0; m < modes; ++m)
                                    point.values[j] += basis[0][m] * coeff[j * modes + m];
                                for (int d = 0; d < D; ++d)
                                {
                                    real derivative = 0;
                                    for (int m = 0; m < modes; ++m)
                                        derivative += basis[1 + d][m] * coeff[j * modes + m];
                                    point.gradients[j][d] = derivative;
                                }
                                continue;
                            }
                            point.values[j] = (mean || request.cellInputs) ? means(iCell, j) : request.samples(iPoint, j);
                            for (int d = 0; d < D; ++d)
                                point.gradients[j][d] = request.gradients[d](request.cellInputs ? iCell : iPoint, j);
                        }
                        if (!mean)
                        {
                            const RANSReconstructionView rans{physics.rans.kind, Components - flow};
                            const SpanView<real> values{point.values.data() + flow, Components - flow};
                            rans.RepairPoint(ransMean, values);
                        }
                        const real wall = mean ? request.wallMean(iCell, 0) : request.wallPoints(iCell, iPoint - begin);
                        const real weight = mean ? geometry.CellVolume(iCell) : geometry.Weight(iPoint);
                        const auto evaluate = [&](const auto &input) -> NumericalResult<std::array<real, 2>>
                        {
                            if (request.preparedDerivative.data)
                            {
                                const auto derivative = Physics::RANS::TrySource(physics.rans, input, 1);
                                if (!derivative)
                                    return derivative.status;
                                for (int j = 0; j < Components - flow; ++j)
                                    destruction[j] += weight * derivative.value[j];
                            }
                            return Physics::RANS::TrySource(physics.rans, input, jacobian ? 1 : 0);
                        };
                        const auto value = [&]() -> NumericalResult<std::array<real, 2>>
                        {
                            if constexpr (Mechanical)
                                return evaluate(point.Turbulence(physics, wall, request.CellLength(iCell)));
                            else
                            {
                                if (physics.dimension != D)
                                    return NumericalStatus{NumericalError::InvalidInput};
                                const auto properties = TryPerfectGasPoint(physics.gas, point.Flow(), true);
                                if (!properties)
                                    return properties.status;
                                return evaluate(point.RANSPoint(properties.value, wall, request.CellLength(iCell)));
                            }
                        }();
                        if (!value)
                        {
                            status = value.status.At(iCell, iPoint);
                            break;
                        }
                        for (int j = 0; j < Components - flow; ++j)
                            source[j] += weight * value.value[j];
                    }
                }
                else
                    status = NumericalStatus{NumericalError::InvalidInput}.At(iCell);
            }
            auto forcing = request.forcing;
            if (forcing.Enabled())
                forcing.rate *= geometry.BodyForcingWeight(iCell);
            if (status && forcing.Enabled())
            {
                std::array<real, flow> value{};
                for (int j = 0; j < flow; ++j)
                {
                    value[j] = means(iCell, j);
                    if (!std::isfinite(value[j]))
                        status = NumericalStatus{NumericalError::InvalidState}.At(iCell);
                }
                if constexpr (!Mechanical)
                    if (status)
                    {
                        const auto properties = TryPerfectGasPoint(physics.gas, FlowState{value[0], value[1], value[2], value[3], value[4]}, false);
                        if (!properties)
                            status = properties.status.At(iCell);
                    }
                const real volume = geometry.CellVolume(iCell);
                if (!(std::isfinite(volume) && volume > 0))
                    status = NumericalStatus{NumericalError::InvalidState}.At(iCell);
                if (status)
                {
                    forcing.template Evaluate<Mechanical>(value.data(), force.data());
                    if (jacobian || request.preparedDerivative.data)
                        forcing.template Derivative<Mechanical>(value.data(), forceDerivative.data(), flow);
                    for (int j = 0; j < flow; ++j)
                    {
                        force[j] *= volume;
                        if (!std::isfinite(force[j]))
                            status = NumericalStatus{NumericalError::InvalidState}.At(iCell);
                    }
                    for (auto &entry : forceDerivative)
                    {
                        entry *= -volume;
                        if (!std::isfinite(entry))
                            status = NumericalStatus{NumericalError::InvalidState}.At(iCell);
                    }
                }
            }
            request.status(iCell, 0) = status;
            if (status && request.preparedDerivative.data)
            {
                const bool dense = request.preparedDerivative.Width() == Components * Components;
                for (int row = 0; row < Components; ++row)
                {
                    if (dense)
                        for (int column = 0; column < Components; ++column)
                            request.preparedDerivative(iCell, row * Components + column) =
                                row < flow && column < flow ? forceDerivative[row * flow + column] : row == column && row >= flow ? destruction[row - flow]
                                                                                                                                  : real(0);
                    else
                        request.preparedDerivative(iCell, row) = row >= flow ? destruction[row - flow] : forceDerivative[row * flow + row];
                }
            }
            if (status && request.constitutive)
                for (int j = 0; j < Components - flow; ++j)
                {
                    const int row = flow + j;
                    auto &entry = request.output(iCell, jacobian && request.fullBlock ? row + Components * row : row);
                    const real value = (jacobian ? request.scale : real(1)) * source[j];
                    if (Mechanical && mean)
                        entry = value;
                    else
                        entry += value;
                }
            if (status && forcing.Enabled())
            {
                if (jacobian)
                {
                    for (int row = 0; row < flow; ++row)
                        for (int column = 0; column < flow; ++column)
                            if (request.fullBlock || row == column)
                                request.output(iCell, request.fullBlock ? Algebra::DenseBlockEntry(row, column, Components, request.rowMajorBlocks) : row) +=
                                    request.scale * forceDerivative[row * flow + column];
                }
                else
                    for (int j = 0; j < flow; ++j)
                    {
                        request.output(iCell, j) += force[j];
                        if (request.lowOutput.data)
                            request.lowOutput(iCell, j) += force[j];
                    }
            }
        }
    }

    template <VolumeSourceModel Model, int C, int D, int M, class Request>
    void LaunchVolumeSourceCells(cudaStream_t stream, Request request, LocalRowSelection rows, unsigned blocks)
    {
        EvaluateVolumeSourceCells<Model, C, D, M><<<blocks, 128, 0, stream>>>(request, rows);
    }
}
