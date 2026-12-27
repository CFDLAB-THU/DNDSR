#pragma once

#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels.hpp"
#include <cuda_runtime.h>

namespace DNDS::Cauchy::CUDA::Detail
{
    namespace R = Runtime;

    struct GatherRoute
    {
        index auxiliaryFace;
        bool opposite;
        bool changesFrame;
        std::array<real, 9> rotation;
    };

    template <class Geometry>
    __device__ __forceinline__ GatherRoute FluxGatherRoute(const Geometry &geometry, index cell, rowsize slot)
    {
        const auto &stencil = geometry.stencil;
        if constexpr (std::is_same_v<Geometry, RHSGeometry>)
        {
            // Incidence determines the sign. Only a rotated opposite
            // momentum flux needs a transform. No quadrature, centroid,
            // distance or Jacobian sample is consumed by this gather.
            const index face = stencil.topology.CellFaces(cell)[slot];
            const int side = stencil.topology.CellIsFaceBack(cell, face, slot) ? 0 : 1;
            const bool opposite = stencil.IsOppositeEvaluation(face, side);
            GatherRoute result{stencil.routing(face, 0).auxiliaryFace, opposite, opposite && stencil.metric.periodic.Rotates(face), {}};
            if (result.changesFrame)
            {
                const auto rotation = stencil.metric.periodic.OtherRotation(face, side);
                for (int d = 0; d < 9; ++d)
                    result.rotation[d] = rotation.data()[d];
            }
            return result;
        }
        else
        {
            // Cartesian periodicity only translates. The active incidence
            // already records whether both parents participate, including
            // distinct slots on a self-periodic cell. A one-sided face is
            // evaluated from its active parent even when that is parent one.
            const auto incidence = stencil.topology.Incidence(cell, slot);
            const auto &route = stencil.routing(incidence.face, 0);
            const int side = incidence.back ? 0 : 1;
            const bool opposite = route.internalInterfaceSide >= 0
                                      ? side != route.internalInterfaceSide
                                      : !incidence.back && incidence.kind == Geom::TreeOverset::ActiveFaceKind::Neighbor;
            return {route.auxiliaryFace, opposite, false, {}};
        }
    }

    template <int Components, class Input, class Output, class GeometryView>
    __global__ void GatherFluxCellRows(GeometryView published, Input faces, Input lowFaces,
                                       R::ArrayView<const NumericalStatus, R::AccessBoundsChecks, R::FixedRows<1>> faceStatus,
                                       Output output, Output lowOutput, RHSStatus status, RHSIndices selected, bool produceLow, int momentumFirst)
    {
        const auto &geometry = published(0, 0);
        selected.Visit([&](auto rowAt)
                       {
            for (index iRow = index(blockIdx.x) * blockDim.x + threadIdx.x; iRow < selected.RowCount(); iRow += index(gridDim.x) * blockDim.x)
            {
                const index iCell = rowAt(iRow);
                std::array<real, Components> sum{}, lowSum{};
                NumericalStatus cellStatus;
                const auto cellFaces = geometry.stencil.topology.CellFaces(iCell);
                for (rowsize slot = 0; slot < cellFaces.size(); ++slot)
                {
                    const auto sample = FluxGatherRoute(geometry, iCell, slot);
                    const index iFace = sample.auxiliaryFace;
                    const auto failure = faceStatus(iFace, 0);
                    if (!failure)
                    {
                        cellStatus = failure.At(iCell, failure.point);
                        break;
                    }
                    const bool opposite = sample.opposite;
                    std::array<real, Components> value{}, low{};
                    for (int j = 0; j < Components; ++j)
                    {
                        value[j] = (opposite ? -1 : 1) * faces(iFace, j);
                        if (produceLow)
                            low[j] = (opposite ? -1 : 1) * lowFaces(iFace, j);
                    }
                    if (opposite && sample.changesFrame)
                    {
                        const auto old = value, oldLow = low;
                        for (int d = 0; d < 3; ++d)
                        {
                            value[momentumFirst + d] = 0;
                            if (produceLow)
                                low[momentumFirst + d] = 0;
                            for (int k = 0; k < 3; ++k)
                            {
                                value[momentumFirst + d] += sample.rotation[d + 3 * k] * old[momentumFirst + k];
                                if (produceLow)
                                    low[momentumFirst + d] += sample.rotation[d + 3 * k] * oldLow[momentumFirst + k];
                            }
                        }
                    }
                    for (int j = 0; j < Components; ++j)
                    {
                        sum[j] += value[j];
                        if (produceLow)
                            lowSum[j] += low[j];
                    }
                }
                status(iCell, 0) = cellStatus;
                if (cellStatus)
                    for (int j = 0; j < Components; ++j)
                    {
                        output(iCell, j) = sum[j];
                        if (produceLow)
                            lowOutput(iCell, j) = lowSum[j];
                    }
            } });
    }
}
