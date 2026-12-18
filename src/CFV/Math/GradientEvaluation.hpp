#pragma once

#include "CFV/Detail/GradientKernels.hpp"

namespace DNDS::CFV::Math
{
    /// One independent output cell, preserving the serial incidence summation
    /// order. Periodic momentum rotates on its equation axis; scalar means do
    /// not. Known identity faces bypass component transforms completely.
    template <class Plan, class Vectors, class Field, class Boundary, class Output>
    DNDS_DEVICE_CALLABLE void EvaluateGradientCell(const Plan &plan, Vectors vectors,
                                                   Field mean, Boundary boundary, Output output, index iCell, index components) noexcept
    {
        const auto result = output[iCell];
        for (index j = 0; j < result.size(); ++j)
            result[j] = 0;
        const auto selected = plan.Select(iCell);
        const auto faces = plan.Faces(iCell);
        for (rowsize slot = 0; slot < rowsize(faces.size()); ++slot)
        {
            const index face = faces[slot];
            const index other = plan.Other(iCell, face, slot);
            const index boundaryRow = other == UnInitIndex ? plan.BoundaryRow(iCell, face, slot) : index(UnInitIndex);
            // Pure extrapolation has no prescribed sample or weight in the fit.
            if (other == UnInitIndex && boundaryRow < 0)
                continue;
            const bool rotated = other != UnInitIndex && plan.periodic.Rotates(face);
            const int side = rotated && !plan.Back(iCell, face, slot) ? 1 : 0;
            const auto rotation = rotated ? plan.periodic.OtherRotation(face, side) : Geom::tGPoint::Identity().eval();
            real weights[3]{};
            for (int d = 0; d < plan.dimension; ++d)
                weights[d] = plan.Weight(selected, iCell, face, slot, d);
            for (index component = 0; component < components; ++component)
            {
                real value = other == UnInitIndex ? boundary(boundaryRow, component) : mean(other, component);
                const index first = rotated ? vectors.First(component) : -1;
                if (first >= 0)
                {
                    value = 0;
                    for (int d = 0; d < 3; ++d)
                        value += rotation(component - first, d) * mean(other, first + d);
                }
                const real difference = value - mean(iCell, component);
                for (int d = 0; d < plan.dimension; ++d)
                    result[component * plan.dimension + d] += weights[d] * difference;
            }
        }
    }
    template <class Input, class Output>
    DNDS_DEVICE_CALLABLE void ConvertGradientRow(Detail::GradientCellGeometry cells, Input input, Output output,
                                                 index iRow, index firstCell, int dimension, index modes, bool toCoefficients, index firstComponent = 0, index componentCount = -1) noexcept
    {
        const auto source = input[iRow];
        const auto destination = output[iRow];
        const real scale = cells(firstCell + iRow, 0);
        const index components = toCoefficients ? source.size() / dimension : destination.size() / dimension;
        const index end = componentCount < 0 ? components : firstComponent + componentCount;
        if (toCoefficients)
        {
            for (index j = firstComponent * modes; j < end * modes; ++j)
                destination[j] = 0;
            for (index component = firstComponent; component < end; ++component)
                for (int d = 0; d < dimension; ++d)
                    destination[component * modes + d] = source[component * dimension + d] * scale;
        }
        else
            for (index component = firstComponent; component < end; ++component)
                for (int d = 0; d < dimension; ++d)
                    destination[component * dimension + d] = source[component * modes + d] / scale;
    }
}
