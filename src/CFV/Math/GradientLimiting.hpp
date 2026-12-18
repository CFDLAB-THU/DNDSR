#pragma once

#include "CFV/Detail/GradientKernels.hpp"
#include "CFV/Math/WBAPScalar.hpp"

namespace DNDS::CFV::Math
{
    /// Default dense action; equation-owned matrix-free actions can supply the
    /// same face-local interface without putting thermodynamics in CFV.
    struct DenseGradientCharacteristics
    {
        template <class Values>
        struct FaceAction
        {
            const Values &values;
            index face;
            template <class Row>
            DNDS_DEVICE_CALLABLE void Forward(Row center, SpanView<real> other, SpanView<real> limited,
                                              index first, index count, index dim) const noexcept
            {
                const auto forward = values.forward[face];
                for (index d = 0; d < dim; ++d)
                    for (index i = 0; i < count; ++i)
                    {
                        real a = 0, b = 0;
                        for (index j = 0; j < count; ++j)
                        {
                            const real transform = forward[i + count * j];
                            a += transform * center[(first + j) * dim + d];
                            b += transform * other[(first + j) * dim + d];
                        }
                        limited[(first + i) * dim + d] = WBAPBiway(a, b);
                    }
            }
            DNDS_DEVICE_CALLABLE void Inverse(SpanView<real> limited, SpanView<real> temporary,
                                              index first, index count, index dim) const noexcept
            {
                const auto inverse = values.inverse[face];
                for (index d = 0; d < dim; ++d)
                {
                    for (index i = 0; i < count; ++i)
                    {
                        temporary[i] = 0;
                        for (index j = 0; j < count; ++j)
                            temporary[i] += inverse[i + count * j] * limited[(first + j) * dim + d];
                    }
                    for (index i = 0; i < count; ++i)
                        limited[(first + i) * dim + d] = temporary[i];
                }
            }
        };
        template <class Values>
        DNDS_DEVICE_CALLABLE FaceAction<Values> Face(const Values &values, index face) const noexcept { return {values, face}; }
    };
    /** One physical-gradient 3WBAP level, without polynomial transfer matrices.
     * Neighbor gradients rotate on both spatial and selected equation axes.
     * Only [first,first+count) uses face characteristics; count==0 never reads
     * matrix data. All other components are limited as scalars. The frozen
     * input is never overwritten, so selected cells are independent.
     * Optional static component/dimension bounds must match the input row;
     * validated CUDA wrappers supply them, while CPU callers use runtime bounds.
     * @pre scratch has at least six times the gradient row width elements.
     */
    template <int StaticComponents = 0, int StaticDimension = 0, class Plan, class Vectors, class Values, class Output, class Transform = DenseGradientCharacteristics>
    DNDS_DEVICE_CALLABLE void LimitGradientCell(const Plan &plan, Vectors vectors,
                                                const Values &values, Output output,
                                                index iCell, SpanView<real> scratch, Transform transform = {}) noexcept
    {
        const auto center = values.input[iCell];
        const auto result = output[iCell];
        const index dim = StaticDimension ? StaticDimension : plan.dimension;
        const index width = StaticComponents ? StaticComponents * dim : center.size();
        const index components = StaticComponents ? StaticComponents : width / dim;
        for (index j = 0; j < width; ++j)
            result[j] = center[j];
        if (values.activated)
        {
            DNDS_HD_assert(std::isfinite(values.indicator(iCell, 0)));
            if (values.indicator(iCell, 0) < values.threshold)
                return;
        }
        const auto other = scratch.Subspan(0, width), limited = scratch.Subspan(width, width),
                   up = scratch.Subspan(2 * width, width), down = scratch.Subspan(3 * width, width),
                   valid = scratch.Subspan(4 * width, width), temporary = scratch.Subspan(5 * width, width);
        for (index j = 0; j < width; ++j)
        {
            up[j] = down[j] = values.centerWeight;
            valid[j] = 1;
        }
        const real epsilon = std::pow(verySmallReal, .25);
        const auto faces = plan.Faces(iCell);
        index boundaryOrdinal = 0;
        for (rowsize slot = 0; slot < rowsize(faces.size()); ++slot)
        {
            const index iFace = faces[slot];
            index neighbor = plan.Other(iCell, iFace, slot);
            const bool mirror = neighbor == UnInitIndex;
            if (mirror)
            {
                if (!plan.Mirror(iCell, iFace, slot, boundaryOrdinal))
                    continue;
                neighbor = iCell;
            }
            const bool rotated = mirror || plan.periodic.Rotates(iFace);
            const int side = rotated && !plan.Back(iCell, iFace, slot) ? 1 : 0;
            const auto rotation = mirror ? plan.Reflection(iFace) : rotated ? plan.periodic.OtherRotation(iFace, side)
                                                                            : Geom::tGPoint::Identity().eval();
            if (!rotated)
                for (index j = 0; j < width; ++j)
                    other[j] = values.input(neighbor, j);
            else
                for (index component = 0; component < components; ++component)
                {
                    const index first = vectors.First(component);
                    for (index d = 0; d < dim; ++d)
                    {
                        real value = 0;
                        if (first < 0)
                            for (index k = 0; k < dim; ++k)
                                value += rotation(d, k) * values.input(neighbor, component * dim + k);
                        else
                            for (index v = 0; v < 3; ++v)
                                for (index k = 0; k < dim; ++k)
                                    value += rotation(component - first, v) *
                                             values.input(neighbor, (first + v) * dim + k) * rotation(d, k);
                        other[component * dim + d] = value;
                    }
                }
            const index first = values.first, count = values.count;
            const auto characteristic = transform.Face(values, iFace);
            if (count)
                characteristic.Forward(center, other, limited, first, count, dim);
            for (index component = 0; component < components; ++component)
                if (component < first || component >= first + count)
                    for (index d = 0; d < dim; ++d)
                        limited[component * dim + d] = WBAPBiway(center[component * dim + d], other[component * dim + d]);
            if (count)
                characteristic.Inverse(limited, temporary, first, count, dim);
            for (index j = 0; j < width; ++j)
            {
                const real value = limited[j];
                if (value == 0)
                {
                    valid[j] = 0;
                    continue;
                }
                const real ratio = WBAPClampedRatio(center[j], value, epsilon);
                const real r2 = ratio * ratio;
                up[j] += r2 * ratio;
                down[j] += r2 * r2;
            }
        }
        for (index j = 0; j < width; ++j)
            result[j] = valid[j] == 0 ? 0 : center[j] * up[j] / down[j];
    }
}
