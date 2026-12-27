#pragma once

#include "CartesianGradient.hpp"
#include "ImmersedKernels.hpp"
#include "CFV/Math/GradientEvaluation.hpp"
#include "CFV/Math/GradientLimiting.hpp"

namespace DNDS::CFV::Detail
{
    template <int dim>
    struct CartesianRadialGradientCellView
    {
        const CartesianGradientView<dim> &plan;
        const typename CartesianGradientView<dim>::RadialWeights &weights;
        static constexpr int dimension = dim;
        CartesianTranslationVectorFrame periodic;
        DNDS_DEVICE_CALLABLE index Select(index) const { return 0; }
        DNDS_DEVICE_CALLABLE auto Faces(index cell) const { return plan.Faces(cell); }
        DNDS_DEVICE_CALLABLE index Other(index cell, index face, rowsize slot) const { return plan.Other(cell, face, slot); }
        DNDS_DEVICE_CALLABLE bool Back(index cell, index face, rowsize slot) const { return plan.Back(cell, face, slot); }
        DNDS_DEVICE_CALLABLE index BoundaryRow(index cell, index face, rowsize slot) const { return plan.BoundaryRow(cell, face, slot); }
        DNDS_DEVICE_CALLABLE real Weight(index, index, index, rowsize slot, int direction) const { return weights.values[3 * slot + direction]; }
    };
    /// Runtime component count, constant-size per-component scratch. Raw output
    /// is the ordinary gradient and remains available to viscous consumers.
    template <int dim>
    DNDS_DEVICE_CALLABLE void CartesianGradientCell(const CartesianGradientView<dim> &plan,
                                                    const GradientVectorRanges &vectors, const GradientField &mean, const GradientInput &boundary,
                                                    const GradientOutput &raw, const GradientOutput &limited, bool barth, index cell)
    {
        if (!plan.IsActive(cell))
            return;
        if (const auto entry = plan.immersed.Find(cell); entry >= 0)
            ImmersedGradient<dim>(plan, entry, mean, boundary, raw);
        else if (plan.axisymmetric)
        {
            const auto weights = plan.PrepareRadialWeights(cell);
            // Setup checks every immutable row before publication. This guard
            // also detects device-specific nonconvergence/rounding; it is not
            // inferred from the host check and never consumes a partial fit.
            if (!weights.valid)
            {
                // Numerical convergence is not a debug assertion. This API
                // has no status destination, so never publish stale output
                // when device assertions were disabled at configuration.
#if defined(__CUDA_ARCH__)
                device_assert_fail("radial Cartesian gradient factorization", __FILE__, __LINE__);
#else
                DNDS::assert_false_info("radial Cartesian gradient factorization", __FILE__, __LINE__,
                                        "bounded local inverse failed after geometry admission");
#endif
                return;
            }
            Math::EvaluateGradientCell(CartesianRadialGradientCellView<dim>{plan, weights, {}}, vectors,
                                       mean, boundary, raw, cell, mean.owned.Width());
        }
        else
            Math::EvaluateGradientCell(plan, vectors, mean, boundary, raw, cell, mean.owned.Width());
        if (!barth)
            return;
        const auto faces = plan.activeFaces.CellFaces(cell);
        for (index component = 0; component < mean.owned.Width(); ++component)
        {
            const real center = mean(cell, component);
            real lower = center, upper = center, positive = 0, negative = 0;
            for (rowsize slot = 0; slot < rowsize(faces.size()); ++slot)
            {
                const auto &link = faces[slot];
                const index other = link.neighbor;
                if (other != UnInitIndex)
                {
                    const real value = mean(other, component);
                    lower = std::min(lower, value);
                    upper = std::max(upper, value);
                }
                const auto displacement = CartesianFaceDisplacement<dim>(plan.mesh, cell, link.face, link.back ? 0u : 1u, plan.axisymmetric);
                real delta = 0;
                for (int direction = 0; direction < dim; ++direction)
                    delta += raw(cell, component * dim + direction) * displacement[direction];
                positive = std::max(positive, delta);
                negative = std::min(negative, delta);
            }
            real alpha = 1;
            alpha = std::min(alpha, (upper - center) / (positive + verySmallReal));
            alpha = std::min(alpha, (center - lower) / (-negative + verySmallReal));
            alpha = std::max(real(0), std::min(real(1), alpha));
            for (int direction = 0; direction < dim; ++direction)
                limited(cell, component * dim + direction) = alpha * raw(cell, component * dim + direction);
        }
    }

    template <int dim>
    DNDS_DEVICE_CALLABLE void CartesianGradientConversionRow(const CartesianGradientView<dim> &plan,
                                                             GradientInput input, GradientOutput output, index row, index firstCell, index modes,
                                                             bool toCoefficients, index firstComponent, index componentCount)
    {
        if (!plan.IsActive(firstCell + row))
            return;
        const real half = .5 * plan.mesh.CellSide(firstCell + row);
        for (index component = firstComponent; component < firstComponent + componentCount; ++component)
        {
            if (toCoefficients)
            {
                for (index mode = 0; mode < modes; ++mode)
                    output(row, component * modes + mode) = 0;
                for (int d = 0; d < dim; ++d)
                {
                    real value = input(row, component * dim + d);
                    if (!plan.identityAxes)
                    {
                        value = 0;
                        for (int k = 0; k < dim; ++k)
                            value += plan.mesh.root.axes[k][d] * input(row, component * dim + k);
                    }
                    output(row, component * modes + d) = half * value;
                }
            }
            else
                for (int d = 0; d < dim; ++d)
                {
                    real value = input(row, component * modes + d);
                    if (!plan.identityAxes)
                    {
                        value = 0;
                        for (int k = 0; k < dim; ++k)
                            value += plan.inverseAxes[k][d] * input(row, component * modes + k);
                    }
                    output(row, component * dim + d) = value / half;
                }
        }
    }
}
