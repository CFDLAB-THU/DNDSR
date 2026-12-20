#pragma once
#include "CFV/Math/GradientEvaluation.hpp"
#include <array>

namespace DNDS::CFV::Math
{
    template <int Width>
    struct GradientLocalRow
    {
        real *data;
        DNDS_DEVICE_CALLABLE SpanView<real> operator[](index) const { return {data, Width}; }
        DNDS_DEVICE_CALLABLE real &operator()(index, index j) const { return data[j]; }
    };

    /// Same incidence/component arithmetic as staged gradient then Barth.
    /// The local row is consumed before it is discarded; raw storage is still
    /// written for consumers that require an unlimited gradient.
    template <int Components, int Dimension, class Vectors, class Means, class Boundary>
    DNDS_DEVICE_CALLABLE void EvaluateGradientBarthCell(
        const Detail::GradientKernelView &plan, Detail::GradientBarthGeometry geometry, Vectors vectors,
        Means means, Boundary boundary, Detail::GradientOutput raw, Detail::GradientOutput limited, index cell)
    {
        real gradient[Components * Dimension];
        EvaluateGradientCell(plan, vectors, means, boundary, GradientLocalRow<Components * Dimension>{gradient}, cell, Components);
        for (int j = 0; j < Components * Dimension; ++j)
            raw(cell, j) = gradient[j];
        std::array<real, Components> lower{}, upper{}, positive{}, negative{};
        for (int j = 0; j < Components; ++j)
            lower[j] = upper[j] = means(cell, j);
        for (rowsize slot = 0; slot < rowsize(plan.topology.CellFaces(cell).size()); ++slot)
        {
            const index face = plan.topology.CellFaces(cell)[slot];
            const index other = plan.topology.CellFaceOther(cell, face, slot);
            const int side = plan.topology.CellIsFaceBack(cell, face, slot) ? 0 : 1;
            if (other != UnInitIndex)
            {
                std::array<real, Components> neighbor;
                for (int j = 0; j < Components; ++j)
                    neighbor[j] = means(other, j);
                if (plan.periodic.Rotates(face))
                {
                    const auto old = neighbor;
                    const auto rotation = plan.periodic.OtherRotation(face, side);
                    for (int j = 0; j < Components; ++j)
                        if (const index first = vectors.First(j); first >= 0)
                        {
                            neighbor[j] = 0;
                            for (int k = 0; k < 3; ++k)
                                neighbor[j] += rotation(j - first, k) * old[first + k];
                        }
                }
                for (int j = 0; j < Components; ++j)
                {
                    lower[j] = std::min(lower[j], neighbor[j]);
                    upper[j] = std::max(upper[j], neighbor[j]);
                }
            }
            const Geom::tPoint point{geometry.faces(face, 0), geometry.faces(face, 1), geometry.faces(face, 2)};
            const Geom::tPoint center{geometry.centers(cell, 0), geometry.centers(cell, 1), geometry.centers(cell, 2)};
            const auto displacement = (plan.periodic.FacePoint(face, side, point) - center).eval();
            for (int j = 0; j < Components; ++j)
            {
                real delta = 0;
                for (int d = 0; d < Dimension; ++d)
                    delta += gradient[j * Dimension + d] * displacement[d];
                positive[j] = std::max(positive[j], delta);
                negative[j] = std::min(negative[j], delta);
            }
        }
        for (int j = 0; j < Components; ++j)
        {
            real alpha = 1;
            alpha = std::min(alpha, (upper[j] - means(cell, j)) / (positive[j] + verySmallReal));
            alpha = std::min(alpha, (means(cell, j) - lower[j]) / (-negative[j] + verySmallReal));
            alpha = std::max(real(0), std::min(real(1), alpha));
            for (int d = 0; d < Dimension; ++d)
                limited(cell, j * Dimension + d) = alpha * gradient[j * Dimension + d];
        }
    }
}
