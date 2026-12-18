#pragma once

#include "Cauchy/Physics/FlowState.hpp"
#include <type_traits>

namespace DNDS::Cauchy
{
    /// Cell-mean mechanical relaxation in the solver coordinate frame. The
    /// caller supplies rate=chi/tau for an active cell. This record owns no
    /// geometry; the solid classification remains in Geom.
    struct BodyForcingParameters
    {
        real rate = 0;
        Vector3 wallVelocity{};

        DNDS_DEVICE_CALLABLE bool Enabled() const noexcept { return rate > 0; }

        /// Write only the flow block (ACM u,v,w,p or gas rho,mx,my,mz,E).
        /// Density and other state validity are checked by the source operator.
        /// The zero-rate branch does not read the input state.
        template <bool ACM>
        DNDS_DEVICE_CALLABLE void Evaluate(const real *mean, real *source) const noexcept
        {
            constexpr int n = ACM ? 4 : 5;
            for (int j = 0; j < n; ++j)
                source[j] = 0;
            if (!Enabled())
                return;
            if constexpr (ACM)
                for (int d = 0; d < 3; ++d)
                    source[d] = -rate * (mean[d] - wallVelocity[d]);
            else
                for (int d = 0; d < 3; ++d)
                {
                    const real u = mean[d + 1] / mean[0];
                    source[d + 1] = -rate * (mean[d + 1] - mean[0] * wallVelocity[d]);
                    source[4] += u * source[d + 1];
                }
        }

        /// Positive dS/dU, row-major in the flow block with the supplied row
        /// stride. Matrix assembly supplies the minus sign, volume and time
        /// weight. Other equation blocks are not touched.
        template <bool ACM>
        DNDS_DEVICE_CALLABLE void Derivative(const real *mean, real *matrix, int rowStride) const noexcept
        {
            constexpr int n = ACM ? 4 : 5;
            for (int row = 0; row < n; ++row)
                for (int col = 0; col < n; ++col)
                    matrix[row * rowStride + col] = 0;
            if (!Enabled())
                return;
            if constexpr (ACM)
                for (int d = 0; d < 3; ++d)
                    matrix[d * rowStride + d] = -rate;
            else
                for (int d = 0; d < 3; ++d)
                {
                    const real u = mean[d + 1] / mean[0];
                    matrix[(d + 1) * rowStride] = rate * wallVelocity[d];
                    matrix[(d + 1) * rowStride + d + 1] = -rate;
                    matrix[4 * rowStride] += rate * u * u;
                    matrix[4 * rowStride + d + 1] = rate * (wallVelocity[d] - 2 * u);
                }
        }
    };
    static_assert(std::is_trivially_copyable_v<BodyForcingParameters> &&
                  std::is_standard_layout_v<BodyForcingParameters>);
}
