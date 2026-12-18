#pragma once
#include "DNDS/Algebra/SmallBlockInverse.hpp"

namespace DNDS::Direct::ScaledBlock
{
    // A row scales by its signed diagonal when that normalization is finite.
    // Otherwise use its largest magnitude. A structural zero row stays zero
    // in the scaled problem. Dividing by divisors avoids overflowing 1/d.
    enum InverseStatus
    {
        Success,
        NonfiniteInput,
        SVDNoConvergence,
        NonfiniteOutput
    };

    struct InverseDetails
    {
        bool svd = false;
        int truncatedModes = 0;
    };

    enum class RowNormalization
    {
        SignedDiagonal,
        MaximumMagnitude
    };

    template <int N, RowNormalization Normalization = RowNormalization::SignedDiagonal>
    DNDS_DEVICE_CALLABLE InverseStatus InvertBlock(const double *block, double *output, InverseDetails *details = nullptr)
    {
        if (details)
            *details = {};
        Direct::SmallDenseMatrix<N> matrix, inverse;
        double divisor[N];
        bool any = false;
        for (int i = 0; i < N; ++i)
        {
            double largest = 0;
            for (int j = 0; j < N; ++j)
            {
                const double x = block[i * N + j];
                if (!std::isfinite(x))
                    return NonfiniteInput;
                largest = std::fmax(largest, std::fabs(x));
            }
            any = any || largest > 0;
            if constexpr (Normalization == RowNormalization::SignedDiagonal)
            {
                const double d = block[i * N + i];
                divisor[i] = d != 0 && std::isfinite(1 / d) && std::isfinite(largest / d) ? d : (largest > 0 ? largest : 1);
            }
            else
                divisor[i] = largest > 0 ? largest : 1;
            for (int j = 0; j < N; ++j)
                matrix(i, j) = block[i * N + j] / divisor[i];
        }
        if (!any)
        {
            if (details)
                details->truncatedModes = N;
            for (int k = 0; k < N * N; ++k)
                output[k] = 0;
            return Success;
        }
        int truncated = 0;
        if (!Direct::TrySmallLUInverse<N, false>(matrix, inverse))
        {
            if (details)
                details->svd = true;
            if (!Direct::SmallSVDInverse<N, false>(matrix, inverse, truncated))
                return SVDNoConvergence;
            if (details)
                details->truncatedModes = truncated;
        }
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
            {
                const double x = inverse(i, j) / divisor[j];
                if (!std::isfinite(x))
                    return NonfiniteOutput;
                output[i * N + j] = x;
            }
        return Success;
    }
}
