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

    /// The dense 19-mode replay owns a disjoint output block. Scale each
    /// solved LU column on publication, retaining any nonfinite status until
    /// all columns have passed the unscaled LU checks.
    template <int N>
    struct ReplayOutput
    {
        double *output;
        const double *divisor;
        bool bad = false;
        DNDS_DEVICE_CALLABLE double &operator()(int i, int j) { return output[i * N + j]; }
        DNDS_DEVICE_CALLABLE void StoreLU(int i, int j, double value)
        {
            const double scaled = value / divisor[j];
            bad |= !std::isfinite(scaled);
            (*this)(i, j) = scaled;
        }
    };

    /// ReuseOutput allows intermediate writes while block is still needed.
    /// It requires disjoint input and output as in the AmgX callback.
    template <int N, RowNormalization Normalization = RowNormalization::SignedDiagonal, bool ReuseOutput = false>
    DNDS_DEVICE_CALLABLE InverseStatus InvertBlock(const double *block, double *output, InverseDetails *details = nullptr)
    {
        if (details)
            *details = {};
        constexpr bool replay = ReuseOutput && N == 19 && Normalization == RowNormalization::MaximumMagnitude;
        Direct::SmallPartialPivLU<N> lu;
        Direct::SmallDenseMatrix<N> normalized;
        auto &matrix = replay ? lu.factors : normalized;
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
        Direct::SmallDenseMatrix<N> separate;
        ReplayOutput<N> result{output, divisor};
        if constexpr (replay)
        {
            if (Direct::TrySmallLUInverse<N, false>(matrix, result, lu))
                return result.bad ? NonfiniteOutput : Success;
            // LU consumes the single normalized workspace. Only the SVD
            // fallback reloads it. Its right vectors may reuse the output.
            if (details)
                details->svd = true;
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j)
                    matrix(i, j) = block[i * N + j] / divisor[i];
            if (!Direct::SmallSVDInverse<N, false, true>(matrix, result, truncated, matrix, result))
                return SVDNoConvergence;
        }
        else if (!Direct::TrySmallLUInverse<N, false>(matrix, separate))
        {
            if (details)
                details->svd = true;
            if (!Direct::SmallSVDInverse<N, false>(matrix, separate, truncated))
                return SVDNoConvergence;
        }
        if (details)
            details->truncatedModes = truncated;
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
            {
                const double x = (replay ? result(i, j) : separate(i, j)) / divisor[j];
                if (!std::isfinite(x))
                    return NonfiniteOutput;
                output[i * N + j] = x;
            }
        return Success;
    }
}
