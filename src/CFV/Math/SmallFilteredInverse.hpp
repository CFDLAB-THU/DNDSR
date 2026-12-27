#pragma once

#include "DNDS/Core/Defines.hpp"
#include <cmath>
#include <limits>

namespace DNDS::CFV::Math
{
    struct SmallInverseDiagnostics
    {
        int modes = 0, rank = 0, sweeps = 0;
        real relativeCutoff = 0, rawCondition = 0, retainedCondition = 0;
    };

    /// Fixed-capacity one-sided Jacobi SVD, without forming A^T A. Input is
    /// rows x columns and output columns x rows, both column-major. Scratch is
    /// bounded by capacities, never allocated or retained per mesh cell. Wide
    /// matrices are factored through their transpose. Strict spectral filtering
    /// matches HardEigen::EigenSVDInverse: equality is discarded, zero cutoffs
    /// retain every strictly positive mode. False means invalid/nonrepresentable
    /// input/output or a nonconverged bounded iteration; callers must propagate
    /// failure rather than using a partially written inverse.
    /// b and v require rows*columns and min(rows,columns)^2 entries. They
    /// must be disjoint from each other and the result. For a tall or square
    /// input, b may reuse its storage after the initial scale scan.
    template <int MaxRows, int MaxColumns = MaxRows>
    DNDS_DEVICE_CALLABLE bool SmallFilteredInverseWithWorkspace(const real *input, int rows, int columns,
                                                                real *inverse, real relativeCutoff, real absoluteCutoff,
                                                                SmallInverseDiagnostics &diagnostics, real *b, real *v,
                                                                int maximumSweeps = 64)
    {
        static_assert(MaxRows > 0 && MaxColumns > 0);
        constexpr int MaxModes = MaxRows < MaxColumns ? MaxRows : MaxColumns;
        diagnostics = {};
        if (!input || !inverse || !b || !v || (input == b && rows < columns) ||
            rows <= 0 || columns <= 0 || rows > MaxRows || columns > MaxColumns ||
            maximumSweeps <= 0 || !std::isfinite(relativeCutoff) || relativeCutoff < 0 ||
            !std::isfinite(absoluteCutoff) || absoluteCutoff < 0)
            return false;
        const bool transpose = rows < columns;
        const int m = transpose ? columns : rows, n = transpose ? rows : columns;
        diagnostics.modes = n;
        real scale = 0;
        for (int i = 0; i < rows * columns; ++i)
        {
            if (!std::isfinite(input[i]))
                return false;
            const real value = std::abs(input[i]);
            if (value > scale)
                scale = value;
        }
        for (int i = 0; i < n * n; ++i)
            v[i] = 0;
        for (int col = 0; col < n; ++col)
        {
            v[col + n * col] = 1;
            for (int row = 0; row < m; ++row)
                b[row + m * col] = scale ? (transpose ? input[col + rows * row] : input[row + rows * col]) / scale : 0;
        }
        // Scaled sum-of-squares preserves tiny column norms. In particular,
        // the zero-cutoff contract must not square a positive mode to zero.
        const auto norm = [&](int column)
        {
            real largest = 0, sum = 1;
            for (int row = 0; row < m; ++row)
            {
                const real value = std::abs(b[row + m * column]);
                if (value == 0)
                    continue;
                if (value > largest)
                {
                    const real ratio = largest / value;
                    sum = 1 + sum * ratio * ratio;
                    largest = value;
                }
                else
                {
                    const real ratio = value / largest;
                    sum += ratio * ratio;
                }
            }
            return largest * std::sqrt(sum);
        };
        bool converged = false;
        for (int sweep = 0; sweep < maximumSweeps; ++sweep)
        {
            bool changed = false;
            for (int p = 0; p < n; ++p)
                for (int q = p + 1; q < n; ++q)
                {
                    const real np = norm(p), nq = norm(q);
                    if (np == 0 || nq == 0)
                        continue;
                    real correlation = 0;
                    for (int row = 0; row < m; ++row)
                        correlation += (b[row + m * p] / np) * (b[row + m * q] / nq);
                    if (std::abs(correlation) <= 8 * std::numeric_limits<real>::epsilon())
                        continue;
                    const real ratio = np >= nq ? nq / np : np / nq;
                    const real delta = np >= nq ? ratio * ratio - 1 : 1 - ratio * ratio;
                    const real cross = ratio * correlation;
                    const real denominator = std::abs(delta) + std::hypot(delta, 2 * cross);
                    const real t = denominator ? (delta < 0 ? -1 : 1) * 2 * cross / denominator : 0;
                    if (t == 0)
                        continue; // The resolvable rotation is zero.
                    const real c = 1 / std::hypot(real(1), t), s = c * t;
                    for (int row = 0; row < m; ++row)
                    {
                        const real a = b[row + m * p], d = b[row + m * q];
                        b[row + m * p] = c * a - s * d;
                        b[row + m * q] = s * a + c * d;
                    }
                    for (int row = 0; row < n; ++row)
                    {
                        const real a = v[row + n * p], d = v[row + n * q];
                        v[row + n * p] = c * a - s * d;
                        v[row + n * q] = s * a + c * d;
                    }
                    changed = true;
                }
            diagnostics.sweeps = sweep + 1;
            if (!changed)
            {
                converged = true;
                break;
            }
        }
        if (!converged)
            return false;
        real singular[MaxModes]{}, lengths[MaxModes]{};
        real largest = 0, smallest = std::numeric_limits<real>::infinity();
        for (int mode = 0; mode < n; ++mode)
        {
            lengths[mode] = norm(mode);
            singular[mode] = lengths[mode] * scale;
            if (!std::isfinite(singular[mode]))
                return false;
            if (singular[mode] > largest)
                largest = singular[mode];
            if (singular[mode] < smallest)
                smallest = singular[mode];
        }
        for (int i = 0; i < rows * columns; ++i)
            inverse[i] = 0;
        real retainedMinimum = std::numeric_limits<real>::infinity();
        for (int mode = 0; mode < n; ++mode)
            if (singular[mode] > absoluteCutoff && (relativeCutoff == 0 || singular[mode] / largest > relativeCutoff))
            {
                const real reciprocal = 1 / singular[mode];
                if (!std::isfinite(reciprocal))
                    return false;
                ++diagnostics.rank;
                if (singular[mode] < retainedMinimum)
                    retainedMinimum = singular[mode];
                for (int row = 0; row < n; ++row)
                    for (int col = 0; col < m; ++col)
                    {
                        const real value = v[row + n * mode] * (b[col + m * mode] / lengths[mode]) * reciprocal;
                        inverse[transpose ? col + columns * row : row + columns * col] += value;
                    }
            }
        for (int i = 0; i < rows * columns; ++i)
            if (!std::isfinite(inverse[i]))
                return false;
        diagnostics.relativeCutoff = largest > 0 ? (relativeCutoff > absoluteCutoff / largest ? relativeCutoff : absoluteCutoff / largest) : relativeCutoff;
        diagnostics.rawCondition = smallest > 0 ? largest / smallest : std::numeric_limits<real>::infinity();
        diagnostics.retainedCondition = diagnostics.rank ? largest / retainedMinimum : std::numeric_limits<real>::infinity();
        return true;
    }

    template <int MaxRows, int MaxColumns = MaxRows>
    DNDS_DEVICE_CALLABLE bool SmallFilteredInverse(const real *input, int rows, int columns,
                                                   real *inverse, real relativeCutoff, real absoluteCutoff,
                                                   SmallInverseDiagnostics &diagnostics, int maximumSweeps = 64)
    {
        constexpr int MaxModes = MaxRows < MaxColumns ? MaxRows : MaxColumns;
        real b[MaxRows * MaxColumns], v[MaxModes * MaxModes];
        return SmallFilteredInverseWithWorkspace<MaxRows, MaxColumns>(input, rows, columns, inverse,
                                                                      relativeCutoff, absoluteCutoff, diagnostics, b, v, maximumSweeps);
    }
}
