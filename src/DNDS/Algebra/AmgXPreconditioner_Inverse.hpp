#pragma once

namespace DNDS::Algebra
{
    /// Completed diagnostic counts for the custom block inverse. Reason
    /// counts can overlap; truncatedModes counts discarded singular directions.
    struct GuardedAmgXInverseStatistics
    {
        int fallbackBlocks = 0, nonfiniteInputs = 0, rejectedPivots = 0;
        int excessiveGrowth = 0, nonfiniteOutputs = 0;
        int svdBlocks = 0, truncatedModes = 0;
        int failedRow = -1, failureStatus = -1;
    };

    /// Internal application callback. Immutable row-major diagonals remain
    /// available for exceptional-row replay. Completes on the current device.
    int ComputeGuardedAmgXBlockInverse(int rows, int width, const int *diag,
                                       const double *values, double *inverse,
                                       GuardedAmgXInverseStatistics *statistics = nullptr);

    /// AmgX C callback: the same guarded GJ / row-max LU-SVD family for every
    /// caller. Widths 1..10 and 19 are runtime-selected compiled specializations;
    /// other widths fail explicitly. Width 1 retains the checked scalar diagonal.
    int ComputeAmgXBlockInverse(int rows, int width, const int *diag,
                                const double *values, double *inverse);
}
