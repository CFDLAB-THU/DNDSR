#pragma once

#include "doctest.h"
#include "CFV/Math/SmallFilteredInverse.hpp"
#include "DNDS/Math/HardEigen.hpp"
#include <algorithm>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace SmallFilteredInverseTest
{
    namespace M = DNDS::CFV::Math;
    using Matrix = Eigen::MatrixXd;
    constexpr int Capacity = 32;
    struct Input
    {
        double values[Capacity * Capacity]{};
        int rows = 1, columns = 1, maximumSweeps = 64;
        double relativeCutoff = 0, absoluteCutoff = 0;
        bool nullInput = false, nullOutput = false;
    };
    struct Result
    {
        double values[Capacity * Capacity]{};
        M::SmallInverseDiagnostics diagnostics;
        bool success = false;
    };
    DNDS_DEVICE_CALLABLE inline void Evaluate(const Input &input, Result &result)
    {
        result.success = M::SmallFilteredInverse<Capacity>(input.nullInput ? nullptr : input.values,
                                                           input.rows, input.columns, input.nullOutput ? nullptr : result.values,
                                                           input.relativeCutoff, input.absoluteCutoff, result.diagnostics, input.maximumSweeps);
    }
    struct Sample
    {
        std::string name;
        Input input;
        Matrix expected;
        int rank = 0;
        double rawCondition = 0, retainedCondition = 0, cutoff = 0, tolerance = 2e-11;
        bool success = true, checkRawCondition = true;
    };

    std::vector<Sample> Matrices();
    std::vector<Sample> Failures();

    inline std::vector<Result> Host(const std::vector<Sample> &samples)
    {
        std::vector<Result> results(samples.size());
        for (size_t i = 0; i < samples.size(); ++i)
            Evaluate(samples[i].input, results[i]);
        return results;
    }
    inline void Scalar(double actual, double expected, double tolerance)
    {
        if (std::isinf(expected))
            CHECK(std::isinf(actual));
        else if (expected == 0)
            CHECK(actual == 0);
        else
            CHECK(std::abs(actual / expected - 1) < tolerance);
    }
    inline void Check(const std::vector<Sample> &samples, const std::vector<Result> &results)
    {
        REQUIRE(results.size() == samples.size());
        for (size_t i = 0; i < samples.size(); ++i)
        {
            const auto &sample = samples[i];
            const auto &result = results[i];
            INFO(sample.name);
            REQUIRE(result.success == sample.success);
            CHECK(result.diagnostics.sweeps <= std::max(0, sample.input.maximumSweeps));
            if (!sample.success)
                continue; // A rejected partial inverse is not a numerical result.
            CHECK(result.diagnostics.sweeps > 0);
            CHECK(result.diagnostics.modes == std::min(sample.input.rows, sample.input.columns));
            CHECK(result.diagnostics.rank == sample.rank);
            const Eigen::Map<const Matrix> inverse(result.values, sample.input.columns, sample.input.rows);
            REQUIRE(inverse.allFinite());
            const double scale = sample.expected.cwiseAbs().maxCoeff();
            if (scale == 0)
                CHECK(inverse.cwiseAbs().maxCoeff() == 0);
            else
                CHECK(((inverse - sample.expected) / scale).cwiseAbs().maxCoeff() < sample.tolerance);
            Scalar(result.diagnostics.relativeCutoff, sample.cutoff, sample.tolerance);
            Scalar(result.diagnostics.retainedCondition, sample.retainedCondition, sample.tolerance);
            if (sample.checkRawCondition)
                Scalar(result.diagnostics.rawCondition, sample.rawCondition, sample.tolerance);
        }
    }
}
