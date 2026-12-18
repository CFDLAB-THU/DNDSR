#include "SmallFilteredInverseFixture.hpp"
#include <random>

namespace SmallFilteredInverseTest
{
    inline Sample FromMatrix(std::string name, const Matrix &matrix, double relative = 0, double absolute = 0)
    {
        Sample sample;
        sample.name = std::move(name);
        sample.input.rows = int(matrix.rows());
        sample.input.columns = int(matrix.cols());
        sample.input.relativeCutoff = relative;
        sample.input.absoluteCutoff = absolute;
        std::copy(matrix.data(), matrix.data() + matrix.size(), sample.input.values);
        // This independently factors the original matrix with Eigen; the
        // production fixed-capacity Jacobi rotation/norm code is never used.
        const Eigen::JacobiSVD<Matrix> svd(matrix, Eigen::ComputeThinU | Eigen::ComputeThinV);
        const auto singular = svd.singularValues();
        const double largest = singular[0], smallest = singular[singular.size() - 1];
        Eigen::VectorXd reciprocal = Eigen::VectorXd::Zero(singular.size());
        double retained = std::numeric_limits<double>::infinity();
        for (Eigen::Index j = 0; j < singular.size(); ++j)
            if (singular[j] > absolute && (relative == 0 || singular[j] / largest > relative))
            {
                reciprocal[j] = 1 / singular[j];
                retained = singular[j];
                ++sample.rank;
            }
        sample.expected = svd.matrixV() * reciprocal.asDiagonal() * svd.matrixU().transpose();
        sample.rawCondition = smallest > 0 ? largest / smallest : std::numeric_limits<double>::infinity();
        sample.retainedCondition = sample.rank ? largest / retained : std::numeric_limits<double>::infinity();
        sample.cutoff = largest > 0 ? std::max(relative, absolute / largest) : relative;
        Matrix baseline;
        const auto diagnostics = DNDS::HardEigen::EigenSVDInverse(matrix, baseline, relative, absolute);
        REQUIRE(diagnostics.rank == sample.rank);
        const double scale = sample.expected.cwiseAbs().maxCoeff();
        if (scale == 0)
            CHECK(baseline.cwiseAbs().maxCoeff() == 0);
        else
            CHECK(((baseline - sample.expected) / scale).cwiseAbs().maxCoeff() < 2e-14);
        return sample;
    }

    inline Matrix Random(int rows, int columns, std::mt19937_64 &generator)
    {
        std::uniform_real_distribution<double> distribution(-1, 1);
        Matrix result(rows, columns);
        for (Eigen::Index i = 0; i < result.size(); ++i)
            result.data()[i] = distribution(generator);
        return result;
    }

    std::vector<Sample> Matrices()
    {
        std::vector<Sample> samples;
        std::mt19937_64 generator(0x63817a42);
        for (int size : {1, 2, 3, 6, 9, 19, 32})
        {
            const Matrix random = Random(size, size, generator);
            samples.push_back(FromMatrix("SPD/" + std::to_string(size), random.transpose() * random + .75 * Matrix::Identity(size, size)));
            samples.push_back(FromMatrix("nonsymmetric/" + std::to_string(size), random + 2 * size * Matrix::Identity(size, size)));
        }
        for (const auto &shape : {std::pair<int, int>{7, 3}, {3, 7}, {32, 19}, {19, 32}})
            samples.push_back(FromMatrix("rectangular/" + std::to_string(shape.first) + "/" + std::to_string(shape.second), Random(shape.first, shape.second, generator)));

        Matrix diagonal = Matrix::Zero(4, 4);
        diagonal.diagonal() << 8, 4, 2, 0;
        samples.push_back(FromMatrix("absolute equality discards", diagonal, 0, 4));
        REQUIRE(samples.back().rank == 1);
        samples.push_back(FromMatrix("relative equality discards", diagonal, .5));
        REQUIRE(samples.back().rank == 1);
        samples.push_back(FromMatrix("combined cutoff", diagonal, .25, 1));
        REQUIRE(samples.back().rank == 2);
        samples.push_back(FromMatrix("entire spectrum discarded", diagonal, 1));
        REQUIRE(samples.back().rank == 0);
        samples.push_back(FromMatrix("zero cutoff exact nullspace", diagonal));
        REQUIRE(samples.back().rank == 3);
        samples.push_back(FromMatrix("zero tall", Matrix::Zero(8, 3)));
        samples.push_back(FromMatrix("zero wide", Matrix::Zero(3, 8)));

        const Matrix left = Random(8, 2, generator), right = Random(2, 5, generator);
        auto deficient = FromMatrix("rank deficient dense", left * right, 1e-12);
        deficient.checkRawCondition = false; // Roundoff resolves an arbitrary nullspace spectrum.
        REQUIRE(deficient.rank == 2);
        samples.push_back(std::move(deficient));
        Matrix upper = Matrix::Identity(5, 5);
        upper(0, 4) = .25;
        upper(1, 3) = -.5;
        Matrix spectrum = Matrix::Zero(5, 5);
        spectrum.diagonal() << 1, .125, .00390625, std::ldexp(1., -24), std::ldexp(1., -32);
        auto ill = FromMatrix("ill conditioned nonnormal", upper * spectrum * upper.inverse());
        // Forward error necessarily scales with the condition number; the
        // nonsymmetric shape remains non-diagonal and has no normal-equation oracle.
        ill.tolerance = 3e-7;
        samples.push_back(std::move(ill));
        samples.push_back(FromMatrix("filtered nonnormal", upper * spectrum * upper.inverse(), std::ldexp(1., -20)));

        const Matrix scaled = Random(6, 4, generator);
        for (int exponent : {-450, 450})
            samples.push_back(FromMatrix("uniform scale/" + std::to_string(exponent), std::ldexp(1., exponent) * scaled));

        // Analytic diagonal inverses protect the zero-cutoff contract below
        // squared-norm underflow, independently of Eigen's own tiny-mode policy.
        for (const auto &shape : {std::pair<int, int>{3, 2}, {2, 3}})
        {
            Sample tiny;
            tiny.name = "positive tiny norm/" + std::to_string(shape.first);
            tiny.input.rows = shape.first;
            tiny.input.columns = shape.second;
            tiny.input.values[0] = 1;
            tiny.input.values[1 + shape.first] = std::ldexp(1., -600);
            tiny.expected = Matrix::Zero(shape.second, shape.first);
            tiny.expected(0, 0) = 1;
            tiny.expected(1, 1) = std::ldexp(1., 600);
            tiny.rank = 2;
            tiny.rawCondition = tiny.retainedCondition = std::ldexp(1., 600);
            samples.push_back(std::move(tiny));
        }
        return samples;
    }

    std::vector<Sample> Failures()
    {
        std::vector<Sample> samples;
        const auto add = [&](const char *name, const Input &input)
        {
            Sample sample;
            sample.name = name;
            sample.input = input;
            sample.success = false;
            samples.push_back(std::move(sample));
        };
        Input base;
        base.values[0] = 1;
        for (int value : {0, -1, Capacity + 1})
        {
            auto input = base;
            input.rows = value;
            add("invalid rows", input);
            input = base;
            input.columns = value;
            add("invalid columns", input);
        }
        for (double value : {-1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        {
            auto input = base;
            input.relativeCutoff = value;
            add("invalid relative cutoff", input);
            input = base;
            input.absoluteCutoff = value;
            add("invalid absolute cutoff", input);
        }
        for (double value : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        {
            auto input = base;
            input.values[0] = value;
            add("nonfinite input", input);
        }
        for (int value : {0, -1})
        {
            auto input = base;
            input.maximumSweeps = value;
            add("invalid sweep bound", input);
        }
        auto input = base;
        input.nullInput = true;
        add("null input", input);
        input = base;
        input.nullOutput = true;
        add("null output", input);
        input = base;
        input.rows = input.columns = 2;
        input.values[2] = input.values[3] = 1;
        input.maximumSweeps = 1;
        add("bounded nonconvergence", input);
        input.maximumSweeps = 64;
        samples.push_back(FromMatrix("bounded retry", Eigen::Map<const Matrix>(input.values, 2, 2)));
        input = base;
        input.values[0] = std::numeric_limits<double>::denorm_min();
        add("unrepresentable reciprocal", input);
        input = base;
        input.rows = input.columns = 2;
        input.values[0] = input.values[1] = input.values[2] = std::numeric_limits<double>::max();
        input.values[3] = -std::numeric_limits<double>::max();
        add("unrepresentable singular value", input);
        return samples;
    }
}
