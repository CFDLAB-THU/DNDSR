#include "doctest.h"
#include "CartesianFunctionalFixture.hpp"
#include <Eigen/Eigenvalues>
#include <map>

namespace CartesianFunctionalTest
{
    namespace
    {
        int Factorial(int n) { return n < 2 ? 1 : n == 2 ? 2
                                                         : 6; }
        double Square(double x) { return x * x; }
        Functional Effective(const F::ReconstructionSettings &settings)
        {
            auto value = settings.functional;
            if (settings.HQMWeights)
            {
                value.dirWeightScheme = Functional::DirectionalWeight::HQM_OPT;
                value.geomWeightScheme = Functional::GeometricWeight::HQM_SD;
                value.geomWeightBias = 1;
            }
            return value;
        }
        // Explicit numerical definition, independent of production weighting,
        // Taylor, symmetry, and shared-bank implementation.
        std::array<double, 4> OrderWeights(const Functional &f, int dim, int degree, double area, double distance)
        {
            std::array<double, 4> result{1, 1, .5, 1. / 6};
            double geometric = 1;
            if (f.geomWeightScheme == Functional::GeometricWeight::HQM_SD)
                geometric = f.geomWeightBias + std::pow(std::pow(area, 1. / (dim - 1)) / distance, .5 * f.geomWeightPower);
            if (f.geomWeightScheme == Functional::GeometricWeight::SD_Power)
                geometric = f.geomWeightBias + std::pow(area, .5 * f.geomWeightPower1) * std::pow(distance, .5 * f.geomWeightPower2);
            if (f.dirWeightScheme == Functional::DirectionalWeight::ManualDirWeight ||
                (f.dirWeightScheme == Functional::DirectionalWeight::TEST_OPT && degree < 3))
                result = f.manualDirWeights;
            if (f.dirWeightScheme == Functional::DirectionalWeight::HQM_OPT)
            {
                if (degree == 2)
                    result = {1, .4643, .1559, 1. / 6};
                if (degree == 3)
                    result = {1, .5295, .2117, .2117};
            }
            if (f.dirWeightScheme == Functional::DirectionalWeight::TEST_OPT && degree == 3)
            {
                geometric = 1;
                if (dim == 2)
                {
                    const double ratio = area / distance, x = std::log10(ratio);
                    result[0] = std::sqrt(std::pow(1.00745 + ratio, 1.004));
                    result[1] = result[0] * std::sqrt(.359 - .0674 * std::exp(-Square(x - 5.18e-11) / (2 * Square(.124))));
                    result[2] = result[0] * std::sqrt(.0676 - .0507 * std::exp(-Square(x - 3.15e-10) / (2 * Square(.137))));
                    result[3] = result[0] * std::sqrt(.0529 - .0487 * std::exp(-Square(x - 1.33e-10) / (2 * Square(.167))));
                }
                else
                {
                    // A Cartesian integration patch is a square. Its two
                    // tangential principal spans are its side, not its AABB.
                    const double a = std::sqrt(area) / distance, x = std::log10(std::sqrt(2.) * a);
                    result[0] = std::sqrt(std::pow(1.0031 + .86 * std::pow(a * a, .5327), .98132));
                    result[1] = result[0] * std::sqrt(.3604 - .0774 * std::exp(-.5 * Square((x - 1.8e-10) / .1325)));
                    result[2] = result[0] * std::sqrt(.0676 - .0547 * std::exp(-.5 * Square((x + 2.74e-10) / .1376)));
                    result[3] = result[0] * std::sqrt(.05299 - .0463 * std::exp(-.5 * Square((x - 9.028e-12) / .175)));
                }
            }
            for (auto &value : result)
                value *= geometric;
            return result;
        }
        Matrix Basis(const std::vector<Q::Powers> &orders, const Point &point, double half)
        {
            Matrix result(orders.size(), orders.size() - 1);
            for (I derivative = 0; derivative < result.rows(); ++derivative)
                for (I mode = 0; mode < result.cols(); ++mode)
                    result(derivative, mode) = Q::MonomialDerivative(orders[size_t(mode + 1)], orders[size_t(derivative)], point) /
                                                   std::pow(half, Q::Degree(orders[size_t(derivative)])) -
                                               (derivative == 0 ? Q::CubeMean(orders[size_t(mode + 1)]) : 0);
            return result;
        }
    }
    F::ReconstructionSettings Settings(int degree, Profile profile, Functional::LengthScale length)
    {
        F::ReconstructionSettings result;
        result.maxOrder = degree;
        result.intOrder = 6;
        result.functional.scaleType = length;
        result.functional.scaleMultiplier = .87;
        result.functional.manualDirWeights = {.93, .61, .29, .17};
        result.boundaryDerivativeWeights = {.8, .13, .045, .02};
        result.boundaryZoneWeights[S::WallZone] = {.67, .21, .06, .015};
        result.boundaryZoneWeights[0] = {.91, .17, .035, .008};
        result.bcWeight = 1.13;
        result.jacobiRelax = .73;
        result.sorBlockCells = 3;
        result.coreFirst = true;
        if (profile == Profile::HQM || profile == Profile::Alias)
        {
            result.functional.dirWeightScheme = Functional::DirectionalWeight::HQM_OPT;
            result.functional.geomWeightScheme = Functional::GeometricWeight::HQM_SD;
            result.functional.geomWeightBias = 1;
            result.functional.geomWeightPower = .8;
        }
        if (profile == Profile::Alias)
        {
            result.HQMWeights = true;
            // Valid contradictory inputs prove that the shorthand overrides
            // its three declared fields rather than merely filling defaults.
            result.functional.dirWeightScheme = Functional::DirectionalWeight::ManualDirWeight;
            result.functional.geomWeightScheme = Functional::GeometricWeight::SD_Power;
            result.functional.geomWeightBias = .18;
            result.functional.geomWeightPower1 = .7;
            result.functional.geomWeightPower2 = -.4;
        }
        if (profile == Profile::Test)
        {
            result.functional.dirWeightScheme = Functional::DirectionalWeight::TEST_OPT;
            result.functional.geomWeightScheme = Functional::GeometricWeight::SD_Power;
            result.functional.geomWeightBias = .32;
            result.functional.geomWeightPower1 = .7;
            result.functional.geomWeightPower2 = -.4;
        }
        if (profile == Profile::Manual)
            result.functional.dirWeightScheme = Functional::DirectionalWeight::ManualDirWeight;
        if (profile == Profile::Power || profile == Profile::PowerNoBias || profile == Profile::PowerScaleFree)
        {
            result.functional.geomWeightScheme = Functional::GeometricWeight::SD_Power;
            result.functional.geomWeightBias = profile == Profile::PowerNoBias ? 0 : .43;
            result.functional.geomWeightPower1 = profile == Profile::PowerNoBias ? -.3 : .7;
            result.functional.geomWeightPower2 = profile == Profile::PowerNoBias ? .5 : -.4;
        }
        return result;
    }
    double BoundaryValue(const Point &p, int c)
    {
        return 1 + .3 * c + .17 * (c + 1) * p[0] - .09 * p[1] * p[1] +
               .035 * p[0] * p[1] * p[2] + .027 * (c + 2) * p[2] * p[2] * p[2];
    }
    Matrix Means(const S::Geometry &geometry)
    {
        Matrix result(geometry.physical.centers.size(), Components);
        for (I cell = 0; cell < result.rows(); ++cell)
            for (int c = 0; c < Components; ++c)
            {
                const auto &p = geometry.physical.centers[size_t(cell)];
                result(cell, c) = 1 + .2 * c + std::sin(.8 * p[0] - .3 * p[1] + .19 * p[2] + c);
            }
        return result;
    }
    Matrix Coefficients(const S::Geometry &geometry, int modes)
    {
        Matrix result(geometry.physical.centers.size(), Components * modes);
        for (I cell = 0; cell < result.rows(); ++cell)
            for (int c = 0; c < Components; ++c)
                for (int mode = 0; mode < modes; ++mode)
                {
                    const auto &p = geometry.physical.centers[size_t(cell)];
                    result(cell, c * modes + mode) = .12 * std::sin(p.dot(Point{.7, -.2, .13}) + .41 * mode + c) / (1 + mode);
                }
        return result;
    }
    std::vector<S::CellOperator> Operators(const S::Geometry &geometry, const F::ReconstructionSettings &settings)
    {
        const auto &g = geometry.physical;
        const auto orders = Q::Orders(g.dim, settings.maxOrder);
        const I modes = I(orders.size()) - 1;
        const auto functional = Effective(settings);
        const double a = std::sqrt((3 + 2 * std::sqrt(6. / 5)) / 7), b = std::sqrt((3 - 2 * std::sqrt(6. / 5)) / 7);
        const double wa = (18 - std::sqrt(30.)) / 36, wb = (18 + std::sqrt(30.)) / 36;
        const std::array<double, 4> points{-a, -b, b, a}, weights{wa, wb, wb, wa};
        Point spans = Point::Zero();
        for (int row = 0; row < g.dim; ++row)
            for (int col = 0; col < g.dim; ++col)
                spans[row] += std::abs(g.axes(row, col));
        const double rms = std::sqrt(spans.squaredNorm() / g.dim), maximum = spans.maxCoeff();
        std::vector<S::CellOperator> result(size_t(g.owned));
        for (I cell = 0; cell < g.owned; ++cell)
        {
            auto &op = result[size_t(cell)];
            op.matrix = op.inverse = Matrix::Zero(modes, modes);
            if (!geometry.active[size_t(cell)])
                continue;
            const double half = .5 * g.side[size_t(cell)];
            for (const auto &face : g.cells[size_t(cell)])
            {
                const bool boundary = face.other == DNDS::UnInitIndex;
                const Point center = boundary ? g.centers[size_t(cell)] : g.centers[size_t(face.other)];
                const double otherHalf = boundary ? half : .5 * g.side[size_t(face.other)];
                const double distance = boundary ? 2 * half : (center - g.centers[size_t(cell)]).norm();
                double length = distance;
                if (functional.scaleType == Functional::LengthScale::MeanAACBB)
                    length = .5 * (half + otherHalf) * rms;
                if (functional.scaleType == Functional::LengthScale::CellMax)
                    length = std::max(half, otherHalf) * maximum;
                length *= functional.scaleMultiplier;
                auto orderWeight = OrderWeights(functional, g.dim, settings.maxOrder, face.area, distance);
                if (boundary)
                {
                    const auto found = settings.boundaryZoneWeights.find(face.zone);
                    const auto &bc = found == settings.boundaryZoneWeights.end() ? settings.boundaryDerivativeWeights : found->second;
                    for (int order = 0; order <= settings.maxOrder; ++order)
                        orderWeight[size_t(order)] *= settings.bcWeight * bc[size_t(order)];
                }
                S::FaceOperator block{face.other, Matrix::Zero(modes, modes), Eigen::VectorXd::Zero(modes), Matrix::Zero(modes, Components)};
                const double patchHalf = .5 * std::pow(face.area, 1. / (g.dim - 1));
                for (int sample = 0; sample < (g.dim == 2 ? 4 : 16); ++sample)
                {
                    Point point = face.center;
                    double weight = std::pow(patchHalf, g.dim - 1);
                    int q = sample;
                    for (int axis = 0; axis < g.dim; ++axis)
                        if (axis != face.side / 2)
                        {
                            point += patchHalf * points[size_t(q % 4)] * g.axes.col(axis);
                            weight *= weights[size_t(q % 4)];
                            q /= 4;
                        }
                    const Matrix left = Basis(orders, g.axes.transpose() * (point - g.centers[size_t(cell)]) / half, half);
                    const Matrix right = Basis(orders, g.axes.transpose() * (point - center) / otherHalf, otherHalf);
                    Eigen::VectorXd factors(orders.size());
                    for (size_t derivative = 0; derivative < orders.size(); ++derivative)
                    {
                        const auto powers = orders[derivative];
                        const int degree = Q::Degree(powers);
                        const double multiplicity = double(Factorial(degree)) / (Factorial(powers[0]) * Factorial(powers[1]) * Factorial(powers[2]));
                        factors[I(derivative)] = weight * Square(orderWeight[size_t(degree)]) * std::pow(length, 2 * degree) * multiplicity;
                    }
                    // Frobenius contraction is invariant under the orthogonal
                    // root frame: these physical root-axis derivatives produce
                    // the same scalar functional as physical world derivatives.
                    op.matrix.noalias() += left.transpose() * factors.asDiagonal() * left;
                    block.mean.noalias() += factors[0] * left.row(0).transpose();
                    if (!boundary)
                        block.coupling.noalias() += left.transpose() * factors.asDiagonal() * right;
                    else
                        for (int c = 0; c < Components; ++c)
                            block.boundary.col(c).noalias() += factors[0] * BoundaryValue(point, c) * left.row(0).transpose();
                }
                op.faces.push_back(std::move(block));
            }
            const Eigen::SelfAdjointEigenSolver<Matrix> solver(op.matrix);
            REQUIRE(solver.info() == Eigen::Success);
            const auto eigenvalues = solver.eigenvalues();
            Eigen::VectorXd inverse = Eigen::VectorXd::Zero(modes);
            for (I mode = 0; mode < modes; ++mode)
                if (eigenvalues[mode] > settings.svdAbsoluteTolerance && eigenvalues[mode] > settings.svdTolerance * eigenvalues.maxCoeff())
                    inverse[mode] = 1 / eigenvalues[mode];
            op.inverse = solver.eigenvectors() * inverse.asDiagonal() * solver.eigenvectors().transpose();
        }
        return result;
    }
    DNDS::HardEigen::SVDInverseDiagnostics Diagnostics(const Matrix &matrix, const F::ReconstructionSettings &settings)
    {
        const Eigen::SelfAdjointEigenSolver<Matrix> solver(matrix);
        REQUIRE(solver.info() == Eigen::Success);
        const auto values = solver.eigenvalues();
        REQUIRE(values.minCoeff() > 0);
        const double largest = values.maxCoeff();
        I rank = 0;
        double minimum = largest;
        for (I i = 0; i < values.size(); ++i)
            if (values[i] > settings.svdAbsoluteTolerance && values[i] > settings.svdTolerance * largest)
            {
                ++rank;
                minimum = std::min(minimum, values[i]);
            }
        return {values.size(), rank, std::max(settings.svdTolerance, settings.svdAbsoluteTolerance / largest),
                largest / values.minCoeff(), rank ? largest / minimum : std::numeric_limits<double>::infinity()};
    }
    Eigen::VectorXd Injection(const S::Geometry &geometry, I cell, size_t faceIndex, int sample, const F::ReconstructionSettings &settings)
    {
        const auto &g = geometry.physical;
        const auto &face = g.cells[size_t(cell)][faceIndex];
        REQUIRE(face.other == DNDS::UnInitIndex);
        const double a = std::sqrt((3 + 2 * std::sqrt(6. / 5)) / 7), b = std::sqrt((3 - 2 * std::sqrt(6. / 5)) / 7);
        const double wa = (18 - std::sqrt(30.)) / 36, wb = (18 + std::sqrt(30.)) / 36;
        const std::array<double, 4> points{-a, -b, b, a}, weights{wa, wb, wb, wa};
        const double half = .5 * g.side[size_t(cell)], patchHalf = .5 * std::pow(face.area, 1. / (g.dim - 1));
        Point point = face.center;
        double measure = std::pow(patchHalf, g.dim - 1);
        for (int axis = 0; axis < g.dim; ++axis)
            if (axis != face.side / 2)
            {
                point += patchHalf * points[size_t(sample % 4)] * g.axes.col(axis);
                measure *= weights[size_t(sample % 4)];
                sample /= 4;
            }
        const auto found = settings.boundaryZoneWeights.find(face.zone);
        const auto &boundary = found == settings.boundaryZoneWeights.end() ? settings.boundaryDerivativeWeights : found->second;
        const double weight = OrderWeights(Effective(settings), g.dim, settings.maxOrder, face.area, 2 * half)[0] * settings.bcWeight * boundary[0];
        const auto basis = Basis(Q::Orders(g.dim, settings.maxOrder), g.axes.transpose() * (point - g.centers[size_t(cell)]) / half, half);
        return measure * weight * weight * basis.row(0).transpose();
    }
    void CheckDiagnostics(const DNDS::HardEigen::SVDInverseDiagnostics &actual, const DNDS::HardEigen::SVDInverseDiagnostics &expected)
    {
        CHECK(actual.modes == expected.modes);
        CHECK(actual.rank == expected.rank);
        CHECK(actual.relativeCutoff == doctest::Approx(expected.relativeCutoff).epsilon(4e-8).scale(1));
        CHECK(actual.rawCondition == doctest::Approx(expected.rawCondition).epsilon(4e-8).scale(1));
        if (std::isinf(expected.retainedCondition))
            CHECK(std::isinf(actual.retainedCondition));
        else
            CHECK(actual.retainedCondition == doctest::Approx(expected.retainedCondition).epsilon(4e-8).scale(1));
    }
    Matrix RootToWorldModes(int dim, int degree, const Eigen::Matrix3d &axes, double half, double worldScale)
    {
        const auto powers = Q::Orders(dim, degree);
        const I modes = I(powers.size()) - 1;
        Matrix result = Matrix::Zero(modes, modes);
        for (I rootMode = 0; rootMode < modes; ++rootMode)
        {
            std::map<Q::Powers, double> terms{{Q::Powers{0, 0, 0}, 1}};
            for (int rootAxis = 0; rootAxis < dim; ++rootAxis)
                for (int factor = 0; factor < powers[size_t(rootMode + 1)][rootAxis]; ++factor)
                {
                    std::map<Q::Powers, double> next;
                    for (const auto &[power, value] : terms)
                        for (int worldAxis = 0; worldAxis < dim; ++worldAxis)
                        {
                            auto exponent = power;
                            ++exponent[worldAxis];
                            next[exponent] += value * (worldScale / half) * axes(worldAxis, rootAxis);
                        }
                    terms = std::move(next);
                }
            for (I worldMode = 0; worldMode < modes; ++worldMode)
                if (const auto found = terms.find(powers[size_t(worldMode + 1)]); found != terms.end())
                    result(worldMode, rootMode) = found->second;
        }
        return result;
    }
}
