#include "doctest.h"
#include "CartesianSolidNumericsFixture.hpp"
#include <Eigen/Eigenvalues>

namespace CartesianSolidNumericsTest
{
    void Upload(R::Array<double> &array, const Matrix &values)
    {
        R::Array<double> host(array.Layout());
        P::Fill(host, values);
        array.CopyFrom(host, array.GetDevice() == R::Device::Host() ? R::ExecutionContext::Host() : Context()).Wait();
    }
    void Upload(F::FVField &field, const Matrix &values)
    {
        Upload(field.Owned(), values.topRows(field.Owned().RowCount()));
        Upload(field.Ghost(), values.bottomRows(field.Ghost().RowCount()));
    }
    Matrix Poison(const Geometry &g, Matrix values)
    {
        for (I cell = 0; cell < values.rows(); ++cell)
            if (!g.active[size_t(cell)])
                values.row(cell).setConstant(std::numeric_limits<double>::quiet_NaN());
        return values;
    }
    Matrix WithHoleValue(const Geometry &g, Matrix values, double value)
    {
        for (I cell = 0; cell < values.rows(); ++cell)
            if (!g.active[size_t(cell)])
                values.row(cell).setConstant(value);
        return values;
    }
    void Check(const Geometry &g, const R::Array<double> &array, const Matrix &expected, double hole, I first, double tolerance)
    {
        const auto actual = P::Read(array);
        REQUIRE(actual.rows() == expected.rows());
        REQUIRE(actual.cols() == expected.cols());
        for (I cell = 0; cell < actual.rows(); ++cell)
            for (I c = 0; c < actual.cols(); ++c)
            {
                CAPTURE(cell);
                CAPTURE(c);
                CAPTURE(first);
                if (!g.active[size_t(cell + first)])
                {
                    if (std::isnan(hole))
                        CHECK(std::isnan(actual(cell, c)));
                    else
                        CHECK(actual(cell, c) == hole);
                }
                else
                    CHECK(actual(cell, c) == doctest::Approx(expected(cell, c)).epsilon(tolerance).scale(1));
            }
    }
    void CheckMask(const Geometry &g, const F::FiniteVolumePlan &metrics)
    {
        const auto read = metrics.AcquireRead();
        read.VisitTyped([&](const auto &view)
                        {
            using View = std::decay_t<decltype(view)>;
            if constexpr (std::is_same_v<View, F::CartesianFiniteVolumeView<2>> ||
                          std::is_same_v<View, F::CartesianFiniteVolumeView<3>>)
                for (I cell = 0; cell < metrics.NumCellProc(); ++cell)
                    CHECK(view.IsActive(cell) == bool(g.active[size_t(cell)])); });
    }
    namespace
    {
        int Factorial(int n) { return n < 2 ? 1 : n == 2 ? 2
                                                         : 6; }
        Matrix Basis(const std::vector<Q::Powers> &orders, const Point &local, double half)
        {
            Matrix result(orders.size(), orders.size() - 1);
            for (I derivative = 0; derivative < result.rows(); ++derivative)
                for (I mode = 0; mode < result.cols(); ++mode)
                    result(derivative, mode) = Q::MonomialDerivative(orders[size_t(mode + 1)], orders[size_t(derivative)], local) /
                                                   std::pow(half, Q::Degree(orders[size_t(derivative)])) -
                                               (derivative == 0 ? Q::CubeMean(orders[size_t(mode + 1)]) : 0);
            return result;
        }
    }
    std::vector<CellOperator> Operators(const Geometry &geometry, const F::ReconstructionSettings &settings, const Q::Polynomial &polynomial)
    {
        const auto &g = geometry.physical;
        const auto orders = Q::Orders(g.dim, settings.maxOrder);
        const I modes = I(orders.size()) - 1;
        const double a = std::sqrt((3 + 2 * std::sqrt(6. / 5)) / 7), b = std::sqrt((3 - 2 * std::sqrt(6. / 5)) / 7);
        const double wa = (18 - std::sqrt(30.)) / 36, wb = (18 + std::sqrt(30.)) / 36;
        const std::array<double, 4> points{-a, -b, b, a}, weights{wa, wb, wb, wa};
        std::vector<CellOperator> result(size_t(g.owned));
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
                FaceOperator block{face.other, Matrix::Zero(modes, modes), Eigen::VectorXd::Zero(modes), Matrix::Zero(modes, Q::Components)};
                const Point otherCenter = boundary ? g.centers[size_t(cell)] : g.centers[size_t(face.other)];
                const double otherHalf = boundary ? half : .5 * g.side[size_t(face.other)];
                const double distance = boundary ? 2 * half : (otherCenter - g.centers[size_t(cell)]).norm();
                const double faceHalf = .5 * std::pow(face.area, 1. / (g.dim - 1));
                const int normalAxis = face.side / 2;
                for (int sample = 0; sample < (g.dim == 2 ? 4 : 16); ++sample)
                {
                    Point point = face.center;
                    double weight = std::pow(faceHalf, g.dim - 1);
                    int q = sample;
                    for (int axis = 0; axis < g.dim; ++axis)
                        if (axis != normalAxis)
                        {
                            point += faceHalf * points[size_t(q % 4)] * g.axes.col(axis);
                            weight *= weights[size_t(q % 4)];
                            q /= 4;
                        }
                    const Matrix left = Basis(orders, g.axes.transpose() * (point - g.centers[size_t(cell)]) / half, half);
                    const Matrix right = Basis(orders, g.axes.transpose() * (point - otherCenter) / otherHalf, otherHalf);
                    Eigen::VectorXd factors(orders.size());
                    for (size_t derivative = 0; derivative < orders.size(); ++derivative)
                    {
                        const auto powers = orders[derivative];
                        const int degree = Q::Degree(powers);
                        double directional = settings.functional.manualDirWeights[size_t(degree)];
                        if (boundary)
                        {
                            const auto found = settings.boundaryZoneWeights.find(face.zone);
                            const auto &bc = found == settings.boundaryZoneWeights.end() ? settings.boundaryDerivativeWeights : found->second;
                            directional *= settings.bcWeight * bc[size_t(degree)];
                        }
                        const double multiplicity = double(Factorial(degree)) / (Factorial(powers[0]) * Factorial(powers[1]) * Factorial(powers[2]));
                        factors[I(derivative)] = weight * directional * directional *
                                                 std::pow(distance * settings.functional.scaleMultiplier, 2 * degree) * multiplicity;
                    }
                    op.matrix.noalias() += left.transpose() * factors.asDiagonal() * left;
                    block.mean.noalias() += factors[0] * left.row(0).transpose();
                    if (!boundary)
                        block.coupling.noalias() += left.transpose() * factors.asDiagonal() * right;
                    else
                        for (int c = 0; c < Q::Components; ++c)
                            block.boundary.col(c).noalias() += factors[0] * polynomial.Evaluate(point, c) * left.row(0).transpose();
                }
                op.faces.push_back(std::move(block));
            }
            Eigen::SelfAdjointEigenSolver<Matrix> solver(op.matrix);
            REQUIRE(solver.info() == Eigen::Success);
            const auto values = solver.eigenvalues();
            Eigen::VectorXd reciprocal = Eigen::VectorXd::Zero(modes);
            for (I mode = 0; mode < modes; ++mode)
                if (values[mode] > settings.svdAbsoluteTolerance && values[mode] > settings.svdTolerance * values.maxCoeff())
                    reciprocal[mode] = 1 / values[mode];
            op.inverse = solver.eigenvectors() * reciprocal.asDiagonal() * solver.eigenvectors().transpose();
        }
        return result;
    }
    Reference Linear(const Geometry &g, const std::vector<CellOperator> &ops, const Matrix &means, const Matrix &coefficients)
    {
        const I n = coefficients.cols() / Q::Components;
        Reference result{Matrix::Zero(g.physical.owned, coefficients.cols()), Matrix::Zero(g.physical.owned, coefficients.cols()), Matrix::Zero(g.physical.owned, coefficients.cols())};
        for (I cell = 0; cell < g.physical.owned; ++cell)
            if (g.active[size_t(cell)])
                for (int c = 0; c < Q::Components; ++c)
                {
                    const auto &op = ops[size_t(cell)];
                    const Eigen::VectorXd own = coefficients.row(cell).segment(c * n, n);
                    result.action.row(cell).segment(c * n, n) = (op.matrix * own).transpose();
                    result.inverse.row(cell).segment(c * n, n) = (op.inverse * own).transpose();
                    for (const auto &face : op.faces)
                        if (face.other != DNDS::UnInitIndex)
                        {
                            result.action.row(cell).segment(c * n, n) -=
                                (face.coupling * coefficients.row(face.other).segment(c * n, n).transpose()).transpose();
                            result.rhs.row(cell).segment(c * n, n) += (means(face.other, c) - means(cell, c)) * face.mean.transpose();
                        }
                        else
                            result.rhs.row(cell).segment(c * n, n) += face.boundary.col(c).transpose() - means(cell, c) * face.mean.transpose();
                }
        return result;
    }
    Matrix Sweep(const Geometry &g, const std::vector<CellOperator> &ops, const F::ReconstructionSettings &settings,
                 const Matrix &means, const Matrix &coefficients, const Matrix *target, const Eigen::VectorXd *alpha)
    {
        Matrix result = coefficients.topRows(g.physical.owned);
        const auto reference = Linear(g, ops, means, coefficients);
        const I modes = coefficients.cols() / Q::Components;
        const I block = settings.SORInstead ? (settings.sorBlockCells ? settings.sorBlockCells : g.physical.owned) : 1;
        for (I first = 0; first < g.physical.owned; first += block)
        {
            const I end = std::min(first + block, g.physical.owned);
            std::vector<I> order;
            for (int pass = 0; pass < (settings.coreFirst && settings.SORInstead ? 2 : 1); ++pass)
                for (I cell = first; cell < end; ++cell)
                {
                    if (!g.active[size_t(cell)])
                        continue;
                    bool core = true;
                    for (const auto &face : ops[size_t(cell)].faces)
                        core = core && (face.other == DNDS::UnInitIndex || face.other < g.physical.owned);
                    if (!settings.coreFirst || !settings.SORInstead || core == (pass == 0))
                        order.push_back(cell);
                }
            std::vector<uint8_t> completed(size_t(g.physical.owned), 0);
            for (I cell : order)
                for (int c = 0; c < Q::Components; ++c)
                {
                    const auto &op = ops[size_t(cell)];
                    Eigen::VectorXd rhs = reference.rhs.row(cell).segment(c * modes, modes);
                    for (const auto &face : op.faces)
                        if (face.other != DNDS::UnInitIndex)
                            rhs.noalias() += face.coupling *
                                             ((face.other >= first && face.other < end && completed[size_t(face.other)])
                                                  ? result.row(face.other).segment(c * modes, modes).transpose().eval()
                                                  : coefficients.row(face.other).segment(c * modes, modes).transpose().eval());
                    const double penalty = alpha ? (*alpha)[cell] : 0;
                    Eigen::VectorXd next = (1 - penalty) * (op.inverse * rhs);
                    if (target)
                        next += penalty * target->row(cell).segment(c * modes, modes).transpose();
                    result.row(cell).segment(c * modes, modes) = (1 - settings.jacobiRelax) * coefficients.row(cell).segment(c * modes, modes) + settings.jacobiRelax * next.transpose();
                    if (c == Q::Components - 1)
                        completed[size_t(cell)] = 1;
                }
        }
        return result;
    }

    Matrix WBAP(const Geometry &geometry, const F::ReconstructionSettings &settings, const Matrix &input, int order,
                const std::vector<int> &mirrors, const std::vector<I> &vectors, const Eigen::VectorXd &indicator, double threshold)
    {
        // Same independent binomial substitution and rational scalar formula
        // as CartesianWBAPFixture, applied to analytically filtered geometry.
        const auto &g = geometry.physical;
        const auto powers = Q::Orders(g.dim, settings.maxOrder);
        const I modes = I(powers.size()) - 1, components = input.cols() / modes;
        I begin = 0, count = 0;
        for (I mode = 0; mode < modes; ++mode)
        {
            const int degree = Q::Degree(powers[size_t(mode + 1)]);
            begin += degree < order;
            count += degree == order;
        }
        const auto row = [&](I cell)
        {
            Matrix result(modes, components);
            for (I c = 0; c < components; ++c)
                result.col(c) = input.row(cell).segment(c * modes, modes).transpose();
            return result;
        };
        const auto binomial = [](int n, int k)
        { return double(Factorial(n)) / (Factorial(k) * Factorial(n - k)); };
        const long double epsilon = std::pow(static_cast<long double>(DNDS::verySmallReal), .25L);
        const auto ratio = [&](long double center, long double other)
        {
            return std::clamp(center * (other > 0 ? 1 : -1) / (std::abs(other) + epsilon), -1e70L, 1e70L);
        };
        Matrix result = input.topRows(g.owned);
        for (I cell = 0; cell < g.owned; ++cell)
        {
            if (!geometry.active[size_t(cell)] || indicator[cell] < threshold)
                continue;
            auto local = row(cell);
            Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic> numerator(count, components), denominator(count, components);
            numerator.setConstant(settings.WBAP_nStd);
            denominator.setConstant(settings.WBAP_nStd);
            Eigen::ArrayXXi valid = Eigen::ArrayXXi::Ones(count, components);
            for (const auto &face : g.cells[size_t(cell)])
            {
                const bool mirror = face.other == DNDS::UnInitIndex;
                if (mirror && std::find(mirrors.begin(), mirrors.end(), face.zone) == mirrors.end())
                    continue;
                const I donor = mirror ? cell : face.other;
                const double scale = g.side[size_t(cell)] / g.side[size_t(donor)];
                Point shift = mirror ? Point::Zero().eval()
                                     : (g.axes.transpose() * (g.centers[size_t(cell)] - g.centers[size_t(donor)]) / (.5 * g.side[size_t(donor)])).eval();
                if (mirror)
                    shift[face.side / 2] = face.side % 2 ? 2 : -2;
                Matrix substitute = Matrix::Zero(count, modes);
                for (I a = 0; a < count; ++a)
                    for (I b = 0; b < modes; ++b)
                    {
                        const auto alpha = powers[size_t(begin + a + 1)], beta = powers[size_t(b + 1)];
                        double value = 1;
                        for (int axis = 0; axis < g.dim; ++axis)
                            if (beta[axis] < alpha[axis])
                            {
                                value = 0;
                                break;
                            }
                            else
                                value *= binomial(beta[axis], alpha[axis]) * std::pow(scale, alpha[axis]) *
                                         std::pow(shift[axis], beta[axis] - alpha[axis]);
                        if (mirror && alpha[face.side / 2] % 2)
                            value = -value;
                        substitute(a, b) = value;
                    }
                Matrix other = substitute * row(donor);
                if (mirror)
                {
                    const Eigen::Matrix3d reflection = Eigen::Matrix3d::Identity() - 2 * face.normal * face.normal.transpose();
                    for (I first : vectors)
                        other.middleCols(first, 3) = (other.middleCols(first, 3) * reflection.transpose()).eval();
                }
                for (I a = 0; a < count; ++a)
                    for (I c = 0; c < components; ++c)
                    {
                        const long double own = local(begin + a, c), donorValue = other(a, c);
                        const long double r = own * (donorValue > 0 ? 1 : -1) / (std::abs(donorValue) + epsilon);
                        const long double limited = donorValue == 0 ? 0 : std::abs(r) > 1e70L ? own / r
                                                                                              : own * (1 + r * r * r) / (1 + r * r * r * r);
                        if (limited == 0)
                        {
                            valid(a, c) = 0;
                            continue;
                        }
                        const auto relative = ratio(own, limited);
                        numerator(a, c) += relative * relative * relative;
                        denominator(a, c) += relative * relative * relative * relative;
                    }
            }
            for (I a = 0; a < count; ++a)
                for (I c = 0; c < components; ++c)
                    result(cell, c * modes + begin + a) = valid(a, c)
                                                              ? double(local(begin + a, c) * numerator(a, c) / denominator(a, c))
                                                              : 0;
        }
        return result;
    }
}
