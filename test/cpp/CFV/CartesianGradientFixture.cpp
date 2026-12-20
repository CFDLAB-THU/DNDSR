#include "doctest.h"
#include "CartesianGradientFixture.hpp"
#include <Eigen/Eigenvalues>
#include <limits>

namespace CartesianGradientTest
{
    namespace
    {
        Matrix PseudoInverse(const Matrix &matrix, double cutoff, std::vector<double> &singular, int &rank)
        {
            // Independent spectral reference. Production factors the design
            // matrix directly; the small, well-conditioned test matrices use
            // the symmetric Gram eigensystem and explicit singular filtering.
            const Matrix gram = matrix.transpose() * matrix;
            Eigen::SelfAdjointEigenSolver<Matrix> eigen(gram);
            REQUIRE(eigen.info() == Eigen::Success);
            const auto values = eigen.eigenvalues();
            const double maximum = std::max(values.maxCoeff(), 0.);
            Matrix result = Matrix::Zero(matrix.cols(), matrix.rows());
            rank = 0;
            singular.clear();
            for (int mode = int(values.size()) - 1; mode >= 0; --mode)
            {
                const double lambda = std::max(values[mode], 0.);
                singular.push_back(std::sqrt(lambda));
                if (lambda > 0 && (cutoff == 0 || lambda / maximum > cutoff * cutoff))
                {
                    const auto vector = eigen.eigenvectors().col(mode);
                    result += vector * (vector.transpose() * matrix.transpose()) / lambda;
                    ++rank;
                }
            }
            return result;
        }
        double Biway(double a, double b)
        {
            if (b == 0)
                return 0;
            const double a4 = a * a * a * a, b4 = b * b * b * b;
            return (a * b4 + b * a4) / (a4 + b4);
        }
    }
    Operator Assemble(const Geometry &g, I cell, F::GradientMethod method, F::LeastSquaresWeights weights,
                      double cutoff, const std::vector<int> &excluded)
    {
        const auto &faces = g.cells[size_t(cell)];
        Matrix design(faces.size(), g.dim), raw(g.dim, faces.size());
        Matrix correction = Matrix::Identity(g.dim, g.dim);
        Eigen::VectorXd scales(faces.size());
        const auto &center = g.centers[size_t(cell)];
        const double volume = std::pow(g.side[size_t(cell)], g.dim);
        for (size_t slot = 0; slot < faces.size(); ++slot)
        {
            const auto &face = faces[slot];
            const bool boundary = face.other == DNDS::UnInitIndex;
            const Point other = boundary ? face.center : g.centers[size_t(face.other)];
            const Point delta = other - center;
            scales[I(slot)] = boundary && std::find(excluded.begin(), excluded.end(), face.zone) != excluded.end() ? 0 : std::sqrt(std::pow(face.area, weights.areaPower) * std::pow(delta.head(g.dim).norm(), weights.distancePower));
            design.row(I(slot)) = delta.head(g.dim).transpose();
            if (method == F::GradientMethod::LeastSquares)
                design.row(I(slot)) *= scales[I(slot)];
            const Eigen::VectorXd areaNormal = face.normal.head(g.dim) * (face.area / volume);
            const double fraction = boundary ? 1 : method == F::GradientMethod::GGMP ? .5
                                                                                     : std::abs((face.center - center).dot(face.normal)) / std::abs(delta.dot(face.normal));
            raw.col(I(slot)) = fraction * areaNormal;
            if (!boundary && method == F::GradientMethod::GGMP)
                correction -= areaNormal * (face.center - .5 * (center + other)).head(g.dim).transpose();
        }
        Operator result;
        if (method == F::GradientMethod::LeastSquares)
            result.weights = PseudoInverse(design, cutoff, result.singular, result.rank) * scales.asDiagonal();
        else if (method == F::GradientMethod::GGMP)
            result.weights = PseudoInverse(correction, cutoff, result.singular, result.rank) * raw;
        else
        {
            result.weights = raw;
            result.rank = g.dim;
        }
        return result;
    }
    std::vector<Operator> Assemble(const Geometry &g, F::GradientMethod method, F::LeastSquaresWeights weights,
                                   double cutoff, const std::vector<int> &excluded)
    {
        std::vector<Operator> result;
        for (I cell = 0; cell < g.owned; ++cell)
            result.push_back(Assemble(g, cell, method, weights, cutoff, excluded));
        return result;
    }
    double Value(const Point &p, int component, bool affine)
    {
        const double c = component + 1;
        const Point a{.3 + .02 * c, -.4 + .01 * c, .2 - .005 * c};
        return 2 + .07 * c + a.dot(p) + (affine ? 0 : .11 * p[0] * p[0] - .08 * p[0] * p[1] + .03 * p[1] * p[1] + .04 * p[2] * p[2]);
    }
    Point Derivative(const Point &p, int component, bool affine)
    {
        const double c = component + 1;
        Point result{.3 + .02 * c, -.4 + .01 * c, .2 - .005 * c};
        if (!affine)
            result += Point{.22 * p[0] - .08 * p[1], -.08 * p[0] + .06 * p[1], .08 * p[2]};
        return result;
    }
    Matrix Means(const Geometry &g, int components, bool affine)
    {
        Matrix result(g.centers.size(), components);
        Eigen::Matrix3d hessian = Eigen::Matrix3d::Zero();
        hessian(0, 0) = .22;
        hessian(1, 1) = .06;
        hessian(2, 2) = .08;
        hessian(0, 1) = hessian(1, 0) = -.08;
        for (I cell = 0; cell < result.rows(); ++cell)
        {
            double moment = 0;
            if (!affine)
                for (int axis = 0; axis < g.dim; ++axis)
                    moment += g.side[size_t(cell)] * g.side[size_t(cell)] / 24 *
                              g.axes.col(axis).dot(hessian * g.axes.col(axis));
            for (int c = 0; c < components; ++c)
                result(cell, c) = Value(g.centers[size_t(cell)], c, affine) + moment;
        }
        return result;
    }
    Matrix InputGradients(const Geometry &g, int components)
    {
        Matrix result(g.centers.size(), components * g.dim);
        for (I cell = 0; cell < result.rows(); ++cell)
            for (int c = 0; c < components; ++c)
                for (int d = 0; d < g.dim; ++d)
                    result(cell, c * g.dim + d) = .2 + .013 * (c + 1) + .07 * (d + 1) +
                                                  .11 * std::sin((c + 1) * .3 + (d + 1) * g.centers[size_t(cell)][d]);
        return result;
    }
    void Fill(R::Array<double> &array, const Matrix &values, I begin)
    {
        auto write = array.Write();
        REQUIRE(array.Layout().Width() == size_t(values.cols()));
        for (I row = 0; row < array.RowCount(); ++row)
            for (I col = 0; col < values.cols(); ++col)
                write.View()(row, col) = values(row + begin, col);
    }
    Matrix Read(const R::Array<double> &array)
    {
        const auto host = array.To(R::Device::Host());
        const auto read = host.Read();
        Matrix result(host.RowCount(), host.Layout().Width());
        for (I row = 0; row < result.rows(); ++row)
            for (I col = 0; col < result.cols(); ++col)
                result(row, col) = read.View()(row, col);
        return result;
    }
    void Check(const R::Array<double> &array, const Matrix &expected, double tolerance)
    {
        const auto actual = Read(array);
        REQUIRE(actual.rows() == expected.rows());
        REQUIRE(actual.cols() == expected.cols());
        const double scale = expected.size() ? std::max(1., expected.cwiseAbs().maxCoeff()) : 1;
        CHECK((actual - expected).norm() <= tolerance * scale * std::max(1., std::sqrt(double(expected.size()))));
    }
    std::map<I, I> BoundaryRows(const Geometry &g, const F::GradientPlan &plan)
    {
        std::map<I, I> result;
        for (I row = 0; row < plan.NumBoundaryQuadrature(); ++row)
        {
            const auto packet = plan.GetBoundaryQuadrature(row);
            REQUIRE(packet.cell >= 0);
            REQUIRE(packet.cell < g.owned);
            const auto &faces = g.cells[size_t(packet.cell)];
            const auto found = std::find_if(faces.begin(), faces.end(), [&](const Face &face)
                                            { return face.id == packet.face; });
            REQUIRE(found != faces.end());
            CHECK(found->other == DNDS::UnInitIndex);
            CHECK((packet.point - found->center).norm() < 2e-13 * std::max(1., found->center.norm()));
            CHECK((packet.normal - found->normal).norm() < 2e-13);
            CHECK(result.emplace(packet.face, row).second);
        }
        size_t expected = 0;
        for (const auto &faces : g.cells)
            for (const auto &face : faces)
                expected += face.other == DNDS::UnInitIndex;
        CHECK(result.size() == expected);
        return result;
    }
    void FillBoundary(const Geometry &g, const F::GradientPlan &plan, R::Array<double> &values, int components,
                      bool affine, const std::vector<int> &poison)
    {
        const auto rows = BoundaryRows(g, plan);
        auto write = values.Write();
        for (const auto &faces : g.cells)
            for (const auto &face : faces)
                if (face.other == DNDS::UnInitIndex)
                    for (int c = 0; c < components; ++c)
                        write.View()(rows.at(face.id), c) = std::find(poison.begin(), poison.end(), face.zone) != poison.end()
                                                                ? std::numeric_limits<double>::quiet_NaN()
                                                                : Value(face.center, c, affine);
    }
    Matrix Evaluate(const Geometry &g, const std::vector<Operator> &operators, const Matrix &means, int components, bool affine)
    {
        Matrix result(g.owned, components * g.dim);
        for (I cell = 0; cell < g.owned; ++cell)
            for (int c = 0; c < components; ++c)
            {
                Eigen::VectorXd differences(g.cells[size_t(cell)].size());
                for (size_t slot = 0; slot < g.cells[size_t(cell)].size(); ++slot)
                {
                    const auto &face = g.cells[size_t(cell)][slot];
                    differences[I(slot)] = (face.other == DNDS::UnInitIndex ? Value(face.center, c, affine) : means(face.other, c)) - means(cell, c);
                }
                result.block(cell, c * g.dim, 1, g.dim) = (operators[size_t(cell)].weights * differences).transpose();
            }
        return result;
    }
    Matrix Barth(const Geometry &g, const Matrix &means, const Matrix &gradient)
    {
        Matrix result = gradient;
        for (I cell = 0; cell < g.owned; ++cell)
            for (I c = 0; c < means.cols(); ++c)
            {
                double low = means(cell, c), high = low, positive = 0, negative = 0;
                for (const auto &face : g.cells[size_t(cell)])
                {
                    if (face.other != DNDS::UnInitIndex)
                    {
                        low = std::min(low, means(face.other, c));
                        high = std::max(high, means(face.other, c));
                    }
                    const double increment = gradient.row(cell).segment(c * g.dim, g.dim).dot((face.center - g.centers[size_t(cell)]).head(g.dim));
                    positive = std::max(positive, increment);
                    negative = std::min(negative, increment);
                }
                const double alpha = std::clamp(std::min((high - means(cell, c)) / (positive + DNDS::verySmallReal),
                                                         (means(cell, c) - low) / (-negative + DNDS::verySmallReal)),
                                                0., 1.);
                result.block(cell, c * g.dim, 1, g.dim) *= alpha;
            }
        return result;
    }
    Eigen::Matrix3d Characteristic(I face)
    {
        const double t = .02 * double(face % 5);
        Eigen::Matrix3d result;
        result << 1, .2 + t, -.1, .1, 1, .3, 0, -.25, 1;
        return result;
    }
    Matrix WBAP(const Geometry &g, const Matrix &input, const std::vector<int> &mirrors, bool vectors,
                bool characteristics, const Eigen::VectorXd &activation, double threshold, double centerWeight)
    {
        Matrix result = input.topRows(g.owned);
        const I components = input.cols() / g.dim;
        for (I cell = 0; cell < g.owned; ++cell)
        {
            if (activation.size() && activation[cell] < threshold)
                continue;
            Matrix ratios = Matrix::Constant(g.cells[size_t(cell)].size() + 1, input.cols(), 1.);
            Eigen::ArrayXd zero = Eigen::ArrayXd::Zero(input.cols());
            for (size_t slot = 0; slot < g.cells[size_t(cell)].size(); ++slot)
            {
                const auto &face = g.cells[size_t(cell)][slot];
                const bool mirror = face.other == DNDS::UnInitIndex;
                if (mirror && std::find(mirrors.begin(), mirrors.end(), face.zone) == mirrors.end())
                {
                    ratios.row(I(slot) + 1).setZero();
                    continue;
                }
                Matrix other(components, g.dim), center(components, g.dim);
                for (I c = 0; c < components; ++c)
                    for (int d = 0; d < g.dim; ++d)
                    {
                        center(c, d) = input(cell, c * g.dim + d);
                        other(c, d) = input(mirror ? cell : face.other, c * g.dim + d);
                    }
                if (mirror)
                {
                    const Eigen::Matrix3d reflection = Eigen::Matrix3d::Identity() - 2 * face.normal * face.normal.transpose();
                    other = (other * reflection.topLeftCorner(g.dim, g.dim).transpose()).eval();
                    if (vectors)
                        other.block(1, 0, 3, g.dim) = (reflection * other.block(1, 0, 3, g.dim)).eval();
                }
                const Eigen::Matrix3d transform = Characteristic(face.id);
                if (characteristics)
                {
                    center.block(2, 0, 3, g.dim) = (transform * center.block(2, 0, 3, g.dim)).eval();
                    other.block(2, 0, 3, g.dim) = (transform * other.block(2, 0, 3, g.dim)).eval();
                }
                Matrix limited(components, g.dim);
                for (I c = 0; c < components; ++c)
                    for (int d = 0; d < g.dim; ++d)
                        limited(c, d) = Biway(center(c, d), other(c, d));
                if (characteristics)
                    limited.block(2, 0, 3, g.dim) = (transform.inverse() * limited.block(2, 0, 3, g.dim)).eval();
                for (I c = 0; c < components; ++c)
                    for (int d = 0; d < g.dim; ++d)
                    {
                        const I column = c * g.dim + d;
                        if (limited(c, d) == 0)
                            zero[column] = 1;
                        ratios(I(slot) + 1, column) = limited(c, d) == 0 ? 0 : input(cell, column) / limited(c, d);
                    }
            }
            for (I column = 0; column < input.cols(); ++column)
            {
                const auto r = ratios.col(column).tail(ratios.rows() - 1).array();
                result(cell, column) = zero[column] ? 0 : input(cell, column) * (centerWeight + r.cube().sum()) / (centerWeight + r.square().square().sum());
            }
        }
        return result;
    }
}
