#include "CartesianPeriodicNumerics.hpp"
#include <Eigen/SVD>

namespace CartesianPeriodicNumerics
{
    F::ReconstructionSettings Settings(int degree, bool cache)
    {
        auto settings = W::Settings(degree, W::Profile::Manual, W::Functional::LengthScale::BaryDiff);
        settings.SORInstead = false;
        settings.cacheDiffBase = cache;
        settings.cacheDiffBaseOrder = std::min(1, degree);
        return settings;
    }
    Matrix Means(const Geometry &geometry)
    {
        Matrix values(geometry.materialCells, Q::Components);
        for (I row = 0; row < values.rows(); ++row)
            for (I c = 0; c < values.cols(); ++c)
            {
                const auto &point = geometry.expanded.physical.centers[size_t(row)];
                values(row, c) = 1.3 + .31 * c + .17 * std::sin(point.dot(Point(.8, -.3, .19)) + .41 * c);
            }
        return geometry.Expand(values);
    }
    Matrix Coefficients(const Geometry &geometry, int degree)
    {
        const I modes = I(Q::Orders(geometry.expanded.physical.dim, degree).size()) - 1;
        Matrix values(geometry.materialCells, Q::Components * modes);
        for (I row = 0; row < values.rows(); ++row)
            for (I col = 0; col < values.cols(); ++col)
                values(row, col) = .13 * std::sin(.37 * col + geometry.expanded.physical.centers[size_t(row)].dot(Point(.4, -.7, .23))) / (1 + col % modes);
        return geometry.Expand(values);
    }
    std::vector<S::CellOperator> Operators(const Geometry &geometry, const F::ReconstructionSettings &settings, I *discarded)
    {
        // The reused physical Gauss4 oracle sees separate image coordinates,
        // never production signatures, prepared matrices or periodic mappers.
        auto result = W::Operators(geometry.expanded, settings);
        if (discarded)
            *discarded = 0;
        for (I cell = 0; cell < I(result.size()); ++cell)
        {
            auto &row = result[size_t(cell)];
            for (const auto &face : row.faces)
                if (geometry.material[size_t(face.other)] == cell)
                    row.matrix -= face.coupling;
            row.faces.erase(std::remove_if(row.faces.begin(), row.faces.end(), [&](const auto &face)
                                           { return geometry.material[size_t(face.other)] == cell; }),
                            row.faces.end());
            // Filter the ROOT-basis effective A-B itself. Transforming an
            // already truncated U inverse would impose a different cutoff.
            const Eigen::JacobiSVD<Matrix> svd(row.matrix, Eigen::ComputeFullU | Eigen::ComputeFullV);
            const auto singular = svd.singularValues();
            Eigen::VectorXd inverse = Eigen::VectorXd::Zero(singular.size());
            for (I i = 0; i < singular.size(); ++i)
                if (singular[i] > settings.svdAbsoluteTolerance && singular[i] > settings.svdTolerance * singular[0])
                    inverse[i] = 1 / singular[i];
                else if (discarded)
                    ++*discarded;
            row.inverse = svd.matrixV() * inverse.asDiagonal() * svd.matrixU().transpose();
        }
        return result;
    }
    Matrix PhysicalBasis(int dim, int degree, const Point &normalized, double half, const Eigen::Matrix3d &axes)
    {
        const auto orders = Q::Orders(dim, degree);
        const I modes = I(orders.size()) - 1;
        Matrix result = Matrix::Zero(orders.size(), modes);
        for (I d = 0; d < I(orders.size()); ++d)
        {
            std::map<Q::Powers, double> derivative{{{0, 0, 0}, 1}};
            for (int world = 0; world < dim; ++world)
                for (int repeat = 0; repeat < orders[size_t(d)][world]; ++repeat)
                {
                    std::map<Q::Powers, double> next;
                    for (const auto &[powers, coefficient] : derivative)
                        for (int root = 0; root < dim; ++root)
                        {
                            auto p = powers;
                            ++p[root];
                            next[p] += coefficient * axes(world, root) / half;
                        }
                    derivative = std::move(next);
                }
            for (I mode = 0; mode < modes; ++mode)
            {
                for (const auto &[powers, coefficient] : derivative)
                    result(d, mode) += coefficient * Q::MonomialDerivative(orders[size_t(mode + 1)], powers, normalized);
                if (!d)
                    result(d, mode) -= Q::CubeMean(orders[size_t(mode + 1)]);
            }
        }
        return result;
    }
    void Check(const R::Array<double> &actual, const Matrix &expected, double tolerance)
    {
        const auto values = S::P::Read(actual);
        REQUIRE(values.rows() == expected.rows());
        REQUIRE(values.cols() == expected.cols());
        for (I row = 0; row < values.rows(); ++row)
            for (I col = 0; col < values.cols(); ++col)
                CHECK(values(row, col) == doctest::Approx(expected(row, col)).epsilon(tolerance).scale(1));
    }
}
