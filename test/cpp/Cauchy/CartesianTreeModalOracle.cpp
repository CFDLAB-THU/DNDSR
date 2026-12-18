#include "CartesianTreeModalFixture.hpp"
#include <map>

namespace CartesianTreeModalTest
{
    namespace
    {
        double Power(double x, int n) { return n == 0 ? 1 : n == 1 ? x
                                                        : n == 2   ? x * x
                                                                   : x * x * x; }
        double Factorial(int n) { return n < 2 ? 1 : n == 2 ? 2
                                                            : 6; }
        double Monomial(const Powers &p, const Point &x)
        {
            return Power(x[0], p[0]) * Power(x[1], p[1]) * Power(x[2], p[2]);
        }
        std::array<double, 4> Abscissae()
        {
            const double a = std::sqrt((3 + 2 * std::sqrt(6. / 5)) / 7), b = std::sqrt((3 - 2 * std::sqrt(6. / 5)) / 7);
            return {-a, -b, b, a};
        }
        std::array<double, 4> Weights()
        {
            const double a = (18 - std::sqrt(30.)) / 36, b = (18 + std::sqrt(30.)) / 36;
            return {a, b, b, a};
        }
        Eigen::VectorXd ViscousFlux(const Eigen::VectorXd &u, const Matrix &du, const Point &normal, bool acm)
        {
            Eigen::Matrix3d velocityGradient = Eigen::Matrix3d::Zero();
            Point velocity, temperatureGradient = Point::Zero();
            if (acm)
            {
                velocity = u.head<3>();
                velocityGradient.leftCols(du.cols()) = du.topRows(3);
            }
            else
            {
                velocity = u.segment<3>(1) / u[0];
                for (int d = 0; d < du.cols(); ++d)
                {
                    velocityGradient.col(d) = (du.block(1, d, 3, 1) - velocity * du(0, d)) / u[0];
                    temperatureGradient[d] = .4 * (du(4, d) / u[0] - u[4] * du(0, d) / (u[0] * u[0]) - velocity.dot(velocityGradient.col(d)));
                }
            }
            const Eigen::Matrix3d stress = .02 * (velocityGradient + velocityGradient.transpose() -
                                                  (2. / 3) * velocityGradient.trace() * Eigen::Matrix3d::Identity());
            const Point traction = stress * normal;
            Eigen::VectorXd result = Eigen::VectorXd::Zero(acm ? 4 : 5);
            if (acm)
                result.head<3>() = traction;
            else
            {
                result.segment<3>(1) = traction;
                result[4] = traction.dot(velocity) + (.02 * 3.5 / .72) * temperatureGradient.dot(normal);
            }
            return result;
        }
    }

    Analytic::Analytic(const Geometry &g, int p, bool incompressible)
        : dim(g.physical.dim), degree(p), width(incompressible ? 4 : 5), acm(incompressible),
          axes(g.physical.axes), orders(PolynomialMath::Orders(dim, degree)), amplitudes(Matrix::Zero(orders.size(), width)),
          worldAmplitudes(Matrix::Zero(orders.size(), width))
    {
        if (dim == 2)
            origin[2] = 0;
        if (acm)
            amplitudes.row(0) << .2, -.1, .05, 1.2;
        else
            amplitudes.row(0) << 1.2, .22, -.13, .09, 3.2;
        for (I mode = 1; mode < amplitudes.rows(); ++mode)
            for (int component = 0; component < width; ++component)
                amplitudes(mode, component) = .007 * (1 + component) * ((mode * (component + 3) + 2) % 11 - 5) /
                                              (1 + PolynomialMath::Degree(orders[size_t(mode)]));
        for (size_t source = 0; source < orders.size(); ++source)
        {
            std::map<Powers, double> terms{{Powers{0, 0, 0}, 1}};
            for (int root = 0; root < dim; ++root)
                for (int repeat = 0; repeat < orders[source][root]; ++repeat)
                {
                    std::map<Powers, double> next;
                    for (const auto &[powers, coefficient] : terms)
                        for (int world = 0; world < dim; ++world)
                        {
                            auto target = powers;
                            ++target[world];
                            next[target] += coefficient * axes(world, root);
                        }
                    terms = std::move(next);
                }
            for (size_t target = 0; target < orders.size(); ++target)
                worldAmplitudes.row(I(target)) += terms[orders[target]] * amplitudes.row(I(source));
        }
    }
    Eigen::VectorXd Analytic::Value(const Point &point) const
    {
        const Point x = axes.transpose() * (point - origin) / 1.8;
        Eigen::VectorXd value = Eigen::VectorXd::Zero(width);
        for (size_t mode = 0; mode < orders.size(); ++mode)
            value += Monomial(orders[mode], x) * amplitudes.row(I(mode)).transpose();
        return value;
    }
    Matrix Analytic::Derivative(const Point &point) const
    {
        const Point x = axes.transpose() * (point - origin) / 1.8;
        Matrix result = Matrix::Zero(width, dim);
        for (size_t mode = 1; mode < orders.size(); ++mode)
            for (int axis = 0; axis < dim; ++axis)
            {
                auto power = orders[mode];
                if (!power[axis])
                    continue;
                const double multiplier = power[axis]--;
                for (int world = 0; world < dim; ++world)
                    result.col(world) += (axes(world, axis) / 1.8) * multiplier * Monomial(power, x) * amplitudes.row(I(mode)).transpose();
            }
        return result;
    }
    Eigen::VectorXd Analytic::Differential(const Point &point, int ordinal) const
    {
        const Point normalized = (point - origin) / 1.8;
        Eigen::VectorXd result = Eigen::VectorXd::Zero(width);
        for (size_t mode = 0; mode < orders.size(); ++mode)
            result += PolynomialMath::MonomialDerivative(orders[mode], orders[size_t(ordinal)], normalized) * worldAmplitudes.row(I(mode)).transpose();
        return result / Power(1.8, PolynomialMath::Degree(orders[size_t(ordinal)]));
    }
    Matrix Analytic::Coefficients(const Point &point, double side) const
    {
        const Point center = axes.transpose() * (point - origin) / 1.8;
        const double half = side / (2 * 1.8);
        Matrix result = Matrix::Zero(width, orders.size());
        for (size_t target = 0; target < orders.size(); ++target)
            for (size_t source = 0; source < orders.size(); ++source)
            {
                double coefficient = Power(half, PolynomialMath::Degree(orders[target]));
                for (int axis = 0; axis < dim; ++axis)
                    if (orders[target][axis] > orders[source][axis])
                        coefficient = 0;
                    else
                    {
                        const int a = orders[source][axis], b = orders[target][axis];
                        coefficient *= Factorial(a) / (Factorial(b) * Factorial(a - b)) * Power(center[axis], a - b);
                    }
                result.col(I(target)) += coefficient * amplitudes.row(I(source)).transpose();
            }
        return result;
    }
    Eigen::VectorXd Analytic::Mean(const Point &point, double side) const
    {
        const auto coefficients = Coefficients(point, side);
        Eigen::VectorXd result = Eigen::VectorXd::Zero(width);
        for (size_t mode = 0; mode < orders.size(); ++mode)
            result += PolynomialMath::CubeMean(orders[mode]) * coefficients.col(I(mode));
        return result;
    }

    Matrix InitialMeans(const Geometry &g, const Analytic &polynomial, Seed seed)
    {
        Matrix result(g.physical.owned, polynomial.width);
        for (I cell = 0; cell < result.rows(); ++cell)
        {
            if (!g.active[size_t(cell)])
                result.row(cell).setConstant(Poison);
            else if (seed == Seed::Analytic)
                result.row(cell) = polynomial.Mean(g.physical.centers[size_t(cell)], g.physical.side[size_t(cell)]).transpose();
            else if (seed == Seed::Positivity)
                result.row(cell) << 1, 0, 0, 0, 2.5;
            else
                result.row(cell) = CartesianTreeP1Test::Sample(g, cell, polynomial.acm,
                                                               seed == Seed::Rest ? CartesianTreeP1Test::Profile::Rest : CartesianTreeP1Test::Profile::Smooth, 0)
                                       .transpose();
        }
        return result;
    }
    Matrix InitialCoefficients(const Geometry &g, const Analytic &polynomial, Seed seed)
    {
        const I modes = I(polynomial.orders.size()) - 1;
        Matrix result = Matrix::Zero(g.physical.owned, polynomial.width * modes);
        for (I cell = 0; cell < result.rows(); ++cell)
            if (!g.active[size_t(cell)])
                result.row(cell).setConstant(Poison);
            else if (seed == Seed::Analytic)
            {
                const auto coefficients = polynomial.Coefficients(g.physical.centers[size_t(cell)], g.physical.side[size_t(cell)]);
                for (int component = 0; component < polynomial.width; ++component)
                    result.row(cell).segment(component * modes, modes) = coefficients.row(component).tail(modes);
            }
            else if (seed == Seed::Perturbed)
                for (I component = 0; component < polynomial.width; ++component)
                    for (I mode = 0; mode < modes; ++mode)
                        result(cell, component * modes + mode) = .003 * std::sin(1.3 * g.physical.centers[size_t(cell)][0] + .7 * component + mode + 1);
            else if (seed == Seed::Positivity)
            {
                result(cell, 0) = 4;
                result(cell, 4 * modes + modes - 1) = -1000;
            }
        return result;
    }
    Eigen::VectorXd EvaluateRoot(const Eigen::VectorXd &mean, const Eigen::VectorXd &coefficients,
                                 int dim, int degree, const Point &normalized)
    {
        const auto orders = PolynomialMath::Orders(dim, degree);
        const I modes = I(orders.size()) - 1;
        Eigen::VectorXd result = mean;
        for (I component = 0; component < result.size(); ++component)
            for (I mode = 0; mode < modes; ++mode)
                result[component] += coefficients[component * modes + mode] *
                                     (Monomial(orders[size_t(mode + 1)], normalized) - PolynomialMath::CubeMean(orders[size_t(mode + 1)]));
        return result;
    }

    void CheckAnalytic(const Record &record, const Geometry &g, const Analytic &polynomial, bool viscous)
    {
        const auto abscissae = Abscissae(), weights = Weights();
        I interior = 0, transition = 0;
        for (I cell = 0; cell < g.physical.owned; ++cell)
            if (g.active[size_t(cell)])
            {
                Point point = g.physical.centers[size_t(cell)];
                for (int axis = 0; axis < polynomial.dim; ++axis)
                    point += g.physical.side[size_t(cell)] * (.11 - .14 * axis) * polynomial.axes.col(axis);
                const auto value = polynomial.Value(point);
                const auto derivative = polynomial.Derivative(point);
                for (int component = 0; component < polynomial.width; ++component)
                {
                    CHECK(record.physicalSamples(cell, component) == doctest::Approx(value[component]).epsilon(2e-9).scale(1));
                    for (int axis = 0; axis < polynomial.dim; ++axis)
                        CHECK(record.physicalSamples(cell, (axis + 1) * polynomial.width + component) == doctest::Approx(derivative(component, axis)).epsilon(3e-9).scale(1));
                }
                const auto &faces = g.physical.cells[size_t(cell)];
                if (std::any_of(faces.begin(), faces.end(), [](const auto &face)
                                { return face.other == DNDS::UnInitIndex; }))
                    continue;
                ++interior;
                Eigen::VectorXd expected = Eigen::VectorXd::Zero(polynomial.width);
                for (const auto &face : faces)
                {
                    transition += g.physical.side[size_t(cell)] != g.physical.side[size_t(face.other)];
                    const double half = .5 * std::pow(face.area, 1. / (polynomial.dim - 1));
                    for (int sample = 0; sample < (polynomial.dim == 2 ? 4 : 16); ++sample)
                    {
                        Point point = face.center;
                        double weight = std::pow(half, polynomial.dim - 1);
                        int cursor = sample;
                        for (int axis = 0; axis < polynomial.dim; ++axis)
                            if (axis != face.side / 2)
                            {
                                point += half * abscissae[size_t(cursor % 4)] * polynomial.axes.col(axis);
                                weight *= weights[size_t(cursor % 4)];
                                cursor /= 4;
                            }
                        const auto u = polynomial.Value(point);
                        expected -= weight * Flux(u, u, face.normal, polynomial.acm);
                        if (viscous)
                            expected += weight * ViscousFlux(u, polynomial.Derivative(point), face.normal, polynomial.acm);
                    }
                }
                for (int component = 0; component < polynomial.width; ++component)
                    CHECK(record.residual(cell, component) == doctest::Approx(expected[component]).epsilon(5e-9).scale(1));
            }
        CHECK(Global(interior) > 0);
        const I varied = Global(std::any_of(g.physical.side.begin(), g.physical.side.end(), [&](double h)
                                            { return h != g.physical.side.front(); }));
        const I globalTransition = Global(transition);
        if (varied)
            CHECK(globalTransition > 0);
    }
    void CheckAdmissible(const Record &record, const Geometry &g, int degree)
    {
        const auto abscissae = Abscissae();
        Eigen::VectorXd mean(5);
        mean << 1, 0, 0, 0, 2.5;
        I active = 0;
        for (I cell = 0; cell < g.physical.owned; ++cell)
            if (g.active[size_t(cell)])
            {
                ++active;
                const Eigen::VectorXd coefficients = record.finalized.row(cell).transpose();
                const auto check = [&](const Point &point)
                {
                    const auto value = EvaluateRoot(mean, coefficients, g.physical.dim, degree, point);
                    CHECK(value[0] >= 1e-12 * (1 - 1e-8));
                    const double pressure = .4 * (value[4] - .5 * value.segment<3>(1).squaredNorm() / value[0]);
                    CHECK(pressure >= -2e-11);
                };
                for (int q = 0; q < (g.physical.dim == 2 ? 16 : 64); ++q)
                {
                    Point point = Point::Zero();
                    int cursor = q;
                    for (int axis = 0; axis < g.physical.dim; ++axis)
                    {
                        point[axis] = abscissae[size_t(cursor % 4)];
                        cursor /= 4;
                    }
                    check(point);
                }
                for (const auto &face : g.physical.cells[size_t(cell)])
                {
                    const double half = .5 * std::pow(face.area, 1. / (g.physical.dim - 1));
                    for (int q = 0; q < (g.physical.dim == 2 ? 4 : 16); ++q)
                    {
                        Point physical = face.center;
                        int cursor = q;
                        for (int axis = 0; axis < g.physical.dim; ++axis)
                            if (axis != face.side / 2)
                            {
                                physical += half * abscissae[size_t(cursor % 4)] * g.physical.axes.col(axis);
                                cursor /= 4;
                            }
                        check(2 * g.physical.axes.transpose() * (physical - g.physical.centers[size_t(cell)]) / g.physical.side[size_t(cell)]);
                    }
                }
            }
        CHECK(record.positivity.first == Global(active));
        CHECK(record.positivity.second > 0);
        CHECK(record.positivity.second < 1);
    }
}
