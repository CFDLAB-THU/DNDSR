#include "CartesianTreeJacobianFixture.hpp"

namespace CartesianTreeJacobianTest
{
    Eigen::VectorXd Probe(const Point &x, I width)
    {
        Eigen::VectorXd result(width);
        for (I j = 0; j < width; ++j)
            result[j] = .13 * (j + 1) + .07 * x[0] - .03 * x[1] + .02 * x[2] + .011 * j * x[0] * x[1];
        return result;
    }
    Eigen::VectorXd RightHandSide(const Point &x, I width)
    {
        Eigen::VectorXd result(width);
        for (I j = 0; j < width; ++j)
            result[j] = -.21 + .047 * j + .023 * x[0] + .031 * x[1] - .015 * x[2];
        return result;
    }
    double InverseTime(const Point &x) { return 2.3 + .13 * x[0]; }
    namespace
    {
        constexpr double Mass = 1.2, Scale = .67, Alpha = .35, Beta2 = 2.3;
        Matrix Reflection(const Point &normal, bool acm)
        {
            Matrix result = Matrix::Identity(acm ? 4 : 5, acm ? 4 : 5);
            result.block<3, 3>(acm ? 0 : 1, acm ? 0 : 1) -= 2 * normal * normal.transpose();
            return result;
        }
        double Signal(const Eigen::VectorXd &state, const Point &normal, bool acm)
        {
            if (acm)
            {
                const double speed = state.head<3>().dot(normal), half = .5 * (1 - Alpha) * speed;
                return std::max(std::abs(speed), std::abs(half) + std::sqrt(half * half + Beta2));
            }
            const double pressure = .4 * (state[4] - .5 * state.segment<3>(1).squaredNorm() / state[0]);
            return std::abs(state.segment<3>(1).dot(normal) / state[0]) + std::sqrt(1.4 * pressure / state[0]);
        }
        // Direct differentiation of F=(m.n, m*(u.n)+p*n, (E+p)*(u.n)).
        // No production characteristic/derivative/boundary helper is called.
        Matrix EulerDerivative(const Eigen::VectorXd &u, const Point &normal)
        {
            Matrix result(5, 5);
            const Point velocity = u.segment<3>(1) / u[0];
            const double speed = velocity.dot(normal), pressure = .4 * (u[4] - .5 * u[0] * velocity.squaredNorm());
            for (int j = 0; j < 5; ++j)
            {
                const double dp = j == 0 ? .2 * velocity.squaredNorm() : j == 4 ? .4
                                                                                : -.4 * velocity[j - 1];
                const double dq = j == 0 ? -speed / u[0] : j == 4 ? 0
                                                                  : normal[j - 1] / u[0];
                result(0, j) = j > 0 && j < 4 ? normal[j - 1] : 0;
                for (int i = 0; i < 3; ++i)
                    result(i + 1, j) = (j == i + 1 ? speed : 0) + u[i + 1] * dq + normal[i] * dp;
                result(4, j) = ((j == 4 ? 1 : 0) + dp) * speed + (u[4] + pressure) * dq;
            }
            return result;
        }
        template <class Evaluate>
        Matrix ACMPartial(const Eigen::VectorXd &base, Evaluate &&evaluate)
        {
            Matrix result(4, 4);
            // A distinct step from the production first-order linearization
            // checks the mathematical derivative, allowing its rounding error.
            for (int j = 0; j < 4; ++j)
            {
                const double step = 2e-6 * std::max(1., std::abs(base[j]));
                auto plus = base, minus = base;
                plus[j] += step;
                minus[j] -= step;
                result.col(j) = (evaluate(plus) - evaluate(minus)) / (plus[j] - minus[j]);
            }
            return result;
        }
    }
    Oracle BuildOracle(const Geometry &geometry, bool acm, Mode mode)
    {
        REQUIRE_FALSE(mode.roe); // This mathematical oracle is scalar-dissipation only.
        const auto &g = geometry.physical;
        const I width = acm ? 4 : 5;
        Oracle result(size_t(g.owned));
        const Matrix identity = Matrix::Identity(width, width);
        for (I cell = 0; cell < g.owned; ++cell)
        {
            auto &row = result[size_t(cell)];
            if (!geometry.active[size_t(cell)])
            {
                row.diagonal = identity;
                continue;
            }
            const auto own = State(g.centers[size_t(cell)], acm, 1);
            const double volume = Volume(geometry, cell), tau = InverseTime(g.centers[size_t(cell)]);
            row.diagonal = volume * (tau + Mass) * identity;
            if (acm)
            {
                row.diagonal(3, 3) = volume * tau / Beta2;
                for (int d = 0; d < 3; ++d)
                    row.diagonal(d, 3) = volume * tau / Beta2 * (1 + Alpha) * own[d];
            }
            for (const auto &face : g.cells[size_t(cell)])
            {
                const bool boundary = face.other == DNDS::UnInitIndex;
                const Matrix exterior = boundary && face.zone == WallZone ? Reflection(face.normal, acm) : identity;
                const Eigen::VectorXd remote = boundary ? Eigen::VectorXd(exterior * own) : State(g.centers[size_t(face.other)], acm, 1);
                // Prepared ordinary-boundary spectra deliberately use the
                // receiver mean twice, independently of its reflected trace.
                const double lambda = std::max(Signal(own, face.normal, acm), Signal(boundary ? own : remote, face.normal, acm));
                const double weight = Scale * face.area;
                Matrix other;
                if (acm)
                {
                    if (boundary && !mode.physicalBoundary)
                        row.diagonal += .5 * weight * lambda * identity;
                    else
                    {
                        row.diagonal += weight * ACMPartial(own, [&](const auto &value)
                                                            { return Flux(value, boundary ? Eigen::VectorXd(exterior * value) : remote, face.normal, true); });
                        if (!boundary)
                            other = weight * ACMPartial(remote, [&](const auto &value)
                                                        { return Flux(own, value, face.normal, true); });
                    }
                }
                else
                {
                    row.diagonal += .5 * weight * lambda * identity;
                    other = .5 * weight * (EulerDerivative(remote, face.normal) - lambda * identity);
                    // Compressible implicit BCs use the established
                    // homogeneous wall derivative. Open/extrapolated targets
                    // are frozen, even though their RHS trace copies the mean.
                    if (boundary && mode.physicalBoundary && face.zone == WallZone)
                        row.diagonal += other * exterior;
                }
                if (!boundary)
                {
                    const auto found = row.neighbors.find(face.other);
                    if (found == row.neighbors.end())
                        row.neighbors.emplace(face.other, std::move(other));
                    else
                        found->second += other;
                    row.strengths[face.other] += face.area / (g.centers[size_t(cell)] - g.centers[size_t(face.other)]).norm();
                }
            }
            if (mode.selected)
                for (I i = 0; i < width; ++i)
                    for (I j = 0; j < width; ++j)
                        if (!Selected(i, acm) || !Selected(j, acm))
                        {
                            row.diagonal(i, j) = i == j ? 1 : 0;
                            for (auto &[other, block] : row.neighbors)
                                block(i, j) = 0;
                        }
            if (!mode.full)
                row.diagonal = row.diagonal.diagonal().asDiagonal().toDenseMatrix().eval();
        }
        return result;
    }
}
