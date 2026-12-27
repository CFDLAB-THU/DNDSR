#pragma once
#include "Cauchy/Implicit/ACMJacobianRow.hpp"
#include "Cauchy/Physics/PerfectGasCharacteristics.hpp"
#include "Cauchy/Physics/PerfectGasCompute.hpp"

namespace DNDS::Cauchy
{
    struct InterfacePhysics
    {
        bool acm = false, roe = false;
        ACM::Parameters artificial{};
        PerfectGas gas{};
        Riemann::Solver solver = Riemann::Solver::Rusanov;
        Riemann::FluxSettings settings{};
    };

    /// Fixed-width numerical part of one directed sample. The graph,
    /// transport and the destination matrix layout are independent of it.
    struct InterfaceMetric
    {
        Vector3 normal, grid;
        real measure;
        std::array<real, 9> rotation;

        template <int N, class Block>
        DNDS_DEVICE_CALLABLE bool Evaluate(const InterfacePhysics &physics,
                                           const std::array<real, N> &left, std::array<real, N> right,
                                           real residualScale, real convection, real diffusion, Block &diagonal, Block &other) const
        {
            const int first = physics.acm ? 0 : 1;
            const auto unrotated = right;
            real gridNormal = 0;
            for (int i = 0; i < 3; ++i)
            {
                gridNormal += grid[i] * normal[i];
                right[first + i] = 0;
                for (int j = 0; j < 3; ++j)
                    right[first + i] += rotation[i + 3 * j] * unrotated[first + j];
            }
            const real scale = residualScale * measure;
            if (physics.acm)
            {
                const auto flux = [&](const auto &l, const auto &r, auto &v)
                {
                    ACM::NumericalFlux(physics.artificial, l, r, normal, v, N, gridNormal);
                    for (int j = 0; j < N; ++j)
                        if (j != 3)
                            v[j] -= .5 * diffusion * (r[j] - l[j]);
                    return NumericalStatus{};
                };
                if (!ACM::AddACMFluxDerivative<N>(left, scale, [&](const auto &q, auto &v)
                                                  { return flux(q, right, v); }, diagonal) ||
                    !ACM::AddACMFluxDerivative<N>(right, scale, [&](const auto &q, auto &v)
                                                  { return flux(left, q, v); }, other))
                    return false;
            }
            else if constexpr (N >= 5)
            {
                const auto &gas = physics.gas;
                FlowState r{right[0], right[1], right[2], right[3], right[4]};
                if (!gas.Admissible(r))
                    return false;
                const auto derivative = gas.FluxJacobian(r, normal);
                const real factor = .5 * scale;
                for (int j = 0; j < N; ++j)
                    diagonal(j, j) = factor * (convection + diffusion);
                if (physics.roe)
                {
                    if constexpr (N != 5)
                        return false;
                    else
                    {
                        const auto basis = TryPerfectGasCharacteristics(gas, left, r, normal);
                        if (!basis || basis.value.componentwiseFallback)
                            return false;
                        const auto acoustic = [&](const FlowState &u)
                        {
                            const real p = gas.Pressure(u);
                            return Riemann::AcousticState{{u, p}, std::sqrt(gas.gamma * p / u[0])};
                        };
                        const auto a = acoustic(left), b = acoustic(r);
                        const auto signals = EvaluatePerfectGasRiemann(gas, physics.solver, a, b, a, b, normal, grid, normal, physics.settings);
                        const real speeds[] = {signals.contact, signals.contact, signals.contact, signals.acousticPlus, signals.acousticMinus};
                        for (int j = 0; j < 5; ++j)
                            for (int i = 0; i < 5; ++i)
                            {
                                real d = i == j ? diffusion : 0;
                                for (int k = 0; k < 5; ++k)
                                    d += basis.value.inverse[i + 5 * k] * speeds[k] * basis.value.forward[k + 5 * j];
                                diagonal(i, j) = factor * d;
                            }
                    }
                }
                real speed = 0;
                for (int d = 0; d < 3; ++d)
                    speed += r[d + 1] * normal[d] / r[0];
                for (int j = 0; j < N; ++j)
                    for (int i = 0; i < N; ++i)
                    {
                        real flux = 0;
                        if (i < 5 && j < 5)
                            flux = derivative[i + 5 * j];
                        if (i >= 5)
                        {
                            const real dv = j == 0 ? -speed / r[0] : j <= 3 ? normal[j - 1] / r[0]
                                                                            : 0;
                            flux = right[i] * dv + (j == i ? speed : 0);
                        }
                        other(i, j) = factor * (flux - (i == j ? gridNormal : 0)) - diagonal(i, j);
                    }
            }
            else
                return false;
            for (int i = 0; i < N; ++i)
            {
                const Vector3 v{other(i, first), other(i, first + 1), other(i, first + 2)};
                for (int j = 0; j < 3; ++j)
                    other(i, first + j) = v[0] * rotation[3 * j] + v[1] * rotation[1 + 3 * j] + v[2] * rotation[2 + 3 * j];
                for (int j = 0; j < N; ++j)
                    if (!std::isfinite(diagonal(i, j)) || !std::isfinite(other(i, j)))
                        return false;
            }
            return true;
        }
    };
}
