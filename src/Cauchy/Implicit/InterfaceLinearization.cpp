#include "Cauchy/Implicit/InterfaceLinearization.hpp"
#include "Cauchy/Implicit/ACMJacobianRow.hpp"
#include "Cauchy/Physics/PerfectGasCharacteristics.hpp"
#include "Cauchy/Physics/PerfectGasCompute.hpp"
#include <numeric>

namespace DNDS::Cauchy
{
    template <int N>
    InterfaceLinearization::Blocks<N> InterfaceLinearization::Evaluate(
        const FiniteVolume &fv, const std::array<real, N> &left, std::array<real, N> right,
        real residualScale, real convection, real diffusion, bool roeDissipation) const
    {
        static_assert(N == 4 || N == 5);
        constexpr int first = N == 4 ? 0 : 1;
        Eigen::Map<Geom::tPoint> vector(right.data() + first);
        vector = (donorToReceiver * vector).eval();
        const auto gridNormal = std::inner_product(grid.begin(), grid.end(), normal.begin(), real(0));
        Blocks<N> blocks;
        auto &[diagonal, other] = blocks;
        if constexpr (N == 4)
        {
            auto physics = fv.Equation().ACMParameters();
            physics.roe = fv.Settings().numerics.flux == "Roe";
            const auto flux = [&](const auto &l, const auto &r, auto &value)
            {
                ACM::NumericalFlux(physics, l, r, normal, value, 4, gridNormal);
                for (int j = 0; j < 3; ++j)
                    value[j] -= .5 * diffusion * (r[j] - l[j]);
                return NumericalStatus{};
            };
            const real scale = residualScale * measure;
            const auto lhs = ACM::AddACMFluxDerivative<4>(left, scale, [&](const auto &q, auto &v)
                                                          { return flux(q, right, v); }, diagonal);
            const auto rhs = ACM::AddACMFluxDerivative<4>(right, scale, [&](const auto &q, auto &v)
                                                          { return flux(left, q, v); }, other);
            DNDS_check_throw_info(lhs && rhs, "nonfinite rank interface ACM derivative");
        }
        else
        {
            using Matrix = Eigen::Matrix<real, 5, 5>;
            const auto &gas = fv.Equation().Gas();
            Matrix dissipation = Matrix::Identity() * (convection + diffusion);
            if (roeDissipation)
            {
                const auto basis = TryPerfectGasCharacteristics(gas, left, right, normal);
                DNDS_check_throw_info(basis && !basis.value.componentwiseFallback, "invalid rank interface Roe states");
                const auto acoustic = [&](const FlowState &state)
                {
                    const real p = gas.Pressure(state);
                    return Riemann::AcousticState{{state, p}, std::sqrt(gas.gamma * p / state[0])};
                };
                const auto l = acoustic(left), r = acoustic(right);
                const auto &numerics = fv.Settings().numerics;
                const auto kind = Riemann::RiemannFlux::Resolve(numerics.flux).Kind();
                const auto signals = EvaluatePerfectGasRiemann(gas, kind, l, r, l, r, normal,
                                                               grid, normal, numerics.riemann.KernelSettings(kind));
                Eigen::Matrix<real, 5, 1> speeds;
                speeds << signals.contact, signals.contact, signals.contact, signals.acousticPlus, signals.acousticMinus;
                dissipation = Eigen::Map<const Matrix>(basis.value.inverse.data()) * speeds.asDiagonal() *
                              Eigen::Map<const Matrix>(basis.value.forward.data());
                dissipation.diagonal().array() += diffusion;
            }
            const auto derivative = gas.FluxJacobian(right, normal);
            const real scale = .5 * residualScale * measure;
            diagonal += scale * dissipation;
            other += scale * (Eigen::Map<const Matrix>(derivative.data()) - dissipation);
            other.diagonal().array() -= scale * gridNormal;
        }
        other.template middleCols<3>(first) = (other.template middleCols<3>(first) * donorToReceiver).eval();
        DNDS_check_throw_info(diagonal.allFinite() && other.allFinite(), "nonfinite rank interface block");
        return blocks;
    }

    template InterfaceLinearization::Blocks<4> InterfaceLinearization::Evaluate<4>(
        const FiniteVolume &, const std::array<real, 4> &, std::array<real, 4>, real, real, real, bool) const;
    template InterfaceLinearization::Blocks<5> InterfaceLinearization::Evaluate<5>(
        const FiniteVolume &, const std::array<real, 5> &, std::array<real, 5>, real, real, real, bool) const;
}
