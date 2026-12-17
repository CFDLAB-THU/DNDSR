#include "Cauchy/Implicit/InterfaceLinearization.hpp"
#include "Cauchy/Implicit/ACMJacobianRow.hpp"
#include "Cauchy/Physics/PerfectGasCharacteristics.hpp"
#include "Cauchy/Physics/PerfectGasCompute.hpp"
#include "Cauchy/Physics/PointProperties.hpp"
#include "Cauchy/Physics/PhysicalFlux.hpp"
#include <numeric>

namespace DNDS::Cauchy
{
    template <int N>
    InterfaceLinearization::Blocks<N> InterfaceLinearization::Evaluate(
        const FiniteVolume &fv, const std::array<real, N> &left, std::array<real, N> right,
        real residualScale, real convection, real diffusion, bool roeDissipation) const
    {
        static_assert(N >= 4 && N <= 6);
        const bool acm = fv.Equation().IsACM();
        DNDS_check_throw_info(acm || N == 5, "invalid fixed interface equation");
        const int first = acm ? 0 : 1;
        Eigen::Map<Geom::tPoint> vector(right.data() + first);
        vector = (donorToReceiver * vector).eval();
        const auto gridNormal = std::inner_product(grid.begin(), grid.end(), normal.begin(), real(0));
        Blocks<N> blocks;
        auto &[diagonal, other] = blocks;
        if (acm)
        {
            auto physics = fv.Equation().ACMParameters();
            physics.roe = fv.Settings().numerics.flux == "Roe";
            const auto flux = [&](const auto &l, const auto &r, auto &value)
            {
                ACM::NumericalFlux(physics, l, r, normal, value, N, gridNormal);
                for (int j = 0; j < N; ++j)
                    if (j != 3)
                        value[j] -= .5 * diffusion * (r[j] - l[j]);
                return NumericalStatus{};
            };
            const real scale = residualScale * measure;
            const auto lhs = ACM::AddACMFluxDerivative<N>(left, scale, [&](const auto &q, auto &v)
                                                          { return flux(q, right, v); }, diagonal);
            const auto rhs = ACM::AddACMFluxDerivative<N>(right, scale, [&](const auto &q, auto &v)
                                                          { return flux(left, q, v); }, other);
            DNDS_check_throw_info(lhs && rhs, "nonfinite rank interface ACM derivative");
        }
        else if constexpr (N == 5)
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

    void InterfaceLinearization::CompressibleDonor(PointEvaluator &evaluator, int independent,
                                                   const std::vector<real> &donor, real scale, real radius,
                                                   Eigen::MatrixXd &block) const
    {
        const index width = index(donor.size());
        DNDS_check_throw_info(independent >= 0 && independent <= width - 5 && block.rows() == width && block.cols() == width,
                              "inconsistent interface equation shape");
        FlowState flow{};
        std::copy_n(donor.data(), 5, flow.data());
        Eigen::Map<Geom::tPoint> momentum(flow.data() + 1);
        momentum = (donorToReceiver * momentum).eval();
        // Differentiate the same energy convention and composition as the
        // ordinary cell Jacobian. Species are stored as Ns-1 densities.
        // The optional RANS block precedes the transported species.
        const index firstSpecies = width - independent;
        const auto point = evaluator.Evaluate(flow, {donor.data() + firstSpecies, independent});
        real speed = 0;
        for (int d = 0; d < 3; ++d)
            speed += (flow[1 + d] / flow[0] - grid[d]) * normal[d];
        struct SpeciesDirection
        {
            index species;
            real operator[](int k) const { return real(species == k); }
        };
        const real factor = .5 * scale * measure;
        for (index column = 0; column < width; ++column)
        {
            FlowState direction{};
            if (column < 5)
                direction[column] = 1;
            const real dp = PreparePrimitiveDerivative(flow, direction, point, SpeciesDirection{column - firstSpecies}).pressure;
            const auto flux = PrepareCompressibleFluxDerivative(flow, direction, point.thermo.pressure, dp, normal, grid);
            real deltaSpeed = 0;
            for (int d = 0; d < 3; ++d)
                deltaSpeed += (direction[1 + d] - flow[1 + d] / flow[0] * direction[0]) * normal[d] / flow[0];
            for (index row = 0; row < width; ++row)
            {
                const real dc = real(row == column);
                const auto derivative = row < 5 ? flux[row] : PrepareAdvectedScalarFluxDerivative(donor[row], dc, speed, deltaSpeed);
                block(row, column) = factor * (derivative - radius * dc);
            }
        }
        block.middleCols<3>(1) = (block.middleCols<3>(1) * donorToReceiver).eval();
        DNDS_check_throw_info(block.allFinite(), "nonfinite extended interface derivative");
    }

    template InterfaceLinearization::Blocks<6> InterfaceLinearization::Evaluate<6>(
        const FiniteVolume &, const std::array<real, 6> &, std::array<real, 6>, real, real, real, bool) const;
    template InterfaceLinearization::Blocks<4> InterfaceLinearization::Evaluate<4>(
        const FiniteVolume &, const std::array<real, 4> &, std::array<real, 4>, real, real, real, bool) const;
    template InterfaceLinearization::Blocks<5> InterfaceLinearization::Evaluate<5>(
        const FiniteVolume &, const std::array<real, 5> &, std::array<real, 5>, real, real, real, bool) const;
}
