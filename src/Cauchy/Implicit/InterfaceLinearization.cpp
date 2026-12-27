#include "Cauchy/Implicit/InterfaceLinearization.hpp"
#include "Cauchy/Implicit/InterfaceBlocks.hpp"
#include "Cauchy/Physics/PointProperties.hpp"
#include "Cauchy/Physics/PhysicalFlux.hpp"

namespace DNDS::Cauchy
{
    InterfaceMetric InterfaceLinearization::Metric() const
    {
        InterfaceMetric metric{normal, grid, measure, {}};
        std::copy_n(donorToReceiver.data(), 9, metric.rotation.begin());
        return metric;
    }

    InterfacePhysics InterfaceLinearization::Parameters(const FiniteVolume &fv, bool roeDissipation)
    {
        InterfacePhysics p;
        p.acm = fv.Equation().IsACM();
        if (p.acm)
        {
            p.artificial = fv.Equation().ACMParameters();
            p.artificial.roe = fv.Settings().numerics.flux == "Roe";
        }
        else
        {
            p.gas = fv.Equation().Gas();
            p.roe = roeDissipation;
            if (p.roe)
            {
                const auto &numerics = fv.Settings().numerics;
                p.solver = Riemann::RiemannFlux::Resolve(numerics.flux).Kind();
                p.settings = numerics.riemann.KernelSettings(p.solver);
            }
        }
        return p;
    }

    template <int N>
    InterfaceLinearization::Blocks<N> InterfaceLinearization::Evaluate(
        const FiniteVolume &fv, const std::array<real, N> &left, std::array<real, N> right,
        real residualScale, real convection, real diffusion, bool roeDissipation) const
    {
        Blocks<N> blocks;
        DNDS_check_throw_info(Metric().Evaluate<N>(Parameters(fv, roeDissipation), left, right, residualScale,
                                                   convection, diffusion, blocks.diagonal, blocks.other),
                              "invalid rank interface derivative");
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
