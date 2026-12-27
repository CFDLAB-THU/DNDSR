#pragma once

#include "Cauchy/Boundary/EquilibriumWallColumn.hpp"

#ifdef __CUDACC__
#    define DNDS_WM_FORCED_CALLABLE __host__ __device__
#else
#    define DNDS_WM_FORCED_CALLABLE
#endif

// Isothermal signed thin-layer momentum and energy column. Coefficients
// supplied at the exchange station are frozen through one Picard solve.
namespace DNDS::Cauchy::WallModel
{
    using ForcedVector = std::array<double, 3>;

    struct ForcedColumnFlux
    {
        ForcedVector shear{};
        double heat = 0;
        int status = -1;
    };

    /// One scratch column shared by successive solves. Keep the integrated
    /// shape on the host. On the device it can be recovered from y and h
    /// without reserving a sixth shared tile.
    template <int N, int SharedThreads = 0>
    struct ForcedColumnWorkspace
    {
        ColumnScratch<N, SharedThreads, 1> y;
        ColumnScratch<N, SharedThreads, 2> dy;
        ColumnScratch<N, SharedThreads, 3> momentum;
        ColumnScratch<N, SharedThreads, 4> thermal;
        std::array<double, N> shape;
    };

    template <int N, int SharedThreads = 0>
    DNDS_WM_FORCED_CALLABLE ForcedColumnFlux SolveForcedColumnPicard(ForcedColumnWorkspace<N, SharedThreads> &workspace, const GasProperties &gas, const double *options, const double *input, int power, double relaxation, int limit)
    {
        const double h = input[0], p = input[1], tw = input[2], th = input[3];
        if (!(h > 0 && p > 0 && tw > 0 && th > 0 &&
              std::isfinite(h) && std::isfinite(p) && std::isfinite(tw) && std::isfinite(th)))
            return {};
        for (int k = 4; k < 14; ++k)
            if (!std::isfinite(input[k]))
                return {};

        auto &[y, dy, momentum, thermal, shape] = workspace;
        ColumnScratch<N, SharedThreads> temperature;
        const auto integral = [&](int i)
        {
            const double fraction = workspace.y[i] / h;
            return workspace.y[i] * (power == 1 ? fraction : fraction * fraction) / (power + 1);
        };
        const auto source = [&](int i)
        {
            if constexpr (SharedThreads > 0)
                return integral(i);
            else
                return workspace.shape[i];
        };
        double previous = 0;
        for (int i = 0; i < N; ++i)
        {
            const double next = h * std::expm1(6. * (i + 1) / N) / std::expm1(6.);
            dy[i] = next - previous;
            y[i] = 0.5 * (previous + next);
            const double fraction = y[i] / h;
            temperature[i] = tw + (th - tw) * fraction;
            if constexpr (SharedThreads == 0)
                shape[i] = integral(i);
            previous = next;
        }

        ForcedVector shear{};
        const double muWall = gas.Viscosity(tw);
        double reference = 1e-14;
        for (int k = 0; k < 3; ++k)
        {
            shear[k] = muWall * input[4 + k] / h;
            reference = std::max(reference, std::abs(shear[k]));
        }
        for (int iteration = 1; iteration <= limit; ++iteration)
        {
            const double shearMagnitude = std::sqrt(shear[0] * shear[0] + shear[1] * shear[1] + shear[2] * shear[2]);
            ForcedVector forcedMomentum{};
            double sumMomentum = 0, sumThermal = 0;
            for (int i = 0; i < N; ++i)
            {
                const double rho = p / (gas.gasConstant * temperature[i]);
                const double mu = gas.Viscosity(temperature[i]);
                const double scale = std::sqrt(rho * shearMagnitude);
                const double damping = -std::expm1(-y[i] * scale / (options[2] * mu));
                const double eddy = options[1] * y[i] * scale * damping * damping;
                momentum[i] = dy[i] / (mu + eddy);
                thermal[i] = dy[i] / (gas.specificHeat * (mu / gas.prandtl + eddy / options[0]));
                sumMomentum += momentum[i];
                sumThermal += thermal[i];
                for (int k = 0; k < 3; ++k)
                    forcedMomentum[k] += (y[i] * input[7 + k] + source(i) * input[10 + k]) * momentum[i];
            }

            ForcedVector nextShear{}, speed{};
            for (int k = 0; k < 3; ++k)
                nextShear[k] = (input[4 + k] - forcedMomentum[k]) / sumMomentum;
            double workIntegral = 0;
            for (int i = 0; i < N; ++i)
            {
                double work = 0;
                for (int k = 0; k < 3; ++k)
                {
                    const double stress = nextShear[k] + (y[i] * input[7 + k] + source(i) * input[10 + k]);
                    const double increment = stress * momentum[i];
                    work += stress * (speed[k] + 0.5 * increment);
                    speed[k] += increment;
                }
                // The momentum resistance has had its last use for this
                // iteration. Keep the work for the temperature update.
                momentum[i] = work;
                workIntegral += (work - (source(i) * input[13])) * thermal[i];
            }
            const double heat = (th - tw + workIntegral) / sumThermal;
            double edgeTemperature = tw, error = 0;
            for (int i = 0; i < N; ++i)
            {
                const double increment = (heat + (source(i) * input[13]) - momentum[i]) * thermal[i];
                const double midpoint = edgeTemperature + 0.5 * increment;
                edgeTemperature += increment;
                if (!(midpoint > 0 && edgeTemperature > 0 && std::isfinite(midpoint) && std::isfinite(edgeTemperature)))
                    return {};
                error = std::max(error, std::abs(midpoint - temperature[i]));
                temperature[i] += relaxation * (midpoint - temperature[i]);
            }
            double shearError2 = 0;
            for (int k = 0; k < 3; ++k)
            {
                const double delta = nextShear[k] - shear[k];
                shearError2 += delta * delta;
            }
            const double shearError = std::sqrt(shearError2);
            if (error <= 1e-8 * std::max(tw, th) && shearError <= 1e-8 * std::max(reference, shearMagnitude))
                return {nextShear, heat, iteration};
            for (int k = 0; k < 3; ++k)
                shear[k] += relaxation * (nextShear[k] - shear[k]);
        }
        return {{}, 0, -2};
    }

    template <int N, int SharedThreads = 0>
    DNDS_WM_FORCED_CALLABLE ForcedColumnFlux SolveForcedColumn(ForcedColumnWorkspace<N, SharedThreads> &workspace, const GasProperties &gas, const double *options, const double *input, int power)
    {
        // Start from the molecular estimate each time. A failed full Picard
        // update retries with the original underrelaxation and iteration cap.
        const auto fast = SolveForcedColumnPicard<N, SharedThreads>(workspace, gas, options, input, power, 1., 80);
        if (fast.status > 0)
            return fast;
        return SolveForcedColumnPicard<N, SharedThreads>(workspace, gas, options, input, power, .65, 160);
    }

    template <int N>
    DNDS_WM_FORCED_CALLABLE ForcedColumnFlux SolveForcedColumn(const GasProperties &gas, const double *options, const double *input, int power)
    {
        ForcedColumnWorkspace<N> workspace;
        return SolveForcedColumn<N>(workspace, gas, options, input, power);
    }
}

#undef DNDS_WM_FORCED_CALLABLE
