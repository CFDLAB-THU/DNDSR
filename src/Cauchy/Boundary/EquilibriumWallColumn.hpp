#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#ifdef __CUDACC__
#    define DNDS_WALL_COLUMN_CALLABLE __host__ __device__
#else
#    define DNDS_WALL_COLUMN_CALLABLE
#endif

namespace DNDS::Cauchy::WallModel
{
    struct GasProperties
    {
        double gasConstant, specificHeat, prandtl;
        double viscosityReference, referenceTemperature, sutherlandConstant;
        bool sutherland = true;

        DNDS_WALL_COLUMN_CALLABLE double Viscosity(double temperature) const
        {
            if (!sutherland)
                return viscosityReference;
            const double ratio = temperature / referenceTemperature;
            return viscosityReference * ratio * std::sqrt(ratio) *
                   (referenceTemperature + sutherlandConstant) / (temperature + sutherlandConstant);
        }
    };

    enum class Damping
    {
        Molecular,
        WallScaled,
        SemiLocal
    };

    struct ColumnOptions
    {
        Damping damping = Damping::SemiLocal;
        double turbulentPrandtl = 0.9;
        double vonKarman = 0.41;
        double dampingConstant = 17;
    };

    struct ColumnInput
    {
        double height, pressure, wallTemperature, sampleTemperature, tangentialSpeed;
    };

    struct ColumnFlux
    {
        double shear = 0;
        double heatIntoWall = 0;
        int iterations = 0;
        bool converged = false;
    };

#ifdef __CUDACC__
    template <int Intervals, int SharedThreads>
    __device__ inline double &SharedColumnValue(int slot, int interval)
    {
        constexpr int count = 5 * Intervals * SharedThreads * sizeof(double) <= 48 * 1024 ? 5 : 1;
        // A single allocation also avoids holes between static symbols
        // when the device linker sees other shared-memory kernels.
        __shared__ double tile[count][Intervals][SharedThreads];
        return tile[slot][interval][threadIdx.x];
    }
#endif

    /// Slot 0 is temperature. A narrow launch also fits four work arrays
    /// in the static shared-memory budget. Equilibrium and forced solves
    /// are sequential, so the same slots serve both, including retries.
    /// A thread owns its column throughout. No block barrier is needed.
    template <int Intervals, int SharedThreads, int Slot = 0>
    struct ColumnScratch
    {
        static_assert(Slot >= 0 && Slot < 5);
        std::array<double, Intervals> local;
        DNDS_WALL_COLUMN_CALLABLE double &operator[](int i)
        {
#ifdef __CUDA_ARCH__
            constexpr int tileBytes = Intervals * SharedThreads * sizeof(double);
            if constexpr (SharedThreads > 0 && (Slot == 0 || 5 * tileBytes <= 48 * 1024))
            {
                static_assert(tileBytes <= 48 * 1024);
                return SharedColumnValue<Intervals, SharedThreads>(Slot, i);
            }
#endif
            return local[i];
        }
    };

    /// The column is at constant pressure and a stationary isothermal wall.
    /// tau = (mu + mu_t) U' and q = k_eff T' + tau U are constant.
    /// Given lagged transport coefficients, integrate the two resistances and
    /// solve both matching constraints directly. The Picard iteration only
    /// updates temperature-dependent properties and the mixing-length closure.
    template <int Intervals, int SharedThreads = 0>
    DNDS_WALL_COLUMN_CALLABLE ColumnFlux SolveColumnPicard(const GasProperties &gas, const ColumnOptions &options, const ColumnInput &input, double relaxation, int limit)
    {
        static_assert(Intervals >= 8);
        const auto positive = [](double value)
        { return std::isfinite(value) && value > 0; };
        if (!(positive(input.height) && positive(input.pressure) &&
              positive(input.wallTemperature) && positive(input.sampleTemperature) &&
              std::isfinite(input.tangentialSpeed) && input.tangentialSpeed >= 0 &&
              positive(gas.gasConstant) && positive(gas.specificHeat) && positive(gas.prandtl) &&
              positive(gas.viscosityReference) && positive(gas.referenceTemperature) &&
              std::isfinite(gas.sutherlandConstant) && gas.sutherlandConstant >= 0 &&
              positive(options.turbulentPrandtl) && positive(options.dampingConstant) &&
              std::isfinite(options.vonKarman) && options.vonKarman >= 0))
            return {};

        ColumnScratch<Intervals, SharedThreads> temperature;
        ColumnScratch<Intervals, SharedThreads, 1> y;
        ColumnScratch<Intervals, SharedThreads, 2> dy;
        ColumnScratch<Intervals, SharedThreads, 3> momentumMid;
        ColumnScratch<Intervals, SharedThreads, 4> thermalResistance;
        const double stretch = 6, logExtent = std::expm1(stretch);
        double previous = 0;
        for (int i = 0; i < Intervals; ++i)
        {
            const double next = input.height * std::expm1(stretch * (i + 1) / Intervals) / logExtent;
            dy[i] = next - previous;
            y[i] = (previous + next) * 0.5;
            temperature[i] = input.wallTemperature + (input.sampleTemperature - input.wallTemperature) * y[i] / input.height;
            previous = next;
        }
        const double wallDensity = input.pressure / (gas.gasConstant * input.wallTemperature);
        const double wallViscosity = gas.Viscosity(input.wallTemperature);
        const double shearScale = wallViscosity * input.tangentialSpeed / input.height;
        double shear = shearScale, heat = 0;
        const double temperatureScale = std::max(input.wallTemperature, input.sampleTemperature);

        for (int iteration = 1; iteration <= limit; ++iteration)
        {
            double momentum = 0, thermal = 0, work = 0;
            for (int i = 0; i < Intervals; ++i)
            {
                const double density = input.pressure / (gas.gasConstant * temperature[i]);
                const double mu = gas.Viscosity(temperature[i]);
                double eddy = 0;
                if (options.damping != Damping::Molecular)
                {
                    const double scale = options.damping == Damping::SemiLocal
                                             ? std::sqrt(density * shear) / mu
                                             : std::sqrt(wallDensity * shear) / wallViscosity;
                    const double damping = -std::expm1(-y[i] * scale / options.dampingConstant);
                    eddy = options.vonKarman * y[i] * std::sqrt(density * shear) * damping * damping;
                }
                const double resistance = dy[i] / (mu + eddy);
                // U_mid = tau * cumulative midpoint resistance. Accumulate
                // its thermal moment before the two endpoint solves.
                momentumMid[i] = momentum + .5 * resistance;
                thermalResistance[i] = dy[i] / (gas.specificHeat * (mu / gas.prandtl + eddy / options.turbulentPrandtl));
                momentum += resistance;
                thermal += thermalResistance[i];
                work += momentumMid[i] * thermalResistance[i];
            }
            const double nextShear = input.tangentialSpeed / momentum;
            const double shearSquared = nextShear * nextShear;
            heat = (input.sampleTemperature - input.wallTemperature + shearSquared * work) / thermal;
            double deltaTemperature = 0;
            double edgeTemperature = input.wallTemperature;
            for (int i = 0; i < Intervals; ++i)
            {
                const double increment = (heat - shearSquared * momentumMid[i]) * thermalResistance[i];
                const double midpoint = edgeTemperature + 0.5 * increment;
                deltaTemperature = std::max(deltaTemperature, std::abs(midpoint - temperature[i]));
                temperature[i] += relaxation * (midpoint - temperature[i]);
                edgeTemperature += increment;
            }
            if (!std::isfinite(heat) || !std::isfinite(nextShear) || !std::isfinite(deltaTemperature))
                return {};
            if (deltaTemperature <= 1e-8 * temperatureScale &&
                std::abs(nextShear - shear) <= 1e-8 * std::max(nextShear, shearScale))
                return {nextShear, heat, iteration, true};
            shear += relaxation * (nextShear - shear);
        }
        return {};
    }

    template <int Intervals = 48, int SharedThreads = 0>
    DNDS_WALL_COLUMN_CALLABLE ColumnFlux SolveColumn(const GasProperties &gas, const ColumnOptions &options, const ColumnInput &input)
    {
        // Start from the molecular estimate each time. A failed full Picard
        // update retries with the original underrelaxation and iteration cap.
        const auto fast = SolveColumnPicard<Intervals, SharedThreads>(gas, options, input, 1., 50);
        if (fast.converged)
            return fast;
        return SolveColumnPicard<Intervals, SharedThreads>(gas, options, input, .65, 100);
    }
}

#undef DNDS_WALL_COLUMN_CALLABLE
