#pragma once

#include "Cauchy/Boundary/EquilibriumWallColumn.hpp"
#include <cstdint>
#include <limits>

namespace DNDS::Cauchy::WallModel
{
#ifdef __CUDACC__
#    define DNDS_WM_CALLABLE __host__ __device__
#else
#    define DNDS_WM_CALLABLE
#endif

    using CellState = std::array<double, 5>;
    using Direction = std::array<double, 3>;

    struct WallReference
    {
        Direction normal;
        double temperature;
    };

    struct StationFlux
    {
        double height = 0;
        double shear = 0, heat = 0;
        Direction direction{};
    };

    DNDS_WM_CALLABLE inline double Dot(Direction left, Direction right)
    {
        return left[0] * right[0] + left[1] * right[1] + left[2] * right[2];
    }

    template <bool checkTangency = true, int SharedThreads = 0>
    DNDS_WM_CALLABLE inline StationFlux MatchStation(const GasProperties &gas, WallReference wall,
                                                     const CellState &state, double pressure, double height,
                                                     const ColumnOptions &options = {})
    {
        if (!(height > 0 && pressure > 0 && std::isfinite(pressure)))
            return {};
        Direction velocity{state[1] / state[0], state[2] / state[0], state[3] / state[0]};
        const double normalVelocity = Dot(velocity, wall.normal);
        for (int d = 0; d < 3; ++d)
            velocity[d] -= normalVelocity * wall.normal[d];
        const double speed = std::sqrt(Dot(velocity, velocity));
        if constexpr (checkTangency)
            if (!(speed >= .035 && std::abs(normalVelocity) <= .35 * speed))
                return {};
        if (speed > 0)
            for (auto &v : velocity)
                v /= speed;
        else
            velocity = {};
        const double temperature = pressure / (state[0] * gas.gasConstant);
        const auto flux = SolveColumn<48, SharedThreads>(gas, options, {height, pressure, wall.temperature, temperature, speed});
        return flux.converged ? StationFlux{height, flux.shear, flux.heatIntoWall, velocity} : StationFlux{};
    }

    DNDS_WM_CALLABLE inline bool StablePair(const StationFlux &near, const StationFlux &far)
    {
        const auto close = [](double a, double b, double floor)
        { return std::abs(a - b) <= .25 * std::max({std::abs(a), std::abs(b), floor}); };
        return near.height > 0 && far.height > 0 && Dot(near.direction, far.direction) >= .9 &&
               close(near.shear, far.shear, 1e-5) && close(near.heat, far.heat, 1e-4);
    }

    template <class View>
    DNDS_WM_CALLABLE void WriteFlux(View output, std::int64_t row, int offset, StationFlux flux)
    {
        output(row, offset) = flux.height;
        output(row, offset + 1) = flux.shear;
        output(row, offset + 2) = flux.heat;
        for (int d = 0; d < 3; ++d)
            output(row, offset + 3 + d) = flux.direction[d];
    }

    template <class View>
    DNDS_WM_CALLABLE StationFlux ReadFlux(View input, std::int64_t row, int offset)
    {
        return {input(row, offset), input(row, offset + 1), input(row, offset + 2), {input(row, offset + 3), input(row, offset + 4), input(row, offset + 5)}};
    }

}

#undef DNDS_WM_CALLABLE
