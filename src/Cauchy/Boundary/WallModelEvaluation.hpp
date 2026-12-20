#pragma once

#include "Cauchy/Boundary/WallModelExchange.hpp"

namespace DNDS::Cauchy::WallModel
{
    template <class Points, class Means, class Gradients>
    DNDS_DEVICE_CALLABLE MixedSegment ReduceMixed(MixedControls controls, const PerfectGas &gas, WallReference wall,
                                                  int begin, int end, Points points, Means means, Gradients gradient)
    {
        const auto column = ColumnGas(gas);
        const auto shortAt = [&](index j, const CellState &state, real pressure, real height, StationFlux equilibrium)
        {
            return EvaluateShort(column, controls, wall, state, pressure, height, gas.gamma, [&](int k)
                                 { return gradient(j, k); }, false, equilibrium);
        };
        return EvaluateMixedSegment(end - begin, controls, column, wall, [&](int i)
                                    { return points(begin + i, 0); }, [&](index j)
                                    { return ReadState(means, j); }, [&](const CellState &u)
                                    { return CellPressure(gas, u); }, shortAt);
    }

    template <class Points, class Means>
    DNDS_DEVICE_CALLABLE MixedStation ReduceEquilibrium(const PerfectGas &gas, WallReference wall,
                                                        int begin, int end, Points points, Means means)
    {
        return EvaluateEquilibriumSegment(end - begin, ColumnGas(gas), wall, [&](int i)
                                          { return points(begin + i, 0); }, [&](index j)
                                          { return ReadState(means, j); }, [&](const CellState &u)
                                          { return CellPressure(gas, u); });
    }

    /// Select a single wall flux using local stations or ordered donor summaries.
    /// The first-cell molecular flux supplies the final fallback.
    template <bool EquilibriumOnly, class Points, class Means, class Gradients, class Received>
    DNDS_DEVICE_CALLABLE StationFlux SelectWallFlux(const PerfectGas &gas, MixedControls controls, WallReference wall,
                                                    RayRow ray, bool local, real height, Points points, Means means,
                                                    Gradients gradient, Received received)
    {
        if constexpr (EquilibriumOnly)
        {
            MixedStation best;
            if (local)
                best = ReduceEquilibrium(gas, wall, ray.begin, ray.end, points, means);
            else
                for (int j = ray.begin; j < ray.end; ++j)
                    PreferBand(best, ReadStation(received, j, 0));
            if (best.equilibrium.height > 0)
                return best.equilibrium;
        }
        const auto gasColumn = ColumnGas(gas);
        const auto state = ReadState(means, ray.parent);
        const auto p = CellPressure(gas, state);
        const auto molecular = MatchStation<false>(gasColumn, wall, state, p, height, {Damping::Molecular});
        if constexpr (EquilibriumOnly)
            return molecular;
        else
        {
            if (!(molecular.height > 0))
                return molecular;
            MixedSegment selected;
            if (local)
                selected = ReduceMixed(controls, gas, wall, ray.begin, ray.end, points, means, gradient);
            else
                for (int j = ray.begin; j < ray.end; ++j)
                    MergeMixedSegment(selected, ReadMixed(received, j));
            ShortColumn first;
            if (controls.NeedsShortColumn() && !(selected.closest.height > 0))
                first = EvaluateShort(gasColumn, controls, wall, state, p, height, gas.gamma,
                                      [&](int col)
                                      { return gradient(ray.parent, col); });
            MixedWallState wallState;
            if (controls.lambdaOverride > 0 && controls.NeedsShortColumn())
            {
                const auto laminar = EvaluateShort(gasColumn, controls, wall, state, p, height, gas.gamma, [&](int col)
                                                   { return gradient(ray.parent, col); }, true);
                wallState.forcedMolecularConfidence = laminar.confidence;
                wallState.forcedMolecular = laminar.turbulent;
            }
            return BlendWall(selected, molecular, first, wallState, controls);
        }
    }
}
