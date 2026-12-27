#pragma once

#include "ImmersedColumns.hpp"
#include "Cauchy/Boundary/WallModelEvaluation.hpp"

namespace DNDS::Cauchy
{
    template <class Means, class Modes, class Output>
    DNDS_DEVICE_CALLABLE void SampleImmersedPolynomial(index i, const ImmersedPolynomialPoint &q,
                                                       Means means, Modes finalized, Output out)
    {
        for (int c = 0; c < 5; ++c)
        {
            real value = means(q.cell, c);
            for (int m = 0; m < q.modes; ++m)
                value += q.shape[m] * finalized(q.cell, c * q.modes + m);
            out(i, c) = value;
        }
    }

    /// Interpolate p/rho, velocity and pressure. The synthetic wall trace
    /// participates only as support and takes pressure from the first donor.
    template <class Means>
    DNDS_DEVICE_CALLABLE WallModel::CellState InterpolateImmersedRay(const PerfectGas &gas, real temperature,
                                                                     const ImmersedRayBracket &q, Means means)
    {
        using namespace WallModel;
        if (q.lower == q.upper)
            return ReadState(means, q.upper);
        const auto primitive = [&](int slot)
        {
            const auto u = ReadState(means, slot < 0 ? q.anchor : slot);
            const real p = CellPressure(gas, u);
            if (!(p > 0) || !std::isfinite(p))
                return CellState{};
            if (slot < 0)
                return CellState{gas.gasConstant * temperature, 0, 0, 0, p};
            return CellState{p / u[0], u[1] / u[0], u[2] / u[0], u[3] / u[0], p};
        };
        auto a = primitive(q.lower);
        const auto b = primitive(q.upper);
        if (!(a[0] > 0 && b[0] > 0))
            return {};
        const auto c = q.thirdWeight ? primitive(q.third) : CellState{};
        for (int k = 0; k < 5; ++k)
        {
            const real delta = b[k] - a[k];
            const real linear = a[k] + q.fraction * delta;
            const real value = c[0] > 0 ? linear + q.thirdWeight * (c[k] - a[k]) + q.rightCorrection * delta : linear;
            a[k] = std::clamp(std::isfinite(value) ? value : linear, std::min(a[k], b[k]), std::max(a[k], b[k]));
        }
        const real rho = a[4] / a[0];
        return {rho, rho * a[1], rho * a[2], rho * a[3],
                a[4] / (gas.gamma - 1) + .5 * rho * (a[1] * a[1] + a[2] * a[2] + a[3] * a[3])};
    }

    struct ImmersedStationSampling
    {
        SpanView<const ImmersedRayBracket> brackets;
        bool fixed;
    };

    /// The physical owner evaluates a station once, before projection.
    /// The fixed Fu path has neither a gradient pull nor forced-column scratch.
    template <bool Mixed, int SharedThreads = 0, class Stations, class Means, class Gradients, class Output>
    DNDS_DEVICE_CALLABLE void SelectImmersedStation(const PerfectGas &gas, ImmersedColumn column,
                                                    Stations stations, Means means, Output output,
                                                    WallModel::MixedControls controls, Gradients gradients,
                                                    ImmersedStationSampling sampling)
    {
        const auto model = WallModel::ColumnGas(gas);
        WallModel::StationFlux flux;
        int choice = 0;
        if constexpr (!Mixed)
        {
            flux = WallModel::EvaluateEquilibriumSegment<SharedThreads>(int(column.end - column.first), model, column.wall, [&](int j)
                                                                        { return stations(column.first + j, 0); }, [&](index slot)
                                                                        {
                if (sampling.brackets.size())
                    return InterpolateImmersedRay(gas, column.wall.temperature, sampling.brackets[slot], means);
                return WallModel::ReadState(means, slot); }, [&](const auto &state)
                                                                        { return WallModel::CellPressure(gas, state); }, sampling.fixed)
                       .equilibrium;
            choice = flux.height > 0 ? 1 : 0;
        }
        if (!choice && column.molecular >= 0 && column.height > 0)
        {
            const auto state = WallModel::ReadState(means, column.molecular);
            flux = WallModel::MatchStation<false, SharedThreads>(model, column.wall, state, WallModel::CellPressure(gas, state),
                                                                 column.height, {WallModel::Damping::Molecular});
            choice = flux.height > 0 ? 2 : 0;
            if constexpr (Mixed)
            {
                if (choice)
                {
                    // The common short-column closure expects five 3-vectors.
                    // A two-dimensional solver packs only x,y in each row.
                    const auto gradient = [&](index slot, int k)
                    {
                        if (gradients.Width() == 15)
                            return real(gradients(slot, k));
                        return k % 3 == 2 ? real(0) : real(gradients(slot, 2 * (k / 3) + k % 3));
                    };
                    const auto selected = WallModel::ReduceMixed<SharedThreads>(
                        controls, gas, column.wall, column.first, column.end, stations, means, gradient);
                    WallModel::ShortColumn first;
                    if (!(selected.closest.height > 0))
                        first = WallModel::EvaluateShort<SharedThreads>(
                            model, controls, column.wall, state, WallModel::CellPressure(gas, state), column.height,
                            gas.gamma, [&](int k)
                            { return gradient(column.molecular, k); });
                    WallModel::ColumnWeights weights;
                    flux = WallModel::BlendWall(selected, flux, first, {}, controls, weights);
                    if (weights.equilibrium > 0)
                        flux.height = selected.band.equilibrium.height;
                    else if (weights.forced > 0)
                        flux.height = selected.closest.height > 0 ? selected.closest.height : first.height;
                    if (weights.equilibrium == 1)
                        choice = 1;
                    else if (weights.equilibrium > 0 || weights.forced > 0)
                        choice = 3;
                }
            }
        }
        for (int d = 0; d < 3; ++d)
            output(column.site, d) = choice ? flux.direction[d] * flux.shear : 0;
        output(column.site, 3) = choice ? flux.heat : 0;
        output(column.site, 4) = choice;
        output(column.site, 5) = flux.height;
    }

    /// A failed match leaves its share resolved. A grazing row with
    /// zero projected area removes resolved shear and heat entirely.
    template <class Weights, class Values, class Traces>
    DNDS_DEVICE_CALLABLE void SumImmersedFlux(ImmersedFluxRow f, Weights weights, index owned,
                                              Values values, Values ghosts, Traces traces)
    {
        real total = 0, modeled = 0;
        std::array<real, 4> flux{};
        for (index i = f.first; i < f.end; ++i)
        {
            const auto q = weights(i, 0);
            total += q.coefficient;
            const auto &source = q.slot < owned ? values : ghosts;
            const index row = q.slot < owned ? q.slot : q.slot - owned;
            if (source(row, 4) == 0)
                continue;
            modeled += q.coefficient;
            for (int d = 0; d < 4; ++d)
                flux[d] += q.coefficient * source(row, d);
        }
        traces(f.point, ShiftedWall::Fraction) = total > 0 ? modeled / total : 1;
        for (int d = 0; d < 4; ++d)
            traces(f.point, ShiftedWall::Model + d) = flux[d];
    }
}
