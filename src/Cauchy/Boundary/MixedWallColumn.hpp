#pragma once

#include "Cauchy/Boundary/WallColumnMatching.hpp"
#include "Cauchy/Boundary/NonEquilibriumWallColumn.hpp"

namespace DNDS::Cauchy::WallModel
{
#ifdef __CUDACC__
#    define DNDS_WM_MIXED_CALLABLE __host__ __device__
#else
#    define DNDS_WM_MIXED_CALLABLE
#endif

    struct MixedControls
    {
        double referenceLength = 10, heatFloor = 5 / 2.580139617e5;
        double etaOverride = -1, lambdaOverride = -1;

        DNDS_WM_MIXED_CALLABLE bool PureEquilibrium() const { return etaOverride == 0 && lambdaOverride == 0; }
        DNDS_WM_MIXED_CALLABLE bool NeedsShortColumn() const { return etaOverride != 0; }
    };

    struct VectorFlux
    {
        Direction traction{};
        double heat = 0;
    };

    struct MixedStation
    {
        StationFlux equilibrium{};
        double wallUnits = 0;
    };

    struct ShortColumn
    {
        double height = 0, confidence = 0, departure = 0;
        Direction direction{};
        VectorFlux turbulent{};
    };

    struct MixedSegment
    {
        MixedStation head{}, tail{}, nearest{}, band{};
        ShortColumn closest{};
    };
    inline constexpr int MixedSegmentWidth = 38;
    static_assert(sizeof(MixedSegment) == MixedSegmentWidth * sizeof(double));

    DNDS_WM_MIXED_CALLABLE inline double Smooth(double value, double begin, double end)
    {
        const double x = std::clamp((value - begin) / (end - begin), 0., 1.);
        return x * x * (3 - 2 * x);
    }

    DNDS_WM_MIXED_CALLABLE inline Direction TangentVelocity(const CellState &state, Direction normal)
    {
        Direction velocity{state[1] / state[0], state[2] / state[0], state[3] / state[0]};
        const double normalVelocity = Dot(velocity, normal);
        for (int d = 0; d < 3; ++d)
            velocity[d] -= normalVelocity * normal[d];
        return velocity;
    }

    DNDS_WM_MIXED_CALLABLE inline double Norm(Direction value) { return std::sqrt(Dot(value, value)); }

    DNDS_WM_MIXED_CALLABLE inline VectorFlux AsVector(StationFlux value)
    {
        return {{value.shear * value.direction[0], value.shear * value.direction[1], value.shear * value.direction[2]}, value.heat};
    }

    DNDS_WM_MIXED_CALLABLE inline double BandDistance(double value)
    {
        return std::max(0., std::max(30. - value, value - 120.));
    }

    DNDS_WM_MIXED_CALLABLE inline void PreferBand(MixedStation &best, const MixedStation &candidate)
    {
        const double h = candidate.equilibrium.height;
        if (!(h > 0))
            return;
        const auto distance = BandDistance(candidate.wallUnits), previous = BandDistance(best.wallUnits);
        if (!(best.equilibrium.height > 0) || distance < previous || (distance == previous && h < best.equilibrium.height))
            best = candidate;
    }

    DNDS_WM_MIXED_CALLABLE inline void AddWindow(MixedSegment &segment, const MixedStation &candidate)
    {
        const double h = candidate.equilibrium.height;
        if (!(h > 0))
            return;
        if (!(segment.nearest.equilibrium.height > 0) || h < segment.nearest.equilibrium.height)
            segment.nearest = candidate;
        PreferBand(segment.band, candidate);
    }

    DNDS_WM_MIXED_CALLABLE inline void BridgeWindow(MixedSegment &result, const MixedStation &previous, const MixedStation &next)
    {
        if (StablePair(previous.equilibrium, next.equilibrium))
            AddWindow(result, previous);
    }

    DNDS_WM_MIXED_CALLABLE inline void MergeMixedSegment(MixedSegment &out, const MixedSegment &segment)
    {
        BridgeWindow(out, out.tail, segment.head);
        AddWindow(out, segment.nearest);
        AddWindow(out, segment.band);
        out.tail = segment.tail;
        if (!(out.closest.height > 0))
            out.closest = segment.closest;
    }

    template <bool CheckTangency, int SharedThreads = 0, class Point>
    DNDS_WM_MIXED_CALLABLE MixedStation EvaluateStation(const GasProperties &gas, WallReference wall,
                                                        Point point, const CellState &state, double p)
    {
        MixedStation result;
        result.equilibrium = MatchStation<CheckTangency, SharedThreads>(gas, wall, state, p, point.height);
        if (result.equilibrium.height > 0)
        {
            const auto mu = gas.Viscosity(p / (state[0] * gas.gasConstant));
            result.wallUnits = point.height * std::sqrt(state[0] * result.equilibrium.shear) / mu;
        }
        return result;
    }

    template <int SharedThreads = 0, class PointAt, class StateAt, class PressureOf>
    DNDS_WM_MIXED_CALLABLE MixedStation EvaluateEquilibriumSegment(int count, const GasProperties &gas, WallReference wall,
                                                                   PointAt pointAt, StateAt stateAt, PressureOf pressureOf,
                                                                   bool nearestIfAllHigh = false)
    {
        MixedStation best, first;
        for (int i = 0; i < count; ++i)
        {
            const auto point = pointAt(i);
            const auto state = stateAt(point.slot);
            const auto candidate = EvaluateStation<false, SharedThreads>(gas, wall, point, state, pressureOf(state));
            if (!(candidate.equilibrium.height > 0) || !std::isfinite(candidate.wallUnits))
                continue;
            // Fixed stations are ordered by physical distance. A lower y*
            // farther out can otherwise select a different thermal layer.
            if (nearestIfAllHigh)
            {
                if (candidate.wallUnits <= 120.)
                    nearestIfAllHigh = false;
                else if (!(first.equilibrium.height > 0))
                    first = candidate;
            }
            PreferBand(best, candidate);
            if (best.equilibrium.height > 0 && BandDistance(best.wallUnits) == 0)
                break;
        }
        return nearestIfAllHigh ? first : best;
    }

    template <int SharedThreads = 0, class PointAt, class StateAt, class PressureOf, class ShortAt>
    DNDS_WM_MIXED_CALLABLE MixedSegment EvaluateMixedSegment(int count, MixedControls controls, const GasProperties &gas,
                                                             WallReference wall, PointAt pointAt, StateAt stateAt,
                                                             PressureOf pressureOf, ShortAt shortAt)
    {
        MixedSegment out;
        for (int j = 0; j < count; ++j)
        {
            const auto point = pointAt(j);
            const auto state = stateAt(point.slot);
            const double p = pressureOf(state);
            MixedStation next;
            if (point.height > 0 && p > 0 && std::isfinite(p))
            {
                // Once the first in-band stable window is known, later
                // windows cannot beat it. Keep the very last cell to bridge.
                if (!(out.band.equilibrium.height > 0) || BandDistance(out.band.wallUnits) > 0 || j + 1 == count)
                    next = EvaluateStation<true, SharedThreads>(gas, wall, point, state, p);
                if (controls.NeedsShortColumn() && !(out.closest.height > 0))
                    out.closest = shortAt(point.slot, state, p, point.height, next.equilibrium);
            }
            // A skipped geometric layer breaks the window, including when
            // it is the first sample sent by the next donor interval.
            const bool adjacent = point.adjacent;
            if (j == 0 && adjacent)
                out.head = next;
            if (adjacent)
                BridgeWindow(out, out.tail, next);
            out.tail = next;
        }
        return out;
    }

    template <int SharedThreads = 0, class ValueAt>
    DNDS_WM_MIXED_CALLABLE ShortColumn EvaluateShort(const GasProperties &gas, MixedControls controls, WallReference wall,
                                                     const CellState &state, double p, double height, double gamma, ValueAt grad,
                                                     bool molecular = false, StationFlux equilibrium = {})
    {
        ShortColumn out;
        if (!(height > 0 && p > 0 && state[0] > 0))
            return out;
        out.height = height;
        const double rho = state[0], temp = p / (rho * gas.gasConstant), enthalpy = (state[4] + p) / rho;
        const Direction velocity{state[1] / rho, state[2] / rho, state[3] / rho};
        const Direction tangent = TangentVelocity(state, wall.normal);
        const double speed = Norm(tangent);
        if (speed > 1e-10)
            for (int d = 0; d < 3; ++d)
                out.direction[d] = tangent[d] / speed;
        Direction gp{}, acceleration{};
        double energy = 0;
        for (int d = 0; d < 3; ++d)
        {
            const double dr = grad(d), de = grad(12 + d);
            double dp = de + .5 * Dot(velocity, velocity) * dr;
            for (int k = 0; k < 3; ++k)
            {
                const double dm = grad(3 * (1 + k) + d);
                dp -= velocity[k] * dm;
                acceleration[k] += velocity[d] * (dm - velocity[k] * dr);
            }
            gp[d] = (gamma - 1) * dp;
            energy += velocity[d] * (de + gp[d] - enthalpy * dr);
        }
        const double gpNormal = Dot(gp, wall.normal), aNormal = Dot(acceleration, wall.normal);
        Direction stressMoment{};
        for (int d = 0; d < 3; ++d)
        {
            gp[d] -= gpNormal * wall.normal[d];
            acceleration[d] -= aNormal * wall.normal[d];
            stressMoment[d] = height * (gp[d] / 2 + acceleration[d] / 6);
        }
        if (controls.etaOverride < 0 && !molecular)
        {
            if (!(equilibrium.height > 0))
            {
                const auto flux = SolveColumn<48, SharedThreads>(gas, {}, {height, p, wall.temperature, temp, speed});
                if (flux.converged)
                    equilibrium = {height, flux.shear, flux.heatIntoWall, {}};
            }
            if (equilibrium.height > 0)
            {
                const double fs = Norm(stressMoment), fq = height * std::abs(energy) / 6;
                if (std::isfinite(fs) && std::isfinite(fq))
                    out.departure = std::max(fs / (equilibrium.shear + fs + 5e-5),
                                             fq / (std::abs(equilibrium.heat) + fq + controls.heatFloor));
            }
        }
        // The height factor is exactly zero beyond the outer blend endpoint.
        // Keep departure and direction for eta, but neither forced solve can
        // contribute to the traction or heat at zero confidence.
        const double heightConfidence = 1 - Smooth(height / controls.referenceLength, .005, .015);
        if (heightConfidence == 0 || (!molecular && controls.lambdaOverride == 1))
            return out;
        const double input[]{height, p, wall.temperature, temp, tangent[0], tangent[1], tangent[2],
                             gp[0], gp[1], gp[2], acceleration[0], acceleration[1], acceleration[2], energy};
        const double settings[]{.9, molecular ? 0. : .41, 17};
        // The two forcing profiles run sequentially, including Picard retries.
        ForcedColumnWorkspace<48, SharedThreads> workspace;
        const auto linear = SolveForcedColumn<48, SharedThreads>(workspace, gas, settings, input, 1);
        const auto square = SolveForcedColumn<48, SharedThreads>(workspace, gas, settings, input, 2);
        if (linear.status <= 0 || square.status <= 0)
            return out;
        Direction delta{};
        for (int d = 0; d < 3; ++d)
            delta[d] = linear.shear[d] - square.shear[d];
        const double stressError = Norm(delta) / (std::max(Norm(linear.shear), Norm(square.shear)) + 5e-5);
        const double heatError = std::abs(linear.heat - square.heat) / (std::max(std::abs(linear.heat), std::abs(square.heat)) + controls.heatFloor);
        out.confidence = (1 - Smooth(std::max(stressError, heatError), .10, .35)) *
                         heightConfidence;
        out.turbulent = {linear.shear, linear.heat};
        return out;
    }

    struct MixedWallState
    {
        double laminar = 0;
        double forcedMolecularConfidence = 0;
        VectorFlux forcedMolecular{};
    };

    /// Optional diagnostics for a stationary column with lambda fixed to zero.
    struct ColumnWeights
    {
        double equilibrium = 0, forced = 0;
    };

    DNDS_WM_MIXED_CALLABLE inline StationFlux BlendWall(const MixedSegment &selected, StationFlux molecular,
                                                        const ShortColumn &first, const MixedWallState &state,
                                                        MixedControls controls, ColumnWeights &weights)
    {
        if (!(molecular.height > 0))
            return {};
        const bool hasEquilibrium = selected.nearest.equilibrium.height > 0;
        const auto &n = selected.closest.height > 0 ? selected.closest : first;
        double eta = controls.etaOverride;
        if (eta < 0)
        {
            const double turning = Dot(n.direction, n.direction) > 0 && Dot(molecular.direction, molecular.direction) > 0
                                       ? .5 * (1 - std::clamp(Dot(molecular.direction, n.direction), -1., 1.))
                                       : 0;
            eta = hasEquilibrium ? Smooth(std::max(n.departure, turning), .10, .45) : 1.;
        }
        const double laminar = controls.lambdaOverride < 0 ? std::clamp(state.laminar, 0., 1.) : controls.lambdaOverride;
        const double we = hasEquilibrium ? (1 - laminar) * (1 - eta) : 0.;
        const double wt = (1 - laminar) * eta * n.confidence;
        const double wm = laminar * eta * state.forcedMolecularConfidence;
        const double wl = 1 - we - wt - wm;
        weights = {we, wt};
        const auto low = AsVector(molecular), near = AsVector(selected.nearest.equilibrium), band = AsVector(selected.band.equilibrium);
        const double wb = hasEquilibrium ? 1 - Smooth(selected.band.equilibrium.height / selected.nearest.equilibrium.height, 1.5, 4.) : 0.;
        VectorFlux flux;
        for (int d = 0; d < 3; ++d)
            flux.traction[d] = wl * low.traction[d] + we * ((1 - wb) * near.traction[d] + wb * band.traction[d]) +
                               wt * n.turbulent.traction[d] + wm * state.forcedMolecular.traction[d];
        flux.heat = wl * low.heat + we * ((1 - wb) * near.heat + wb * band.heat) + wt * n.turbulent.heat + wm * state.forcedMolecular.heat;
        const double magnitude = Norm(flux.traction);
        if (magnitude > 0)
            for (auto &v : flux.traction)
                v /= magnitude;
        return {molecular.height, magnitude, flux.heat, flux.traction};
    }

    DNDS_WM_MIXED_CALLABLE inline StationFlux BlendWall(const MixedSegment &selected, StationFlux molecular,
                                                        const ShortColumn &first, const MixedWallState &state,
                                                        MixedControls controls = {})
    {
        ColumnWeights unused;
        return BlendWall(selected, molecular, first, state, controls, unused);
    }

    inline constexpr int EquilibriumSegmentWidth = 7;

    template <class View>
    DNDS_WM_MIXED_CALLABLE void WriteStation(View view, std::int64_t row, int offset, const MixedStation &station)
    {
        WriteFlux(view, row, offset, station.equilibrium);
        view(row, offset + 6) = station.wallUnits;
    }

    template <class View>
    DNDS_WM_MIXED_CALLABLE MixedStation ReadStation(View view, std::int64_t row, int offset)
    {
        return {ReadFlux(view, row, offset), view(row, offset + 6)};
    }

    template <class View>
    DNDS_WM_MIXED_CALLABLE void WriteMixed(View view, std::int64_t row, const MixedSegment &result)
    {
        WriteStation(view, row, 0, result.head);
        WriteStation(view, row, 7, result.tail);
        WriteStation(view, row, 14, result.nearest);
        WriteStation(view, row, 21, result.band);
        view(row, 28) = result.closest.height;
        view(row, 29) = result.closest.confidence;
        view(row, 30) = result.closest.departure;
        for (int d = 0; d < 3; ++d)
        {
            view(row, 31 + d) = result.closest.direction[d];
            view(row, 34 + d) = result.closest.turbulent.traction[d];
        }
        view(row, 37) = result.closest.turbulent.heat;
    }

    template <class View>
    DNDS_WM_MIXED_CALLABLE MixedSegment ReadMixed(View view, std::int64_t row)
    {
        return {ReadStation(view, row, 0), ReadStation(view, row, 7), ReadStation(view, row, 14), ReadStation(view, row, 21), {view(row, 28), view(row, 29), view(row, 30), {view(row, 31), view(row, 32), view(row, 33)}, {{view(row, 34), view(row, 35), view(row, 36)}, view(row, 37)}}};
    }

#undef DNDS_WM_MIXED_CALLABLE
}
