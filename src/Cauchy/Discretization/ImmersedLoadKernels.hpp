#pragma once

#include "DNDS/Core/OptionalRef.hpp"
#include "ImmersedDiagnostics.hpp"
#include "Cauchy/Physics/PerfectGas.hpp"
#include "CFV/Math/CartesianTaylorBasis.hpp"
#include "DNDS/Runtime/Array/Array.hpp"
#include "DNDS/Runtime/Storage/Metadata.hpp"

namespace DNDS::Cauchy::WallLoad
{
    struct Site
    {
        index body, cell, first, end;
        Vector3 point, center, normal, arm;
        real area, side, temperature;
        bool remote, complete, slip, isothermal;
    };
    struct Entry
    {
        index neighbor;
        Vector3 coefficient;
        real side;
    };
    struct Descriptor
    {
        CFV::Math::CartesianTaylorBasisParameters basis;
        PerfectGas gas;
        real viscosity;
        bool acm, viscous;
    };
    struct Plan
    {
        Runtime::MetadataBuffer<Descriptor> parameters;
        Runtime::MetadataBuffer<Site> sites;
        Runtime::MetadataBuffer<Entry> neighbors;

        void NameAllocations() const
        {
            parameters.SetDiagnosticName("Cauchy/IBM/wallLoads/parameters", DNDS_ALLOCATION_SITE());
            sites.SetDiagnosticName("Cauchy/IBM/wallLoads/sites", DNDS_ALLOCATION_SITE());
            neighbors.SetDiagnosticName("Cauchy/IBM/wallLoads/curvatureNeighbors", DNDS_ALLOCATION_SITE());
        }
    };
    using Read = Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>;
    struct Input
    {
        SpanView<const Descriptor> parameters;
        SpanView<const Site> sites;
        SpanView<const Entry> neighbors;
        Read means, owned, ghost, stations, ghostStations;
        SpanView<const index> stationSlots;
        bool direct, constant, selectBody;
        index body;
    };
    struct Partial
    {
        ImmersedLoads loads{};
        int invalid = 0;
        DNDS_DEVICE_CALLABLE void Add(const Partial &p)
        {
            invalid |= p.invalid;
            const auto &v = p.loads;
            if (!v.sites)
                return;
            loads.minimumPressure = loads.sites ? std::min(loads.minimumPressure, v.minimumPressure) : v.minimumPressure;
            loads.maximumPressure = loads.sites ? std::max(loads.maximumPressure, v.maximumPressure) : v.maximumPressure;
            for (int i = 0; i < 3; ++i)
            {
                loads.pressureForce[i] += v.pressureForce[i];
                loads.viscousForce[i] += v.viscousForce[i];
                loads.moment[i] += v.moment[i];
            }
            loads.maximumSpeed = std::max(loads.maximumSpeed, v.maximumSpeed);
            loads.maximumStationHeight = std::max(loads.maximumStationHeight, v.maximumStationHeight);
            loads.sites += v.sites;
            loads.remoteDonors += v.remoteDonors;
            loads.area += v.area;
            loads.leakage += v.leakage;
            loads.heatIntoWall += v.heatIntoWall;
            loads.pressureGradientDefect += v.pressureGradientDefect;
            loads.unresolvedCurvature += v.unresolvedCurvature;
            loads.stateFallbacks += v.stateFallbacks;
            loads.resolvedSites += v.resolvedSites;
            loads.equilibriumSites += v.equilibriumSites;
            loads.molecularSites += v.molecularSites;
            loads.mixedSites += v.mixedSites;
        }
    };
    /// One physical site contributes once. Donor coefficients include the
    /// ordinary gradient/modal halo. No per-cell Hessian is materialized.
    DNDS_DEVICE_CALLABLE inline Partial Evaluate(const Input &input, index i)
    {
        const auto &q = input.sites[i];
        Partial result;
        if (input.selectBody && q.body != input.body)
            return result;
        const auto &params = input.parameters[0];
        const auto &basis = params.basis;
        const auto &gas = params.gas;
        auto &loads = result.loads;
        // At cold start or after invalidation no spatial field has been
        // published. Integrate the accepted means and count the missing slopes.
        const int dim = basis.basis.dimension, modes = input.constant ? 0 : (input.direct ? dim : basis.basis.size - 1);
        if (input.constant)
            ++loads.stateFallbacks;
        const index count = input.owned.RowCount();
        const auto coefficient = [&](index cell, int c, int m)
        {
            return cell < count ? input.owned(cell, c * modes + m) : input.ghost(cell - count, c * modes + m);
        };
        const auto point = basis.Point<false>(q.point, q.center, .5 * q.side);
        const auto gradient = [&](index cell, int c, const auto &p)
        {
            Vector3 g{};
            for (int d = 0; d < dim; ++d)
                if (input.direct)
                    g[d] = coefficient(cell, c, d);
                else
                    for (int m = 0; m < modes; ++m)
                        g[d] += basis.ReconstructionDerivative<false>(1 + d, m, p) * coefficient(cell, c, m);
            return g;
        };
        const index slot = input.stationSlots.size() ? input.stationSlots[i] : -1;
        const index local = input.stations.RowCount();
        const auto station = [&](int d)
        { return slot < local ? input.stations(slot, d) : input.ghostStations(slot - local, d); };
        const int selected = slot >= 0 ? int(station(4)) : 0;
        if (!selected)
            ++loads.resolvedSites;
        else if (selected == 1)
            ++loads.equilibriumSites;
        else if (selected == 2)
            ++loads.molecularSites;
        else
            ++loads.mixedSites;
        FlowState state{};
        FlowGradient g{};
        for (int c = 0; c < (params.acm ? 4 : 5); ++c)
        {
            state[c] = input.means(q.cell, c);
            for (int m = 0; m < modes; ++m)
            {
                const real shape = input.direct ? q.point[m] - q.center[m] : basis.ReconstructionDerivative<false>(0, m, point);
                state[c] += coefficient(q.cell, c, m) * shape;
            }
            g[c] = gradient(q.cell, c, point);
        }
        real pressure = state[3], mu = params.viscous && !q.slip ? params.viscosity : 0;
        Vector3 velocity{state[0], state[1], state[2]};
        std::array<Vector3, 3> du{g[0], g[1], g[2]};
        if (params.acm)
        {
            Vector3 lap{};
            if (basis.basis.degree == 1 && !input.constant)
            {
                for (index j = q.first; j < q.end; ++j)
                {
                    const auto &term = input.neighbors[j];
                    const auto center = basis.Point<false>(q.center, q.center, .5 * term.side);
                    for (int c = 0; c < 3; ++c)
                    {
                        const auto other = gradient(term.neighbor, c, center);
                        for (int d = 0; d < 3; ++d)
                            lap[c] += term.coefficient[d] * (other[d] - du[c][d]);
                    }
                }
            }
            else if (!input.constant)
            {
                for (int d = dim + 1; d < basis.basis.size; ++d)
                {
                    const auto &a = basis.basis.orders[d];
                    if (a[0] + a[1] + a[2] != 2 || (a[0] != 2 && a[1] != 2 && a[2] != 2))
                        continue;
                    for (int m = 0; m < modes; ++m)
                        for (int c = 0; c < 3; ++c)
                            lap[c] += basis.ReconstructionDerivative<false>(d, m, point) * coefficient(q.cell, c, m);
                }
            }
            if (q.complete && !input.constant)
            {
                real error = 0;
                for (int d = 0; d < 3; ++d)
                    error += q.normal[d] * (g[3][d] - mu * lap[d]);
                loads.pressureGradientDefect = q.area * std::abs(error);
            }
            else
                ++loads.unresolvedCurvature;
        }
        else
        {
            if (!(state[0] > 0 && gas.Pressure(state) > 0))
            {
                ++loads.stateFallbacks;
                for (int c = 0; c < 5; ++c)
                    state[c] = input.means(q.cell, c);
            }
            if (!(state[0] > 0 && gas.Pressure(state) > 0))
            {
                result.invalid = 1;
                return result;
            }
            const auto primitive = gas.Primitive(state);
            const auto slopes = gas.PrimitiveGradient(state, g);
            velocity = primitive.velocity;
            pressure = primitive.pressure;
            const real temperature = q.isothermal ? q.temperature : primitive.temperature;
            mu = params.viscous && !q.slip ? gas.MolecularViscosity(pressure / (temperature * gas.gasConstant), temperature) : 0;
            for (int c = 0; c < 3; ++c)
                du[c] = slopes[c + 1];
            if (q.isothermal && !selected)
                for (int d = 0; d < 3; ++d)
                    loads.heatIntoWall += q.area * mu * gas.gamma * gas.gasConstant / ((gas.gamma - 1) * gas.prandtl) * q.normal[d] * slopes[4][d];
        }
        real trace = 0, speed2 = 0, normalSpeed = 0, normalForce = 0;
        for (int d = 0; d < 3; ++d)
            trace += du[d][d];
        for (int d = 0; d < 3; ++d)
        {
            loads.pressureForce[d] = -q.area * pressure * q.normal[d];
            for (int j = 0; j < 3; ++j)
                loads.viscousForce[d] += q.area * mu * (du[d][j] + du[j][d] - (!params.acm && d == j ? 2. / 3. * trace : 0)) * q.normal[j];
            normalForce += q.normal[d] * loads.viscousForce[d];
            speed2 += velocity[d] * velocity[d];
            normalSpeed += velocity[d] * q.normal[d];
        }
        if (selected)
        {
            for (int d = 0; d < 3; ++d)
                loads.viscousForce[d] = q.normal[d] * normalForce + q.area * station(d);
            loads.heatIntoWall += q.area * station(3);
            loads.maximumStationHeight = station(5);
        }
        for (int d = 0; d < 3; ++d)
        {
            const int j = (d + 1) % 3, k = (d + 2) % 3;
            const auto force = [&](int r)
            { return loads.pressureForce[r] + loads.viscousForce[r]; };
            loads.moment[d] = q.arm[j] * force(k) - q.arm[k] * force(j);
            if (!std::isfinite(force(d)) || !std::isfinite(loads.moment[d]))
                result.invalid = 1;
        }
        loads.area = q.area;
        loads.maximumSpeed = std::sqrt(speed2);
        loads.leakage = q.area * std::abs(normalSpeed);
        loads.minimumPressure = loads.maximumPressure = pressure;
        loads.sites = 1;
        loads.remoteDonors = q.remote;
        if (!std::isfinite(speed2) || !std::isfinite(loads.heatIntoWall) || !std::isfinite(loads.pressureGradientDefect))
            result.invalid = 1;
        return result;
    }
    Partial EvaluateDevice(Runtime::ExecutionContext, const Input &, OptionalRef<std::vector<Partial>> rows = {});
}
