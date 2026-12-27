#pragma once

#include "ImmersedRows.hpp"
#include "DNDS/Core/RowRanges.hpp"

namespace DNDS::CFV::Detail
{
    // At fixed mean, the direct fit uses (p,u,p/rho). The last coordinate
    // is ideal-gas temperature times R. ACM uses velocity and free pressure.
    struct WallLinearization
    {
        real rho = 1, u[3]{}, rt = 0, gm1 = 0, speed2 = 0;

        template <class Field>
        DNDS_DEVICE_CALLABLE WallLinearization(const ImmersedRow &row, const Field &mean)
        {
            const bool gas = row.gamma > 0;
            if (gas)
            {
                gm1 = row.gamma - 1;
                rho = mean(row.cell, 0);
            }
            for (int a = 0; a < 3; ++a)
            {
                u[a] = mean(row.cell, a + int(gas)) / rho;
                speed2 += u[a] * u[a];
            }
            if (gas)
                rt = gm1 * (mean(row.cell, 4) / rho - .5 * speed2);
        }

        DNDS_DEVICE_CALLABLE void Primitive(real *delta) const
        {
            const real density = delta[0];
            real pressure = delta[4] + .5 * speed2 * density;
            for (int a = 0; a < 3; ++a)
            {
                pressure -= u[a] * delta[1 + a];
                delta[1 + a] = (delta[1 + a] - u[a] * density) / rho;
            }
            delta[0] = gm1 * pressure;
            delta[4] = (delta[0] - rt * density) / rho;
        }

        DNDS_DEVICE_CALLABLE void Conservative(real *slope) const
        {
            const real density = (slope[0] - rho * slope[4]) / rt;
            real energy = slope[0] / gm1 + .5 * speed2 * density;
            for (int a = 0; a < 3; ++a)
            {
                energy += rho * u[a] * slope[1 + a];
                slope[1 + a] = rho * slope[1 + a] + u[a] * density;
            }
            slope[0] = density;
            slope[4] = energy;
        }
    };

    template <int dim, class Plan, class Field, class Boundary, class Output>
    DNDS_DEVICE_CALLABLE void ImmersedGradient(const Plan &plan, index entry, Field mean, Boundary boundary, Output output)
    {
        const auto &row = plan.immersed.rows(entry, 0);
        const real *weights = plan.immersed.maps.Row(entry);
        const auto faces = plan.activeFaces.CellFaces(row.cell);
        const bool gas = row.gamma > 0, slip = row.law == ImmersedLaw::Slip;
        const int flowCount = gas ? 5 : 4, first = int(gas);
        const int count = int(mean.owned.Width());
        DNDS_HD_assert(count >= flowCount && count <= 7);
        const WallLinearization map(row, mean);
        real slopes[dim][7]{};
        for (int i = 0; i < row.count; ++i)
        {
            real delta[7]{};
            if (row.OnWall(i))
            {
                for (int a = 0; a < 3; ++a)
                    delta[first + a] = -map.u[a];
                if (row.law == ImmersedLaw::Isothermal)
                    delta[4] = row.rt - map.rt;
                if (!slip && count > flowCount)
                {
                    const auto b = plan.BoundaryRow(faces[i]);
                    DNDS_HD_assert(b >= 0);
                    for (int c = flowCount; c < count; ++c)
                        delta[c] = boundary(b, c) - mean(row.cell, c);
                }
            }
            else
            {
                const auto &link = faces[i];
                const auto other = link.neighbor;
                const auto b = other == UnInitIndex ? plan.BoundaryRow(link) : index(UnInitIndex);
                if (other == UnInitIndex && b < 0)
                    continue;
                for (int c = 0; c < count; ++c)
                    delta[c] = (other == UnInitIndex ? boundary(b, c) : mean(other, c)) - mean(row.cell, c);
                if (gas)
                    map.Primitive(delta);
            }
            for (int axis = 0; axis < dim; ++axis)
                for (int c = 0; c < count; ++c)
                {
                    const bool velocity = c >= first && c < first + 3;
                    if (velocity && slip)
                    {
                        for (int a = 0; a < 3; ++a)
                            slopes[axis][c] += weights[row.constrained + (c - first) * dim + axis + 3 * dim * (a * row.count + i)] * delta[first + a];
                    }
                    else
                    {
                        const bool prescribed = velocity || (gas && c == 4 && row.law == ImmersedLaw::Isothermal) ||
                                                (c >= flowCount && !slip);
                        slopes[axis][c] += weights[(prescribed ? row.constrained : 0) + axis + dim * i] * delta[c];
                    }
                }
        }
        for (int axis = 0; axis < dim; ++axis)
        {
            if (gas)
                map.Conservative(slopes[axis]);
            for (int c = 0; c < count; ++c)
                output(row.cell, c * dim + axis) = slopes[axis][c];
        }
    }

    DNDS_HD_INLINE real IdealWallPressure(const real *u, real gamma)
    {
        if (!(u[0] > 0))
            return -1;
        return (gamma - 1) * (u[4] - .5 * (u[1] * u[1] + u[2] * u[2] + u[3] * u[3]) / u[0]);
    }

    /// Fixed-order constrained candidate. All components use the same input
    /// iterate for physical pressure. Only components with a wall term are
    /// constrained. The caller blends and publishes inside the ordinary sweep.
    template <int Lanes = 1, class Field>
    DNDS_DEVICE_CALLABLE bool ImmersedCandidate(const ImmersedRow &row, const real *map, int n,
                                                const Field &mean, const Field &coefficients,
                                                int count, const real (&rhs)[7][19], real (&z)[7][19], int lane = 0)
    {
        const bool gas = row.gamma > 0, slip = row.law == ImmersedLaw::Slip;
        const int flowCount = gas ? 5 : 4, first = int(gas);
        for (int c = 0; c < count; ++c)
        {
            const bool momentum = c >= first && c < first + 3;
            const bool constraint = momentum || (gas && c < flowCount && row.law == ImmersedLaw::Isothermal) ||
                                    (c >= flowCount && !slip);
            const int width = momentum && slip ? 3 : 1;
            const int base = width == 3 ? first : c;
            const real *inverse = map + (constraint ? row.constrained : 0);
            for (int i = lane; i < n; i += Lanes)
            {
                const int a = (c - base) * n + i;
                real sum = 0;
                for (int b = 0; b < width; ++b)
                {
                    for (int j = 0; j < n; ++j)
                        sum += inverse[a + width * n * (b * n + j)] * rhs[base + b][j];
                    if (momentum || (c >= flowCount && !slip))
                        sum -= map[row.coupling + a + width * n * b] * mean(row.cell, base + b);
                }
                z[c][i] = sum;
            }
        }
        for (int q = 0; row.law == ImmersedLaw::Isothermal && q < row.count; ++q)
        {
            const auto *basis = map + row.sites + q * 2 * n;
            real u[5];
            for (int c = 0; c < 5; ++c)
            {
                u[c] = mean(row.cell, c);
                for (int i = 0; i < n; ++i)
                    u[c] += basis[i] * coefficients(row.cell, c * n + i);
            }
            real pressure = IdealWallPressure(u, row.gamma);
            if (!(pressure > 0) || !std::isfinite(pressure))
            {
                for (int c = 0; c < 5; ++c)
                    u[c] = mean(row.cell, c);
                pressure = IdealWallPressure(u, row.gamma);
                if (!(pressure > 0) || !std::isfinite(pressure))
                    return false;
            }
            for (int i = lane; i < n; i += Lanes)
            {
                z[0][i] += basis[n + i] * (pressure / row.rt - mean(row.cell, 0));
                z[4][i] += basis[n + i] * (pressure / (row.gamma - 1) - mean(row.cell, 4));
            }
        }
        return true;
    }

    // A separate device call makes the caller materialize the numerical
    // topology and sweep operands in thread-local memory for their addresses.
    // Inline the immersed branch so the compiler can use the underlying views.
    // Only affected rows read the shared raw couplings. A precontracted
    // inverse of A0 would lose information when a penalty restores rank.
    // The target-only shortcut runs before entering this function.
    struct ImmersedSweepWork
    {
        real rhs[7][19], z[7][19];
    };

    template <bool Ordered, bool Limited, int Lanes, class Kernel, class Topology>
    DNDS_HD_INLINE bool ImmersedSweepTeam(
        const Kernel &k, const Topology &topology, index entry, WorkerRowRanges worker, real scale, real penalty,
        int lane, ImmersedSweepWork &work)
    {
        static_assert(Lanes == 1 || Lanes == 32);
        const auto &row = k.immersed.rows(entry, 0);
        const auto cell = row.cell;
        const auto stencil = k.bank.Select(topology, cell);
        const int n = k.bank.modes;
        const int flowCount = row.gamma > 0 ? 5 : 4;
        if (k.components < flowCount || k.components > 7)
            return false;
        auto &rhs = work.rhs;
        auto &z = work.z;
        for (int c = 0; c < k.components; ++c)
            for (int i = lane; i < n; i += Lanes)
                rhs[c][i] = 0;
        const auto faces = topology.ActiveIncidences(cell);
        for (int slot = 0; slot < int(faces.size()); ++slot)
        {
            if (row.OnWall(slot))
                continue;
            const auto face = faces[slot].face;
            const auto neighbor = faces[slot].neighbor;
            if (neighbor == cell)
                continue;
            const auto ordinal = k.Ordinal(stencil, topology, cell, faces[slot]);
            if (neighbor != UnInitIndex)
            {
                const auto measure = k.bank.FaceMeasure(stencil, ordinal);
                bool completed = false;
                if constexpr (Ordered)
                    completed = worker.Contains(neighbor) && k.Position(neighbor) < k.Position(cell);
                for (int i = lane; i < n; i += Lanes)
                {
                    const auto mean = k.bank.Mean(stencil, ordinal, i, measure);
                    for (int c = 0; c < k.components; ++c)
                        rhs[c][i] += mean * (k.mean(neighbor, c) - k.mean(cell, c));
                    for (int j = 0; j < n; ++j)
                    {
                        const auto value = k.bank.Coupling(stencil, ordinal, i, j, measure);
                        for (int c = 0; c < k.components; ++c)
                            rhs[c][i] += value * (completed ? k.output(neighbor, c * n + j) : k.coefficients(neighbor, c * n + j));
                    }
                }
            }
            else
            {
                index lo = 0, hi = k.boundaryFaces.RowCount();
                while (lo < hi)
                {
                    const auto mid = lo + (hi - lo) / 2;
                    if (k.boundaryFaces(mid, 0) < face)
                        lo = mid + 1;
                    else
                        hi = mid;
                }
                if (lo == k.boundaryFaces.RowCount() || k.boundaryFaces(lo, 0) != face)
                    return false;
                for (int q = 0; q < k.bank.rule.RowCount(); ++q)
                    for (int i = lane; i < n; i += Lanes)
                    {
                        const auto value = k.bank.Injection(stencil, ordinal, q, i);
                        for (int c = 0; c < k.components; ++c)
                            rhs[c][i] += value * (k.boundary(lo * k.bank.rule.RowCount() + q, c) - k.mean(cell, c));
                    }
            }
        }
#ifdef __CUDA_ARCH__
        if constexpr (Lanes > 1)
            __syncwarp();
#endif
        if (!ImmersedCandidate<Lanes>(row, k.immersed.maps.Row(entry), n, k.mean, k.coefficients, k.components, rhs, z, lane))
            return false;
        if (k.components > flowCount && row.law != ImmersedLaw::Slip)
        {
            int site = 0;
            const real *map = k.immersed.maps.Row(entry);
            for (int slot = 0; slot < int(faces.size()); ++slot)
            {
                if (!row.OnWall(slot))
                    continue;
                const auto face = faces[slot].face;
                index lo = 0, hi = k.boundaryFaces.RowCount();
                while (lo < hi)
                {
                    const auto mid = lo + (hi - lo) / 2;
                    if (k.boundaryFaces(mid, 0) < face)
                        lo = mid + 1;
                    else
                        hi = mid;
                }
                if (lo == k.boundaryFaces.RowCount() || k.boundaryFaces(lo, 0) != face)
                    return false;
                for (int q = 0; q < k.bank.rule.RowCount(); ++q, ++site)
                {
                    if (site >= row.count)
                        return false;
                    const real *gain = map + row.sites + site * 2 * n + n;
                    for (int c = flowCount; c < k.components; ++c)
                        for (int i = lane; i < n; i += Lanes)
                            z[c][i] += gain[i] * k.boundary(lo * k.bank.rule.RowCount() + q, c);
                }
            }
            if (site != row.count)
                return false;
        }
        for (int c = 0; c < k.components; ++c)
            for (int i = lane; i < n; i += Lanes)
            {
                const int j = n * c + i;
                real value = scale * z[c][i] + (1 - k.relaxation) * k.coefficients(cell, j);
                if constexpr (Limited)
                    if (penalty > 0)
                        value += k.relaxation * penalty * k.target(cell, j);
                if (!std::isfinite(value))
                    return false;
                k.output(cell, j) = value;
            }
        return true;
    }

    template <bool Ordered, bool Limited, class Kernel, class Topology>
    DNDS_HD_INLINE bool ImmersedSweep(
        const Kernel &k, const Topology &topology, index entry, WorkerRowRanges worker, real scale, real penalty)
    {
        ImmersedSweepWork work;
        return ImmersedSweepTeam<Ordered, Limited, 1>(k, topology, entry, worker, scale, penalty, 0, work);
    }
}
