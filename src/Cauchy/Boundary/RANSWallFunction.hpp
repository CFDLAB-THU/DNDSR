#pragma once

#include "Cauchy/Boundary/BoundaryKind.hpp"
#include "DNDS/Core/Defines.hpp"
#include <cmath>

namespace DNDS::Cauchy
{
    /// Primitive first-cell targets, tangential stress magnitude, and outward heat flux.
    struct RANSWallResult
    {
        real uTau = 0, shear = 0, heat = 0, nuTilde = 0, k = 0, omega = 0;
        bool valid = false;
    };

    /// Recovery temperature at an adiabatic Nichols wall. Use this temperature
    /// and the first-cell pressure to evaluate the molecular wall viscosity.
    DNDS_DEVICE_CALLABLE inline real RANSWallTemperature(WallFunctionKind law, real temperature, real wallTemperature,
                                                         real cp, real prandtl, real speed, bool isothermal)
    {
        return isothermal ? wallTemperature : law == WallFunctionKind::NicholsNelson ? temperature + std::cbrt(prandtl) * speed * speed / (2 * cp)
                                                                                     : temperature;
    }

    namespace WallLaw
    {
        /// Allmaras, Johnson & Spalart (2012), eq. 33. Below y+=0.001
        /// the first nonlinear term in the velocity is below roundoff.
        DNDS_DEVICE_CALLABLE inline real Allmaras(real y)
        {
            if (y < .001)
                return y;
            constexpr real a1 = 8.148221580024245, b1 = 7.4600876082527945;
            constexpr real a2 = -6.9287093849022945, b2 = 7.468145790401841;
            return 2.5496773539754747 * std::log1p(y * (y + 2 * a1) / (a1 * a1 + b1 * b1)) -
                   1.3301651588535228 * std::log1p(y * (y + 2 * a2) / (a2 * a2 + b2 * b2)) +
                   3.599459109332379 * std::atan2(y * b1, a1 * (y + a1) + b1 * b1) +
                   3.6397531868684494 * std::atan2(y * b2, a2 * (y + a2) + b2 * b2);
        }

        /// Spalding N=3 inverse profile at a given velocity, with an optional
        /// White-Christoph transformation of the exponential term alone.
        DNDS_DEVICE_CALLABLE inline real SpaldingY(real u, real kappa, real intercept, real transform)
        {
            const real z = kappa * u;
            return u + std::exp(-kappa * intercept) *
                           (std::expm1(z * transform) - z * (1 + z * (.5 + z / 6)));
        }

        /// Knopp (2006), eqs. 15–18. Use the log limit when both blend
        /// factors round to one. Newton inverts the monotone Spalding curve.
        DNDS_DEVICE_CALLABLE inline real Knopp(real y)
        {
            if (y < 1e-5)
                return y;
            constexpr real kap = .41, B = 5.2;
            const real logLaw = std::log(y) / kap + 5.1;
            if (y > 240)
                return logLaw;
            const real reichardt = std::log1p(.4 * y) / kap +
                                   7.8 * (-std::expm1(-y / 11) - y / 11 * std::exp(-y / 3));
            const real a = y / 27, blend = std::tanh(a * a * a * a);
            const real modified = reichardt + blend * (logLaw - reichardt);
            real u = std::min(y, std::log1p(y * std::exp(kap * B)) / kap + 2);
            for (int i = 0; i < 16; ++i)
            {
                const real z = kap * u;
                const real du = (SpaldingY(u, kap, B, 1) - y) /
                                (1 + kap * std::exp(-kap * B) * (std::expm1(z) - z * (1 + .5 * z)));
                u -= du;
                if (std::abs(du) <= 1e-12 * u)
                    break;
            }
            return u + std::tanh((y / 50) * (y / 50)) * (modified - u);
        }

        /// Solve f(x)=target from the zero endpoint. Secant steps stay
        /// inside an expanding bracket; bisection covers flat derivatives.
        template <class Function>
        DNDS_DEVICE_CALLABLE inline real PositiveRoot(real target, real guess, Function f)
        {
            if (target == 0)
                return 0;
            real lo = 0, hi = guess;
            for (int i = 0; f(hi) < target && i < 100; ++i)
                hi *= 2;
            real previous = 0, fPrevious = -target, x = hi;
            for (int i = 0; i < 80; ++i)
            {
                const real fx = f(x) - target;
                if (std::abs(fx) <= 1e-11 * target)
                    return x;
                if (fx < 0)
                    lo = x;
                else
                    hi = x;
                const real secant = x - fx * (x - previous) / (fx - fPrevious);
                previous = x;
                fPrevious = fx;
                x = (secant > lo && secant < hi) ? secant : .5 * (lo + hi);
            }
            return -1;
        }

        DNDS_DEVICE_CALLABLE inline real ThermalKader(real y, real pr)
        {
            const real py = pr * y;
            if (py < 1e-5)
                return py;
            const real gamma = .01 * (py * py) * (py * py) / (1 + 5 * pr * pr * py);
            const real beta0 = 3.85 * std::cbrt(pr) - 1.3;
            return py * std::exp(-gamma) +
                   (2.12 * std::log(y) + beta0 * beta0 + 2.12 * std::log(pr)) * std::exp(-1 / gamma);
        }
    }

    /// Match the tangential speed relative to the wall at normal height h.
    /// rho and temperature are cell values, nuWall and nuSample are kinematic
    /// viscosities at the wall and sample. ACM uses unit density and T.
    DNDS_DEVICE_CALLABLE inline RANSWallResult EvaluateRANSWallFunction(
        WallFunctionKind law, bool sst, real speed, real h, real rho, real nuWall, real nuSample,
        real temperature, real wallTemperature, real cp, real prandtl, bool isothermal, bool turbulenceTargets = true)
    {
        RANSWallResult out;
        if (law == WallFunctionKind::Resolved || !(speed >= 0 && h > 0 && rho > 0 && nuWall > 0 &&
                                                   nuSample > 0 && temperature > 0 && cp > 0 && prandtl > 0))
            return out;
        const real tw = RANSWallTemperature(law, temperature, wallTemperature, cp, prandtl, speed, isothermal);
        if (!(tw > 0))
            return out;
        const real tempRatio = temperature / tw, rhoWall = rho * tempRatio;
        const real re = speed * h / nuWall;
        if (!std::isfinite(re) || !std::isfinite(tw))
            return out;
        const real omegaVisc = 6 * nuWall / (.075 * h * h);
        if (re == 0)
        {
            out.omega = sst && turbulenceTargets ? omegaVisc : 0;
            out.heat = isothermal ? rhoWall * nuWall * cp / prandtl * (temperature - tw) / h : 0;
        }
        else if (law == WallFunctionKind::NicholsNelson)
        {
            // Crocco-Busemann gives T/Tw=1+b*x-a*x*x along x=U/U1.
            // A half-angle identity evaluates integral_0^1 sqrt(Tw/T) dx,
            // including zero Mach and finite wall/sample temperature jumps.
            const real recovery = std::cbrt(prandtl) * speed * speed / (2 * cp);
            const real a = std::sqrt(recovery / tw), denom = 1 + std::sqrt(tempRatio);
            const real transform = a > 1e-8 ? 2 * std::atan(a / denom) / a : 2 / denom;
            const real guess = std::min(std::sqrt(re), (std::log1p(re) / .4 + 5.5) / transform);
            const real u = WallLaw::PositiveRoot(re, guess, [=](real s)
                                                 { return s * WallLaw::SpaldingY(s, .4, 5.5, transform); });
            if (!(u > 0))
                return out;
            out.uTau = speed / u;
            if (turbulenceTargets)
            {
                const real z = .4 * u, muRatio = rho * nuSample / (rhoWall * nuWall);
                // Differentiate the White curve at fixed Gamma,beta (eq. 10.7).
                const real muTByWall = std::max(real(0), 1 - muRatio + .4 * std::exp(-2.2) * (std::exp(z * transform) / std::sqrt(tempRatio) - 1 - z * (1 + .5 * z)));
                if (sst)
                {
                    out.omega = std::hypot(omegaVisc, out.uTau / (.3 * .4 * h));
                    out.k = out.omega * muTByWall * nuWall * tempRatio;
                }
                else
                {
                    const real ratio = muTByWall / muRatio;
                    const real chi = WallLaw::PositiveRoot(ratio, std::max(ratio, std::sqrt(std::sqrt(ratio * (7.1 * 7.1 * 7.1)))),
                                                           [](real c)
                                                           { const real v = c / 7.1; return c / (1 + 1 / (v * v * v)); });
                    if (chi < 0)
                        return out;
                    out.nuTilde = nuSample * chi;
                }
            }
            if (isothermal)
                out.heat = rhoWall * cp / prandtl * (out.uTau / u) * (temperature - tw + recovery);
        }
        else
        {
            const real y = WallLaw::PositiveRoot(re, std::max(std::sqrt(re), re / (5 + std::log1p(re) / .41)),
                                                 [=](real s)
                                                 { return s * (sst ? WallLaw::Knopp(s) : WallLaw::Allmaras(s)); });
            if (!(y > 0))
                return out;
            out.uTau = y * nuWall / h;
            if (sst && turbulenceTargets)
            {
                const real omegaLog = out.uTau / (.3 * .41 * h);
                const real ratio = std::min(omegaVisc, omegaLog) / std::max(omegaVisc, omegaLog);
                const real lower = std::max(omegaVisc, omegaLog) * std::pow(1 + std::pow(ratio, 1.2), 1 / 1.2);
                const real b = y / 10, phi = std::tanh(b * b * b * b);
                out.omega = lower + phi * (omegaVisc + omegaLog - lower);
            }
            else if (turbulenceTargets)
                out.nuTilde = .41 * h * out.uTau;
            if (isothermal)
                out.heat = rhoWall * cp * out.uTau * (temperature - tw) / WallLaw::ThermalKader(y, prandtl);
        }
        out.shear = rhoWall * out.uTau * out.uTau;
        out.valid = std::isfinite(out.shear) && std::isfinite(out.heat) && std::isfinite(out.nuTilde) &&
                    std::isfinite(out.k) && std::isfinite(out.omega);
        return out;
    }
}
