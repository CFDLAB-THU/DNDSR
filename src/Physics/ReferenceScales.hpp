#pragma once

#include "DNDS/Core/Types.hpp"
#include "DNDS/Core/Errors.hpp"
#include <cmath>
#include <string>

namespace DNDS::Physics
{
    /// SI reference values. Solvers store nondimensional conservative fields;
    /// backends receive SI unless an API explicitly documents code-scaled data.
    /// Validate at setup; the arithmetic accessors add no hot-loop checks.
    struct ReferenceScales
    {
        real rho0 = 1, U0 = 1, L0 = 1, T0 = 1;
        void Validate(const std::string &prefix = DefaultLabel()) const
        {
            DNDS_check_throw_info(std::isfinite(rho0) && rho0 > 0, prefix + ".rho0 must be finite and > 0");
            DNDS_check_throw_info(std::isfinite(U0) && U0 > 0, prefix + ".U0 must be finite and > 0");
            DNDS_check_throw_info(std::isfinite(L0) && L0 > 0, prefix + ".L0 must be finite and > 0");
            DNDS_check_throw_info(std::isfinite(T0) && T0 > 0, prefix + ".T0 must be finite and > 0");
        }
        real Pressure() const { return rho0 * U0 * U0; }
        real Time() const { return L0 / U0; }
        real SpecificEnergy() const { return U0 * U0; }
        real HeatCapacity() const { return U0 * U0 / T0; }
        real Viscosity() const { return rho0 * U0 * L0; }
        real Conductivity() const { return rho0 * U0 * U0 * U0 * L0 / T0; }
        real Diffusivity() const { return U0 * L0; }
        real SourceRate() const { return rho0 * U0 / L0; }
        real Momentum() const { return rho0 * U0; }
        real EnergyFlux() const { return rho0 * U0 * U0 * U0; }

    private:
        static const std::string &DefaultLabel()
        {
            static const std::string label = "ReferenceScales";
            return label;
        }
    };
}
