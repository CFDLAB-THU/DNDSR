#pragma once

#include "Cauchy/Boundary/RANSWallFunction.hpp"
#include "Cauchy/Physics/FlowState.hpp"

namespace DNDS::Cauchy
{
    struct RANSWallThermodynamics
    {
        real temperature = 0, wallTemperature = 0, wallDensity = 0;
        real nuSample = 0, nuWall = 0, cp = 0;
        bool valid = false;
    };

    template <class Gas>
    DNDS_DEVICE_CALLABLE inline RANSWallThermodynamics PrepareRANSWallThermodynamics(
        WallFunctionKind law, const Gas &gas, const FlowState &owner,
        real prescribedWallTemperature, real speed, bool isothermal) noexcept
    {
        RANSWallThermodynamics result;
        const auto primitive = gas.Primitive(owner);
        result.temperature = primitive.temperature;
        result.cp = gas.gamma * gas.gasConstant / (gas.gamma - 1);
        result.wallTemperature = RANSWallTemperature(law, result.temperature,
                                                     prescribedWallTemperature, result.cp, gas.prandtl, speed, isothermal);
        if (!(std::isfinite(owner[0]) && owner[0] > 0 && std::isfinite(result.temperature) && result.temperature > 0 &&
              std::isfinite(result.wallTemperature) && result.wallTemperature > 0 &&
              std::isfinite(result.cp) && result.cp > 0))
            return result;
        result.wallDensity = owner[0] * result.temperature / result.wallTemperature;
        result.nuSample = gas.MolecularViscosity(owner[0], result.temperature) / owner[0];
        result.nuWall = gas.MolecularViscosity(result.wallDensity, result.wallTemperature) / result.wallDensity;
        result.valid = std::isfinite(result.wallDensity) && result.wallDensity > 0 &&
                       std::isfinite(result.nuSample) && result.nuSample > 0 &&
                       std::isfinite(result.nuWall) && result.nuWall > 0;
        return result;
    }

    template <class Gas>
    DNDS_DEVICE_CALLABLE inline RANSWallResult EvaluateCompressibleRANSWallFunction(
        WallFunctionKind law, bool sst, real speed, real height, const Gas &gas,
        const FlowState &owner, real prescribedWallTemperature, bool isothermal,
        bool turbulenceTargets = false) noexcept
    {
        const auto thermo = PrepareRANSWallThermodynamics(law, gas, owner,
                                                          prescribedWallTemperature, speed, isothermal);
        if (!thermo.valid)
            return {};
        return EvaluateRANSWallFunction(law, sst, speed, height, owner[0],
                                        thermo.nuWall, thermo.nuSample, thermo.temperature, thermo.wallTemperature,
                                        thermo.cp, gas.prandtl, isothermal, turbulenceTargets);
    }

    struct RANSWallFaceKinematics
    {
        Vector3 tangent{};
        real speed = 0;
    };

    /// Mean tangential velocity relative to the wall, expressed in the face frame.
    DNDS_DEVICE_CALLABLE inline RANSWallFaceKinematics PrepareRANSWallFaceKinematics(
        const Vector3 &ownerVelocity, const Vector3 &wallVelocity, const Vector3 &normal) noexcept
    {
        Vector3 relative{};
        real normalSpeed = 0;
        for (int d = 0; d < 3; ++d)
        {
            relative[d] = ownerVelocity[d] - wallVelocity[d];
            normalSpeed += relative[d] * normal[d];
        }
        real speedSquared = 0;
        for (int d = 0; d < 3; ++d)
        {
            relative[d] -= normalSpeed * normal[d];
            speedSquared += relative[d] * relative[d];
        }
        RANSWallFaceKinematics result;
        result.speed = std::sqrt(speedSquared);
        if (result.speed > 0)
            for (int d = 0; d < 3; ++d)
                result.tangent[d] = relative[d] / result.speed;
        return result;
    }

    /// Replace the resolved tangential traction and conductive heat flux in an
    /// already assembled compressible face flux. The input `traction` and
    /// `viscousEnergy` are the positive viscous normal fluxes that the caller
    /// subtracted from convection. Current configuration validation limits this
    /// adapter to species-free compressible equations. `heat` and `wall work` are
    /// outward, into-wall energy fluxes.
    template <class Flux, class WallFlux>
    DNDS_DEVICE_CALLABLE inline void ApplyRANSWallFunctionFlux(
        Flux &flux, index flowFirst, const Vector3 &normal,
        const Vector3 &wallVelocity, const RANSWallFaceKinematics &kinematics,
        const Vector3 &resolvedTraction, real resolvedViscousEnergy,
        const WallFlux &wallFlux) noexcept
    {
        real normalTraction = 0, wallNormalVelocity = 0, wallWork = 0;
        for (int d = 0; d < 3; ++d)
        {
            normalTraction += resolvedTraction[d] * normal[d];
            wallNormalVelocity += wallVelocity[d] * normal[d];
            wallWork += wallFlux.shear * wallVelocity[d] * kinematics.tangent[d];
        }
        for (int d = 0; d < 3; ++d)
        {
            // flux currently contains -tau.n; restore its resolved tangential
            // part, then add the wall-law resisting traction.
            flux[flowFirst + 1 + d] += resolvedTraction[d] - normalTraction * normal[d] +
                                       wallFlux.shear * kinematics.tangent[d];
        }
        // Undo the complete resolved viscous energy flux, then install the
        // wall-law heat and wall work while preserving normal stress work.
        flux[flowFirst + 4] += resolvedViscousEnergy + wallFlux.heat + wallWork -
                               normalTraction * wallNormalVelocity;
    }

    template <class Flux, class WallFlux>
    DNDS_DEVICE_CALLABLE inline void ApplyRANSWallFunctionTraction(
        Flux &flux, index flowFirst, const Vector3 &normal,
        const Vector3 &resolvedTraction, const RANSWallFaceKinematics &kinematics,
        const WallFlux &wallFlux) noexcept
    {
        real normalTraction = 0;
        for (int d = 0; d < 3; ++d)
            normalTraction += resolvedTraction[d] * normal[d];
        for (int d = 0; d < 3; ++d)
            flux[flowFirst + d] += resolvedTraction[d] - normalTraction * normal[d] +
                                   wallFlux.shear * kinematics.tangent[d];
    }
}
