#pragma once

#include "Cauchy/Boundary/RANSWallFunction.hpp"
#include "Cauchy/Discretization/RANSWallFunctionFlux.hpp"
#include "Cauchy/Physics/PerfectGas.hpp"
#include "Cauchy/Motion/RigidFrameParameters.hpp"
#include <array>
#include <limits>

namespace DNDS::Cauchy::FiniteVolumeDetail
{
    /// Complete point inputs for a selected cell/face pair.
    struct RANSWallProjectionRow
    {
        index cell = -1;
        real distance = 0, wallTemperature = 1;
        WallFunctionKind law = WallFunctionKind::Resolved;
        std::array<real, 3> velocity{}, point{}, normal{};
        bool isothermal = false, wallMovesWithMesh = true;
    };
    static_assert(std::is_trivially_copyable_v<RANSWallProjectionRow>);

    struct RANSWallProjectionParameters
    {
        PerfectGas gas{};
        RigidFrameParameters frame{};
        real acmKinematicViscosity = 0, viscosityReference = 1;
        index flowFirst = 0, ransFirst = 0;
        bool acm = false, sst = false, legacyOmega = false;
        uint8_t columns = 3; ///< Bit 0 is SA or k, bit 1 is omega.
    };

    DNDS_DEVICE_CALLABLE inline uint8_t WallProjectionColumns(WallFunctionKind law, bool sst, bool legacyOmega)
    {
        if (law == WallFunctionKind::NicholsNelson)
            return sst ? 3 : 1;
        return sst && (law == WallFunctionKind::AllmarasKnopp || legacyOmega) ? 2 : 0;
    }

    template <class FlowRows, class RANSRows>
    DNDS_DEVICE_CALLABLE inline void ProjectRANSWallTarget(const RANSWallProjectionRow &wall,
                                                           const RANSWallProjectionParameters &parameters,
                                                           const FlowRows &flow, RANSRows &&rans)
    {
        const auto columns = parameters.columns & WallProjectionColumns(wall.law, parameters.sst, parameters.legacyOmega);
        if (!columns)
            return;
        const index cell = wall.cell;
        const real rho = parameters.acm ? real(1) : flow(cell, parameters.flowFirst);
        const auto invalidate = [&]()
        {
            const real invalid = std::numeric_limits<real>::quiet_NaN();
            if (columns & 1)
                rans(cell, parameters.ransFirst) = invalid;
            if (columns & 2)
                rans(cell, parameters.ransFirst + 1) = invalid;
        };
        if (!(std::isfinite(rho) && rho > 0))
            return invalidate();
        Vector3 velocity{};
        real temperature = 1, cp = 1, prandtl = 1;
        if (parameters.acm)
        {
            for (int d = 0; d < 3; ++d)
                velocity[d] = flow(cell, parameters.flowFirst + d);
        }
        else
        {
            FlowState mean{};
            for (int j = 0; j < 5; ++j)
                mean[j] = flow(cell, parameters.flowFirst + j);
            const auto primitive = parameters.gas.Primitive(mean);
            temperature = primitive.temperature;
            cp = parameters.gas.gamma * parameters.gas.gasConstant / (parameters.gas.gamma - 1);
            prandtl = parameters.gas.prandtl;
            for (int d = 0; d < 3; ++d)
                velocity[d] = primitive.velocity[d];
        }
        Vector3 wallVelocity{};
        const Vector3 prescribed{wall.velocity[0], wall.velocity[1], wall.velocity[2]};
        if (!parameters.frame.moving)
            wallVelocity = prescribed;
        else if (wall.wallMovesWithMesh)
        {
            wallVelocity = parameters.frame.GridVelocity({wall.point[0], wall.point[1], wall.point[2]});
            for (int d = 0; d < 3; ++d)
                wallVelocity[d] += prescribed[d];
        }
        else
            wallVelocity = parameters.frame.LocalVector(prescribed);
        const Vector3 normal{wall.normal[0], wall.normal[1], wall.normal[2]};
        const auto kinematics = PrepareRANSWallFaceKinematics(velocity, wallVelocity, normal);
        if (wall.law == WallFunctionKind::Resolved)
        {
            if (parameters.legacyOmega && parameters.sst)
                rans(cell, parameters.ransFirst + 1) = rho * 6 * parameters.acmKinematicViscosity /
                                                       (.075 * wall.distance * wall.distance);
            return;
        }
        RANSWallResult target;
        if (parameters.acm)
            target = EvaluateRANSWallFunction(wall.law, parameters.sst, kinematics.speed, wall.distance,
                                              rho, parameters.acmKinematicViscosity,
                                              parameters.acmKinematicViscosity, temperature,
                                              wall.wallTemperature, cp, prandtl, wall.isothermal);
        else
        {
            FlowState mean{};
            for (int j = 0; j < 5; ++j)
                mean[j] = flow(cell, parameters.flowFirst + j);
            target = EvaluateCompressibleRANSWallFunction(wall.law, parameters.sst, kinematics.speed,
                                                          wall.distance, parameters.gas, mean,
                                                          wall.wallTemperature, wall.isothermal, true);
        }
        if (!target.valid)
            return invalidate();
        if (columns & 1)
            rans(cell, parameters.ransFirst) = parameters.sst ? rho * target.k : rho * target.nuTilde / parameters.viscosityReference;
        if (columns & 2)
            rans(cell, parameters.ransFirst + 1) = rho * target.omega;
    }
}
