#pragma once
#include "Cauchy/Config/SimulationConfig.hpp"

namespace FittedWallTest
{
    inline DNDS::Cauchy::DomainSettings Settings()
    {
        DNDS::Cauchy::DomainSettings base;
        base.equation.transport = "NewtonianFourier";
        base.numerics.limiter = "none";
        base.numerics.faceFallback = false;
        base.numerics.characteristicLimiter = false;
        base.numerics.viscousGradient = "polynomial";
        base.mesh.dimension = 3;
        base.equation.gamma = 1.4;
        base.equation.gasConstant = 2.3610278222016489e-4;
        base.equation.viscosityModel = "sutherland";
        base.equation.viscosity = 3.183248494125077e-6;
        base.equation.viscosityReferenceTemperature = 273.15;
        base.equation.sutherlandConstant = 110.4;
        base.equation.prandtl = .72;
        auto &wall = base.boundaries["7"];
        wall.kind = "noSlipWall";
        wall.thermal = "isothermal";
        wall.temperature = 295.56;
        base.numerics.reconstruction = "gradient";
        base.numerics.isothermalWallInviscidMirror = true;
        base.numerics.noRsOnWall = false;
        base.execution.overlap = false;
        base.numerics.wallModel.referenceLength = 1;
        base.numerics.wallModel.search.enabled = true;
        base.numerics.wallModel.search.zones = {7};
        base.numerics.wallModel.search.maxHeight = .75;
        base.numerics.wallModel.search.maxCenterOffset = .1;
        return base;
    }
}
