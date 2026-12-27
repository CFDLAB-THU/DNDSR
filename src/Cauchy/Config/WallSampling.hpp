#pragma once

#include "Cauchy/Config/SimulationConfig.hpp"

namespace DNDS::Cauchy
{
    /// Both resolved configurations and direct FV callers must agree on
    /// the station protocol before any rank enters its geometry search.
    inline void ValidateWallSampling(const DomainSettings &settings)
    {
        const auto &numerics = settings.numerics;
        const auto &model = numerics.wallModel;
        const auto &search = model.search;
        if (search.enabled)
        {
            DNDS_check_throw_info(model.archive.empty(), "choose either native wall-ray search or a legacy archive");
            search.Validate();
        }
        if (!search.enabled && model.archive.empty())
        {
            DNDS_check_throw_info(!search.Fixed() && search.heights.empty(), "fixed wall sampling requires native search");
            return;
        }
        const auto weightValid = [](std::optional<real> weight)
        { return !weight || (std::isfinite(*weight) && *weight >= 0 && *weight <= 1); };
        DNDS_check_throw_info(std::isfinite(model.referenceLength) && model.referenceLength > 0 &&
                                  std::isfinite(model.heatFluxFloor) && model.heatFluxFloor > 0 &&
                                  weightValid(model.eta) && weightValid(model.lambda),
                              "wallModel needs finite positive reference scales and weights in [0,1]");
        const bool equilibrium = model.eta == 0 && model.lambda == 0;
        const bool immersed = settings.immersedWall.enabled;
        if (immersed)
            DNDS_check_throw_info(settings.mesh.kind == "cartesian" && settings.immersedWall.Reconstructed() &&
                                      settings.immersedWall.Stationary() && model.lambda == 0 && search.enabled,
                                  "stationary reconstructed IBM requires native normal search and lambda=0");
        if (search.Fixed() || !search.heights.empty())
        {
            DNDS_check_throw_info(immersed && equilibrium, "fixed wall sampling requires stationary reconstructed IBM and explicit eta=lambda=0");
            if (search.sampling == "fixedReconstruction")
                DNDS_check_throw_info(numerics.reconstruction == "variational" && numerics.cfv.maxOrder == 2 && numerics.cfv.intOrder == 3,
                                      "fixedReconstruction requires variational P2/Q3");
        }
        const auto &equation = settings.equation;
        const bool supportedReconstruction = numerics.reconstruction == "gradient" ||
                                             (numerics.reconstruction == "variational" &&
                                              (equilibrium || (numerics.limiter == "LVR" && numerics.limitedVR.Active())));
        DNDS_check_throw_info(!settings.execution.overlap &&
                                  (settings.mesh.dimension == 3 || immersed) && equation.system == "compressible" &&
                                  equation.eos == "perfectGas" && equation.rans.model == "none" && equation.viscosity > 0 &&
                                  equation.transport != "inviscid" && supportedReconstruction &&
                                  numerics.viscousGradient == "polynomial" && !numerics.firstOrderConvection &&
                                  (immersed || numerics.isothermalWallInviscidMirror) && !numerics.noRsOnWall &&
                                  settings.implicit.multigrid.levels == 0,
                              "wallModel requires perfect-gas Navier–Stokes without overlap or multigrid, polynomial viscous gradients and LVR for mixed variational reconstruction. Fitted walls require 3-D and isothermal mirroring");
    }
}
