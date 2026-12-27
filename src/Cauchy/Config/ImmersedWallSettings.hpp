#pragma once

#include "Cauchy/Motion/RigidMotion.hpp"

namespace DNDS::Cauchy
{
    struct ImmersedBodyMotion
    {
        index body = -1;
        RigidMotionSettings motion;
        DNDS_DECLARE_CONFIG(ImmersedBodyMotion)
        {
            DNDS_FIELD(body, "Material ID from mesh.cartesian.solids");
            config.field_section(&T::motion, "motion", "Rigid motion in world coordinates");
        }
    };

    /// Motion relative to a stationary Cartesian frame. Domain motion, in contrast,
    /// acts on the entire mesh and changes the coordinate frame of the flow.
    struct ImmersedWallSettings
    {
        bool enabled = false;
        RigidMotionSettings motion;
        std::vector<ImmersedBodyMotion> bodies;
        real maximumTravelFraction = .5, followBand = 0;
        std::string method = "auto";
        real wallPenalty = 1, absoluteCutoff = 1e-13;
        real activeToInactiveWeight = 20;

        bool Stationary() const
        {
            const auto fixed = [](const RigidMotionSettings &law)
            {
                return !law.trajectory && law.exprtk.exprs.empty() && law.angularVelocity == Vector3{} && law.translationVelocity == Vector3{};
            };
            if (!fixed(motion))
                return false;
            for (const auto &body : bodies)
                if (!fixed(body.motion))
                    return false;
            return true;
        }
        bool Reconstructed() const
        {
            return enabled && (method == "reconstruction" || (method == "auto" && Stationary()));
        }

        /// A stationary steady solve holds the same Cartesian wall publication
        /// throughout its nonlinear corrections.
        bool SupportsIterationBoundary(bool steady) const { return !enabled || (steady && Stationary()); }

        const RigidMotionSettings &Motion(index body) const
        {
            if (bodies.empty())
                return motion;
            for (const auto &entry : bodies)
                if (entry.body == body)
                    return entry.motion;
            DNDS_check_throw_info(false, "missing immersed motion for body " + std::to_string(body));
            return motion;
        }

        DNDS_DECLARE_CONFIG(ImmersedWallSettings)
        {
            DNDS_FIELD(enabled, "Immersed wall on a Cartesian domain. Stationary reconstruction supports CPU and CUDA, projected motion requires CPU.");
            DNDS_FIELD(method, "Stationary reconstruction or reference projected fit. Auto retains projected motion",
                       Config::enum_values({"auto", "reconstruction", "projected"}));
            DNDS_FIELD(wallPenalty, "Nonnegative VR point-penalty multiplier per immersed owner");
            DNDS_FIELD(absoluteCutoff, "Absolute singular-value floor for scaled direct P1 wall fits");
            DNDS_FIELD(activeToInactiveWeight, "SFC placement cost of an active center relative to an inactive leaf");
            config.field_section(&T::motion, "motion", "Rigid body kinematics in stationary world axes");
            config.field_array_of<ImmersedBodyMotion>(&T::bodies, "bodies", "One motion per analytical body ID when multiple walls are present");
            DNDS_FIELD(followBand, "Exterior wall band in world units following analytic solids with wallResolution. Zero keeps a fixed tree");
            DNDS_FIELD(maximumTravelFraction, "Maximum certified material travel per step in finest tree widths, in (0, 0.5]");
        }
    };
}
