#pragma once

#include "Cauchy/Motion/RigidMotion.hpp"

namespace DNDS::Cauchy
{
    /// Motion relative to a fixed Cartesian tree. Domain motion, in contrast,
    /// acts on the entire mesh and changes the coordinate frame of the flow.
    struct ImmersedWallSettings
    {
        bool enabled = false;
        RigidMotionSettings motion;
        real maximumTravelFraction = .5;

        DNDS_DECLARE_CONFIG(ImmersedWallSettings)
        {
            DNDS_FIELD(enabled, "Center-based ghost extension for one rigid wall on a stationary CPU Cartesian domain");
            config.field_section(&T::motion, "motion", "Rigid body kinematics in stationary world axes");
            DNDS_FIELD(maximumTravelFraction, "Maximum certified material travel per step in finest tree widths, in (0, 0.5]");
        }
    };
}
