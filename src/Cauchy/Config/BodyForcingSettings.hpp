#pragma once

#include "Cauchy/Physics/BodyForcing.hpp"
#include "DNDS/Config/ConfigParam.hpp"
#include <cmath>

namespace DNDS::Cauchy
{
    /// Optional static-solid mean relaxation. All selected solid bodies use
    /// the same time scale and solver-frame target velocity in this profile.
    struct BodyForcingSettings
    {
        bool enabled = false;
        real relaxationTime = 1;
        Vector3 wallVelocity{};

        void Validate() const
        {
            DNDS_check_throw_info(std::isfinite(relaxationTime) && relaxationTime > 0 &&
                                      std::isfinite(1 / relaxationTime),
                                  "body forcing requires a finite positive representable relaxation time");
            for (const auto v : wallVelocity)
                DNDS_check_throw_info(std::isfinite(v), "body forcing target velocity must be finite");
        }
        BodyForcingParameters KernelParameters() const
        {
            Validate();
            return {enabled ? 1 / relaxationTime : 0, wallVelocity};
        }
        DNDS_DECLARE_CONFIG(BodyForcingSettings)
        {
            DNDS_FIELD(enabled, "Enable cell-mean relaxation on the active Cartesian solid forcing band");
            DNDS_FIELD(relaxationTime, "Positive finite relaxation time in code units; independent of time-step size");
            DNDS_FIELD(wallVelocity, "Uniform target velocity in solver coordinates; no geometry motion is implied");
        }
    };
}
