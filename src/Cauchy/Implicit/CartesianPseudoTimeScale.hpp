#pragma once

#include "CFV/Plans/FiniteVolumePlan.hpp"

namespace DNDS::Cauchy
{
    /// Static-geometry setup of the ordinary Euler pseudo-time min filter.
    /// Storage is a solver auxiliary, independent of reconstruction coordinates.
    /// Matching collectives use only the existing cell halo; holes are identity
    /// rows and are excluded from fluid-neighbor averages.
    Runtime::Array<real> BuildCartesianPseudoTimeScale(
        const CFV::FiniteVolumePlan &geometry, Runtime::ExecutionContext context);
}
