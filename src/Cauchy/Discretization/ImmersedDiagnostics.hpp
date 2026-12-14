#pragma once

#include "Cauchy/Physics/FlowState.hpp"

namespace DNDS::Cauchy
{
    /// Global counts for the last accepted update. Fresh and retired compare
    /// the endpoint and old pose on the candidate tree. Refinement counts
    /// are target children, restriction counts are target parents.
    struct ImmersedUpdate
    {
        index fluid = 0, solid = 0, fresh = 0, retired = 0, remoteHistoryDonors = 0;
        index refined = 0, coarsened = 0, migrated = 0;
        index stageMaskChanges = 0, extendedMeans = 0, extendedRates = 0;
        real finestSide = 0, travelBound = 0;
    };

    /// Force on the represented body per unit density, and its moment about
    /// the instantaneous rotation center. 2D values are per unit depth.
    struct ImmersedLoads
    {
        Vector3 pressureForce{}, viscousForce{}, moment{};
        real area = 0, maximumSpeed = 0;
        real minimumPressure = 0, maximumPressure = 0;
        real worstCondition = 0, maximumAmplification = 0;
        index remoteDonors = 0;
    };
}
