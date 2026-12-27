#pragma once

#include "DNDS/Config/ConfigParam.hpp"
#include <array>
#include <vector>

namespace DNDS::Cauchy
{
    struct WallRayRegion
    {
        int zone = -1;
        std::array<real, 3> lower{-1e30, -1e30, -1e30}, upper{1e30, 1e30, 1e30};
        real minHeight = 0, maxHeight = .01;
        DNDS_DECLARE_CONFIG(WallRayRegion)
        {
            DNDS_FIELD(zone, "Boundary zone ID, or -1 for any selected zone.");
            DNDS_FIELD(lower, "Inclusive lower Cartesian bounds on the wall origin divided by referenceLength.");
            DNDS_FIELD(upper, "Inclusive upper Cartesian bounds on the wall origin divided by referenceLength.");
            DNDS_FIELD(minHeight, "Minimum station height divided by referenceLength.");
            DNDS_FIELD(maxHeight, "Maximum ray reach divided by referenceLength.");
        }
    };

    struct WallRaySearchSettings
    {
        bool enabled = false;
        std::vector<int> zones;
        std::vector<WallRayRegion> regions;
        real minHeight = 0, maxHeight = .01, maxCenterOffset = 1;
        int skipLayers = 0, stations = 5;
        std::string sampling = "cellCenters";
        std::vector<real> heights;
        real maxThirdDistance = 1;
        bool Fixed() const { return sampling != "cellCenters"; }
        void Validate() const;
        DNDS_DECLARE_CONFIG(WallRaySearchSettings)
        {
            DNDS_FIELD(enabled, "Generate wall sampling templates at solver startup.");
            DNDS_FIELD(zones, "Wall zone IDs to model. Empty selects all stationary isothermal no-slip boundaries.");
            config.field_array_of<WallRayRegion>(&T::regions, "regions", "First matching zone and box overrides the default height interval for that ray.");
            DNDS_FIELD(minHeight, "Default minimum station height divided by referenceLength.");
            DNDS_FIELD(maxHeight, "Default maximum ray reach divided by referenceLength.");
            DNDS_FIELD(maxCenterOffset, "Maximum transverse distance of a cell center from its ray divided by referenceLength.");
            DNDS_FIELD(skipLayers, "Number of intersected cells to skip from the wall; zero admits the wall-adjacent cell.");
            DNDS_FIELD(stations, "Maximum retained stations per ray, keeping up to three nearest, then separated adjacent pairs in log height. Zero retains all.");
            DNDS_FIELD(sampling, "cellCenters (default), fixedReconstruction (finalized P2/Q3) or fixedRay (bounded interpolation). Fixed modes require stationary Cartesian IBM with eta=lambda=0.");
            DNDS_FIELD(heights, "Strictly increasing fixed normal distances divided by referenceLength. Replaces the stations budget in fixed modes.");
            DNDS_FIELD(maxThirdDistance, "Maximum distance from a fixedRay target to the third support point divided by referenceLength. Zero selects linear interpolation.");
        }
    };
}
