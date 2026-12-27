#include "CartesianMeshSettings.hpp"
#include "Geom/Geometry/AnalyticRegion.hpp"
#include "Geom/Cartesian/CartesianGeometry.hpp"
#include <set>

namespace DNDS::Geom::CartesianInput
{
    Geom::AnalyticRegion CartesianRegionSettings::Build(int dimension) const
    {
        Geom::AnalyticFrame frame;
        for (int i = 0; i < 3; ++i)
        {
            frame.origin[i] = center[i];
            for (int j = 0; j < 3; ++j)
                frame.axes(i, j) = axes[i][j];
        }
        if (kind == "box")
            return Geom::AnalyticRegion::Box(dimension, Geom::tPoint(halfExtents[0], halfExtents[1], halfExtents[2]), frame);
        if (kind == "sphere")
        {
            DNDS_check_throw_info(axes == CartesianRegionSettings{}.axes, "sphere orientation is unused; use identity axes");
            return Geom::AnalyticRegion::Sphere(dimension, frame.origin, radius);
        }
        DNDS_check_throw_info(kind == "cylinder", "unknown analytical Cartesian region kind");
        return Geom::AnalyticRegion::Cylinder(dimension, radius, halfLength, frame);
    }

    void CartesianMeshSettings::Validate(int dimension) const
    {
        DNDS_check_throw_info(dimension == 2 || dimension == 3, "Cartesian mesh dimension must be 2 or 3");
        DNDS_check_throw_info(wall.distribution == "metis" || wall.distribution == "even", "invalid Cartesian wall distribution");
        DNDS_check_throw_info(partitionTarget == "domain" || partitionTarget == "wall" || partitionTarget == "sizedBackground", "invalid Cartesian partition output target");
        DNDS_check_throw_info(sizingRoute == "source" || sizingRoute == "backgroundOwner", "invalid Cartesian sizing route");
        DNDS_check_throw_info((construction.redistribution == "adaptive" || construction.redistribution == "always" || construction.redistribution == "never") && std::isfinite(construction.imbalanceTolerance) && construction.imbalanceTolerance >= 0 && construction.maximumLocalLeaves >= 0, "invalid Cartesian construction controls");
        for (const auto &source : meshSizeSources)
            DNDS_check_throw_info(!source.file.empty() && (source.metric == "volume" || source.metric == "maximumEdge" || source.metric == "diameter" || source.metric == "minimumChord") && source.averageMinPasses >= 0 && std::isfinite(source.multiplier) && source.multiplier > 0 && std::isfinite(source.padding) && source.padding >= 0, "invalid Cartesian mesh sizing source");
        DNDS_check_throw_info(height >= 0 && height <= 63 / dimension && maximumLevel >= 0 && maximumLevel <= height,
                              "invalid Cartesian logical height or maximum refinement level");
        DNDS_check_throw_info(std::isfinite(side) && side > 0 && std::isfinite(baseSize) && baseSize > 0 &&
                                  std::isfinite(minimumSide) && minimumSide >= 0 && minimumSide <= side,
                              "Cartesian sides and requested size must be finite and positive; minimumSide may be zero");
        const real finestSide = std::ldexp(side, -maximumLevel);
        DNDS_check_throw_info(std::isfinite(finestSide) && finestSide > 0 && minimumSide <= finestSide,
                              "Cartesian maximumLevel violates the explicit size floor or underflows the represented side");
        DNDS_check_throw_info(std::isfinite(wallResolution) && (wallResolution == 0 || wallResolution >= finestSide),
                              "wallResolution must be zero or attainable at maximumLevel");
        DNDS_check_throw_info(ordering == "morton" || ordering == "hilbert", "unknown Cartesian SFC ordering");
        DNDS_check_throw_info(balance == "face" || balance == "faceEdge" || balance == "full", "unknown Cartesian balance mode");
        Geom::Cartesian::CartesianRoot<3> root;
        root.origin = origin;
        root.axes = axes;
        root.side = side;
        root.Validate();
        DNDS_check_throw_info(dimension != 2 || (origin[2] == 0 && axes[0][2] == 0 && axes[1][2] == 0 && axes[2][0] == 0 && axes[2][1] == 0 && axes[2][2] == 1),
                              "2D Cartesian root must preserve the XY plane");
        DNDS_check_throw_info(dimension != 2 || !periodicAxes[2], "2D Cartesian periodicity must preserve the XY plane");
        DNDS_check_throw_info(wall.symmetrySide >= -1 && wall.symmetrySide < 2 * dimension &&
                                  std::isfinite(wall.symmetryTolerance) && wall.symmetryTolerance >= 0,
                              "invalid Cartesian wall symmetry side or tolerance");
        if (wall.symmetrySide >= 0)
            DNDS_check_throw_info(!periodicAxes[wall.symmetrySide / 2], "Cartesian wall symmetry side must be nonperiodic");
        for (int axis = 0; axis < dimension; ++axis)
            if (!periodicAxes[axis])
                DNDS_check_throw_info(boundaryZones[2 * axis] >= 0 && boundaryZones[2 * axis + 1] >= 0,
                                      "Cartesian nonperiodic root sides need nonnegative configured physical boundary zones");
        std::set<index> identities;
        for (const auto &region : sizingExclusions)
            region.Build(dimension);
        for (const auto &input : sizeRegions)
        {
            input.region.Build(dimension);
            DNDS_check_throw_info(std::isfinite(input.size) && input.size > 0, "Cartesian region size cap must be positive and finite");
        }
        for (const auto &input : solids)
        {
            input.region.Build(dimension);
            DNDS_check_throw_info(input.id >= 0 && input.zone > 0 && identities.insert(input.id).second,
                                  "Cartesian solids require unique nonnegative IDs and positive zones");
        }
        DNDS_check_throw_info(wall.file.empty() == wall.bodies.empty(), "bare-BC wall file and nonempty body selection must be supplied together");
        DNDS_check_throw_info(archive.empty() || (partitionTarget != "sizedBackground" && solids.empty() && meshSizeSources.empty() &&
                                                  sizeRegions.empty() && sizingExclusions.empty()),
                              "a prebuilt Cartesian archive owns the leaf geometry and cannot use sizing sources or analytic solids");
        DNDS_check_throw_info(wallRefinement.maximumLevel >= -1 && wallRefinement.maximumPasses > 0 &&
                                  wallRefinement.fluxOrder > 0 && wallRefinement.reconstructionOrder > 0,
                              "invalid stationary IBM wall refinement bounds");
        DNDS_check_throw_info(wallRefinement.maximumLevel < 0 || (solids.empty() && wall.bodies.size() == 1 &&
                                                                  (!archive.empty() || wallRefinement.maximumLevel <= height)),
                              "stationary IBM wall refinement needs one imported body and a level within the tree lattice");
        DNDS_check_throw_info(wall.readerRank >= 0 && wall.maximumRequestsPerRound > 0 && wall.maximumFacetsPerRound > 0,
                              "invalid Cartesian wall reader or communication credits");
        for (const auto &input : wall.bodies)
        {
            DNDS_check_throw_info(input.id >= 0 && input.zone > 0 && identities.insert(input.id).second && !input.name.empty() && !input.patches.empty(),
                                  "bare-BC bodies require unique IDs, names, positive zones and a closed patch selection");
            DNDS_check_throw_info(input.zone == wall.bodies.front().zone,
                                  "bare-BC ingress currently requires one common wall zone; exposed-union patch labels are not yet certified");
            DNDS_check_throw_info(std::isfinite(input.size) && input.size >= 0 && std::isfinite(input.band) && input.band >= 0 && (input.size > 0 || wallResolution > 0 || input.band == 0),
                                  "wall sizing requires a finite nonnegative cap and band; a band needs a positive cap");
            for (const auto &patch : input.patches)
                DNDS_check_throw_info((patch.id >= 0) != !patch.nameOrPath.empty() && patch.id >= -1,
                                      "wall selector requires exactly one label ID or name/path");
        }
        DNDS_check_throw_info(std::isfinite(maximumHoleVolumeFraction) && maximumHoleVolumeFraction >= 0 && maximumHoleVolumeFraction <= 1 &&
                                  std::isfinite(minimumActiveVolumeFraction) && minimumActiveVolumeFraction >= 0 && minimumActiveVolumeFraction <= 1,
                              "Cartesian volume guards must be finite fractions in [0,1]");
        for (const auto &point : requiredFluidProbes)
            DNDS_check_throw_info(std::all_of(point.begin(), point.end(), [](real x)
                                              { return std::isfinite(x); }) &&
                                      (dimension == 3 || point[2] == 0),
                                  "invalid Cartesian required-fluid probe");
    }
}
