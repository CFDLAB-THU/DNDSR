#pragma once

#include "DNDS/Config/ConfigParam.hpp"
#include <array>
#include <map>
#include <vector>

namespace DNDS::Geom
{
    class AnalyticRegion;
}

namespace DNDS::Geom::CartesianInput
{
    /// Analytical geometry is independent of its use as sizing or solid input.
    /// Coordinates are already in the solver frame. Matrix columns are axes.
    struct CartesianRegionSettings
    {
        std::string kind = "sphere";
        std::array<real, 3> center{0, 0, 0}, halfExtents{.1, .1, 0};
        std::array<std::array<real, 3>, 3> axes{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
        real radius = .1, halfLength = .1;
        Geom::AnalyticRegion Build(int dimension) const;
        DNDS_DECLARE_CONFIG(CartesianRegionSettings)
        {
            DNDS_FIELD(kind, "Analytical box, sphere/disk, or capped cylinder/2D axial section", Config::enum_values({"box", "sphere", "cylinder"}));
            DNDS_FIELD(center, "Solver-frame center");
            DNDS_FIELD(axes, "Orthonormal axes, indexed world component then local axis");
            DNDS_FIELD(halfExtents, "Positive box half extents; inactive third component is zero in 2D");
            DNDS_FIELD(radius, "Sphere or cylinder radius");
            DNDS_FIELD(halfLength, "Cylinder axial half length");
        }
    };
    struct CartesianSizeRegionSettings
    {
        CartesianRegionSettings region;
        real size = .0625;
        DNDS_DECLARE_CONFIG(CartesianSizeRegionSettings)
        {
            config.field_section(&T::region, "region", "Region receiving this size cap; not a solid body");
            DNDS_FIELD(size, "Positive requested cell side inside the region");
        }
    };
    struct CartesianSolidRegionSettings
    {
        index id = 0;
        int zone = 2;
        CartesianRegionSettings region;
        DNDS_DECLARE_CONFIG(CartesianSolidRegionSettings)
        {
            DNDS_FIELD(id, "Unique nonnegative body identity");
            DNDS_FIELD(zone, "Positive physical wall boundary zone");
            config.field_section(&T::region, "region", "Closed solid; whole-cell certificates remove interior cells");
        }
    };
    struct CartesianWallSelectorSettings
    {
        index id = -1;
        std::string nameOrPath;
        DNDS_DECLARE_CONFIG(CartesianWallSelectorSettings)
        {
            DNDS_FIELD(id, "Stable imported label ID; -1 selects by nameOrPath");
            DNDS_FIELD(nameOrPath, "Unique short label name or exact escaped source path; mutually exclusive with id");
        }
    };
    struct CartesianWallBodySettings
    {
        index id = 0;
        int zone = 2;
        std::string name;
        std::vector<CartesianWallSelectorSettings> patches;
        real size = 0, band = 0;
        DNDS_DECLARE_CONFIG(CartesianWallBodySettings)
        {
            DNDS_FIELD(id, "Unique body identity across analytical and imported solids");
            DNDS_FIELD(zone, "Common wall zone; patch-specific union labels are not admitted yet");
            DNDS_FIELD(name, "Body name used by the bare-boundary importer");
            config.field_array_of<CartesianWallSelectorSettings>(&T::patches, "patches", "Imported labels whose complete union forms this closed body");
            DNDS_FIELD(size, "Positive body-specific wall cap, or zero to inherit wallResolution");
            DNDS_FIELD(band, "Physical wall proximity band for the size cap; zero means surface contact");
        }
    };
    struct CartesianWallSettings
    {
        std::string file;
        std::string distribution = "metis";
        bool repartition = false;
        bool checkSelfIntersections = false;
        bool requireInteriorFaceVisibility = false;
        int readerRank = 0;
        int symmetrySide = -1;
        real symmetryTolerance = 0;
        index maximumRequestsPerRound = 256, maximumFacetsPerRound = 256;
        std::vector<CartesianWallBodySettings> bodies;
        DNDS_DECLARE_CONFIG(CartesianWallSettings)
        {
            DNDS_FIELD(file, "Closed wall, or selected half wall at a symmetry plane, in CGNS or native wall HDF5; symmetry requires BAR2/TRI3");
            DNDS_FIELD(distribution, "Fresh wall graph partition or equal source counts", Config::enum_values({"metis", "even"}));
            DNDS_FIELD(repartition, "Repartition a distributed wall archive on import");
            DNDS_FIELD(checkSelfIntersections, "Run exact facet intersection checks when importing selected CGNS wall bodies");
            DNDS_FIELD(requireInteriorFaceVisibility, "Check paths from both active cell centers to interior face quadrature points for the stationary IBM wall");
            DNDS_FIELD(symmetrySide, "Logical root symmetry side: -1 disables, otherwise lower/upper sides in axis order");
            DNDS_FIELD(symmetryTolerance, "Explicit nonnegative seam tolerance in physical length units; zero uses roundoff allowance");
            DNDS_FIELD(readerRank, "Domain rank that reads the CGNS file");
            DNDS_FIELD(maximumRequestsPerRound, "Receiver-credit bound for distributed point queries");
            DNDS_FIELD(maximumFacetsPerRound, "Receiver-credit bound for distributed wall contacts");
            config.field_array_of<CartesianWallBodySettings>(&T::bodies, "bodies", "Closed bodies selected from CGNS zones/sections/BC labels");
        }
    };
    struct CartesianMeshSourceSettings
    {
        std::string file, metric = "volume", motion;
        int averageMinPasses = 0;
        real multiplier = 1, padding = 0;
        bool repartition = false;
        std::map<std::string, int> boundaryIds;
        DNDS_DECLARE_CONFIG(CartesianMeshSourceSettings)
        {
            DNDS_FIELD(file, "P1 volume source file");
            DNDS_FIELD(metric, "Material cell size metric", Config::enum_values({"volume", "maximumEdge", "diameter", "minimumChord"}));
            DNDS_FIELD(motion, "Named foreground or immersed-body motion binding; empty means stationary");
            DNDS_FIELD(averageMinPasses, "Synchronous conservative neighbor smoothing passes");
            DNDS_FIELD(multiplier, "Positive material size multiplier");
            DNDS_FIELD(padding, "Nonnegative physical support padding");
            DNDS_FIELD(repartition, "Recut a native archive even when the writer rank count matches");
            DNDS_FIELD(boundaryIds, "CGNS boundary name to zone mapping");
        }
    };
    struct CartesianConstructionSettings
    {
        std::string redistribution = "adaptive";
        real imbalanceTolerance = .40;
        index maximumLocalLeaves = 0;
        DNDS_DECLARE_CONFIG(CartesianConstructionSettings)
        {
            DNDS_FIELD(redistribution, "Construction redistribution policy", Config::enum_values({"adaptive", "always", "never"}));
            DNDS_FIELD(imbalanceTolerance, "Permitted fractional imbalance for adaptive recuts");
            DNDS_FIELD(maximumLocalLeaves, "Optional local leaf limit; zero disables the limit");
        }
    };
    struct CartesianWallRefinementSettings
    {
        int maximumLevel = -1, maximumPasses = 16;
        int fluxOrder = 1, reconstructionOrder = 1;
        DNDS_DECLARE_CONFIG(CartesianWallRefinementSettings)
        {
            DNDS_FIELD(maximumLevel, "Maximum level for stationary IBM face refinement. Negative one disables it");
            DNDS_FIELD(maximumPasses, "Maximum number of refine and balance passes before rechecking the final mesh");
            DNDS_FIELD(fluxOrder, "Face flux quadrature order for standalone mesh preparation; Cauchy uses its configured rule");
            DNDS_FIELD(reconstructionOrder, "Face reconstruction quadrature order for standalone mesh preparation; Cauchy uses its configured rule");
        }
    };

    struct CartesianMeshSettings
    {
        std::array<real, 3> origin{0, 0, 0};
        std::array<std::array<real, 3>, 3> axes{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
        real side = 1, baseSize = .125, minimumSide = 0;
        int height = 16, maximumLevel = 12;
        std::string ordering = "hilbert", balance = "face";
        std::string partitionTarget = "domain";
        std::string archive;
        std::vector<CartesianMeshSourceSettings> meshSizeSources;
        std::string sizingRoute = "backgroundOwner";
        CartesianConstructionSettings construction;
        std::array<bool, 3> periodicAxes{false, false, false};
        std::array<int, 6> boundaryZones{2, 2, 2, 2, 2, 2};
        std::vector<CartesianSizeRegionSettings> sizeRegions;
        std::vector<CartesianRegionSettings> sizingExclusions;
        std::vector<CartesianSolidRegionSettings> solids;
        CartesianWallSettings wall;
        CartesianWallRefinementSettings wallRefinement;
        real maximumHoleVolumeFraction = .95, minimumActiveVolumeFraction = .05;
        std::vector<std::array<real, 3>> requiredFluidProbes;
        bool excludeSolidInteriorFromSizing = false;
        real wallResolution = 0;
        void Validate(int dimension) const;
        DNDS_DECLARE_CONFIG(CartesianMeshSettings)
        {
            DNDS_FIELD(partitionTarget, "Partition-only output target", Config::enum_values({"domain", "wall", "sizedBackground"}));
            DNDS_FIELD(archive, "Prebuilt native Cartesian tree and solid archive. The archive provides the frame, leaf topology and outer zones");
            config.field_array_of<CartesianMeshSourceSettings>(&T::meshSizeSources, "meshSizeSources", "Passive P1 volume sizing sources");
            DNDS_FIELD(sizingRoute, "Distributed sizing reduction route", Config::enum_values({"backgroundOwner", "source"}));
            config.field_section(&T::construction, "construction", "Construction redistribution controls");
            DNDS_FIELD(excludeSolidInteriorFromSizing, "Use background sizing inside certified solids. Balance may still split interior cells");
            DNDS_FIELD(wallResolution, "Optional positive contact size for analytical and imported solids. A positive imported body size overrides it");
            DNDS_FIELD(origin, "World coordinate of normalized root corner zero");
            DNDS_FIELD(axes, "Orthonormal root axes, world component then root axis; 2D preserves XY");
            DNDS_FIELD(side, "Positive isotropic root side");
            DNDS_FIELD(baseSize, "Positive background side request, min blended with region and wall caps");
            DNDS_FIELD(minimumSide, "Optional positive refinement floor; zero leaves only maximumLevel");
            DNDS_FIELD(height, "Logical tree height; at most 31 in 2D and 21 in 3D");
            DNDS_FIELD(maximumLevel, "Maximum realized refinement level, no greater than height");
            DNDS_FIELD(ordering, "Distributed space-filling curve", Config::enum_values({"morton", "hilbert"}));
            DNDS_FIELD(balance, "Contact classes constrained to 2:1", Config::enum_values({"face", "faceEdge", "full"}));
            DNDS_FIELD(periodicAxes, "Pair opposite root sides by translation, including refinement/coarsening balance and numerical neighbors; third axis must be false in 2D");
            DNDS_FIELD(boundaryZones, "Root physical zones, lower/upper per axis; periodic sides and last two entries in 2D are unused");
            config.field_array_of<CartesianSizeRegionSettings>(&T::sizeRegions, "sizeRegions", "Independent analytic refinement regions; no implicit solid geometry");
            config.field_array_of<CartesianRegionSettings>(&T::sizingExclusions, "sizingExclusions", "Suppress regional refinement on fully contained boxes without changing solid or wall flags");
            config.field_array_of<CartesianSolidRegionSettings>(&T::solids, "solids", "Analytical closed solids");
            config.field_section(&T::wall, "wall", "Distributed bare-boundary CGNS ingress and optional wall sizing");
            config.field_section(&T::wallRefinement, "wallRefinement", "Optional stationary immersed-wall face refinement for one imported body");
            DNDS_FIELD(maximumHoleVolumeFraction, "Reject broader certified holes than this root-volume fraction");
            DNDS_FIELD(minimumActiveVolumeFraction, "Reject smaller retained fluid/boundary volume than this fraction");
            DNDS_FIELD(requiredFluidProbes, "Solver-frame points that must remain outside every solid");
        }
    };
}
