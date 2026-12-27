#pragma once

#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "CFV/Plans/GradientPlan.hpp"
#include "CFV/Math/LimitedVR.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "Cauchy/Core/DomainPlacement.hpp"
#include "Cauchy/Riemann/RiemannFlux.hpp"
#include "Cauchy/Motion/RigidMotion.hpp"
#include "Physics/RANS/Model.hpp"
#include "Physics/StateInput.hpp"
#include "Physics/Chemistry/ReactorStepSettings.hpp"
#include "Cauchy/Config/RestartSettings.hpp"
#include "Cauchy/Config/RedistributionSettings.hpp"
#include "Cauchy/Config/CartesianMeshSettings.hpp"
#include "Cauchy/Config/BodyForcingSettings.hpp"
#include "Cauchy/Config/ImmersedWallSettings.hpp"
#include "Cauchy/Config/WallRaySearchSettings.hpp"
#include <nlohmann/json.hpp>
#include <map>
#include <optional>

namespace DNDS::Cauchy
{
    using Json = nlohmann::ordered_json;
    /// Species names are model-defined keys, not configuration member names.
    inline Json SpeciesMassFractionsSchema()
    {
        return {{"type", "object"}, {"additionalProperties", {{"type", "number"}}}};
    }
    struct MixtureSettings
    {
        std::string mechanismFile, phaseName;
        real rho0 = 1, U0 = 1, L0 = 1, T0 = 1;
        DNDS_DECLARE_CONFIG(MixtureSettings)
        {
            DNDS_FIELD(mechanismFile, "Cantera mechanism path or installed mechanism name");
            DNDS_FIELD(phaseName, "Cantera phase; empty selects the default phase");
            DNDS_FIELD(rho0, "SI reference density");
            DNDS_FIELD(U0, "SI reference velocity");
            DNDS_FIELD(L0, "SI reference length");
            DNDS_FIELD(T0, "SI reference temperature");
        }
    };
    struct EquationSettings
    {
        std::string system = "compressible", eos = "perfectGas", transport = "inviscid", source = "none";
        real gamma = 1.4, gasConstant = 1., viscosity = 0., prandtl = 0.72;
        real acmAlpha = 0, acmBeta2 = 1, acmEntropyFixRatio = .05;
        std::optional<real> acmPressureMean;
        std::string viscosityModel = "constant";
        real viscosityReferenceTemperature = 1., sutherlandConstant = 0.;
        MixtureSettings mixture;
        /// Null preserves existing mixture scale fields (including their
        /// configured unit-system defaults). An object requires all four scales.
        Json referenceScales = nullptr;
        Physics::RANS::ModelSettings rans;
        DNDS_DECLARE_CONFIG(EquationSettings)
        {
            DNDS_FIELD(system, "Coupled equation family");
            DNDS_FIELD(acmAlpha, "Scheme-A artificial-compressibility parameter");
            DNDS_FIELD(acmBeta2, "Positive artificial wave speed squared in code velocity units");
            DNDS_FIELD(acmEntropyFixRatio, "Relative Harten width for mechanical Roe flux; zero disables smoothing");
            config.field_optional(&T::acmPressureMean, "acmPressureMean", "Fixed free-gauge pressure mean in code units; null uses the initialized mean");
            DNDS_FIELD(eos, "Thermodynamic closure");
            DNDS_FIELD(transport, "inviscid or NewtonianFourier");
            DNDS_FIELD(source, "none or chemical reactive volume source; attached RANS sources are independent");
            DNDS_FIELD(gamma, "Perfect-gas heat capacity ratio");
            DNDS_FIELD(gasConstant, "Specific gas constant in the chosen units");
            DNDS_FIELD(viscosity, "Code-unit molecular viscosity coefficient; reference value for the selected perfect-gas law");
            DNDS_FIELD(viscosityModel, "constant, sutherland, or constantKinematic; mixtures use material transport instead");
            DNDS_FIELD(viscosityReferenceTemperature, "Sutherland reference temperature in code units, TRef_phys/T0");
            DNDS_FIELD(sutherlandConstant, "Sutherland constant in code units, C_phys/T0");
            DNDS_FIELD(prandtl, "Molecular Prandtl number");
            config.field_section(&T::mixture, "mixture", "Ideal-gas mixture mechanism and reference scales");
            config.field_json_schema(&T::referenceScales, "referenceScales", "Unit scales, separate from physical referenceState", []
                                     {
                const Json positive{{"type", "number"}};
                return Json{{"oneOf", Json::array({Json{{"type", "null"}}, Json{{"type", "object"}, {"required", {"rho0", "U0", "L0", "T0"}},
                    {"additionalProperties", false}, {"properties", {{"rho0", positive}, {"U0", positive}, {"L0", positive}, {"T0", positive}}}}})}}; });
            config.field_section(&T::rans, "rans", "Shared turbulence closure; none disables the transported RANS block");
        }
    };
    struct KernelExecutionSettings
    {
        std::string stateInputLayout = "aos", reconstructionInputLayout = "aos";
        std::string polynomialArithmetic = "fp64", dissipationArithmetic = "fp64", fluxArithmetic = "fp64";
        std::string rhsMapping = "auto", rhsReduction = "auto";
        std::optional<int> rhsGridBlocks, rhsBlockSize;
        bool rhsDoubleBuffer = false;
        bool acmSSTScalarJacobian = true;
        std::optional<bool> rhsHoistFaceRows;
        int polynomialPPThreads = 0;
        DNDS_DECLARE_CONFIG(KernelExecutionSettings)
        {
            DNDS_FIELD(stateInputLayout, "Experimental CUDA mean/linear input shadows: aos or aosoa32; primary storage is unchanged");
            DNDS_FIELD(reconstructionInputLayout, "Experimental CUDA RHS coefficient input shadow: aos or aosoa32");
            DNDS_FIELD(polynomialArithmetic, "Point-local polynomial compute: fp64, fp32 or f32f32; coefficients remain FP64");
            DNDS_FIELD(dissipationArithmetic, "Gas-agnostic Riemann dissipation arithmetic: fp64, fp32 or f32f32");
            DNDS_FIELD(fluxArithmetic, "Point physics and full flux arithmetic: fp64, fp32 or f32f32; residual sums remain FP64");
            DNDS_FIELD(rhsMapping, "Modal RHS mapping: auto uses a qualified device preset, otherwise the arithmetic default; ctaSegments or thread overrides it");
            DNDS_FIELD(rhsReduction, "auto selects segmented CTA reduction; explicit serial, segmented, boundedTree, or warpTree with a cross-warp fallback");
            config.field_optional(&T::rhsGridBlocks, "rhsGridBlocks", "CUDA RHS maximum grid blocks; null selects automatically, 0 explicitly uses the mapping default cap");
            config.field_optional(&T::rhsBlockSize, "rhsBlockSize", "CUDA RHS threads per block: null selects automatically, or use 64, 128, 256 or 512");
            DNDS_FIELD(acmSSTScalarJacobian, "Reuse the unchanged interior transport speed in the two CUDA ACM/SST scalar derivative columns; false evaluates every full flux perturbation");
            DNDS_FIELD(rhsDoubleBuffer, "Experimental two-bank FP64 CTA staging");
            config.field_optional(&T::rhsHoistFaceRows, "rhsHoistFaceRows", "FP64 modal face-thread row binding; null selects automatically");
            DNDS_FIELD(polynomialPPThreads, "CUDA polynomial PP block size: 0 selects the device/shape default (512 for coupled 3D P3 flow5 or SA P2/Q3 with the A100 preset, otherwise 128); explicit 128/256/512 or the existing environment override is preserved");
        }
        bool Default() const
        {
            return acmSSTScalarJacobian && stateInputLayout == "aos" && reconstructionInputLayout == "aos" &&
                   polynomialArithmetic == "fp64" && dissipationArithmetic == "fp64" && fluxArithmetic == "fp64" && (rhsMapping == "auto" || rhsMapping == "thread") &&
                   rhsBlockSize.value_or(128) == 128 && !rhsDoubleBuffer && !rhsHoistFaceRows.value_or(false) &&
                   (rhsReduction == "auto" || rhsReduction == "serial") && rhsGridBlocks.value_or(0) == 0 && polynomialPPThreads == 0;
        }
    };
    struct ExecutionSettings
    {
        std::string device = "cpu", layout = "aos", communication = "mpi-direct";
        std::string fieldGrouping = "coupled";
        std::string transferPreflight = "collective";
        std::string communicationExecution = "caller";
        std::string nonlinearReduction = "mpi";
        /// Automatic or explicit CFV CUDA sweep policy. Quantized variants keep solution
        /// coefficients in FP64; only already-inverted sweep maps/products
        /// change precision. CPU and existing solver defaults remain FP64.
        std::string reconstructionKernel = "auto";
        // Stage-once scan launch settings belong to numerics.cfv.cudaSweep;
        // Cauchy selects the operator policy and never launches a CFV kernel.
        KernelExecutionSettings kernels;
        CFV::ReconstructionDeviceKernel ReconstructionKernel() const;
        int hostThreads = 0;
        int deviceOrdinal = 0;
        bool checkAccess = true;
        bool overlap = true;
        std::optional<bool> coreFirstCellOrdering;
        bool haloFreshnessChecks = false;
        RedistributionSetup redistributionSetup = RedistributionSetup::Rebuild;
        /// Check the actual MPI process capability before constructing workers.
        /// FUNNELED permits CPU workers; MPI calls still belong to the controller.
        /// SINGLE forbids worker threads even if workers themselves never call MPI.
        void ValidateMPIThreadSupport(int provided) const;
        DNDS_DECLARE_CONFIG(ExecutionSettings)
        {
            DNDS_FIELD(device, "Required numerical backend; no implicit fallback");
            DNDS_FIELD(deviceOrdinal, "CUDA device ordinal for this process; explicit rank/device mapping, ignored on CPU");
            DNDS_FIELD(layout, "Physical flow table: aos, soa, aosoa32");
            DNDS_FIELD(fieldGrouping, "equationBlocks: separate flow/RANS/species fields; coupled: one physical table with the same logical blocks");
            DNDS_FIELD(communication, "Domain field halo transport: mpi-direct or nccl (device-packed CUDA halos)");
            DNDS_FIELD(nonlinearReduction, "Domain numerical reduction backend: mpi or nccl (device-resident CUDA collectives)");
            DNDS_FIELD(transferPreflight, "Batch admission with the master enabled. An explicit collective request enables the master when omitted. abortOnFailure uses local checks and fatal abort. Setup remains collective");
            DNDS_FIELD(hostThreads, "CPU worker count; zero means inline execution");
            DNDS_FIELD(communicationExecution, "MPI payload execution: caller (default) or worker (CPU Direct/HostPacked, requires MPI_THREAD_MULTIPLE)");
            DNDS_FIELD(reconstructionKernel, "auto uses fp64V2 for coupled AoS variational relaxation on GPUs sharing the A100 preset (RTX 30/40/50 series, A100/A800, H100/H200/H20, B200/B300). fp64V2SIMT and fp64V2MMA require a supported compact shape. fp64 uses general FP64 arithmetic. Historical pipeline and comparison selectors require DNDS_CFV_CUDA_ENABLE_V1_KERNELS. Launch dimensions use numerics.cfv.cudaSweep.");
            config.field_section(&T::kernels, "kernels", "Operator-local CUDA input layout and compute arithmetic policies");
            DNDS_FIELD(checkAccess, "Validate declared scheduled accesses at submission");
            config.field_optional(&T::coreFirstCellOrdering, "coreFirstCellOrdering", "Place all node-star core cells before dependent cells within the rank during mesh setup; defaults to overlap");
            DNDS_FIELD(overlap, "Overlap input halo exchanges with owned-only core work; false waits then runs unsplit kernels");
            DNDS_FIELD(haloFreshnessChecks, "Extra collective halo-publication audits; default off, also disabled by implicit.collectiveChecks=false");
            config.field_schema(&T::redistributionSetup, "redistributionSetup",
                                "Finest nonlinear-boundary redistribution: rebuild all derived data (default), rebuildOperators after migrating eligible FV geometry, or migrate compatible CFV operator data too. Live solution and time history always migrate; routing, solvers and scratch always rebuild.", RedistributionSetupSchema);
        }
    };
    struct MeshSettings
    {
        std::string kind = "unstructured";
        CartesianMeshSettings cartesian;
        std::string file, partitionOutput;
        Geom::PartitionOptions partition;
        bool partitionWallDistance = false, repartition = false;
        Geom::WallSearchOptions wallSearch;
        int wallDistExecution = 0;
        bool includeSlipWallDistance = false;
        int hdfChunkSize = 0;
        int hdfDeflateLevel = 0;
        bool hdfBitshuffleLZ4 = false;
        std::string hdfCompression = "auto";
        int hdfCompressionLevel = 1;
        int dimension = 2;
        int elevation = 0, bisect = 0;
        real scale = 1, rotationZDegrees = 0;
        std::array<real, 3> periodicLengths{0, 0, 0};
        std::map<std::string, int> boundaryIds;
        DNDS_DECLARE_CONFIG(MeshSettings)
        {
            DNDS_FIELD(kind, "Concrete domain geometry source", Config::enum_values({"unstructured", "cartesian"}));
            config.field_section(&T::cartesian, "cartesian", "Cartesian root, analytical sizing and closed solid ingress");
            DNDS_FIELD(file, "CGNS file or distributed .dnds.h5 mesh archive; an injected mesh needs no file");
            DNDS_FIELD(partition, "Cell graph partitioning options for CGNS import and distributed mesh repartition");
            DNDS_FIELD(partitionOutput, "Output archive base or .dnds.h5 path for partition-only runs; empty uses Euler mesh naming");
            config.field_section(&T::wallSearch, "wallSearch", "Material nodal wall search transport");
            DNDS_FIELD(wallDistExecution, "Wall search batches, 0 concurrent, 1 serial, larger values interleaved", Config::range(0));
            DNDS_FIELD(includeSlipWallDistance, "Include slip walls in numerical wall distance in addition to no-slip walls");
            DNDS_FIELD(partitionWallDistance, "Include nodal distance vectors to no-slip walls in a partition-only archive");
            DNDS_FIELD(hdfChunkSize, "Partition mesh archive chunk length in stored elements; zero selects contiguous storage. Omitted with compression selects 65536");
            DNDS_FIELD(hdfDeflateLevel, "Legacy partition mesh archive gzip level 0..9");
            DNDS_FIELD(hdfBitshuffleLZ4, "Use Bitshuffle + LZ4 for partition mesh archives. Requires hdfChunkSize > 0 and hdfDeflateLevel=0");
            DNDS_FIELD(hdfCompression, "Partition mesh archive filter. Auto prefers Zstandard, then Bitshuffle + LZ4, then contiguous storage", DNDS::Config::enum_values({"auto", "none", "deflate", "bitshuffleLZ4", "zstd"}));
            DNDS_FIELD(hdfCompressionLevel, "Level for named deflate (1..9) or Zstandard (1..22)", DNDS::Config::range(1, 22));
            DNDS_FIELD(repartition, "Redistribute a distributed H5 mesh onto the current domain ranks; false restores its saved partitions");
            DNDS_FIELD(dimension, "Geometric dimension, independent of flow component count");
            DNDS_FIELD(elevation, "Native geometry order elevation: 0 keeps input order, 1 elevates to O2", DNDS::Config::range(0, 1));
            DNDS_FIELD(bisect, "Native uniform bisection passes after partition and optional elevation", DNDS::Config::range(0, 4));
            DNDS_FIELD(scale, "Positive uniform input-mesh coordinate scale, applied once after native preparation and before FV geometry");
            DNDS_FIELD(rotationZDegrees, "Input-mesh rotation around Z in degrees, applied before scale; injected meshes must already be transformed");
            DNDS_FIELD(periodicLengths, "Input-file-frame translation from PERIODIC_n to its donor; zero disables that direction; mesh scale/rotation transform the frames too");
            config.field_schema(&T::boundaryIds, "boundaryIds", "Explicit CGNS boundary name to integer zone",
                                []() -> Json
                                { return {{"type", "object"}, {"additionalProperties", {{"type", "integer"}}}}; });
        }
    };
    namespace Riemann
    {
        NLOHMANN_JSON_SERIALIZE_ENUM(DissipationMode,
                                     {{DissipationMode::Unknown, nullptr}, {DissipationMode::FullUpwind, "fullUpwind"}, {DissipationMode::Constant, "constant"}, {DissipationMode::DES, "DES"}, {DissipationMode::FullUpwind, 0}, {DissipationMode::Constant, 1}, {DissipationMode::DES, 2}})
        NLOHMANN_JSON_SERIALIZE_ENUM(PressureBlendFlux,
                                     {{PressureBlendFlux::Unknown, nullptr}, {PressureBlendFlux::None, "none"}, {PressureBlendFlux::LLF, "LLF"}, {PressureBlendFlux::HLLE, "HLLE"}, {PressureBlendFlux::HLL, "HLL"}})
    }

    struct RiemannSettings
    {
        real fixScale = 1, incrementScale = 1, dLambda = 0, referenceMach = .1, pressureStencilMin = 1e300;
        bool useStencil = true;
        Riemann::PressureBlendFlux pressureBlendFlux = Riemann::PressureBlendFlux::None;
        inline static constexpr std::pair<const char *, const char *> pressureInputAliases[] = {
            {"pressureLLFBlend", "pressureBlendFlux"},
            {"pressureLLFBlendStart", "pressureRatioStart"},
            {"pressureLLFBlendFull", "pressureRatioFull"}};
        static Json LegacyPressureValue(std::string_view key, const Json &value);
        static void NormalizePressureAliases(Json &riemann);
        real pressureRatioStart = 1.05, pressureRatioFull = 2;
        Riemann::DissipationMode dissipationMode = Riemann::DissipationMode::FullUpwind;
        real dissipationCoefficient = 1;
        std::string rotation = "none", secondaryFlux;
        DNDS_DECLARE_CONFIG(RiemannSettings)
        {
            DNDS_FIELD(fixScale, "Entropy and H-correction scale");
            DNDS_FIELD(incrementScale, "Roe contact dissipation scale");
            DNDS_FIELD(dLambda, "Transverse H-correction signal floor; exact scalar input when useStencil is false");
            DNDS_FIELD(referenceMach, "Positive AUSM+-up reference Mach cutoff");
            DNDS_FIELD(pressureStencilMin, "AUSMPW+ stencil pressure upper bound; exact scalar input when useStencil is false");
            DNDS_FIELD(useStencil, "Supply cell-face-cell wave/pressure stencils to fluxes that use them; false keeps the explicit scalar inputs");
            config.field_schema(&T::dissipationMode, "dissipationMode", "Flow5 dissipation before pressure flux blending; legacy integers 0 through 2 use the same order",
                                []() -> nlohmann::ordered_json
                                {
                                    return {{"default", "fullUpwind"},
                                            {"oneOf", {{{"type", "string"}, {"enum", {"fullUpwind", "constant", "DES"}}}, {{"type", "integer"}, {"minimum", 0}, {"maximum", 2}}}}};
                                });
            DNDS_FIELD(dissipationCoefficient, "Smooth-region multiplier in constant mode or the unshielded DES region. Pressure jumps restore full canonical upwinding", DNDS::Config::range(0.0, 1.0));
            config.field_schema(&T::pressureBlendFlux, "pressureBlendFlux", "Blend the final Flow5 flux toward this face-normal flux using the pressure stencil ratio, independently of useStencil",
                                []() -> Json
                                { return {{"type", "string"}, {"default", "none"}, {"enum", {"none", "LLF", "HLLE", "HLL"}}}; });
            DNDS_FIELD(pressureRatioStart, "Stencil max/min pressure ratio where full-upwind recovery and optional shock-local flux blending begin");
            DNDS_FIELD(pressureRatioFull, "Stencil max/min pressure ratio where canonical dissipation is fully restored and optional shock-local flux blending reaches one");
            DNDS_FIELD(rotation, "Rotated flux axis: none, velocityJump (cell mean velocities), or faceNormal (face-center normal)");
            DNDS_FIELD(secondaryFlux, "Riemann solver along the rotation axis; empty uses the primary numerics.flux solver");
        }
        void ValidateDissipation(bool compressible, std::string_view ransModel, real desScale) const;
        void ValidatePressureBlend(bool compressible, bool perfectGas) const;
        Riemann::FluxSettings KernelSettings(Riemann::Solver primary) const
        {
            const auto mode = rotation == "none"           ? Riemann::RotationMode::None
                              : rotation == "velocityJump" ? Riemann::RotationMode::VelocityJump
                                                           : Riemann::RotationMode::FaceNormal;
            const auto secondary = secondaryFlux.empty() ? primary : Riemann::RiemannFlux::Resolve(secondaryFlux).Kind();
            return {dLambda, fixScale, incrementScale, referenceMach, pressureStencilMin, {mode, secondary}};
        }
    };
    struct RANSStateSettings
    {
        real saUpperLimit = 1e5, omegaLowerFactor = .01;
        std::map<std::string, real> referenceConservative;
        DNDS_DECLARE_CONFIG(RANSStateSettings)
        {
            DNDS_FIELD(saUpperLimit, "Euler SA final mean upper bound multiplied by density");
            DNDS_FIELD(omegaLowerFactor, "Euler omega floor factor multiplying the prescribed reference rhoOmega");
            config.field_schema(&T::referenceConservative, "referenceConservative", "Named conservative RANS reference; rho is required for reconstruction PP primitive-reference conversion, without fallback. RANS values are required for a nonzero omega floor", SpeciesMassFractionsSchema);
        }
    };
    /// Spatial reconstruction solver; distinct from the relaxation CUDA kernel.
    /// AMG is an explicit single-rank/device alternative with fixed V-cycles.
    struct ReconstructionSolverSettings
    {
        std::string method = "relaxation", amgxStorage = "native";
        int amgxCycles = 1;
        bool UsesAMG() const { return method == "amgx"; }
        void Validate() const
        {
            DNDS_check_throw_info(method == "relaxation" || UsesAMG(), "unknown reconstruction solver");
            DNDS_check_throw_info((amgxStorage == "native" || amgxStorage == "upload") && amgxCycles > 0,
                                  "invalid reconstruction AMG storage/cycle controls");
        }
        DNDS_DECLARE_CONFIG(ReconstructionSolverSettings)
        {
            DNDS_FIELD(method, "relaxation uses the existing Jacobi/SOR operator; amgx uses fixed projected-system defect corrections on one CUDA rank");
            DNDS_FIELD(amgxStorage, "native shares the prepared finest numeric matrix; upload retains the provider-copy comparison route");
            DNDS_FIELD(amgxCycles, "Fixed V-cycles per physical component per reconstruction correction; no inner residual stopping");
        }
    };
    enum class GradientCharacteristics
    {
        Unknown,
        Dense,
        MatrixFree,
        Auto
    };
    NLOHMANN_JSON_SERIALIZE_ENUM(GradientCharacteristics,
                                 {{GradientCharacteristics::Unknown, nullptr},
                                  {GradientCharacteristics::Dense, "dense"},
                                  {GradientCharacteristics::MatrixFree, "matrixFree"},
                                  {GradientCharacteristics::Auto, "auto"}})

    struct WBAPMirrorBoundaries
    {
        std::vector<std::string> kinds;
        std::map<std::string, bool> zones;
        bool Selected(const std::string &zone, const std::string &kind) const
        {
            const auto override = zones.find(zone);
            return override == zones.end() ? std::find(kinds.begin(), kinds.end(), kind) != kinds.end() : override->second;
        }
        DNDS_DECLARE_CONFIG(WBAPMirrorBoundaries)
        {
            DNDS_FIELD(kinds, "Uniform boundary kinds whose reflected neighbor enters WBAP. Supported kind: slipWall.");
            config.field_schema(&T::zones, "zones", "Mesh zone IDs overriding the kind selection. True includes a slip wall and false excludes a zone.",
                                []() -> Json
                                { return {{"type", "object"}, {"additionalProperties", {{"type", "boolean"}}}}; });
        }
    };

    struct WallModelSettings
    {
        std::string archive;
        WallRaySearchSettings search;
        real referenceLength = 1, heatFluxFloor = 1e-5;
        std::optional<real> eta, lambda;
        DNDS_DECLARE_CONFIG(WallModelSettings)
        {
            DNDS_FIELD(archive, "Legacy precomputed rank-local wall-ray archive. Mutually exclusive with search.");
            config.field_section(&T::search, "search", "Build wall-normal station lists in memory on the active partition during startup.");
            DNDS_FIELD(referenceLength, "Reference length in solver coordinates for the short-column confidence taper.");
            DNDS_FIELD(heatFluxFloor, "Positive reference heat flux in solver units for the forcing and shape-disagreement indicators.");
            config.field_optional(&T::eta, "eta", "Override the instantaneous equilibrium-to-forced weight in [0,1]. Set eta and lambda to zero for the single-station Fu equilibrium closure.");
            config.field_optional(&T::lambda, "lambda", "Override the molecular weight in [0,1]. Omitted uses zero until transient statistics are supplied.");
        }
    };

    struct NumericsSettings
    {
        std::string reconstruction = "gradient", gradient = "greenGauss", flux = "rusanov", limiter = "none";
        std::string p1Limiter = "Barth";
        WBAPMirrorBoundaries wbapMirrorBoundaries;
        CFV::LeastSquaresWeights leastSquares;
        int reconstructionIterations = 1;
        int reconstructionResidualCheckInterval = 4;
        real reconstructionTolerance = 0;
        ReconstructionSolverSettings reconstructionSolver;
        bool characteristicLimiter = true, faceFallback = true;
        GradientCharacteristics gradientCharacteristics = GradientCharacteristics::Auto;
        bool characteristicFallbackCheck = false;
        bool characteristicDiagnostics = false;
        bool reconstructionBoundaryFromPolynomial = true;
        /// VR boundary equation target only. Direct gradients and flux exterior
        /// states retain their own contracts; interface samples are unchanged.
        std::string vrBoundaryValue = "physicalTrace";
        bool firstOrderConvection = false;
        bool ransMeanFaceValues = false;
        bool ransCellCenterViscosity = false;
        bool ransP1Overlay = false;
        std::string viscousGradient = "primitive";
        bool viscousLimited = true, noGRPOnWall = false, noRsOnWall = false;
        bool isothermalWallInviscidMirror = false;
        WallModelSettings wallModel;
        bool positivity = false;
        real temperatureFloor = 1e-12;
        real positivityBetaCutoff = 1e-3;
        std::string positivityReconstruction = "Euler";
        std::string positivityClippedReferencePolicy = "fallbackToBase";
        bool positivityCompressToMean = true;
        int positivityBetaPower = 1;
        real densityFloor = 1e-12, pressureFloor = 1e-12;
        real sensibleEnergyFloor = 1e-12;
        /// RANS point arithmetic divides by distance; zero selects this safeguard.
        static constexpr real wallDistanceSafetyFloor = 1e-10;
        real wallDistanceFloor = 0;
        bool cellCenterWallDistanceForQuadrature = false;
        bool firstLayerCenterWallDistance = false;
        bool resolvedCellOmega = false;
        std::string firstLayerWallDistanceMethod = "cellCenter";
        RANSStateSettings ransState;
        int metricOrder = 0;
        /// Physical boundaries supply face values. A zero target for every Cartesian
        /// derivative would also penalize tangential variations along the boundary.
        CFV::ReconstructionSettings cfv = []
        {
            CFV::ReconstructionSettings settings;
            settings.boundaryDerivativeWeights = {1, 0, 0, 0};
            return settings;
        }();
        CFV::LimitedVRSettings limitedVR;
        RiemannSettings riemann;
        /// Direct linear/constant FV uses center-point flux/source evaluation.
        /// cfv.intOrder still controls geometric measures and VR setup.
        int RHSIntegrationOrder() const { return reconstruction == "variational" ? cfv.intOrder : 1; }
        static bool IsP1OnlyLimiter(const std::string &name) { return name == "Barth" || name == "WBAP_Barth"; }
        static bool IsP1Limiter(const std::string &name) { return name == "none" || name == "WBAP" || IsP1OnlyLimiter(name); }
        /// The legacy selector in VR limits only the shared P1 gradients used for RANS.
        bool UsesRANSGradientLimiterAlias() const { return ransP1Overlay && reconstruction == "variational" && IsP1OnlyLimiter(limiter); }
        const std::string &P1Limiter() const
        {
            return (reconstruction == "gradient" && limiter != "none") || UsesRANSGradientLimiterAlias() ? limiter : p1Limiter;
        }
        bool P1UsesWBAP() const { return P1Limiter() == "WBAP" || P1Limiter() == "WBAP_Barth"; }
        real EffectiveWallDistanceFloor() const
        {
            return wallDistanceFloor == 0 ? wallDistanceSafetyFloor : wallDistanceFloor;
        }
        void ValidatePositivity() const;
        DNDS_DECLARE_CONFIG(NumericsSettings)
        {
            DNDS_FIELD(reconstruction, "constant, gradient, or variational reconstruction");
            DNDS_FIELD(gradient, "leastSquares, greenGauss, or ggmp");
            DNDS_FIELD(p1Limiter, "Shared physical P1 slope limiter for direct reconstruction, the RANS overlay and LVR: Barth, WBAP, WBAP_Barth (WBAP then Barth), or none; LVR requires a limiter");
            config.field_section(&T::leastSquares, "leastSquares", "Weights for the P1 weighted least-squares objective");
            config.field_section(&T::wbapMirrorBoundaries, "wbapMirrorBoundaries", "Reflected WBAP candidates at selected stationary inviscid walls. Empty selects no walls.");
            DNDS_FIELD(flux, "Numerical inviscid flux family");
            DNDS_FIELD(limiter, "VR limiter: none, modal WBAP, or LVR. Legacy P1 selector: Barth or WBAP_Barth for direct gradients or the RANS P1 overlay, and WBAP for direct gradients");
            config.field_section(&T::reconstructionSolver, "reconstructionSolver", "Relaxation or explicit single-device AMG reconstruction solve");
            DNDS_FIELD(reconstructionIterations, "Maximum local VR relaxation sweeps or AMG defect corrections per residual");
            DNDS_FIELD(reconstructionResidualCheckInterval, "Observe the VR update norm every N sweeps and at the final sweep when reconstructionTolerance is positive; each observation is an explicit host stopping boundary");
            DNDS_FIELD(reconstructionTolerance, "Relative reconstruction update tolerance for relaxation or AMG; zero uses the fixed correction count");
            DNDS_FIELD(characteristicLimiter, "Use equation-provided cell-mean face characteristics for modal and physical-gradient WBAP");
            DNDS_FIELD(gradientCharacteristics, "Physical-gradient WBAP representation: auto (default) chooses matrixFree for perfect-gas flow5 with optional SA/two-equation scalars and dense otherwise; dense and matrixFree explicitly select a representation. CPU matrixFree stores 20 face scalars; CUDA prepares those scalars inside WBAP without a persistent face array. Modal WBAP still needs dense tables. Floating-point regrouping can change nonlinear WBAP decisions. Inactive for componentwise limiting when characteristicLimiter is false.");
            DNDS_FIELD(characteristicFallbackCheck, "Opt-in limiter-basis LR/RL identity-residual check on CPU and CUDA, for both dense and matrix-free, staged and fused paths. If either squared Frobenius identity error exceeds 1e-22*min(5, squared product norm), use componentwise limiting on that face. Default false skips both products. Physical-input and finite-coefficient checks always remain active.");
            DNDS_FIELD(characteristicDiagnostics, "Opt-in finite/inverse-matrix diagnostics after dense characteristic production; a failed diagnostic reports an error. Separate from characteristicFallbackCheck, which substitutes a componentwise basis. Not an execution-order check");
            DNDS_FIELD(faceFallback, "Fall back to the cell mean at inadmissible face values; disable for non-PP accuracy studies");
            DNDS_FIELD(reconstructionBoundaryFromPolynomial, "Project current face polynomial through BC each VR sweep; false uses mean-based boundary values");
            DNDS_FIELD(vrBoundaryValue, "VR-only boundary target: physicalTrace or physicalMirrored (Euler reflected-state target); interface values remain prescribed samples");
            DNDS_FIELD(firstOrderConvection, "P0 face operator: cell means and jump-only normal viscosity; separate reconstruction remains available for RANS/volume sources. Used by bottom pMG");
            DNDS_FIELD(ransMeanFaceValues, "Use cell-mean RANS scalars in face fluxes while retaining face gradients, flow/species reconstruction, and physical or interface exterior states");
            DNDS_FIELD(ransCellCenterViscosity, "Average the two cell-center turbulent viscosities at interior faces, including periodic and MPI faces. Boundary faces retain pointwise transport");
            DNDS_FIELD(ransP1Overlay, "Force RANS VR coefficients to the configured linear gradient reconstruction before halo exchange. Flow components retain their polynomial order");
            DNDS_FIELD(viscousGradient, "primitive retains the cell-gradient scheme; polynomial uses cached polynomial derivatives and Euler's normal face-jump penalty");
            DNDS_FIELD(viscousLimited, "Use the filtered flux polynomial for polynomial viscosity; false uses the unlimited VR guess");
            DNDS_FIELD(noGRPOnWall, "Disable the polynomial normal jump penalty on no-slip walls, retaining the polynomial gradient");
            DNDS_FIELD(noRsOnWall, "Euler wall option: use the same physical wall state on both convective sides, retaining the previously formed viscous gradient");
            DNDS_FIELD(isothermalWallInviscidMirror, "Match inviscid states at an isothermal no-slip wall by reflecting the exterior velocity into the interior Riemann state");
            config.field_section(&T::wallModel, "wallModel", "Optional isothermal-wall flux closure for 3-D perfect-gas Navier–Stokes on CPU or CUDA. Mixed variational runs require the shared limited P1 gradient.");
            DNDS_FIELD(positivity, "Mean-preserving reconstruction and implicit correction PP; flow5 SSPRK also uses conservative flux blending");
            DNDS_FIELD(temperatureFloor, "Minimum temperature enforced through the equation's internal-energy bound");
            DNDS_FIELD(positivityBetaCutoff, "Set numerically tiny reconstruction beta to zero; matches legacy's mean fallback");
            DNDS_FIELD(positivityReconstruction, "Euler common quadrature beta or Segment for reproducing earlier Cauchy archives");
            DNDS_FIELD(positivityClippedReferencePolicy, "Clipped-composition reconstruction energy policy: fallbackToBase (Euler compatibility) or backtracking");
            DNDS_FIELD(positivityCompressToMean, "Euler reference is the mean; false uses legacy progressive order reduction");
            DNDS_FIELD(positivityBetaPower, "Euler extra beta exponent, so the total exponent is 1+power");
            DNDS_FIELD(densityFloor, "Positive inclusive density admissibility floor");
            DNDS_FIELD(pressureFloor, "Positive inclusive pressure admissibility floor for the initial perfect-gas equation");
            DNDS_FIELD(sensibleEnergyFloor, "Mixture internal-energy density margin above its backend reference temperature; no gamma conversion");
            DNDS_FIELD(wallDistanceFloor, "Minimum distance in solver units for RANS face/volume quadrature and first-layer replacements; 0 uses the positive denominator safeguard (1e-10)");
            DNDS_FIELD(metricOrder, "Cell volume/barycenter/inertia geometry integration degree (0 uses INT_ORDER_MAX)");
            DNDS_FIELD(resolvedCellOmega, "ACM SST: set no-slip first-cell omega to 6 nu/(beta1 d1^2) after implicit updates");
            DNDS_FIELD(cellCenterWallDistanceForQuadrature, "Use the interpolated center distance for cell quadrature and the adjacent-center average for face quadrature. The first-layer mean-distance override is independent");
            DNDS_FIELD(firstLayerCenterWallDistance, "Enable first-layer distance replacement on no-slip-wall-adjacent cells for volume samples and mean-distance consumers such as the omega BC");
            DNDS_FIELD(firstLayerWallDistanceMethod, "First-layer distance when enabled: cellCenter (interpolated nodal field) or halfMaxNodal (half the largest nodal distance on the cell)");
            config.field_section(&T::ransState, "ransState", "Model-specific scalar repairs after the common flow correction");
            config.field_section(&T::cfv, "cfv", "Independent mathematical CFV configuration");
            config.field_section(&T::limitedVR, "limitedVR", "Native v2/v3 target-penalty controls");
            config.field_section(&T::riemann, "riemann", "Numerical flux correction controls, independent of EOS");
        }
    };
    struct FlowProfileSettings
    {
        std::string kind = "constant";
        real strength = 5, period = 10;
        std::array<real, 3> center{5, 5, 0};
        real perturbation = 0;
        DNDS_DECLARE_CONFIG(FlowProfileSettings)
        {
            DNDS_FIELD(kind, "constant, isentropicVortex, doubleMachReflection, or cylinderWake");
            DNDS_FIELD(strength, "Isentropic vortex strength; five is the standard non-PP vortex");
            DNDS_FIELD(period, "Periodic vortex box length");
            DNDS_FIELD(center, "Initial vortex center");
            DNDS_FIELD(perturbation, "Localized transverse initial wake perturbation amplitude");
        }
    };
    struct BoundarySettings
    {
        std::string kind = "extrapolate", thermal = "adiabatic";
        std::string wallFunction = "resolved";
        std::string wallVelocityFrame = "mesh";
        std::array<real, 5> primitive{1, 0, 0, 0, 1};
        Json state = nullptr;
        /// Setup-only resolved [p0,T0,unit direction,primitive RANS,Y...].
        /// Original tagged state is serialized; this prepared vector is not a
        /// second user configuration and is populated by physical input setup.
        std::vector<real> resolvedTotalState;
        /// Setup-resolved velocity, relative pressure and turbulence scalars.
        std::vector<real> resolvedACMState;
        std::array<real, 3> velocity{0, 0, 0};
        std::map<std::string, real> massFractions;
        std::map<std::string, real> ransConservative;
        real temperature = 1;
        bool integrateFlux = false;
        FlowProfileSettings profile;
        DNDS_DECLARE_CONFIG(BoundarySettings)
        {
            DNDS_FIELD(kind, "extrapolate, farfield, slipWall, noSlipWall; ACM velocityInlet or pressureOutlet; compressible totalConditionInlet, analytic, doubleMachBottom or interface");
            DNDS_FIELD(thermal, "Wall thermal law: adiabatic or isothermal");
            config.field_schema(&T::wallFunction, "wallFunction",
                                "Smooth-wall SA/SST treatment on this no-slip zone. nicholsNelson uses a compressible velocity-temperature law; allmarasKnopp uses the model-dependent low-speed law for ACM or perfect gas.",
                                []
                                { return Json{{"type", "string"}, {"enum", {"resolved", "nicholsNelson", "allmarasKnopp"}}}; });
            DNDS_FIELD(wallVelocityFrame, "mesh: velocity relative to moving wall; ground: prescribed absolute ground velocity");
            DNDS_FIELD(primitive, "Farfield rho,u,v,w,p; three velocities on any geometry");
            config.field_json_schema(&T::state, "state", "Complete tagged prescribed state; null uses primitive and scalar fields", Physics::StateInput::Schema);
            config.field_schema(&T::massFractions, "massFractions", "Prescribed species mass fractions; omitted last species fills the remainder", SpeciesMassFractionsSchema);
            config.field_schema(&T::ransConservative, "ransConservative", "Named conservative RANS values in code units for prescribed boundaries", SpeciesMassFractionsSchema);
            DNDS_FIELD(velocity, "Prescribed wall velocity in wallVelocityFrame; farfield/analytic data always use ground axes");
            DNDS_FIELD(temperature, "Positive isothermal wall temperature");
            DNDS_FIELD(integrateFlux, "Integrate conservative face flux and tangential force on this boundary during RHS and emit per-boundary CSV at nonlinear history cadence");
            config.field_section(&T::profile, "profile", "Space/time input for analytic boundary values");
        }
    };
    /// Matrix physical layout is independent of the equation-state layout.
    struct ImplicitMatrixTableSettings
    {
        std::string layout = "aos";
        index rowPaddingMultiple = 1;
        index rowStridePaddingMultiple = 1;
        size_t allocationAlignmentBytes = 0;
        DNDS_DECLARE_CONFIG(ImplicitMatrixTableSettings)
        {
            DNDS_FIELD(layout, "aos, soa, or aosoa32; one logical row is one dense block; within-block order belongs to the matrix descriptor");
            DNDS_FIELD(rowPaddingMultiple, "Positive SoA row-allocation padding multiple; ignored for aos and fixed-tile aosoa32");
            DNDS_FIELD(rowStridePaddingMultiple, "Positive AoS row-stride multiple in real elements; rounds physical block pitch without changing logical block width");
            DNDS_FIELD(allocationAlignmentBytes, "Requested allocation alignment in bytes, zero uses the backend default; nonzero must be a power of two");
        }
    };
    struct ImplicitMatrixStorageSettings
    {
        ImplicitMatrixTableSettings diagonal, inverse, offDiagonal;
        std::string indices = "auto", amgxStorage = "native";
        DNDS_DECLARE_CONFIG(ImplicitMatrixStorageSettings)
        {
            config.field_section(&T::diagonal, "diagonal", "Assembled diagonal blocks");
            config.field_section(&T::inverse, "inverse", "Prepared local diagonal inverses");
            config.field_section(&T::offDiagonal, "offDiagonal", "Assembled off-diagonal blocks");
            DNDS_FIELD(amgxStorage, "Fine-grid storage for CPU AMG and CUDA AmgX. Native shares compact row-major owned blocks with the rank-local hierarchy. Upload packs or copies coefficients.");
            DNDS_FIELD(indices, "Primary sparse columns and CSR offsets. auto uses the DNDS_CAUCHY_LINEAR_IDX_WIDTH build default (normally 32); int32 and int64 override it. AmgX requires int32 and compatible aos blocks.");
        }
    };
    struct ImplicitLinearSettings
    {
        std::string method = "gmres", preconditioner = "sgs";
        std::string stopping = "residual";
        std::string componentScaling = "none";
        index iterations = 20;
        index residualCheckInterval = 1;
        int subspace = 10;
        int jacobiLocalSweeps = 1;
        int amgxAggregateSize = 2;
        int amgMaxLevels = 6;
        int diagonalInverseRefinement = 0;
        std::string cudaDiagonalInverse = "auto";
        std::string cudaJacobiMapping = "thread";
        ImplicitMatrixStorageSettings matrixStorage;
        real relativeTolerance = .1, absoluteTolerance = 1e-12;
        DNDS_DECLARE_CONFIG(ImplicitLinearSettings)
        {
            DNDS_FIELD(method, "sgs or jacobi stationary sweeps, ilu, amg (rank-local CPU) or amgx stationary defect correction, or restarted left-gmres; AMG requires assembled blocks");
            DNDS_FIELD(amgxAggregateSize, "Target cells per aggregate for flow AMG on CPU and CUDA. Choices are 2 (default), 4 and 8. The legacy value 0 selects the default in every dimension.");
            DNDS_FIELD(amgMaxLevels, "Maximum flow AMG hierarchy levels on CPU and CUDA, including the finest level. Small systems may stop coarsening earlier.");
            DNDS_FIELD(jacobiLocalSweeps, "One or two local Jacobi sweeps per iteration; two freezes remote iterate values between sweeps, with one input exchange");
            DNDS_FIELD(diagonalInverseRefinement, "Optional guarded block-inverse corrections: 0 (default) preserves the existing inversion, 1..3 refines within retained SVD subspaces without changing the cutoff. Requires block-diagonal SGS/Jacobi; unavailable for ILU/AmgX.");
            DNDS_FIELD(cudaDiagonalInverse, "auto selects guardedLU with the A100 preset and batchedSVD elsewhere; explicit providers are preserved. Guarded 5/6/7 LU retains the CPU condition guard and filtered SVD fallback. CPU inversion is unchanged");
            DNDS_FIELD(cudaJacobiMapping, "CUDA assembled Jacobi mapping: thread (reference/default) or componentGroup (experimental eight lanes per cell); CPU row arithmetic is unchanged");
            config.field_section(&T::matrixStorage, "matrixStorage", "Independent matrix-table and native sparse-index formats; no hot-path format conversion");
            DNDS_FIELD(preconditioner, "Fixed sgs, zero-started jacobi, rank-local ilu/amg or single-device amgx for GMRES; amgx requires assembled CUDA storage; unused by stationary methods");
            DNDS_FIELD(stopping, "residual uses tolerance checks; fixedCount executes exactly iterations for SGS/ILU, omits true-residual reporting and checks the final update is finite; tolerances are ignored");
            DNDS_FIELD(componentScaling, "GMRES metric: none or meanState (Euler volume-averaged absolute conservative magnitudes with a common momentum scale and kinetic energy scale; requires a compressible flow5 block)");
            DNDS_FIELD(iterations, "Maximum linear iterations per nonlinear correction");
            DNDS_FIELD(residualCheckInterval, "Observe stationary residual stopping every N iterations and at the final iteration; GMRES checks its convergence estimate at this cadence, with mandatory restart/breakdown checks and unchanged Arnoldi products");
            DNDS_FIELD(subspace, "Restarted GMRES subspace size");
            DNDS_FIELD(relativeTolerance, "Relative true-residual tolerance");
            DNDS_FIELD(absoluteTolerance, "Euclidean tolerance on the cell-integrated true residual; zero disables the absolute cutoff, useful for small physical volumes");
        }
    };
    struct ImplicitSGSSettings
    {
        int sweeps = 1;
        bool exchangeBetweenSweeps = false;
        DNDS_DECLARE_CONFIG(ImplicitSGSSettings)
        {
            DNDS_FIELD(sweeps, "Fixed number of zero-started SGS sweeps per GMRES preconditioner application");
            DNDS_FIELD(exchangeBetweenSweeps, "Expose a forward-halo exchange between the lower and upper SGS scans");
        }
    };
    struct ImplicitILUSettings
    {
        int fill = 0;
        int preconditionerCorrections = 1;
        bool coreFirst = true;
        std::string ordering = "natural";
        DNDS_DECLARE_CONFIG(ImplicitILUSettings)
        {
            DNDS_FIELD(fill, "Local ILU stencil expansion 0..5, or -1 for complete LU");
            DNDS_FIELD(preconditionerCorrections, "Fixed zero-started ILU defect corrections per GMRES preconditioner call; corrections after the first exchange the iterate halo. Stationary ILU instead uses linear.iterations");
            DNDS_FIELD(coreFirst, "Order core before dependent cells before symbolic fill");
            DNDS_FIELD(ordering, "Rank-local factor ordering: natural, rcm (CorrectRCM), boostRcm, boostMmd, or metis (METIS_NodeND), followed by optional stable core grouping; does not reorder mesh/DOFs");
        }
    };
    struct ImplicitPositivitySettings
    {
        std::string rhsFPPMode = "rhs";
        std::string rhsFPPReduction = "cell";
        real rhsFPPScale = 1, rhsFPPRelax = .5, incrementRelax = 1;
        int compressionPower = 1;
        DNDS_DECLARE_CONFIG(ImplicitPositivitySettings)
        {
            DNDS_FIELD(rhsFPPMode, "RHS forecasted positivity preserving: none, rhs (scale solve defect), or dTau (shrink pseudo-step); active only with numerics.positivity");
            DNDS_FIELD(rhsFPPReduction, "RHS-FPP factor scope: cell keeps local alpha; minimumLimited applies domain minimum only to alpha<1 cells; minimumAll applies it everywhere");
            DNDS_FIELD(rhsFPPScale, "Euler RHS-FPP trial increment multiplier");
            DNDS_FIELD(rhsFPPRelax, "Euler RHS/dTau density and energy relaxation in (0,1]");
            DNDS_FIELD(incrementRelax, "Euler accepted-correction relaxation in (0,1]");
            DNDS_FIELD(compressionPower, "Positive integer exponent multiplier in Euler alpha compression");
        }
    };
    /// Partial solver controls are merged into the domain implicit defaults
    /// once, before constructing a coarse smoother. They cannot alter physics,
    /// the hierarchy or the finest convergence policy.
    inline Json MultigridSmootherSchema()
    {
        return {{"type", "object"}, {"additionalProperties", false}, {"properties", {{"diagonal", {{"type", "string"}}}, {"jacobianAction", {{"type", "string"}}}, {"roeDissipation", {{"type", "boolean"}}}, {"pseudoCFL", {{"type", "number"}}}, {"maxPseudoCFL", {{"type", "number"}}}, {"relaxation", {{"type", "number"}}}, {"ransRelaxation", {{"type", "number"}}}, {"linear", ImplicitLinearSettings::schema()}, {"sgs", ImplicitSGSSettings::schema()}, {"ilu", ImplicitILUSettings::schema()}, {"positivity", ImplicitPositivitySettings::schema()}}}};
    }
    struct MultigridLevelSettings
    {
        index preSmooth = -1, postSmooth = -1;
        Json solver = Json::object();
        DNDS_DECLARE_CONFIG(MultigridLevelSettings)
        {
            DNDS_FIELD(preSmooth, "Coarse nonlinear corrections before descent; -1 inherits preSmooth, or coarseSmooth at the bottom");
            DNDS_FIELD(postSmooth, "Corrections after ascent; -1 inherits postSmooth, or zero at the bottom; bottom uses their sum");
            config.field_json_schema(&T::solver, "solver", "Partial independent smoother controls; unspecified fields inherit domain implicit defaults", MultigridSmootherSchema);
        }
    };
    struct PolynomialMultigridSettings
    {
        bool scratchPool = false;
        int levels = 0;
        index cycles = 50, preSmooth = 1, postSmooth = 1, coarseSmooth = 4;
        real damping = 1;
        bool reuseCoarseRate = true;
        /// Match Euler's omission of coarse RHS/dTau PP by default.
        /// Reconstruction/increment PP remain independently active.
        bool coarseRHSFPP = false;
        bool coarseGradientBarth = true, coarseGradientPositivity = true;
        std::string coarseGradientLimiter;
        std::vector<index> updateComponents;
        std::map<std::string, MultigridLevelSettings> coarseLevelSettings;
        DNDS_DECLARE_CONFIG(PolynomialMultigridSettings)
        {
            DNDS_FIELD(levels, "0 disables pMG; 1 adds direct-gradient O2; 2 also adds first-order convection, retaining viscosity");
            DNDS_FIELD(cycles, "Maximum FAS V-cycles per physical stage");
            DNDS_FIELD(preSmooth, "Bounded nonlinear corrections before restriction");
            DNDS_FIELD(postSmooth, "Bounded nonlinear corrections after prolongation");
            DNDS_FIELD(coarseSmooth, "Bounded nonlinear corrections at the coarsest level");
            DNDS_FIELD(scratchPool, "Reserve four ghost-capable DoF scratch slots for synchronous pMG values/residuals/corrections; keep parent sources/references and solver/reconstruction workspaces independent");
            DNDS_FIELD(reuseCoarseRate, "Reuse a version-validated direct-gradient coarse tau rate for its first correction; independent of finest measured-rate reuse");
            DNDS_FIELD(coarseGradientBarth, "Apply componentwise Barth limiting to coarse physical gradients when coarseGradientLimiter is empty");
            DNDS_FIELD(coarseGradientLimiter, "Coarse physical slope limiter: none, Barth, WBAP, WBAP_Barth, or empty to use coarseGradientBarth");
            DNDS_FIELD(coarseGradientPositivity, "Apply positivity limiting to the P1 and P0 physical gradients for compressible flow");
            DNDS_FIELD(coarseRHSFPP, "Opt in to RHS/dTau positivity limiting on coarse levels; default false forces coarse rhsFPPMode=none after level overrides, matching Euler. Reconstruction and increment PP remain unchanged");
            config.field_map_of<MultigridLevelSettings>(&T::coarseLevelSettings, "coarseLevelSettings", "Independent coarse-level controls keyed by 1 or 2; finest uses domain implicit and the common pre/post counts");
            DNDS_FIELD(damping, "Physical coarse-correction multiplier in (0,1]");
            DNDS_FIELD(updateComponents, "Distinct logical equation indices updated by pMG; empty updates all. Other means remain frozen; finest convergence still uses residualComponents");
        }
    };
    /// One term in an ordered residual test. Missing tolerances follow the
    /// live implicit controls, including any per-stage overrides.
    struct ResidualCondition
    {
        std::string combine = "and";
        std::vector<std::string> components;
        std::optional<real> relativeTolerance, absoluteTolerance;
        DNDS_DECLARE_CONFIG(ResidualCondition)
        {
            DNDS_FIELD(combine, "Connector to the preceding result in list order. Choose 'and' or 'or'. The first term uses 'and'.");
            DNDS_FIELD(components, "Nonempty list of distinct component names. All components in the term must pass.");
            config.field_optional(&T::relativeTolerance, "relativeTolerance", "Relative tolerance or null to inherit the implicit value");
            config.field_optional(&T::absoluteTolerance, "absoluteTolerance", "Absolute tolerance or null to inherit the implicit value");
        }
    };
    struct ImplicitSettings
    {
        std::string diagonal = "entries", jacobianAction = "assembled";
        std::string sourceJacobianMode = "center";
        std::string boundaryJacobian = "physical";
        std::string updatePolicy = "auto";
        index iterations = 100, minIterations = 1;
        index consoleInterval = 0;
        real relativeTolerance = 1e-8, absoluteTolerance = 1e-11;
        real algebraicRateTolerance = 1e-8;
        real algebraicRateRelativeTolerance = 0;
        int normOrder = 2;
        std::string residualReference = "stepRunningMaximum";
        std::vector<std::string> residualComponents{"auto"};
        std::vector<ResidualCondition> convergenceConditions;
        /// A mapped or explicit initial rate has no stage reference yet.
        real AlgebraicRateRatio(real rms, std::optional<real> reference = {}) const;
        std::vector<std::string> ResolveResidualComponents(bool acm) const
        {
            if (residualComponents != std::vector<std::string>{"auto"})
                return residualComponents;
            return acm ? std::vector<std::string>{"u", "v", "w", "p"} : std::vector<std::string>{"rho"};
        }
        real pseudoCFL = 10, maxPseudoCFL = 1e4, pseudoGrowth = 1.3, relaxation = 1, ransRelaxation = 1;
        index pseudoGrowthStart = 0;
        int nIterCellSmoothScale = 15;
        bool roeDissipation = false, collectiveChecks = true;
        bool requireConvergedReconstruction = false;
        bool immediateNumericalChecks = false;
        bool rejectUnconvergedStages = false;
        ImplicitLinearSettings linear;
        ImplicitSGSSettings sgs;
        ImplicitILUSettings ilu;
        ImplicitPositivitySettings positivity;
        PolynomialMultigridSettings multigrid;
        void Validate() const;
        /// Recheck mutable controls and inherited coarse limits. The equation
        /// layout and immutable component selection were admitted at setup.
        void ValidateLiveControls() const { ValidateControls(std::nullopt); }
        /// Resolve one coarse smoother by merging its partial solver settings
        /// into domain defaults and validating the resulting typed controls.
        /// The returned settings disable recursive multigrid. Level 1 is O2.
        ImplicitSettings ResolveCoarseLevel(index level) const;
        /// Operator-level validation after resolving an equation's dimension.
        /// Configuration checks name syntax first; material setup resolves
        /// component names against the actual equation schema before execution.
        void ValidateComponents(index components) const;
        DNDS_DECLARE_CONFIG(ImplicitSettings)
        {
            DNDS_FIELD(diagonal, "entries or full block diagonal storage");
            DNDS_FIELD(jacobianAction, "assembled (canonical) or directEvaluated off-diagonal Ax; semiMatrixFree is a compatibility spelling. Diagonal blocks and ILU factors remain explicit");
            DNDS_FIELD(sourceJacobianMode, "center: retained one-point mean source linearization; rhsQuadrature: opt-in variational source derivatives at the RHS source quadrature");
            DNDS_FIELD(boundaryJacobian, "Physical or Euler spectral-only boundary linearization for ACM and compressible scalar dissipation. Compressible Roe retains its own boundary linearization");
            DNDS_FIELD(updatePolicy, "Registered update policy name; auto resolves singleStageImplicit or ditrSequential2Stage from the time method");
            DNDS_FIELD(iterations, "Maximum nonlinear corrections per physical stage");
            DNDS_FIELD(minIterations, "Minimum corrections before accepting a stage");
            DNDS_FIELD(consoleInterval, "Rank-zero nonlinear residual/VR progress interval; zero disables it");
            DNDS_FIELD(relativeTolerance, "Selected-component stage residual tolerance relative to its configured reference");
            DNDS_FIELD(absoluteTolerance, "Absolute component residual tolerance. ACM defaults to zero.");
            DNDS_FIELD(algebraicRateTolerance, "Absolute spatial continuity RMS limit. ACM defaults to zero, including at the initial state.");
            DNDS_FIELD(algebraicRateRelativeTolerance, "Fraction of the running maximum of each stage's continuity RMS. ACM defaults to 0.1 unless an absolute limit is supplied.");
            DNDS_FIELD(normOrder, "Volume-integrated residual norm order: 1 or 2");
            DNDS_FIELD(residualReference, "Per-component reference: stepRunningMaximum (default) carries maxima across implicit stages of the current step attempt; runningMaximum resets at each stage; initial uses the first observation in each stage");
            DNDS_FIELD(residualComponents, "Default convergence components. auto resolves to density for compressible flow or u,v,w,p for ACM. Empty selects all.");
            config.field_array_of<ResidualCondition>(&T::convergenceConditions, "convergenceConditions", "Ordered component tests replacing residualComponents when nonempty. Stage continuity and reconstruction are checked independently.");
            DNDS_FIELD(pseudoCFL, "Initial local pseudo-time CFL for each stage");
            DNDS_FIELD(maxPseudoCFL, "Maximum pseudo-time CFL");
            DNDS_FIELD(pseudoGrowth, "CFL growth factor after each nonlinear correction");
            DNDS_FIELD(pseudoGrowthStart, "First completed nonlinear correction after which CFL grows; zero starts with the first correction");
            DNDS_FIELD(nIterCellSmoothScale, "Euler geometric pseudo-time smoothing passes at FV setup; zero disables it");
            DNDS_FIELD(ransRelaxation, "Additional implicit RANS increment multiplier in (0,1], applied before scalar repair");
            DNDS_FIELD(relaxation, "Multiplier on each computed correction in (0,1]");
            DNDS_FIELD(roeDissipation, "Use full equation-owned characteristic dissipation; requires block diagonal");
            DNDS_FIELD(collectiveChecks, "Optional solver and halo agreements. Simulation defaults to local checks. Explicit false overrides halo audit and collective transfer requests. Required protocol and numerical decisions remain collective");
            DNDS_FIELD(immediateNumericalChecks, "Observe numerical status immediately inside fixed-work nonlinear updates for diagnosis");
            DNDS_FIELD(requireConvergedReconstruction, "Require the requested VR tolerance as well as the mean equation target; false preserves Euler-style fixed-sweep acceptance");
            DNDS_FIELD(rejectUnconvergedStages, "Reject a finite admissible stage or coupled DITR solve at its iteration cap; false advances the final iterate like Euler while retaining an unconverged report");
            config.field_section(&T::linear, "linear", "Linear solve controls");
            config.field_section(&T::sgs, "sgs", "Symmetric relaxation controls");
            config.field_section(&T::ilu, "ilu", "Rank-local factorization controls");
            config.field_section(&T::positivity, "positivity", "Euler-derived implicit PP controls");
            config.field_section(&T::multigrid, "multigrid", "Same-cell polynomial FAS hierarchy");
        }

    private:
        friend class SimulationConfig;
        /// Before mixture setup only component-independent controls can be checked.
        void ValidateControls(std::optional<index> components) const;
        ImplicitSettings ResolveCoarseControls(index level, std::optional<index> components) const;
    };
    struct BoxInitializer
    {
        real x0 = 0, x1 = 0, y0 = 0, y1 = 0, z0 = 0, z1 = 0;
        Json v = nullptr;
        DNDS_DECLARE_CONFIG(BoxInitializer)
        {
            DNDS_FIELD(x0, "Strict lower x bound in ground-frame code coordinates");
            DNDS_FIELD(x1, "Strict upper x bound");
            DNDS_FIELD(y0, "Strict lower y bound");
            DNDS_FIELD(y1, "Strict upper y bound");
            DNDS_FIELD(z0, "Strict lower z bound, including for 2D geometry");
            DNDS_FIELD(z1, "Strict upper z bound");
            config.field_json_schema(&T::v, "v", "Required complete physical state", Physics::StateInput::Schema);
        }
    };
    struct PlaneInitializer
    {
        real a = 0, b = 0, c = 0, h = 0;
        Json v = nullptr;
        DNDS_DECLARE_CONFIG(PlaneInitializer)
        {
            DNDS_FIELD(a, "x coefficient in a*x+b*y+c*z+h>0, ground-frame code coordinates");
            DNDS_FIELD(b, "y coefficient");
            DNDS_FIELD(c, "z coefficient");
            DNDS_FIELD(h, "Additive plane offset, preserving Euler implementation sign");
            config.field_json_schema(&T::v, "v", "Required complete physical state", Physics::StateInput::Schema);
        }
    };
    struct ExprtkInitializer
    {
        std::vector<std::string> exprs;
        std::string stateType = "primRhoP";
        DNDS_DECLARE_CONFIG(ExprtkInitializer)
        {
            DNDS_FIELD(exprs, "Ordered program lines; x[3], t, iCell, inRegion, UExprtk; return zero");
            DNDS_FIELD(stateType, "Euler state input type, optionally physical _phy units");
        }
    };
    struct InitialFieldSettings
    {
        /// Volume quadrature order used to conservatively average programmed
        /// point states into cell means. Six preserves the historical path.
        int integrationOrder = 6;
        std::vector<BoxInitializer> boxInitializers;
        std::vector<PlaneInitializer> planeInitializers;
        std::vector<ExprtkInitializer> exprtkInitializers;
        bool Empty() const { return boxInitializers.empty() && planeInitializers.empty() && exprtkInitializers.empty(); }
        DNDS_DECLARE_CONFIG(InitialFieldSettings)
        {
            DNDS_FIELD(integrationOrder, "Cell-average quadrature order in [0,6]; default 6 preserves the historical initialization");
            config.field_array_of<BoxInitializer>(&T::boxInitializers, "boxInitializers", "Ordered quadrature-point overrides; later matches win");
            config.field_array_of<PlaneInitializer>(&T::planeInitializers, "planeInitializers", "Applied after boxes, in list order");
            config.field_array_of<ExprtkInitializer>(&T::exprtkInitializers, "exprtkInitializers", "Applied after planes; inRegion selects the updated point state");
        }
    };
    struct StatisticsSettings
    {
        bool enabled = false, volume = true, boundary = true, resetOnRestart = false;
        bool includeInVisualization = true;
        std::string method = "exponential", weighting = "favre";
        real startTime = 0;
        std::optional<real> timeScale, endTime;

        void Validate(bool steady) const;
        DNDS_DECLARE_CONFIG(StatisticsSettings)
        {
            DNDS_FIELD(enabled, "Record accepted transient steps on a fixed mesh and hole mask.");
            DNDS_FIELD(method, "Exponential forgetting or cumulative physical-time averaging.", DNDS::Config::enum_values({"exponential", "cumulative"}));
            config.field_optional(&T::timeScale, "timeScale", "Required positive physical decay time for exponential averaging.");
            DNDS_FIELD(weighting, "Compressible velocity, temperature and covariance weighting. ACM always uses Reynolds.", DNDS::Config::enum_values({"favre", "reynolds"}));
            DNDS_FIELD(startTime, "Physical time at which sampling starts.");
            config.field_optional(&T::endTime, "endTime", "Exclusive upper time bound. Null samples through the end of the run.");
            DNDS_FIELD(volume, "Record cell moments and boundary parent pressure. Disable for boundary flux statistics alone.");
            DNDS_FIELD(boundary, "Record separate physical boundary-face flux and traction moments.");
            DNDS_FIELD(includeInVisualization, "Include recorded cell and boundary statistics in VTKHDF. Checkpoint storage is independent.");
            DNDS_FIELD(resetOnRestart, "Discard archived statistics on restart and begin a new window.");
        }
    };

    struct DomainSettings
    {
        EquationSettings equation;
        BodyForcingSettings bodyForcing;
        ImmersedWallSettings immersedWall;
        ExecutionSettings execution;
        MeshSettings mesh;
        RigidMotionSettings motion;
        NumericsSettings numerics;
        ImplicitSettings implicit;
        std::array<real, 5> initialPrimitive{1, 0, 0, 0, 1};
        Json initialState = nullptr, referenceState = nullptr;
        std::map<std::string, real> initialMassFractions;
        std::map<std::string, real> initialRANS;
        real initialTemperature = 0;
        FlowProfileSettings initialProfile;
        InitialFieldSettings initialField;
        std::map<std::string, BoundarySettings> boundaries;
        /// Resolved from global output controls by the Simulation frontend.
        bool boundaryFacialFluxes = false;
        /// Resolved by SimulationConfig. The simulation owns the combined solver.
        bool rankLocalLinear = false;
        /// Derived placement policy. Independent matrices share a phase
        /// controller but never acquire cross-domain Jacobian entries.
        bool coordinatedLinear = false;
        StatisticsSettings statistics;
        /// Simulation alone resolves the pressure datum of connected ACM domains.
        bool connectedPressure = false;
        /// Resolved for every participating domain, including the fixed background.
        bool movingOverset = false;
        bool checkpointFullMesh = false, restartCheckCoordinates = true, visualizationSharedMesh = true;
        bool visualizationIncludeHoles = false;
        index visualizationChunkSize = 0;
        bool visualizationBitshuffleLZ4 = false;
        std::string visualizationCompression = "none";
        int visualizationCompressionLevel = 1;
        /// Resolved by pMG. Direct gradients otherwise follow numerics.positivity.
        std::optional<bool> coarseGradientPositivity;
        bool GradientPositivity() const { return coarseGradientPositivity.value_or(numerics.positivity); }
        bool PreparedP1Positivity() const
        {
            return numerics.limiter == "LVR" ? numerics.limitedVR.o2ReferenceUsePP : GradientPositivity();
        }
        /// Extra halo audits are opt-in and respect the umbrella check switch.
        bool CheckTransferBatch() const { return implicit.collectiveChecks && execution.transferPreflight == "collective"; }
        bool CheckHaloFreshness() const { return execution.haloFreshnessChecks && implicit.collectiveChecks; }
        DNDS_DECLARE_CONFIG(DomainSettings)
        {
            config.field_section(&T::equation, "equation", "Equation and constitutive laws");
            config.field_section(&T::immersedWall, "immersedWall", "Immersed body on a stationary Cartesian mesh");
            config.field_section(&T::bodyForcing, "bodyForcing", "Optional static-solid cell-mean mechanical relaxation");
            config.field_section(&T::execution, "execution", "Explicit execution capabilities");
            config.field_section(&T::mesh, "mesh", "Mesh input");
            config.field_section(&T::motion, "motion", "Prescribed rigid frame and mesh velocity; absolute flow state in mesh axes");
            config.field_section(&T::numerics, "numerics", "Discrete operators");
            config.field_section(&T::implicit, "implicit", "Nonlinear CPU implicit stage controls");
            DNDS_FIELD(initialPrimitive, "Constant initial rho,u,v,w,p");
            config.field_json_schema(&T::initialState, "initialState", "Complete tagged initial state; null uses existing initial fields", Physics::StateInput::Schema);
            config.field_json_schema(&T::referenceState, "referenceState", "Complete physical reference state; never inferred from unit scales or initial values", Physics::StateInput::Schema);
            config.field_schema(&T::initialMassFractions, "initialMassFractions", "Initial species mass fractions; omitted last species receives the remainder", SpeciesMassFractionsSchema);
            config.field_schema(&T::initialRANS, "initialRANS", "Complete named conservative RANS initial values in code units", SpeciesMassFractionsSchema);
            DNDS_FIELD(initialTemperature, "Positive constant initial temperature overrides initialPrimitive pressure; zero uses pressure");
            config.field_section(&T::initialProfile, "initialProfile", "Quadrature-averaged initial physical field");
            config.field_section(&T::initialField, "initialField", "Ordered spatial overrides of a constant background; conservatively averaged at cell quadrature");
            config.field_map_of<BoundarySettings>(&T::boundaries, "boundaries", "Boundary-zone ID to condition");
        }
    };
    /// Cauchy's ordered reconstruction uses one logical core-first order under
    /// both overlap policies. Standalone CFV retains natural-order All support.
    /// Resolve before publishing root config and when constructing FV directly.
    DomainSettings ResolveSweepOrdering(DomainSettings settings);
    struct DITRTimeSettings
    {
        std::string variant = "U2R2";
        real fraction = .55, theta = .9146;
        /// Deprecated compatibility overrides, not a second iteration policy.
        /// Missing/null values inherit each domain's common implicit controls.
        std::optional<index> iterations, minIterations;
        std::optional<real> relativeTolerance, absoluteTolerance;
        index confirmations = 0;
        void Validate() const;
        ImplicitSettings ResolveControls(const ImplicitSettings &common) const;
        DNDS_DECLARE_CONFIG(DITRTimeSettings)
        {
            DNDS_FIELD(variant, "U2R2 or U2R1 interpolation; U2R1 is available for reaction-dominated stepping");
            DNDS_FIELD(fraction, "Intermediate time fraction; CPU positive-scale profile requires (0,2/3)");
            DNDS_FIELD(theta, "Positive H+theta*I intermediate-equation weight");
            DNDS_FIELD(confirmations, "Additional consecutive globally converged DITR rounds with refreshed traces, within the live nonlinear cap");
            config.field_optional(&T::iterations, "iterations", "Deprecated maximum-corrections override; null inherits implicit.iterations");
            config.field_optional(&T::minIterations, "minIterations", "Deprecated minimum paired-corrections override; null inherits implicit.minIterations");
            config.field_optional(&T::relativeTolerance, "relativeTolerance", "Deprecated I+H relative-target override; null inherits implicit.relativeTolerance");
            config.field_optional(&T::absoluteTolerance, "absoluteTolerance", "Deprecated I+H absolute-target override; null inherits implicit.absoluteTolerance");
        }
    };
    struct PhysicalTimePositivitySettings
    {
        bool enabled = false;
        real relax = .8, scale = 1, increaseLimit = 2;
        void Validate() const;
        DNDS_DECLARE_CONFIG(PhysicalTimePositivitySettings)
        {
            DNDS_FIELD(enabled, "Euler physical dt PP bound from a zero-reconstruction trial before time-equation preparation");
            DNDS_FIELD(relax, "Euler density/internal-energy relaxation in (0,1]");
            DNDS_FIELD(scale, "Positive trial-increment multiplier dtPPLimitScale");
            DNDS_FIELD(increaseLimit, "Maximum timestep growth from the last accepted positive step; at least one");
        }
    };
    struct TimeSettings
    {
        std::string method = "ssprk3";
        std::string sourceSplitting = "coupled";
        bool steady = false, partitionMeshOnly = false;
        real dt = 1e-3;
        index steps = 1;
        real tEnd = 0;
        /// Compatibility input only. Resolution copies a nonnegative value to
        /// tEnd and rewrites the resolved root; native code uses tEnd.
        real finalTime = -1;
        real cfl = 0, wallSeconds = 0;
        real steadyTolerance = 0;
        index steadyMinSteps = 100;
        int maxRetries = 0;
        bool exactReconstructionRollback = false;
        DITRTimeSettings ditr;
        PhysicalTimePositivitySettings positivity;
        Physics::Chemistry::ReactorStepSettings reactor;
        void ValidateSourceIntegration() const
        {
            DNDS_check_throw_info(sourceSplitting == "coupled" || sourceSplitting == "strang", "unknown chemical source splitting method");
            DNDS_check_throw_info(sourceSplitting != "strang" || !steady, "Strang source splitting requires physical transient time");
            DNDS_check_throw_info(sourceSplitting != "strang" || method != "bdf2", "Strang source splitting only supports single-step time methods (multistep BDF2 is forbidden)");
            reactor.Validate();
        }
        DNDS_DECLARE_CONFIG(TimeSettings)
        {
            DNDS_FIELD(method, "Coordinated physical-time method");
            DNDS_FIELD(sourceSplitting, "Chemical source integration: coupled, or strang constant-volume half-steps around source-free transport; inert domains are unchanged");
            DNDS_FIELD(partitionMeshOnly, "Write distributed H5 meshes in their input frame and exit before solver setup");
            DNDS_FIELD(steady, "Euler steady override: BDF1 infinite-dt limit, one outer solve and frozen physical time");
            DNDS_FIELD(dt, "Fixed positive physical timestep");
            DNDS_FIELD(steps, "Nonnegative accepted step target");
            DNDS_FIELD(tEnd, "Positive physical-time target; zero uses the step target");
            DNDS_FIELD(finalTime, "Deprecated alias for tEnd; leave at -1 in new inputs");
            DNDS_FIELD(cfl, "Positive CFL enables adaptive global stepping, capped by dt");
            DNDS_FIELD(wallSeconds, "Collective graceful wall stop; zero disables it");
            DNDS_FIELD(exactReconstructionRollback, "Preserve the accepted VR guess and LVR history for a rejected whole-step retry; otherwise retry with cold reconstruction");
            DNDS_FIELD(maxRetries, "C++ frontend maximum whole-step dt halvings after rejection; zero reports failure. Direct/Python callers own retries");
            DNDS_FIELD(steadyTolerance, "Relative accepted-state residual target; zero means physical transient");
            DNDS_FIELD(steadyMinSteps, "Minimum accepted steps before a steady stop");
            config.field_section(&T::ditr, "ditr", "Coupled U2R2/U2R1 time equations");
            config.field_section(&T::positivity, "positivity", "Euler physical timestep positivity/growth policy");
            config.field_section(&T::reactor, "reactor", "Existing Euler constant-volume source-step controls");
        }
    };
    struct ImplicitOutputSettings
    {
        bool exactCheckpoint = false;
        index consoleInterval = 1;
        index historyInterval = 1;
        index checkpointInterval = 0;
        index visualizationInterval = -1;
        index immersedWallInterval = 0;
        DNDS_DECLARE_CONFIG(ImplicitOutputSettings)
        {
            DNDS_FIELD(consoleInterval, "Nonlinear iteration console cadence; zero suppresses ordinary iteration lines");
            DNDS_FIELD(historyInterval, "Nonlinear iteration CSV cadence; stage/step end rows are unconditional");
            DNDS_FIELD(checkpointInterval, "Restartable nonlinear-iteration checkpoint cadence; zero disables it");
            DNDS_FIELD(exactCheckpoint, "Save the active nonlinear solve for exact continuation. By default save only the current iterate as fresh initial data at its stage time.");
            DNDS_FIELD(visualizationInterval, "Nonlinear-iteration visualization cadence; -1 inherits checkpointInterval and zero disables it");
            DNDS_FIELD(immersedWallInterval, "Physical immersed-wall output every N nonlinear iterations. Zero disables it independently of accepted-step output.");
        }
    };
    struct DiagnosticOutputSettings
    {
        bool allocations = true;
        index allocationWarmupSteps = -5;
        bool perRank = false;
        std::string level = "info";
        index maxBytes = 64 * 1024 * 1024;
        index rotatedFiles = 3;
        DNDS_DECLARE_CONFIG(DiagnosticOutputSettings)
        {
            DNDS_FIELD(allocations, "Track Runtime allocations from simulation setup and write rank-local memory reports after warm-up and at final output");
            DNDS_FIELD(allocationWarmupSteps, "Negative -N reports after N completed nonlinear updates (default -5) or the first explicit step; zero reports at output initialization; positive values select an accepted step");
            DNDS_FIELD(perRank, "Write one rotating operational diagnostic file per global rank");
            DNDS_FIELD(level, "Operational diagnostic level: trace, debug, info, warn, error, critical or off");
            DNDS_FIELD(maxBytes, "Per-rank diagnostic rotation size in bytes");
            DNDS_FIELD(rotatedFiles, "Number of rotated per-rank diagnostic files retained");
        }
    };
    /// A completed time step or a completed nonlinear update within a step.
    struct OutputSnapshotLocation
    {
        index step = 0, stage = -1, iteration = -1;

        DNDS_DECLARE_CONFIG(OutputSnapshotLocation)
        {
            DNDS_FIELD(step, "One-based simulation step");
            DNDS_FIELD(stage, "Zero-based implicit stage; -1 selects an accepted step");
            DNDS_FIELD(iteration, "One-based completed nonlinear update; -1 selects an accepted step");
        }
    };
    struct ControlSettings
    {
        bool enabled = true;
        std::string host = "127.0.0.1";
        int port = 53000;
        int portScanCount = 100;
        bool registerRun = true;
        std::string registryDir;
        DNDS_DECLARE_CONFIG(ControlSettings)
        {
            DNDS_FIELD(enabled, "Enable embedded rank-0 HTTP query and live steering server (non-fatal if bind fails)");
            DNDS_FIELD(host, "Bind address for the embedded HTTP control server; loopback 127.0.0.1 by default");
            DNDS_FIELD(port, "First port to try during auto-discovery (default 53000; zero selects an OS ephemeral port)");
            DNDS_FIELD(portScanCount, "Number of sequential ports to try from port before ephemeral fallback");
            DNDS_FIELD(registerRun, "Write a run-discovery entry into the user run registry while active");
            DNDS_FIELD(registryDir, "Override run-registry directory; empty uses DNDS_RUN_REGISTRY_DIR or ~/.dndsr/runs");
        }
    };
    struct OutputSettings
    {
        std::string prefix = "cauchy";
        /// Deprecated compatibility alias. A nonnegative value is resolved to
        /// checkpointInterval before execution.
        index interval = -1;
        index checkpointInterval = 1;
        index visualizationInterval = -1;
        bool immersedWall = false;
        std::vector<OutputSnapshotLocation> checkpointSnapshots;
        std::vector<OutputSnapshotLocation> visualizationSnapshots;
        real checkpointTimeInterval = 0;
        real visualizationTimeInterval = -1;
        real endpointSnapRelativeTolerance = smallReal;
        index consoleInterval = 1;
        index historyInterval = 1;
        index historySegmentRows = 10000;
        int historyPrecision = 10;
        bool historyStateBounds = true;
        std::string consoleColor = "auto", consoleBold = "auto";
        bool eventLog = true;
        int hdfDeflateLevel = 0;
        index hdfChunkSize = 0;
        bool hdfBitshuffleLZ4 = false;
        std::string hdfCompression = "auto";
        int hdfCompressionLevel = 1;
        int checkpointHdfDeflateLevel = 0;
        index checkpointHdfChunkSize = 0;
        bool checkpointHdfBitshuffleLZ4 = false;
        std::string checkpointHdfCompression = "auto";
        int checkpointHdfCompressionLevel = 1;
        bool boundaryFacialFluxes = false;
        bool checkpointReconstruction = false;
        bool checkpointFullMesh = false;
        bool finalSnapshot = true;
        bool restartCheckCoordinates = true;
        bool visualizationSharedMesh = true;
        bool visualizationIncludeHoles = false;
        bool asynchronous = false;
        std::vector<int> forceZones;
        ImplicitOutputSettings implicit;
        DiagnosticOutputSettings diagnostics;
        StatisticsSettings statistics;
        ControlSettings control;
        DNDS_DECLARE_CONFIG(OutputSettings)
        {
            DNDS_FIELD(prefix, "Output file prefix");
            DNDS_FIELD(interval, "Deprecated alias for checkpointInterval; leave at -1 in new inputs");
            DNDS_FIELD(checkpointInterval, "Accepted-step checkpoint cadence; zero disables periodic checkpoints");
            DNDS_FIELD(visualizationInterval, "Accepted-step visualization cadence; -1 inherits checkpointInterval and zero disables it");
            DNDS_FIELD(immersedWall, "Include physical immersed surface loads in accepted visualizations as a separate _ibm.vtkhdf file.");
            config.field_array_of<OutputSnapshotLocation>(&T::checkpointSnapshots, "checkpointSnapshots", "Extra checkpoint locations independent of periodic cadence");
            config.field_array_of<OutputSnapshotLocation>(&T::visualizationSnapshots, "visualizationSnapshots", "Extra visualization locations independent of periodic cadence");
            DNDS_FIELD(checkpointTimeInterval, "Physical-time checkpoint cadence; zero disables it");
            DNDS_FIELD(visualizationTimeInterval, "Physical-time visualization cadence; -1 inherits checkpointTimeInterval and zero disables it");
            DNDS_FIELD(endpointSnapRelativeTolerance, "Relative dt tolerance for snapping physical steps to output times; Euler default is 1e-10");
            DNDS_FIELD(consoleInterval, "Accepted-step console cadence; zero suppresses ordinary step lines");
            DNDS_FIELD(historyInterval, "Accepted-step CSV cadence; final step rows remain unconditional");
            DNDS_FIELD(historySegmentRows, "Maximum history rows per CSV segment; each segment has the same header");
            DNDS_FIELD(historyPrecision, "Scientific-notation digits after the decimal point for real CSV cells");
            DNDS_FIELD(historyStateBounds, "Record domain-wide min and max for every mean-state component at CSV history points; false preserves the old CSV header");
            DNDS_FIELD(consoleColor, "Console color policy: auto, always or never");
            DNDS_FIELD(consoleBold, "Console emphasis policy, independent of color: auto, always or never");
            DNDS_FIELD(eventLog, "Write plain-text rotating events-rank<N>.log alongside ordinary CLI progress by default; no tee is needed. Uses diagnostics rotation limits");
            DNDS_FIELD(boundaryFacialFluxes, "Write observed face-averaged numerical flux and tangential force in boundary VTKHDF");
            DNDS_FIELD(hdfDeflateLevel, "VTKHDF gzip level 0..9. A positive level with omitted hdfChunkSize selects 65536 rows per chunk");
            DNDS_FIELD(hdfBitshuffleLZ4, "Use Bitshuffle + LZ4 for VTKHDF with hdfDeflateLevel=0. Omitted hdfChunkSize selects 65536 rows");
            DNDS_FIELD(hdfCompression, "VTKHDF filter. Auto prefers Zstandard, then Bitshuffle + LZ4, then contiguous storage", DNDS::Config::enum_values({"auto", "none", "deflate", "bitshuffleLZ4", "zstd"}));
            DNDS_FIELD(hdfCompressionLevel, "Level for named VTKHDF deflate (1..9) or Zstandard (1..22)", DNDS::Config::range(1, 22));
            DNDS_FIELD(hdfChunkSize, "VTKHDF chunk length in dataset rows, clamped to each dataset extent. Zero selects contiguous storage without a filter. Omitted with compression selects 65536");
            DNDS_FIELD(checkpointHdfDeflateLevel, "Legacy checkpoint gzip level 0..9. A positive level overrides auto and selects 65536 elements when checkpointHdfChunkSize is omitted");
            DNDS_FIELD(checkpointHdfBitshuffleLZ4, "Use Bitshuffle + LZ4 for checkpoints. Requires checkpointHdfChunkSize > 0 and checkpointHdfDeflateLevel=0");
            DNDS_FIELD(checkpointHdfCompression, "Checkpoint HDF5 filter. Auto prefers Zstandard, then Bitshuffle + LZ4, then contiguous storage", DNDS::Config::enum_values({"auto", "none", "deflate", "bitshuffleLZ4", "zstd"}));
            DNDS_FIELD(checkpointHdfCompressionLevel, "Level for named checkpoint deflate (1..9) or Zstandard (1..22)", DNDS::Config::range(1, 22));
            DNDS_FIELD(checkpointHdfChunkSize, "Checkpoint chunk length in stored dataset elements. Zero selects contiguous uncompressed storage. Omitted with compression selects 65536. Runtime field payload elements are bytes");
            DNDS_FIELD(checkpointFullMesh, "Embed a complete native mesh archive in each checkpoint for independent mesh recovery");
            DNDS_FIELD(finalSnapshot, "Write the final checkpoint and visualization; false keeps histories, diagnostics and scheduled snapshots");
            DNDS_FIELD(restartCheckCoordinates, "Validate mesh coordinates on restart; topology and persistent IDs are always checked");
            DNDS_FIELD(visualizationSharedMesh, "Reference immutable shared VTKHDF topology and point files from field snapshots");
            DNDS_FIELD(visualizationIncludeHoles, "Show inactive material cells in visualization; false retains fields and marks holes hidden");
            DNDS_FIELD(checkpointReconstruction, "Store optional compatible polynomial warm guesses for exact finite-sweep continuation; default omits them");
            DNDS_FIELD(asynchronous, "Bounded background accepted-step and internal output with MPI_THREAD_MULTIPLE. Final output and shutdown drain the queue");
            DNDS_FIELD(forceZones, "Boundary zones on which pressure and viscous body force are integrated");
            config.field_section(&T::implicit, "implicit", "Nonlinear iteration history, console and internal artifact cadence");
            config.field_section(&T::statistics, "statistics", "Optional accepted-step temporal statistics.");
            config.field_section(&T::diagnostics, "diagnostics", "Operational logging sinks independent of scientific history");
            config.field_section(&T::control, "control", "Embedded rank-0 HTTP query and live steering endpoint");
        }
    };
    struct DomainConfig
    {
        DomainRankGroup placement;
        DomainSettings settings;
    };
    /// Directed point-interpolation connection. Configure two entries for a
    /// two-way interface. Zone IDs are scoped to their respective domains.
    struct InterfaceSettings
    {
        std::string donor, receiver, routing = "coarseBoxes";
        std::string refreshCadence = "stageFrozen";
        int donorZone = 0, receiverZone = 0, coarseBoxesPerRank = 4;
        real maxGap = 1e-8;
        DNDS_DECLARE_CONFIG(InterfaceSettings)
        {
            DNDS_FIELD(donor, "Donor domain name");
            DNDS_FIELD(receiver, "Receiver domain name");
            DNDS_FIELD(donorZone, "Selected donor boundary zone");
            DNDS_FIELD(receiverZone, "Interface receiver boundary zone");
            DNDS_FIELD(routing, "coarseBoxes or allGatherBoundary correctness baseline");
            DNDS_FIELD(refreshCadence,
                       "stageFrozen or nonlinearIteration value refresh policy");
            DNDS_FIELD(coarseBoxesPerRank, "Maximum coarse routing boxes per donor rank");
            DNDS_FIELD(maxGap, "Maximum physical point-to-surface projection distance");
        }
    };
    struct TreeForegroundSettings
    {
        std::string domain;
        std::vector<int> wallZones, farZones;
        Vector3 solidPoint{};
        real nodalDistanceError = 0;
        real motionRadius = 0, displacement = 0;
        std::vector<CartesianSizeRegionSettings> sizeRegions;
        std::vector<CartesianRegionSettings> sizingExclusions;
        real sizeMultiplier = 1, sizePadding = 0;
        std::string sizeField = "diameter";
        int averageMinPasses = 0;
        std::string wallDistanceSource = "required", wallDistanceArchive;
        DNDS_DECLARE_CONFIG(TreeForegroundSettings)
        {
            DNDS_FIELD(domain, "Unstructured body");
            config.field_array_of<CartesianSizeRegionSettings>(&T::sizeRegions, "sizeRegions", "BG refinement regions in the FG reference frame, posed at each accepted assembly");
            config.field_array_of<CartesianRegionSettings>(&T::sizingExclusions, "sizingExclusions", "Caller-certified interior regions in the FG reference frame. Suppress sizing only on fully contained boxes");
            DNDS_FIELD(motionRadius, "Radius about the reference center enclosing all FG and solid sites");
            DNDS_FIELD(displacement, "Fixed upper bound on rigid travel in one assembly interval");
            DNDS_FIELD(wallZones, "Closed wall enclosing the solid kernel point");
            DNDS_FIELD(farZones, "Exterior faces receiving background values");
            DNDS_FIELD(solidPoint, "Interior point visible from every wall facet");
            DNDS_FIELD(nodalDistanceError, "Additional absolute uncertainty in the supplied wall distances");
            DNDS_FIELD(wallDistanceSource, "Wall-bearing FG requires explicit preprocess or archive input",
                       Config::enum_values({"required", "preprocess", "archive"}));
            DNDS_FIELD(wallDistanceArchive, "Keyed material wall HDF5 sidecar. Required input in archive mode, optional output in preprocess mode");
            DNDS_FIELD(sizeMultiplier, "Positive multiplier on the material cell size for background refinement");
            DNDS_FIELD(sizePadding, "Extra physical padding beyond the certified interval displacement");
            DNDS_FIELD(averageMinPasses, "Synchronous conservative neighbor smoothing passes");
            DNDS_FIELD(sizeField, "P1 material length used by background refinement",
                       Config::enum_values({"diameter", "minimumChord", "volume", "maximumEdge"}));
        }
    };
    /// Optional fixed-time consistency experiment. Limits use the same
    /// code units as the admitted ACM state and spatial rate.
    struct OversetInitialRateSettings
    {
        std::string mode = "check";
        int traceSweeps = 1;
        bool checkEndpoint = false;
        int outerIterations = 3, krylovIterations = 80, subspace = 24;
        real velocityScale = .01, maxVelocity = .02, maxPressure = 1, maxMomentumRate = 1;
        DNDS_DECLARE_CONFIG(OversetInitialRateSettings)
        {
            DNDS_FIELD(mode, "Check only or attempt a bounded ACM correction before publication",
                       Config::enum_values({"check", "pressure", "coupled", "pressureThenCoupled"}));
            DNDS_FIELD(traceSweeps, "Reconstructed trace exchanges after the predictor at an ACM accepted or explicit initial state");
            DNDS_FIELD(checkEndpoint, "Recheck moving ACM continuity with the refreshed physical endpoint packet before committing the step");
            DNDS_FIELD(outerIterations, "Maximum nonlinear continuity corrections per policy");
            DNDS_FIELD(krylovIterations, "Pressure GMRES cap per linearization");
            DNDS_FIELD(subspace, "Restart dimension of the pressure solve");
            DNDS_FIELD(velocityScale, "Scale for a coupled correction from the change in momentum rate");
            DNDS_FIELD(maxVelocity, "Maximum absolute velocity component change");
            DNDS_FIELD(maxPressure, "Maximum pressure change in the admitted gauge");
            DNDS_FIELD(maxMomentumRate, "Maximum change in a spatial momentum rate component");
        }
    };

    struct TreeOversetSettings
    {
        std::string background, placement = "retain", foregroundPolicy = "B";
        std::vector<TreeForegroundSettings> foreground;
        int interfaceZone = 10001, exposedWallZone = 0;
        int transferOrder = 2;
        int backgroundMinActiveIntervals = 0;
        bool suppressCompetition = false, rejectRepeatedDeferral = true;
        std::optional<real> nextGapError;
        OversetInitialRateSettings initialRate;
        real motionInterval = 0;
        real overlap = 0, clearance = 0, loadTolerance = .1, localityTolerance = .2;
        bool forceCuts = false;
        bool forceIntervalCuts = false, foregroundSizing = true;
        DNDS_DECLARE_CONFIG(TreeOversetSettings)
        {
            DNDS_FIELD(background, "Cartesian background domain");
            config.field_section(&T::initialRate, "initialRate", "ACM explicit-start rate admission after remapping");
            config.field_array_of<TreeForegroundSettings>(&T::foreground, "foreground", "Ordered foreground domains");
            DNDS_FIELD(placement, "Initial ownership", Config::enum_values({"retain", "weightedSFC"}));
            DNDS_FIELD(forceCuts, "Force weighted cuts on initial assembly");
            DNDS_FIELD(forceIntervalCuts, "Force weighted cuts at each new mesh interval");
            DNDS_FIELD(foregroundSizing, "Use posed foreground cells in addition to analytical background sizing");
            DNDS_FIELD(foregroundPolicy, "Staircase A or repaired shared Q1 B", Config::enum_values({"A", "B"}));
            DNDS_FIELD(interfaceZone, "Positive synthetic zone for BG fluid receivers");
            DNDS_FIELD(exposedWallZone, "Physical wall BC for completely solid BG patches, zero rejects exposure");
            DNDS_FIELD(overlap, "Stationary BG collar width");
            DNDS_FIELD(transferOrder, "Positive quadrature order for activation and prolongation");
            DNDS_FIELD(backgroundMinActiveIntervals, "Minimum active BG lifetime before optional deactivation. Zero disables the hold.");
            DNDS_FIELD(motionInterval, "Physical duration of a fixed overset assembly, zero for stationary meshes");
            DNDS_FIELD(suppressCompetition, "Retain optional BG fluid near competing policy B foregrounds");
            config.field_optional(&T::nextGapError, "nextGapError", "Bound on the next distance difference error in mesh units, null assumes unknown");
            DNDS_FIELD(rejectRepeatedDeferral, "Reject a second consecutive deferral of the same foreground material cell");
            DNDS_FIELD(clearance, "Minimum separation between active foregrounds");
            DNDS_FIELD(loadTolerance, "Soft relative load trigger for joint cuts");
            DNDS_FIELD(localityTolerance, "Soft remote support trigger for joint cuts");
        }
    };
    struct ConfigOverride
    {
        std::string pointer;
        Json value;
    };
    struct ResolvedExecutionPlan
    {
        std::vector<std::string> kernels;
        /// Enumerate every unavailable branch before domain construction. A
        /// backend's presence alone does not imply its equation/BC kernels exist.
        static ResolvedExecutionPlan Resolve(const DomainConfig &domain);
    };
    /// Immutable resolved root. Profiles contain DomainSettings patches. Resolve
    /// schema defaults -> selected profiles -> root defaults -> domain overrides
    /// -> CLI JSON pointers. Provenance uses pointers into the expanded root.
    /// Runtime clocks/history/controller values never mutate configuration.
    class SimulationConfig
    {
        struct Data
        {
            Json root;
            std::map<std::string, std::string> provenance;
            std::vector<DomainConfig> domains;
            TimeSettings time;
            OutputSettings output;
            std::vector<InterfaceSettings> interfaces;
            std::optional<TreeOversetSettings> treeOverset;
        };
        /// Check a resolved domain before constructing collective resources.
        static void ValidateDomain(const DomainConfig &domain, int simulationSize);
        std::shared_ptr<const Data> _data;
        explicit SimulationConfig(std::shared_ptr<const Data> data) : _data(std::move(data)) {}

    public:
        /// @brief Canonical schema for the layered user input accepted by
        /// Resolve(). It describes patches, not the fully expanded Root().
        static Json InputSchema();
        static SimulationConfig Resolve(const Json &input, int simulationSize, const std::vector<ConfigOverride> &overrides = {});
        /// Production entry: coordinate local parsing/capability failures, then
        /// prove exact resolved-root/provenance agreement before mesh collectives.
        static SimulationConfig ResolveCollective(const Json &input, MPI_Comm simulation, const std::vector<ConfigOverride> &overrides = {});
        /// Select checkpoint/new controls before constructing numerical state.
        /// The saved object is a resolved Root(), not layered user input.
        SimulationConfig WithCheckpointConfiguration(const Json &saved, int simulationSize) const;
        /// Attach a host-only trajectory to the single immersed wall or a named body in its motion table.
        SimulationConfig WithImmersedTrajectory(std::shared_ptr<const PrescribedTrajectory> trajectory) const;
        SimulationConfig WithImmersedTrajectory(index body, std::shared_ptr<const PrescribedTrajectory> trajectory) const;
        /// Attach a host-only trajectory to a configured moving overset FG.
        SimulationConfig WithTrajectory(const std::string &foreground,
                                        std::shared_ptr<const PrescribedTrajectory> trajectory) const;
        const Json &Root() const { return _data->root; }
        const std::map<std::string, std::string> &Provenance() const { return _data->provenance; }
        const std::vector<DomainConfig> &Domains() const { return _data->domains; }
        const TimeSettings &Time() const { return _data->time; }
        const OutputSettings &Output() const { return _data->output; }
        const std::vector<InterfaceSettings> &Interfaces() const { return _data->interfaces; }
        const auto &TreeOverset() const { return _data->treeOverset; }
        /// Shared phases use the full resolved list, including absent domains.
        /// A member can promote its batch but cannot override another member's
        /// explicit request for checked execution.
        bool CheckLocalBatches() const;
        bool CheckTransferBatches() const;
        bool RankLocalLinear() const { return _data->domains.front().settings.rankLocalLinear; }
        std::vector<DomainRankGroup> RankGroups() const;
    };
}
