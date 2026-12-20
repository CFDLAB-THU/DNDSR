#include "Cauchy/Config/BuildFeatures.hpp"
#include "Cauchy/Config/LinearProvider.hpp"
#include "Cauchy/Config/SimulationConfig.hpp"
#include "Cauchy/Input/StateInput.hpp"
#include "Cauchy/IO/HDFOutputCompression.hpp"
#include "DNDS/Config/JsonSchema.hpp"
#include "DNDS/Algebra/AmgXPreconditioner.hpp"
#include "DNDS/Runtime/Communication/NCCLTransfer.hpp"
#include "Geom/Quadratures/QuadratureBase.hpp"
#include <set>

namespace DNDS::Cauchy
{
    namespace
    {
        void PrimitiveValid(const std::array<real, 5> &values)
        {
            DNDS_check_throw_info(std::all_of(values.begin(), values.end(), [](real value)
                                              { return std::isfinite(value); }) &&
                                      values[0] > 0 && values[4] > 0,
                                  "Cauchy primitive input needs finite values and positive rho,p");
        }
    }
    void SimulationConfig::ValidateDomain(const DomainConfig &domain, int size)
    {
        const auto &settings = domain.settings;
        RequireBuiltEquation(settings.equation.system == "incompressibleACM", settings.mesh.dimension);
        settings.motion.Validate(settings.mesh.dimension);
        settings.bodyForcing.Validate();
        DNDS_check_throw_info(!settings.bodyForcing.enabled || settings.mesh.kind == "cartesian",
                              "body forcing requires Cartesian solid classification");
        DNDS_check_throw_info(!settings.implicit.requireConvergedReconstruction || settings.numerics.reconstruction != "variational" || settings.numerics.reconstructionTolerance > 0,
                              "strict implicit VR acceptance requires a positive reconstructionTolerance");
        DNDS_check_throw_info(!domain.placement.name.empty() && !domain.placement.ranks.empty(), "Cauchy domain needs a name and ranks");
        std::set<int> ranks;
        for (int rank : domain.placement.ranks)
            DNDS_check_throw_info(rank >= 0 && rank < size && ranks.insert(rank).second, "invalid/duplicate Cauchy domain rank");
        const auto &equation = settings.equation;
        ResolveReferenceScales(equation);
        DNDS_check_throw_info(std::isfinite(equation.gamma) && equation.gamma > 1 && std::isfinite(equation.gasConstant) && equation.gasConstant > 0 &&
                                  std::isfinite(equation.viscosity) && equation.viscosity >= 0 && std::isfinite(equation.prandtl) && equation.prandtl > 0,
                              "invalid Cauchy constitutive constants");
        DNDS_check_throw_info(equation.transport != "inviscid" || equation.viscosity == 0, "inviscid configuration has unused nonzero viscosity");
        if (equation.eos == "perfectGas" || equation.system == "incompressibleACM")
        {
            const auto system = EquationSystem::Resolve(equation);
            settings.implicit.ValidateComponents(index(system.Schema().LogicalComponents().size()));
        }
        else
            settings.implicit.ValidateControls(std::nullopt);
        DNDS_check_throw_info(settings.mesh.dimension == 2 || settings.mesh.dimension == 3, "Cauchy geometric dimension must be 2 or 3");
        DNDS_check_throw_info(settings.mesh.kind == "unstructured" || settings.mesh.kind == "cartesian", "unknown domain mesh kind");
        if (settings.mesh.kind == "cartesian")
        {
            settings.mesh.cartesian.Validate(settings.mesh.dimension);
            DNDS_check_throw_info(settings.mesh.file.empty() && settings.mesh.boundaryIds.empty() &&
                                      settings.mesh.elevation == 0 && settings.mesh.bisect == 0 && !settings.mesh.repartition &&
                                      settings.mesh.scale == 1 && settings.mesh.rotationZDegrees == 0 &&
                                      settings.mesh.periodicLengths == (std::array<real, 3>{0, 0, 0}),
                                  "Cartesian ingress uses cartesian root/size/wall controls; unstructured import, transform and periodic controls are unsupported");
        }
        const auto meshCompression = ConfiguredHDFCompression(settings.mesh.hdfDeflateLevel, settings.mesh.hdfBitshuffleLZ4,
                                                              settings.mesh.hdfCompression, settings.mesh.hdfCompressionLevel);
        DNDS_check_throw_info(meshCompression.Valid() && settings.mesh.hdfChunkSize >= 0 &&
                                  (!meshCompression.Enabled() || settings.mesh.hdfChunkSize > 0),
                              "invalid mesh archive chunk/compression settings");
        DNDS_check_throw_info(settings.initialField.integrationOrder >= 0 &&
                                  settings.initialField.integrationOrder <= Geom::Elem::INT_ORDER_MAX,
                              "initialField.integrationOrder must be in the supported range [0,6]");
        DNDS_check_throw_info(std::isfinite(settings.mesh.scale) && settings.mesh.scale > 0 && std::isfinite(settings.mesh.rotationZDegrees),
                              "mesh scale must be positive and mesh rotation must be finite");
        DNDS_check_throw_info(settings.execution.hostThreads >= 0 && settings.execution.hostThreads <= 1024, "invalid CPU worker count");
        DNDS_check_throw_info(settings.execution.device != "cuda" || settings.execution.deviceOrdinal >= 0,
                              "invalid CUDA device ordinal");
        const auto &numerics = settings.numerics;
        const auto &wallModel = numerics.wallModel;
        if (wallModel.search.enabled || !wallModel.archive.empty())
        {
            if (wallModel.search.enabled)
            {
                DNDS_check_throw_info(wallModel.archive.empty(), "choose either native wall-ray search or a legacy archive");
                wallModel.search.Validate();
            }
            const auto weightValid = [](std::optional<real> weight)
            { return !weight || (std::isfinite(*weight) && *weight >= 0 && *weight <= 1); };
            DNDS_check_throw_info(std::isfinite(wallModel.referenceLength) && wallModel.referenceLength > 0 &&
                                      std::isfinite(wallModel.heatFluxFloor) && wallModel.heatFluxFloor > 0 &&
                                      weightValid(wallModel.eta) && weightValid(wallModel.lambda),
                                  "wallModel needs finite positive reference scales and weights in [0,1]");
            const bool fu = wallModel.eta == 0 && wallModel.lambda == 0;
            const bool supportedReconstruction = numerics.reconstruction == "gradient" ||
                                                 (numerics.reconstruction == "variational" &&
                                                  (fu || (numerics.limiter == "LVR" && numerics.limitedVR.Active())));
            DNDS_check_throw_info(!settings.execution.overlap &&
                                      settings.mesh.dimension == 3 && equation.system == "compressible" &&
                                      equation.eos == "perfectGas" && equation.rans.model == "none" && equation.viscosity > 0 &&
                                      equation.transport != "inviscid" && supportedReconstruction &&
                                      numerics.viscousGradient == "polynomial" && !numerics.firstOrderConvection &&
                                      numerics.isothermalWallInviscidMirror && !numerics.noRsOnWall &&
                                      settings.implicit.multigrid.levels == 0,
                                  "wallModel needs nonoverlapping 3-D perfect-gas Navier–Stokes, conservative viscosity, and isothermal wall mirroring; mixed variational reconstruction requires LVR's limited P1 gradient");
        }
        DNDS_check_throw_info(std::isfinite(numerics.wallDistanceFloor) && numerics.wallDistanceFloor >= 0,
                              "wallDistanceFloor must be finite and nonnegative");
        DNDS_check_throw_info(numerics.vrBoundaryValue == "physicalTrace" || numerics.vrBoundaryValue == "physicalMirrored",
                              "vrBoundaryValue must be physicalTrace or physicalMirrored");
        DNDS_check_throw_info(numerics.firstLayerWallDistanceMethod == "cellCenter" || numerics.firstLayerWallDistanceMethod == "halfMaxNodal",
                              "firstLayerWallDistanceMethod must be cellCenter or halfMaxNodal");
        numerics.ValidatePositivity();
        numerics.reconstructionSolver.Validate();
        DNDS_check_throw_info(!numerics.reconstructionSolver.UsesAMG() ||
                                  (numerics.reconstruction == "variational" && numerics.limiter != "LVR"),
                              "AMG reconstruction requires variational reconstruction without LVR; LVR-AMG is deferred");
        DNDS_check_throw_info(numerics.reconstructionIterations > 0 && numerics.reconstructionResidualCheckInterval > 0 && std::isfinite(numerics.reconstructionTolerance) && numerics.reconstructionTolerance >= 0,
                              "invalid Cauchy numerical controls");
        numerics.cfv.Validate();
        numerics.limitedVR.Validate();
        const auto &riemann = numerics.riemann;
        DNDS_check_throw_info(riemann.rotation == "none" || riemann.rotation == "velocityJump" || riemann.rotation == "faceNormal",
                              "unknown Cauchy Riemann rotation " + riemann.rotation);
        DNDS_check_throw_info(riemann.secondaryFlux.empty() ||
                                  (riemann.rotation != "none" && Riemann::RiemannFlux::Available(riemann.secondaryFlux)),
                              "a secondary Riemann solver requires rotation and a supported solver name");
        DNDS_check_throw_info((numerics.flux != "Roe_M3" && numerics.flux != "Roe_M5" &&
                               riemann.secondaryFlux != "Roe_M3" && riemann.secondaryFlux != "Roe_M5") ||
                                  riemann.fixScale > 0,
                              "low-dissipation Roe flux requires a positive fixScale divisor");
        DNDS_check_throw_info(std::isfinite(riemann.fixScale) && riemann.fixScale >= 0 && std::isfinite(riemann.incrementScale) && riemann.incrementScale >= 0 &&
                                  std::isfinite(riemann.dLambda) && riemann.dLambda >= 0 && std::isfinite(riemann.referenceMach) && riemann.referenceMach > 0 &&
                                  std::isfinite(riemann.pressureStencilMin) && riemann.pressureStencilMin > 0,
                              "invalid Cauchy Riemann controls");
        DNDS_check_throw_info(std::isfinite(riemann.pressureRatioStart) && riemann.pressureRatioStart >= 1 &&
                                  std::isfinite(riemann.pressureRatioFull) && riemann.pressureRatioFull > riemann.pressureRatioStart,
                              "pressure ramp requires finite ratios with 1 <= start < full");
        riemann.ValidateDissipation(equation.system == "compressible", equation.rans.model, equation.rans.desScale);
        riemann.ValidatePressureBlend(equation.system == "compressible", equation.eos == "perfectGas");
        PrimitiveValid(settings.initialPrimitive);
        DNDS_check_throw_info(std::isfinite(settings.initialTemperature) && settings.initialTemperature >= 0 &&
                                  (equation.eos != "perfectGas" || settings.initialMassFractions.empty()),
                              "invalid constant initial thermodynamic input");
        const auto validateProfile = [](const FlowProfileSettings &profile)
        {
            DNDS_check_throw_info(profile.kind == "constant" || profile.kind == "isentropicVortex" || profile.kind == "doubleMachReflection" || profile.kind == "cylinderWake", "unknown physical field profile");
            DNDS_check_throw_info(std::isfinite(profile.period) && profile.period > 0 && std::isfinite(profile.strength) && std::isfinite(profile.perturbation) &&
                                      std::all_of(profile.center.begin(), profile.center.end(), [](real value)
                                                  { return std::isfinite(value); }),
                                  "invalid field profile parameters");
        };
        validateProfile(settings.initialProfile);
        for (auto length : settings.mesh.periodicLengths)
            DNDS_check_throw_info(std::isfinite(length) && length >= 0, "periodic lengths must be finite and nonnegative");
        for (const auto &[name, zone] : settings.mesh.boundaryIds)
            DNDS_check_throw_info(!name.empty() && zone != 0 && zone != 1 && zone >= -6,
                                  "mesh.boundaryIds reserves 0 for interior, 1 for null, and -1..-6 for periodic boundaries");
        for (const auto &[zone, condition] : settings.boundaries)
        {
            size_t parsed = 0;
            const auto id = std::stoll(zone, &parsed);
            DNDS_check_throw_info(parsed == zone.size() && id >= INT_MIN && id <= INT_MAX && std::to_string(id) == zone,
                                  "boundary key must be a canonical integer zone ID");
            PrimitiveValid(condition.primitive);
            DNDS_check_throw_info(condition.massFractions.empty() ||
                                      (equation.eos != "perfectGas" && (condition.kind == "farfield" || condition.kind == "analytic")),
                                  "boundary mass fractions require a prescribed mixture state");
            validateProfile(condition.profile);
            if (condition.wallFunction != "resolved")
            {
                const bool acm = equation.system == "incompressibleACM";
                DNDS_check_throw_info(condition.wallFunction == "allmarasKnopp" ||
                                          (condition.wallFunction == "nicholsNelson" && !acm),
                                      "zone " + zone + ": invalid wallFunction for this equation family");
                DNDS_check_throw_info(condition.kind == "noSlipWall" &&
                                          (equation.rans.model == "SA" || equation.rans.model == "KOmegaSST") &&
                                          (acm || equation.eos == "perfectGas") && equation.viscosity > 0,
                                      "zone " + zone + ": wallFunction requires a viscous SA or SST no-slip wall");
            }
            if (condition.kind == "totalConditionInlet")
                DNDS_check_throw_info(!condition.state.is_null() &&
                                          Physics::StateInput::Parse(condition.state).form == Physics::StateInput::Form::TotalPT,
                                      "totalConditionInlet requires a totalPT or totalPT_phy state vector");
            if (condition.kind == "noSlipWall" && condition.thermal == "isothermal")
                DNDS_check_throw_info(condition.temperature >= numerics.temperatureFloor, "wall temperature lies below the configured temperature floor");
            if (condition.kind == "farfield" && equation.eos == "perfectGas" && condition.state.is_null())
                DNDS_check_throw_info(condition.primitive[4] / (condition.primitive[0] * equation.gasConstant) >= numerics.temperatureFloor,
                                      "farfield temperature lies below the configured temperature floor");
            DNDS_check_throw_info(std::isfinite(condition.temperature) && condition.temperature > 0 &&
                                      std::all_of(condition.velocity.begin(), condition.velocity.end(), [](real v)
                                                  { return std::isfinite(v); }),
                                  "invalid boundary state");
            DNDS_check_throw_info(condition.kind == "noSlipWall" || (condition.thermal == "adiabatic" && (condition.kind == "slipWall" || condition.velocity == std::array<real, 3>{0, 0, 0})),
                                  "wall thermal/velocity parameters supplied to a non-wall condition");
        }
    }
    void RiemannSettings::ValidatePressureBlend(bool compressible, bool perfectGas) const
    {
        using Flux = Riemann::PressureBlendFlux;
        DNDS_check_throw_info(pressureBlendFlux == Flux::None || pressureBlendFlux == Flux::LLF || pressureBlendFlux == Flux::HLLE || pressureBlendFlux == Flux::HLL,
                              "unknown pressure blend flux");
        DNDS_check_throw_info(pressureBlendFlux == Flux::None || compressible, "pressure flux blending requires compressible flow");
        DNDS_check_throw_info(pressureBlendFlux != Flux::HLLE || perfectGas, "HLLE pressure flux blending requires a perfect-gas equation");
    }
    void RiemannSettings::ValidateDissipation(bool compressible, std::string_view ransModel, real desScale) const
    {
        DNDS_check_throw_info(dissipationMode >= Riemann::DissipationMode::FullUpwind && dissipationMode <= Riemann::DissipationMode::DES,
                              "riemann.dissipationMode must be fullUpwind, constant, or DES");
        DNDS_check_throw_info(std::isfinite(dissipationCoefficient) && dissipationCoefficient >= 0 && dissipationCoefficient <= 1,
                              "riemann.dissipationCoefficient must lie in [0,1]");
        DNDS_check_throw_info(dissipationMode == Riemann::DissipationMode::FullUpwind || compressible,
                              "Riemann dissipation control requires a compressible equation");
        DNDS_check_throw_info(dissipationMode != Riemann::DissipationMode::DES ||
                                  ((ransModel == "SA" || ransModel == "KOmegaSST") && desScale > 0 && desScale <= 100),
                              "DES dissipation requires active SA or SST hybrid RANS (0 < desScale <= 100)");
    }
    void NumericsSettings::ValidatePositivity() const
    {
        DNDS_check_throw_info(std::isfinite(temperatureFloor) && temperatureFloor > 0 && std::isfinite(densityFloor) && densityFloor > 0 &&
                                  std::isfinite(pressureFloor) && pressureFloor > 0 && std::isfinite(sensibleEnergyFloor) && sensibleEnergyFloor >= 0 &&
                                  std::isfinite(positivityBetaCutoff) && positivityBetaCutoff >= 0 && positivityBetaCutoff < 1 &&
                                  (positivityReconstruction == "Euler" || positivityReconstruction == "Segment") &&
                                  (positivityClippedReferencePolicy == "fallbackToBase" || positivityClippedReferencePolicy == "backtracking") &&
                                  positivityBetaPower >= 0 && positivityBetaPower < INT_MAX,
                              "invalid reconstruction positivity controls");
        DNDS_check_throw_info(!positivity || positivityReconstruction != "Segment" || (positivityCompressToMean && positivityBetaPower == 1),
                              "Segment compatibility does not implement Euler order-reference or beta-power controls");
    }
    void DITRTimeSettings::Validate() const
    {
        DNDS_check_throw_info(confirmations >= 0 && (variant == "U2R2" || variant == "U2R1") && std::isfinite(fraction) && fraction > 0 && fraction < real(2) / 3 &&
                                  std::isfinite(theta) && theta > 0 && (!iterations || *iterations > 0) && (!minIterations || *minIterations >= 0) &&
                                  (!iterations || !minIterations || *minIterations <= *iterations) &&
                                  (!relativeTolerance || (std::isfinite(*relativeTolerance) && *relativeTolerance >= 0)) &&
                                  (!absoluteTolerance || (std::isfinite(*absoluteTolerance) && *absoluteTolerance >= 0)),
                              "invalid/unavailable DITR positive-stage-scale controls");
    }
    ImplicitSettings DITRTimeSettings::ResolveControls(const ImplicitSettings &common) const
    {
        Validate();
        auto result = common;
        if (iterations)
            result.iterations = *iterations;
        if (minIterations)
            result.minIterations = *minIterations;
        if (relativeTolerance)
            result.relativeTolerance = *relativeTolerance;
        if (absoluteTolerance)
            result.absoluteTolerance = *absoluteTolerance;
        DNDS_check_throw_info(result.iterations > 0 && result.minIterations >= 0 && result.minIterations <= result.iterations &&
                                  std::isfinite(result.relativeTolerance) && result.relativeTolerance >= 0 &&
                                  std::isfinite(result.absoluteTolerance) && result.absoluteTolerance >= 0,
                              "DITR overrides conflict with the common implicit iteration/tolerance controls");
        return result;
    }
    void PhysicalTimePositivitySettings::Validate() const
    {
        DNDS_check_throw_info(std::isfinite(relax) && relax > 0 && relax <= 1 && std::isfinite(scale) && scale > 0 &&
                                  std::isfinite(increaseLimit) && increaseLimit >= 1,
                              "invalid Euler physical timestep positivity/growth controls");
    }
    real ImplicitSettings::AlgebraicRateRatio(real rms, std::optional<real> reference) const
    {
        DNDS_check_throw_info(std::isfinite(rms) && rms >= 0 &&
                                  (!reference || (std::isfinite(*reference) && *reference >= 0)),
                              "invalid algebraic rate or reference");
        if (!reference && !algebraicRateTolerance)
            return 0; // No relative test before the first stage observation.
        const real target = std::max(algebraicRateTolerance, algebraicRateRelativeTolerance * reference.value_or(0));
        constexpr real limit = std::numeric_limits<real>::max();
        return target > 0 ? std::min(rms / target, limit) : (rms == 0 ? real(0) : limit);
    }
    void ImplicitSettings::Validate() const
    {
        ValidateComponents(5);
    }
    void ImplicitSettings::ValidateComponents(index components) const
    {
        DNDS_check_throw_info(components > 0 && components < INT_MAX, "invalid implicit equation dimension");
        ValidateControls(components);
    }
    void ImplicitSettings::ValidateControls(std::optional<index> components) const
    {
        DNDS_check_throw_info(nIterCellSmoothScale >= 0, "nIterCellSmoothScale must be nonnegative");
        DNDS_check_throw_info(linear.amgxAggregateSize == 0 || linear.amgxAggregateSize == 2 || linear.amgxAggregateSize == 4 || linear.amgxAggregateSize == 8, "amgxAggregateSize must be 0, 2, 4 or 8");
        DNDS_check_throw_info(linear.amgMaxLevels >= 1, "amgMaxLevels must be at least 1");
        const auto validMatrixTable = [](const ImplicitMatrixTableSettings &table)
        {
            const size_t alignment = table.allocationAlignmentBytes;
            return (table.layout == "aos" || table.layout == "soa" || table.layout == "aosoa32") && table.rowPaddingMultiple > 0 &&
                   table.rowStridePaddingMultiple > 0 && (!alignment || !(alignment & (alignment - 1)));
        };
        const index width = components.value_or(0); // Only used for a known equation width.
        const auto provider = EffectiveLinearProvider(linear);
        const bool usesAMGX = provider == "amgx";
        DNDS_check_throw_info(validMatrixTable(linear.matrixStorage.diagonal) && validMatrixTable(linear.matrixStorage.inverse) &&
                                  validMatrixTable(linear.matrixStorage.offDiagonal) &&
                                  (linear.matrixStorage.indices == "auto" || linear.matrixStorage.indices == "int32" || linear.matrixStorage.indices == "int64"),
                              "invalid independent linear matrix storage settings");
        DNDS_check_throw_info(linear.matrixStorage.amgxStorage == "upload" || linear.matrixStorage.amgxStorage == "native",
                              "unknown AMG fine-matrix storage mode");
        DNDS_check_throw_info(!usesAMGX || (ResolveLinearIndices(linear.matrixStorage.indices) == LinearIndexStorage::Int32 && linear.matrixStorage.diagonal.layout == "aos" &&
                                            linear.matrixStorage.offDiagonal.layout == "aos" &&
                                            (!components || ((width * width) % linear.matrixStorage.diagonal.rowStridePaddingMultiple == 0 &&
                                                             (width * width) % linear.matrixStorage.offDiagonal.rowStridePaddingMultiple == 0))),
                              "copy-free AmgX requires primary int32 sparse indices and aos diagonal/off-diagonal blocks");
        if ((usesAMGX || provider == "amg") && linear.matrixStorage.amgxStorage == "native")
            DNDS_check_throw_info(linear.matrixStorage.diagonal.layout == "aos" && linear.matrixStorage.offDiagonal.layout == "aos" &&
                                      linear.matrixStorage.diagonal.rowStridePaddingMultiple == 1 && linear.matrixStorage.offDiagonal.rowStridePaddingMultiple == 1,
                                  "native AMG fine-matrix storage requires compact AoS block rows");
        DNDS_check_throw_info((normOrder == 1 || normOrder == 2) &&
                                  (residualReference == "initial" || residualReference == "runningMaximum" ||
                                   residualReference == "stepRunningMaximum"),
                              "invalid implicit residual norm/reference/components");
        std::vector<std::string> selected;
        for (const auto &component : residualComponents)
        {
            DNDS_check_throw_info(!component.empty() && std::find(selected.begin(), selected.end(), component) == selected.end(), "implicit residual components must be distinct nonempty names");
            selected.push_back(component);
        }
        const auto nonnegative = [](real value)
        { return std::isfinite(value) && value >= 0; };
        for (const auto &term : convergenceConditions)
        {
            DNDS_check_throw_info((term.combine == "and" || (term.combine == "or" && &term != &convergenceConditions.front())) &&
                                      !term.components.empty() && (!term.relativeTolerance || nonnegative(*term.relativeTolerance)) &&
                                      (!term.absoluteTolerance || nonnegative(*term.absoluteTolerance)),
                                  "invalid residual condition, connector or tolerance");
            std::set<std::string> names;
            for (const auto &name : term.components)
                DNDS_check_throw_info(!name.empty() && name != "auto" && names.insert(name).second,
                                      "convergence conditions require distinct explicit component names");
        }
        std::vector<int> updated;
        for (const auto component : multigrid.updateComponents)
        {
            DNDS_check_throw_info(component >= 0 && (!components || component < *components) && std::find(updated.begin(), updated.end(), component) == updated.end(), "pMG update components must be distinct equation indices");
            updated.push_back(component);
        }
        DNDS_check_throw_info((diagonal == "entries" || diagonal == "block") && (!roeDissipation || diagonal == "block") &&
                                  (boundaryJacobian == "physical" || boundaryJacobian == "eulerScalar") &&
                                  (jacobianAction == "assembled" || jacobianAction == "directEvaluated" || jacobianAction == "semiMatrixFree") &&
                                  !updatePolicy.empty() &&
                                  iterations > 0 && minIterations >= 0 && minIterations <= iterations && consoleInterval >= 0 &&
                                  nonnegative(relativeTolerance) && nonnegative(absoluteTolerance) &&
                                  nonnegative(algebraicRateTolerance) && nonnegative(algebraicRateRelativeTolerance) &&
                                  algebraicRateRelativeTolerance < 1 && (algebraicRateTolerance > 0 || algebraicRateRelativeTolerance > 0) &&
                                  std::isfinite(pseudoCFL) && pseudoCFL > 0 && std::isfinite(maxPseudoCFL) && maxPseudoCFL >= pseudoCFL &&
                                  std::isfinite(pseudoGrowth) && pseudoGrowth >= 1 && pseudoGrowthStart >= 0 &&
                                  std::isfinite(relaxation) && relaxation > 0 && relaxation <= 1 &&
                                  std::isfinite(ransRelaxation) && ransRelaxation > 0 && ransRelaxation <= 1,
                              "invalid implicit nonlinear/diagonal/pseudo-time controls");
        DNDS_check_throw_info((linear.cudaJacobiMapping == "thread" || linear.cudaJacobiMapping == "componentGroup") &&
                                  (linear.cudaDiagonalInverse == "auto" || linear.cudaDiagonalInverse == "batchedSVD" || linear.cudaDiagonalInverse == "guardedLU") &&
                                  linear.diagonalInverseRefinement >= 0 && linear.diagonalInverseRefinement <= 3 &&
                                  (!linear.diagonalInverseRefinement ||
                                   (diagonal == "block" && (EffectiveLinearProvider(linear) == "sgs" || EffectiveLinearProvider(linear) == "jacobi"))),
                              "block-inverse refinement requires 0..3 corrections and block-diagonal SGS/Jacobi");
        DNDS_check_throw_info((KnownLinearProvider(linear.method) || linear.method == "gmres") && KnownLinearProvider(linear.preconditioner) &&
                                  linear.jacobiLocalSweeps >= 1 && linear.jacobiLocalSweeps <= 2 &&
                                  (linear.componentScaling == "none" || linear.componentScaling == "meanState") &&
                                  (linear.stopping == "residual" || (linear.stopping == "fixedCount" && linear.method != "gmres")) &&
                                  linear.iterations > 0 && linear.residualCheckInterval > 0 && linear.subspace > 0 && linear.subspace < INT_MAX &&
                                  nonnegative(linear.relativeTolerance) && nonnegative(linear.absoluteTolerance) && sgs.sweeps > 0 && ilu.fill >= -1 && ilu.fill <= 5 && ilu.preconditionerCorrections > 0 &&
                                  (ilu.ordering == "natural" || ilu.ordering == "rcm" || ilu.ordering == "boostRcm" || ilu.ordering == "boostMmd" || ilu.ordering == "metis") &&
                                  (!sgs.exchangeBetweenSweeps || EffectiveLinearProvider(linear) == "sgs"),
                              "invalid implicit linear/SGS/ILU controls");
        DNDS_check_throw_info((positivity.rhsFPPMode == "none" || positivity.rhsFPPMode == "rhs" || positivity.rhsFPPMode == "dTau") &&
                                  (positivity.rhsFPPReduction == "cell" || positivity.rhsFPPReduction == "minimumLimited" || positivity.rhsFPPReduction == "minimumAll") &&
                                  nonnegative(positivity.rhsFPPScale) && std::isfinite(positivity.rhsFPPRelax) && positivity.rhsFPPRelax > 0 && positivity.rhsFPPRelax <= 1 &&
                                  std::isfinite(positivity.incrementRelax) && positivity.incrementRelax > 0 && positivity.incrementRelax <= 1 &&
                                  positivity.compressionPower > 0 && positivity.compressionPower <= INT_MAX / 2,
                              "invalid implicit Euler-PP controls");
        DNDS_check_throw_info(multigrid.levels >= 0 && multigrid.levels <= 2 && multigrid.cycles > 0 &&
                                  multigrid.preSmooth >= 0 && multigrid.postSmooth >= 0 && multigrid.coarseSmooth > 0 &&
                                  (!multigrid.levels || (multigrid.preSmooth <= iterations && multigrid.postSmooth <= iterations && multigrid.coarseSmooth <= iterations)) &&
                                  std::isfinite(multigrid.damping) && multigrid.damping > 0 && multigrid.damping <= 1,
                              "invalid polynomial FAS controls");
        for (const auto &[name, level] : multigrid.coarseLevelSettings)
        {
            DNDS_check_throw_info((name == "1" || name == "2") && level.preSmooth >= -1 && level.postSmooth >= -1 &&
                                      level.preSmooth <= iterations && level.postSmooth <= iterations,
                                  "invalid coarse level key or smoothing count");
            const index number = name == "1" ? 1 : 2;
            if (number == multigrid.levels)
            {
                const index pre = level.preSmooth < 0 ? multigrid.coarseSmooth : level.preSmooth;
                const index post = level.postSmooth < 0 ? 0 : level.postSmooth;
                DNDS_check_throw_info(pre <= iterations - post && pre + post > 0, "invalid bottom-level correction count");
            }
            ResolveCoarseControls(number, components);
        }
    }
    ImplicitSettings ImplicitSettings::ResolveCoarseLevel(index level) const
    {
        // Parent validation checks dimensions against the resolved fine state.
        // Merging a level alone does not determine the physical component count.
        return ResolveCoarseControls(level, std::nullopt);
    }
    ImplicitSettings ImplicitSettings::ResolveCoarseControls(index level, std::optional<index> components) const
    {
        DNDS_check_throw_info(level == 1 || level == 2, "coarse smoother level must be 1 or 2");
        auto result = *this;
        result.multigrid.levels = 0;
        result.multigrid.coarseLevelSettings.clear();
        const auto found = multigrid.coarseLevelSettings.find(std::to_string(level));
        if (found != multigrid.coarseLevelSettings.end())
        {
            Config::ValidatePartialJsonSchema(found->second.solver, MultigridSmootherSchema(),
                                              "/implicit/multigrid/coarseLevelSettings/" + std::to_string(level) + "/solver");
            Json merged = result;
            merged.merge_patch(found->second.solver);
            result = merged.get<ImplicitSettings>();
        }
        result.ValidateControls(components);
        return result;
    }
    DomainSettings ResolveSweepOrdering(DomainSettings settings)
    {
        if (settings.numerics.cfv.SORInstead)
            settings.numerics.cfv.coreFirst = true;
        return settings;
    }
    void ExecutionSettings::ValidateMPIThreadSupport(int provided) const
    {
        DNDS_check_throw_info(hostThreads == 0 || provided >= MPI_THREAD_FUNNELED,
                              "Cauchy CPU workers require at least MPI_THREAD_FUNNELED; disable workers or request a higher MPI thread level");
    }
    CFV::ReconstructionDeviceKernel ExecutionSettings::ReconstructionKernel() const
    {
        using Kernel = CFV::ReconstructionDeviceKernel;
        if (reconstructionKernel == "auto" || reconstructionKernel == "fp64")
            return Kernel::FP64;
        if (reconstructionKernel == "fp64MatrixShared")
            return Kernel::FP64MatrixShared;
        if (reconstructionKernel == "floatFloatPipelined")
            return Kernel::FloatFloatPipelined;
        if (reconstructionKernel == "fp64V2")
            return Kernel::FP64V2;
        if (reconstructionKernel == "fp64V2SIMT")
            return Kernel::FP64V2SIMT;
        if (reconstructionKernel == "fp64V2MMA")
            return Kernel::FP64V2MMA;
        if (reconstructionKernel == "fp64Pipelined")
            return Kernel::FP64Pipelined;
        if (reconstructionKernel == "fp64TensorAsync")
            return Kernel::FP64TensorCoreAsync;
        if (reconstructionKernel == "fp32Pipelined")
            return Kernel::FP32Pipelined;
        if (reconstructionKernel == "tf32Pipelined")
            return Kernel::TF32Pipelined;
        if (reconstructionKernel == "fp32")
            return Kernel::FP32;
        if (reconstructionKernel == "fp32Accum")
            return Kernel::FP32FullAccumulation;
        if (reconstructionKernel == "fp32FloatFloatAccum")
            return Kernel::FP32FloatFloatAccumulation;
        if (reconstructionKernel == "tf32")
            return Kernel::TF32TensorCore;
        DNDS_check_throw_info(false, "unknown reconstruction kernel: " + reconstructionKernel);
        return Kernel::FP64;
    }
    ResolvedExecutionPlan ResolvedExecutionPlan::Resolve(const DomainConfig &domain)
    {
        const auto &s = domain.settings;
        std::vector<std::string> missing;
        auto require = [&](bool found, const std::string &operation)
        { if (!found) missing.push_back(operation); };
        const bool cuda = s.execution.device == "cuda";
        const bool acm = s.equation.system == "incompressibleACM";
        require(!s.equation.acmPressureMean || (acm && std::isfinite(*s.equation.acmPressureMean)), "a finite pressure mean is only available for ACM");
        const bool amgVR = s.numerics.reconstructionSolver.UsesAMG();
        require(s.numerics.reconstructionSolver.method == "relaxation" || amgVR, "unknown reconstruction solver");
        require(!amgVR || (cuda && Algebra::AmgXPreconditioner::Available() && domain.placement.ranks.size() == 1),
                "AMG reconstruction requires one CUDA rank and the single-device provider");
        require(!amgVR || (s.numerics.reconstruction == "variational" && s.numerics.limiter != "LVR"),
                "AMG reconstruction requires variational reconstruction without LVR; LVR-AMG is deferred");
        require(!amgVR || s.execution.reconstructionKernel == "auto" || s.execution.reconstructionKernel == "fp64",
                "AMG reconstruction does not use a relaxation kernel; leave reconstructionKernel at auto or fp64");
        const auto reconstructionKernel = s.execution.ReconstructionKernel();
        const auto &storage = s.numerics.cfv.storage;
        require(!(storage.PackedRawB() || storage.PackedInverse()) ||
                    (storage.Raw() && s.numerics.reconstruction == "variational" && !amgVR &&
                     (!cuda || reconstructionKernel == CFV::ReconstructionDeviceKernel::FP64 ||
                      IsV2Sweep(reconstructionKernel) || reconstructionKernel == CFV::ReconstructionDeviceKernel::FP64Pipelined)),
                "FP32 raw matrix storage requires variational relaxation with a compatible CPU or CUDA sweep");
        require(cuda || reconstructionKernel == CFV::ReconstructionDeviceKernel::FP64,
                "nondefault reconstruction kernel requires CUDA");
#ifndef DNDS_USE_CCCL_COMPUTE
        require(reconstructionKernel != CFV::ReconstructionDeviceKernel::FP32FloatFloatAccumulation &&
                    reconstructionKernel != CFV::ReconstructionDeviceKernel::FloatFloatPipelined,
                "float-float reconstruction requires DNDS_USE_CCCL_COMPUTE");
#endif
        const auto &kernels = s.execution.kernels;
        require(cuda || kernels.Default(), "operator compute/layout experiments require CUDA");
        // Check requested capabilities here. Device and face-rule tuning
        // resolve the automatic settings at RHS setup.
        const bool fp64RHS = kernels.polynomialArithmetic == "fp64" &&
                             kernels.dissipationArithmetic == "fp64" && kernels.fluxArithmetic == "fp64";
        const bool mappingAuto = kernels.rhsMapping == "auto";
        const bool directGradient = s.numerics.reconstruction == "gradient";
        require(kernels.polynomialPPThreads == 0 || kernels.polynomialPPThreads == 128 || kernels.polynomialPPThreads == 256 || kernels.polynomialPPThreads == 512, "invalid polynomial PP block size");
        require(!cuda || mappingAuto || kernels.rhsMapping == "thread" || (fp64RHS && kernels.rhsMapping == "ctaSegments"),
                "CUDA RHS requires thread or FP64 ctaSegments");
        require(!kernels.rhsBlockSize || kernels.rhsBlockSize == 64 || kernels.rhsBlockSize == 128 ||
                    kernels.rhsBlockSize == 256 || kernels.rhsBlockSize == 512,
                "RHS block size must be 64, 128, 256 or 512");
        require(directGradient || !kernels.rhsHoistFaceRows.value_or(false) ||
                    (fp64RHS && (mappingAuto || kernels.rhsMapping == "thread") && !kernels.rhsDoubleBuffer),
                "face-row binding requires FP64 thread mapping");
        require(directGradient || !kernels.rhsDoubleBuffer ||
                    (fp64RHS && (mappingAuto || kernels.rhsMapping == "ctaSegments")),
                "double buffering requires FP64 CTA segments");
        require(kernels.rhsReduction == "auto" || kernels.rhsReduction == "serial" || kernels.rhsReduction == "segmented" ||
                    kernels.rhsReduction == "boundedTree" || kernels.rhsReduction == "warpTree",
                "unknown RHS face reduction");
        require(kernels.rhsGridBlocks.value_or(0) >= 0, "RHS grid block cap cannot be negative");
        for (const auto *layout : {&kernels.stateInputLayout, &kernels.reconstructionInputLayout})
            require(*layout == "aos" || *layout == "aosoa32", "kernel input layout " + *layout);
        require(!cuda || !fp64RHS || (kernels.stateInputLayout == "aos" && kernels.reconstructionInputLayout == "aos"),
                "FP64 RHS requires compact AoS input fields; tiled shadows are reduced-precision comparison inputs only");
        for (const auto *precision : {&kernels.polynomialArithmetic, &kernels.dissipationArithmetic, &kernels.fluxArithmetic})
        {
            require(*precision == "fp64" || *precision == "fp32" || *precision == "f32f32", "kernel arithmetic " + *precision);
#ifndef DNDS_USE_CCCL_COMPUTE
            require(*precision != "f32f32", "f32f32 kernel arithmetic requires DNDS_USE_CCCL_COMPUTE");
#endif
        }
        require(kernels.fluxArithmetic == "fp64" || kernels.dissipationArithmetic == "fp64",
                "full flux arithmetic already includes dissipation; select only one reduced flux policy");
        std::string reducedArithmetic;
        for (const auto *precision : {&kernels.polynomialArithmetic, &kernels.dissipationArithmetic, &kernels.fluxArithmetic})
            if (*precision != "fp64")
            {
                require(reducedArithmetic.empty() || reducedArithmetic == *precision,
                        "one RHS launch requires one common reduced arithmetic type");
                reducedArithmetic = *precision;
            }
        require(s.numerics.limiter != "LVR" || IsV2Sweep(reconstructionKernel) || reconstructionKernel == CFV::ReconstructionDeviceKernel::FP64 ||
                    reconstructionKernel == CFV::ReconstructionDeviceKernel::FP64Pipelined,
                "LVR currently requires the fp64 or fp64Pipelined reconstruction kernel");
        require(s.execution.device == "cpu" || cuda, "residual/BC/reconstruction backend " + s.execution.device);
#ifndef DNDS_USE_CUDA
        require(!cuda, "backend cuda requires a CUDA-enabled build");
#endif
        require(s.execution.layout == "aos" || s.execution.layout == "soa" || s.execution.layout == "aosoa32", "flow layout " + s.execution.layout);
        require(s.execution.nonlinearReduction == "mpi" || (cuda && s.execution.nonlinearReduction == "nccl"), "nonlinear reduction " + s.execution.nonlinearReduction);
        require(s.execution.communication == "mpi-direct" || (cuda && s.execution.communication == "nccl"), "transport " + s.execution.communication);
        require((s.execution.communication != "nccl" && s.execution.nonlinearReduction != "nccl") ||
                    Runtime::NCCLTransferProvider::Available(),
                "NCCL communication requires an NCCL-enabled build");
        require(s.execution.communicationExecution == "caller" || s.execution.communicationExecution == "worker", "communication execution " + s.execution.communicationExecution);
        if (s.execution.communicationExecution == "worker")
        {
            int provided = MPI_THREAD_SINGLE;
            MPI_Query_thread(&provided);
            require(provided == MPI_THREAD_MULTIPLE, "communication worker requires MPI_THREAD_MULTIPLE");
        }
        require(s.execution.transferPreflight == "collective" || s.execution.transferPreflight == "abortOnFailure", "transfer preflight " + s.execution.transferPreflight);
        require(s.execution.fieldGrouping == "equationBlocks" || s.execution.fieldGrouping == "coupled", "field grouping " + s.execution.fieldGrouping);
        require(s.equation.system == "compressible" || acm, "equation " + s.equation.system);
        if (acm)
        {
            require(s.numerics.limiter == "none" || s.numerics.limiter == "Barth",
                    "ACM supports unlimited reconstruction or Barth limiting of P1 gradients");
            require(!s.numerics.positivity, "ACM has relative pressure and no thermodynamic positivity limiter");
            require(s.implicit.sourceJacobianMode == "center" ||
                        (s.bodyForcing.enabled && s.equation.rans.model == "none"),
                    "ACM source records currently require laminar body forcing; RANS uses the cell mean");
            require(s.numerics.flux == "Roe" || s.numerics.flux == "rusanov", "ACM Roe or rusanov flux");
            require(s.equation.rans.model != "RealizableKE", "ACM RANS requires SA, Wilcox or SST");
            require(!s.equation.rans.useQCR, "ACM RANS uses linear eddy-viscosity stress");
            require(s.equation.transport == "inviscid" || s.numerics.viscousGradient == "polynomial", "viscous ACM uses velocity and turbulence gradients directly");
            const auto full = [&](const ImplicitSettings &level)
            {
                require(level.diagonal == "block" && level.jacobianAction == "assembled", "ACM requires full assembled diagonal blocks at every level");
                require(level.linear.method != "gmres" || level.linear.componentScaling == "none",
                        "ACM GMRES uses unscaled code-unit components");
            };
            full(s.implicit);
            for (index l = 1; l <= s.implicit.multigrid.levels; ++l)
                full(s.implicit.ResolveCoarseLevel(l));
        }
        const bool mixture = s.equation.eos == "idealGasMixture";
        const auto &riemann = s.numerics.riemann;
        require(riemann.rotation == "none" || (!acm && !mixture), "rotated Riemann flux requires a perfect-gas compressible equation");
        const bool rans = s.equation.rans.model != "none", extended = mixture || rans;
        const bool comparisonSweep = !IsV2Sweep(reconstructionKernel) && reconstructionKernel != CFV::ReconstructionDeviceKernel::FP64 &&
                                     reconstructionKernel != CFV::ReconstructionDeviceKernel::FP64Pipelined;
        require(!comparisonSweep || (s.mesh.dimension == 3 && s.numerics.reconstruction == "variational" &&
                                     s.numerics.cfv.maxOrder == 3 && !extended && !acm &&
                                     !s.numerics.cfv.storage.Raw() && s.numerics.limiter != "LVR" &&
                                     s.implicit.multigrid.levels == 0),
                "comparison reconstruction kernels require single-grid 3D P3 flow5 precomputed non-LVR storage; use fp64/fp64Pipelined for other shapes");
        require(mappingAuto || kernels.rhsMapping == "thread" || !mixture,
                "cooperative CUDA RHS mappings require perfect-gas non-species physics");
        require(reducedArithmetic.empty() || !extended, "experimental reduced RHS arithmetic requires perfect-gas flow5");
        require(kernels.fluxArithmetic == "fp64" || s.numerics.viscousGradient == "polynomial",
                "reduced full flux currently requires conservative polynomial gradients");
        if (kernels.dissipationArithmetic != "fp64" && Riemann::RiemannFlux::Available(s.numerics.flux))
        {
            const auto solver = Riemann::RiemannFlux::Resolve(s.numerics.flux).Kind();
            require(solver >= Riemann::Solver::Roe && solver <= Riemann::Solver::Roe_M9,
                    "reduced dissipation currently requires the Roe family");
            if (!riemann.secondaryFlux.empty())
            {
                const auto secondary = Riemann::RiemannFlux::Resolve(riemann.secondaryFlux).Kind();
                require(secondary >= Riemann::Solver::Roe && secondary <= Riemann::Solver::Roe_M9,
                        "reduced dissipation requires a Roe-family secondary flux");
            }
        }
        const auto requireLinear = [&](const ImplicitSettings &implicit, const std::string &level)
        {
            const auto provider = EffectiveLinearProvider(implicit.linear);
            const bool assembledBlocks = implicit.jacobianAction == "assembled" && implicit.diagonal == "block";
            if (provider == "amg")
                require(!cuda && assembledBlocks, level + " CPU AMG requires assembled host full blocks");
            if (provider == "amgx")
                require(cuda && assembledBlocks && Algebra::AmgXPreconditioner::Available(),
                        level + " AmgX requires assembled CUDA full blocks and a compiled provider");
            if (cuda)
            {
                require(DeviceLinearProvider(provider), level + " CUDA linear solve requires Jacobi, AmgX defect correction or GMRES with Jacobi/AmgX");
                require(implicit.linear.cudaJacobiMapping != "componentGroup" || implicit.jacobianAction == "assembled",
                        level + " CUDA componentGroup mapping requires assembled off-diagonal blocks");
            }
        };
        requireLinear(s.implicit, "finest");
        for (index level = 1; level <= s.implicit.multigrid.levels; ++level)
            requireLinear(s.implicit.ResolveCoarseLevel(level), "pMG level " + std::to_string(level));
        if (cuda)
        {
            // Resolve the selected numerical profile without probing hardware
            // or silently downloading fields. Actual device ordinals and view
            // residency are checked by context creation and host launchers.
            require(s.execution.layout == "aos" && s.execution.fieldGrouping == "coupled",
                    "CUDA requires combined AoS equation fields");
            require(acm ? s.equation.eos == "none" : s.equation.eos == "perfectGas",
                    "CUDA supports perfect-gas compressible flow or constant-density ACM");
            require(!acm || (fp64RHS && (kernels.rhsReduction == "auto" || kernels.rhsReduction == "serial") &&
                             !kernels.rhsDoubleBuffer && !kernels.rhsHoistFaceRows.value_or(false) && s.numerics.viscousGradient == "polynomial"),
                    "CUDA ACM requires FP64 rule-order face integration with equation gradients");
            require(!rans || s.equation.rans.model == "SA" || s.equation.rans.model == "KOmegaWilcox" ||
                        s.equation.rans.model == "KOmegaSST",
                    "CUDA RANS profile " + s.equation.rans.model);
            require(s.numerics.reconstruction != "variational" || amgVR || !s.numerics.cfv.SORInstead,
                    "CUDA variational reconstruction requires Jacobi (SORInstead=false)");
        }
        require(rans || s.initialRANS.empty(), "initialRANS without a RANS model");
        if (rans)
        {
            require((s.equation.rans.model == "SA" || s.equation.rans.model == "KOmegaWilcox" ||
                     s.equation.rans.model == "KOmegaSST" || s.equation.rans.model == "RealizableKE"),
                    "RANS spatial profile " + s.equation.rans.model);
            require(s.equation.transport == (acm ? "Newtonian" : "NewtonianFourier"), "RANS requires viscous transport");
        }
        require(acm ? s.equation.eos == "none" : s.equation.eos == "perfectGas" || mixture, "EOS " + s.equation.eos);
#ifndef DNDS_USE_CANTERA
        require(!mixture, "idealGasMixture requires Cantera in this build");
#endif
        require(s.equation.transport == "inviscid" || s.equation.transport == (acm ? "Newtonian" : "NewtonianFourier"), "constitutive law " + s.equation.transport);
        require(s.equation.source == "none" || (mixture && s.equation.source == "chemical"), "volume source " + s.equation.source);
        if (mixture)
        {
            const auto &material = s.equation.mixture;
            require(!material.mechanismFile.empty(), "mixture mechanismFile");
            require(std::isfinite(material.rho0) && material.rho0 > 0 && std::isfinite(material.U0) && material.U0 > 0 &&
                        std::isfinite(material.L0) && material.L0 > 0 && std::isfinite(material.T0) && material.T0 > 0,
                    "mixture reference scales");
            require(s.equation.viscosity == 0 && s.equation.viscosityModel == "constant" &&
                        s.equation.viscosityReferenceTemperature == 1 && s.equation.sutherlandConstant == 0,
                    "mixture transport uses its material, not a perfect-gas viscosity law");
        }
        require(Riemann::RiemannFlux::Available(s.numerics.flux), "numerical flux " + s.numerics.flux);
        if (extended && !acm)
        {
            require(s.initialProfile.kind == "constant", "nonconstant extended equation initialization");
            const auto flux = Riemann::RiemannFlux::Resolve(s.numerics.flux);
            require((!mixture || flux.Kind() == Riemann::Solver::Rusanov) && !s.numerics.faceFallback,
                    "extended equation thermodynamic flux preparation/face fallback");
            require(!mixture || !riemann.useStencil || (!flux.UsesTransverseSignal() && !flux.UsesPressureStencil()),
                    "extended equation wave/pressure stencil auxiliary inputs");
            require(NumericsSettings::IsP1Limiter(s.numerics.limiter) ||
                        (!mixture && s.numerics.limiter == "LVR"),
                    "extended equation limiter");
            require(s.equation.transport != "NewtonianFourier" || s.numerics.viscousGradient == "polynomial", "extended equation viscous gradient");
            require(!s.implicit.roeDissipation, "extended equation Roe Jacobian");
        }
        require(s.initialField.Empty() || s.initialProfile.kind == "constant", "spatial overrides require a constant background profile");
        require(s.numerics.reconstruction == "constant" || s.numerics.reconstruction == "gradient" || s.numerics.reconstruction == "variational", "reconstruction " + s.numerics.reconstruction);
        require(!s.numerics.ransP1Overlay || (rans && s.numerics.reconstruction == "variational"),
                "RANS P1 overlay requires RANS and variational reconstruction");
        require(!s.numerics.ransCellCenterViscosity || rans, "cell-center turbulent viscosity requires RANS");
        require(s.implicit.sourceJacobianMode == "center" || s.implicit.sourceJacobianMode == "rhsQuadrature", "source Jacobian mode " + s.implicit.sourceJacobianMode);
        require(s.implicit.sourceJacobianMode != "rhsQuadrature" || s.numerics.reconstruction == "variational" || s.bodyForcing.enabled,
                "rhsQuadrature source Jacobian requires variational reconstruction or mean body forcing");
        require(s.implicit.sourceJacobianMode != "rhsQuadrature" || s.equation.source != "none" || rans || s.bodyForcing.enabled,
                "rhsQuadrature source Jacobian requires an active volume source");
        require(s.numerics.gradient == "leastSquares" || s.numerics.gradient == "greenGauss" || s.numerics.gradient == "ggmp", "gradient " + s.numerics.gradient);
        require(s.numerics.viscousGradient == "primitive" || s.numerics.viscousGradient == "polynomial", "viscous gradient " + s.numerics.viscousGradient);
        require(NumericsSettings::IsP1Limiter(s.numerics.limiter) || s.numerics.limiter == "LVR",
                "limiter " + s.numerics.limiter);
        require(!NumericsSettings::IsP1OnlyLimiter(s.numerics.limiter) ||
                    s.numerics.reconstruction == "gradient" || s.numerics.UsesRANSGradientLimiterAlias(),
                "Barth and WBAP_Barth require direct gradient reconstruction or a variational RANS P1 overlay");
        require(s.numerics.limiter != "WBAP" || s.numerics.reconstruction != "constant",
                "WBAP needs gradient or variational reconstruction");
        require(s.numerics.limiter != "LVR" || (s.numerics.reconstruction == "variational" && s.numerics.cfv.maxOrder >= 2), "LVR needs degree2/3 variational reconstruction");
        require(NumericsSettings::IsP1Limiter(s.numerics.p1Limiter), "P1 limiter");
        require(s.numerics.gradientCharacteristics != GradientCharacteristics::Unknown, "gradient characteristic representation");
        require(s.numerics.gradientCharacteristics != GradientCharacteristics::MatrixFree || s.equation.eos == "perfectGas",
                "matrixFree gradient characteristics require perfectGas");
        require(s.numerics.limiter != "LVR" || s.numerics.P1Limiter() != "none", "LVR requires a P1 slope limiter");
        require(!acm || !s.numerics.P1UsesWBAP() ||
                    (s.numerics.reconstruction != "gradient" && !s.numerics.ransP1Overlay),
                "ACM direct P1 limiter supports Barth or none");
        require(!s.implicit.multigrid.levels || (s.numerics.reconstruction == "variational" && s.numerics.cfv.maxOrder >= 2), "polynomial FAS requires high-order variational reconstruction");
        const auto &coarseLimiter = s.implicit.multigrid.coarseGradientLimiter;
        require(coarseLimiter.empty() || NumericsSettings::IsP1Limiter(coarseLimiter), "coarse P1 limiter");
        require(!acm || coarseLimiter.empty() || coarseLimiter == "none" || coarseLimiter == "Barth",
                "ACM coarse P1 limiter supports Barth or none");
        const auto &mirror = s.numerics.wbapMirrorBoundaries;
        for (const auto &kind : mirror.kinds)
            require(kind == "slipWall", "WBAP mirror kind must be slipWall");
        for (const auto &[zone, selected] : mirror.zones)
            require(s.boundaries.count(zone) != 0, "WBAP mirror selector references unknown boundary zone " + zone);
        for (const auto &[zone, condition] : s.boundaries)
        {
            if (mirror.Selected(zone, condition.kind))
            {
                require(condition.kind == "slipWall", "WBAP mirror requires a uniform slip wall in zone " + zone);
                require(condition.velocity == Vector3{} && s.motion.translationVelocity == Vector3{} && s.motion.angularVelocity == Vector3{},
                        "WBAP mirror supports stationary walls in a stationary frame in zone " + zone);
            }
            const bool common = condition.kind == "extrapolate" || condition.kind == "farfield" ||
                                condition.kind == "slipWall" || condition.kind == "noSlipWall" || condition.kind == "interface";
            const bool familyBC = acm ? condition.kind == "velocityInlet" || condition.kind == "pressureOutlet" : condition.kind == "totalConditionInlet" || condition.kind == "analytic" || condition.kind == "doubleMachBottom";
            require(common || familyBC, "BC zone " + zone + ": " + condition.kind);
            require(!acm || condition.thermal == "adiabatic", "ACM has no thermal wall equation");
            require(condition.kind != "doubleMachBottom" || condition.profile.kind == "doubleMachReflection", "DMR bottom requires its analytic shock profile");
            require(condition.thermal == "adiabatic" || condition.thermal == "isothermal", "thermal BC " + condition.thermal);
            require(condition.wallVelocityFrame == "mesh" || condition.wallVelocityFrame == "ground", "wall velocity frame " + condition.wallVelocityFrame);
            require(!extended || (condition.kind != "doubleMachBottom" &&
                                  (condition.kind != "analytic" ||
                                   condition.profile.kind == "constant")),
                    "extended equation boundary profile " + condition.kind);
            require(condition.kind != "noSlipWall" || s.equation.transport == (acm ? "Newtonian" : "NewtonianFourier"), "no-slip wall needs viscous transport");
        }
        if (!missing.empty())
        {
            std::string message = "Cauchy domain " + domain.placement.name + " has missing capabilities:";
            for (const auto &item : missing)
                message += "\n  " + item;
            DNDS_check_throw_info(false, message);
        }
        const std::string backend = cuda ? "cuda/" : "cpu/";
        return {{backend + (acm ? "incompressibleACM/flow4" : mixture ? "idealGasMixture/flow5+species"
                                                                      : "perfectGas/flow5") +
                     (rans ? "+" + s.equation.rans.model : ""),
                 backend + s.numerics.flux, backend + s.equation.transport,
                 "cfv/" + s.numerics.reconstruction, "cfv/" + s.numerics.limiter, "runtime/" + s.execution.communication}};
    }
}
