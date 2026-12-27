#include "Cauchy/Config/ImplicitSchedule.hpp"
#include "Cauchy/Config/SimulationConfig.hpp"
#include "Cauchy/Implicit/UpdatePolicy.hpp"
#include "Geom/Geometry/AnalyticRegion.hpp"

#include "Cauchy/IO/HDFOutputCompression.hpp"
#include "DNDS/Config/JsonPointer.hpp"
#include "DNDS/Config/JsonSchema.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "Solver/TimeIntegration/DITRCoefficients.hpp"
#include <set>
#include <numeric>
#include <optional>

namespace DNDS::Cauchy
{
    void CopyLiveImplicitControls(ImplicitSettings &dest, const ImplicitSettings &source)
    {
        dest.iterations = source.iterations;
        dest.minIterations = source.minIterations;
        dest.pseudoCFL = source.pseudoCFL;
        dest.maxPseudoCFL = source.maxPseudoCFL;
        dest.pseudoGrowth = source.pseudoGrowth;
        dest.pseudoGrowthStart = source.pseudoGrowthStart;
        dest.relaxation = source.relaxation;
        dest.ransRelaxation = source.ransRelaxation;
        dest.relativeTolerance = source.relativeTolerance;
        dest.absoluteTolerance = source.absoluteTolerance;
        dest.linear.iterations = source.linear.iterations;
        dest.linear.relativeTolerance = source.linear.relativeTolerance;
        dest.linear.absoluteTolerance = source.linear.absoluteTolerance;
    }

    std::string ImplicitScheduleMismatch(const ImplicitSettings &reference, const ImplicitSettings &candidate)
    {
        const auto signature = [](const ImplicitSettings &s)
        {
            const auto linear = [](const ImplicitSettings &level)
            {
                Json controls = level.linear;
                // Independent matrices may choose different physical layouts.
                controls.erase("matrixStorage");
                return Json{{"linear", std::move(controls)}, {"sgs", level.sgs}, {"ilu", level.ilu}, {"diagonal", level.diagonal}, {"jacobianAction", level.jacobianAction == "assembled" ? "assembled" : "directEvaluated"}};
            };
            auto result = linear(s);
            const auto &mg = s.multigrid;
            // ordered_json may relocate children when a sibling is added.
            Json schedule{{"levels", mg.levels}};
            if (mg.levels)
            {
                const auto counts = LevelSweeps(mg);
                schedule["cycles"] = mg.cycles;
                schedule["reuseCoarseRate"] = mg.reuseCoarseRate;
                // In a coordinated visit the outer iteration budget also
                // limits the number of finest corrections.
                result["iterations"] = s.iterations;
                schedule["preSmooth"] = counts.preSmoothByLevel;
                schedule["postSmooth"] = counts.postSmoothByLevel;
                schedule["coarseSmooth"] = counts.coarseSmooth;
                for (index level = 1; level <= mg.levels; ++level)
                    schedule["coarseLevelSettings"][std::to_string(level)]["solver"] = linear(s.ResolveCoarseLevel(level));
            }
            result["multigrid"] = std::move(schedule);
            return result;
        };
        const auto difference = Json::diff(signature(reference), signature(candidate));
        return difference.empty() ? std::string{} : difference.front().at("path").get<std::string>();
    }

    bool SimulationConfig::CheckLocalBatches() const
    {
        return std::any_of(Domains().begin(), Domains().end(), [](const auto &d)
                           { return d.settings.implicit.collectiveChecks; });
    }

    bool SimulationConfig::CheckTransferBatches() const
    {
        return std::any_of(Domains().begin(), Domains().end(), [](const auto &d)
                           { return d.settings.CheckTransferBatch(); });
    }

    namespace
    {
        std::string RankLinearIncompatibility(const std::vector<DomainConfig> &domains, const TimeSettings &time,
                                              const Json &root, const std::optional<std::string> &cadence)
        {
            if (domains.size() < 2 || (!time.steady && time.method == "ssprk3"))
                return "rankLocal requires an implicit multidomain solve";
            if (cadence && *cadence != "nonlinearIteration")
                return "rankLocal requires interface refresh at each nonlinear iteration";
            const bool cuda = domains.front().settings.execution.device == "cuda";
            const auto &first = root["domains"][0]["settings"];
            const bool movingTree = root.contains("treeOverset") && root.at("treeOverset").value("motionInterval", 0.) > 0;
            for (size_t i = 0; i < domains.size(); ++i)
            {
                const auto &s = domains[i].settings;
                const auto &resolved = root["domains"][i]["settings"];
                const auto &impl = s.implicit;
                const auto &method = impl.linear.method;
                if ((cuda ? method != "amgx" && method != "jacobi" : method != "ilu" && method != "sgs" && method != "jacobi") ||
                    impl.diagonal != "block" || impl.jacobianAction != "assembled" ||
                    impl.multigrid.levels || impl.sgs.exchangeBetweenSweeps ||
                    (method == "jacobi" && impl.linear.jacobiLocalSweeps != 1))
                    return "rankLocal requires assembled block Jacobi, CPU ILU/SGS or CUDA AmgX with remote values frozen per sweep";
                if (!UpdatePolicyRegistry::SupportsRankLinear(impl.updatePolicy, !time.steady && time.method == "ditr"))
                    return "rankLocal requires a compatible nonlinear update policy";
                if (!movingTree && (s.motion.angularVelocity != Vector3{} || s.motion.translationVelocity != Vector3{}))
                    return "rankLocal requires supported motion";
                if (resolved["implicit"]["linear"]["matrixStorage"] != first["implicit"]["linear"]["matrixStorage"] ||
                    impl.iterations != domains.front().settings.implicit.iterations)
                    return "rankLocal matrix storage or nonlinear iteration limits differ on " + domains[i].placement.name;
                auto equation = resolved["equation"], reference = first["equation"];
                equation.erase("acmPressureMean");
                reference.erase("acmPressureMean");
                if (equation != reference)
                    return "rankLocal requires a common equation and component schema";
            }
            return {};
        }

        bool SupportsMovingStep(const TimeSettings &time)
        {
            return !time.steady && (time.method == "bdf1" || time.method == "trapz" || time.method == "ditr" ||
                                    time.method == "esdirk2" || time.method == "esdirk3" || time.method == "esdirk4");
        }

        void ValidateForegroundMotion(const TreeForegroundSettings &body, const MeshSettings &mesh, bool moving)
        {
            DNDS_check_throw_info(std::isfinite(body.sizeMultiplier) && body.sizeMultiplier > 0 &&
                                      std::isfinite(body.sizePadding) && body.sizePadding >= 0 &&
                                      body.averageMinPasses >= 0 &&
                                      (body.sizeField == "diameter" || body.sizeField == "minimumChord" || body.sizeField == "volume" || body.sizeField == "maximumEdge"),
                                  "invalid foreground sizing controls");
            if (!body.sizeRegions.empty() || !body.sizingExclusions.empty())
            {
                const auto &cart = mesh.cartesian;
                const real floor = std::max(cart.minimumSide, std::ldexp(cart.side, -cart.maximumLevel));
                for (const auto &region : body.sizeRegions)
                {
                    DNDS_check_throw_info(std::isfinite(region.size) && region.size >= floor && region.size <= cart.baseSize,
                                          "following size must respect the BG minimum and base size");
                    (void)region.region.Build(mesh.dimension);
                }
                for (const auto &region : body.sizingExclusions)
                    (void)region.Build(mesh.dimension);
            }
            DNDS_check_throw_info(!moving || (std::isfinite(body.displacement) && body.displacement >= 0 &&
                                              std::isfinite(body.motionRadius) && body.motionRadius > 0),
                                  "moving overset needs a nonnegative travel budget and a positive motionRadius for each FG");
        }

        void ValidateImmersedWall(const DomainSettings &s)
        {
            const auto &wall = s.immersedWall;
            const bool reconstruction = wall.Reconstructed();
            DNDS_check_throw_info(std::isfinite(wall.activeToInactiveWeight) && wall.activeToInactiveWeight >= 1,
                                  "immersedWall.activeToInactiveWeight must be finite and at least one");
            if (reconstruction)
            {
                const bool acm = s.equation.system == "incompressibleACM";
                const bool gas = s.equation.system == "compressible" && s.equation.eos == "perfectGas";
                DNDS_check_throw_info(wall.Stationary() && !wall.followBand && (acm || gas) &&
                                          s.equation.source == "none" &&
                                          (s.numerics.reconstruction == "gradient" || s.numerics.reconstruction == "variational") &&
                                          !s.numerics.reconstructionSolver.UsesAMG() && !s.numerics.firstOrderConvection &&
                                          (s.equation.transport == "inviscid" || s.numerics.viscousGradient == "polynomial"),
                                      "stationary IBM requires ACM or perfect gas, direct P1 or VR relaxation and polynomial viscous gradients");
                if (s.equation.rans.model != "none")
                {
                    const auto &model = s.numerics.wallModel;
                    DNDS_check_throw_info(s.execution.fieldGrouping == "coupled" && s.equation.rans.desScale > 100 &&
                                              !model.search.enabled && model.archive.empty() &&
                                              std::all_of(s.boundaries.begin(), s.boundaries.end(), [](const auto &item)
                                                          { return item.second.wallFunction == "resolved"; }),
                                          "immersed RANS requires coupled fields and resolved walls without DES or wall station models");
                    DNDS_check_throw_info(s.equation.rans.model != "RealizableKE" || s.numerics.reconstruction != "variational" ||
                                              s.numerics.reconstructionBoundaryFromPolynomial,
                                          "immersed RealizableKE VR needs a polynomial boundary density for the dissipation target");
                }
                DNDS_check_throw_info(wall.wallPenalty >= 0 && std::isfinite(wall.wallPenalty) &&
                                          wall.absoluteCutoff >= 0 && std::isfinite(wall.absoluteCutoff),
                                      "invalid immersed fit controls");
            }
            else
                DNDS_check_throw_info(s.equation.system == "incompressibleACM" && s.equation.transport == "Newtonian" &&
                                          s.equation.viscosity > 0 && s.equation.source == "none" && s.equation.rans.model == "none" &&
                                          s.numerics.reconstruction == "gradient" && s.numerics.gradient == "greenGauss" &&
                                          s.numerics.P1Limiter() == "none" && !s.numerics.firstOrderConvection,
                                      "immersed wall requires laminar Newtonian ACM and unlimited direct Green-Gauss P1");
            const auto &cart = s.mesh.cartesian;
            if (const int side = cart.wall.symmetrySide; side >= 0)
            {
                DNDS_check_throw_info(reconstruction && side < 2 * s.mesh.dimension && !cart.periodicAxes[side / 2],
                                      "logical wall symmetry requires a nonperiodic stationary reconstructed IBM root side");
                const auto zone = cart.boundaryZones[side];
                const auto bc = s.boundaries.find(std::to_string(zone));
                DNDS_check_throw_info(bc != s.boundaries.end() && bc->second.kind == "slipWall" && bc->second.velocity == Vector3{},
                                      "logical wall symmetry requires a stationary slipWall root boundary");
                for (int other = 0; other < 2 * s.mesh.dimension; ++other)
                    DNDS_check_throw_info(side == other || cart.periodicAxes[other / 2] || cart.boundaryZones[other] != zone,
                                          "logical wall symmetry needs a distinct root boundary zone");
            }
            const bool analytic = cart.wall.file.empty();
            DNDS_check_throw_info(cart.archive.empty() || (reconstruction && !analytic && wall.Stationary()),
                                  "prebuilt Cartesian immersed input requires stationary reconstructed IBM with an imported wall");
            DNDS_check_throw_info(analytic ? !cart.solids.empty() : cart.solids.empty() && cart.wall.bodies.size() == 1,
                                  "immersed wall requires analytical disks/spheres or one closed CGNS body");
            DNDS_check_throw_info(std::isfinite(wall.followBand) && wall.followBand >= 0 &&
                                      (!wall.followBand || (analytic && cart.wallResolution > 0 &&
                                                            cart.wallResolution <= cart.baseSize && wall.followBand >= 2 * cart.wallResolution)),
                                  "immersed followBand requires analytic bodies and at least two wallResolution widths");
            if (wall.followBand)
                for (const auto &region : cart.sizeRegions)
                    DNDS_check_throw_info(region.size >= cart.wallResolution, "wallResolution must be the finest moving size request");
            DNDS_check_throw_info(wall.bodies.empty() ? cart.solids.size() <= 1 : (analytic && wall.bodies.size() == cart.solids.size() && wall.motion.center == Vector3{} && wall.motion.translationVelocity == Vector3{} && wall.motion.angularVelocity == Vector3{} && !wall.motion.trajectory),
                                  "provide either one immersed motion or an explicit table covering every analytical body");
            std::set<int> zones;
            const auto requireZone = [&](int zone)
            {
                const auto found = s.boundaries.find(std::to_string(zone));
                DNDS_check_throw_info(zones.insert(zone).second && found != s.boundaries.end() &&
                                          (found->second.kind == "noSlipWall" || (reconstruction && found->second.kind == "slipWall")) &&
                                          found->second.velocity == Vector3{} &&
                                          found->second.wallFunction == "resolved",
                                      "each immersed body needs a unique compatible stationary wall zone without another velocity");
                if (cart.archive.empty())
                    for (int a = 0; a < 2 * s.mesh.dimension; ++a)
                        DNDS_check_throw_info(cart.periodicAxes[a / 2] || cart.boundaryZones[a] != zone,
                                              "immersed wall zone cannot be shared with a Cartesian root side");
            };
            if (!analytic)
                requireZone(cart.wall.bodies.front().zone);
            for (const auto &solid : cart.solids)
            {
                DNDS_check_throw_info(solid.region.kind == "sphere", "analytical immersed walls must be disks or spheres");
                requireZone(solid.zone);
                wall.Motion(solid.id).Validate(s.mesh.dimension);
            }
            DNDS_check_throw_info(wall.maximumTravelFraction > 0 && wall.maximumTravelFraction <= .5,
                                  "immersed wall maximumTravelFraction must be in (0,0.5]");
            // IBM enforces each algebraic equation on its own stage
            // support. The full-rate sequential sweep guard applies to
            // fitted overset motion only. The tableau must still be nonsingular.
            wall.motion.Validate(s.mesh.dimension);
        }

        void RequireContractiveMotionSweep(const DITRTimeSettings &ditr)
        {
            ditr.Validate();
            const ODE::DITRCoefficients coefficients(ditr.fraction, ditr.variant == "U2R1" ? ODE::DITRVariant::U2R1 : ODE::DITRVariant::U2R2);
            DNDS_check_throw_info(std::abs(coefficients.AlgebraicSweepFactor(ditr.theta)) < 1,
                                  "moving ACM DITR requires a contractive algebraic stage sweep. Increase theta or change the intermediate fraction");
        }
        void Allowed(const Json &value, std::initializer_list<const char *> allowed, const std::string &path)
        {
            DNDS_check_throw_info(value.is_object(), "Cauchy configuration object required at " + path);
            for (const auto &[key, child] : value.items())
                DNDS_check_throw_info(std::find(allowed.begin(), allowed.end(), key) != allowed.end(), "unknown Cauchy key " + path + "/" + key);
        }
        using Origins = std::map<std::string, std::string>;
        void Origin(const Json &value, const std::string &path, const std::string &source, Origins &origins)
        {
            if ((value.is_object() || value.is_array()) && !value.empty())
                for (const auto &[key, child] : value.items())
                    Origin(child, path + "/" + Config::JsonPointer::EscapeToken(key), source, origins);
            else
                origins[path] = source;
        }
        // Dynamic array entries have no exemplar in an empty schema-default
        // vector. Complete their typed object defaults before deserialization,
        // retaining explicit leaves and their original configuration provenance.
        void CompleteObjectDefaults(Json &value, const Json &defaults, const std::string &path, Origins &origins)
        {
            DNDS_check_throw_info(value.is_object(), "Cauchy configuration object required at " + path);
            if (!defaults.empty())
                origins.erase(path);
            for (const auto &[key, child] : defaults.items())
            {
                const auto childPath = path + "/" + Config::JsonPointer::EscapeToken(key);
                if (!value.contains(key))
                {
                    value[key] = child;
                    Origin(child, childPath, "schema default", origins);
                }
                else if (child.is_object() && value[key].is_object())
                    CompleteObjectDefaults(value[key], child, childPath, origins);
            }
        }
        void CompleteArrayDefaults(Json &value, const Json &elementDefaults, const std::string &path, Origins &origins)
        {
            DNDS_check_throw_info(value.is_array(), "Cauchy configuration array required at " + path);
            for (size_t i = 0; i < value.size(); ++i)
                CompleteObjectDefaults(value[i], elementDefaults, path + "/" + std::to_string(i), origins);
        }
        void CompleteDomainEntryDefaults(Json &settings, const std::string &path, Origins &origins)
        {
            CompleteArrayDefaults(settings.at("implicit").at("convergenceConditions"), ResidualCondition{},
                                  path + "/implicit/convergenceConditions", origins);
            for (auto &[zone, condition] : settings.at("boundaries").items())
                CompleteObjectDefaults(condition, BoundarySettings{}, path + "/boundaries/" + Config::JsonPointer::EscapeToken(zone), origins);
            CompleteArrayDefaults(settings.at("numerics").at("wallModel").at("search").at("regions"), WallRayRegion{},
                                  path + "/numerics/wallModel/search/regions", origins);
            CompleteArrayDefaults(settings.at("immersedWall").at("bodies"), ImmersedBodyMotion{},
                                  path + "/immersedWall/bodies", origins);
            auto &cartesian = settings.at("mesh").at("cartesian");
            const auto base = path + "/mesh/cartesian";
            CompleteArrayDefaults(cartesian.at("meshSizeSources"), Geom::CartesianInput::CartesianMeshSourceSettings{}, base + "/meshSizeSources", origins);
            CompleteArrayDefaults(cartesian.at("sizeRegions"), CartesianSizeRegionSettings{}, base + "/sizeRegions", origins);
            CompleteArrayDefaults(cartesian.at("sizingExclusions"), CartesianRegionSettings{}, base + "/sizingExclusions", origins);
            CompleteArrayDefaults(cartesian.at("solids"), CartesianSolidRegionSettings{}, base + "/solids", origins);
            auto &bodies = cartesian.at("wall").at("bodies");
            CompleteArrayDefaults(bodies, CartesianWallBodySettings{}, base + "/wall/bodies", origins);
            for (size_t i = 0; i < bodies.size(); ++i)
                CompleteArrayDefaults(bodies[i].at("patches"), CartesianWallSelectorSettings{},
                                      base + "/wall/bodies/" + std::to_string(i) + "/patches", origins);
        }
        std::string CanonicalInputKey(const std::string &path, const std::string &key)
        {
            constexpr std::string_view suffix = "/numerics/riemann";
            for (const auto &[legacy, current] : RiemannSettings::pressureInputAliases)
                if (key == legacy && path.size() >= suffix.size() && path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0)
                    return current;
            return key;
        }
        void Merge(Json &target, const Json &patch, const std::string &path, const std::string &source, Origins &origins)
        {
            if (patch.is_object() && target.is_object())
            {
                const std::string limitedVRPath = "/numerics/limitedVR";
                const bool limitedVR = path.size() >= limitedVRPath.size() &&
                                       path.compare(path.size() - limitedVRPath.size(), limitedVRPath.size(), limitedVRPath) == 0;
                if (limitedVR && patch.contains("variant"))
                {
                    // Like an input preset, a variant selects explicit defaults
                    // for this layer; fields beside it then override them and a
                    // later layer wins. Save expanded controls and provenance.
                    target = CFV::LimitedVRSettings::ForVariant(patch.at("variant").get<std::string>());
                    Origin(target, path, source + " LVR variant defaults", origins);
                }
                if (!patch.empty())
                    origins.erase(path);
                for (const auto &[inputKey, child] : patch.items())
                {
                    const auto key = CanonicalInputKey(path, inputKey);
                    if (key != inputKey)
                    {
                        const auto value = RiemannSettings::LegacyPressureValue(inputKey, child);
                        DNDS_check_throw_info(!patch.contains(key) || value == patch.at(key), "conflicting pressure settings at " + path + "/" + key);
                        Merge(target[key], value, path + "/" + Config::JsonPointer::EscapeToken(key), source, origins);
                        continue;
                    }
                    if (!target.contains(key))
                        target[key] = child.is_object() ? Json::object() : Json();
                    Merge(target[key], child, path + "/" + Config::JsonPointer::EscapeToken(key), source, origins);
                }
                if (limitedVR)
                {
                    if (patch.contains("retention") && !patch.contains("contactExtremumRetention"))
                        Merge(target["contactExtremumRetention"], patch["retention"], path + "/contactExtremumRetention", source, origins);
                    if (patch.contains("extremumThreshold") && !patch.contains("contactExtremumThreshold"))
                        Merge(target["contactExtremumThreshold"], patch["extremumThreshold"], path + "/contactExtremumThreshold", source, origins);
                }
            }
            else
            {
                for (auto it = origins.begin(); it != origins.end();)
                    if (it->first == path || it->first.compare(0, path.size() + 1, path + "/") == 0)
                        it = origins.erase(it);
                    else
                        ++it;
                target = patch;
                Origin(target, path, source, origins);
            }
        }
    }
    Json RiemannSettings::LegacyPressureValue(std::string_view key, const Json &value)
    {
        if (key != "pressureLLFBlend")
            return value;
        DNDS_check_throw_info(value.is_boolean(), "legacy pressureLLFBlend requires a boolean");
        return Json(value.get<bool>() ? Riemann::PressureBlendFlux::LLF : Riemann::PressureBlendFlux::None);
    }
    void RiemannSettings::NormalizePressureAliases(Json &riemann)
    {
        for (const auto &[legacy, current] : pressureInputAliases)
            if (riemann.contains(legacy))
            {
                auto value = LegacyPressureValue(legacy, riemann.at(legacy));
                DNDS_check_throw_info(!riemann.contains(current) || riemann.at(current) == value, "checkpoint pressure settings conflict");
                riemann.erase(legacy);
                riemann[current] = std::move(value);
            }
    }
    SimulationConfig SimulationConfig::Resolve(const Json &input, int size, const std::vector<ConfigOverride> &overrides)
    {
        DNDS_check_throw_info(size > 0, "invalid simulation size");
        const auto inputSchema = InputSchema();
        Config::ValidatePartialJsonSchema(input, inputSchema);
        DNDS_check_throw_info(input.value("schemaVersion", 1) == 1, "unsupported Cauchy schema version");
        const auto supplied = [&](const char *section, const char *field)
        {
            const std::string pointer = std::string("/") + section + "/" + field;
            return (input.contains(section) && input.at(section).contains(field)) ||
                   std::any_of(overrides.begin(), overrides.end(), [&](const auto &override)
                               { return override.pointer == pointer; });
        };
        const auto activeDeprecatedAlias = [&](const char *section, const char *field)
        {
            const std::string pointer = std::string("/") + section + "/" + field;
            const auto active = [](const Json &value)
            { return value.is_number() && value.get<real>() >= 0; };
            if (input.contains(section) && input.at(section).contains(field) && active(input.at(section).at(field)))
                return true;
            return std::any_of(overrides.begin(), overrides.end(), [&](const auto &override)
                               { return override.pointer == pointer && active(override.value); });
        };
        DNDS_check_throw_info(!(supplied("time", "tEnd") && activeDeprecatedAlias("time", "finalTime")),
                              "specify only time.tEnd or deprecated time.finalTime");
        DNDS_check_throw_info(!(supplied("output", "checkpointInterval") && activeDeprecatedAlias("output", "interval")),
                              "specify only output.checkpointInterval or deprecated output.interval");
        const auto &schema = inputSchema.at("properties").at("defaults");
        const auto profiles = input.value("profiles", Json::object());
        DNDS_check_throw_info(profiles.is_object(), "Cauchy profiles must be named objects");
        for (const auto &[name, patch] : profiles.items())
            Config::ValidatePartialJsonSchema(patch, schema, "/profiles/" + Config::JsonPointer::EscapeToken(name));
        const auto defaults = input.value("defaults", Json::object());
        Config::ValidatePartialJsonSchema(defaults, schema, "/defaults");
        std::vector<int> allRanks(size);
        std::iota(allRanks.begin(), allRanks.end(), 0);
        const auto domains = input.value("domains", Json::array({Json{{"name", "fluid"}, {"ranks", allRanks}}}));
        DNDS_check_throw_info(domains.is_array() && !domains.empty(), "Cauchy needs at least one domain");
        auto data = std::make_shared<Data>();
        data->root = Json{{"schemaVersion", 1}, {"domains", Json::array()}, {"time", TimeSettings{}}, {"output", OutputSettings{}}, {"restart", RestartSettings{}}};
        data->root["linearCoupling"] = input.value("linearCoupling", "auto");
        Origin(data->root, "", "schema default", data->provenance);
        Origin(data->root["linearCoupling"], "/linearCoupling", input.contains("linearCoupling") ? "solver override" : "default", data->provenance);
        data->provenance.erase("/domains");
        for (index i = 0; i < index(domains.size()); ++i)
        {
            const auto &source = domains[i];
            const auto path = "/domains/" + std::to_string(i);
            Json settings = DomainSettings{};
            Origin(settings, path + "/settings", "schema default", data->provenance);
            const auto selected = source.value("profiles", std::vector<std::string>{});
            std::set<std::string> used;
            for (const auto &name : selected)
            {
                DNDS_check_throw_info(profiles.contains(name) && used.insert(name).second, "unknown/duplicate Cauchy profile " + name);
                Merge(settings, profiles[name], path + "/settings", "profile " + name, data->provenance);
            }
            Merge(settings, defaults, path + "/settings", "solver defaults", data->provenance);
            const auto patch = source.value("overrides", Json::object());
            Config::ValidatePartialJsonSchema(patch, schema, path + "/overrides");
            Merge(settings, patch, path + "/settings", "domain override", data->provenance);
            CompleteDomainEntryDefaults(settings, path + "/settings", data->provenance);
            Json resolved{{"name", source.at("name")}, {"ranks", source.value("ranks", allRanks)}, {"settings", std::move(settings)}};
            Origin(resolved["name"], path + "/name", "domain descriptor", data->provenance);
            Origin(resolved["ranks"], path + "/ranks", "domain descriptor", data->provenance);
            data->root["domains"].push_back(std::move(resolved));
        }
        for (const auto *section : {"time", "output", "restart"})
            if (input.contains(section))
                Merge(data->root[section], input[section], std::string("/") + section, "solver override", data->provenance);
        if (input.contains("treeOverset"))
        {
            auto &group = data->root["treeOverset"];
            group = TreeOversetSettings{};
            Origin(group, "/treeOverset", "schema default", data->provenance);
            Merge(group, input.at("treeOverset"), "/treeOverset", "solver override", data->provenance);
            CompleteArrayDefaults(group.at("foreground"), TreeForegroundSettings{}, "/treeOverset/foreground", data->provenance);
            for (size_t i = 0; i < group.at("foreground").size(); ++i)
            {
                auto &body = group.at("foreground")[i];
                const std::string path = "/treeOverset/foreground/" + std::to_string(i);
                CompleteArrayDefaults(body.at("sizeRegions"), CartesianSizeRegionSettings{}, path + "/sizeRegions", data->provenance);
                CompleteArrayDefaults(body.at("sizingExclusions"), CartesianRegionSettings{}, path + "/sizingExclusions", data->provenance);
            }
        }
        if (input.contains("interfaces"))
        {
            DNDS_check_throw_info(input["interfaces"].is_array(), "interfaces must be an array of directed connections");
            data->root["interfaces"] = Json::array();
            for (const auto &entry : input["interfaces"])
            {
                Config::ValidatePartialJsonSchema(entry, InterfaceSettings::schema(), "/interfaces");
                Json resolved = InterfaceSettings{};
                resolved.update(entry);
                data->root["interfaces"].push_back(std::move(resolved));
            }
            Origin(data->root["interfaces"], "/interfaces", "solver override", data->provenance);
        }
        for (const auto &override : overrides)
        {
            Json::json_pointer pointer(override.pointer);
            const auto *value = &override.value;
            Json canonicalValue;
            if (!pointer.empty())
            {
                const auto parent = pointer.parent_pointer();
                const auto key = CanonicalInputKey(parent.to_string(), pointer.back());
                if (key != pointer.back())
                {
                    canonicalValue = RiemannSettings::LegacyPressureValue(pointer.back(), *value);
                    value = &canonicalValue;
                    pointer = parent / key;
                }
            }
            DNDS_check_throw_info(!override.pointer.empty() && data->root.contains(pointer), "CLI override must target an existing resolved key: " + override.pointer);
            Merge(data->root[pointer], *value, pointer.to_string(), "CLI " + override.pointer, data->provenance);
        }
        DNDS_check_throw_info(data->root["schemaVersion"] == 1, "unsupported resolved schema version");
        const auto coupling = data->root.at("linearCoupling").get<std::string>();
        DNDS_check_throw_info(coupling == "auto" || coupling == "perDomain" || coupling == "rankLocal", "unknown linearCoupling");
        DNDS_check_throw_info(data->root["domains"].is_array() && !data->root["domains"].empty(), "resolved Cauchy configuration has no domains");
        const auto defaultCompressionChunk = [&](Json &settings, const std::string &path, const std::string &stem)
        {
            const auto field = stem + "ChunkSize";
            const auto key = path + "/" + field;
            const auto filter = settings.at(stem + "Compression").get<std::string>();
            const auto compression = ConfiguredHDFCompression(settings.at(stem + "DeflateLevel").get<int>(),
                                                              settings.at(stem + "BitshuffleLZ4").get<bool>(), filter,
                                                              settings.at(stem + "CompressionLevel").get<int>());
            if (compression.Valid() && (compression.Enabled() || filter == "auto") && data->provenance.at(key) == "schema default")
            {
                settings[field] = Serializer::HDF5Compression::defaultChunkSize;
                data->provenance[key] = "HDF5 compression requested";
            }
        };
        std::map<std::string, index> domainIndices;
        for (index iDomain = 0; iDomain < index(data->root["domains"].size()); ++iDomain)
        {
            auto &resolved = data->root["domains"][iDomain];
            Allowed(resolved, {"name", "ranks", "settings"}, "/domains");
            Config::ValidatePartialJsonSchema(resolved.at("settings"), schema, "/domains/settings");
            // CLI map merges and array replacements can introduce partial entries.
            CompleteDomainEntryDefaults(resolved["settings"], "/domains/" + std::to_string(iDomain) + "/settings", data->provenance);
            // Resolve omission through field provenance, including CLI
            // overlays, before the fully expanded settings lose that distinction.
            const auto prefix = "/domains/" + std::to_string(iDomain) + "/settings/";
            auto &origin = data->provenance.at(prefix + "implicit/collectiveChecks");
            if (origin == "schema default")
            {
                const auto &execution = resolved["settings"]["execution"];
                const bool transfer = data->provenance.at(prefix + "execution/transferPreflight") != "schema default" &&
                                      execution.at("transferPreflight") == "collective";
                const bool freshness = execution.at("haloFreshnessChecks").get<bool>();
                resolved["settings"]["implicit"]["collectiveChecks"] = transfer || freshness;
                if (transfer || freshness)
                    origin = transfer ? "explicit collective transfer" : "halo freshness audit";
            }
            auto &numerics = resolved["settings"]["numerics"];
            const auto p1Path = "/domains/" + std::to_string(iDomain) + "/settings/numerics/p1Limiter";
            const auto limiterPath = "/domains/" + std::to_string(iDomain) + "/settings/numerics/limiter";
            const auto inheritP1 = [&](const Json &limiter)
            {
                auto &origin = data->provenance.at(p1Path);
                DNDS_check_throw_info(origin == "schema default" || numerics["p1Limiter"] == limiter,
                                      "conflicting P1 limiter settings for domain " + resolved["name"].get<std::string>());
                numerics["p1Limiter"] = limiter;
                origin = "legacy P1 limiter";
            };
            // A resolved P1 configuration can contain the neutral high-order
            // selector alongside its independent, explicit P1 choice.
            if (numerics["reconstruction"] == "gradient" && data->provenance.at(limiterPath) != "schema default" &&
                (numerics["limiter"] != "none" || data->provenance.at(p1Path) == "schema default"))
                inheritP1(numerics["limiter"]);
            if (NumericsSettings::IsP1OnlyLimiter(numerics["limiter"].get<std::string>()) &&
                numerics["reconstruction"] == "variational" && numerics["ransP1Overlay"] == true)
                inheritP1(numerics["limiter"]);
            const auto &referenceLimiter = numerics["limitedVR"]["o2ReferenceLimiter"];
            if (numerics["limiter"] == "LVR" && referenceLimiter != "")
                inheritP1(referenceLimiter);
            // Coarse levels are dynamic map entries, so root defaults cannot
            // supply their omitted count/solver fields. Expand after CLI patches
            // as well; the solver patch itself stays partial for inheritance.
            for (auto &[name, level] : resolved["settings"]["implicit"]["multigrid"]["coarseLevelSettings"].items())
            {
                const Json original = level;
                level = MultigridLevelSettings{};
                for (const auto &[key, value] : level.items())
                    if (!original.contains(key))
                        Origin(value, "/domains/" + std::to_string(iDomain) + "/settings/implicit/multigrid/coarseLevelSettings/" + Config::JsonPointer::EscapeToken(name) + "/" + key,
                               "schema default", data->provenance);
                level.update(original);
            }
            const bool acm = resolved["settings"]["equation"]["system"] == "incompressibleACM";
            const auto base = "/domains/" + std::to_string(iDomain) + "/settings/implicit/";
            auto &implicit = resolved["settings"]["implicit"];
            if (implicit["residualComponents"] == Json::array({"auto"}))
            {
                implicit["residualComponents"] = ImplicitSettings{}.ResolveResidualComponents(acm);
                Origin(implicit["residualComponents"], base + "residualComponents", "equation convergence defaults", data->provenance);
            }
            if (acm)
            {
                const auto gradientKey = "/domains/" + std::to_string(iDomain) + "/settings/numerics/viscousGradient";
                if (data->provenance.at(gradientKey) == "schema default")
                {
                    resolved["settings"]["numerics"]["viscousGradient"] = "polynomial";
                    data->provenance[gradientKey] = "ACM mechanical gradients";
                }
                const auto acmDefault = [&](const std::string &name, real value)
                {
                    if (data->provenance.at(base + name) == "schema default")
                    {
                        implicit[name] = value;
                        data->provenance[base + name] = "ACM convergence defaults";
                    }
                };
                acmDefault("absoluteTolerance", 0);
                // Preserve an explicitly requested absolute-only rate check.
                acmDefault("algebraicRateTolerance", 0);
                if (implicit["algebraicRateTolerance"] == 0)
                    acmDefault("algebraicRateRelativeTolerance", .1);
            }
            defaultCompressionChunk(resolved["settings"]["mesh"], "/domains/" + std::to_string(iDomain) + "/settings/mesh", "hdf");
            DomainConfig domain{{resolved.at("name").get<std::string>(), resolved.at("ranks").get<std::vector<int>>()}, resolved.at("settings").get<DomainSettings>()};
            auto &settings = domain.settings;
            settings.motion.BindExpression(settings.mesh.dimension);
            auto &immersed = settings.immersedWall;
            immersed.motion.BindExpression(settings.mesh.dimension);
            for (auto &body : immersed.bodies)
                body.motion.BindExpression(settings.mesh.dimension);
            DNDS_check_throw_info(immersed.enabled || (!immersed.motion.trajectory &&
                                                       std::none_of(immersed.bodies.begin(), immersed.bodies.end(),
                                                                    [](const auto &body)
                                                                    { return bool(body.motion.trajectory); })),
                                  "immersed expressions require immersedWall.enabled");
            const bool requestedCoreFirst = domain.settings.numerics.cfv.coreFirst;
            domain.settings = ResolveSweepOrdering(std::move(domain.settings));
            if (requestedCoreFirst != domain.settings.numerics.cfv.coreFirst)
            {
                resolved["settings"]["numerics"]["cfv"]["coreFirst"] = domain.settings.numerics.cfv.coreFirst;
                data->provenance["/domains/" + std::to_string(iDomain) + "/settings/numerics/cfv/coreFirst"] = "Cauchy SOR logical ordering";
            }
            DNDS_check_throw_info(domainIndices.emplace(domain.placement.name, iDomain).second, "duplicate Cauchy domain name");
            const auto &s = domain.settings;
            const auto &execution = s.execution;
            const bool multi = data->root["domains"].size() > 1;
            if (multi && !data->domains.empty())
            {
                const auto &prior = data->domains.front().settings.execution;
                DNDS_check_throw_info(execution.device == prior.device && execution.communication == prior.communication &&
                                          execution.nonlinearReduction == prior.nonlinearReduction &&
                                          (execution.device != "cuda" || execution.checkAccess == prior.checkAccess),
                                      "multidomain Cauchy requires one compatible numerical backend and transport on " + domain.placement.name);
            }
            if (execution.device == "cuda" && (multi || s.immersedWall.enabled))
            {
                const auto &k = execution.kernels;
                DNDS_check_throw_info((execution.communication == "nccl") == (execution.nonlinearReduction == "nccl") &&
                                          execution.communicationExecution == "caller",
                                      "CUDA interface transfer and reduction providers must agree on " + domain.placement.name);
                DNDS_check_throw_info(!s.motion.trajectory && s.motion.translationVelocity == Vector3{} &&
                                          s.motion.angularVelocity == Vector3{} && !s.implicit.multigrid.levels &&
                                          !data->root.value("treeOverset", Json::object()).value("motionInterval", 0.),
                                      "CUDA interfaces require stationary geometry and no FAS on " + domain.placement.name);
                DNDS_check_throw_info(k.polynomialArithmetic == "fp64" && k.dissipationArithmetic == "fp64" && k.fluxArithmetic == "fp64" &&
                                          (execution.reconstructionKernel == "auto" || execution.reconstructionKernel == "fp64"),
                                      "CUDA interfaces require FP64 reconstruction and fluxes on " + domain.placement.name);
            }
            ValidateDomain(domain, size);
            ResolvedExecutionPlan::Resolve(domain);
            resolved["settings"]["equation"]["rans"]["desMode"] = domain.settings.equation.rans.desMode;
            numerics["riemann"]["dissipationMode"] = domain.settings.numerics.riemann.dissipationMode;
            data->domains.push_back(std::move(domain));
        }
        Config::ValidatePartialJsonSchema(data->root["time"], TimeSettings::schema(), "/time");
        Config::ValidatePartialJsonSchema(data->root["restart"], RestartSettings::schema(), "/restart");
        Config::ValidatePartialJsonSchema(data->root["output"], OutputSettings::schema(), "/output");
        defaultCompressionChunk(data->root["output"], "/output", "hdf");
        defaultCompressionChunk(data->root["output"], "/output", "checkpointHdf");
        data->time = data->root["time"].get<TimeSettings>();
        data->output = data->root["output"].get<OutputSettings>();
        data->output.statistics.Validate(data->time.steady);
        for (auto &domain : data->domains)
        {
            domain.settings.checkpointFullMesh = data->output.checkpointFullMesh;
            domain.settings.restartCheckCoordinates = data->output.restartCheckCoordinates;
            domain.settings.visualizationSharedMesh = data->output.visualizationSharedMesh;
            domain.settings.visualizationIncludeHoles = data->output.visualizationIncludeHoles;
            domain.settings.visualizationChunkSize = data->output.hdfChunkSize;
            domain.settings.visualizationBitshuffleLZ4 = data->output.hdfBitshuffleLZ4;
            domain.settings.visualizationCompression = data->output.hdfCompression;
            domain.settings.visualizationCompressionLevel = data->output.hdfCompressionLevel;
            domain.settings.boundaryFacialFluxes = data->output.boundaryFacialFluxes;
            domain.settings.statistics = data->output.statistics;
        }
        if (data->time.finalTime >= 0)
        {
            DNDS_check_throw_info(data->time.tEnd == 0 || data->time.tEnd == data->time.finalTime,
                                  "time.tEnd and deprecated time.finalTime differ");
            data->time.tEnd = data->time.finalTime;
            data->time.finalTime = -1;
            data->root["time"]["tEnd"] = data->time.tEnd;
            data->root["time"]["finalTime"] = -1;
            data->provenance["/time/tEnd"] = "deprecated /time/finalTime alias";
        }
        if (data->output.interval >= 0)
        {
            DNDS_check_throw_info(data->output.checkpointInterval == OutputSettings{}.checkpointInterval ||
                                      data->output.checkpointInterval == data->output.interval,
                                  "output.checkpointInterval and deprecated output.interval differ");
            data->output.checkpointInterval = data->output.interval;
            data->output.interval = -1;
            data->root["output"]["checkpointInterval"] = data->output.checkpointInterval;
            data->root["output"]["interval"] = -1;
            data->provenance["/output/checkpointInterval"] = "deprecated /output/interval alias";
        }
        std::set<std::pair<std::string, int>> receivers;
        std::optional<std::string> interfaceCadence;
        for (const auto &entry : data->root.value("interfaces", Json::array()))
        {
            Config::ValidatePartialJsonSchema(entry, InterfaceSettings::schema(), "/interfaces");
            auto connection = entry.get<InterfaceSettings>();
            DNDS_check_throw_info(domainIndices.count(connection.donor) && domainIndices.count(connection.receiver) && connection.donor != connection.receiver,
                                  "interface donor/receiver names must identify distinct configured domains");
            DNDS_check_throw_info(connection.routing == "coarseBoxes" || connection.routing == "allGatherBoundary", "unknown interface routing mode");
            DNDS_check_throw_info(connection.refreshCadence == "stageFrozen" ||
                                      connection.refreshCadence == "nonlinearIteration",
                                  "unknown interface refresh cadence");
            if (!interfaceCadence)
                interfaceCadence = connection.refreshCadence;
            else
                DNDS_check_throw_info(
                    *interfaceCadence == connection.refreshCadence,
                    "all interface connections must use one coordinated refresh cadence");
            DNDS_check_throw_info(connection.coarseBoxesPerRank > 0 && std::isfinite(connection.maxGap) && connection.maxGap >= 0, "invalid interface search bounds");
            DNDS_check_throw_info(receivers.emplace(connection.receiver, connection.receiverZone).second, "interface receiver zone has multiple incoming connections");
            const index donor = domainIndices.at(connection.donor);
            const index receiver = domainIndices.at(connection.receiver);
            if (data->domains[donor].settings.equation.system == "incompressibleACM")
                data->domains[donor].settings.connectedPressure = data->domains[receiver].settings.connectedPressure = true;
            // Packets carry code-unit state. Check the full resolved material
            // and scaling contract before allocating either domain's mesh.
            const auto &domains = data->root.at("domains");
            const auto packetEquation = [&](index domain)
            {
                auto equation = domains.at(domain).at("settings").at("equation");
                // A pressure gauge controls a nonlinear solve. It does not change
                // the packet's units, fields, or pressure differences.
                equation.erase("acmPressureMean");
                return equation;
            };
            DNDS_check_throw_info(packetEquation(donor) == packetEquation(receiver),
                                  "interface " + connection.donor + " -> " + connection.receiver +
                                      " requires identical equation, material and scaling settings");
            const auto &boundaries = data->domains[receiver].settings.boundaries;
            const auto condition = boundaries.find(std::to_string(connection.receiverZone));
            DNDS_check_throw_info(condition != boundaries.end() && condition->second.kind == "interface", "receiver zone must have an interface boundary condition");
            data->interfaces.push_back(std::move(connection));
        }
        // Admit the same schedule for every placement before auto chooses the
        // graph. Falling back to separate matrices cannot repair incompatible
        // exchange rounds. Steady input may still have the default SSPRK tag.
        if (data->time.steady || data->time.method != "ssprk3")
            for (size_t i = 1; i < data->domains.size(); ++i)
            {
                const auto &first = data->domains.front();
                const auto &other = data->domains[i];
                const auto mismatch = ImplicitScheduleMismatch(first.settings.implicit, other.settings.implicit);
                DNDS_check_throw_info(mismatch.empty(), "domains " + first.placement.name + " and " + other.placement.name +
                                                            " require a common implicit schedule, differing at /implicit" + mismatch);
            }
        // Resolve once from global settings, including on ranks with no local
        // domain. An explicit request must never silently lose donor blocks.
        if (coupling != "perDomain")
        {
            const auto reason = RankLinearIncompatibility(data->domains, data->time, data->root, interfaceCadence);
            DNDS_check_throw_info(coupling != "rankLocal" || reason.empty(), reason);
            const bool connected = data->root.contains("treeOverset") || !data->interfaces.empty();
            const bool rankLocal = reason.empty() && (connected || coupling == "rankLocal");
            if (coupling == "auto")
            {
                data->root["linearCoupling"] = rankLocal ? "rankLocal" : "perDomain";
                data->provenance["/linearCoupling"] = rankLocal ? "automatic rank-local interface correction"
                                                                : (reason.empty() ? "independent domains" : reason);
            }
            for (auto &domain : data->domains)
                domain.settings.rankLocalLinear = rankLocal;
        }
        // Explicit perDomain and auto resolved to perDomain must enter the
        // same driver, including after loading an already resolved config.
        const bool coordinated = !data->domains.front().settings.rankLocalLinear &&
                                 (data->time.steady || data->time.method != "ssprk3");
        for (auto &domain : data->domains)
            domain.settings.coordinatedLinear = coordinated;
        if (data->root.contains("treeOverset"))
        {
            const auto &group = data->treeOverset.emplace(data->root.at("treeOverset").get<TreeOversetSettings>());
            DNDS_check_throw_info(domainIndices.count(group.background), "unknown treeOverset background domain " + group.background);
            const auto bg = domainIndices.at(group.background);
            auto &background = data->domains.at(bg);
            const bool joint = group.placement == "weightedSFC";
            DNDS_check_throw_info(group.transferOrder >= 1 && group.transferOrder <= 5, "invalid TreeOverset transfer order");
            DNDS_check_throw_info(group.backgroundMinActiveIntervals >= 0, "negative treeOverset background lifetime");
            DNDS_check_throw_info(!group.foreground.empty() && background.settings.mesh.kind == "cartesian" &&
                                      (joint || (group.placement == "retain" && !group.forceCuts && !group.forceIntervalCuts)) &&
                                      (group.foregroundPolicy == "A" || group.foregroundPolicy == "B") &&
                                      group.interfaceZone > 0 && group.exposedWallZone >= 0 && group.interfaceZone != group.exposedWallZone,
                                  "treeOverset requires a Cartesian background, foregrounds and valid placement, policy and zones");
            for (real value : {group.clearance, group.overlap, group.loadTolerance, group.localityTolerance})
                DNDS_check_throw_info(std::isfinite(value) && value >= 0, "invalid treeOverset margin or tolerance");
            DNDS_check_throw_info(!joint || background.placement.ranks.size() == size_t(size),
                                  "weightedSFC requires the supplied common communicator on every mesh");
            DNDS_check_throw_info(!interfaceCadence || *interfaceCadence == "nonlinearIteration",
                                  "overset and surface connections require a common nonlinearIteration cadence");
            const auto &startup = group.initialRate;
            DNDS_check_throw_info(startup.traceSweeps > 0 && startup.outerIterations > 0 && startup.krylovIterations > 0 &&
                                      startup.subspace > 0 && startup.subspace <= startup.krylovIterations &&
                                      (startup.mode == "check" || startup.mode == "pressure" ||
                                       startup.mode == "coupled" || startup.mode == "pressureThenCoupled"),
                                  "invalid overset initial-rate policy or iteration counts");
            for (real value : {startup.velocityScale, startup.maxPressure, startup.maxVelocity, startup.maxMomentumRate})
                DNDS_check_throw_info(std::isfinite(value) && value > 0, "invalid overset initial-rate limit");
            const bool moving = group.motionInterval > 0;
            DNDS_check_throw_info(!startup.checkEndpoint || (moving && background.settings.equation.system == "incompressibleACM"),
                                  "overset endpoint continuity checks require moving ACM");
            if (moving && background.settings.equation.system == "incompressibleACM" && data->time.method == "ditr")
                RequireContractiveMotionSweep(data->time.ditr);
            DNDS_check_throw_info((group.foregroundPolicy == "B" || (!group.suppressCompetition && !group.nextGapError)) &&
                                      (!group.nextGapError || (std::isfinite(*group.nextGapError) && *group.nextGapError >= 0)),
                                  "competition requires policy B and a finite nonnegative gap error when supplied");
            DNDS_check_throw_info(std::isfinite(group.motionInterval) && group.motionInterval >= 0,
                                  "invalid overset motion interval");
            DNDS_check_throw_info(!moving || (SupportsMovingStep(data->time) &&
                                              group.foregroundPolicy == "B" && !group.exposedWallZone && data->interfaces.empty() &&
                                              data->domains.size() == group.foreground.size() + 1 && !data->output.statistics.enabled),
                                  "moving overset requires a single fitted B group, a one-step implicit method and no fixed-mesh statistics");
            auto reference = Json(background.settings.equation);
            reference.erase("acmPressureMean");
            const auto admit = [&](index d, const std::vector<int> &zones)
            {
                auto &domain = data->domains.at(d);
                auto &settings = domain.settings;
                auto equation = Json(settings.equation);
                settings.connectedPressure = settings.equation.system == "incompressibleACM";
                settings.movingOverset = moving;
                equation.erase("acmPressureMean");
                DNDS_check_throw_info(equation == reference && settings.mesh.dimension == background.settings.mesh.dimension &&
                                          ((d != bg && moving) || (!settings.motion.trajectory && settings.motion.angularVelocity == Vector3{} && settings.motion.translationVelocity == Vector3{})) &&
                                          !settings.implicit.multigrid.levels && !settings.bodyForcing.enabled,
                                      "treeOverset requires fixed BG, admissible FG motion and a common equation, units and dimension");
                DNDS_check_throw_info(!joint || domain.placement.ranks == background.placement.ranks,
                                      "weightedSFC requires identical ordered rank groups");
                for (int zone : zones)
                {
                    DNDS_check_throw_info(zone > 0 && receivers.emplace(domain.placement.name, zone).second, "duplicate treeOverset receiver zone");
                    const auto key = std::to_string(zone);
                    auto [it, inserted] = settings.boundaries.try_emplace(key);
                    if (inserted)
                    {
                        it->second.kind = "interface";
                        auto &value = data->root["domains"][d]["settings"]["boundaries"][key];
                        value = it->second;
                        Origin(value, "/domains/" + std::to_string(d) + "/settings/boundaries/" + key, "treeOverset receiver", data->provenance);
                    }
                    DNDS_check_throw_info(it->second.kind == "interface", "treeOverset receiver conflicts with a physical BC");
                }
            };
            admit(bg, {group.interfaceZone});
            const auto requireWall = [&](index domain, int zone)
            {
                const auto &conditions = data->domains.at(domain).settings.boundaries;
                const auto it = conditions.find(std::to_string(zone));
                DNDS_check_throw_info(zone > 0 && it != conditions.end() && (it->second.kind == "slipWall" || it->second.kind == "noSlipWall"),
                                      "treeOverset wall needs a positive zone with a wall condition");
            };
            if (group.exposedWallZone)
                requireWall(bg, group.exposedWallZone);
            std::set<index> members{bg};
            std::set<std::string> distanceArchives;
            for (const auto &body : group.foreground)
            {
                DNDS_check_throw_info(domainIndices.count(body.domain), "unknown treeOverset foreground domain " + body.domain);
                const auto d = domainIndices.at(body.domain);
                DNDS_check_throw_info(body.wallZones.empty() || body.wallDistanceSource == "preprocess" ||
                                          (body.wallDistanceSource == "archive" && !body.wallDistanceArchive.empty()),
                                      "treeOverset foreground " + body.domain + " needs wallDistanceSource=preprocess or archive with wallDistanceArchive. Legacy unkeyed nodal vectors are insufficient");
                DNDS_check_throw_info(body.wallDistanceArchive.empty() || (!body.wallZones.empty() && distanceArchives.insert(body.wallDistanceArchive).second),
                                      "fitted archives require one unique path per wall-bearing foreground");
                ValidateForegroundMotion(body, background.settings.mesh, moving);
                DNDS_check_throw_info(members.insert(d).second && data->domains[d].settings.mesh.kind == "unstructured" &&
                                          (!body.wallZones.empty() || group.foreground.size() == 1) && !body.farZones.empty() &&
                                          std::isfinite(body.nodalDistanceError) && body.nodalDistanceError >= 0,
                                      "treeOverset requires distinct unstructured foregrounds with far zones and wall zones for competition");
                for (real x : body.solidPoint)
                    DNDS_check_throw_info(std::isfinite(x), "invalid interior solid point");
                for (int wall : body.wallZones)
                    requireWall(d, wall);
                admit(d, body.farZones);
            }
        }
        for (const auto &domain : data->domains)
        {
            DNDS_check_throw_info(!domain.settings.motion.trajectory ||
                                      (data->treeOverset && data->treeOverset->motionInterval > 0 &&
                                       domain.placement.name != data->treeOverset->background),
                                  "domain motion expressions require a moving overset foreground");
            for (const auto &[zone, condition] : domain.settings.boundaries)
                DNDS_check_throw_info(condition.kind != "interface" || receivers.count({domain.placement.name, std::stoi(zone)}), "interface boundary has no incoming connection");
        }
        const std::vector<std::string> timeMethods{"ssprk3", "bdf1", "bdf2", "trapz", "esdirk2", "esdirk3", "esdirk4", "ditr"};
        DNDS_check_throw_info(std::find(timeMethods.begin(), timeMethods.end(), data->time.method) != timeMethods.end() && std::isfinite(data->time.dt) && data->time.dt > 0 && data->time.steps >= 0 &&
                                  std::isfinite(data->time.tEnd) && data->time.tEnd >= 0 && data->time.finalTime == -1 && std::isfinite(data->time.cfl) && data->time.cfl >= 0 &&
                                  std::isfinite(data->time.wallSeconds) && data->time.wallSeconds >= 0 && data->time.maxRetries >= 0,
                              "Cauchy requires an available time method, positive dt and nonnegative steps");
        DNDS_check_throw_info(std::isfinite(data->time.steadyTolerance) && data->time.steadyTolerance >= 0 && data->time.steadyMinSteps >= 0, "invalid steady stopping controls");
        data->time.ditr.Validate();
        DNDS_check_throw_info(!data->time.ditr.confirmations || data->time.method == "ditr",
                              "DITR confirmations require the ditr time method");
        data->time.positivity.Validate();
        data->time.ValidateSourceIntegration();
        if (data->time.sourceSplitting == "strang")
        {
            DNDS_check_throw_info(std::any_of(data->domains.begin(), data->domains.end(), [](const auto &domain)
                                              { return domain.settings.equation.source == "chemical"; }),
                                  "Strang source splitting requires a configured chemical source");
            DNDS_check_throw_info(data->time.method != "bdf2",
                                  "Strang source splitting only supports single-step time methods (multistep BDF2 is forbidden)");
            DNDS_check_throw_info(!data->time.steady,
                                  "Strang source splitting is incompatible with steady BDF1 mode");
        }
        if (data->time.steady)
        {
            if (data->time.positivity.enabled)
            {
                data->time.positivity.enabled = false;
                data->root["time"]["positivity"]["enabled"] = false;
                data->provenance["/time/positivity/enabled"] = "BDF1 steady limit";
            }
            data->time.method = "bdf1";
            data->time.steps = std::min(index(1), data->time.steps);
            data->time.tEnd = data->time.cfl = 0;
            data->time.maxRetries = 0;
            data->time.steadyMinSteps = std::min(index(1), data->time.steadyMinSteps);
            const Json effective = data->time;
            for (const auto *name : {"method", "steps", "tEnd", "cfl", "maxRetries", "steadyMinSteps"})
                if (data->root["time"][name] != effective[name])
                {
                    data->root["time"][name] = effective[name];
                    data->provenance[std::string("/time/") + name] = "BDF1 steady limit";
                }
        }
        for (const auto &domain : data->domains)
        {
            DNDS_check_throw_info(data->time.method != "ssprk3" || !domain.settings.implicit.multigrid.levels, "polynomial FAS requires an implicit time method");
            DNDS_check_throw_info(domain.settings.equation.system != "incompressibleACM" || data->time.method != "ssprk3",
                                  "SSPRK3 cannot advance the algebraic ACM continuity equation");
            DNDS_check_throw_info(domain.settings.equation.system != "incompressibleACM" || !data->time.positivity.enabled,
                                  "ACM has no thermodynamic physical timestep restriction");
            if (data->time.method == "ditr")
                data->time.ditr.ResolveControls(domain.settings.implicit);
        }
        for (const int zone : data->output.forceZones)
            DNDS_check_throw_info(std::any_of(data->domains.begin(), data->domains.end(), [&](const auto &domain)
                                              { return domain.settings.boundaries.count(std::to_string(zone)); }),
                                  "force zone " + std::to_string(zone) + " has no boundary condition in any domain");
        const std::vector<std::string> diagnosticLevels{"trace", "debug", "info", "warn", "error", "critical", "off"};
        DNDS_check_throw_info(data->output.interval == -1 && data->output.checkpointInterval >= 0 && data->output.visualizationInterval >= -1 &&
                                  std::isfinite(data->output.checkpointTimeInterval) && data->output.checkpointTimeInterval >= 0 &&
                                  std::isfinite(data->output.visualizationTimeInterval) && data->output.visualizationTimeInterval >= -1 &&
                                  std::isfinite(data->output.endpointSnapRelativeTolerance) && data->output.endpointSnapRelativeTolerance >= 0 &&
                                  data->output.consoleInterval >= 0 && data->output.historyInterval > 0 && data->output.historySegmentRows > 0 &&
                                  data->output.historyPrecision >= 1 && data->output.historyPrecision <= std::numeric_limits<real>::max_digits10 &&
                                  data->output.implicit.consoleInterval >= 0 && data->output.implicit.historyInterval > 0 &&
                                  data->output.implicit.checkpointInterval >= 0 && data->output.implicit.visualizationInterval >= -1 &&
                                  data->output.implicit.immersedWallInterval >= 0 &&
                                  (data->output.consoleColor == "auto" || data->output.consoleColor == "always" || data->output.consoleColor == "never") &&
                                  (data->output.consoleBold == "auto" || data->output.consoleBold == "always" || data->output.consoleBold == "never") &&
                                  std::find(diagnosticLevels.begin(), diagnosticLevels.end(), data->output.diagnostics.level) != diagnosticLevels.end() &&
                                  data->output.diagnostics.maxBytes > 0 && data->output.diagnostics.rotatedFiles > 0 &&
                                  !data->output.prefix.empty() &&
                                  !data->output.control.host.empty() &&
                                  data->output.control.port >= 0 && data->output.control.port <= 65535 &&
                                  data->output.control.portScanCount >= 1,
                              "invalid Cauchy output controls");
        const auto vtkCompression = ConfiguredHDFCompression(data->output.hdfDeflateLevel, data->output.hdfBitshuffleLZ4,
                                                             data->output.hdfCompression, data->output.hdfCompressionLevel);
        const auto checkpointCompression = ConfiguredHDFCompression(data->output.checkpointHdfDeflateLevel, data->output.checkpointHdfBitshuffleLZ4,
                                                                    data->output.checkpointHdfCompression, data->output.checkpointHdfCompressionLevel);
        DNDS_check_throw_info(vtkCompression.Valid() && checkpointCompression.Valid() &&
                                  data->output.hdfChunkSize >= 0 && (!vtkCompression.Enabled() || data->output.hdfChunkSize > 0) &&
                                  data->output.checkpointHdfChunkSize >= 0 && (!checkpointCompression.Enabled() || data->output.checkpointHdfChunkSize > 0),
                              "Cauchy HDF output requires a valid filter and level and a positive chunk size when compressed");
        const auto internalVisualization = data->output.implicit.visualizationInterval < 0
                                               ? data->output.implicit.checkpointInterval
                                               : data->output.implicit.visualizationInterval;
        const auto hasInternalSnapshots = [](const auto &locations, const char *field)
        {
            bool internal = false;
            for (const auto &location : locations)
            {
                const bool acceptedStep = location.stage == -1 && location.iteration == -1;
                const bool nonlinearUpdate = location.stage >= 0 && location.iteration > 0;
                DNDS_check_throw_info(location.step > 0 && (acceptedStep || nonlinearUpdate),
                                      std::string(field) + " requires a positive step and either stage=iteration=-1 or stage>=0 and iteration>0");
                internal = internal || nonlinearUpdate;
            }
            return internal;
        };
        const bool selectedInternalCheckpoint = hasInternalSnapshots(data->output.checkpointSnapshots, "output.checkpointSnapshots");
        const bool selectedInternalVisualization = hasInternalSnapshots(data->output.visualizationSnapshots, "output.visualizationSnapshots");
        const bool internalCheckpointEnabled = data->output.implicit.checkpointInterval > 0 || selectedInternalCheckpoint;
        const bool internalVisualizationEnabled = internalVisualization > 0 || selectedInternalVisualization;
        const bool internalWall = data->output.implicit.immersedWallInterval > 0;
        DNDS_check_throw_info((!data->output.immersedWall && !internalWall) ||
                                  (data->domains.size() == 1 && data->domains.front().settings.immersedWall.enabled),
                              "physical immersed-wall output requires an IBM domain");
        for (const auto &domain : data->domains)
        {
            const auto &s = domain.settings;
            DNDS_check_throw_info(s.mesh.kind != "cartesian" || s.mesh.cartesian.wall.symmetrySide < 0 || s.immersedWall.enabled,
                                  "logical wall symmetry requires stationary reconstructed IBM");
            if (!s.immersedWall.enabled)
                continue;
            DNDS_check_throw_info(data->domains.size() == 1 && domain.placement.ranks.size() == size_t(size) &&
                                      !data->treeOverset && data->interfaces.empty() && s.mesh.kind == "cartesian" &&
                                      (s.execution.device == "cpu" || s.immersedWall.Reconstructed()) && !s.bodyForcing.enabled && !s.implicit.multigrid.levels &&
                                      s.motion.angularVelocity == Vector3{} && s.motion.translationVelocity == Vector3{},
                                  "immersed wall requires one Cartesian tree without overset, FAS or body forcing. Moving and projected walls require CPU");
            DNDS_check_throw_info((s.immersedWall.Reconstructed() || SupportsMovingStep(data->time)) && !s.statistics.enabled,
                                  "immersed wall requires single-step implicit evolution without fixed-mask statistics");
            DNDS_check_throw_info((!internalCheckpointEnabled && !internalVisualizationEnabled) ||
                                      s.immersedWall.SupportsIterationBoundary(data->time.steady),
                                  "immersed iteration output requires stationary walls in a steady solve");
            ValidateImmersedWall(s);
        }
        DNDS_check_throw_info(!internalCheckpointEnabled || data->domains.size() == 1,
                              "exact internal checkpoints currently require one domain");
        DNDS_check_throw_info((!internalCheckpointEnabled && !internalVisualizationEnabled && !internalWall) ||
                                  data->time.steady || data->time.method != "ssprk3",
                              "internal-iteration output requires an implicit method");
        return SimulationConfig(std::move(data));
    }
    SimulationConfig SimulationConfig::WithImmersedTrajectory(std::shared_ptr<const PrescribedTrajectory> trajectory) const
    {
        DNDS_check_throw_info(trajectory && Domains().size() == 1 && Domains().front().settings.immersedWall.enabled,
                              "prescribed immersed motion requires an enabled immersed domain");
        auto data = std::make_shared<Data>(*_data);
        auto &s = data->domains.front().settings;
        DNDS_check_throw_info(s.immersedWall.bodies.empty(), "a body ID is required with an immersed motion table");
        DNDS_check_throw_info(s.immersedWall.motion.exprtk.exprs.empty(), "immersed trajectory already supplied by ExprTk");
        s.immersedWall.motion.trajectory = std::move(trajectory);
        s.immersedWall.motion.Validate(s.mesh.dimension);
        ValidateImmersedWall(s);
        DNDS_check_throw_info(SupportsMovingStep(data->time), "prescribed IBM motion requires single-step implicit time integration");
        return SimulationConfig(std::move(data));
    }

    SimulationConfig SimulationConfig::WithImmersedTrajectory(index body, std::shared_ptr<const PrescribedTrajectory> trajectory) const
    {
        DNDS_check_throw_info(trajectory && Domains().size() == 1 && Domains().front().settings.immersedWall.enabled,
                              "prescribed immersed motion requires an enabled immersed domain");
        auto data = std::make_shared<Data>(*_data);
        auto &s = data->domains.front().settings;
        for (auto &entry : s.immersedWall.bodies)
            if (entry.body == body)
            {
                DNDS_check_throw_info(entry.motion.exprtk.exprs.empty(), "immersed trajectory already supplied by ExprTk");
                entry.motion.trajectory = std::move(trajectory);
                entry.motion.Validate(s.mesh.dimension);
                ValidateImmersedWall(s);
                DNDS_check_throw_info(SupportsMovingStep(data->time), "prescribed IBM motion requires single-step implicit time integration");
                return SimulationConfig(std::move(data));
            }
        DNDS_check_throw_info(false, "unknown immersed motion table ID");
        return *this;
    }

    SimulationConfig SimulationConfig::WithTrajectory(const std::string &foreground,
                                                      std::shared_ptr<const PrescribedTrajectory> trajectory) const
    {
        DNDS_check_throw_info(trajectory && TreeOverset() && TreeOverset()->motionInterval > 0 &&
                                  foreground != TreeOverset()->background,
                              "a prescribed trajectory needs a moving FG");
        auto data = std::make_shared<Data>(*_data);
        auto found = std::find_if(data->domains.begin(), data->domains.end(), [&](const auto &domain)
                                  { return domain.placement.name == foreground; });
        DNDS_check_throw_info(found != data->domains.end(), "unknown prescribed foreground");
        DNDS_check_throw_info(found->settings.motion.exprtk.exprs.empty(), "FG trajectory already supplied by ExprTk");
        found->settings.motion.trajectory = std::move(trajectory);
        found->settings.motion.Validate(found->settings.mesh.dimension);
        return SimulationConfig(std::move(data));
    }
    std::vector<DomainRankGroup> SimulationConfig::RankGroups() const
    {
        std::vector<DomainRankGroup> result;
        for (const auto &domain : _data->domains)
            result.push_back(domain.placement);
        return result;
    }
    SimulationConfig SimulationConfig::ResolveCollective(const Json &input, MPI_Comm comm, const std::vector<ConfigOverride> &overrides)
    {
        DNDS_check_throw_info(comm != MPI_COMM_NULL, "Cauchy config needs a simulation communicator");
        int size = 0, rank = 0, valid = 1;
        MPI_Comm_size(comm, &size);
        MPI_Comm_rank(comm, &rank);
        std::optional<SimulationConfig> result;
        std::string error, serialized;
        try
        {
            result = Resolve(input, size, overrides);
            serialized = Json{{"root", result->Root()}, {"provenance", result->Provenance()}}.dump();
            DNDS_check_throw_info(serialized.size() <= 16 * 1024 * 1024, "Cauchy resolved configuration exceeds 16 MiB");
        }
        catch (const std::exception &exception)
        {
            MPI::AbortIfSolverFailure("Cauchy configuration rejected");
            error = exception.what();
            valid = 0;
        }
        valid = MPI::AllreduceValue<MPI::Reduction::Min>(valid, comm);
        DNDS_check_throw_info(valid, "Cauchy configuration rejected on a rank: " + error);
        int length = rank == 0 ? int(serialized.size()) : 0;
        MPI_Bcast(&length, 1, MPI_INT, 0, comm);
        std::string reference = rank == 0 ? serialized : std::string(size_t(length), '\0');
        MPI_Bcast(reference.data(), length, MPI_CHAR, 0, comm);
        valid = reference == serialized;
        valid = MPI::AllreduceValue<MPI::Reduction::Min>(valid, comm);
        MPI::CheckPreflight(valid, "Cauchy resolved configuration differs between simulation ranks");
        return std::move(*result);
    }
}
