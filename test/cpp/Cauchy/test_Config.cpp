#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"
#include "Cauchy/Config/SimulationConfig.hpp"
#include "Cauchy/Config/CUDAKernelDefaults.hpp"
#include "Cauchy/Config/CUDARHSKernelSelector.hpp"
#include "DNDS/Algebra/AmgXPreconditioner.hpp"
#include "Cauchy/Multigrid/PolynomialMultigrid.hpp"
#include "Cauchy/Implicit/NonlinearIteration.hpp"

namespace C = DNDS::Cauchy;
TEST_CASE("Boundary map overrides complete new zones and preserve existing provenance")
{
    C::Json input;
    input["defaults"]["boundaries"]["3"]["kind"] = "farfield";
    const std::string path = "/domains/0/settings/boundaries";
    const C::Json patch{{"5", {{"kind", "slipWall"}, {"integrateFlux", true}}}};
    const auto config = C::SimulationConfig::Resolve(input, 1, {{path, patch}});
    const auto &conditions = config.Domains()[0].settings.boundaries;
    CHECK(conditions.at("3").kind == "farfield");
    CHECK(conditions.at("5").kind == "slipWall");
    CHECK(conditions.at("5").integrateFlux);
    CHECK(conditions.at("5").thermal == C::BoundarySettings{}.thermal);
    CHECK(conditions.at("3").wallFunction == "resolved");
    CHECK(config.Provenance().at(path + "/3/kind") == "solver defaults");
    CHECK(config.Provenance().at(path + "/5/kind") == "CLI " + path);
    CHECK(config.Provenance().at(path + "/5/profile/period") == "schema default");
}

TEST_CASE("RANS wall functions are selected per viscous SA or SST wall")
{
    C::Json input;
    auto &s = input["defaults"];
    s["equation"] = {{"transport", "NewtonianFourier"}, {"viscosity", 1e-5}, {"rans", {{"model", "SA"}}}};
    s["numerics"] = {{"faceFallback", false}, {"viscousGradient", "polynomial"}};
    s["boundaries"] = {{"2", {{"kind", "noSlipWall"}, {"wallFunction", "nicholsNelson"}}},
                       {"3", {{"kind", "noSlipWall"}}}};
    auto settings = C::SimulationConfig::Resolve(input, 1).Domains().at(0).settings;
    CHECK(settings.boundaries.at("2").wallFunction == "nicholsNelson");
    CHECK(settings.boundaries.at("3").wallFunction == "resolved");
    s["boundaries"]["2"]["wallFunction"] = "allmarasKnopp";
    CHECK_NOTHROW(C::SimulationConfig::Resolve(input, 1));
    s["boundaries"]["2"]["kind"] = "slipWall";
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 1));
    s["boundaries"]["2"]["kind"] = "noSlipWall";
    s["equation"]["rans"]["model"] = "none";
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 1));
}

TEST_CASE("Cartesian dynamic config entries expand nested typed defaults with CLI provenance")
{
    C::Json input{{"defaults", {{"mesh", {{"kind", "cartesian"}, {"dimension", 2}}}}}};
    auto &cartesian = input["defaults"]["mesh"]["cartesian"];
    cartesian["sizeRegions"] = C::Json::array({{{"region", {{"kind", "sphere"}, {"radius", .2}}}, {"size", .05}}});
    cartesian["solids"] = C::Json::array({{{"id", 7}, {"region", {{"kind", "sphere"}, {"center", {.5, .5, 0}}}}}});
    cartesian["wall"] = {{"file", "not-opened-by-config.cgns"},
                         {"bodies", C::Json::array({{{"id", 9}, {"name", "wall"}, {"patches", C::Json::array({{{"nameOrPath", "WALL"}}, {{"id", 17}}})}}})}};
    const auto configured = C::SimulationConfig::Resolve(input, 1);
    const auto &mesh = configured.Domains()[0].settings.mesh.cartesian;
    REQUIRE(mesh.sizeRegions.size() == 1);
    REQUIRE(mesh.solids.size() == 1);
    REQUIRE(mesh.wall.bodies.size() == 1);
    CHECK(mesh.sizeRegions[0].region.axes == C::CartesianRegionSettings{}.axes);
    CHECK(mesh.sizeRegions[0].region.radius == .2);
    CHECK(mesh.solids[0].zone == 2);
    CHECK(mesh.solids[0].region.radius == C::CartesianRegionSettings{}.radius);
    CHECK(mesh.wall.bodies[0].size == 0);
    REQUIRE(mesh.wall.bodies[0].patches.size() == 2);
    CHECK(mesh.wall.bodies[0].patches[0].id == -1);
    CHECK(mesh.wall.bodies[0].patches[1].nameOrPath.empty());
    const std::string base = "/domains/0/settings/mesh/cartesian/sizeRegions/0/region/";
    CHECK(configured.Provenance().at(base + "axes/0/0") == "schema default");
    CHECK(configured.Provenance().at(base + "radius") == "solver defaults");

    // Defaults are materialized before CLI pointer lookup, including a field
    // omitted from the original nested object. Explicit CLI values win.
    const auto cli = C::SimulationConfig::Resolve(input, 1, {{base + "radius", .3}});
    CHECK(cli.Domains()[0].settings.mesh.cartesian.sizeRegions[0].region.radius == .3);
    CHECK(cli.Provenance().at(base + "radius") == "CLI " + base + "radius");
    const auto missing = C::SimulationConfig::Resolve(input, 1, {{base + "halfLength", .7}});
    CHECK(missing.Domains()[0].settings.mesh.cartesian.sizeRegions[0].region.halfLength == .7);

    // Replacing the entire array through CLI introduces new partial entries;
    // they receive defaults without replacing the explicit rotated frame.
    const C::Json axes = {{0, -1, 0}, {1, 0, 0}, {0, 0, 1}};
    const C::Json replacement = C::Json::array({{{"size", .03},
                                                 {"region", {{"kind", "box"}, {"halfExtents", {.3, .2, 0}}, {"axes", axes}}}}});
    const auto replaced = C::SimulationConfig::Resolve(input, 1,
                                                       {{"/domains/0/settings/mesh/cartesian/sizeRegions", replacement}});
    const auto &region = replaced.Domains()[0].settings.mesh.cartesian.sizeRegions[0].region;
    CHECK(region.kind == "box");
    CHECK(region.axes[0][1] == -1);
    CHECK(region.center == C::CartesianRegionSettings{}.center);
    CHECK(replaced.Provenance().at(base + "center/0") == "schema default");
    CHECK(replaced.Provenance().at(base + "axes/0/1") == "CLI /domains/0/settings/mesh/cartesian/sizeRegions");

    auto invalid = input;
    invalid["defaults"]["mesh"]["cartesian"]["sizeRegions"][0]["region"]["unknown"] = 1;
    CHECK_THROWS(C::SimulationConfig::Resolve(invalid, 1));
    invalid = input;
    invalid["defaults"]["mesh"]["cartesian"]["solids"] = 1;
    CHECK_THROWS(C::SimulationConfig::Resolve(invalid, 1));
    invalid = input;
    invalid["defaults"]["mesh"]["cartesian"]["sizeRegions"][0]["region"]["axes"] = axes;
    CHECK_THROWS(C::SimulationConfig::Resolve(invalid, 1)); // sphere axes must remain identity
}
TEST_CASE("Output and partition archives configure independent chunking and compression")
{
    const auto defaults = C::SimulationConfig::Resolve(C::Json::object(), 1);
    CHECK(defaults.Output().hdfCompression == "auto");
    CHECK(defaults.Output().checkpointHdfCompression == "auto");
    CHECK(defaults.Output().hdfChunkSize == 65536);
    CHECK(defaults.Output().checkpointHdfChunkSize == 65536);
    CHECK(defaults.Output().hdfDeflateLevel == 0);
    CHECK(defaults.Output().checkpointHdfDeflateLevel == 0);
    CHECK(defaults.Domains()[0].settings.visualizationChunkSize == 65536);
    CHECK(defaults.Domains()[0].settings.mesh.hdfCompression == "auto");
    CHECK(defaults.Domains()[0].settings.mesh.hdfChunkSize == 65536);
    CHECK(defaults.Domains()[0].settings.mesh.hdfDeflateLevel == 0);
    const auto contiguous = C::SimulationConfig::Resolve({{"output", {{"hdfCompression", "none"}, {"checkpointHdfChunkSize", 0}}}}, 1);
    CHECK(contiguous.Output().hdfChunkSize == 0);
    CHECK(contiguous.Output().checkpointHdfChunkSize == 0);
    const auto compressed = C::SimulationConfig::Resolve({{"output", {{"hdfDeflateLevel", 4}}}}, 1);
    CHECK(compressed.Output().hdfChunkSize == 65536);
    auto legacy = compressed.Root();
    legacy["output"].erase("hdfChunkSize");
    const auto restoreOutput = C::SimulationConfig::Resolve({{"restart", {{"policies", {{"/output", "fromCheckpoint"}}}}}}, 1);
    CHECK(restoreOutput.WithCheckpointConfiguration(legacy, 1).Output().hdfChunkSize == 65536);
    C::Json input{{"output", {{"hdfChunkSize", 65536}, {"hdfDeflateLevel", 4}, {"checkpointHdfChunkSize", 65536}, {"checkpointHdfDeflateLevel", 4}}},
                  {"defaults", {{"mesh", {{"hdfChunkSize", 65536}, {"hdfDeflateLevel", 5}}}}}};
    const auto config = C::SimulationConfig::Resolve(input, 1);
    CHECK(config.Output().checkpointHdfDeflateLevel == 4);
    CHECK(config.Domains()[0].settings.visualizationChunkSize == 65536);
    for (const auto pointer : {"/output/hdf", "/output/checkpointHdf", "/defaults/mesh/hdf"})
    {
        auto changed = input;
        changed[C::Json::json_pointer(std::string(pointer) + "ChunkSize")] = 0;
        CHECK_THROWS(C::SimulationConfig::Resolve(changed, 1));
        changed[C::Json::json_pointer(std::string(pointer) + "DeflateLevel")] = 0;
        CHECK_NOTHROW(C::SimulationConfig::Resolve(changed, 1));
        changed[C::Json::json_pointer(std::string(pointer) + "ChunkSize")] = -1;
        CHECK_THROWS(C::SimulationConfig::Resolve(changed, 1));
    }
}
TEST_CASE("Cauchy case accepts an editor schema reference")
{
    const auto config = C::SimulationConfig::Resolve({{"$schema", "../cauchy_schema.json"}}, 1);
    CHECK_FALSE(config.Root().contains("$schema"));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"$schema", 1}}, 1));
}
TEST_CASE("Gradient characteristics default to automatic with inverse fallback opt-in")
{
    const auto defaults = C::SimulationConfig::Resolve(C::Json::object(), 1);
    CHECK(defaults.Domains()[0].settings.numerics.gradientCharacteristics == C::GradientCharacteristics::Auto);
    CHECK_FALSE(defaults.Domains()[0].settings.numerics.characteristicFallbackCheck);
    for (const auto mode : {"auto", "dense", "matrixFree"})
    {
        const C::Json input{{"defaults", {{"numerics", {{"gradientCharacteristics", mode}, {"characteristicFallbackCheck", true}}}}}};
        const auto resolved = C::SimulationConfig::Resolve(input, 1);
        CHECK(resolved.Domains()[0].settings.numerics.characteristicFallbackCheck);
        CHECK(resolved.Root()["domains"][0]["settings"]["numerics"]["gradientCharacteristics"] == mode);
    }
}
TEST_CASE("The WBAP boundary selector resolves kinds and sparse zone overrides")
{
    C::Json config{{"defaults", {{"boundaries", {{"20", {{"kind", "slipWall"}}}, {"91", {{"kind", "slipWall"}}}, {"7", {{"kind", "extrapolate"}}}}}}}};
    auto &selector = config["defaults"]["numerics"]["wbapMirrorBoundaries"];
    selector = {{"kinds", {"slipWall"}}, {"zones", {{"91", false}}}};
    const auto resolved = C::SimulationConfig::Resolve(config, 1);
    const auto &policy = resolved.Domains()[0].settings.numerics.wbapMirrorBoundaries;
    CHECK(policy.Selected("20", "slipWall"));
    CHECK_FALSE(policy.Selected("91", "slipWall"));
    CHECK_FALSE(policy.Selected("7", "extrapolate"));
    selector["zones"]["7"] = true;
    CHECK_THROWS_WITH(C::SimulationConfig::Resolve(config, 1), doctest::Contains("uniform slip wall"));
    selector["zones"].erase("7");
    selector["zones"]["42"] = true;
    CHECK_THROWS_WITH(C::SimulationConfig::Resolve(config, 1), doctest::Contains("unknown boundary zone"));
    selector["zones"].erase("42");
    config["defaults"]["boundaries"]["20"]["velocity"] = {1, 0, 0};
    CHECK_THROWS_WITH(C::SimulationConfig::Resolve(config, 1), doctest::Contains("stationary walls"));
}

TEST_CASE("Restart rules respect token boundaries, escaping and protected subtrees")
{
    using Policy = C::RestartConfigPolicy;
    const std::map<std::string, Policy> rules{
        {"/output", Policy::FromCheckpoint},
        {"/output/a~1b~0", Policy::CheckConsistency},
        {"/output/control", Policy::FromCheckpoint}};
    std::set<std::string> used;
    const auto policy = [&](const std::string &path)
    { return C::ResolveRestartPolicy(path, Policy::FromConfig, rules, used); };
    CHECK_FALSE(policy("/output/control/port").has_value());
    CHECK_FALSE(policy("/output/prefix").has_value());
    CHECK(used.empty());
    CHECK(policy("/output/a~1b~0/child") == Policy::CheckConsistency);
    CHECK(used == std::set<std::string>{"/output", "/output/a~1b~0"});
    CHECK(policy("/output/a~1b~0more") == Policy::FromCheckpoint);
    CHECK(policy("/output/controlFlag") == Policy::FromCheckpoint);
    CHECK(policy("/outputs") == Policy::FromConfig);
}

TEST_CASE("Restart policies select normalized controls before setup")
{
    C::Json input{{"defaults", {{"boundaries", {{"20", {{"kind", "slipWall"}}}}}}}};
    const auto config = C::SimulationConfig::Resolve(input, 1);
    auto saved = config.Root();
    saved["domains"][0]["settings"]["boundaries"]["20"].erase("integrateFlux");
    saved["domains"][0]["settings"]["implicit"]["pseudoCFL"] = 7;
    saved["output"]["prefix"] = "old-run";
    CHECK(config.WithCheckpointConfiguration(saved, 1).Domains()[0].settings.implicit.pseudoCFL == config.Domains()[0].settings.implicit.pseudoCFL);
    input["restart"]["policies"]["/domains/0/settings/implicit/pseudoCFL"] = "fromCheckpoint";
    input["restart"]["policies"]["/domains/0/settings/boundaries"] = "checkConsistency";
    const auto selected = C::SimulationConfig::Resolve(input, 1).WithCheckpointConfiguration(saved, 1);
    CHECK(selected.Domains()[0].settings.implicit.pseudoCFL == 7);
    CHECK(selected.Output().prefix == config.Output().prefix);
    input["restart"]["policies"]["/domains/0/settings/implicit/pseudoCFL"] = "checkConsistency";
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 1).WithCheckpointConfiguration(saved, 1));
    input["restart"] = {{"defaultPolicy", "fromCheckpoint"}};
    CHECK(C::SimulationConfig::Resolve(input, 1).WithCheckpointConfiguration(saved, 1).Domains()[0].settings.implicit.pseudoCFL == 7);
    input["restart"]["policies"]["/domains/0/settings/implicit/pseudoCFL"] = "fromConfig";
    CHECK(C::SimulationConfig::Resolve(input, 1).WithCheckpointConfiguration(saved, 1).Domains()[0].settings.implicit.pseudoCFL == config.Domains()[0].settings.implicit.pseudoCFL);
    input["restart"]["policies"]["/not-a-control"] = "fromConfig";
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 1).WithCheckpointConfiguration(saved, 1));
    input["restart"] = {{"defaultPolicy", "typo"}};
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 1));
    input["restart"] = {{"defaultPolicy", "fromCheckpoint"}};
    auto &zones = saved["domains"][0]["settings"]["boundaries"];
    const auto savedBoundary = zones.at("20");
    zones["21"] = savedBoundary;
    zones.erase("20");
    const auto moved = C::SimulationConfig::Resolve(input, 1).WithCheckpointConfiguration(saved, 1);
    CHECK(moved.Domains()[0].settings.boundaries.count("20") == 0);
    CHECK(moved.Domains()[0].settings.boundaries.count("21") == 1);
}
TEST_CASE("Restart selection preserves legacy missing controls without changing new input defaults")
{
    const auto current = C::SimulationConfig::Resolve(C::Json::object(), 1);
    CHECK(current.Domains()[0].settings.numerics.riemann.useStencil);
    CHECK(current.Domains()[0].settings.numerics.positivityReconstruction == "Euler");
    auto saved = current.Root();
    auto &numerics = saved["domains"][0]["settings"]["numerics"];
    numerics.erase("positivityReconstruction");
    numerics["riemann"].erase("useStencil");
    const auto fromConfig = current.WithCheckpointConfiguration(saved, 1);
    CHECK(fromConfig.Domains()[0].settings.numerics.riemann.useStencil);
    CHECK(fromConfig.Domains()[0].settings.numerics.positivityReconstruction == "Euler");
    for (const auto *field : {"riemann/useStencil", "positivityReconstruction"})
    {
        C::Json input;
        const auto pointer = std::string("/domains/0/settings/numerics/") + field;
        input["restart"]["policies"][pointer] = "checkConsistency";
        CHECK_THROWS(C::SimulationConfig::Resolve(input, 1).WithCheckpointConfiguration(saved, 1));
        input["restart"]["policies"][pointer] = "fromCheckpoint";
        const auto restored = C::SimulationConfig::Resolve(input, 1).WithCheckpointConfiguration(saved, 1);
        const C::Json expected = std::string(field) == "riemann/useStencil" ? C::Json(false) : C::Json("Segment");
        CHECK(restored.Root()[C::Json::json_pointer(pointer)] == expected);
        input["restart"]["policies"][pointer] = "checkConsistency";
        input["defaults"]["numerics"][C::Json::json_pointer(std::string("/") + field)] =
            restored.Root()[C::Json::json_pointer(pointer)];
        CHECK_NOTHROW(C::SimulationConfig::Resolve(input, 1).WithCheckpointConfiguration(saved, 1));
    }
    C::Json restoreInput{{"restart", {{"defaultPolicy", "fromCheckpoint"}}}};
    const auto restore = C::SimulationConfig::Resolve(restoreInput, 1);
    const auto legacy = restore.WithCheckpointConfiguration(saved, 1);
    CHECK_FALSE(legacy.Domains()[0].settings.numerics.riemann.useStencil);
    CHECK(legacy.Domains()[0].settings.numerics.positivityReconstruction == "Segment");
    // Modern archives are not reinterpreted as legacy merely because the
    // policy is fromCheckpoint; explicit values survive normalization.
    const auto modern = restore.WithCheckpointConfiguration(current.Root(), 1);
    CHECK(modern.Domains()[0].settings.numerics.riemann.useStencil);
    CHECK(modern.Domains()[0].settings.numerics.positivityReconstruction == "Euler");
}
using CUDAProfile = C::CUDAKernelDeviceProfile;
TEST_CASE("Automatic CUDA policies select measured A100 kernels and preserve explicit overrides")
{
    C::DomainSettings base;
    base.mesh.dimension = 3;
    base.numerics.reconstruction = "variational";
    base.numerics.cfv.maxOrder = 3;
    base.numerics.cfv.intOrder = 5;
    auto a100 = base;
    C::ResolveAutomaticCUDAKernels(a100, CUDAProfile::A100, true);
    CHECK(a100.execution.kernels.rhsMapping == "auto");
    CHECK(a100.execution.kernels.rhsReduction == "auto");
    CHECK(a100.execution.reconstructionKernel == "fp64V2");
    CHECK(a100.execution.kernels.polynomialPPThreads == 512);
    CHECK(a100.numerics.cfv.storage.representation == base.numerics.cfv.storage.representation);
    auto other = base;
    C::ResolveAutomaticCUDAKernels(other, CUDAProfile::Other, true);
    CHECK(other.execution.kernels.rhsMapping == "auto");
    CHECK(other.execution.reconstructionKernel == "fp64");
    CHECK(other.execution.kernels.polynomialPPThreads == 128);
    auto explicitPolicy = base;
    explicitPolicy.execution.reconstructionKernel = "fp64";
    explicitPolicy.execution.kernels.rhsMapping = "ctaSegments";
    explicitPolicy.execution.kernels.rhsReduction = "serial";
    explicitPolicy.execution.kernels.polynomialPPThreads = 256;
    C::ResolveAutomaticCUDAKernels(explicitPolicy, CUDAProfile::A100, true);
    CHECK(explicitPolicy.execution.reconstructionKernel == "fp64");
    CHECK(explicitPolicy.execution.kernels.rhsMapping == "ctaSegments");
    CHECK(explicitPolicy.execution.kernels.rhsReduction == "serial");
    CHECK(explicitPolicy.execution.kernels.polynomialPPThreads == 256);
    auto limited = base;
    limited.numerics.limiter = "LVR";
    C::ResolveAutomaticCUDAKernels(limited, CUDAProfile::A100, true);
    CHECK(limited.execution.reconstructionKernel == "fp64V2");
    CHECK(C::ExecutionSettings{}.kernels.Default());
    CHECK(C::ExecutionSettings{}.ReconstructionKernel() == DNDS::CFV::ReconstructionDeviceKernel::FP64);
    CHECK(C::ResolveAutomaticCUDAInverse("auto", DNDS::Runtime::Device::Host()) == "batchedSVD");
    CHECK(C::ResolveAutomaticCUDAInverse("guardedLU", DNDS::Runtime::Device::Host()) == "guardedLU");
    base.equation.system = "incompressibleACM";
    auto acm = base;
    C::ResolveAutomaticCUDAKernels(acm, CUDAProfile::A100, true);
    CHECK(acm.execution.kernels.rhsMapping == "ctaSegments");
    CHECK(acm.execution.kernels.rhsReduction == "serial");
    CHECK(acm.execution.reconstructionKernel == "fp64V2");
    const std::array<std::array<bool, 3>, 3> acmUsesCTA{{{false, false, false}, {false, false, true}, {false, true, true}}};
    for (int degree : {1, 2, 3})
        for (int rule : {1, 3, 5})
        {
            auto candidate = base;
            candidate.numerics.cfv.maxOrder = degree;
            candidate.numerics.cfv.intOrder = rule;
            C::ResolveAutomaticCUDAKernels(candidate, CUDAProfile::A100, true);
            CHECK(candidate.execution.kernels.rhsMapping == (acmUsesCTA[degree - 1][(rule - 1) / 2] ? "ctaSegments" : "thread"));
        }
    base.mesh.dimension = 2;
    C::ResolveAutomaticCUDAKernels(base, CUDAProfile::A100, true);
    CHECK(base.execution.kernels.rhsMapping == "thread");
    CHECK(base.execution.reconstructionKernel == "fp64V2");
}

TEST_CASE("SA P2 Q3 CUDA defaults preserve unsupported profiles and explicit launch choices")
{
    C::DomainSettings base;
    base.mesh.dimension = 3;
    base.equation.rans.model = "SA";
    base.numerics.reconstruction = "variational";
    base.numerics.cfv.maxOrder = 2;
    base.numerics.cfv.intOrder = 3;
    auto selected = base;
    C::ResolveAutomaticCUDAKernels(selected, CUDAProfile::A100, false);
    CHECK(selected.execution.kernels.rhsBlockSize == 256);
    CHECK(selected.execution.kernels.polynomialPPThreads == 512);
    CHECK(selected.execution.kernels.rhsMapping == "auto");
    for (const int variant : {0, 1, 2, 3, 4, 5, 6})
    {
        auto settings = base;
        auto &kernels = settings.execution.kernels;
        if (variant == 0)
            kernels.rhsMapping = "thread";
        if (variant == 1)
            kernels.rhsDoubleBuffer = true;
        if (variant == 2)
            kernels.rhsHoistFaceRows = true;
        if (variant == 3)
            kernels.polynomialArithmetic = "fp32";
        if (variant == 4)
            settings.mesh.dimension = 2;
        if (variant == 5)
            settings.numerics.cfv.intOrder = 5;
        C::ResolveAutomaticCUDAKernels(settings, variant == 6 ? CUDAProfile::Other : CUDAProfile::A100, false);
        CHECK_FALSE(kernels.rhsBlockSize.has_value());
        if (variant >= 4)
            CHECK(kernels.polynomialPPThreads == 128);
    }
    base.execution.kernels.rhsBlockSize = 64;
    base.execution.kernels.polynomialPPThreads = 256;
    C::ResolveAutomaticCUDAKernels(base, CUDAProfile::A100, false);
    CHECK(base.execution.kernels.rhsBlockSize == 64);
    CHECK(base.execution.kernels.polynomialPPThreads == 256);
}

TEST_CASE("Supported GPU names select the same VR and RHS presets as the A100")
{
    const C::RHSKernelProfile rhs{"none", "periodic", 5, 19, 3, 1, 1};
    const auto reference = C::FindRHSKernelPreset("NVIDIA A100 80GB PCIe", rhs);
    REQUIRE(reference.is_object());
    for (const auto *name : {
             "NVIDIA GeForce RTX 4090", "NVIDIA A100 80GB PCIe",
             "NVIDIA H100 80GB HBM3", "NVIDIA B200"})
    {
        CAPTURE(name);
        const auto profile = C::ClassifyCUDAKernelDevice(name);
        CHECK(profile == CUDAProfile::A100);
        C::DomainSettings settings;
        settings.mesh.dimension = 3;
        settings.numerics.reconstruction = "variational";
        settings.numerics.cfv.maxOrder = 3;
        settings.numerics.cfv.intOrder = 5;
        C::ResolveAutomaticCUDAKernels(settings, profile, true);
        CHECK(settings.execution.reconstructionKernel == "fp64V2");
        CHECK(settings.execution.kernels.polynomialPPThreads == 512);
        CHECK(C::FindRHSKernelPreset(name, rhs) == reference);
    }
    for (const auto *name : {"", "NVIDIA RTX A5000", "NVIDIA Tesla V100"})
    {
        CAPTURE(name);
        CHECK(C::ClassifyCUDAKernelDevice(name) == CUDAProfile::Other);
        CHECK(C::FindRHSKernelPreset(name, rhs).is_null());
    }
}

TEST_CASE("CUDA RHS launch selection respects measured profiles and explicit values")
{
    C::KernelExecutionSettings settings;
    const C::RHSKernelProfile profile{"none", "periodic", 5, 19, 3, 1, 1};
    const std::string device = "NVIDIA A100 80GB PCIe";
    const auto preset = C::FindRHSKernelPreset(device, profile);
    REQUIRE(preset.is_object());
    const auto chosen = C::ResolveRHSKernelLaunch(settings, false, device, profile);
    CHECK(chosen.mapping == "thread");
    CHECK(chosen.hoistFaceRows);
    CHECK(chosen.blockSize == preset.at("rhsBlockSize").get<int>());
    CHECK(chosen.gridBlocks == preset.at("rhsGridBlocks").get<int>());
    CHECK(C::ResolveRHSKernelLaunch(settings, false, "NVIDIA RTX A5000", profile).mapping == "ctaSegments");
    auto mixedRule = profile;
    mixedRule.points = 9;
    CHECK(C::ResolveRHSKernelLaunch(settings, false, device, mixedRule).mapping == "ctaSegments");

    C::Json requested = settings;
    requested.update({{"rhsBlockSize", 64}, {"rhsGridBlocks", 0}, {"rhsHoistFaceRows", false}});
    const auto overridden = C::ResolveRHSKernelLaunch(requested.get<C::KernelExecutionSettings>(), false, device, profile);
    CHECK(overridden.mapping == "thread");
    CHECK_FALSE(overridden.hoistFaceRows);
    CHECK(overridden.blockSize == 64);
    CHECK(overridden.gridBlocks == 0);

    settings.rhsMapping = "ctaSegments";
    settings.rhsDoubleBuffer = true;
    CHECK(C::ResolveRHSKernelLaunch(settings, false, device, profile).mapping == "ctaSegments");
    const auto direct = C::ResolveRHSKernelLaunch(settings, true, device, profile);
    CHECK(direct.mapping == "thread");
    CHECK(direct.reduction == "serial");
    CHECK_FALSE(direct.hoistFaceRows);
    CHECK_FALSE(direct.doubleBuffer);
}
TEST_CASE("Mesh preprocessing is explicit and validates a positive uniform scale")
{
    const auto defaults = C::SimulationConfig::Resolve(C::Json::object(), 1);
    CHECK(defaults.Domains().front().settings.mesh.scale == 1);
    CHECK(defaults.Domains().front().settings.mesh.rotationZDegrees == 0);
    const auto scaled = C::SimulationConfig::Resolve({{"defaults", {{"mesh", {{"scale", 6.283185307179586}, {"rotationZDegrees", 30}}}}}}, 1);
    CHECK(scaled.Domains().front().settings.mesh.scale == doctest::Approx(2 * std::acos(-1.)));
    CHECK(scaled.Domains().front().settings.mesh.rotationZDegrees == 30);
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"mesh", {{"scale", 0}}}}}}, 1));
}
TEST_CASE("Programmed initialization preserves order six by default and validates overrides")
{
    const auto defaults = C::SimulationConfig::Resolve(C::Json::object(), 1);
    CHECK(defaults.Domains().front().settings.initialField.integrationOrder == 6);
    const auto selected = C::SimulationConfig::Resolve(
        {{"defaults", {{"initialField", {{"integrationOrder", 3}}}}}}, 1);
    CHECK(selected.Domains().front().settings.initialField.integrationOrder == 3);
    CHECK_THROWS_WITH(
        C::SimulationConfig::Resolve(
            {{"defaults", {{"initialField", {{"integrationOrder", 7}}}}}}, 1),
        doctest::Contains("initialField.integrationOrder"));
}
TEST_CASE("Native AMG is selected independently for reconstruction and flow")
{
    C::DomainConfig domain;
    domain.placement.ranks = {0};
    auto &settings = domain.settings;
    settings.execution.device = "cuda";
    settings.numerics.reconstruction = "variational";
    settings.numerics.reconstructionSolver.method = "amgx";
    settings.numerics.reconstructionSolver.amgxCycles = 2;
    settings.implicit.diagonal = "block";
    settings.implicit.linear.method = "amgx";
    CHECK(settings.implicit.linear.amgxAggregateSize == 2);
    const auto defaults = C::NonlinearDetail::ResolveLinear(settings.implicit);
    CHECK(defaults.amgxAggregateSize == 2);
    CHECK(defaults.amgMaxLevels == 6);
    settings.implicit.linear.amgxAggregateSize = 0;
    CHECK(C::NonlinearDetail::ResolveLinear(settings.implicit).amgxAggregateSize == 2);
    settings.implicit.linear.amgxAggregateSize = 8;
    settings.implicit.linear.amgMaxLevels = 10;
    settings.implicit.linear.stopping = "fixedCount";
    CHECK(C::NonlinearDetail::ResolveMatrixStorage(settings.implicit.linear).amgxNativeStorage);
    const auto restored = C::Json(settings).get<C::DomainSettings>();
    CHECK(restored.numerics.reconstructionSolver.UsesAMG());
    CHECK(restored.numerics.reconstructionSolver.amgxStorage == "native");
    CHECK(restored.numerics.reconstructionSolver.amgxCycles == 2);
    CHECK(restored.implicit.linear.matrixStorage.amgxStorage == "native");
    const auto flow = C::NonlinearDetail::ResolveLinear(restored.implicit);
    CHECK(flow.amgxAggregateSize == 8);
    CHECK(flow.amgMaxLevels == 10);
    CHECK_THROWS_WITH(C::SimulationConfig::Resolve({{"defaults", {{"implicit", {{"linear", {{"amgMaxLevels", 0}}}}}}}}, 1),
                      doctest::Contains("amgMaxLevels"));
    for (DNDS::index level = 0; level < 2; ++level)
    {
        const auto lower = C::PolynomialMultigrid::CoarseSettings(settings, level);
        CHECK(lower.numerics.reconstruction == "gradient");
        CHECK_FALSE(lower.numerics.reconstructionSolver.UsesAMG());
        CHECK(lower.implicit.linear.method == "amgx");
        CHECK(lower.implicit.linear.matrixStorage.amgxStorage == "native");
    }
    C::ResolveAutomaticCUDAKernels(settings, CUDAProfile::A100, true);
    CHECK(settings.execution.reconstructionKernel == "fp64");
    if (DNDS::Algebra::AmgXPreconditioner::Available())
        CHECK_NOTHROW(C::ResolvedExecutionPlan::Resolve(domain));
    settings.numerics.limiter = "LVR";
    CHECK_THROWS_WITH(C::ResolvedExecutionPlan::Resolve(domain), doctest::Contains("LVR-AMG is deferred"));
    settings.numerics.limiter = "none";
    domain.placement.ranks = {0, 1};
    CHECK_THROWS_WITH(C::ResolvedExecutionPlan::Resolve(domain), doctest::Contains("one CUDA rank"));
    settings.numerics.reconstructionSolver.method = "relaxation";
    if (DNDS::Algebra::AmgXPreconditioner::Available())
        CHECK_NOTHROW(C::ResolvedExecutionPlan::Resolve(domain));
    settings.execution = C::ExecutionSettings{};
    settings.implicit.linear.method = "amg";
    CHECK_NOTHROW(C::ResolvedExecutionPlan::Resolve(domain));
    const auto storage = C::NonlinearDetail::ResolveMatrixStorage(settings.implicit.linear);
    CHECK(storage.cpuAMG);
    CHECK(storage.amgxNativeStorage);
    CHECK(storage.rowMajorBlocks);
    settings.implicit.linear.method = "gmres";
    settings.implicit.linear.preconditioner = "amg";
    CHECK(C::NonlinearDetail::ResolveMatrixStorage(settings.implicit.linear).amgxNativeStorage);
    settings.implicit.linear.matrixStorage.amgxStorage = "upload";
    CHECK_FALSE(C::NonlinearDetail::ResolveMatrixStorage(settings.implicit.linear).amgxNativeStorage);
}
TEST_CASE("Diagonal inverse refinement is opt-in and rejects unrelated inverse providers")
{
    C::DomainSettings settings;
    CHECK(settings.implicit.linear.diagonalInverseRefinement == 0);
    settings.implicit.diagonal = "block";
    settings.implicit.linear.method = "jacobi";
    settings.implicit.linear.diagonalInverseRefinement = 2;
    const auto restored = C::Json(settings).get<C::DomainSettings>();
    CHECK(restored.implicit.linear.diagonalInverseRefinement == 2);
    CHECK_NOTHROW(settings.implicit.Validate());
    settings.implicit.linear.method = "ilu";
    CHECK_THROWS_WITH(settings.implicit.Validate(), doctest::Contains("block-inverse refinement"));
}
TEST_CASE("Reconstruction kernel selection is explicit and retains the FP64 default")
{
    using Kernel = DNDS::CFV::ReconstructionDeviceKernel;
    C::ExecutionSettings execution;
    CHECK(execution.ReconstructionKernel() == Kernel::FP64);
    for (const auto &[name, kernel] : std::vector<std::pair<std::string, Kernel>>{
             {"fp64MatrixShared", Kernel::FP64MatrixShared}, {"fp64Pipelined", Kernel::FP64Pipelined}, {"floatFloatPipelined", Kernel::FloatFloatPipelined}, {"fp32Pipelined", Kernel::FP32Pipelined}, {"tf32Pipelined", Kernel::TF32Pipelined}, {"fp64TensorAsync", Kernel::FP64TensorCoreAsync}, {"fp32", Kernel::FP32}, {"fp32Accum", Kernel::FP32FullAccumulation}, {"fp32FloatFloatAccum", Kernel::FP32FloatFloatAccumulation}, {"tf32", Kernel::TF32TensorCore}})
    {
        execution.reconstructionKernel = name;
        CHECK(execution.ReconstructionKernel() == kernel);
        const C::ExecutionSettings restored = C::Json(execution).get<C::ExecutionSettings>();
        CHECK(restored.ReconstructionKernel() == kernel);
    }
    C::DomainConfig domain;
    domain.settings.execution.reconstructionKernel = "fp32";
    CHECK_THROWS_WITH(C::ResolvedExecutionPlan::Resolve(domain), doctest::Contains("requires CUDA"));
    domain.settings.execution.reconstructionKernel = "automatic-low-precision";
    CHECK_THROWS_WITH(C::ResolvedExecutionPlan::Resolve(domain), doctest::Contains("unknown reconstruction kernel"));
}
TEST_CASE("Coarse solver resolution respects equation width and the selected matrix provider")
{
    // The sixth slot is the transported SA variable in compressible flow.
    C::Json input{{"time", {{"method", "bdf1"}}}};
    auto &defaults = input["defaults"];
    defaults["equation"] = {{"transport", "NewtonianFourier"}, {"viscosity", .001}, {"rans", {{"model", "SA"}, {"viscosityReference", .001}}}};
    defaults["numerics"] = {{"reconstruction", "variational"}, {"cfv", {{"maxOrder", 2}}}, {"faceFallback", false}, {"viscousGradient", "polynomial"}};
    defaults["implicit"]["multigrid"] = {{"levels", 1}, {"updateComponents", {5}}, {"coarseLevelSettings", {{"1", {{"solver", {{"linear", {{"method", "jacobi"}}}}}}}}}};
    CHECK_NOTHROW(C::SimulationConfig::Resolve(input, 1));

    C::DomainConfig domain;
    domain.placement = {"fluid", {0}};
    domain.settings.numerics.reconstruction = "variational";
    domain.settings.numerics.cfv.maxOrder = 2;
    auto &implicit = domain.settings.implicit;
    implicit.multigrid.levels = 1;
    implicit.multigrid.coarseLevelSettings["1"].solver = {{"diagonal", "block"}, {"jacobianAction", "directEvaluated"}, {"linear", {{"method", "gmres"}, {"preconditioner", "amg"}}}};
    CHECK_THROWS_WITH(C::ResolvedExecutionPlan::Resolve(domain), doctest::Contains("pMG level 1 CPU AMG"));
}

TEST_CASE("Linear matrix storage round-trips independently and rejects hidden AmgX repacking")
{
    C::DomainSettings settings;
    auto &linear = settings.implicit.linear;
    linear.method = "jacobi";
    linear.matrixStorage.diagonal.layout = "soa";
    linear.matrixStorage.diagonal.rowPaddingMultiple = 64;
    linear.matrixStorage.diagonal.allocationAlignmentBytes = 256;
    linear.matrixStorage.inverse.rowStridePaddingMultiple = 16;
    linear.matrixStorage.inverse.layout = "aosoa32";
    const auto restored = C::Json(settings).get<C::DomainSettings>();
    CHECK(restored.implicit.linear.matrixStorage.diagonal.layout == "soa");
    CHECK(restored.implicit.linear.matrixStorage.diagonal.rowPaddingMultiple == 64);
    CHECK(restored.implicit.linear.matrixStorage.diagonal.allocationAlignmentBytes == 256);
    CHECK(restored.implicit.linear.matrixStorage.inverse.rowStridePaddingMultiple == 16);
    CHECK(restored.implicit.linear.matrixStorage.inverse.layout == "aosoa32");
    CHECK(restored.implicit.linear.matrixStorage.offDiagonal.layout == "aos");
    CHECK_NOTHROW(settings.implicit.Validate());
    const auto jacobi = C::NonlinearDetail::ResolveMatrixStorage(linear);
    CHECK_FALSE(jacobi.amgxNativeStorage);
    CHECK_FALSE(jacobi.rowMajorBlocks);
    linear.method = "amgx";
    CHECK_THROWS_WITH(settings.implicit.Validate(), doctest::Contains("copy-free AmgX"));
    linear.matrixStorage.diagonal.layout = "aos";
    linear.matrixStorage.indices = "int32";
    CHECK_NOTHROW(settings.implicit.Validate());
}
TEST_CASE("CUDA capability resolution requires a complete combined perfect gas profile")
{
    C::DomainConfig domain;
    domain.placement.name = "device-fluid";
    domain.placement.ranks = {0};
    auto &settings = domain.settings;
    settings.execution.device = "cuda";
    settings.execution.layout = "aos";
    settings.execution.fieldGrouping = "coupled";
    settings.numerics.reconstruction = "variational";
    settings.numerics.cfv.maxOrder = 3;
    settings.numerics.cfv.SORInstead = false;
    settings.numerics.viscousGradient = "polynomial";
    settings.numerics.faceFallback = false;
    settings.numerics.riemann.useStencil = false;
    settings.implicit.linear.method = "jacobi";
    settings.implicit.multigrid.levels = 2;
#ifdef DNDS_USE_CUDA
    for (const char *model : {"none", "SA", "KOmegaWilcox", "KOmegaSST"})
    {
        settings.equation.rans.model = model;
        settings.equation.transport = "NewtonianFourier";
        CHECK_NOTHROW(C::ResolvedExecutionPlan::Resolve(domain));
    }
    settings.execution.reconstructionKernel = "fp32";
    CHECK_THROWS_WITH(C::ResolvedExecutionPlan::Resolve(domain), doctest::Contains("comparison reconstruction kernels"));
    auto comparison = domain;
    comparison.settings.equation.rans.model = "none";
    comparison.settings.mesh.dimension = 3;
    comparison.settings.implicit.multigrid.levels = 0;
    CHECK_NOTHROW(C::ResolvedExecutionPlan::Resolve(comparison));
    settings.numerics.limiter = "LVR";
    CHECK_THROWS_WITH(C::ResolvedExecutionPlan::Resolve(domain), doctest::Contains("LVR currently requires"));
    settings.numerics.limiter = "none";
    settings.execution.reconstructionKernel = "fp64";
    settings.implicit.linear.method = "amgx";
    settings.implicit.diagonal = "block";
    settings.implicit.linear.stopping = "fixedCount";
    CHECK_NOTHROW(settings.implicit.Validate());
    // Provider compile definitions are private to DNDS; query the linked
    // capability rather than assuming this test TU inherits that macro.
    if (DNDS::Algebra::AmgXPreconditioner::Available())
        CHECK_NOTHROW(C::ResolvedExecutionPlan::Resolve(domain));
    else
        CHECK_THROWS_WITH(C::ResolvedExecutionPlan::Resolve(domain), doctest::Contains("AmgX requires"));
    settings.execution.device = "cpu";
    CHECK_THROWS_WITH(C::ResolvedExecutionPlan::Resolve(domain), doctest::Contains("AmgX requires assembled CUDA"));
    settings.execution.device = "cuda";
    settings.implicit.linear.method = "jacobi";
    settings.implicit.linear.stopping = "residual";
    settings.implicit.multigrid.coarseLevelSettings["1"].solver = {{"linear", {{"method", "ilu"}}}};
    CHECK_THROWS_WITH(C::ResolvedExecutionPlan::Resolve(domain), doctest::Contains("pMG level 1 CUDA linear solve"));
    settings.implicit.multigrid.coarseLevelSettings.clear();
    settings.execution.fieldGrouping = "equationBlocks";
    CHECK_THROWS_WITH(C::ResolvedExecutionPlan::Resolve(domain), doctest::Contains("combined AoS"));
#else
    CHECK_THROWS_WITH(C::ResolvedExecutionPlan::Resolve(domain), doctest::Contains("CUDA-enabled build"));
#endif
}
TEST_CASE("CPU workers require an MPI capability that permits multithreaded execution")
{
    C::ExecutionSettings execution;
    CHECK_NOTHROW(execution.ValidateMPIThreadSupport(MPI_THREAD_SINGLE));
    execution.hostThreads = 2;
    CHECK_THROWS_WITH(execution.ValidateMPIThreadSupport(MPI_THREAD_SINGLE),
                      doctest::Contains("at least MPI_THREAD_FUNNELED"));
    CHECK_NOTHROW(execution.ValidateMPIThreadSupport(MPI_THREAD_FUNNELED));
    CHECK_NOTHROW(execution.ValidateMPIThreadSupport(MPI_THREAD_MULTIPLE));
}

TEST_CASE("Cauchy exposes one canonical layered input schema")
{
    const auto schema = C::SimulationConfig::InputSchema();
    CHECK(schema["$schema"] == "http://json-schema.org/draft-07/schema#");
    CHECK(schema["additionalProperties"] == false);
    for (const auto *section : {"schemaVersion", "profiles", "defaults", "domains", "time", "output", "interfaces"})
        CHECK(schema["properties"].contains(section));
    const auto &domain = schema["properties"]["domains"]["items"];
    CHECK(domain["required"] == C::Json::array({"name"}));
    CHECK(domain["additionalProperties"] == false);
    CHECK(domain["properties"]["overrides"]["additionalProperties"] == false);

    C::Json input{{"profiles", {{"baseline", C::Json(C::DomainSettings{})}}},
                  {"defaults", C::Json(C::DomainSettings{})},
                  {"domains", C::Json::array({{{"name", "fluid"}, {"profiles", {"baseline"}}, {"overrides", C::Json::object()}}})},
                  {"time", C::Json(C::TimeSettings{})},
                  {"output", C::Json(C::OutputSettings{})},
                  {"interfaces", C::Json::array()}};
    CHECK_NOTHROW(C::SimulationConfig::Resolve(input, 1));
    input["unknownRoot"] = true;
    CHECK_THROWS_WITH(C::SimulationConfig::Resolve(input, 1),
                      doctest::Contains("/unknownRoot"));
}

TEST_CASE("Shared batch safety is resolved from explicit requests across the full simulation")
{
    C::Json input = C::Json::object();
    const auto local = C::SimulationConfig::Resolve(input, 2);
    CHECK_FALSE(local.CheckLocalBatches());
    CHECK_FALSE(local.CheckTransferBatches());
    CHECK(local.Domains().front().settings.execution.checkAccess);
    input["domains"] = C::Json::array({{{"name", "a"}, {"ranks", {0}}}, {{"name", "b"}, {"ranks", {1}}}});
    auto &settings = input["domains"][1]["overrides"];
    settings["execution"]["transferPreflight"] = "collective";
    const auto optIn = C::SimulationConfig::Resolve(input, 2);
    CHECK_FALSE(optIn.Domains()[0].settings.implicit.collectiveChecks);
    CHECK(optIn.CheckLocalBatches());
    CHECK(optIn.CheckTransferBatches());
    settings["implicit"]["collectiveChecks"] = false;
    CHECK_FALSE(C::SimulationConfig::Resolve(input, 2).CheckTransferBatches());
    settings["execution"]["transferPreflight"] = "abortOnFailure";
    settings["implicit"]["collectiveChecks"] = true;
    const auto selective = C::SimulationConfig::Resolve(input, 2);
    CHECK(selective.CheckLocalBatches());
    CHECK_FALSE(selective.CheckTransferBatches());
    settings = optIn.Root()["domains"][1]["settings"];
    auto replay = C::SimulationConfig::Resolve(input, 2);
    CHECK(replay.CheckTransferBatches());
    CHECK(replay.WithCheckpointConfiguration(replay.Root(), 2).CheckTransferBatches());
}

TEST_CASE("MPI fail-fast launch validation is an explicit execution choice")
{
    CHECK(C::ExecutionSettings{}.transferPreflight == "collective");
    CHECK(C::ExecutionSettings{}.layout == "aos");
    CHECK(C::ExecutionSettings{}.fieldGrouping == "coupled");
    CHECK(C::ImplicitSettings{}.sourceJacobianMode == "center");
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"numerics", {{"reconstruction", "variational"}}}, {"implicit", {{"sourceJacobianMode", "rhsQuadrature"}}}}}}, 1));
    const auto config = C::SimulationConfig::Resolve({{"defaults", {{"execution", {{"transferPreflight", "abortOnFailure"}}}}}}, 2);
    CHECK(config.Domains()[0].settings.execution.transferPreflight == "abortOnFailure");
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"execution", {{"transferPreflight", "unchecked"}}}}}}, 2));
}
TEST_CASE("DITR inherits common controls and only supplied compatibility fields override them")
{
    C::Json input{{"time", {{"method", "ditr"}}},
                  {"defaults", {{"implicit", {{"iterations", 17}, {"minIterations", 3}, {"relativeTolerance", 2e-5}, {"absoluteTolerance", 7e-9}}}}}};
    const auto inherited = C::SimulationConfig::Resolve(input, 1);
    const auto common = inherited.Domains()[0].settings.implicit;
    auto controls = inherited.Time().ditr.ResolveControls(common);
    CHECK(controls.iterations == 17);
    CHECK(controls.minIterations == 3);
    CHECK(controls.relativeTolerance == 2e-5);
    CHECK(controls.absoluteTolerance == 7e-9);
    CHECK(inherited.Root()["time"]["ditr"]["iterations"].is_null());
    input["time"]["ditr"] = {{"iterations", 9}, {"minIterations", 0}, {"relativeTolerance", 0}, {"absoluteTolerance", nullptr}};
    const auto explicitValues = C::SimulationConfig::Resolve(input, 1);
    controls = explicitValues.Time().ditr.ResolveControls(common);
    CHECK(controls.iterations == 9);
    CHECK(controls.minIterations == 0);
    CHECK(controls.relativeTolerance == 0);
    CHECK(controls.absoluteTolerance == 7e-9);
    const auto roundtrip = C::SimulationConfig::Resolve({{"defaults", C::Json(explicitValues.Domains()[0].settings)}, {"time", C::Json(explicitValues.Time())}}, 1);
    CHECK(roundtrip.Time().ditr.iterations == 9);
    CHECK_FALSE(roundtrip.Time().ditr.absoluteTolerance.has_value());
    input["time"]["ditr"] = {{"iterations", 2}};
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 1)); // Inherited minimum is three.
    input["time"]["ditr"] = {{"iterations", 2.5}};
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 1)); // No narrowing to an integer override.
}
TEST_CASE("Chemical source splitting is explicit and keeps Euler reactor defaults")
{
    CHECK(C::TimeSettings{}.sourceSplitting == "coupled");
    CHECK(C::TimeSettings{}.reactor.rtol == 1e-10);
    CHECK(C::TimeSettings{}.reactor.atol == 1e-18);
#ifdef DNDS_USE_CANTERA
    C::Json input{{"defaults", {{"equation", {{"eos", "idealGasMixture"}, {"source", "chemical"}, {"mixture", {{"mechanismFile", "h2o2.yaml"}}}}}, {"numerics", {{"flux", "rusanov"}, {"faceFallback", false}}}}},
                  {"time", {{"method", "esdirk2"}, {"sourceSplitting", "strang"}, {"reactor", {{"maxOrder", 2}}}}}};
    const auto config = C::SimulationConfig::Resolve(input, 1);
    CHECK(config.Time().sourceSplitting == "strang");
    CHECK(config.Time().reactor.maxOrder == 2);
    input["time"]["steady"] = true;
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 1));
    input["time"]["steady"] = false;
    input["time"]["reactor"]["maxSteps"] = 0;
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 1));
#endif
}
TEST_CASE("Pressure blend selections preserve legacy config layers and CLI overrides")
{
    C::Json input;
    auto &defaults = input["defaults"]["numerics"]["riemann"];
    defaults = {{"pressureLLFBlend", true}, {"pressureLLFBlendStart", 1.2}, {"pressureRatioFull", 3.}};
    const std::string path = "/domains/0/settings/numerics/riemann/";
    const auto resolved = C::SimulationConfig::Resolve(input, 1, {{path + "pressureLLFBlendFull", 2.5}});
    const auto &riemann = resolved.Domains()[0].settings.numerics.riemann;
    CHECK(riemann.pressureRatioStart == 1.2);
    CHECK(riemann.pressureRatioFull == 2.5);
    const auto &fields = resolved.Root()["domains"][0]["settings"]["numerics"]["riemann"];
    CHECK_FALSE(fields.contains("pressureLLFBlendStart"));
    CHECK_FALSE(fields.contains("pressureLLFBlend"));
    CHECK(fields["pressureBlendFlux"] == "LLF");
    const auto off = C::SimulationConfig::Resolve(input, 1, {{path + "pressureLLFBlend", false}});
    CHECK(off.Domains()[0].settings.numerics.riemann.pressureBlendFlux == C::Riemann::PressureBlendFlux::None);
    input["profiles"]["shock"]["numerics"]["riemann"]["pressureBlendFlux"] = "HLLE";
    input["domains"] = {{{"name", "flow"}, {"profiles", {"shock"}}}};
    const auto withDefaults = C::SimulationConfig::Resolve(input, 1);
    CHECK(withDefaults.Domains()[0].settings.numerics.riemann.pressureBlendFlux == C::Riemann::PressureBlendFlux::LLF);
    input["domains"][0]["overrides"]["numerics"]["riemann"]["pressureBlendFlux"] = "HLLE";
    const auto hlle = C::SimulationConfig::Resolve(input, 1);
    CHECK(hlle.Domains()[0].settings.numerics.riemann.pressureBlendFlux == C::Riemann::PressureBlendFlux::HLLE);
    input["defaults"]["numerics"]["riemann"]["pressureBlendFlux"] = "HLLE";
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 1));
    input["defaults"]["numerics"]["riemann"].erase("pressureBlendFlux");
    input["defaults"]["numerics"]["riemann"]["pressureRatioStart"] = 1.3;
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 1));
}
TEST_CASE("Cauchy HDF output resolves Bitshuffle LZ4 without changing gzip defaults")
{
    C::Json input{{"output", {{"hdfBitshuffleLZ4", true}, {"checkpointHdfBitshuffleLZ4", true}, {"checkpointHdfChunkSize", 65536}}}};
    const auto resolved = C::SimulationConfig::Resolve(input, 1);
    CHECK(resolved.Output().hdfChunkSize == 65536);
    CHECK(resolved.Output().checkpointHdfBitshuffleLZ4);
    CHECK(resolved.Domains()[0].settings.visualizationBitshuffleLZ4);
    input["output"]["hdfDeflateLevel"] = 1;
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 1));
    input["output"]["hdfDeflateLevel"] = 0;
    input["output"]["checkpointHdfChunkSize"] = 0;
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 1));
}
TEST_CASE("Named HDF5 filters default to level one while unselected files are contiguous")
{
    C::Json input{{"defaults", {{"mesh", {{"hdfCompression", "zstd"}}}}},
                  {"output", {{"hdfCompression", "zstd"}, {"checkpointHdfCompression", "deflate"}}}};
    const auto selected = C::SimulationConfig::Resolve(input, 1);
    CHECK(selected.Domains()[0].settings.mesh.hdfChunkSize == 65536);
    CHECK(selected.Domains()[0].settings.mesh.hdfCompressionLevel == 1);
    CHECK(selected.Output().hdfChunkSize == 65536);
    CHECK(selected.Output().checkpointHdfChunkSize == 65536);
    CHECK(selected.Output().checkpointHdfCompressionLevel == 1);
    input["output"]["checkpointHdfCompressionLevel"] = 10;
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 1));
    input["output"]["checkpointHdfCompressionLevel"] = 1;
    input["output"]["hdfDeflateLevel"] = 2;
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 1));
}
TEST_CASE("Configured RANS exposes Euler DES and QCR controls without a unit-length substitution")
{
    C::Json input{{"defaults", {{"equation", {{"transport", "NewtonianFourier"}, {"viscosity", .001}, {"rans", {{"model", "SA"}, {"desScale", .01}, {"desMode", 3}, {"useQCR", true}}}}}, {"numerics", {{"flux", "rusanov"}, {"faceFallback", false}, {"viscousGradient", "polynomial"}}}}}};
    const auto config = C::SimulationConfig::Resolve(input, 1);
    const auto &rans = config.Domains()[0].settings.equation.rans;
    CHECK(rans.desScale == .01);
    CHECK(rans.desMode == DNDS::Physics::RANS::SAHybridMode::DES97);
    CHECK(config.Root()["domains"][0]["settings"]["equation"]["rans"]["desMode"] == "DES97");
    CHECK(rans.useQCR);
    input["defaults"]["equation"]["rans"]["desMode"] = "WMLES";
    input["defaults"]["numerics"]["riemann"]["dissipationMode"] = 2;
    const auto hybrid = C::SimulationConfig::Resolve(input, 1);
    CHECK(hybrid.Domains()[0].settings.equation.rans.desMode == DNDS::Physics::RANS::SAHybridMode::WMLES);
    CHECK(hybrid.Domains()[0].settings.numerics.riemann.dissipationMode == C::Riemann::DissipationMode::DES);
    CHECK(hybrid.Root()["domains"][0]["settings"]["numerics"]["riemann"]["dissipationMode"] == "DES");
    input["defaults"]["numerics"]["riemann"]["dissipationMode"] = 3;
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 1));
    input["defaults"]["numerics"]["riemann"]["dissipationMode"] = "fullUpwind";
    input["defaults"]["equation"]["rans"]["desMode"] = "bad";
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 1));
    input["defaults"]["equation"]["rans"]["desMode"] = "WMLES";
    input["defaults"]["equation"]["rans"]["model"] = "none";
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 1));
}

TEST_CASE("Rotated Riemann settings resolve an independent secondary solver and reject unused selections")
{
    C::Json input;
    auto &numerics = input["defaults"]["numerics"];
    numerics["flux"] = "Roe_M9";
    auto &riemann = numerics["riemann"];
    riemann = {{"rotation", "velocityJump"}, {"secondaryFlux", "Roe_M2"}};
    const auto settings = C::SimulationConfig::Resolve(input, 1).Domains()[0].settings.numerics.riemann;
    const auto kernel = settings.KernelSettings(C::Riemann::Solver::Roe_M9);
    CHECK(kernel.rotation.mode == C::Riemann::RotationMode::VelocityJump);
    CHECK(kernel.rotation.secondary == C::Riemann::Solver::Roe_M2);
    riemann["secondaryFlux"] = "invalid";
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 1));
    riemann["secondaryFlux"] = "Roe_M3";
    riemann["fixScale"] = 0;
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 1));
    riemann = {{"rotation", "none"}, {"secondaryFlux", "Roe_M2"}};
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 1));
}

TEST_CASE("Halo freshness audits are opt-in and the collective check switch overrides them")
{
    const auto defaults = C::SimulationConfig::Resolve(C::Json::object(), 1);
    CHECK_FALSE(defaults.Domains()[0].settings.execution.haloFreshnessChecks);
    CHECK_FALSE(defaults.Domains()[0].settings.CheckHaloFreshness());
    C::Json input{{"defaults", {{"execution", {{"haloFreshnessChecks", true}}}}}};
    CHECK(C::SimulationConfig::Resolve(input, 1).Domains()[0].settings.CheckHaloFreshness());
    input["defaults"]["implicit"]["collectiveChecks"] = false;
    const auto disabled = C::SimulationConfig::Resolve(input, 1);
    CHECK(disabled.Domains()[0].settings.execution.haloFreshnessChecks);
    CHECK_FALSE(disabled.Domains()[0].settings.CheckHaloFreshness());
}
TEST_CASE("Interface capability checks admit coordinated DITR and honor the steady BDF1 override")
{
    C::Json input{{"domains", C::Json::array({{{"name", "a"}}, {{"name", "b"}}})},
                  {"defaults", {{"boundaries", {{"101", {{"kind", "interface"}}}}}}},
                  {"interfaces", C::Json::array({{{"donor", "a"}, {"receiver", "b"}, {"donorZone", 101}, {"receiverZone", 101}},
                                                 {{"donor", "b"}, {"receiver", "a"}, {"donorZone", 101}, {"receiverZone", 101}}})},
                  {"time", {{"method", "ditr"}}}};
    CHECK(C::SimulationConfig::Resolve(input, 1).Time().method == "ditr");
    input["time"]["steady"] = true;
    CHECK(C::SimulationConfig::Resolve(input, 1).Time().method == "bdf1");
    input["domains"][1]["overrides"]["equation"]["referenceScales"] =
        {{"rho0", 1.2}, {"U0", 3.}, {"L0", 2.}, {"T0", 290.}};
    CHECK_THROWS_WITH_AS(C::SimulationConfig::Resolve(input, 1),
                         doctest::Contains("identical equation, material and scaling"), std::exception);
}
TEST_CASE("Polynomial viscous reconstruction is explicit and retains the previous primitive default")
{
    const auto defaults = C::SimulationConfig::Resolve(C::Json::object(), 2);
    CHECK(defaults.Domains()[0].settings.numerics.viscousGradient == "primitive");
    const auto polynomial = C::SimulationConfig::Resolve({{"defaults", {{"numerics", {{"viscousGradient", "polynomial"}, {"viscousLimited", false}, {"noGRPOnWall", true}}}}}}, 2);
    CHECK(polynomial.Domains()[0].settings.numerics.viscousGradient == "polynomial");
    CHECK_FALSE(polynomial.Domains()[0].settings.numerics.viscousLimited);
    CHECK(polynomial.Domains()[0].settings.numerics.noGRPOnWall);
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"numerics", {{"viscousGradient", "missing"}}}}}}, 2));
}
TEST_CASE("Physical timestep PP has explicit validated controls and is disabled by the steady limit")
{
    CHECK_FALSE(C::SimulationConfig::Resolve(C::Json::object(), 2).Time().positivity.enabled);
    C::Json input{{"time", {{"positivity", {{"enabled", true}, {"relax", .7}, {"scale", 1.5}, {"increaseLimit", 1.25}}}}}};
    const auto config = C::SimulationConfig::Resolve(input, 2);
    CHECK(config.Time().positivity.enabled);
    CHECK(config.Time().positivity.relax == .7);
    CHECK(config.Time().positivity.scale == 1.5);
    CHECK(config.Time().positivity.increaseLimit == 1.25);
    input["time"]["steady"] = true;
    const auto steady = C::SimulationConfig::Resolve(input, 2);
    CHECK_FALSE(steady.Time().positivity.enabled);
    CHECK(steady.Provenance().at("/time/positivity/enabled") == "BDF1 steady limit");
    for (const auto *name : {"relax", "scale", "increaseLimit"})
    {
        auto bad = input;
        bad["time"]["positivity"][name] = 0;
        CHECK_THROWS(C::SimulationConfig::Resolve(bad, 2));
    }
    input["time"]["positivity"]["relax"] = 1.1;
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 2));
}
TEST_CASE("Strict implicit VR acceptance needs an explicit positive reconstruction tolerance")
{
    C::Json input{{"defaults", {{"implicit", {{"requireConvergedReconstruction", true}}}, {"numerics", {{"reconstruction", "variational"}}}}}};
    CHECK_THROWS(C::SimulationConfig::Resolve(input, 1));
    input["defaults"]["numerics"]["reconstructionTolerance"] = 1e-10;
    CHECK(C::SimulationConfig::Resolve(input, 1).Domains()[0].settings.implicit.requireConvergedReconstruction);
}
TEST_CASE("Steady config resolves Euler's BDF1 infinite timestep override with provenance")
{
    const auto config = C::SimulationConfig::Resolve({{"time", {{"steady", true}, {"method", "esdirk4"}, {"steps", 123}, {"finalTime", 10}, {"cfl", 1}, {"maxRetries", 3}}}}, 2);
    CHECK(config.Time().steady);
    CHECK(config.Time().method == "bdf1");
    CHECK(config.Time().steps == 1);
    CHECK(config.Time().tEnd == 0);
    CHECK(config.Time().finalTime == -1);
    CHECK(config.Time().cfl == 0);
    CHECK(config.Time().maxRetries == 0);
    CHECK(config.Root()["time"]["method"] == "bdf1");
    CHECK(config.Provenance().at("/time/method") == "BDF1 steady limit");
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"implicit", {{"consoleInterval", -1}}}}}}, 2));
    CHECK_THROWS(C::SimulationConfig::Resolve(
        {{"time", {{"steady", true}, {"sourceSplitting", "strang"}}},
         {"defaults", {{"equation", {{"source", "chemical"}}}}}},
        2));
}
TEST_CASE("Deprecated time and output aliases are exclusive with their canonical controls")
{
    const auto oldTime = C::SimulationConfig::Resolve({{"time", {{"finalTime", 2.5}}}}, 1);
    CHECK(oldTime.Time().tEnd == 2.5);
    CHECK(oldTime.Time().finalTime == -1);
    const auto oldOutput = C::SimulationConfig::Resolve({{"output", {{"interval", 7}}}}, 1);
    CHECK(oldOutput.Output().checkpointInterval == 7);
    CHECK(oldOutput.Output().interval == -1);
    CHECK(oldOutput.Output().finalSnapshot);
    const auto noFinalSnapshot = C::SimulationConfig::Resolve({{"output", {{"finalSnapshot", false}}}}, 1);
    CHECK_FALSE(noFinalSnapshot.Output().finalSnapshot);

    CHECK_THROWS_WITH(C::SimulationConfig::Resolve({{"time", {{"tEnd", 2.5}, {"finalTime", 2.5}}}}, 1),
                      doctest::Contains("only time.tEnd"));
    CHECK_THROWS_WITH(C::SimulationConfig::Resolve({{"output", {{"checkpointInterval", 7}, {"interval", 7}}}}, 1),
                      doctest::Contains("only output.checkpointInterval"));
    CHECK_THROWS_WITH(C::SimulationConfig::Resolve({{"time", {{"finalTime", 2.5}}}}, 1,
                                                   {{"/time/tEnd", 2.5}}),
                      doctest::Contains("only time.tEnd"));
    CHECK_THROWS_WITH(C::SimulationConfig::Resolve({{"output", {{"interval", 7}}}}, 1,
                                                   {{"/output/checkpointInterval", 7}}),
                      doctest::Contains("only output.checkpointInterval"));
    CHECK_THROWS_WITH(C::SimulationConfig::Resolve({{"output", {{"implicit", {{"checkpointInterval", 2}}}}}}, 1),
                      doctest::Contains("internal-iteration"));
    const C::Json multiDomain{{"domains", C::Json::array({{{"name", "a"}}, {{"name", "b"}}})},
                              {"time", {{"method", "bdf1"}}},
                              {"output", {{"implicit", {{"checkpointInterval", 2}}}}}};
    CHECK_THROWS_WITH(C::SimulationConfig::Resolve(multiDomain, 2),
                      doctest::Contains("exact internal checkpoints currently require one domain"));
}
TEST_CASE("Reconstruction PP controls are explicit and reject unsupported compatibility combinations")
{
    C::NumericsSettings settings;
    CHECK(settings.positivityReconstruction == "Euler");
    CHECK(settings.positivityClippedReferencePolicy == "fallbackToBase");
    CHECK_NOTHROW(settings.ValidatePositivity());
    settings.positivity = true;
    settings.positivityCompressToMean = false;
    CHECK_NOTHROW(settings.ValidatePositivity());
    settings.positivityReconstruction = "Segment";
    CHECK_THROWS(settings.ValidatePositivity());
    settings.positivityCompressToMean = true;
    CHECK_NOTHROW(settings.ValidatePositivity());
    settings.positivityBetaPower = -1;
    CHECK_THROWS(settings.ValidatePositivity());
    settings.positivityBetaPower = 2;
    CHECK_THROWS(settings.ValidatePositivity());
    settings.positivityReconstruction = "Euler";
    CHECK_NOTHROW(settings.ValidatePositivity());
    settings.positivityReconstruction = "unknown";
    CHECK_THROWS(settings.ValidatePositivity());
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"numerics", {{"positivityReconstruction", "unknown"}}}}}}, 2));
    settings.positivityReconstruction = "Euler";
    settings.positivityClippedReferencePolicy = "backtracking";
    CHECK_NOTHROW(settings.ValidatePositivity());
    settings.positivityClippedReferencePolicy = "unknown";
    CHECK_THROWS(settings.ValidatePositivity());
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"numerics", {{"positivityClippedReferencePolicy", "unknown"}}}}}}, 2));
}
TEST_CASE("Cauchy implicit controls resolve through the root and reject contradictory paths")
{
    const auto defaults = C::SimulationConfig::Resolve(C::Json::object(), 2);
    CHECK(defaults.Domains()[0].settings.implicit.residualComponents == std::vector<std::string>{"rho"});
    CHECK(defaults.Domains()[0].settings.numerics.gradient == "greenGauss");
    CHECK(defaults.Domains()[0].settings.numerics.reconstructionIterations == 1);
    CHECK(defaults.Domains()[0].settings.numerics.reconstructionTolerance == 0);
    CHECK(defaults.Domains()[0].settings.implicit.linear.stopping == "residual");
    const auto fixed = C::SimulationConfig::Resolve({{"defaults", {{"implicit", {{"linear", {{"method", "ilu"}, {"stopping", "fixedCount"}}}}}}}}, 2);
    CHECK(fixed.Domains()[0].settings.implicit.linear.stopping == "fixedCount");
    CHECK(fixed.Root()["domains"][0]["settings"]["implicit"]["linear"]["stopping"] == "fixedCount");
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"implicit", {{"linear", {{"method", "gmres"}, {"stopping", "fixedCount"}}}}}}}}, 2));
    const auto named = C::SimulationConfig::Resolve({{"defaults", {{"implicit", {{"residualComponents", {"rho", "flow.rhou"}}}}}}}, 2);
    CHECK(named.Domains()[0].settings.implicit.residualComponents == std::vector<std::string>{"rho", "flow.rhou"});
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"implicit", {{"residualComponents", {0}}}}}}}, 2));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"implicit", {{"residualComponents", {"rho", "rho"}}}}}}}, 2));
    for (const std::string method : {"ssprk3", "bdf1", "bdf2", "trapz", "esdirk2", "esdirk3", "esdirk4", "ditr"})
    {
        const auto config = C::SimulationConfig::Resolve({{"time", {{"method", method}}}, {"defaults", {{"implicit", {{"linear", {{"preconditioner", "ilu"}}}}}}}}, 2);
        CHECK(config.Time().method == method);
        CHECK(config.Domains()[0].settings.implicit.linear.preconditioner == "ilu");
        CHECK(config.Domains()[0].settings.implicit.sgs.exchangeBetweenSweeps == false);
    }
    CHECK_THROWS(C::SimulationConfig::Resolve({{"time", {{"method", "unavailable"}}}}, 2));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"time", {{"method", "ditr"}, {"ditr", {{"fraction", .9}}}}}}, 2));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"time", {{"method", "ditr"}, {"ditr", {{"iterations", 0}}}}}}, 2));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"time", {{"method", "ditr"}, {"ditr", {{"absoluteTolerance", -1}}}}}}, 2));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"implicit", {{"roeDissipation", true}}}}}}, 2));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"implicit", {{"iterations", 0}}}}}}, 2));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"implicit", {{"jacobianAction", "unknown"}}}}}}, 2));
    for (const std::string name : {"directEvaluated", "semiMatrixFree"})
        CHECK(C::SimulationConfig::Resolve({{"defaults", {{"implicit", {{"jacobianAction", name}}}}}}, 2)
                  .Domains()[0]
                  .settings.implicit.jacobianAction == name);
    CHECK(C::ImplicitSettings{}.jacobianAction == "assembled");
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"implicit", {{"linear", {{"preconditioner", "ilu"}}}, {"sgs", {{"exchangeBetweenSweeps", true}}}}}}}}, 2));
    CHECK(C::ImplicitILUSettings{}.ordering == "natural");
    CHECK(C::ImplicitILUSettings{}.preconditionerCorrections == 1);
    CHECK(C::ImplicitLinearSettings{}.componentScaling == "none");
    const auto metric = C::SimulationConfig::Resolve({{"defaults", {{"implicit", {{"linear", {{"componentScaling", "meanState"}}}, {"ilu", {{"preconditionerCorrections", 2}}}}}}}}, 2);
    CHECK(metric.Domains().front().settings.implicit.linear.componentScaling == "meanState");
    CHECK(metric.Domains().front().settings.implicit.ilu.preconditionerCorrections == 2);
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"implicit", {{"linear", {{"componentScaling", "unknown"}}}}}}}}, 2));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"implicit", {{"ilu", {{"ordering", "unknown"}}}}}}}}, 2));
    CHECK(C::SimulationConfig::Resolve({{"defaults", {{"implicit", {{"ilu", {{"ordering", "rcm"}}}}}}}}, 2).Domains().front().settings.implicit.ilu.ordering == "rcm");
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"implicit", {{"positivity", {{"rhsFPPRelax", 0}}}}}}}}, 2));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"implicit", {{"positivity", {{"rhsFPPReduction", "unknown"}}}}}}}}, 2));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"implicit", {{"multigrid", {{"levels", 3}}}}}}}}, 2));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"implicit", {{"multigrid", {{"levels", 1}}}}}}}}, 2));
    CHECK_NOTHROW(C::SimulationConfig::Resolve({{"time", {{"method", "bdf1"}}}, {"defaults", {{"numerics", {{"reconstruction", "variational"}, {"cfv", {{"maxOrder", 3}}}}}, {"implicit", {{"multigrid", {{"levels", 2}}}}}}}}, 2));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"numerics", {{"reconstruction", "variational"}, {"cfv", {{"maxOrder", 3}}}}}, {"implicit", {{"multigrid", {{"levels", 2}}}}}}}}, 2));
    const auto sor = C::SimulationConfig::Resolve({{"defaults", {{"execution", {{"overlap", false}}}, {"numerics", {{"cfv", {{"SORInstead", true}, {"coreFirst", false}}}}}}}}, 2);
    CHECK(sor.Domains()[0].settings.numerics.cfv.coreFirst);
    CHECK(sor.Root()["domains"][0]["settings"]["numerics"]["cfv"]["coreFirst"].get<bool>());
    CHECK(sor.Provenance().at("/domains/0/settings/numerics/cfv/coreFirst") == "Cauchy SOR logical ordering");
}
TEST_CASE("Cauchy partial analytic boundary profile receives nested schema defaults")
{
    const auto config = C::SimulationConfig::Resolve({{"defaults", {{"boundaries", {{"7", {{"kind", "analytic"}, {"profile", {{"kind", "doubleMachReflection"}}}}}}}}}}, 1);
    const auto &profile = config.Domains()[0].settings.boundaries.at("7").profile;
    CHECK(profile.kind == "doubleMachReflection");
    CHECK(profile.strength == 5);
    CHECK(profile.period == 10);
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"mesh", {{"boundaryIds", {{"FAR", 1}}}}}}}}, 1));
    CHECK(C::SimulationConfig::Resolve(C::Json::object(), 1).Output().hdfDeflateLevel == 0);
    CHECK(C::SimulationConfig::Resolve(C::Json::object(), 1).Output().historyPrecision == 10);
    CHECK(C::SimulationConfig::Resolve({{"output", {{"historyPrecision", 8}}}}, 1).Output().historyPrecision == 8);
    CHECK_THROWS(C::SimulationConfig::Resolve({{"output", {{"historyPrecision", 0}}}}, 1));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"output", {{"historyPrecision", 18}}}}, 1));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"output", {{"hdfDeflateLevel", 10}}}}, 1));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"output", {{"hdfDeflateLevel", -1}}}}, 1));
}
TEST_CASE("Cauchy root resolves profiles overrides CLI and condition defaults with provenance")
{
    const auto input = C::Json::parse(R"json({
        "profiles": {"gas": {"equation": {"gamma": 1.6}, "execution": {"layout": "soa"}}},
        "defaults": {"equation": {"gamma": 1.5}},
        "domains": [
            {"name": "left", "ranks": [2, 0], "profiles": ["gas"],
             "overrides": {"equation": {"gamma": 1.45}, "boundaries": {"7": {"kind": "farfield"}},
                 "numerics": {"cfv": {"boundaryZoneWeights": [[7, [1, 0.5, 0, 0]]]}}}},
            {"name": "right", "ranks": [1, 3],
             "overrides": {"numerics": {"cfv": {"boundaryDerivativeWeights": [1, 1, 1, 1]}}}}
        ]
    })json");
    const auto resolved = C::SimulationConfig::Resolve(input, 4, {{"/domains/0/settings/equation/gamma", 1.4}});
    REQUIRE(resolved.Domains().size() == 2);
    CHECK(resolved.Domains()[0].settings.equation.gamma == 1.4);
    CHECK(resolved.Domains()[1].settings.equation.gamma == 1.5);
    CHECK(resolved.Domains()[0].settings.execution.layout == "soa");
    CHECK(resolved.Domains()[1].settings.execution.layout == "aos");
    CHECK(resolved.Domains()[0].settings.boundaries.at("7").primitive[4] == 1);
    const std::array<DNDS::real, 4> valueOnly{1, 0, 0, 0}, allOrders{1, 1, 1, 1};
    CHECK(resolved.Domains()[0].settings.numerics.cfv.boundaryDerivativeWeights == valueOnly);
    CHECK(resolved.Domains()[0].settings.numerics.cfv.boundaryZoneWeights.at(7)[1] == 0.5);
    CHECK(resolved.Domains()[1].settings.numerics.cfv.boundaryDerivativeWeights == allOrders);
    const auto schema = C::SimulationConfig::InputSchema();
    CHECK(schema.at("properties").at("defaults").at("properties").at("numerics").at("properties").at("cfv").at("properties").at("boundaryDerivativeWeights").at("default") == C::Json(valueOnly));
    CHECK(resolved.RankGroups()[0].ranks == std::vector<int>{2, 0});
    CHECK(resolved.Provenance().at("/domains/0/settings/equation/gamma") == "CLI /domains/0/settings/equation/gamma");
    CHECK(resolved.Provenance().at("/domains/0/settings/execution/layout") == "profile gas");
    CHECK(resolved.Provenance().at("/domains/1/settings/equation/gamma") == "solver defaults");
    CHECK(resolved.Provenance().at("/domains/0/settings/boundaries/7/primitive/4") == "schema default");
    auto changed = input;
    changed["defaults"]["equation"]["gamma"] = 1.8;
    CHECK(resolved.Domains()[1].settings.equation.gamma == 1.5);
}
TEST_CASE("Cauchy rejects unknown nested keys unused contradictory settings and unsupported capabilities")
{
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"equation", {{"gama", 1.4}}}}}}, 2));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"numerics", {{"cfv", {{"functional", {{"badWeight", 1}}}}}}}}}}, 2));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"boundaries", {{"7", {{"badBC", 1}}}}}}}}, 2));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"boundaries", {{"07", C::Json::object()}}}}}}, 2));
    CHECK_NOTHROW(C::SimulationConfig::Resolve({{"defaults", {{"numerics", {{"riemann", {{"fixScale", 0}}}}}}}}, 2));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"numerics", {{"flux", "Roe_M3"}, {"riemann", {{"fixScale", 0}}}}}}}}, 2));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"defaults", {{"equation", {{"viscosity", 0.1}}}}}}, 2));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"time", {{"dt", -1}}}}, 2));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"time", {{"steps", 2.5}}}}, 2));
    CHECK_THROWS(C::SimulationConfig::Resolve({{"domains", C::Json::array({{{"name", "bad"}, {"ranks", {0, 0}}}})}}, 2));
    CHECK_THROWS(C::SimulationConfig::Resolve(C::Json::object(), 2, {{"/domains/0/settings/numerics/mispelled", 1}}));
    const C::Json unsupported{{"defaults", {{"execution", {{"device", "cuda"}}}, {"equation", {{"eos", "realGas"}}}}}};
    try
    {
        C::SimulationConfig::Resolve(unsupported, 2);
        FAIL("missing capabilities were accepted");
    }
    catch (const std::exception &error)
    {
#ifdef DNDS_USE_CUDA
        CHECK(std::string(error.what()).find("CUDA supports perfect-gas") != std::string::npos);
#else
        CHECK(std::string(error.what()).find("backend cuda") != std::string::npos);
#endif
        CHECK(std::string(error.what()).find("EOS realGas") != std::string::npos);
    }
}
