#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "StaticOversetFixture.hpp"
#include "Cauchy/Geometry/TreeOversetRuntime.hpp"
#include "CFV/Plans/WallDistanceSamples.hpp"

namespace
{
    namespace C = DNDS::Cauchy;
    namespace T = StaticOversetTest;

    C::Json PhysicsInput(int ranks, bool acm, const std::string &model, int order,
                         const std::string &limiter, bool split = false)
    {
        auto input = T::MovingInput(ranks, split, "ditr");
        if (acm)
            input["defaults"] = T::FreePressureInput(ranks).at("defaults");
        input["time"]["method"] = "ditr";
        input["time"]["ditr"] = {{"variant", "U2R1"}, {"fraction", 1. / 3.}, {"theta", 8. / 9.}};
        input.erase("linearCoupling");
        auto &defaults = input["defaults"];
        defaults["implicit"]["minIterations"] = 3;
        auto &num = defaults["numerics"];
        num["faceFallback"] = false;
        num["viscousGradient"] = "polynomial";
        num["reconstruction"] = order == 1 ? "gradient" : "variational";
        num["limiter"] = limiter;
        num["cfv"] = {{"maxOrder", order}, {"intOrder", order == 3 ? 5 : 3}};
        num["reconstructionIterations"] = 3;
        if (acm || model != "none")
        {
            auto &eq = defaults["equation"];
            eq["viscosityModel"] = acm ? "constantKinematic" : "constant";
            eq["transport"] = acm ? "Newtonian" : "NewtonianFourier";
            eq["viscosity"] = .001;
            for (int d = 1; d < 3; ++d)
                input["domains"][d]["overrides"]["boundaries"]["101"]["kind"] = "noSlipWall";
        }
        if (acm)
        {
            defaults["equation"]["acmBeta2"] = 4.;
            input["treeOverset"]["initialRate"]["checkEndpoint"] = true;
        }
        if (model != "none")
        {
            defaults["equation"]["rans"] = {{"model", model}, {"viscosityReference", .001}};
            const bool sa = model == "SA";
            if (acm)
            {
                auto &state = defaults["initialState"]["state"];
                state.push_back(sa ? .1 : .001);
                if (!sa)
                    state.push_back(2.);
                defaults["referenceState"] = defaults["initialState"];
            }
            else
            {
                auto &values = defaults["initialRANS"];
                values[sa ? "rhoNuTilde" : "rhoK"] = sa ? .1 : .001;
                if (!sa)
                    values[model == "RealizableKE" ? "rhoEpsilon" : "rhoOmega"] = model == "RealizableKE" ? .001 : 2.;
                num["ransState"]["referenceConservative"] = values;
            }
            input["domains"][1]["overrides"]["execution"] = {{"fieldGrouping", "equationBlocks"}, {"layout", "soa"}};
        }
        return input;
    }

    // Run short capped steps through the canonical stage graph, including a
    // change of support. These are finite-state and connectivity checks.
    void AdvancePair(const C::Json &input, const DNDS::MPIInfo &mpi, bool refine)
    {
        const auto config = C::SimulationConfig::ResolveCollective(input, mpi.comm);
        REQUIRE(config.RankLocalLinear());
        C::Simulation simulation(config, mpi.comm, T::Geometry);
        const bool acm = config.Domains()[0].settings.equation.system == "incompressibleACM";
        const bool rans = config.Domains()[0].settings.equation.rans.model != "none";
        double reaction = 0;
        for (int step = 0; step < 2; ++step)
        {
            if (step && refine)
            {
                C::OversetUpdateRequest request;
                auto &size = request.size.emplace();
                size.backgroundCap = .15625;
                size.version = 8;
                size.settings.maximumLevel = 6;
                size.settings.minimumSide = .15625;
                size.settings.balanceRoundLimit = 9;
                request.refreshReconstruction = true;
                simulation.UpdateTreeOverset(request);
                CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(simulation.GetOversetDiagnostics().prolongations, mpi.comm) > 0);
            }
            if (config.Domains()[0].settings.numerics.riemann.dissipationMode == C::Riemann::DissipationMode::DES)
            {
                // SA shielding needs the same physical gradient route as SST.
                // Probe the cold and reused CFL caches on both mesh generations.
                auto time = config.Time();
                time.dt = .005;
                time.cfl = .001;
                std::vector<C::PhysicalStepLimit> reports;
                const auto first = simulation.SelectPhysicalStep(time, reports);
                CHECK(first > 0);
                CHECK(first < time.dt);
                CHECK(simulation.SelectPhysicalStep(time, reports) == doctest::Approx(first).epsilon(1e-13));
                CHECK(simulation.Step() == step);
            }
            REQUIRE(simulation.Advance(.005).accepted);
            CHECK(simulation.Step() == step + 1);
            CHECK(simulation.RankLinearWork().solves > 0);
            const auto packets = simulation.GetInterfaceDiagnostics();
            CHECK(packets.queryPoints > 0);
            CHECK(packets.launches == packets.retirements);
            CHECK(packets.bindings <= packets.launches);
            if (acm && config.Domains()[0].settings.equation.rans.model == "KOmegaWilcox" && step == 0)
                CHECK(packets.meanFallbacks > 0);
            CHECK(simulation.GetOversetDiagnostics().epoch == uint64_t(step));
            CHECK(simulation.GetOversetDiagnostics().stageGraphs == 2);
            if (acm)
                CHECK(std::isfinite(simulation.GetOversetDiagnostics().endpointContinuityRMS));
            double wall = 1e100;
            std::array<T::I, 2> coverage{};
            for (auto d : simulation.Placement().LocalDomains())
            {
                const auto &domain = simulation.GetDomain(d);
                const auto &fv = domain.Discretization();
                CHECK(fv.Equation().HasRANS() == rans);
                CHECK(fv.Equation().HasMixture() == (config.Domains()[d].settings.equation.eos == "idealGasMixture"));
                if (d == 0 && rans)
                {
                    wall = fv.Metrics().WallDistance()->LocalMinimumCellCenterDistance();
                    const auto lease = fv.Metrics().WallDistance()->AcquireRead();
                    const auto distances = lease.HostView();
                    const auto metric = fv.Metrics().AcquireRead();
                    bool valid = true;
                    metric.VisitCells([&](const auto &view)
                                      {
                        for (T::I i=0; i<domain.Dofs().Space().OwnedRows(); ++i)
                            if (view.IsActive(i))
                            {
                                const double value = distances.cellMean(i,0);
                                const bool covered = distances.Covered(value);
                                ++coverage[covered];
                                valid &= covered ? value > 0 && value <= 1.00001 : value == DNDS::veryLargeReal;
                            } });
                    CHECK(valid);
                }
                const auto &stages = domain.LastImplicitStages();
                REQUIRE_FALSE(stages.empty());
                const auto &residual = stages.back().residual;
                REQUIRE_FALSE(residual.empty());
                CHECK(std::all_of(residual.begin(), residual.end(), [](double v)
                                  { return std::isfinite(v); }));
                const auto &state = domain.Dofs();
                const auto read = state.ReadOwned();
                const auto layout = read.ComponentLayout();
                const auto values = layout.View();
                const auto geometry = fv.Metrics().AcquireRead();
                const auto names = fv.Equation().HasMixture() ? fv.Equation().Mixture().SpeciesNames() : std::vector<std::string>{};
                const auto water = std::find(names.begin(), names.end(), "H2O");
                bool valid = true;
                geometry.VisitCells([&](const auto &view)
                                    {
                    for (T::I i = 0; i < state.Space().OwnedRows(); ++i)
                        if (view.IsActive(i))
                        {
                            for (T::I j = 0; j < state.ComponentNumber(); ++j)
                                valid &= std::isfinite(values(i, j));
                            if (water != names.end())
                            {
                                const auto j = state.ComponentNumber() - T::I(names.size()) + 1 + (water - names.begin());
                                reaction = std::max(reaction, values(i, j));
                            }
                        } });
                CHECK(valid);
            }
            if (rans)
            {
                wall = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Min>(wall, mpi.comm);
                MPI_Allreduce(MPI_IN_PLACE, coverage.data(), 2, MPI_INT64_T, MPI_SUM, mpi.comm);
                CHECK(coverage[0] > 0);
                CHECK(coverage[1] > 0);
                CHECK(wall > 0);
                CHECK(wall < 2); // A periodic all-fluid root alone would return the far-wall sentinel.
            }
        }
        if (config.Domains()[0].settings.equation.source == "chemical")
            CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Max>(reaction, mpi.comm) > 0);
    }
}

TEST_CASE("Fitted CPU DITR uses the common VR and LVR families through motion and refinement")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    SUBCASE("P1 variational SOR")
    {
        for (bool acm : {true, false})
        {
            CAPTURE(acm);
            auto input = PhysicsInput(mpi.size, acm, "none", 1, "none");
            auto &num = input["defaults"]["numerics"];
            num["reconstruction"] = "variational";
            num["cfv"]["SORInstead"] = true;
            AdvancePair(input, mpi, false);
        }
    }
    SUBCASE("ACM P2") { AdvancePair(PhysicsInput(mpi.size, true, "none", 2, "none"), mpi, true); }
    SUBCASE("ACM P3") { AdvancePair(PhysicsInput(mpi.size, true, "none", 3, "none"), mpi, false); }
    SUBCASE("gas P2 WBAP") { AdvancePair(PhysicsInput(mpi.size, false, "none", 2, "WBAP"), mpi, false); }
    SUBCASE("gas P3") { AdvancePair(PhysicsInput(mpi.size, false, "none", 3, "none"), mpi, true); }
    SUBCASE("gas LVR")
    {
        for (const std::string variant : {"v1", "v2", "v3"})
            for (int order : {2, 3})
            {
                CAPTURE(variant);
                CAPTURE(order);
                auto input = PhysicsInput(mpi.size, false, "none", order, "LVR");
                auto &num = input["defaults"]["numerics"];
                num["positivity"] = true;
                num["p1Limiter"] = variant == "v1" ? "Barth" : variant == "v2" ? "WBAP"
                                                                               : "WBAP_Barth";
                num["limitedVR"] = {{"variant", variant}, {"alphaMax", 1.}, {"contactAlphaMax", 1.}};
                if (variant == "v3")
                {
                    num["flux"] = "Roe_M9";
                    num["riemann"] = {{"pressureBlendFlux", "HLL"}};
                }
                AdvancePair(input, mpi, variant == "v3" && order == 2);
            }
    }
}

TEST_CASE("Fitted DITR reuses each stage's query rows after a donor crosses an ownership cut")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    auto input = PhysicsInput(mpi.size, false, "none", 2, "LVR");
    // A Q3 point near the far left tip moves from y = .081 to .0785
    // between the two stages. Put the BG midline between those locations.
    input["domains"][0]["overrides"]["mesh"]["cartesian"]["origin"] = {-5., -4.92, 0.};
    input["defaults"]["numerics"]["positivity"] = true;
    AdvancePair(input, mpi, false);
}

TEST_CASE("Fitted CPU DITR preserves RANS rows and wall support across domain field groupings")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    SUBCASE("ACM SA") { AdvancePair(PhysicsInput(mpi.size, true, "SA", 1, "Barth"), mpi, true); }
    SUBCASE("ACM SA distributed material distance through motion and adaptation")
    {
        auto input = PhysicsInput(mpi.size, true, "SA", 1, "Barth");
        for (int fg : {1, 2})
            input["domains"][fg]["overrides"]["mesh"]["wallSearch"] = {{"backend", "distributedBVH"}};
        AdvancePair(input, mpi, true);
    }
    SUBCASE("ACM Wilcox") { AdvancePair(PhysicsInput(mpi.size, true, "KOmegaWilcox", 2, "none"), mpi, false); }
    SUBCASE("ACM SST split") { AdvancePair(PhysicsInput(mpi.size, true, "KOmegaSST", 2, "none", mpi.size > 1), mpi, false); }
    SUBCASE("gas SA") { AdvancePair(PhysicsInput(mpi.size, false, "SA", 1, "WBAP_Barth"), mpi, true); }
    SUBCASE("gas Wilcox") { AdvancePair(PhysicsInput(mpi.size, false, "KOmegaWilcox", 2, "WBAP"), mpi, false); }
    SUBCASE("gas P3 WBAP with RANS overlay")
    {
        auto input = PhysicsInput(mpi.size, false, "SA", 3, "WBAP");
        auto &num = input["defaults"]["numerics"];
        num["ransP1Overlay"] = true;
        num["p1Limiter"] = "WBAP_Barth";
        input["defaults"]["implicit"]["sourceJacobianMode"] = "rhsQuadrature";
        AdvancePair(input, mpi, false);
    }
    SUBCASE("gas SST LVR") { AdvancePair(PhysicsInput(mpi.size, false, "KOmegaSST", 2, "LVR"), mpi, true); }
    SUBCASE("gas realizable k-epsilon") { AdvancePair(PhysicsInput(mpi.size, false, "RealizableKE", 1, "WBAP"), mpi, false); }
}

TEST_CASE("Fitted CPU DITR transfers DES shielding on center and quadrature routes")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    for (int order : {1, 2})
    {
        CAPTURE(order);
        auto input = PhysicsInput(mpi.size, false, order == 1 ? "SA" : "KOmegaSST", order,
                                  order == 1 ? "Barth" : "LVR", mpi.size > 1);
        auto &defaults = input["defaults"];
        defaults["equation"]["rans"]["desScale"] = .65;
        defaults["numerics"]["riemann"] = {{"dissipationMode", "DES"}, {"dissipationCoefficient", .2}};
        defaults["numerics"]["ransCellCenterViscosity"] = true;
        AdvancePair(input, mpi, false);
    }
}

#ifdef DNDS_USE_CANTERA
TEST_CASE("Fitted CPU DITR transfers reacting mixture means with and without turbulence")
{
    DNDS::MPIInfo mpi;
    mpi.setWorld();
    for (int order : {1, 2, 3})
    {
        CAPTURE(order);
        auto input = PhysicsInput(mpi.size, false, order == 2 ? "SA" : "none", order, "WBAP");
        if (order == 1)
            input["time"]["sourceSplitting"] = "strang";
        auto &defaults = input["defaults"];
        auto &equation = defaults["equation"];
        equation["eos"] = "idealGasMixture";
        equation["source"] = "chemical";
        equation["viscosity"] = 0.;
        equation["mixture"] = {{"mechanismFile", "h2o2.yaml"}, {"U0", 1000.}, {"T0", 1000.}, {"L0", .001}};
        defaults["numerics"]["positivity"] = true;
        defaults["initialTemperature"] = 1.2;
        defaults["initialMassFractions"] = {{"H2", .03}, {"O2", .2}, {"H", 1e-7}};
        input["domains"][2]["overrides"]["execution"]["fieldGrouping"] = "equationBlocks";
        AdvancePair(input, mpi, true);
    }
}
#endif

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    int status;
    {
        doctest::Context context(argc, argv);
        status = context.run();
    }
    DNDS::MPI::Finalize();
    return status;
}
