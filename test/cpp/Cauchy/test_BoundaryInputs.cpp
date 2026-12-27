#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Cauchy/Discretization/BoundaryMigration.hpp"
#include "Cauchy/Core/DomainPlacement.hpp"
#include "Cauchy/Geometry/GeometryRedistribution.hpp"
#include "Cauchy/Discretization/CPU/FiniteVolumeBoundaryKernels.hpp"
#include "CompactManagedStencilFixture.hpp"
#include "Cauchy/Input/FlowProfile.hpp"
#include "Cauchy/Implicit/ACMPressureGauge.hpp"
#include "Cauchy/Input/StateInput.hpp"
#include "Cauchy/Boundary/BoundaryPointOperator.hpp"
#include "Cauchy/Boundary/RANSWallFunction.hpp"
#include "../CFV/ReconstructionFixture.hpp"

namespace C = DNDS::Cauchy;
namespace R = DNDS::Runtime;
using I = DNDS::index;
static DNDS::MPIInfo mpi;

TEST_CASE("Equilibrium SA and SST wall functions recover independent wall-unit profiles" * doctest::test_suite("rank-local"))
{
    using Law = C::WallFunctionKind;
    // SA references integrate dU+/dy+ directly (AJS eq. 30). SST references
    // independently invert Spalding and blend the two curves (Knopp eq. 15).
    const double y[] = {1, 10, 30, 100, 1000};
    const double sa[] = {.9999842122926746, 8.954466961363435, 13.381478631828129, 16.32021607571029, 21.887511876791972};
    const double sst[] = {.9998443943914377, 8.362799271617462, 13.001450104815714, 16.332073235024893, 21.948183607273506};
    for (bool twoEquation : {false, true})
        for (int i = 0; i < 5; ++i)
        {
            const auto result = C::EvaluateRANSWallFunction(Law::AllmarasKnopp, twoEquation, twoEquation ? sst[i] : sa[i],
                                                            y[i], 1, 1, 1, 1, 1, 1, .72, false);
            REQUIRE(result.valid);
            CHECK(result.uTau == doctest::Approx(1).epsilon(1e-8));
            CHECK(result.heat == 0);
        }
    const auto kader = C::EvaluateRANSWallFunction(Law::AllmarasKnopp, true, sst[2], 30, 1, 1, 1, 1.1, 1, 2, .72, true);
    REQUIRE(kader.valid);
    CHECK(kader.omega == doctest::Approx(.3598915989159892));
    CHECK(kader.heat == doctest::Approx(.020273326109255637));
    // Isobaric cold-wall case. The independent reference integrates
    // (T/Tw)^(-1/2) in velocity and solves the implicit momentum law.
    for (bool twoEquation : {false, true})
    {
        const auto result = C::EvaluateRANSWallFunction(Law::NicholsNelson, twoEquation, 240, .01, 1.1, 1e-5, 1.4e-5,
                                                        340, 265, 1005, .72, true);
        REQUIRE(result.valid);
        CHECK(result.shear == doctest::Approx(90.11369216).epsilon(1e-8));
        CHECK(result.heat == doctest::Approx(52768.60238).epsilon(1e-8));
        if (twoEquation)
        {
            CHECK(result.k == doctest::Approx(241.0941051).epsilon(1e-8));
            CHECK(result.omega == doctest::Approx(6658.886237).epsilon(1e-8));
        }
        else
            CHECK(result.nuTilde == doctest::Approx(.03620637168).epsilon(1e-8));
    }
    for (auto law : {Law::AllmarasKnopp, Law::NicholsNelson})
    {
        const auto stationary = C::EvaluateRANSWallFunction(law, true, 0, .5, 1, .01, .01, 1, 2, 2, 1, true);
        REQUIRE(stationary.valid);
        CHECK(stationary.shear == 0);
        CHECK(stationary.heat == doctest::Approx(-.02));
        CHECK(stationary.omega == doctest::Approx(3.2));
        CHECK_FALSE(C::EvaluateRANSWallFunction(law, false, 1, 0, 1, .01, .01, 1, 1, 1, 1, false).valid);
    }
}

TEST_CASE("Analytic boundary numerical failures return status through both equation entries" * doctest::test_suite("rank-local"))
{
    C::DomainSettings settings;
    auto &input = settings.boundaries["4"];
    input.kind = "analytic";
    input.profile.kind = "isentropicVortex";
    input.profile.strength = 100;
    input.profile.center = {0, 0, 0};
    const auto equation = C::EquationSystem::Resolve(settings.equation);
    C::BoundarySystem boundaries(settings.boundaries, equation);
    const auto &condition = boundaries.At(4);
    const auto inside = equation.Gas().Conservative({1, 0, 0, 0, 1});
    const C::Vector3 normal{1, 0, 0};
    const auto fixed = condition.TryExterior(equation.Gas(), inside, normal);
    CHECK_FALSE(fixed);
    CHECK(fixed.status.code == DNDS::NumericalError::InvalidState);
    auto evaluator = equation.MakePointEvaluator({}, {});
    C::BoundaryPointOperator boundary(equation);
    std::vector<DNDS::real> point(inside.begin(), inside.end());
    const auto generic = boundary.TryEvaluate(point, condition, 0, normal, {}, evaluator,
                                              {}, 0, C::BoundaryPointStateKind::ExteriorState);
    CHECK_FALSE(generic);
    CHECK(generic.code == DNDS::NumericalError::InvalidState);
    // Only the checked setup/binding convenience is allowed to throw.
    CHECK_THROWS(condition.Exterior(equation.Gas(), inside, normal));
}

TEST_CASE("Viscous penalty uses the stationary wall velocity and midpoints supplied interface rows" * doctest::test_suite("rank-local"))
{
    for (bool acm : {false, true})
    {
        CAPTURE(acm);
        C::EquationSettings settings;
        if (acm)
        {
            settings.system = "incompressibleACM";
            settings.eos = "none";
        }
        const auto equation = C::EquationSystem::Resolve(settings);
        C::BoundaryPointOperator boundary(equation);
        auto evaluator = equation.MakePointEvaluator();
        C::BoundaryCondition condition;
        condition.kind = C::BoundaryKind::NoSlipWall;
        std::vector<double> inside{2, -1, .5, 3}, wall{0, 0, 0, 3};
        if (!acm)
        {
            condition.isothermal = true;
            condition.temperature = 2 / equation.Gas().gasConstant;
            const auto state = equation.Gas().Conservative({2, 2, -1, .5, 3});
            const auto target = equation.Gas().Conservative({1.5, 0, 0, 0, 3});
            inside.assign(state.begin(), state.end());
            wall.assign(target.begin(), target.end());
        }
        auto point = inside;
        REQUIRE(boundary.TryEvaluate(point, condition, 0, {1, 0, 0}, {}, evaluator, {}, 0,
                                     C::BoundaryPointStateKind::ViscousPenaltyTrace));
        for (size_t j = 0; j < point.size(); ++j)
            CHECK(point[j] == doctest::Approx(wall[j]));

        if (acm)
        {
            condition.acmState = {-.2, .4, .6, 1., 0., 0.};
            for (auto kind : {C::BoundaryKind::VelocityInlet, C::BoundaryKind::PressureOutlet, C::BoundaryKind::Farfield})
            {
                CAPTURE(int(kind));
                condition.kind = kind;
                point = inside;
                REQUIRE(boundary.TryEvaluate(point, condition, 0, {1, 0, 0}, {}, evaluator, {}, 0,
                                             C::BoundaryPointStateKind::ViscousPenaltyTrace));
                auto expected = inside;
                if (kind == C::BoundaryKind::Farfield)
                {
                    // The characteristic solver already returns the physical state.
                    REQUIRE(boundary.TryEvaluate(expected, condition, 0, {1, 0, 0}, {}, evaluator, {}, 0,
                                                 C::BoundaryPointStateKind::ExteriorState));
                    CHECK(expected != inside);
                }
                else if (kind == C::BoundaryKind::VelocityInlet)
                    std::copy_n(condition.acmState.begin(), 3, expected.begin());
                else
                    expected[3] = condition.acmState[3];
                for (size_t j = 0; j < point.size(); ++j)
                    CHECK(point[j] == doctest::Approx(expected[j]));
            }
        }
        condition.kind = C::BoundaryKind::Interface;
        const int width = int(inside.size());
        R::Array<double> packet(R::RowLayout::Dense(1, width));
        {
            auto write = packet.Write();
            for (int j = 0; j < width; ++j)
                write.View()(0, j) = wall[j];
        }
        const auto read = packet.Read();
        point = inside;
        REQUIRE(boundary.TryEvaluate(point, condition, 0, {1, 0, 0}, {}, evaluator, {}, 0,
                                     C::BoundaryPointStateKind::ViscousPenaltyTrace, {}, 0, read.View<R::UniformTableRows>()));
        for (int j = 0; j < width; ++j)
            CHECK(point[j] == doctest::Approx(.5 * (inside[j] + wall[j])));
    }
}

TEST_CASE("DMR bottom producer resolves prescribed and reflecting pieces in world coordinates" * doctest::test_suite("rank-local"))
{
    C::DomainSettings settings;
    settings.boundaries["4"].kind = "doubleMachBottom";
    settings.boundaries["4"].profile.kind = "doubleMachReflection";
    const auto equation = C::EquationSystem::Resolve(settings.equation);
    C::BoundarySystem boundaries(settings.boundaries, equation);
    const auto &condition = boundaries.At(4);
    CHECK_NOTHROW(condition.ValidateEquationProducer());
    C::BoundaryPointOperator boundary(equation);
    auto evaluator = equation.MakePointEvaluator({}, {});
    const auto inside = equation.Gas().Conservative({2, 3, -4, 1, 5});
    const C::Vector3 normal{0, -1, 0};
    for (const auto kind : {C::BoundaryPointStateKind::FaceTrace, C::BoundaryPointStateKind::ExteriorState})
        for (double x : {.1, 1. / 6, .3})
        {
            CAPTURE(x);
            CAPTURE(int(kind));
            std::vector<DNDS::real> point(inside.begin(), inside.end());
            REQUIRE(boundary.TryEvaluate(point, condition, 0, normal, {x, 0, 0}, evaluator, {}, 0, kind));
            const auto expected = x < 1. / 6
                                      ? C::FlowState{8, 57.157676649772960, -33, 0, 563.5}
                                      : equation.Gas().Conservative({2, 3, kind == C::BoundaryPointStateKind::FaceTrace ? 0. : 4., 1, 5});
            for (int j = 0; j < 5; ++j)
                CHECK(point[j] == doctest::Approx(expected[j]).epsilon(1e-12));
            Eigen::MatrixXd jacobian(5, 5);
            REQUIRE(boundary.TryApproximateExteriorJacobian(jacobian, condition,
                                                            std::vector<DNDS::real>(inside.begin(), inside.end()),
                                                            normal, {x, 0, 0}, {}, 0));
            for (int i = 0; i < 5; ++i)
                for (int j = 0; j < 5; ++j)
                    CHECK(jacobian(i, j) == (x < 1. / 6 || i != j ? 0. : i == 2 ? -1.
                                                                                : 1.));
        }
    C::RigidMotionSettings motion;
    motion.translationVelocity = {1, 0, 0};
    const auto frame = C::RigidMotion(motion, 2).At(.2);
    CHECK(condition.KindAt({}, DNDS::OptionalRef<const C::RigidFrame>(frame)) == C::BoundaryKind::SlipWall);
}

TEST_CASE("VR wall target selection preserves the selected physical boundary equation")
{
    const auto mesh = CFVTest::CartesianHexes(mpi, 3);
    for (bool mirrored : {false, true})
    {
        CAPTURE(mirrored);
        C::DomainSettings settings;
        settings.mesh.dimension = 3;
        settings.boundaries["7"].kind = "slipWall";
        settings.numerics.reconstruction = "variational";
        settings.numerics.vrBoundaryValue = mirrored ? "physicalMirrored" : "physicalTrace";
        settings.numerics.faceFallback = false;
        settings.numerics.reconstructionIterations = 1;
        settings.numerics.cfv.maxOrder = 3;
        const auto equation = C::EquationSystem::Resolve(settings.equation);
        C::FiniteVolume fv(mesh, settings, equation);
        const auto plan = DNDS::CFV::VariationalReconstructionPlan::ConstructRecCoeff(fv.Metrics(), settings.numerics.cfv);
        auto state = fv.Metrics().BuildField(5), residual = fv.Metrics().BuildField(5);
        {
            auto write = state.Owned().Write();
            const auto u = write.View<R::UniformTableRows>();
            for (I iCell = 0; iCell < u.RowCount(); ++iCell)
            {
                const auto x = fv.Metrics().GetCellCent(iCell);
                const auto value = equation.Gas().Conservative({1 + .01 * x[0], .02 + .01 * x[1], -.03, .01, 10});
                for (int j = 0; j < 5; ++j)
                    u(iCell, j) = value[j];
            }
        }
        auto expected = plan.BuildWorkspace(5);
        auto expectedCoefficients = plan.BuildCoefficients(5);
        DNDS::Algebra::Fill(expectedCoefficients, 0.);
        auto boundary = plan.BuildBoundaryValues(5);
        {
            const auto read = state.Owned().Read();
            const auto u = read.View<R::UniformTableRows>();
            auto write = boundary.values.Write();
            const auto values = write.View<R::UniformTableRows>();
            for (I iPoint = 0; iPoint < plan.NumBoundaryQuadrature(); ++iPoint)
            {
                const auto point = plan.GetBoundaryQuadrature(iPoint);
                C::FlowState inside{};
                for (int j = 0; j < 5; ++j)
                    inside[j] = u(point.cell, j);
                auto trace = equation.Gas().Primitive(inside);
                double normalVelocity = 0;
                for (int d = 0; d < 3; ++d)
                    normalVelocity += trace.velocity[d] * point.normal[d];
                // Independent slip target: retain rho/p, remove the normal
                // velocity once for a face trace or twice for a mirrored target.
                for (int d = 0; d < 3; ++d)
                    trace.velocity[d] -= (mirrored ? 2 : 1) * normalVelocity * point.normal[d];
                const auto expectedTrace = equation.Gas().Conservative(
                    {trace.density, trace.velocity[0], trace.velocity[1],
                     trace.velocity[2], trace.pressure});
                for (int j = 0; j < 5; ++j)
                    values(iPoint, j) = expectedTrace[j];
            }
        }
        fv.Metrics().BindHalo(state).Begin().Wait();
        fv.Metrics().BindHalo(expectedCoefficients).Begin().Wait();
        plan.DoReconstructionIter(state, expectedCoefficients, expected, boundary);
        const auto check = [&](const auto &coefficients)
        {
            const auto a = coefficients.Owned().Read(), b = expectedCoefficients.Owned().Read();
            const auto actual = a.template View<R::UniformTableRows>(), oracle = b.View<R::UniformTableRows>();
            for (I iCell = 0; iCell < actual.RowCount(); ++iCell)
                for (I j = 0; j < actual.Width(); ++j)
                    CHECK(actual(iCell, j) == doctest::Approx(oracle(iCell, j)).epsilon(1e-12).scale(1));
        };
        R::EagerEngine engine;
        const auto stream = engine.CreateCPUStream();
        auto logical = C::EquationDofs::Coupled(equation.Schema(), state);
        auto output = C::EquationDofs::Coupled(equation.Schema(), residual);
        auto reconstruction = fv.BuildReconstructionState(logical);
        auto equationWorkspace = fv.BuildWorkspace(logical);
        fv.Evaluate(logical, output, *reconstruction, *equationWorkspace, engine, stream);
        check(fv.ReconstructionGuess(*reconstruction).CoupledField());
    }
}

TEST_CASE("Total inlet resolves physical vector input and applies static density to SA" * doctest::test_suite("rank-local"))
{
    C::DomainSettings input;
    input.equation.rans.model = "SA";
    input.equation.transport = "NewtonianFourier";
    input.equation.viscosity = .01;
    input.equation.gasConstant = 287. * 50 / 100;
    input.equation.referenceScales = {{"rho0", 2}, {"U0", 10}, {"L0", 3}, {"T0", 50}};
    auto &inlet = input.boundaries["7"];
    inlet.kind = "totalConditionInlet";
    inlet.state = {{"type", "totalPT_phy"}, {"state", {101325., 300., -2., 0., 0., 2.}}};
    const auto equation = C::EquationSystem::Resolve(input.equation);
    const auto prepared = C::ResolvePhysicalStateInputs(input, equation, {});
    C::BoundarySystem boundaries(prepared.settings.boundaries, equation);
    C::BoundaryPointOperator boundary(equation);
    auto evaluator = equation.MakePointEvaluator({}, {});
    const auto flow = equation.Gas().Conservative({1, .2, .1, 0, 4});
    for (const auto kind : {C::BoundaryPointStateKind::FaceTrace, C::BoundaryPointStateKind::ExteriorState})
    {
        std::vector<DNDS::real> point(flow.begin(), flow.end());
        point.push_back(7.);
        REQUIRE(boundary.TryEvaluate(point, boundaries.At(7), 0, {1, 0, 0}, {}, evaluator, {}, 0, kind));
        const double totalT = 6, totalP = 101325. / 200;
        const double cp = 1.4 / .4 * input.equation.gasConstant;
        const double temperature = totalT - .05 / (2 * cp);
        const double pressure = totalP * std::pow(temperature / totalT, 3.5);
        CHECK(point[0] == doctest::Approx(pressure / (input.equation.gasConstant * temperature)));
        CHECK(point[1] / point[0] == doctest::Approx(-std::sqrt(.05)));
        CHECK(point[2] == 0);
        CHECK(point[5] == doctest::Approx(2 * point[0]));
    }
    std::vector<DNDS::real> point(flow.begin(), flow.end());
    point.push_back(7.);
    CHECK_FALSE(boundary.TryEvaluate(point, boundaries.At(7), 0, {-1, 0, 0}, {}, evaluator, {}, 0,
                                     C::BoundaryPointStateKind::ExteriorState));
    const auto &condition = boundaries.At(7);
    const auto jacobian = condition.ExteriorJacobian(equation.Gas(), flow, {1, 0, 0}, {}, 0);
    for (int column = 0; column < 5; ++column)
    {
        auto plus = flow, minus = flow;
        const double epsilon = 1e-6;
        plus[column] += epsilon;
        minus[column] -= epsilon;
        const auto a = condition.Exterior(equation.Gas(), plus, {1, 0, 0}, {}, 0);
        const auto b = condition.Exterior(equation.Gas(), minus, {1, 0, 0}, {}, 0);
        for (int row = 0; row < 5; ++row)
            CHECK(jacobian[column * 5 + row] == doctest::Approx((a[row] - b[row]) / (2 * epsilon)).epsilon(2e-6).scale(1));
    }
    Eigen::MatrixXd approximate(6, 6);
    REQUIRE(boundary.TryApproximateExteriorJacobian(approximate, condition, point, {1, 0, 0}, {}, {}, 0));
    CHECK(approximate.isZero());
}

TEST_CASE("Moving ACM interface packets preserve a uniform inertial flow under a common pressure shift")
{
    const auto mesh = CFVTest::CartesianHexes(mpi, 2);
    C::DomainSettings settings;
    settings.mesh.dimension = 3;
    settings.equation.system = "incompressibleACM";
    settings.equation.eos = "none";
    settings.numerics.reconstruction = "gradient";
    settings.numerics.positivity = false;
    settings.boundaries["7"].kind = "interface";
    settings.motion.angularVelocity = {0., 0., .25};
    settings.numerics.flux = "Roe";
    const auto equation = C::EquationSystem::Resolve(settings.equation);
    C::FiniteVolume fv(mesh, settings, equation);
    auto state = C::EquationDofs::Coupled(equation.Schema(), fv.Metrics().BuildField(4));
    auto rate = C::EquationDofs::Coupled(equation.Schema(), fv.Metrics().BuildField(4));
    auto work = fv.BuildWorkspace(state);
    auto reconstruction = fv.BuildReconstructionState(state);
    R::EagerEngine engine;
    const auto stream = engine.CreateCPUStream();
    constexpr double time = .8;
    const auto velocity = fv.Motion().At(time).LocalVector({2., -1., .5});
    for (const double pressure : {-3., 2.})
    {
        CAPTURE(pressure);
        const std::vector<double> local{velocity[0], velocity[1], velocity[2], -3.};
        fv.InitializeConservative(state, local);
        auto packet = fv.BuildBoundaryInputs();
        for (auto *section : {&packet.FaceCenterValues(), &packet.QuadratureValues()})
        {
            auto write = section->WriteOwned();
            const auto rows = write.Block("flow");
            for (I i = 0; i < rows.RowCount(); ++i)
                for (int j = 0; j < 4; ++j)
                    rows(i, j) = local[j];
        }
        // Apply one signed offset to three different row spaces. A uniform
        // flow is preserved only if receiver pressures track the cell means.
        const double offset = pressure - local[3];
        for (auto *section : {&state, &packet.FaceCenterValues(), &packet.QuadratureValues()})
            C::NonlinearOperatorDetail::SubmitPressureOffset(engine, stream, *section, offset);
        stream.Record().WaitHost();
        if (state.Space().OwnedRows())
            CHECK(state.ReadOwned().Block("flow")(0, 3) == pressure);
        fv.PublishBoundaryInputs(packet, time);
        fv.SetBoundaryInputs(*work, packet);
        fv.Evaluate(state, rate, *reconstruction, *work, engine, stream, time);
        auto separate = C::EquationDofs::Coupled(equation.Schema(), fv.Metrics().BuildField(4));
        fv.EvaluateFlux(state, separate, *reconstruction, *work, DNDS::CFV::ReconstructionRegion::All, time);
        fv.AddSource(state, separate, *reconstruction, *work, time);
        // The replacement is at the same time with identical values. It is a
        // distinct packet from the one that prepared these face reconstructions.
        fv.SetBoundaryInputs(*work, fv.FreezeBoundaryInputs(packet));
        CHECK_THROWS_WITH_AS(fv.AddSource(state, separate, *reconstruction, *work, time),
                             doctest::Contains("prepared residual means, halo, interface packet or stage time changed"), std::runtime_error);
        const auto separateRead = separate.ReadOwned();
        const auto read = rate.ReadOwned();
        const auto rows = read.Block("flow");
        // In local axes du/dt = -Omega x u. A constant pressure offset has
        // zero gradient and cannot enter the algebraic continuity equation.
        const std::array<double, 4> expected{.25 * velocity[1], -.25 * velocity[0], 0., 0.};
        for (I i = 0; i < rows.RowCount(); ++i)
            for (int j = 0; j < 4; ++j)
            {
                CHECK(rows(i, j) == doctest::Approx(fv.Metrics().GetCellVol(i) * expected[j]).scale(1).epsilon(1e-12));
                CHECK(separateRead.Block("flow")(i, j) == doctest::Approx(rows(i, j)).scale(1).epsilon(1e-12));
            }
    }
}

TEST_CASE("P1 least squares uses affine receiver face-center values from an interface packet")
{
    const auto mesh = CFVTest::CartesianHexes(mpi, 3);
    C::DomainSettings settings;
    settings.mesh.dimension = 3;
    settings.boundaries["7"].kind = "interface";
    settings.numerics.reconstruction = "gradient";
    settings.numerics.gradient = "leastSquares";
    settings.numerics.p1Limiter = "none";
    const auto equation = C::EquationSystem::Resolve(settings.equation);
    C::FiniteVolume fv(mesh, settings, equation);
    const auto &metrics = fv.Metrics();
    const auto affine = [&](const auto &p)
    { return equation.Gas().Conservative({1 + .2 * p[0] - .1 * p[1] + .05 * p[2], .3, -.2, .1, 1.}); };
    auto field = metrics.BuildField(5), residual = metrics.BuildField(5);
    auto state = C::EquationDofs::Coupled(equation.Schema(), field);
    auto rhs = C::EquationDofs::Coupled(equation.Schema(), residual);
    {
        const auto geometryRead = metrics.AcquireRead();
        const auto geometry = geometryRead.HostView();
        auto write = field.Owned().Write();
        const auto rows = write.View();
        for (I iCell = 0; iCell < rows.RowCount(); ++iCell)
        {
            const auto value = affine(geometry.GetCellBary(iCell));
            for (int j = 0; j < 5; ++j)
                rows(iCell, j) = value[j];
        }
    }
    auto packet = fv.BuildBoundaryInputs();
    {
        auto write = packet.FaceCenterValues().WriteOwned();
        const auto rows = write.Block("flow");
        const auto &faces = fv.BoundaryFaces();
        REQUIRE(rows.RowCount() == I(faces.size()));
        for (I iFace = 0; iFace < rows.RowCount(); ++iFace)
        {
            const auto value = affine(faces[iFace].point);
            for (int j = 0; j < 5; ++j)
                rows(iFace, j) = value[j];
        }
    }
    fv.PublishBoundaryInputs(packet, 0.);
    auto reconstruction = fv.BuildReconstructionState(state);
    auto workspace = fv.BuildWorkspace(state);
    fv.SetBoundaryInputs(*workspace, packet);
    R::EagerEngine engine;
    const auto stream = engine.CreateCPUStream();
    fv.Evaluate(state, rhs, *reconstruction, *workspace, engine, stream);
    const auto read = residual.Owned().Read();
    auto prepared = C::EquationDofs::Coupled(equation.Schema(), metrics.BuildField(5));
    fv.EvaluateFlux(state, prepared, *reconstruction, *workspace);
    const auto fluxRead = prepared.ReadOwned();
    const auto flux = fluxRead.Block("flow");
    for (I cell = 0; cell < metrics.NumCell(); ++cell)
        for (int component = 0; component < 5; ++component)
            CHECK(flux(cell, component) == doctest::Approx(read.View()(cell, component)).epsilon(2e-13).scale(1));
    constexpr double densityRhs = -(.3 * .2 + (-.2) * (-.1) + .1 * .05);
    for (I iCell = 0; iCell < metrics.NumCell(); ++iCell)
        CHECK(std::abs(read.View()(iCell, 0) - densityRhs * metrics.GetCellVol(iCell)) < 2e-13);
}

TEST_CASE("Boundary migration separates translated quadrature points from centers and normals" * doctest::test_suite("rank-local"))
{
    constexpr double x = 1e12;
    std::array<std::array<double, 7>, 4> rows{{{x + .5, 0, 0, 0, 1, 0, 0},
                                               {x, 0, 0, 0, 1, 0, 1},
                                               {x, 0, 0, 0, 1, 0, 0},
                                               {x, 0, 0, 0, 1, 0, 0}}};
    C::BoundaryPoint target{};
    target.point = {x, 0, 0};
    target.normal = {0, 1, 0};
    std::vector<bool> used(rows.size());
    const auto match = [&]
    {
        return C::Detail::MatchBoundaryPoint(target, .5, [&](I i, int j)
                                             { return rows[i][j]; }, 0, rows.size(), used);
    };
    CHECK(match() == 2);
    used[2] = true;
    CHECK(match() == 3); // Exactly repeated quadrature entry.
    target.quadrature = -1;
    CHECK(match() == 1);
    target.normal[1] = -1;
    CHECK_THROWS(match());
    target.normal[1] = 1;
    target.quadrature = 0;
    target.point[0] = x + .25;
    CHECK_THROWS(match());
    // Two distinct near matches, neither exact. Consuming one arbitrarily
    // would silently change which payload is attached to the other point.
    used[2] = false;
    rows[2][0] = target.point[0] - .001;
    rows[3][0] = target.point[0] + .001;
    CHECK_THROWS(match());
}

TEST_CASE("Boundary migration admits ordered packet identities and validates cached publications")
{
    C::DomainSettings settings;
    settings.mesh.dimension = 3;
    settings.boundaries["7"].kind = "interface";
    settings.numerics.reconstruction = "constant";
    const C::FiniteVolume source(CFVTest::CartesianHexes(mpi, 2), settings, C::EquationSystem::Resolve(settings.equation));
    DNDS::Geom::ReorderInput request;
    request.explicitMaps.push_back({DNDS::Geom::EntityKind::Cell, std::vector<DNDS::MPI_int>(
                                                                      size_t(source.Metrics().NumCell()), (mpi.rank + 1) % mpi.size)});
    auto transition = C::PreparedGeometryRedistribution::Prepare(source.PreparedGeometry(), request, 1, source.Metrics().Communication());
    auto &transfer = transition->Transfer();
    const auto target = source.Redistribute(transfer, DNDS::CFV::DerivedDataPolicy::Migrate, R::ExecutionContext::Host());
    constexpr uint64_t generation = uint64_t(1) << 60;
    const auto make = [&](int mismatch)
    {
        C::StateEpoch epoch{3, 7, 2, generation, 1};
        C::BoundaryInterfaceSource origin;
        origin.donorDomain = 3;
        origin.receiverDomain = 4;
        origin.routeOwner = std::make_shared<int>(mpi.rank);
        origin.routeGeneration = generation;
        double time = .25;
        if (mpi.rank == 0)
        {
            if (mismatch == 1)
                ++epoch.couplingIteration;
            if (mismatch == 2)
                ++origin.routeGeneration;
            if (mismatch == 3)
                origin.donorPose.translation[1] = 1e-14;
            if (mismatch == 4)
                time = std::nextafter(time, 1.);
            if (mismatch == 5)
                ++epoch.coupledStage;
        }
        auto packet = source.BuildBoundaryInputs();
        for (auto *values : {&packet.QuadratureValues(), &packet.FaceCenterValues()})
        {
            auto write = values->WriteOwned();
            const auto rows = write.Block("flow");
            for (I i = 0; i < I(values->Space().OwnedRows()); ++i)
                for (int j = 0; j < 5; ++j)
                    rows(i, j) = j == 0 ? 1. : j == 4 ? 3.
                                                      : 0.;
        }
        source.PublishBoundaryInputs(packet, time, epoch, {origin});
        return packet;
    };
    auto packet = make(0);
    if (mpi.size > 1)
    {
        const auto before = transfer.Records().size();
        for (int mismatch = 1; mismatch <= 5; ++mismatch)
        {
            CAPTURE(mismatch);
            const auto other = make(mismatch);
            CHECK_THROWS(target.TransferBoundaryPackets(source, {packet, other}, transfer, {}));
        }
        const std::vector<C::BoundaryInputs> packets{packet, make(0)};
        C::Detail::BoundaryPacketRoles roles{0, 1, 0, 1, 0};
        if (!mpi.rank)
            std::swap(roles[0], roles[1]);
        const auto info = C::Detail::DescribeBoundaryPackets(mpi, packets, std::cref(roles));
        CHECK_THROWS(DNDS::MPI::AgreeGroupDescriptions(mpi, {info}));
        CHECK(transfer.Records().size() == before);
    }
    C::BoundaryMigrationCache cache;
    const auto migrate = [&]()
    { return target.TransferBoundaryInputs(source, packet, transfer, cache); };
    const auto moved = migrate();
    CHECK(migrate().SamePublication(moved));
    CHECK(moved.Epoch().couplingIteration == generation);
    REQUIRE(moved.InterfaceSources().size() == 1);
    CHECK(moved.InterfaceSources()[0].routeGeneration == generation);
    if (packet.FaceCenterValues().Space().OwnedRows())
    {
        auto write = packet.FaceCenterValues().WriteOwned();
        write.Block("flow")(0, 0) = 1.25;
    }
    CHECK_THROWS(migrate());
    packet = make(0);
    const auto fresh = migrate();
    if (!mpi.rank)
        cache.clear();
    const auto rebuilt = migrate();
    CHECK_FALSE(rebuilt.SamePublication(fresh));
    CHECK_NOTHROW(target.ValidateBoundaryInputs(rebuilt, .25));
}

TEST_CASE("Boundary packet migration combines reversed groups and retries a rejected child rule")
{
    using Group = C::Detail::BoundaryPacketGroup;
    const std::vector<int> peers = mpi.size > 1 ? std::vector<int>{0, 1} : std::vector<int>{0};
    const std::vector<int> reverse(peers.rbegin(), peers.rend());
    C::DomainPlacement placement(mpi.comm, {{"first", peers}, {"reverse", reverse}, {"solo", {0}}});
    const auto control = placement.ControlContext();
    constexpr uint64_t generation = (uint64_t(1) << 60) + 7;
    C::DomainSettings settings;
    settings.mesh.dimension = 3;
    settings.boundaries["7"].kind = "interface";
    settings.numerics.reconstruction = "constant";
    const auto equation = C::EquationSystem::Resolve(settings.equation);
    std::array<std::optional<C::FiniteVolume>, 3> sources, targets;
    std::array<std::unique_ptr<C::PreparedGeometryRedistribution>, 3> changes;
    std::array<std::vector<C::BoundaryInputs>, 3> packets;
    std::array<size_t, 3> records{};
    std::vector<std::optional<Group>> groups(3);
    const auto density = [](I slot, int packet, const C::BoundaryPoint &point)
    {
        return 1. + 8 * slot + 2 * packet + (point.quadrature < 0 ? 1. : 0.) +
               .5 * point.point[0] + .25 * point.point[1] + .125 * point.point[2];
    };
    const auto select = [&](I slot, const C::FiniteVolume &target)
    {
        groups[slot].emplace(Group{target, *sources[slot], packets[slot], changes[slot]->Transfer(), {}, nullptr, {}});
    };
    for (auto slot : placement.LocalDomains())
    {
        const DNDS::MPIInfo domain(placement.Context(slot)->Communicator());
        const auto &source = sources[slot].emplace(CFVTest::CartesianHexes(domain, 2), settings, equation);
        DNDS::Geom::ReorderInput request;
        // The reverse group leaves one member without destination rows.
        const int owner = slot == 1 ? 0 : (domain.rank + 1) % domain.size;
        request.explicitMaps.push_back({DNDS::Geom::EntityKind::Cell,
                                        std::vector<DNDS::MPI_int>(size_t(source.Metrics().NumCell()), owner)});
        changes[slot] = C::PreparedGeometryRedistribution::Prepare(source.PreparedGeometry(), request, 1, source.Metrics().Communication());
        auto &transfer = changes[slot]->Transfer();
        targets[slot].emplace(source.Redistribute(transfer, DNDS::CFV::DerivedDataPolicy::Migrate, R::ExecutionContext::Host()));
        records[slot] = transfer.Records().size();
        for (int id = 0; id <= int(slot == 1); ++id)
        {
            auto &packet = packets[slot].emplace_back(source.BuildBoundaryInputs());
            const auto fill = [&](auto &section, const auto &points)
            {
                auto write = section.WriteOwned();
                const auto rows = write.Block("flow");
                for (I i = 0; i < I(points.size()); ++i)
                    for (int j = 0; j < 5; ++j)
                        rows(i, j) = j == 0 ? density(slot, id, points[i]) : j == 4 ? 3.
                                                                                    : 0.;
            };
            fill(packet.QuadratureValues(), source.BoundaryPoints());
            fill(packet.FaceCenterValues(), source.BoundaryFaces());
            source.PublishBoundaryInputs(packet, .25, {3, 7, 2, generation + id, 1});
        }
        select(slot, *targets[slot]);
    }
    C::Detail::BoundaryPacketRoles roles{0, 1, 0, 1, 0};
    if (groups[1])
        groups[1]->roles.Emplace(roles);
    if (mpi.size > 1)
    {
        if (mpi.rank == 0)
            roles[2] = 1;
        CHECK_THROWS(Group::Transfer(control, groups));
        roles[2] = 0;
    }
    std::optional<C::FiniteVolume> incompatible;
    if (targets[1])
    {
        auto physical = settings;
        physical.boundaries["7"].kind = "extrapolate";
        incompatible.emplace(targets[1]->PreparedGeometry(), physical, equation);
        select(1, *incompatible);
    }
    // Validation of a changed receiver rule remains collective even when
    // optional hot-loop checks have been disabled.
    const auto unchecked = control->WithPreflight(false);
    CHECK_THROWS(Group::Transfer(unchecked, groups));
    for (auto slot : placement.LocalDomains())
    {
        CHECK(groups[slot]->moved.empty());
        CHECK(changes[slot]->Transfer().Records().size() == records[slot]);
    }
    if (targets[1])
    {
        select(1, *targets[1]);
        groups[1]->roles.Emplace(roles);
    }
    Group::Transfer(control, groups);
    for (auto slot : placement.LocalDomains())
    {
        const auto &target = *targets[slot];
        const auto &moved = groups[slot]->moved;
        REQUIRE(moved.size() == packets[slot].size());
        CHECK(changes[slot]->Transfer().Records().size() == records[slot] + moved.size());
        for (int id = 0; id < int(moved.size()); ++id)
        {
            const auto &packet = moved[id];
            CHECK(packet.Epoch().couplingIteration == generation + id);
            CHECK_NOTHROW(target.ValidateBoundaryInputs(packet, .25));
            const auto check = [&](const auto &section, const auto &points)
            {
                const auto read = section.ReadOwned();
                const auto rows = read.Block("flow");
                for (I i = 0; i < I(points.size()); ++i)
                    CHECK(rows(i, 0) == doctest::Approx(density(slot, id, points[i])).epsilon(1e-13));
            };
            check(packet.QuadratureValues(), target.BoundaryPoints());
            check(packet.FaceCenterValues(), target.BoundaryFaces());
        }
    }
}

TEST_CASE("Published interface packets reproduce analytic P3 boundaries through auxiliary RHS and frozen Jacobian operators")
{
    const auto mesh = CFVTest::CartesianHexes(mpi, 3);
    C::DomainSettings settings;
    settings.mesh.dimension = 3;
    settings.motion.angularVelocity = {.1, -.2, .3};
    settings.motion.center = {.3, .4, .5};
    settings.initialPrimitive = {1, .2, -.1, .05, 1.1};
    settings.initialProfile.kind = "isentropicVortex";
    settings.initialProfile.strength = 1.2;
    settings.initialProfile.center = {.4, .5, 0};
    settings.boundaries["7"].kind = "analytic";
    settings.boundaries["7"].primitive = settings.initialPrimitive;
    settings.boundaries["7"].profile = settings.initialProfile;
    settings.numerics.reconstruction = "variational";
    settings.numerics.cfv.maxOrder = 3;
    settings.numerics.reconstructionIterations = 2;
    settings.numerics.vrBoundaryValue = "physicalMirrored";
    const auto equation = C::EquationSystem::Resolve(settings.equation);
    C::FiniteVolume reference(mesh, settings, equation);
    settings.boundaries["7"].kind = "interface";
    C::FiniteVolume coupled(mesh, settings, equation);
    auto a = reference.Metrics().BuildField(5), b = coupled.Metrics().BuildField(5);
    auto ra = reference.Metrics().BuildField(5), rb = coupled.Metrics().BuildField(5);
    auto equationA = C::EquationDofs::Coupled(equation.Schema(), a);
    auto equationB = C::EquationDofs::Coupled(equation.Schema(), b);
    auto equationRA = C::EquationDofs::Coupled(equation.Schema(), ra);
    auto equationRB = C::EquationDofs::Coupled(equation.Schema(), rb);
    reference.Initialize(equationA, settings.initialProfile, settings.initialPrimitive);
    coupled.Initialize(equationB, settings.initialProfile, settings.initialPrimitive);
    auto reconstructionA = reference.BuildReconstructionState(equationA);
    auto reconstructionB = coupled.BuildReconstructionState(equationB);
    auto workA = reference.BuildWorkspace(equationA);
    auto workB = coupled.BuildWorkspace(equationB);
    auto incoming = coupled.BuildBoundaryInputs();
    constexpr double time = .3;
    CHECK_THROWS(coupled.ValidateBoundaryInputs(incoming, time));
    if (!coupled.BoundaryPoints().empty())
        CHECK_THROWS(coupled.PublishBoundaryInputs(incoming, time));
    const auto frame = coupled.Motion().At(time);
    {
        auto write = incoming.QuadratureValues().WriteOwned();
        const auto fill = [&](const auto &points, const auto &values)
        {
            for (I iPoint = 0; iPoint < I(points.size()); ++iPoint)
            {
                const auto state = frame.LocalState(C::ProfileValue(settings.initialProfile, settings.initialPrimitive, equation.Gas(), frame.WorldPoint(points[iPoint].point), time));
                for (int j = 0; j < 5; ++j)
                    values(iPoint, j) = state[j];
            }
        };
        fill(coupled.BoundaryPoints(), write.Block("flow"));
        // Quadrature values alone cannot publish a packet for centered
        // Jacobians: the donor must explicitly sample the face centers too.
    }
    if (!coupled.BoundaryFaces().empty())
        CHECK_THROWS(coupled.PublishBoundaryInputs(incoming, time));
    {
        auto write = incoming.FaceCenterValues().WriteOwned();
        const auto values = write.Block("flow");
        const auto &points = coupled.BoundaryFaces();
        for (I iFace = 0; iFace < I(points.size()); ++iFace)
        {
            CHECK(points[iFace].quadrature == -1);
            const auto state = frame.LocalState(C::ProfileValue(settings.initialProfile, settings.initialPrimitive, equation.Gas(), frame.WorldPoint(points[iFace].point), time));
            for (int j = 0; j < 5; ++j)
                values(iFace, j) = state[j];
        }
    }
    auto routeOwner = std::make_shared<int>(7);
    C::BoundaryInterfaceSource source;
    source.donorDomain = 3;
    source.receiverDomain = 4;
    source.routeGeneration = 9;
    source.donorPose.translation[0] = .1;
    source.receiverPose.translation[1] = -.2;
    source.routeOwner = routeOwner;
    source.localDonor = std::make_shared<const C::InterfaceDonorPublication>(
        reference.PublishInterfaceDonor(equationA, *reconstructionA, *workA, false));
    const std::weak_ptr<const C::InterfaceDonorPublication> retainedDonor = source.localDonor;
    const auto sampledMeanVersions = source.localDonor->MeanVersions();
    coupled.PublishBoundaryInputs(incoming, time, {0, 1, 2, 0},
                                  {source});
    source.localDonor.reset();
    CHECK_FALSE(retainedDonor.expired());
    REQUIRE(incoming.InterfaceSources().size() == 1);
    CHECK(incoming.InterfaceSources()[0].routeGeneration == 9);
    CHECK(incoming.InterfaceSources()[0].routeOwner == routeOwner);
    coupled.SetBoundaryInputs(*workB, incoming);
    R::EagerEngine engine(2);
    const auto stream = engine.CreateCPUStream();
    reference.Evaluate(equationA, equationRA, *reconstructionA, *workA, engine, stream, time);
    coupled.Evaluate(equationB, equationRB, *reconstructionB, *workB, engine, stream, time);
    const auto compare = [](const auto &left, const auto &right)
    {
        const auto ar = left.Owned().Read(), br = right.Owned().Read();
        const auto u = ar.template View<R::UniformTableRows>(), v = br.template View<R::UniformTableRows>();
        for (I iCell = 0; iCell < u.RowCount(); ++iCell)
            for (I j = 0; j < u.Width(); ++j)
                // The analytic and packet-fed paths evaluate their inputs
                // independently. Compare their FV results to roundoff.
                CHECK(u(iCell, j) == doctest::Approx(v(iCell, j)).epsilon(2e-13).scale(1));
    };
    compare(ra, rb);
    compare(reference.FluxReconstruction(*reconstructionA, *workA).CoupledField(),
            coupled.FluxReconstruction(*reconstructionB, *workB).CoupledField());
    C::AuxiliaryRequest request;
    request.faceSpectralRadius = true;
    auto auxA = reference.BuildAuxiliaryValues(request), auxB = coupled.BuildAuxiliaryValues(request);
    reference.PrepareAuxValues(equationA, auxA, time);
    C::AuxiliaryInputs auxiliaryInputs;
    auxiliaryInputs.boundary.Emplace(incoming);
    coupled.PrepareAuxValues(equationB, auxB, time, std::nullopt,
                             auxiliaryInputs);
    // The split must reproduce the full auxiliary publication exactly, while
    // its independent phase has neither a packet nor permission to read ghosts.
    const C::AuxiliaryRequest all{true, true, true, true, true, true, true};
    auto readyAux = coupled.BuildAuxiliaryValues(all);
    auto deferredAux = coupled.BuildAuxiliaryValues(all);
    coupled.PrepareAuxValues(equationB, readyAux, time, {}, auxiliaryInputs);
    C::AuxiliaryInputs deferredInputs;
    deferredInputs.deferBoundary = true;
    auto preparation = coupled.BeginAuxValues(equationB, deferredAux, time, {}, deferredInputs);
    CHECK_THROWS(preparation.Apply(DNDS::CFV::ReconstructionRegion::Core));
    {
        auto blockedGhost = b.Ghost().Write();
        preparation.ApplyInterfaceIndependent();
        blockedGhost.CancelUnmodified();
    }
    preparation.BindBoundary(incoming);
    preparation.Apply();
    preparation.Finish(deferredAux);
    CHECK_NOTHROW(coupled.ValidateAuxValues(equationB, deferredAux, time));
    const auto arrays = [](const C::AuxiliaryValues &values)
    {
        return std::array<const R::Array<double> *, 7>{
            &*values.meanThermodynamics, &*values.faceSpectralRadius,
            &*values.faceWaveJump, &*values.facePressureMinimum,
            &values.cellSpectralSum->Owned(), &values.cellWaveJump->Owned(),
            &values.cellPressureMinimum->Owned()};
    };
    const auto expectedArrays = arrays(readyAux), actualArrays = arrays(deferredAux);
    for (int k = 0; k < 7; ++k)
    {
        const auto expectedRead = expectedArrays[k]->Read(), actualRead = actualArrays[k]->Read();
        const auto expected = expectedRead.View<R::UniformTableRows>(), actual = actualRead.View<R::UniformTableRows>();
        for (I iRow = 0; iRow < expected.RowCount(); ++iRow)
            for (I j = 0; j < expected.RowSize(iRow); ++j)
                CHECK(actual(iRow, j) == expected(iRow, j));
    }
    R::Array<double> tau(R::RowLayout::Dense(reference.Metrics().NumCell(), 1));
    {
        auto write = tau.Write();
        for (I iCell = 0; iCell < tau.RowCount(); ++iCell)
            write.View()(iCell, 0) = 10;
    }
    auto ja = reference.BuildLinearProblem(equationA, C::DiagonalStorage::Block),
         jb = coupled.BuildLinearProblem(equationB, C::DiagonalStorage::Block);
    const C::JacobianPreparation controls{3, .7, true};
    reference.PrepareJacobian(equationA, auxA, tau, *ja, controls, time, {},
                              C::FiniteVolume::JacobianContext{*reconstructionA, *workA});
    coupled.PrepareJacobian(equationB, auxB, tau, *jb, controls, time, {},
                            C::FiniteVolume::JacobianContext{*reconstructionB, *workB});
    // Full physical field a/b is an independent nonconstant action input.
    ja->Apply(a, ra);
    jb->Apply(b, rb);
    compare(ra, rb);
    settings.numerics.cfv.maxOrder = 1;
    C::FiniteVolume coarse(mesh, settings, equation);
    const auto alias = coarse.AliasBoundaryInputs(incoming);
    CHECK(alias.QuadratureValues().CoupledField().Owned().SharedStorage() ==
          incoming.QuadratureValues().CoupledField().Owned().SharedStorage());
    CHECK(alias.FaceCenterValues().CoupledField().Owned().SharedStorage() ==
          incoming.FaceCenterValues().CoupledField().Owned().SharedStorage());
    CHECK_NOTHROW(coarse.ValidateBoundaryInputs(alias, time));
    CHECK(alias.Epoch().stage == 2);
    REQUIRE(alias.InterfaceSources().size() == 1);
    CHECK(alias.InterfaceSources()[0].routeOwner == routeOwner);
    CHECK(alias.SamePublication(incoming));
    CHECK(coupled.AuxiliaryBoundaryCurrent(auxB, *workB));
    const auto frozen = coupled.FreezeBoundaryInputs(incoming);
    CHECK_FALSE(frozen.SamePublication(incoming));
    coupled.SetBoundaryInputs(*workB, frozen);
    // Same means and physical time do not make an auxiliary cache current
    // after a new interface publication (DITR's cached-rate correction path).
    CHECK_FALSE(coupled.AuxiliaryBoundaryCurrent(auxB, *workB));
    coupled.SetBoundaryInputs(*workB, incoming);
    CHECK(coupled.AuxiliaryBoundaryCurrent(auxB, *workB));
    CHECK(frozen.InterfaceSources()[0].localDonor == retainedDonor.lock());
    CHECK(frozen.QuadratureValues().CoupledField().Owned().SharedStorage() !=
          incoming.QuadratureValues().CoupledField().Owned().SharedStorage());
    CHECK(frozen.FaceCenterValues().CoupledField().Owned().SharedStorage() !=
          incoming.FaceCenterValues().CoupledField().Owned().SharedStorage());
    CHECK_NOTHROW(coupled.ValidateBoundaryInputs(frozen, time));
    // A frozen packet describes the sampled past state. Subsequent donor
    // writes invalidate re-sampling from that publication, not this packet.
    {
        auto write = equationA.WriteOwned();
    }
    CHECK(frozen.InterfaceSources()[0].localDonor->MeanVersions() == sampledMeanVersions);
    CHECK_THROWS(frozen.InterfaceSources()[0].localDonor->Validate());
    CHECK_NOTHROW(coupled.ValidateBoundaryInputs(frozen, time));
    {
        auto write = incoming.FaceCenterValues().WriteOwned(); // Either table's debug write invalidates publication.
    }
    CHECK_THROWS(coupled.ValidateAuxValues(equationB, auxB, time));
    CHECK_NOTHROW(coupled.ValidateBoundaryInputs(frozen, time));
}

TEST_CASE("Physical and interface gradient targets evaluate nonconstant fields at actual face centers")
{
    // Use real three-dimensional P5 face quadrature: on faces tangent to y,
    // y^2 differs at the center and every noncentral quadrature point. A copy
    // of the first quadrature trace or a quadrature average cannot pass.
    const auto mesh = CFVTest::CartesianHexes(mpi, 2);
    CauchyTest::CompactManagedStencilFixture geometry(mesh);
    DNDS::CFV::ReconstructionSettings settings;
    settings.maxOrder = 2;
    settings.cacheDiffBase = true;
    const auto reconstruction = DNDS::CFV::VariationalReconstructionPlan::ConstructRecCoeff(geometry.metrics, settings);
    const auto basisRead = reconstruction.AcquireBasisRead();
    const auto &basis = basisRead.EvaluationView();
    const auto polynomial = DNDS::CFV::Math::TaylorBasis(3, 2).KernelParameters();
    I quadratic = -1;
    for (int mode = 0; mode < reconstruction.NRecDOF(); ++mode)
        if (polynomial.orders[mode + 1] == std::array<int, 3>{0, 2, 0})
            quadratic = mode;
    REQUIRE(quadratic >= 0);
    const C::EquationSystem equation = C::EquationSystem::Resolve(C::EquationSettings{});
    const auto flow = equation.Gas().Conservative({1, 0, 0, 0, 1});
    const I cells = geometry.metrics.NumCell(), faces = geometry.boundaryFaces.RowCount();
    const int modes = reconstruction.NRecDOF();
    R::Array<double> means(R::RowLayout::Dense(cells, 5)), coefficients(R::RowLayout::Dense(cells, 5 * modes)),
        centers(R::RowLayout::Dense(faces, 5)), incoming(R::RowLayout::Dense(faces, 5));
    const auto stencilRead = geometry.stencil.Read();
    const auto stencil = stencilRead.View();
    const auto rangesRead = geometry.boundaryFaces.Read();
    const auto ranges = rangesRead.View<R::FixedRows<1, 1>>();
    {
        auto mean = means.Write(), coefficient = coefficients.Write(), packet = incoming.Write();
        for (I iCell = 0; iCell < cells; ++iCell)
        {
            for (int j = 0; j < 5; ++j)
                mean.View()(iCell, j) = flow[j];
            for (int j = 0; j < 5 * modes; ++j)
                coefficient.View()(iCell, j) = j == quadratic ? .2 : 0;
        }
        for (I iFace = 0; iFace < faces; ++iFace)
        {
            const auto location = stencil.metric.GetFaceCent(ranges(iFace, 0).face);
            const auto value = equation.Gas().Conservative({2 + .2 * location[0] + .3 * location[1] * location[1], 0, 0, 0, 1});
            for (int j = 0; j < 5; ++j)
                packet.View()(iFace, j) = value[j];
        }
    }
    const auto mean = means.Read(), coefficient = coefficients.Read(), packet = incoming.Read();
    const C::EquationBlockReadView meanBlock{{mean.View<R::UniformTableRows>(), 0, 5}, {{}, 0, 5}};
    const C::EquationBlockReadView coefficientBlock{{coefficient.View<R::UniformTableRows>(), 0, 5 * modes}, {{}, 0, 5 * modes}};
    const I logicalFirst = 0;
    const C::BoundaryPointOperator boundary(equation);
    for (const auto kind : {C::BoundaryKind::Extrapolate, C::BoundaryKind::Interface})
    {
        auto evaluator = equation.MakePointEvaluator();
        C::BoundaryCondition condition;
        condition.kind = kind;
        auto output = centers.Write();
        const C::EquationBlockArrayView<double> target{output.View<R::UniformTableRows>(), 0, 5};
        C::CPU::BoundaryTraceRequest request;
        request.stencil = stencil;
        request.faces = ranges;
        request.means = {&meanBlock, 1};
        request.coefficients = {&coefficientBlock, 1};
        request.output = {&target, 1};
        request.logicalFirst = {&logicalFirst, 1};
        request.basis = basis;
        request.componentNumber = 5;
        request.modes = modes;
        request.polynomial = request.centers = true;
        request.incoming = packet.View<R::UniformTableRows>();
        REQUIRE(bool(C::CPU::FillBoundaryTraces(request, {&condition, 1}, boundary, evaluator)));
        I distinguished = 0;
        for (I iFace = 0; iFace < faces; ++iFace)
        {
            const I face = ranges(iFace, 0).face;
            const auto location = stencil.metric.GetFaceCent(face);
            const I cell = stencil.topology.FaceCells(face)[0];
            const auto prepared = DNDS::CFV::Math::TaylorPointEvaluation::FromPoint(
                std::array<double, 3>{location[0], location[1], location[2]},
                std::array<double, 3>{stencil.metric.cellCent(cell, 0), stencil.metric.cellCent(cell, 1), stencil.metric.cellCent(cell, 2)},
                stencil.metric.GetCellScale(cell));
            const double centered = flow[0] + .2 * (polynomial.Derivative(0, int(quadratic + 1), prepared) - basis.moments(cell, quadratic + 1));
            if (kind == C::BoundaryKind::Extrapolate)
            {
                CHECK(output.View()(iFace, 0) == doctest::Approx(centered).epsilon(1e-13));
                const I q = stencil.metric.FaceQuadratureBegin(face);
                const double firstQuadrature = flow[0] + .2 * basis.cached(2 * q, quadratic * basis.cachedDerivatives);
                distinguished += std::abs(firstQuadrature - centered) > 1e-6;
            }
            else
                for (int j = 0; j < 5; ++j)
                    CHECK(output.View()(iFace, j) == packet.View()(iFace, j));
        }
        if (kind == C::BoundaryKind::Extrapolate)
            CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(distinguished, mpi.comm) > 0);
    }
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    mpi.setWorld();
    int status;
    {
        doctest::Context context(argc, argv);
        status = context.run();
    }
    DNDS::MPI::Finalize();
    return status;
}
