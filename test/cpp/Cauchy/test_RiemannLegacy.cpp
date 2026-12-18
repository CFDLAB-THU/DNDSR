#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"
#include "Cauchy/Physics/EquationSystem.hpp"
#include "Cauchy/Config/SimulationConfig.hpp"
#include "Euler/Gas.hpp"
#include "Cauchy/Physics/PhysicalFlux.hpp"
#include "Cauchy/Physics/PerfectGasCompute.hpp"

namespace C = DNDS::Cauchy;
namespace F = C::Riemann;
namespace L = DNDS::Euler::Gas;

TEST_CASE("HLL and HLLE use face wave bounds and recover both supersonic limits")
{
    const auto equation = C::EquationSystem::Resolve(C::EquationSettings{});
    const auto &gas = equation.Gas();
    const C::Vector3 normal{1, 0, 0}, reversedNormal{-1, 0, 0}, grid{.3, .2, -.1};
    const auto unusedMean = equation.PrepareFluxState(gas.Conservative({5., 20., 0., 0., 3.}));
    for (const auto *name : {"HLL", "HLLE"})
        for (const double boost : {-7., 0., 7.})
        {
            CAPTURE(name);
            CAPTURE(boost);
            const double uL = .2 + boost, uR = .8 + boost;
            const auto left = equation.PrepareFluxState(gas.Conservative({1., uL, .4, -.3, 1.}));
            const auto right = equation.PrepareFluxState(gas.Conservative({.25, uR, -.1, .2, .6}));
            const double aL = std::sqrt(gas.gamma), aR = std::sqrt(gas.gamma * .6 / .25);
            auto sl = std::min(uL - aL, uR - aR) - grid[0];
            auto sr = std::max(uL + aL, uR + aR) - grid[0];
            const auto solver = F::RiemannFlux::Resolve(name);
            if (solver.Kind() == F::Solver::HLLE)
            {
                const Eigen::Vector3d vL(uL, .4, -.3), vR(uR, -.1, .2), roeVelocity = (vL + .5 * vR) / 1.5;
                const double hL = (left.flow.conservative[4] + 1.), hR = (right.flow.conservative[4] + .6) / .25;
                const double aRoe = std::sqrt((gas.gamma - 1) * ((hL + .5 * hR) / 1.5 - .5 * roeVelocity.squaredNorm()));
                sl = std::min(uL - aL, roeVelocity.x() - aRoe) - grid[0];
                sr = std::max(uR + aR, roeVelocity.x() + aRoe) - grid[0];
            }
            const auto prepared = equation.PrepareRiemann(solver, left, right, unusedMean, unusedMean, normal, grid);
            const auto input = prepared.Input(left, right, normal, grid);
            CHECK(input.leftMean == nullptr);
            CHECK(input.roe == nullptr);
            solver.Validate(input);
            const auto result = solver.Evaluate(input);
            const auto reverseData = equation.PrepareRiemann(solver, right, left, unusedMean, unusedMean, reversedNormal, grid);
            const auto reverse = solver.Evaluate(reverseData.Input(right, left, reversedNormal, grid));
            const auto equalData = equation.PrepareRiemann(solver, left, left, unusedMean, unusedMean, normal, grid);
            const auto equal = solver.Evaluate(equalData.Input(left, left, normal, grid));
            const auto fL = F::PhysicalFlux(left.flow, normal, grid), fR = F::PhysicalFlux(right.flow, normal, grid);
            F::FluxSettings controls;
            controls.dissipationScale = .35;
            const auto scaled = solver.Evaluate(input, controls);
            CHECK(result.acousticMinus == doctest::Approx(std::abs(sl)));
            CHECK(result.acousticPlus == doctest::Approx(std::abs(sr)));
            for (int j = 0; j < 5; ++j)
            {
                const double middle = (sr * fL[j] - sl * fR[j] +
                                       sl * sr * (right.flow.conservative[j] - left.flow.conservative[j])) /
                                      (sr - sl);
                const double expected = boost > 0 ? fL[j] : boost < 0 ? fR[j]
                                                                      : middle;
                const double central = .5 * (fL[j] + fR[j]);
                CHECK(result.flux[j] == doctest::Approx(expected).epsilon(4e-13).scale(1));
                CHECK(reverse.flux[j] == doctest::Approx(-expected).epsilon(4e-13).scale(1));
                CHECK(equal.flux[j] == doctest::Approx(fL[j]).epsilon(4e-13).scale(1));
                CHECK(scaled.flux[j] == doctest::Approx(central + .35 * (expected - central)).epsilon(4e-13).scale(1));
            }
        }
}

TEST_CASE("Scalar convection uses the caller's fixed dissipation independently of flow flux")
{
    // Two scalars share a frozen face speed. Acoustic changes/flow selection
    // cannot change this result; reversing the face reverses its flux.
    for (const auto &pair : {std::pair<double, double>{2, 5}, {0, 3}})
    {
        const double a = pair.first, b = pair.second, uL = .3, uR = -.2, lambda = .4;
        const double expected = .5 * (uL * a + uR * b - lambda * (b - a));
        CHECK(C::AdvectedScalarFlux(a, b, uL, uR, lambda) == doctest::Approx(expected));
        CHECK(C::AdvectedScalarFlux(b, a, -uR, -uL, lambda) == doctest::Approx(-expected));
        CHECK(C::AdvectedScalarFlux(a, b, .7, .7, .7) == doctest::Approx(.7 * a));
        CHECK(C::AdvectedScalarFlux(a, b, -.7, -.7, .7) == doctest::Approx(-.7 * b));
    }
}
TEST_CASE("Every Cauchy Riemann selection matches legacy perfect gas facial and mean state behavior")
{
    C::EquationSettings settings;
    const auto equation = C::EquationSystem::Resolve(settings);
    const auto &gas = equation.Gas();
    const std::pair<const char *, L::RiemannSolverType> solvers[]{
        {"Roe", L::Roe}, {"Roe_M1", L::Roe_M1}, {"Roe_M2", L::Roe_M2}, {"Roe_M3", L::Roe_M3}, {"Roe_M4", L::Roe_M4}, {"Roe_M5", L::Roe_M5}, {"Roe_M6", L::Roe_M6}, {"Roe_M7", L::Roe_M7}, {"Roe_M8", L::Roe_M8}, {"Roe_M9", L::Roe_M9}, {"HLLC", L::HLLC}, {"HLLEP", L::HLLEP}, {"HLLEP_V1", L::HLLEP_V1}, {"AUSMPWPlus", L::AUSMPWPlus}, {"AUSMPlusUp", L::AUSMPlusUp}, {"AUSMPlusUp2", L::AUSMPlusUp2}};
    for (const auto &[name, legacyKind] : solvers)
        for (int sample = 0; sample < 24; ++sample)
        {
            INFO("flux=" << name);
            CAPTURE(sample);
            const bool equal = sample % 6 == 0;
            const double speed = sample < 12 ? .03 * sample : sample % 2 ? 10
                                                                         : -10;
            const auto left = gas.Conservative({1 + .03 * sample, speed, .3, -.2, 1 + .07 * sample});
            const auto right = equal ? left : gas.Conservative({.4 + .02 * sample, -.3 * speed, .1, .4, .3 + .03 * sample});
            const auto meanL = sample % 3 == 0 ? left : gas.Conservative({1.4, .7 * speed, .1, -.1, 1.3});
            const auto meanR = equal ? meanL : sample % 3 == 0 ? right
                                                               : gas.Conservative({.8, -.2 * speed, .2, .3, .7});
            const C::Vector3 normal = sample % 2 ? C::Vector3{1. / 3, 2. / 3, -2. / 3} : C::Vector3{1, 0, 0};
            const C::Vector3 grid = sample % 4 == 0 ? C::Vector3{.1, -.2, .05} : C::Vector3{};
            const auto flux = F::RiemannFlux::Resolve(name);
            const auto faceL = equation.PrepareFluxState(left), faceR = equation.PrepareFluxState(right);
            const auto prepared = equation.PrepareRiemann(flux, faceL, faceR, meanL, meanR, normal, grid);
            const auto input = prepared.Input(faceL, faceR, normal, grid);
            F::FluxSettings controls{.35, 1.2, .85, .12, sample % 2 ? .15 : 1e300};
            flux.Validate(input, controls);
            const auto result = flux.Evaluate(input, controls);
            Eigen::Matrix<double, 5, 1> oldL, oldR, oldML, oldMR, reference;
            Eigen::Vector3d n, vg;
            for (int j = 0; j < 5; ++j)
            {
                oldL[j] = left[j];
                oldR[j] = right[j];
                oldML[j] = meanL[j];
                oldMR[j] = meanR[j];
            }
            for (int d = 0; d < 3; ++d)
            {
                n[d] = normal[d];
                vg[d] = grid[d];
            }
            double minus = 0, contact = 0, plus = 0;
            L::InviscidFlux_IdealGas_Dispatcher<3>(legacyKind, oldL, oldR, oldML, oldMR, vg, n, gas.gamma, gas.gamma, reference, controls.dLambda, controls.fixScale, controls.incrementScale, [] {}, minus, contact, plus, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, controls.referenceMach, controls.pressureStencilMin);
            for (int j = 0; j < 5; ++j)
                CHECK(result.flux[j] == doctest::Approx(reference[j]).epsilon(5e-12).scale(1));
            CHECK(result.acousticMinus == doctest::Approx(minus).epsilon(1e-13));
            CHECK(result.contact == doctest::Approx(contact).epsilon(1e-13));
            CHECK(result.acousticPlus == doctest::Approx(plus).epsilon(1e-13));
            const auto physicalLeft = F::PhysicalFlux(input.left.flow, normal, grid);
            const auto physicalRight = F::PhysicalFlux(input.right.flow, normal, grid);
            for (double alpha : {0., .37})
            {
                controls.dissipationScale = alpha;
                const auto scaled = flux.Evaluate(input, controls);
                for (int j = 0; j < 5; ++j)
                {
                    const double central = .5 * (physicalLeft[j] + physicalRight[j]);
                    CHECK(scaled.flux[j] == doctest::Approx(central + alpha * (result.flux[j] - central)).epsilon(1e-12).scale(1));
                }
                CHECK(scaled.contact == result.contact);
            }
        }
}
TEST_CASE("Every selected flux exposes explicit common-input requirements and missing data errors")
{
    const F::AcousticState state{{{1, 0, 0, 0, 3}, 1}, 2};
    for (const auto *name : {"Roe", "Roe_M1", "Roe_M2", "Roe_M3", "Roe_M4", "Roe_M5", "Roe_M6", "Roe_M7", "Roe_M8", "Roe_M9",
                             "HLLC", "HLLEP", "HLLEP_V1", "AUSMPWPlus", "AUSMPlusUp", "AUSMPlusUp2"})
    {
        const auto flux = F::RiemannFlux::Resolve(name);
        const F::FluxInput input{state, state, {1, 0, 0}};
        CHECK_THROWS(flux.Validate(input));
    }
    CHECK_NOTHROW(F::RiemannFlux::Resolve("rusanov").Validate({state, state, {1, 0, 0}}));
    CHECK_FALSE(F::RiemannFlux::Available("unknown"));
}

TEST_CASE("Rotated M9/M2 combines Euler fluxes along the selected axes")
{
    const auto equation = C::EquationSystem::Resolve(C::EquationSettings{});
    const auto &gas = equation.Gas();
    const auto left = equation.PrepareFluxState(gas.Conservative({1.2, .4, -.2, .3, 1.1}));
    const auto right = equation.PrepareFluxState(gas.Conservative({.8, -.3, .1, .5, .7}));
    const auto meanL = equation.PrepareFluxState(gas.Conservative({1.1, -.25, 0, 0, .9}));
    const auto meanR = equation.PrepareFluxState(gas.Conservative({.9, .5, 0, 0, .8}));
    const C::Vector3 normal{.6, .8, 0}, x{1, 0, 0}, reverse{-.6, -.8, 0}, grid{.1, -.2, 0};
    F::FluxSettings settings{.35, 1.2, .85, .12};
    const auto legacy = [&](L::RiemannSolverType solver, const C::Vector3 &direction)
    {
        Eigen::Matrix<double, 5, 1> flux;
        F::FluxResult result{};
        L::InviscidFlux_IdealGas_Dispatcher<3>(
            solver, Eigen::Map<const Eigen::Matrix<double, 5, 1>>(left.flow.conservative.data()),
            Eigen::Map<const Eigen::Matrix<double, 5, 1>>(right.flow.conservative.data()),
            Eigen::Map<const Eigen::Matrix<double, 5, 1>>(meanL.flow.conservative.data()),
            Eigen::Map<const Eigen::Matrix<double, 5, 1>>(meanR.flow.conservative.data()),
            Eigen::Map<const Eigen::Vector3d>(grid.data()), Eigen::Map<const Eigen::Vector3d>(direction.data()),
            gas.gamma, gas.gamma, flux, settings.dLambda, settings.fixScale, settings.incrementScale, [] {},
            result.acousticMinus, result.contact, result.acousticPlus);
        for (int j = 0; j < 5; ++j)
            result.flux[j] = flux[j];
        return result;
    };
    const auto secondary = legacy(L::Roe_M2, x);
    const auto primary = legacy(L::Roe_M9, {0, 1, 0});
    const auto unrotated = legacy(L::Roe_M9, normal);
    for (const auto mode : {F::RotationMode::VelocityJump, F::RotationMode::FaceNormal})
    {
        settings.rotation = {mode, F::Solver::Roe_M2};
        const auto rotated = C::EvaluatePerfectGasRiemann(gas, F::Solver::Roe_M9, left, right, meanL, meanR, normal, grid, x, settings);
        const auto reversed = C::EvaluatePerfectGasRiemann(gas, F::Solver::Roe_M9, right, left, meanR, meanL, reverse, grid,
                                                           C::Vector3{-1, 0, 0}, settings);
        const auto aligned = C::EvaluatePerfectGasRiemann(gas, F::Solver::Roe_M9, left, right, meanL, meanR, x, grid, x, settings);
        const auto fallback = C::EvaluatePerfectGasRiemann(gas, F::Solver::Roe_M9, left, right, meanL, meanL, normal, grid, x, settings);
        auto plainSettings = settings;
        plainSettings.rotation = {};
        const auto plain = C::EvaluatePerfectGasRiemann(gas, F::Solver::Roe_M9, left, right, meanL, meanL, normal, grid, x, plainSettings);
        CHECK(rotated.rotated);
        CHECK_FALSE(fallback.rotated);
        CHECK(fallback.flux == plain.flux);
        CHECK(std::abs(rotated.flux[0] - unrotated.flux[0]) > 1e-3);
        CHECK(rotated.contact == doctest::Approx(std::hypot(primary.contact, secondary.contact)).epsilon(1e-13));
        for (int j = 0; j < 5; ++j)
        {
            CHECK(rotated.flux[j] == doctest::Approx(.8 * primary.flux[j] + .6 * secondary.flux[j]).epsilon(1e-12));
            CHECK(reversed.flux[j] == doctest::Approx(-rotated.flux[j]).epsilon(1e-12));
            CHECK(aligned.flux[j] == doctest::Approx(secondary.flux[j]).epsilon(1e-12));
        }
    }
}
TEST_CASE("Velocity-jump rotation blends the secondary axis on a logarithmic interval")
{
    const C::Vector3 normal{.6, .8, 0}, faceNormal{1, 0, 0};
    constexpr auto primary = F::Solver::Roe_M9, secondary = F::Solver::Roe_M2;
    const F::Rotation rotation{F::RotationMode::VelocityJump, secondary};

    for (const auto &[relativeJump, weight] : {std::pair<double, double>{0., 0.},
                                               {5e-8, 0.},
                                               {2e-7, 0.},
                                               {5e-4, 0.},
                                               {std::sqrt(1e-5), .5},
                                               {2e-2, 1.}})
    {
        CAPTURE(relativeJump);
        const double jump = relativeJump / std::sqrt(1 - relativeJump * relativeJump);
        const C::FlowState left{1, .3 * jump, .5, .4 * jump, 3};
        const C::FlowState right{1, -.3 * jump, .5, -.4 * jump, 3};
        const double expectedX = 1 - weight + .6 * weight, expectedZ = .8 * weight;
        const double norm = std::hypot(expectedX, expectedZ);
        int secondaryCalls = 0;
        const auto result = F::Math::EvaluateDirections(
            primary, rotation, left, right, normal, faceNormal,
            [&](F::Solver solver, const C::Vector3 &direction)
            {
                if (solver == secondary)
                {
                    ++secondaryCalls;
                    CHECK(direction[0] == doctest::Approx(expectedX / norm));
                    CHECK(direction[1] == 0);
                    CHECK(direction[2] == doctest::Approx(expectedZ / norm));
                }
                else if (relativeJump <= 1e-7)
                    CHECK(direction == normal);
                return F::FluxResult{};
            });
        CHECK(result.rotated == (relativeJump > 1e-7));
        CHECK(secondaryCalls == (relativeJump > 1e-7 ? 1 : 0));
    }
}

TEST_CASE("All Euler fluxes satisfy stationary face consistency and reversal independently of legacy")
{
    C::EquationSettings settings;
    const auto equation = C::EquationSystem::Resolve(settings);
    const auto &gas = equation.Gas();
    const auto left = equation.PrepareFluxState(gas.Conservative({1.2, .4, -.2, .3, 1.1}));
    const auto right = equation.PrepareFluxState(gas.Conservative({.8, -.3, .1, .5, .7}));
    const C::Vector3 normal{1. / 3, 2. / 3, -2. / 3}, reverse{-1. / 3, -2. / 3, 2. / 3};
    for (const auto *name : {"rusanov", "Roe", "Roe_M1", "Roe_M2", "Roe_M3", "Roe_M4", "Roe_M5", "Roe_M6", "Roe_M7", "Roe_M8", "Roe_M9",
                             "HLLC", "HLLEP", "HLLEP_V1", "AUSMPWPlus", "AUSMPlusUp", "AUSMPlusUp2"})
    {
        CAPTURE(name);
        const auto solver = F::RiemannFlux::Resolve(name);
        const auto forwardData = equation.PrepareRiemann(solver, left, right, left.flow.conservative, right.flow.conservative, normal);
        const auto reverseData = equation.PrepareRiemann(solver, right, left, right.flow.conservative, left.flow.conservative, reverse);
        const auto equalData = equation.PrepareRiemann(solver, left, left, left.flow.conservative, left.flow.conservative, normal);
        const auto forward = solver.Evaluate(forwardData.Input(left, right, normal)).flux;
        const auto backward = solver.Evaluate(reverseData.Input(right, left, reverse)).flux;
        const auto equal = solver.Evaluate(equalData.Input(left, left, normal)).flux;
        const auto physical = F::PhysicalFlux(left.flow, normal);
        for (int j = 0; j < 5; ++j)
        {
            CHECK(forward[j] == doctest::Approx(-backward[j]).epsilon(2e-12).scale(1));
            CHECK(equal[j] == doctest::Approx(physical[j]).epsilon(2e-12).scale(1));
        }
    }
}
