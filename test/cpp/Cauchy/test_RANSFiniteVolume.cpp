#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "FittedWallFixture.hpp"
#include "Cauchy/Boundary/BoundaryPointOperator.hpp"
#include "Cauchy/Boundary/WallRaySearch.hpp"
#include "Cauchy/Boundary/RANSWallFunction.hpp"
#include "Cauchy/Discretization/RANSWallProjection.hpp"
#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Cauchy/Discretization/FiniteVolumePreparation.hpp"
#include "Cauchy/Discretization/SpatialPreparation.hpp"
#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/Discretization/CPU/FiniteVolumePointKernels.hpp"
#include "Cauchy/Discretization/PressureFluxBlend.hpp"
#include "Physics/RANS/PointKernels.hpp"
#include "Cauchy/Discretization/WallDistanceSamples.hpp"
#include "Cauchy/State/RANSState.hpp"
#include "Cauchy/Physics/PhysicsResources.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"
#include "Cauchy/Implicit/LinearProblem.hpp"
#include "Cauchy/Implicit/NonlinearSolver.hpp"
#include "Cauchy/Core/Simulation.hpp"
#include "CFV/Plans/PolynomialSamplingPlan.hpp"
#include "../CFV/ReconstructionFixture.hpp"
#include "CartesianFixture.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include <limits>
#include <map>

namespace C = DNDS::Cauchy;
namespace R = DNDS::Runtime;
namespace A = DNDS::Algebra;
using I = DNDS::index;
static DNDS::MPIInfo mpi;

TEST_CASE("First-cell Allmaras-Knopp projection constrains only SST omega")
{
    struct Table
    {
        double values[1][4]{};
        double &operator()(I row, I column) { return values[row][column]; }
        double operator()(I row, I column) const { return values[row][column]; }
    } flow, rans;
    flow(0, 0) = 1;
    flow(0, 1) = 1;
    flow(0, 2) = .2;
    flow(0, 3) = 0;
    rans(0, 0) = .03;
    rans(0, 1) = .4;
    C::FiniteVolumeDetail::RANSWallProjectionParameters parameters{};
    parameters.acm = true;
    parameters.sst = true;
    parameters.acmKinematicViscosity = .001;
    C::FiniteVolumeDetail::RANSWallProjectionRow wall{};
    wall.cell = 0;
    wall.distance = .01;
    wall.law = C::WallFunctionKind::AllmarasKnopp;
    wall.normal = {0, 1, 0};
    C::FiniteVolumeDetail::ProjectRANSWallTarget(wall, parameters, flow, rans);
    const auto expected = C::EvaluateRANSWallFunction(C::WallFunctionKind::AllmarasKnopp, true,
                                                      std::hypot(1., .2), .01, 1, .001, .001, 1, 1, 1, 1, false);
    REQUIRE(expected.valid);
    CHECK(rans(0, 0) == doctest::Approx(.03));
    CHECK(rans(0, 1) == doctest::Approx(expected.omega));
    parameters.columns = 1;
    rans(0, 1) = .4;
    C::FiniteVolumeDetail::ProjectRANSWallTarget(wall, parameters, flow, rans);
    CHECK(rans(0, 1) == .4);
    parameters.legacyOmega = true;
    wall.law = C::WallFunctionKind::Resolved;
    C::FiniteVolumeDetail::ProjectRANSWallTarget(wall, parameters, flow, rans);
    CHECK(rans(0, 1) == .4);
    parameters.columns = 2;
    C::FiniteVolumeDetail::ProjectRANSWallTarget(wall, parameters, flow, rans);
    CHECK(rans(0, 1) == doctest::Approx(800));
    CHECK(flow(0, 0) == doctest::Approx(1));
    CHECK(flow(0, 1) == doctest::Approx(1));
}

TEST_CASE("Matrix-free gradient WBAP keeps dense tables only for modal consumers")
{
    const auto mesh = CFVTest::CartesianHexes(mpi, 4);
    mesh->BuildNodeWallDist([](auto zone)
                            { return zone == 7; });
    for (const int components : {5, 6, 7})
        for (const bool modal : {false, true})
        {
            if (modal && components == 5)
                continue; // The mixed-consumer fixture uses a RANS P1 overlay.
            CAPTURE(components);
            CAPTURE(modal);
            C::DomainSettings settings;
            settings.equation.transport = "NewtonianFourier";
            settings.equation.viscosity = .003;
            if (components > 5)
            {
                settings.equation.rans.model = components == 6 ? "SA" : "KOmegaSST";
                settings.equation.rans.viscosityReference = .01;
            }
            settings.boundaries["7"].kind = "extrapolate";
            settings.numerics.reconstruction = modal ? "variational" : "gradient";
            settings.numerics.cfv.maxOrder = 1;
            settings.numerics.limiter = modal ? "WBAP" : "none";
            settings.numerics.ransP1Overlay = modal;
            settings.numerics.p1Limiter = "WBAP_Barth";
            settings.numerics.positivity = true;
            settings.numerics.characteristicDiagnostics = true;
            settings.numerics.viscousGradient = "polynomial";
            const auto equation = C::EquationSystem::Resolve(settings.equation);
            std::optional<R::Array<DNDS::real>> reference;
            for (const auto mode : {C::GradientCharacteristics::Dense, C::GradientCharacteristics::MatrixFree, C::GradientCharacteristics::Auto})
            {
                settings.numerics.gradientCharacteristics = mode;
                const C::FiniteVolume plan(mesh, settings, equation);
                auto state = C::EquationDofs::Coupled(equation.Schema(), plan.Metrics().BuildField(components));
                {
                    auto write = state.CoupledField().Owned().Write();
                    for (I cell = 0; cell < write.View().RowCount(); ++cell)
                    {
                        const auto x = plan.Metrics().GetCellCent(cell);
                        const auto u = equation.Gas().Conservative({1 + .2 * x[0] * x[0], .3 + .1 * x[1], .2 * x[2], .07, 1 + .1 * x[0]});
                        for (int j = 0; j < 5; ++j)
                            write.View()(cell, j) = u[j];
                        for (int j = 5; j < components; ++j)
                            write.View()(cell, j) = u[0] * (.1 + .2 * x[j - 5] * x[j - 5]);
                    }
                }
                auto rec = plan.BuildReconstructionState(state);
                auto work = plan.BuildWorkspace(state);
                if (mode != C::GradientCharacteristics::Dense)
                {
                    REQUIRE(work->gradientFlowCompact);
                    CHECK(work->gradientFlowCompact->Layout().Width() == 20);
                    CHECK_FALSE(work->gradientFlowCharacteristic);
                    CHECK(bool(work->flowCharacteristic) == modal);
                }
                auto residual = C::EquationDofOperations::NewVector(state);
                R::EagerEngine engine(1, std::make_shared<R::AccessTrackingContext>());
                const auto stream = engine.CreateCPUStream();
                plan.Evaluate(state, residual, *rec, *work, engine, stream);
                engine.Synchronize();
                const auto values = work->directGradients.front().Owned().To(R::Device::Host());
                if (!reference)
                    reference = values;
                else
                {
                    const auto expected = reference->Read(), actual = values.Read();
                    for (I cell = 0; cell < actual.View().RowCount(); ++cell)
                        for (I j = 0; j < actual.View().Width(); ++j)
                            CHECK(actual.View()(cell, j) == doctest::Approx(expected.View()(cell, j)).epsilon(2e-10).scale(1));
                }
            }
        }
}
namespace
{
    C::DomainSettings Settings()
    {
        C::DomainSettings settings;
        settings.equation.transport = "NewtonianFourier";
        settings.equation.viscosity = .001;
        settings.numerics.reconstruction = "constant";
        settings.numerics.limiter = "none";
        settings.numerics.faceFallback = false;
        settings.numerics.characteristicLimiter = false;
        settings.numerics.viscousGradient = "polynomial";
        settings.boundaries["7"].kind = "extrapolate";
        return settings;
    }
    C::EquationSystem Equation(const C::DomainSettings &settings)
    {
        DNDS::Physics::RANS::ModelSettings model;
        model.model = "SA";
        model.viscosityReference = .01;
        return C::EquationSystem::Resolve(settings.equation).WithRANS(model);
    }
    void Fill(C::EquationDofs &state, const C::FiniteVolume &fv, bool nonconstant, double omega = .1)
    {
        auto write = state.WriteOwned();
        const auto flow = write.Block("flow"), sa = write.Block("rans");
        for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
        {
            const auto center = fv.Metrics().GetCellCent(iCell);
            const double rho = nonconstant ? 1 + .03 * std::sin(6.283185307179586 * center[0]) : 1;
            const auto value = fv.Equation().Gas().Conservative({rho, nonconstant ? .1 : 0., nonconstant ? .05 * std::cos(6.283185307179586 * center[1]) : 0., 0, 1});
            for (int j = 0; j < 5; ++j)
                flow(iCell, j) = value[j];
            sa(iCell, 0) = nonconstant ? .02 * (1 + .1 * std::cos(6.283185307179586 * center[0])) : .02;
            if (sa.ComponentNumber() == 2)
                sa(iCell, 1) = omega;
        }
    }
    C::EquationDofs State(const C::FiniteVolume &fv, bool split)
    {
        const I components = fv.Equation().RANS().ComponentNumber();
        A::DofBundle fields(fv.Metrics().Space());
        std::vector<C::EquationDofBinding> bindings;
        if (split)
        {
            fields.Add("flow", fv.Metrics().BuildField(R::RowLayout::ColMajor(0, 5, {16, 1})));
            fields.Add("rans", fv.Metrics().BuildField(R::RowLayout::TiledColMajor(0, components, 32)));
            bindings = {{"flow", "flow", 0}, {"rans", "rans", 0}};
        }
        else
        {
            fields.Add("coupled", fv.Metrics().BuildField(5 + components));
            bindings = {{"flow", "coupled", components}, {"rans", "coupled", 0}};
        }
        return {fv.Equation().Schema(), std::move(fields), std::move(bindings)};
    }
}

TEST_CASE("Flow dissipation and pressure flux blending leave RANS convection unchanged")
{
    using Blend = C::Riemann::PressureBlendFlux;
    auto target = Blend::LLF;
    SUBCASE("LLF") { target = Blend::LLF; }
    SUBCASE("HLL") { target = Blend::HLL; }
    SUBCASE("HLLE") { target = Blend::HLLE; }
    auto mesh = CFVTest::CartesianHexes(mpi, 4);
    mesh->BuildNodeWallDist([](auto)
                            { return false; });
    const auto evaluate = [&](bool control)
    {
        auto settings = Settings();
        settings.numerics.flux = "Roe_M9";
        settings.numerics.riemann.useStencil = false;
        if (control)
        {
            settings.numerics.riemann.dissipationMode = C::Riemann::DissipationMode::Constant;
            settings.numerics.riemann.dissipationCoefficient = .1;
            settings.numerics.riemann.pressureBlendFlux = target;
        }
        const auto equation = Equation(settings);
        C::FiniteVolume fv(mesh, settings, equation);
        auto state = State(fv, true);
        Fill(state, fv, true);
        {
            auto write = state.WriteOwned();
            const auto flow = write.Block("flow");
            for (I i = 0; i < fv.Metrics().NumCell(); ++i)
                if (fv.Metrics().GetCellCent(i)[0] < .5)
                    flow(i, 4) *= 3;
        }
        auto output = C::EquationDofOperations::NewVector(state);
        auto reconstruction = fv.BuildReconstructionState(state);
        auto work = fv.BuildWorkspace(state);
        R::EagerEngine engine;
        fv.Evaluate(state, output, *reconstruction, *work, engine, engine.CreateCPUStream());
        engine.Synchronize();
        return output;
    };
    const auto baseline = evaluate(false), controlled = evaluate(true);
    const auto before = baseline.ReadOwned(), after = controlled.ReadOwned();
    const auto ransBefore = before.Block("rans"), ransAfter = after.Block("rans");
    const auto flowBefore = before.Block("flow"), flowAfter = after.Block("flow");
    double flowChange = 0;
    for (I i = 0; i < baseline.PhysicalField(0).Owned().RowCount(); ++i)
    {
        CHECK(ransAfter(i, 0) == doctest::Approx(ransBefore(i, 0)).epsilon(1e-13).scale(1));
        flowChange = std::max(flowChange, std::abs(flowAfter(i, 4) - flowBefore(i, 4)));
    }
    MPI_Allreduce(MPI_IN_PLACE, &flowChange, 1, MPI_DOUBLE, MPI_MAX, mpi.comm);
    CHECK(flowChange > 1e-5);
}

TEST_CASE("Hybrid RANS dissipation prepares the cell shield and averages it symmetrically")
{
    namespace RANS = DNDS::Physics::RANS;
    auto mesh = CFVTest::CartesianHexes(mpi, 4);
    mesh->BuildNodeWallDist([](auto)
                            { return false; });
    for (const auto *model : {"SA", "KOmegaSST"})
    {
        CAPTURE(model);
        auto settings = Settings();
        settings.equation.rans.model = model;
        settings.equation.rans.desScale = .65;
        settings.numerics.riemann.dissipationMode = C::Riemann::DissipationMode::DES;
        settings.numerics.riemann.dissipationCoefficient = .2;
        CHECK_THROWS(settings.numerics.riemann.ValidateDissipation(true, model, DNDS::veryLargeReal));
        CHECK_THROWS(settings.numerics.riemann.ValidateDissipation(false, model, .65));
        const auto equation = C::EquationSystem::Resolve(settings.equation);
        C::FiniteVolume fv(mesh, settings, equation);
        auto state = State(fv, true);
        Fill(state, fv, true);
        auto output = C::EquationDofOperations::NewVector(state);
        auto rec = fv.BuildReconstructionState(state);
        auto work = fv.BuildWorkspace(state);
        auto auxiliary = fv.BuildAuxiliaryValues(fv.CompleteRHSAuxiliaryRequest());
        R::EagerEngine engine;
        fv.Evaluate(state, output, *rec, *work, auxiliary, engine, engine.CreateCPUStream());
        engine.Synchronize();
        REQUIRE(auxiliary.cellTurbulentViscosity);
        const auto prepared = auxiliary.cellTurbulentViscosity->Read();
        REQUIRE(prepared.View().Width() == 2);
        for (I i = 0; i < prepared.View().RowCount(); ++i)
            CHECK(prepared.View()(i, 1) < 1e-10);

        RANS::Point attached;
        attached.state << 1., .1, 0., 0., 3., .02, .1;
        attached.molecularViscosity = .001;
        attached.cellLength = .25;
        attached.wallDistance = .01;
        auto shield = RANS::TryDESShield(equation.RANS().KernelParameters(), attached);
        REQUIRE(bool(shield));
        CHECK(shield.value == 1);
    }
    R::Array<DNDS::real> values(R::RowLayout::Dense(2, 2));
    {
        auto write = values.Write();
        write.View()(0, 1) = 0;
        write.View()(1, 1) = 1;
    }
    const auto read = values.Read();
    const auto table = C::CellCenterViscosityView::From(read.View<R::TableRows>(), false);
    C::FiniteVolumeDetail::FluxKernelPolicy policy;
    policy.dissipationMode = C::Riemann::DissipationMode::DES;
    policy.dissipationCoefficient = .2;
    CHECK(policy.DissipationAtFace(table, 0, 1) == doctest::Approx(.6));
    CHECK(policy.DissipationAtFace(table, 1, 0) == doctest::Approx(.6));
    CHECK(policy.DissipationAtFace(table, 0, DNDS::UnInitIndex, 1) == doctest::Approx(.6));
    CHECK(policy.DissipationAtFace(table, 1, DNDS::UnInitIndex, 0) == doctest::Approx(.6));
    CHECK(policy.DissipationAtFace(table, 0, DNDS::UnInitIndex) == .2);
    CHECK(policy.DissipationAtFace(table, 1, DNDS::UnInitIndex) == 1.);
    C::Riemann::FluxSettings face;
    face.dissipationScale = policy.DissipationAtFace(table, 0, 1);
    const auto bounds = [](I cell, int column)
    { return cell == 1 && column == 1 ? 1.525 : 1.; };
    CHECK(C::FiniteVolumeDetail::ApplyFacePressureStencil(policy, false, bounds, 0, 1, face) == 0.);
    CHECK(face.dissipationScale == doctest::Approx(.8));
    CHECK(table.AtFace(0, 1) == -1.);
}

TEST_CASE("Full-width LVR applies the shared P1 target to SA across grouping and overlap")
{
    auto mesh = CauchyTest::PeriodicQuads(mpi, 8);
    mesh->BuildNodeWallDist([](auto)
                            { return false; });
    std::vector<double> reference;
    for (bool split : {false, true})
        for (bool overlap : {false, true})
        {
            auto settings = Settings();
            settings.boundaries.clear();
            settings.execution.overlap = overlap;
            settings.numerics.reconstruction = "variational";
            settings.numerics.cfv.maxOrder = 2;
            settings.numerics.limiter = "LVR";
            settings.numerics.p1Limiter = "WBAP";
            settings.numerics.flux = "AUSMPWPlus";
            settings.numerics.limitedVR.densityJump = {.001, .002};
            const auto equation = Equation(settings);
            C::FiniteVolume fv(mesh, settings, equation);
            CHECK_FALSE(fv.PolynomialReconstruction()->Capabilities().wbap);
            auto state = State(fv, split);
            Fill(state, fv, true);
            auto output = C::EquationDofOperations::NewVector(state);
            auto reconstruction = fv.BuildReconstructionState(state);
            auto work = fv.BuildWorkspace(state);
            auto auxiliary = fv.BuildAuxiliaryValues(fv.CompleteRHSAuxiliaryRequest());
            R::EagerEngine engine(2, std::make_shared<R::AccessTrackingContext>());
            fv.Evaluate(state, output, *reconstruction, *work, auxiliary, engine, engine.CreateCPUStream());
            REQUIRE(auxiliary.cellPressureMinimum);
            const auto penalty = fv.LimitedVRAlpha(*work)->Read();
            const auto coefficients = fv.ReconstructionGuess(*reconstruction).ReadOwned();
            const auto sa = coefficients.Block("rans");
            std::vector<double> current;
            int nonzero = 0;
            for (I cell = 0; cell < fv.Metrics().NumCell(); ++cell)
            {
                const auto alpha = penalty.View()(cell, 0);
                current.push_back(alpha);
                for (I mode = 0; mode < sa.ComponentNumber(); ++mode)
                {
                    current.push_back(sa(cell, mode));
                    nonzero |= alpha > .99 && mode < 2 && std::abs(sa(cell, mode)) > 1e-12;
                    if (alpha == 1 && mode >= 2)
                        CHECK(sa(cell, mode) == 0);
                }
            }
            MPI_Allreduce(MPI_IN_PLACE, &nonzero, 1, MPI_INT, MPI_MAX, mpi.comm);
            CHECK(nonzero);
            if (!split && !overlap)
                reference = current;
            else
            {
                REQUIRE(current.size() == reference.size());
                for (size_t i = 0; i < current.size(); ++i)
                    CHECK(current[i] == doctest::Approx(reference[i]).epsilon(2e-12).scale(1));
            }
        }
}

TEST_CASE("Barth RANS overlay keeps face values fixed when selecting unlimited viscous slopes")
{
    auto mesh = CauchyTest::PeriodicQuads(mpi, 8);
    mesh->BuildNodeWallDist([](auto)
                            { return false; });
    std::vector<double> limitedFlux, limitedRHS;
    for (bool limited : {true, false})
    {
        auto settings = Settings();
        settings.boundaries.clear();
        settings.numerics.reconstruction = "variational";
        settings.numerics.cfv.maxOrder = 2;
        settings.numerics.reconstructionIterations = 1;
        settings.numerics.positivity = false;
        settings.numerics.ransP1Overlay = true;
        settings.numerics.limiter = "Barth";
        settings.numerics.viscousLimited = limited;
        C::FiniteVolume fv(mesh, settings, Equation(settings));
        auto state = State(fv, true);
        Fill(state, fv, true);
        {
            auto write = state.WriteOwned();
            const auto sa = write.Block("rans");
            for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
            {
                const auto x = fv.Metrics().GetCellCent(iCell);
                sa(iCell, 0) = x[0] + x[1] < .8 ? .03 : .01;
            }
        }
        auto output = C::EquationDofOperations::NewVector(state);
        auto rec = fv.BuildReconstructionState(state);
        CHECK(fv.InspectReconstructionStorage(*rec).distinctFinalized == !limited);
        auto work = fv.BuildWorkspace(state);
        R::EagerEngine engine;
        fv.Evaluate(state, output, *rec, *work, engine, engine.CreateCPUStream());
        const auto flux = fv.FluxReconstruction(*rec, *work).PhysicalField(1).Owned().Read();
        const auto rows = flux.View<R::UniformTableRows>();
        const auto rhs = output.ReadOwned();
        const auto sa = rhs.Block("rans");
        double rhsDifference = 0;
        for (I iCell = 0; iCell < rows.RowCount(); ++iCell)
        {
            for (I j = 0; j < rows.RowSize(iCell); ++j)
                if (limited)
                    limitedFlux.push_back(rows(iCell, j));
                else
                    CHECK(rows(iCell, j) == limitedFlux[iCell * rows.RowSize(iCell) + j]);
            if (limited)
                limitedRHS.push_back(sa(iCell, 0));
            else
                rhsDifference = std::max(rhsDifference, std::abs(sa(iCell, 0) - limitedRHS[iCell]));
        }
        if (!limited)
        {
            MPI_Allreduce(MPI_IN_PLACE, &rhsDifference, 1, MPI_DOUBLE, MPI_MAX, mpi.comm);
            CHECK(rhsDifference > 1e-10);
        }
    }
}

TEST_CASE("Centered SST source Jacobian is independent of the VR polynomial")
{
    auto mesh = CFVTest::CartesianHexes(mpi, 2);
    mesh->BuildNodeWallDist([](auto zone)
                            { return zone == 7; });
    auto settings = Settings();
    settings.mesh.dimension = 3;
    settings.numerics.reconstruction = "variational";
    settings.numerics.cfv.maxOrder = 1;
    settings.numerics.reconstructionIterations = 0;
    settings.numerics.reconstructionBoundaryFromPolynomial = true;
    settings.numerics.wallDistanceFloor = 4;
    settings.numerics.positivity = false;
    settings.implicit.sourceJacobianMode = "center";
    auto model = Equation(settings).RANS().Settings();
    model.model = "KOmegaSST";
    const auto equation = C::EquationSystem::Resolve(settings.equation).WithRANS(model);
    C::FiniteVolume fv(mesh, settings, equation);
    auto state = C::EquationDofs::Coupled(equation.Schema(), fv.Metrics().BuildField(7));
    Fill(state, fv, true, .5);
    auto residual = C::EquationDofOperations::NewVector(state);
    auto reconstruction = fv.BuildReconstructionState(state);
    auto work = fv.BuildWorkspace(state);
    auto auxiliary = fv.BuildAuxiliaryValues({true, true});
    auto firstMatrix = fv.BuildLinearProblem(state, C::DiagonalStorage::Block);
    auto secondMatrix = fv.BuildLinearProblem(state, C::DiagonalStorage::Block);
    R::Array<double> tau(R::RowLayout::Dense(fv.Metrics().NumCell(), 1));
    {
        auto write = tau.Write();
        for (I cell = 0; cell < tau.RowCount(); ++cell)
            write.View()(cell, 0) = 2;
    }
    R::EagerEngine engine;
    const auto stream = engine.CreateCPUStream();
    const auto evaluate = [&](C::LinearProblemContext &matrix)
    {
        fv.Evaluate(state, residual, *reconstruction, *work, auxiliary, engine, stream);
        fv.PrepareJacobian(state, auxiliary, tau, matrix, {3, .7, false}, 0, {},
                           C::FiniteVolume::JacobianContext{*reconstruction, *work});
    };
    evaluate(*firstMatrix);
    auto firstResidual = residual.Clone();
    auto guess = fv.ReconstructionGuess(*reconstruction);
    {
        auto write = guess.WriteOwned();
        const auto flow = write.Block("flow");
        const auto rans = write.Block("rans");
        const auto modes = fv.PolynomialReconstruction()->NRecDOF();
        for (I cell = 0; cell < flow.RowCount(); ++cell)
        {
            flow(cell, 2 * modes) = .08;
            rans(cell, 0) = .015;
            rans(cell, modes) = .3;
        }
    }
    evaluate(*secondMatrix);
    const auto a = firstMatrix->Diagonal().Read(), b = secondMatrix->Diagonal().Read();
    for (I cell = 0; cell < tau.RowCount(); ++cell)
        for (I j = 0; j < a.View().Width(); ++j)
            CHECK(a.View()(cell, j) == b.View()(cell, j));
    const auto before = firstResidual.ReadOwned(), after = residual.ReadOwned();
    const auto u = before.Block("flow"), v = after.Block("flow");
    double difference = 0;
    for (I cell = 0; cell < u.RowCount(); ++cell)
        difference += std::abs(u(cell, 2) - v(cell, 2));
    MPI_Allreduce(MPI_IN_PLACE, &difference, 1, MPI_DOUBLE, MPI_SUM, mpi.comm);
    CHECK(difference > 1e-6);
}

TEST_CASE("Finite-volume admissibility includes the prepared RANS mean policy")
{
    auto mesh = CFVTest::CartesianHexes(mpi, 2);
    mesh->BuildNodeWallDist([](auto)
                            { return false; });
    auto settings = Settings();
    settings.mesh.dimension = 3;
    auto modelSettings = Equation(settings).RANS().Settings();
    modelSettings.model = "KOmegaSST";
    const auto equation =
        C::EquationSystem::Resolve(settings.equation).WithRANS(modelSettings);
    C::FiniteVolume fv(mesh, settings, equation);
    auto state = State(fv, false);
    Fill(state, fv, false, .5);
    CHECK(fv.Admissible(state));
    int owner = state.Space().OwnedRows() ? mpi.rank : mpi.size;
    MPI_Allreduce(MPI_IN_PLACE, &owner, 1, MPI_INT, MPI_MIN, mpi.comm);
    if (mpi.rank == owner)
    {
        auto write = state.WriteOwned();
        write.Block("rans")(0, 1) = -1;
    }
    CHECK_FALSE(fv.Admissible(state));
}

TEST_CASE("ACM wall-bounded first implicit correction transports the velocity and turbulence blocks")
{
    for (const auto *name : {"SA", "KOmegaWilcox", "KOmegaSST", "resolvedSST", "wallLawSA", "wallLawSST"})
    {
        CAPTURE(name);
        auto settings = Settings();
        settings.mesh.dimension = 3;
        settings.equation.system = "incompressibleACM";
        settings.equation.eos = "none";
        settings.equation.transport = "Newtonian";
        settings.equation.referenceScales = {{"rho0", 1}, {"U0", 1}, {"L0", 1}, {"T0", 300}};
        const bool resolved = std::string(name) == "resolvedSST";
        const bool modeledSA = std::string(name) == "wallLawSA";
        const bool modeledSST = std::string(name) == "wallLawSST";
        settings.equation.rans.model = resolved || modeledSST ? "KOmegaSST" : modeledSA ? "SA"
                                                                                        : name;
        if (modeledSA || modeledSST)
            settings.boundaries["7"].wallFunction = "allmarasKnopp";
        settings.numerics.resolvedCellOmega = resolved;
        settings.equation.rans.viscosityReference = .001;
        settings.boundaries["7"].kind = "noSlipWall";
        const bool sa = settings.equation.rans.model == "SA";
        std::vector<double> initial{.2, 0, 0, -.1, .03};
        if (!sa)
            initial.push_back(2.);
        settings.initialState = {{"type", "primUP"}, {"state", initial}};
        settings.referenceState = settings.initialState;
        settings.implicit.residualComponents.clear();
        settings.implicit.diagonal = "block";
        settings.implicit.jacobianAction = "assembled";
        settings.implicit.minIterations = settings.implicit.iterations = 1;
        C::TimeSettings time;
        time.method = "bdf1";
        auto mesh = CFVTest::CartesianHexes(mpi, 3);
        std::string center, layer;
        DNDS::Diagnostics::SetupProgress progress;
        if (mpi.rank == 0)
            progress = DNDS::Diagnostics::SetupProgress([&](const auto &event)
                                                        {
                if(event.state!=DNDS::Diagnostics::SetupProgressState::Starting) return;
                if(event.phase=="FV/wall-center-distance") center=event.detail;
                if(event.phase=="FV/first-layer-distance") layer=event.detail; });
        C::Domain domain("wall", mesh, settings, time, progress);
        const auto &wall = domain.Discretization().Metrics().WallDistance().value();
        double minimum[]{wall.LocalMinimumCellCenterDistance(), wall.LocalMinimumFirstLayerDistance()};
        MPI_Allreduce(MPI_IN_PLACE, minimum, 2, MPI_DOUBLE, MPI_MIN, mpi.comm);
        if (mpi.rank == 0)
        {
            CHECK(center.find(fmt::format("global min {:.9e}", minimum[0])) != std::string::npos);
            // A first-layer mask is retained only for resolved omega or
            // explicitly replaced quadrature samples.
            const bool sampled = resolved || settings.numerics.firstLayerCenterWallDistance;
            CHECK(std::isfinite(minimum[1]) == sampled);
            if (sampled)
                CHECK(layer.find(fmt::format("global min {:.9e}", minimum[1])) != std::string::npos);
            else
                CHECK(layer.empty());
        }
        REQUIRE(domain.Advance(1e-4).accepted);
        auto read = domain.Dofs().ReadOwned();
        const auto flow = read.Block("flow"), rans = read.Block("rans");
        std::array<double, 2> changes{};
        for (I cell = 0; cell < flow.RowCount(); ++cell)
        {
            changes[0] += std::abs(flow(cell, 0) - initial[0]);
            changes[1] += std::abs(rans(cell, 0) - initial[4]);
        }
        if (resolved)
        {
            const auto comm = std::make_shared<DNDS::Runtime::CommunicationContext>(mpi.comm);
            const auto mask = C::WallDistanceSamples::BuildFirstLayerMask(*mesh, comm, [](int zone)
                                                                          { return zone == 7; });
            const auto distances = C::WallDistanceSamples::Construct(mesh, 1);
            const auto access = distances.AcquireRead();
            const auto flags = mask.owned.Read();
            for (I cell = 0; cell < flow.RowCount(); ++cell)
                if (flags.View()(cell, 0))
                {
                    const auto distance = access.HostView().cellMean(cell, 0);
                    CHECK(rans(cell, 1) == doctest::Approx(80 * settings.equation.viscosity / (distance * distance)));
                }
        }
        if (modeledSST)
        {
            // Middle of the y-min face has a unique closest wall. Use the
            // accepted flow to check the actual projected omega.
            const auto &metrics = domain.Discretization().Metrics();
            int checked = 0;
            for (I cell = 0; cell < flow.RowCount(); ++cell)
            {
                const auto x = metrics.GetCellCent(cell);
                if (std::abs(x[0] - .5) > 1e-9 || std::abs(x[2] - .5) > 1e-9 || x[1] > .2)
                    continue;
                const double nu = settings.equation.viscosity;
                const auto target = C::EvaluateRANSWallFunction(C::WallFunctionKind::AllmarasKnopp, true,
                                                                std::hypot(flow(cell, 0), flow(cell, 2)), x[1], 1, nu, nu, 1, 1, 1, 1, false);
                REQUIRE(target.valid);
                CHECK(rans(cell, 1) == doctest::Approx(target.omega).epsilon(1e-8));
                ++checked;
            }
            MPI_Allreduce(MPI_IN_PLACE, &checked, 1, MPI_INT, MPI_SUM, mpi.comm);
            CHECK(checked == 1);
        }
        MPI_Allreduce(MPI_IN_PLACE, changes.data(), 2, MPI_DOUBLE, MPI_SUM, mpi.comm);
        CHECK(std::isfinite(changes[0]));
        CHECK(std::isfinite(changes[1]));
        CHECK(changes[0] > 0);
        CHECK(changes[1] > 0);
    }
}

TEST_CASE("Characteristic WBAP transforms only flow5 across combined and segmented equation storage")
{
    auto mesh = CauchyTest::PeriodicQuads(mpi, 4);
    mesh->BuildNodeWallDist([](auto)
                            { return false; });
    auto settings = Settings();
    settings.boundaries.clear();
    settings.numerics.reconstruction = "variational";
    settings.numerics.cfv.maxOrder = 2;
    settings.numerics.reconstructionIterations = 3;
    settings.numerics.limiter = "WBAP";
    settings.numerics.characteristicLimiter = true;
    settings.numerics.ransP1Overlay = true;
    settings.numerics.p1Limiter = "WBAP";
    settings.numerics.positivity = false;
    settings.numerics.riemann.useStencil = false;
    const auto equation = Equation(settings);
    C::FiniteVolume fv(mesh, settings, equation);
    auto combined = State(fv, false), segmented = State(fv, true);
    Fill(combined, fv, true);
    Fill(segmented, fv, true);
    auto combinedResidual = C::EquationDofOperations::NewVector(combined);
    auto segmentedResidual = C::EquationDofOperations::NewVector(segmented);
    auto combinedReconstruction = fv.BuildReconstructionState(combined), segmentedReconstruction = fv.BuildReconstructionState(segmented);
    auto combinedWork = fv.BuildWorkspace(combined), segmentedWork = fv.BuildWorkspace(segmented);
    R::EagerEngine engine;
    const auto stream = engine.CreateCPUStream();
    fv.Evaluate(combined, combinedResidual, *combinedReconstruction, *combinedWork, engine, stream);
    fv.Evaluate(segmented, segmentedResidual, *segmentedReconstruction, *segmentedWork, engine, stream);

    const auto compare = [](const C::EquationDofs &a, const C::EquationDofs &b)
    {
        const auto ar = a.ReadOwned(), br = b.ReadOwned();
        for (I iBlock = 0; iBlock < a.BlockNumber(); ++iBlock)
        {
            const auto av = ar.Block(iBlock), bv = br.Block(iBlock);
            REQUIRE(av.RowCount() == bv.RowCount());
            REQUIRE(av.ComponentNumber() == bv.ComponentNumber());
            for (I iCell = 0; iCell < av.RowCount(); ++iCell)
                for (I j = 0; j < av.ComponentNumber(); ++j)
                    CHECK(av(iCell, j) == doctest::Approx(bv(iCell, j)).epsilon(3e-12).scale(1));
        }
    };
    compare(combinedResidual, segmentedResidual);
    compare(fv.FluxReconstruction(*combinedReconstruction, *combinedWork),
            fv.FluxReconstruction(*segmentedReconstruction, *segmentedWork));
    CHECK(fv.LastCharacteristicFallbacks(*combinedWork) == fv.LastCharacteristicFallbacks(*segmentedWork));
}

TEST_CASE("Ordered six-component assembled faces match permuted storage and direct actions")
{
    // Width2 has two periodic images per neighbor: assembly must accumulate
    // both contributions. Width4 retains the ordinary stencil.
    for (I width : {I(2), I(4)})
    {
        auto mesh = CauchyTest::PeriodicQuads(mpi, width);
        mesh->BuildNodeWallDist([](auto)
                                { return false; });
        auto settings = Settings();
        settings.boundaries.clear();
        settings.motion.translationVelocity = {.03, -.02, 0};
        settings.motion.angularVelocity = {0, 0, .2};
        const auto equation = Equation(settings);
        C::FiniteVolume fv(mesh, settings, equation);
        A::DofBundle fields(fv.Metrics().Space());
        fields.Add("coupled", fv.Metrics().BuildField(6));
        C::EquationDofs ordered(equation.Schema(), std::move(fields), {{"flow", "coupled", 0}, {"rans", "coupled", 5}});
        auto permuted = State(fv, false);
        Fill(ordered, fv, true);
        Fill(permuted, fv, true);
        auto reconstruction = fv.BuildReconstructionState(ordered), referenceReconstruction = fv.BuildReconstructionState(permuted);
        auto work = fv.BuildWorkspace(ordered), referenceWork = fv.BuildWorkspace(permuted);
        auto residual = C::EquationDofOperations::NewVector(ordered), referenceResidual = C::EquationDofOperations::NewVector(permuted);
        auto auxiliary = fv.BuildAuxiliaryValues({true, true}), referenceAuxiliary = fv.BuildAuxiliaryValues({true, true});
        R::EagerEngine engine;
        const auto stream = engine.CreateCPUStream();
        constexpr double time = .3;
        fv.Evaluate(ordered, residual, *reconstruction, *work, auxiliary, engine, stream, time);
        fv.Evaluate(permuted, referenceResidual, *referenceReconstruction, *referenceWork, referenceAuxiliary, engine, stream, time);
        R::Array<double> tau(R::RowLayout::Dense(fv.Metrics().NumCell(), 1));
        {
            auto write = tau.Write();
            for (I iCell = 0; iCell < tau.RowCount(); ++iCell)
                write.View()(iCell, 0) = 2;
        }
        auto matrix = fv.BuildLinearProblem(ordered, C::DiagonalStorage::Block);
        auto reference = fv.BuildLinearProblem(permuted, C::DiagonalStorage::Block);
        auto action = fv.BuildLinearProblem(ordered, C::DiagonalStorage::Block, C::OffDiagonalStorage::DirectEvaluated);
        {
            auto dirty = matrix->OffDiagonal().Write();
            const auto blocks = dirty.View();
            for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
            {
                if (width == 2)
                    CHECK(matrix->Columns()[iCell].size() == 2);
                for (I iBlock = 0; iBlock < I(matrix->Columns()[iCell].size()); ++iBlock)
                    blocks(iCell, iBlock).setConstant(std::numeric_limits<double>::quiet_NaN());
            }
        }
        fv.PrepareJacobian(ordered, auxiliary, tau, *matrix, {3, .7, false}, time, {},
                           C::FiniteVolume::JacobianContext{*reconstruction, *work});
        fv.PrepareJacobian(permuted, referenceAuxiliary, tau, *reference, {3, .7, false}, time, {},
                           C::FiniteVolume::JacobianContext{*referenceReconstruction, *referenceWork});
        fv.PrepareJacobian(ordered, auxiliary, tau, *action, {3, .7, false}, time, {},
                           C::FiniteVolume::JacobianContext{*reconstruction, *work});
        const auto blocks = matrix->OffDiagonal().Read(), other = reference->OffDiagonal().Read();
        const auto diagonal = matrix->Diagonal().Read(), otherDiagonal = reference->Diagonal().Read();
        Eigen::VectorXd direction(6), result(6);
        direction << .11, -.07, .03, .05, -.09, .13;
        for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
        {
            for (int j = 0; j < 36; ++j)
                CHECK(diagonal.View()(iCell, j) == doctest::Approx(otherDiagonal.View()(iCell, j)).epsilon(3e-12).scale(1));
            for (I iBlock = 0; iBlock < I(matrix->Columns()[iCell].size()); ++iBlock)
            {
                CHECK((blocks.View()(iCell, iBlock) - other.View()(iCell, iBlock)).cwiseAbs().maxCoeff() < 3e-12);
                action->PreparedOffDiagonalEvaluator()->ApplyBlock(iCell, iBlock, direction, result);
                const auto expected = (blocks.View()(iCell, iBlock) * direction).eval();
                CHECK((result - expected).cwiseAbs().maxCoeff() < 3e-12);
            }
        }
    }
}

TEST_CASE("Explicit RANS repairs scalars separately from the uncompressed flow5 update")
{
    auto mesh = CauchyTest::PeriodicQuads(mpi, 4);
    mesh->BuildNodeWallDist([](auto)
                            { return false; });
    for (int workers : {0, 2})
    {
        auto settings = Settings();
        settings.boundaries.clear();
        settings.equation.rans.model = "KOmegaWilcox";
        settings.initialPrimitive = {1, 0, 0, 0, 1};
        settings.initialRANS = {{"rhoK", .02}, {"rhoOmega", 100}};
        settings.numerics.ransState.referenceConservative = {{"rho", 1}, {"rhoK", .02}, {"rhoOmega", 100}};
        settings.numerics.positivity = true;
        settings.execution.hostThreads = workers;
        settings.execution.layout = workers ? "soa" : "aos";
        settings.execution.fieldGrouping = workers ? "coupled" : "equationBlocks";
        settings.execution.overlap = bool(workers);
        const auto config = C::SimulationConfig::ResolveCollective({{"defaults", C::Json(settings)}}, mpi.comm);
        const auto factory = [&](auto, const auto &, const auto &)
        { return mesh; };
        C::Simulation simulation(config, mpi.comm, factory);
        auto &domain = simulation.GetDomain(0);
        const auto original = domain.Dofs().Clone();
        double criticalDt = std::numeric_limits<double>::infinity();
        {
            const auto &rhs = domain.Residual();
            const auto initial = original.ReadOwned(), residual = rhs.ReadOwned();
            const auto values = initial.Block("rans"), rate = residual.Block("rans");
            for (I iCell = 0; iCell < values.RowCount(); ++iCell)
                for (I j = 0; j < values.ComponentNumber(); ++j)
                    if (rate(iCell, j) < 0)
                        criticalDt = std::min(criticalDt, -values(iCell, j) * domain.Discretization().Metrics().GetCellVol(iCell) / rate(iCell, j));
        }
        MPI_Allreduce(MPI_IN_PLACE, &criticalDt, 1, MPI_DOUBLE, MPI_MIN, mpi.comm);
        REQUIRE(std::isfinite(criticalDt));
        REQUIRE(criticalDt > 0);
        // The raw first stage has a negative RANS scalar. Its independent
        // scalar repair is allowed, but must not compress any flow component.
        const double dt = 2 * criticalDt;
        REQUIRE(simulation.Advance(dt).accepted);
        CHECK(simulation.Time() == dt);
        CHECK(simulation.Step() == 1);
        CHECK(domain.PreviousTimeStep() == dt);
        // Independent Shu-Osher assembly over the public spatial operator:
        // raw flow5 plus the separate Euler exponential scalar repair.
        auto oracle = original.Clone();
        auto rhs = C::EquationDofOperations::NewVector(oracle);
        const auto &fv = domain.Discretization();
        auto reconstruction = fv.BuildReconstructionState(oracle);
        auto work = fv.BuildWorkspace(oracle);
        R::EagerEngine engine(workers);
        const auto stream = engine.CreateCPUStream();
        const double history[3]{0, .75, 1. / 3}, weight[3]{1, .25, 2. / 3}, stageTime[3]{0, dt, .5 * dt};
        int repaired = 0;
        for (int stage = 0; stage < 3; ++stage)
        {
            fv.Evaluate(oracle, rhs, *reconstruction, *work, engine, stream, stageTime[stage]);
            const auto base = original.ReadOwned(), residual = rhs.ReadOwned();
            auto output = oracle.WriteOwned();
            for (I iBlock = 0; iBlock < oracle.BlockNumber(); ++iBlock)
            {
                const auto initial = base.Block(iBlock), rate = residual.Block(iBlock);
                const auto values = output.Block(iBlock);
                for (I iCell = 0; iCell < values.RowCount(); ++iCell)
                    for (I j = 0; j < values.ComponentNumber(); ++j)
                    {
                        const double old = values(iCell, j);
                        double next = history[stage] * initial(iCell, j) + weight[stage] *
                                                                               (values(iCell, j) + dt * rate(iCell, j) / fv.Metrics().GetCellVol(iCell));
                        if (oracle.Schema().blocks[iBlock].name == "rans")
                        {
                            const double change = next - old;
                            if (old + change < 0)
                            {
                                next = old + (old * std::exp(change / (old + 1e-6)) - old);
                                ++repaired;
                            }
                            else
                                next = old + change;
                            if (j == 1)
                                next = std::max(next, 1.); // .01 * prescribed rhoOmega.
                        }
                        values(iCell, j) = next;
                    }
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, &repaired, 1, MPI_INT, MPI_SUM, mpi.comm);
        CHECK(repaired > 0);
        const auto result = domain.Dofs().ReadOwned(), expected = oracle.ReadOwned(), before = original.ReadOwned();
        for (I iBlock = 0; iBlock < oracle.BlockNumber(); ++iBlock)
        {
            const auto actual = result.Block(iBlock), raw = expected.Block(iBlock);
            for (I iCell = 0; iCell < actual.RowCount(); ++iCell)
                for (I j = 0; j < actual.ComponentNumber(); ++j)
                {
                    CHECK(actual(iCell, j) == doctest::Approx(raw(iCell, j)).epsilon(2e-13));
                    if (oracle.Schema().blocks[iBlock].name == "flow")
                        CHECK(actual(iCell, j) == doctest::Approx(before.Block(iBlock)(iCell, j)).epsilon(2e-13).scale(1));
                }
        }
    }
}

TEST_CASE("A modeled cold wall supplies the wall-law shear and heat to the conservative face flux")
{
    auto mesh = CFVTest::CartesianHexes(mpi, 2, true);
    mesh->BuildNodeWallDist([](auto zone)
                            { return zone == 8; });
    auto settings = Settings();
    settings.mesh.dimension = 3;
    settings.equation.rans.model = "SA";
    settings.equation.rans.viscosityReference = .01;
    const auto equation = C::EquationSystem::Resolve(settings.equation);
    const auto &gas = equation.Gas();
    auto &bc = settings.boundaries["8"];
    bc.kind = "noSlipWall";
    bc.wallFunction = "nicholsNelson";
    bc.thermal = "isothermal";
    bc.temperature = .9;
    // A reflected tangential velocity jump presented to LLF would generate
    // artificial drag even at a stationary impermeable wall.
    settings.numerics.flux = "rusanov";
    settings.numerics.noRsOnWall = false;
    C::FiniteVolume fv(mesh, settings, equation);
    auto state = State(fv, true);
    const auto uniform = gas.Conservative({1, 1, 0, 0, 1});
    {
        auto write = state.WriteOwned();
        const auto flow = write.Block("flow"), sa = write.Block("rans");
        for (I i = 0; i < flow.RowCount(); ++i)
        {
            for (int j = 0; j < 5; ++j)
                flow(i, j) = uniform[j];
            sa(i, 0) = .02;
        }
    }
    auto residual = C::EquationDofOperations::NewVector(state);
    auto reconstruction = fv.BuildReconstructionState(state);
    auto work = fv.BuildWorkspace(state, std::nullopt, C::FiniteVolume::WorkspaceOptions(C::FiniteVolume::RHSKernelPolicy::Auto, true));
    R::EagerEngine engine;
    fv.Evaluate(state, residual, *reconstruction, *work, engine, engine.CreateCPUStream());
    const auto flux = fv.LastBoundaryFluxIntegrals(*work, {8});
    REQUIRE(flux.size() == 1);
    const auto law = C::EvaluateRANSWallFunction(C::WallFunctionKind::NicholsNelson, false, 1, .25, 1,
                                                 .9 * gas.viscosity, gas.viscosity, 1, .9, gas.gamma * gas.gasConstant / (gas.gamma - 1), gas.prandtl, true);
    REQUIRE(law.valid);
    CHECK(flux[0].area == doctest::Approx(1));
    CHECK(std::abs(flux[0].flux[0]) < 1e-12);
    CHECK(flux[0].flux[1] == doctest::Approx(-law.shear));
    CHECK(flux[0].flux[4] == doctest::Approx(-law.heat));
}

TEST_CASE("Selected wall corrections honor logical SA and SST columns and split flow read leases")
{
    auto mesh = CFVTest::CartesianHexes(mpi, 2, true);
    mesh->BuildNodeWallDist([](auto zone)
                            { return zone == 8; });
    for (const I count : {1, 2})
    {
        CAPTURE(count);
        auto settings = Settings();
        settings.mesh.dimension = 3;
        settings.equation.rans.model = count == 1 ? "SA" : "KOmegaSST";
        settings.equation.rans.viscosityReference = .01;
        if (count == 2)
            settings.numerics.ransState.referenceConservative = {{"rho", 1}, {"rhoK", .02}, {"rhoOmega", .1}};
        auto &wall = settings.boundaries["8"];
        wall.kind = "noSlipWall";
        wall.wallFunction = "nicholsNelson";
        wall.thermal = "isothermal";
        wall.temperature = .9;
        C::FiniteVolume fv(mesh, settings, C::EquationSystem::Resolve(settings.equation));
        R::EagerEngine engine;
        const auto stream = engine.CreateCPUStream();
        // Permuted combined storage puts RANS first physically, last logically.
        auto state = State(fv, false);
        Fill(state, fv, true);
        auto delta = C::EquationDofOperations::NewVector(state);
        C::EquationDofOperations::Fill(delta, 0);
        {
            auto rows = delta.WriteOwned();
            for (I i = 0; i < fv.Metrics().NumCell(); ++i)
                rows.Block("flow")(i, 1) = .125;
        }
        C::NonlinearSolver solver(fv, state, fv.BuildReconstructionState(state), fv.BuildWorkspace(state),
                                  engine, stream, settings, A::ComponentSelection(5 + count));
        const auto initial = state.Clone();
        solver.ApplyCorrection(state, delta, 1);
        const auto full = state.Clone();
        for (I selected = -1; selected < count; ++selected)
        {
            C::EquationDofOperations::Copy(state, initial);
            std::vector<I> columns{1};
            if (selected >= 0)
                columns.push_back(5 + selected);
            solver.ApplyCorrection(state, delta, 1, columns);
            const auto before = initial.ReadOwned(), after = state.ReadOwned(), reference = full.ReadOwned();
            for (I i = 0; i < fv.Metrics().NumCell(); ++i)
            {
                CHECK(after.Block("flow")(i, 1) == before.Block("flow")(i, 1) + .125);
                for (I j = 0; j < count; ++j)
                    CHECK(after.Block("rans")(i, j) == (j == selected ? reference : before).Block("rans")(i, j));
            }
        }
        A::DofBundle fields(fv.Metrics().Space());
        fields.Add("flow", fv.Metrics().BuildField(5));
        fields.Add("rans", fv.Metrics().BuildField(count));
        C::EquationDofs split(fv.Equation().Schema(), std::move(fields), {{"flow", "flow", 0}, {"rans", "rans", 0}});
        Fill(split, fv, true);
        {
            auto rows = split.WriteOwned();
            for (I i = 0; i < fv.Metrics().NumCell(); ++i)
                rows.Block("flow")(i, 1) += .125;
        }
        const auto &flow = split.PhysicalField(0).Owned();
        const auto pin = flow.Read();
        const auto epoch = flow.MutationEpoch();
        fv.ApplyRANSWallFunction(engine, stream, split, 0);
        engine.Synchronize();
        CHECK(epoch == flow.MutationEpoch());
        const auto reference = full.ReadOwned(), actual = split.ReadOwned();
        for (I i = 0; i < fv.Metrics().NumCell(); ++i)
        {
            for (I j = 0; j < 5; ++j)
                CHECK(actual.Block("flow")(i, j) == reference.Block("flow")(i, j));
            for (I j = 0; j < count; ++j)
                CHECK(actual.Block("rans")(i, j) == reference.Block("rans")(i, j));
        }
    }
}

TEST_CASE("A selected pMG cycle changes momentum without reprojecting frozen wall SA")
{
    auto mesh = CFVTest::CartesianHexes(mpi, 3, true);
    mesh->BuildNodeWallDist([](auto zone)
                            { return zone == 8; });
    auto settings = Settings();
    settings.mesh.dimension = 3;
    settings.equation.rans.model = "SA";
    settings.equation.rans.viscosityReference = .01;
    settings.boundaries["8"].kind = "noSlipWall";
    settings.boundaries["8"].wallFunction = "nicholsNelson";
    settings.numerics.reconstruction = "variational";
    settings.numerics.cfv.maxOrder = 2;
    settings.numerics.reconstructionIterations = 2;
    settings.numerics.reconstructionTolerance = 0;
    settings.implicit.multigrid.levels = 1;
    settings.implicit.multigrid.updateComponents = {1};
    C::FiniteVolume fv(mesh, settings, C::EquationSystem::Resolve(settings.equation));
    auto u = C::EquationDofs::Coupled(fv.Equation().Schema(), fv.Metrics().BuildField(6));
    Fill(u, fv, true);
    R::EagerEngine engine;
    const auto stream = engine.CreateCPUStream();
    fv.ApplyRANSWallFunction(engine, stream, u, 0);
    engine.Synchronize();
    const auto initial = u.Clone();
    C::NonlinearSolver solver(fv, u, fv.BuildReconstructionState(u), fv.BuildWorkspace(u),
                              engine, stream, settings, A::ComponentSelection(6));
    auto source = C::EquationDofOperations::NewVector(u);
    solver.EvaluateEquation(u, source, 10000, .5, 0);
    {
        auto force = source.WriteOwned();
        for (I i = 0; i < fv.Metrics().NumCell(); ++i)
            force.Block("flow")(i, 1) += .01;
    }
    auto retained = solver.RetainForMultigrid();
    C::PolynomialMultigrid hierarchy(mesh, fv, u, retained, engine, stream, settings);
    hierarchy.ApplyCycle(source, 10000, .5, 0);
    engine.Synchronize();
    const auto before = initial.ReadOwned(), after = u.ReadOwned();
    for (I i = 0; i < fv.Metrics().NumCell(); ++i)
    {
        CHECK(after.Block("rans")(i, 0) == before.Block("rans")(i, 0));
        CHECK(after.Block("flow")(i, 1) != before.Block("flow")(i, 1));
    }
}

TEST_CASE("ESDIRK3 updates modeled wall targets without changing accepted means during a trial")
{
    auto mesh = CFVTest::CartesianHexes(mpi, 2, true);
    mesh->BuildNodeWallDist([](auto zone)
                            { return zone == 8; });
    auto settings = Settings();
    settings.mesh.dimension = 3;
    settings.equation.rans.model = "SA";
    settings.equation.rans.viscosityReference = .01;
    settings.initialState = {{"type", "primRhoP"}, {"state", {1., 1., 0., 0., 1., .02}}};
    auto &bc = settings.boundaries["8"];
    bc.kind = "noSlipWall";
    bc.wallFunction = "nicholsNelson";
    bc.thermal = "isothermal";
    bc.temperature = .9;
    settings.implicit.minIterations = settings.implicit.iterations = 1;
    C::TimeSettings time;
    time.method = "esdirk3";
    C::Domain domain("wall", mesh, settings, time);
    const auto metrics = domain.Discretization().Metrics().AcquireRead();
    const auto geometry = metrics.HostView();
    const auto isWallCell = [&](I cell)
    { return geometry.GetCellCent(cell)[1] < .5; };
    // Emulate starting from a checkpoint whose first-cell SA values are
    // admissible but do not satisfy the current wall law.
    constexpr double importedSA = .02;
    {
        auto means = domain.Dofs().WriteOwned();
        const auto sa = means.Block("rans");
        for (I cell = 0; cell < sa.RowCount(); ++cell)
            if (isWallCell(cell))
                sa(cell, 0) = importedSA;
    }
    const auto &owned = domain.Dofs().CoupledField().Owned();
    const auto epoch = owned.MutationEpoch();
    constexpr double dt = 1.e-4;
    C::Domain reference("wall", mesh, settings, time);
    {
        auto means = reference.Dofs().WriteOwned();
        for (I cell = 0; cell < means.Block("rans").RowCount(); ++cell)
            if (isWallCell(cell))
                means.Block("rans")(cell, 0) = importedSA;
    }
    REQUIRE(reference.Advance(dt).accepted);
    bool inspected = false;
    domain.SetQuiescentObserver([&](const C::NonlinearSolveState &cursor)
                                {
        if (cursor.terminal && cursor.stage == 3)
        {
            CHECK_THROWS(domain.Residual());
            inspected = true;
        } });
    REQUIRE(domain.PrepareStep(dt).accepted);
    CHECK(inspected);
    CHECK_THROWS(domain.Residual());
    CHECK(owned.MutationEpoch() == epoch);
    CHECK(domain.Time() == 0);
    CHECK(domain.LastImplicitStages().size() == 3);
    domain.CommitStep();
    CHECK(domain.Time() == doctest::Approx(dt));
    for (size_t stage = 0; stage < domain.LastImplicitStages().size(); ++stage)
        CHECK(domain.LastImplicitStages()[stage].residual == reference.LastImplicitStages()[stage].residual);
    const auto means = domain.Dofs().ReadOwned();
    const auto control = reference.Dofs().ReadOwned();
    const auto flow = means.Block("flow"), sa = means.Block("rans");
    for (I cell = 0; cell < sa.RowCount(); ++cell)
    {
        for (int j = 0; j < 5; ++j)
            CHECK(flow(cell, j) == control.Block("flow")(cell, j));
        CHECK(sa(cell, 0) == control.Block("rans")(cell, 0));
    }
    const auto &gas = domain.Equation().Gas();
    for (I cell = 0; cell < sa.RowCount(); ++cell)
        if (isWallCell(cell))
        {
            C::FlowState mean{};
            for (int j = 0; j < 5; ++j)
                mean[j] = flow(cell, j);
            const auto u = gas.Primitive(mean).velocity;
            const auto target = C::EvaluateCompressibleRANSWallFunction(
                C::WallFunctionKind::NicholsNelson, false, std::hypot(u[0], u[2]), geometry.GetCellCent(cell)[1],
                gas, mean, bc.temperature, true, true);
            REQUIRE(target.valid);
            CHECK(sa(cell, 0) == doctest::Approx(mean[0] * target.nuTilde / settings.equation.rans.viscosityReference));
            CHECK(std::abs(sa(cell, 0) - importedSA) > 1.e-5);
        }
}

TEST_CASE("CPU Fu wall RHS preserves native-ray donor exchange and area-scaled fluxes")
{
    auto mesh = CFVTest::CartesianHexes(mpi, 4);
    mesh->BuildNodeWallDist([](auto zone)
                            { return zone == 7; });
    const auto base = FittedWallTest::Settings();
    const auto &wall = base.boundaries.at("7");
    const auto equation = C::EquationSystem::Resolve(base.equation);
    // Exercise the canonical grouped path with both station widths.
    // A serial rank needs the tables but no remote response binding.
    {
        using Plans = C::FiniteVolumePreparation;
        using Fields = C::SpatialPreparation;
        std::vector<std::optional<Plans::Input>> inputs(3);
        for (size_t slot : {0u, 2u})
        {
            auto settings = base;
            if (slot == 0)
                settings.numerics.wallModel.eta = settings.numerics.wallModel.lambda = 0;
            else
            {
                settings.numerics.wallModel.eta.reset();
                settings.numerics.wallModel.lambda.reset();
            }
            inputs[slot].emplace(Plans::Input{C::PreparedDomainGeometry(mesh), std::move(settings), equation, {}, {}});
        }
        auto plans = Plans::Build(mpi, std::move(inputs));
        std::vector<std::optional<C::EquationDofs>> states(3);
        std::vector<std::optional<Fields::Input>> fields(3);
        for (size_t slot : {0u, 2u})
        {
            auto &state = states[slot].emplace(C::EquationDofs::Coupled(equation.Schema(), plans[slot]->Metrics().BuildField(5)));
            fields[slot].emplace(Fields::Input{*plans[slot], state});
        }
        const auto work = Fields::Build(mpi, fields);
        CHECK_FALSE(work[1].workspace);
        for (size_t slot : {0u, 2u})
        {
            REQUIRE(work[slot].workspace);
            CHECK(bool(work[slot].workspace->WallBinding()) == (mpi.size > 1));
        }
    }
    const auto conservative = equation.Gas().Conservative({1., 0., .4, 0., .084});
    using CellState = C::WallModel::CellState;
    const CellState uniform{conservative[0], conservative[1], conservative[2], conservative[3], conservative[4]};
    struct Captured
    {
        C::BoundaryFluxIntegral integral;
        std::map<I, std::array<double, 5>> faces;
    };
    const auto run = [&](int mode)
    {
        auto settings = base;
        settings.numerics.wallModel.search.enabled = mode != 0;
        if (mode == 1)
        {
            settings.numerics.wallModel.eta = 0;
            settings.numerics.wallModel.lambda = 0;
        }
        else if (mode == 2)
        {
            settings.numerics.wallModel.eta.reset();
            settings.numerics.wallModel.lambda.reset();
        }
        C::FiniteVolume fv(mesh, settings, equation);
        auto state = C::EquationDofs::Coupled(equation.Schema(), fv.Metrics().BuildField(5));
        {
            auto values = state.CoupledField().Owned().Write();
            for (I cell = 0; cell < values.View().RowCount(); ++cell)
                for (int j = 0; j < 5; ++j)
                    values.View()(cell, j) = conservative[j];
        }
        auto residual = C::EquationDofOperations::NewVector(state);
        auto reconstruction = fv.BuildReconstructionState(state);
        auto work = fv.BuildWorkspace(state, std::nullopt,
                                      C::FiniteVolume::WorkspaceOptions(C::FiniteVolume::RHSKernelPolicy::Auto, true));
        R::EagerEngine engine;
        const auto stream = engine.CreateCPUStream();
        fv.Evaluate(state, residual, *reconstruction, *work, engine, stream);
        engine.Synchronize();
        Captured result;
        const auto integrals = fv.LastBoundaryFluxIntegrals(*work, {7});
        REQUIRE(integrals.size() == 1);
        result.integral = integrals[0];
        const auto faces = fv.AuxiliaryFaces();
        const auto read = work->faceFlux.Read();
        const auto flux = read.View<R::TableRows>();
        for (I row = 0; row < flux.RowCount(); ++row)
        {
            std::array<double, 5> value{};
            for (int j = 0; j < 5; ++j)
                value[j] = flux(row, j);
            result.faces.emplace(faces[size_t(row)], value);
        }
        return result;
    };

    C::BoundarySystem boundary({{"7", wall}});
    auto metrics = DNDS::CFV::FiniteVolumePlan::ConstructMetrics(mesh);
    const auto metricsRead = metrics.AcquireRead();
    const auto geometry = metricsRead.HostView();
    const auto rays = C::WallModel::BuildWallRayTables(*mesh, metrics, boundary,
                                                       base.numerics.wallModel.search, 1);
    I localTasks = rays.route->SourceRows(), donorTasks = 0;
    MPI_Allreduce(&localTasks, &donorTasks, 1, MPI_INT64_T, MPI_SUM, mpi.comm);
    const bool expectedDonors = mpi.size == 1 ? donorTasks == 0 : donorTasks > 0;
    CHECK(expectedDonors);

    const auto resolved = run(0), equilibrium = run(1), automatic = run(2);
    const auto gas = C::WallModel::ColumnGas(equation.Gas());
    std::array<double, 5> expectedSum{};
    for (bool local : {true, false})
    {
        const auto rayRead = (local ? rays.local : rays.exchanged).Read();
        const auto refRead = (local ? rays.localReference : rays.exchangedReference).Read();
        const auto rayRows = rayRead.View<R::FixedRows<1>>();
        const auto refs = refRead.View<R::FixedRows<1>>();
        for (I i = 0; i < rayRows.RowCount(); ++i)
        {
            const auto ray = rayRows(i, 0);
            const auto reference = refs(i, 0);
            if (local)
                CHECK(ray.end - ray.begin == 3);
            const std::array<C::WallModel::PointRow, 3> analyticPoints{{{0, false, .125}, {0, true, .375}, {0, true, .625}}};
            const auto pointAt = [&](int j)
            { return analyticPoints[size_t(j)]; };
            const auto stateAt = [&](I)
            { return uniform; };
            const auto pressureOf = [&](const CellState &state)
            { return C::WallModel::CellPressure(equation.Gas(), state); };
            const auto selected = C::WallModel::EvaluateEquilibriumSegment(int(analyticPoints.size()), gas, reference,
                                                                           pointAt, stateAt, pressureOf);
            const auto mean = geometry.GetCellBary(ray.parent);
            const DNDS::Geom::tPoint displacement = mean - geometry.GetFaceCent(ray.face);
            const double height = displacement[0] * reference.normal[0] + displacement[1] * reference.normal[1] +
                                  displacement[2] * reference.normal[2];
            const auto molecular = C::WallModel::MatchStation<false>(gas, reference, uniform, pressureOf(uniform),
                                                                     height, {C::WallModel::Damping::Molecular});
            const auto normalArea = geometry.GetFaceMeanNorm(ray.face);
            const double area = geometry.GetFaceArea(ray.face);
            const auto normal = normalArea.normalized();
            const auto &baseline = resolved.faces.at(ray.face);
            const double normalMomentum = baseline[1] * normal[0] + baseline[2] * normal[1] + baseline[3] * normal[2];
            const auto &actual = equilibrium.faces.at(ray.face);
            const auto expected = selected.equilibrium.height > 0 ? selected.equilibrium : molecular;
            for (int d = 0; d < 3; ++d)
                CHECK(actual[1 + d] == doctest::Approx(normalMomentum * normal[d] - area * expected.shear * expected.direction[d]).epsilon(2e-9).scale(1));
            CHECK(actual[4] == doctest::Approx(-area * expected.heat).epsilon(2e-9).scale(1));
            CHECK(actual[0] == doctest::Approx(baseline[0]).epsilon(2e-12).scale(1));
            expectedSum[0] += baseline[0];
            for (int d = 0; d < 3; ++d)
                expectedSum[1 + d] += normalMomentum * normal[d] - area * expected.shear * expected.direction[d];
            expectedSum[4] -= area * expected.heat;
            if (std::abs(reference.normal[1]) > .999999)
            {
                const auto &actual = automatic.faces.at(ray.face);
                for (int d = 0; d < 3; ++d)
                    CHECK(actual[1 + d] == doctest::Approx(normalMomentum * normal[d] - area * molecular.shear * molecular.direction[d]).epsilon(2e-9).scale(1));
                CHECK(actual[4] == doctest::Approx(-area * molecular.heat).epsilon(2e-9).scale(1));
                CHECK(actual[4] / area == doctest::Approx(-molecular.heat).epsilon(2e-9).scale(1));
                CHECK(std::abs(actual[0]) < 1e-12);
            }
        }
    }
    std::array<double, 5> globalExpected{};
    MPI_Allreduce(expectedSum.data(), globalExpected.data(), 5, MPI_DOUBLE, MPI_SUM, mpi.comm);
    for (int j = 0; j < 5; ++j)
    {
        CHECK(equilibrium.integral.flux[j] == doctest::Approx(globalExpected[j]).epsilon(2e-9).scale(1));
        CHECK(automatic.integral.flux[j] == doctest::Approx(equilibrium.integral.flux[j]).epsilon(2e-9).scale(1));
        CHECK(automatic.integral.flux[j] / automatic.integral.area ==
              doctest::Approx(equilibrium.integral.flux[j] / equilibrium.integral.area).epsilon(2e-9).scale(1));
    }
    CHECK(equilibrium.integral.area == doctest::Approx(resolved.integral.area).epsilon(2e-12));
    CHECK(automatic.integral.area == doctest::Approx(equilibrium.integral.area).epsilon(2e-12));
    if (mpi.rank == 0)
        std::cout << "FU_CPU_FIXTURE np=" << mpi.size << " donorTasks=" << donorTasks
                  << " area=" << equilibrium.integral.area << " eta0Energy=" << equilibrium.integral.flux[4]
                  << " autoEnergy=" << automatic.integral.flux[4] << std::endl;
}

TEST_CASE("RANS wall force uses the completed RHS momentum flux with the physical pressure sign")
{
    auto mesh = CFVTest::CartesianHexes(mpi, 2);
    mesh->BuildNodeWallDist([](auto zone)
                            { return zone == 7; });
    auto settings = Settings();
    settings.mesh.dimension = 3;
    settings.boundaries["7"].kind = "noSlipWall";
    const auto equation = Equation(settings);
    C::FiniteVolume fv(mesh, settings, equation);
    auto state = State(fv, true);
    auto result = C::EquationDofOperations::NewVector(state);
    {
        auto write = state.WriteOwned();
        const auto flow = write.Block("flow"), sa = write.Block("rans");
        for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
        {
            const double pressure = 1 + .2 * fv.Metrics().GetCellCent(iCell)[0];
            for (int j = 0; j < 5; ++j)
                flow(iCell, j) = j == 0 ? 1 : j == 4 ? pressure / .4
                                                     : 0;
            sa(iCell, 0) = .02;
        }
    }
    auto reconstruction = fv.BuildReconstructionState(state);
    auto work = fv.BuildWorkspace(state);
    CHECK_THROWS(fv.LastBoundaryForce(*work, {7}));
    R::EagerEngine engine;
    const auto stream = engine.CreateCPUStream();
    fv.Evaluate(state, result, *reconstruction, *work, engine, stream);
    const auto force = fv.LastBoundaryForce(*work, {7});
    // Piecewise-constant pressure on the two x-walls is 1.05 / 1.15.
    // Each wall has area one, and the normal points out of the fluid.
    CHECK(force[0] == doctest::Approx(.1).epsilon(2e-12));
    CHECK(std::abs(force[1]) < 1e-12);
    CHECK(std::abs(force[2]) < 1e-12);
    auto read = result.ReadOwned();
    const auto momentum = read.Block("flow");
    std::array<double, 3> integral{};
    for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
        for (int d = 0; d < 3; ++d)
            integral[d] += momentum(iCell, 1 + d);
    MPI_Allreduce(MPI_IN_PLACE, integral.data(), 3, MPI_DOUBLE, MPI_SUM, mpi.comm);
    for (int d = 0; d < 3; ++d)
        CHECK(integral[d] == doctest::Approx(-force[d]).epsilon(2e-12).scale(1));
}

TEST_CASE("RANS FV integrates quadrature sources and their positive implicit destruction diagonal")
{
    auto mesh = CFVTest::CartesianHexes(mpi, 2);
    {
        // Fully degenerate cube inertia must select global axes exactly,
        // without amplifying quadrature roundoff into a rotated hMax.
        const auto metrics = DNDS::CFV::FiniteVolumePlan::ConstructMetrics(mesh);
        const auto lengths = metrics.BuildCellMaxLenScale();
        const auto read = lengths.Read();
        for (I iCell = 0; iCell < metrics.NumCellProc(); ++iCell)
            CHECK(read.View<R::FixedRows<1>>()(iCell, 0) == doctest::Approx(.5).epsilon(2e-12));
    }
    // Distinct principal inertias give an independent, well-conditioned
    // nonunit hMax oracle, in addition to the degenerate cube above.
    const Eigen::Vector3d side{1, 2, 3};
    mesh->TransformCoords([&](const auto &point) -> DNDS::Geom::tPoint
                          { return point.cwiseProduct(side); });
    mesh->BuildNodeWallDist([](auto zone)
                            { return zone == 7; });
    for (const auto *reconstruction : {"constant", "variational"})
        for (const auto *name : {"SA", "KOmegaWilcox", "KOmegaSST", "RealizableKE"})
        {
            CAPTURE(name);
            CAPTURE(reconstruction);
            auto settings = Settings();
            settings.mesh.dimension = 3;
            settings.numerics.reconstruction = reconstruction;
            settings.numerics.cfv.maxOrder = 1;
            settings.numerics.reconstructionIterations = 1;
            auto modelSettings = Equation(settings).RANS().Settings();
            modelSettings.model = name;
            if (std::string(name) == "SA" || std::string(name) == "KOmegaSST")
            {
                modelSettings.desScale = .01;
                modelSettings.desMode = DNDS::Physics::RANS::SAHybridMode::DES97;
            }
            const auto equation = C::EquationSystem::Resolve(settings.equation).WithRANS(modelSettings);
            const int components = equation.RANS().ComponentNumber(), width = 5 + components;
            C::FiniteVolume fv(mesh, settings, equation);
            const auto lengths = fv.Metrics().BuildCellMaxLenScale();
            {
                const auto read = lengths.Read();
                const auto values = read.View<R::FixedRows<1>>();
                for (I iCell = 0; iCell < fv.Metrics().NumCellProc(); ++iCell)
                    CHECK(values(iCell, 0) == doctest::Approx(1.5).epsilon(2e-12));
            }
            auto state = C::EquationDofs::Coupled(equation.Schema(), fv.Metrics().BuildField(width));
            auto result = C::EquationDofOperations::NewVector(state);
            // SST's F2 shielding must leave some off-wall quadrature points in
            // DES mode, otherwise a wrong mesh length would be invisible here.
            const double omega = std::string(name) == "KOmegaSST" ? 20 : .1;
            Fill(state, fv, false, omega);
            auto reconstructionState = fv.BuildReconstructionState(state);
            auto work = fv.BuildWorkspace(state);
            R::EagerEngine engine;
            const auto stream = engine.CreateCPUStream();
            fv.Evaluate(state, result, *reconstructionState, *work, engine, stream);
            auto aux = fv.BuildAuxiliaryValues({true, true});
            auto uncachedAux = fv.BuildAuxiliaryValues({false, true});
            fv.PrepareCorrectionAux(state, *reconstructionState, *work, uncachedAux, engine, stream, 0);
            fv.PrepareCorrectionAux(state, *reconstructionState, *work, aux, engine, stream, 0);
            {
                const auto a = aux.faceSpectralRadius->Read(), b = uncachedAux.faceSpectralRadius->Read();
                const auto cached = a.View<R::UniformTableRows>(), direct = b.View<R::UniformTableRows>();
                for (I iFace = 0; iFace < cached.RowCount(); ++iFace)
                    for (I j = 0; j < cached.Width(); ++j)
                        CHECK(cached(iFace, j) == direct(iFace, j));
            }
            R::Array<double> tau(R::RowLayout::Dense(fv.Metrics().NumCell(), 1));
            {
                auto write = tau.Write();
                for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                    write.View()(iCell, 0) = 2;
            }
            auto matrix = fv.BuildLinearProblem(state, C::DiagonalStorage::Block);
            C::JacobianPreparation controls{3, .7, false};
            for (int refresh = 0; refresh < 2; ++refresh)
            {
                const double meanSA = refresh ? .03 : .02;
                if (refresh)
                {
                    {
                        auto write = state.WriteOwned();
                        const auto sa = write.Block("rans");
                        for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                            sa(iCell, 0) = meanSA;
                    }
                    // Correction preparation must update destruction from the new mean,
                    // while retaining the polynomial and leaving the prior RHS untouched.
                    fv.PrepareCorrectionAux(state, *reconstructionState, *work, aux, engine, stream, 0);
                }
                fv.PrepareJacobian(state, aux, tau, *matrix, controls, 0, {},
                                   C::FiniteVolume::JacobianContext{*reconstructionState, *work});
                if (!refresh)
                {
                    auto evaluated = fv.BuildLinearProblem(state, C::DiagonalStorage::Block, C::OffDiagonalStorage::SemiMatrixFree);
                    fv.PrepareJacobian(state, aux, tau, *evaluated, controls, 0, {},
                                       C::FiniteVolume::JacobianContext{*reconstructionState, *work});
                    const auto producer = evaluated->PreparedOffDiagonalEvaluator();
                    const auto stored = matrix->OffDiagonal().Read();
                    // A strided arbitrary direction exercises every flow and
                    // RANS column, including the two-equation stress coupling.
                    const I width = state.ComponentNumber();
                    Eigen::VectorXd storage = Eigen::VectorXd::Zero(2 * width), product(width);
                    Eigen::Map<Eigen::VectorXd, 0, Eigen::InnerStride<2>> direction(storage.data(), width);
                    for (I j = 0; j < width; ++j)
                        direction[j] = -.4 + .13 * j;
                    for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                        for (I iBlock = 0; iBlock < I(matrix->Columns()[iCell].size()); ++iBlock)
                        {
                            producer->ApplyBlock(iCell, iBlock, direction, product);
                            const auto expected = (stored.View()(iCell, iBlock) * direction).eval();
                            for (I j = 0; j < width; ++j)
                                CHECK(product[j] == doctest::Approx(expected[j]).epsilon(3e-12).scale(1));
                        }
                    if (std::string(name) == "SA" && std::string(reconstruction) == "constant")
                    {
                        // A six-component dense specialization must preserve
                        // principal selection, including flow/SA cross entries.
                        auto subset = fv.BuildLinearProblem(state, C::DiagonalStorage::Block);
                        auto selected = controls;
                        selected.updateComponents = {4, 5};
                        fv.PrepareJacobian(state, aux, tau, *subset, selected, 0, {},
                                           C::FiniteVolume::JacobianContext{*reconstructionState, *work});
                        auto selectedAction = fv.BuildLinearProblem(state, C::DiagonalStorage::Block, C::OffDiagonalStorage::DirectEvaluated);
                        fv.PrepareJacobian(state, aux, tau, *selectedAction, selected, 0, {},
                                           C::FiniteVolume::JacobianContext{*reconstructionState, *work});
                        const auto diagonal = matrix->Diagonal().Read(), subDiagonal = subset->Diagonal().Read();
                        const auto subBlocks = subset->OffDiagonal().Read();
                        for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                            for (I iBlock = 0; iBlock < I(subset->Columns()[iCell].size()); ++iBlock)
                            {
                                selectedAction->PreparedOffDiagonalEvaluator()->ApplyBlock(iCell, iBlock, direction, product);
                                const auto expected = (subBlocks.View()(iCell, iBlock) * direction).eval();
                                for (I j = 0; j < width; ++j)
                                    CHECK(product[j] == doctest::Approx(expected[j]).epsilon(3e-12).scale(1));
                            }
                        for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                            for (I column = 0; column < width; ++column)
                                for (I row = 0; row < width; ++row)
                                {
                                    const bool active = row >= 4 && column >= 4;
                                    CHECK(subDiagonal.View()(iCell, row + width * column) ==
                                          doctest::Approx(active ? diagonal.View()(iCell, row + width * column) : double(row == column)).epsilon(3e-12).scale(1));
                                    for (I iBlock = 0; iBlock < I(matrix->Columns()[iCell].size()); ++iBlock)
                                        CHECK(subBlocks.View()(iCell, iBlock)(row, column) ==
                                              doctest::Approx(active ? stored.View()(iCell, iBlock)(row, column) : 0.).epsilon(3e-12).scale(1));
                                }
                    }
                }
                const auto rhsRead = result.ReadOwned();
                const auto diagonalRead = matrix->Diagonal().Read();
                const auto rhs = rhsRead.Block("rans"), flowRHS = rhsRead.Block("flow");
                const auto diagonal = diagonalRead.View();
                const int sourceOrder = std::string(reconstruction) == "constant" ? 1 : settings.numerics.cfv.intOrder;
                CHECK(settings.numerics.RHSIntegrationOrder() == sourceOrder);
                const DNDS::Geom::Elem::Quadrature quadrature(DNDS::Geom::Elem::Element{DNDS::Geom::Elem::Hex8}, sourceOrder);
                int lengthChangesSource = 0;
                for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                {
                    std::array<double, 2> expected{}, expectedDiagonal{};
                    double meanWall = 0;
                    const auto center = fv.Metrics().GetCellCent(iCell);
                    for (int iQ = 0; iQ < quadrature.GetNumPoints(); ++iQ)
                    {
                        const auto param = std::get<0>(quadrature.GetQuadraturePointInfo(iQ));
                        const auto point = (center + .25 * side.cwiseProduct(param)).eval();
                        double wall = .5;
                        for (int d = 0; d < 3; ++d)
                            wall *= 1 - std::abs(2 * point[d] / side[d] - 1);
                        DNDS::Physics::RANS::Point value;
                        value.state << 1, 0, 0, 0, 2.5, .02, components == 2 ? omega : 0;
                        value.wallDistance = std::max(settings.numerics.wallDistanceFloor, wall);
                        meanWall += value.wallDistance / quadrature.GetNumPoints();
                        value.cellLength = 1.5; // Independent maximum edge length, not a unit placeholder.
                        value.molecularViscosity = .001;
                        const double weight = quadrature.GetWeight(iQ) * 6 / 64.;
                        const auto source = equation.RANS().Source(value);
                        if (modelSettings.desScale == .01)
                        {
                            auto wrong = value;
                            wrong.cellLength = 1;
                            const auto oldPlaceholder = equation.RANS().Source(wrong);
                            lengthChangesSource |= std::abs(source[0] - oldPlaceholder[0]) > 1e-10;
                        }
                        for (int j = 0; j < components; ++j)
                        {
                            expected[j] += weight * source[j];
                        }
                    }
                    // RHS remains quadrature-integrated. Its approximate
                    // source diagonal uses one mean state and mean wall input.
                    DNDS::Physics::RANS::Point meanPoint;
                    meanPoint.state << 1, 0, 0, 0, 2.5, meanSA, components == 2 ? omega : 0;
                    meanPoint.wallDistance = meanWall;
                    meanPoint.cellLength = 1.5;
                    meanPoint.molecularViscosity = .001;
                    const auto destruction = equation.RANS().ImplicitSourceDiagonal(meanPoint);
                    for (int j = 0; j < components; ++j)
                        expectedDiagonal[j] = 6. / 8. * destruction[j];
                    for (int j = 0; j < components; ++j)
                    {
                        CHECK(rhs(iCell, j) == doctest::Approx(expected[j]).epsilon(1e-10).scale(1e-12));
                        CHECK(diagonal(iCell, (5 + j) * (width + 1)) - diagonal(iCell, 0) == doctest::Approx(.7 * expectedDiagonal[j]).epsilon(1e-9).scale(1e-12));
                    }
                    for (int j = 0; j < 5; ++j)
                        CHECK(std::abs(flowRHS(iCell, j)) < 1e-12);
                }
                // At the midpoint SST shielding can hide the cell-length change;
                // the full-quadrature variant retains the off-wall sensitivity
                // oracle. SA is sensitive in both variants.
                if (modelSettings.desScale == .01 && (std::string(name) == "SA" || sourceOrder > 1))
                {
                    MPI_Allreduce(MPI_IN_PLACE, &lengthChangesSource, 1, MPI_INT, MPI_MAX, mpi.comm);
                    CHECK(lengthChangesSource == 1);
                }
                const auto auxRead = aux.meanThermodynamics->Read();
                DNDS::Physics::RANS::Point point;
                point.state[0] = 1;
                point.state[5] = meanSA;
                point.state[6] = components == 2 ? omega : 0;
                point.wallDistance = .5 / 8;
                point.molecularViscosity = .001;
                point.cp = 3.5;
                const auto turbulent = equation.RANS().Transport(point);
                const double expectedDiffusion = std::max(4. / 3. * (.001 + turbulent.viscosity),
                                                          (.001 * 3.5 / settings.equation.prandtl + turbulent.conductivity) / 2.5);
                for (I iCell = 0; iCell < fv.Metrics().NumCellProc(); ++iCell)
                    CHECK(auxRead.View()(iCell, 2) == doctest::Approx(expectedDiffusion).epsilon(1e-12));
            }
        }
}

#ifdef USE_FIX_ZERO_SA_NUT_AT_WALL
TEST_CASE("Zero-SA wall convection retains the interior SA viscous jump")
{
    auto mesh = CFVTest::CartesianHexes(mpi, 2);
    mesh->BuildNodeWallDist([](auto zone)
                            { return zone == 7; });
    auto settings = Settings();
    settings.mesh.dimension = 3;
    settings.boundaries["7"].kind = "noSlipWall";
    // Uniform explicit distance isolates wall diffusion from SA source
    // geometry. All nodal distances are <= .5, so every source point uses 1.
    settings.numerics.wallDistanceFloor = 1;
    const auto equation = Equation(settings);
    C::FiniteVolume fv(mesh, settings, equation);
    auto state = State(fv, true);
    Fill(state, fv, false);
    auto result = C::EquationDofOperations::NewVector(state);
    auto reconstruction = fv.BuildReconstructionState(state);
    auto work = fv.BuildWorkspace(state);
    R::EagerEngine engine;
    const auto stream = engine.CreateCPUStream();
    fv.Evaluate(state, result, *reconstruction, *work, engine, stream);

    DNDS::Physics::RANS::Point point;
    point.state << 1, 0, 0, 0, 2.5, .02, 0;
    point.gradient.setZero();
    // The constant face state does not remove source gradients. Each axis
    // has one prescribed reconstruction face target (zero)
    // at distance .25 and one unchanged neighbor at distance .5. Equal-area
    // inverse-distance LS gives |d(rhoNuTilde)/dx| = .04 on each axis.
    // Its sign changes between corners; this uniform SA source uses its norm.
    point.gradient.col(5).setConstant(.04);
    point.molecularViscosity = .001;
    point.gamma = 1.4;
    point.cp = 3.5;
    point.wallDistance = 1;
    point.cellLength = .5;
    const double source = equation.RANS().Source(point)[0];
    // Three walls per cube, each of area 1/4 at normal distance 1/4.
    // The viscous penalty takes the interior .02 to zero at the wall.
    const double wallDiffusion = -3 * (.001 / DNDS::Physics::RANS::SA::sigma) * .02 * (.25 / .25);
    const auto read = result.ReadOwned(), mean = state.ReadOwned();
    const auto sa = read.Block("rans"), original = mean.Block("rans");
    for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
    {
        CHECK(sa(iCell, 0) == doctest::Approx(source * .125 + wallDiffusion).epsilon(2e-11).scale(1e-8));
        CHECK(original(iCell, 0) == .02);
    }
}
#endif

TEST_CASE("SA boundary samples use wall reflection and frame-relative incoming flow")
{
    auto settings = Settings();
    settings.boundaries["7"].kind = "noSlipWall";
    settings.boundaries["8"].kind = "farfield";
    settings.boundaries["8"].ransConservative = {{"rhoNuTilde", .07}};
    const auto equation = Equation(settings);
    const C::BoundarySystem boundaries(settings.boundaries, equation);
    const C::BoundaryPointOperator boundaryPoint(equation);
    auto evaluator = equation.MakePointEvaluator({}, {});
    C::BoundaryCondition condition;
    const C::Vector3 normal{1, 0, 0}, location{};
    C::EquationFVDetail::PointScratch point(6);
    const auto reset = [&]
    {
        const auto flow = equation.Gas().Conservative({1, .1, 0, 0, 1});
        for (int j = 0; j < 5; ++j)
            point.values[j] = flow[j];
        point.values[5] = .02;
    };
    C::RigidFrame frame;
    condition = boundaries.At(7);
    reset();
    boundaryPoint.Evaluate(point.values, condition, DNDS::UnInitIndex,
                           normal,
                           location,
                           evaluator, frame, 0, C::BoundaryPointStateKind::ExteriorState);
    CHECK(point.values[5] == -.02);
    reset();
    boundaryPoint.Evaluate(point.values, condition, DNDS::UnInitIndex,
                           normal,
                           location,
                           evaluator, frame, 0, C::BoundaryPointStateKind::FaceTrace);
    CHECK(point.values[5] == 0);
    condition = boundaries.At(8);
    reset();
    boundaryPoint.Evaluate(point.values, condition, DNDS::UnInitIndex,
                           normal,
                           location,
                           evaluator, frame, 0, C::BoundaryPointStateKind::ExteriorState);
    CHECK(point.values[5] == .02);
    // The same absolute flow becomes inflow when the boundary moves faster.
    frame.moving = true;
    frame.centerVelocity = {.2, 0, 0};
    reset();
    boundaryPoint.Evaluate(point.values, condition, DNDS::UnInitIndex,
                           normal,
                           location,
                           evaluator, frame, 0, C::BoundaryPointStateKind::ExteriorState);
    CHECK(point.values[5] == .07);
    settings.boundaries["8"].ransConservative.clear();
    CHECK_THROWS(C::BoundarySystem(settings.boundaries, equation));
}

TEST_CASE("Two-equation boundary points use mean wall distance and the correct thermal viscosity")
{
    int materials = 1;
#ifdef DNDS_USE_CANTERA
    materials = 2;
#endif
    for (int material = 0; material < materials; ++material)
        for (const auto *name : {"KOmegaWilcox", "KOmegaSST", "RealizableKE"})
        {
            auto settings = Settings();
            settings.equation.rans.model = name;
            if (material)
            {
                settings.equation.eos = "idealGasMixture";
                settings.equation.viscosity = 0;
                settings.equation.mixture.mechanismFile = "h2o2.yaml";
            }
            auto setup = C::PhysicsResources::Resolve(settings.equation);
            const auto &equation = setup.equation;
            const auto &model = equation.RANS();
            const C::BoundaryPointOperator boundaryPoint(equation);
            auto evaluator = equation.MakePointEvaluator(setup.workers ? setup.workers->Acquire() : DNDS::Physics::Chemistry::ChemicalWorkerPool::Lease{}, {true});
            const int ns = material ? equation.Mixture().SpeciesNumber() - 1 : 0;
            C::EquationFVDetail::PointScratch mean(7 + ns), inside(7 + ns);
            const auto fractions = material ? equation.IndependentMassFractions({{"H2", .03}, {"O2", .23}}) : std::vector<double>{};
            const auto fill = [&](auto &point, double rho, double temperature)
            {
                for (int k = 0; k < ns; ++k)
                    point.values[7 + k] = rho * fractions[k];
                const auto flow = evaluator.FromPrimitive({rho, .1, .02, 0, 1}, point.Species(7, ns), temperature);
                for (int j = 0; j < 5; ++j)
                    point.values[j] = flow[j];
            };
            fill(mean, 2, 2);
            fill(inside, 1.5, 3);
            mean.values[5] = .07;
            mean.values[6] = 1.1;
            inside.values[5] = .03;
            inside.values[6] = .4;
            const double distance = .17;
            C::BoundaryCondition condition;
            const C::Vector3 normal{1, 0, 0}, location{};
            C::RigidFrame frame;
            for (bool isothermal : {false, true})
            {
                settings.boundaries["7"].kind = "noSlipWall";
                settings.boundaries["7"].thermal = isothermal ? "isothermal" : "adiabatic";
                settings.boundaries["7"].temperature = 4;
                condition = C::BoundarySystem(settings.boundaries, equation).At(7);
                auto viscosityPoint = isothermal ? inside : mean;
                if (isothermal)
                {
                    // Independent property oracle at p_inside,T_wall,Y_inside.
                    const auto thermal = evaluator.Evaluate(inside.Flow(0), inside.Species(7, ns), 0, {}).thermo;
                    const double rhoWall = thermal.pressure / (thermal.gasConstant * 4);
                    fill(viscosityPoint, rhoWall, 4);
                }
                const double mu = evaluator.Evaluate(viscosityPoint.Flow(0), viscosityPoint.Species(7, ns), 0, {true}).transport.viscosity;
                if (material && isothermal)
                    CHECK(std::abs(mu - evaluator.Evaluate(mean.Flow(0), mean.Species(7, ns), 0, {true}).transport.viscosity) > mu * .1);
                const double target = model.Kind() == DNDS::Physics::RANS::ModelKind::RealizableKE
                                          ? 2 * mu / 2 * (.07 / 2) / (distance * distance) * 1.5
                                          : 800 * mu / (distance * distance);
                for (bool exterior : {false, true})
                {
                    auto point = inside;
                    boundaryPoint.Evaluate(
                        point.values, condition, DNDS::UnInitIndex,
                        normal,
                        location,
                        evaluator, frame, 0,
                        exterior ? C::BoundaryPointStateKind::ExteriorState
                                 : C::BoundaryPointStateKind::FaceTrace,
                        DNDS::OptionalRef<const std::vector<DNDS::real>>(mean.values), distance);
                    const double densityRatio = isothermal ? point.values[0] / inside.values[0] : 1;
                    CHECK(point.values[5] == doctest::Approx(exterior ? -.03 * densityRatio : 0));
                    CHECK(point.values[6] == doctest::Approx(exterior ? 2 * target - .4 : target).epsilon(2e-11));
                    CHECK(mean.values[0] == 2);
                    for (int k = 0; k < ns; ++k)
                        CHECK(point.values[7 + k] / point.values[0] == doctest::Approx(fractions[k]));
                }
            }
            auto point = inside;
            CHECK_THROWS(boundaryPoint.Evaluate(
                point.values, condition, DNDS::UnInitIndex,
                normal,
                location,
                evaluator, frame, 0, C::BoundaryPointStateKind::ExteriorState));
            CHECK(point.values == inside.values);
            settings.boundaries["7"].kind = "farfield";
            settings.boundaries["7"].massFractions = material ? std::map<std::string, double>{{"H2", .03}, {"O2", .23}} : std::map<std::string, double>{};
            settings.boundaries["7"].ransConservative = {{model.ComponentNames()[0], .11}, {model.ComponentNames()[1], 2.3}};
            condition = C::BoundarySystem(settings.boundaries, equation).At(7);
            frame.moving = true;
            frame.centerVelocity = {.2, 0, 0};
            boundaryPoint.Evaluate(
                point.values, condition, DNDS::UnInitIndex,
                normal,
                location,
                evaluator, frame, 0, C::BoundaryPointStateKind::ExteriorState);
            CHECK(point.values[5] == .11);
            CHECK(point.values[6] == 2.3);
        }
}

TEST_CASE("RANS P3 residual and WBAP preserve split layout and core halo scheduling semantics")
{
    auto mesh = CauchyTest::PeriodicQuads(mpi, 8);
    mesh->BuildNodeWallDist([](auto)
                            { return false; });
    for (const auto *model : {"SA", "KOmegaWilcox", "KOmegaSST", "RealizableKE"})
    {
        std::vector<double> reference;
        for (int variant = 0; variant < 2; ++variant)
        {
            auto settings = Settings();
            settings.boundaries.clear();
            settings.execution.overlap = variant == 1;
            settings.numerics.reconstruction = "variational";
            settings.numerics.cfv.maxOrder = 3;
            settings.numerics.reconstructionIterations = 4;
            settings.numerics.flux = "Roe_M1";
            settings.numerics.limiter = "WBAP";
            settings.numerics.viscousLimited = true;
            auto modelSettings = Equation(settings).RANS().Settings();
            modelSettings.model = model;
            modelSettings.useQCR = true;
            auto configured = settings;
            configured.equation.rans = modelSettings;
            CHECK_NOTHROW(C::SimulationConfig::ResolveCollective({{"defaults", C::Json(configured)}}, mpi.comm));
            const auto equation = C::EquationSystem::Resolve(settings.equation).WithRANS(modelSettings);
            C::FiniteVolume fv(mesh, settings, equation);
            auto state = State(fv, variant);
            Fill(state, fv, true);
            auto result = C::EquationDofOperations::NewVector(state);
            auto reconstruction = fv.BuildReconstructionState(state);
            auto work = fv.BuildWorkspace(state);
            R::EagerEngine engine(variant ? 2 : 0);
            const auto stream = engine.CreateCPUStream();
            fv.Evaluate(state, result, *reconstruction, *work, engine, stream);
            const auto read = result.ReadOwned();
            I position = 0;
            double magnitude = 0;
            for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                for (const auto *block : {"flow", "rans"})
                {
                    const auto values = read.Block(block);
                    for (I j = 0; j < values.ComponentNumber(); ++j, ++position)
                    {
                        CHECK(std::isfinite(values(iCell, j)));
                        magnitude += std::abs(values(iCell, j));
                        if (!variant)
                            reference.push_back(values(iCell, j));
                        else
                            CHECK(values(iCell, j) == doctest::Approx(reference[size_t(position)]).epsilon(2e-11).scale(1e-12));
                    }
                }
            MPI_Allreduce(MPI_IN_PLACE, &magnitude, 1, MPI_DOUBLE, MPI_SUM, mpi.comm);
            CHECK(magnitude > 1e-5);
            // Periodic flow has no boundary flux or flow5 volume source here.
            // Opposite incidences must cancel even with strided fields, WBAP,
            // a nonzero polynomial and core/dependent face sharing.
            std::array<double, 5> balance{}, absolute{};
            const auto flow = read.Block("flow");
            for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                for (int j = 0; j < 5; ++j)
                {
                    balance[j] += flow(iCell, j);
                    absolute[j] += std::abs(flow(iCell, j));
                }
            MPI_Allreduce(MPI_IN_PLACE, balance.data(), 5, MPI_DOUBLE, MPI_SUM, mpi.comm);
            MPI_Allreduce(MPI_IN_PLACE, absolute.data(), 5, MPI_DOUBLE, MPI_SUM, mpi.comm);
            for (int j = 0; j < 5; ++j)
                CHECK(std::abs(balance[j]) < 2e-11 * (1 + absolute[j]));
        }
    }
}

TEST_CASE("Explicit mean gradients exchange current values across layouts and CPU launchers")
{
    auto mesh = CauchyTest::PeriodicQuads(mpi, 8);
    mesh->BuildNodeWallDist([](auto)
                            { return false; });
    constexpr double pi = 3.14159265358979323846, h = 1. / 8.;
    for (int variant = 0; variant < 2; ++variant)
    {
        auto settings = Settings();
        settings.boundaries.clear();
        settings.execution.overlap = variant == 1;
        settings.implicit.collectiveChecks = variant == 1;
        settings.numerics.gradient = "leastSquares";
        const auto equation = Equation(settings);
        C::FiniteVolume fv(mesh, settings, equation);
        auto state = State(fv, variant == 1);
        auto gradients = fv.BuildMeanGradients(state);
        auto aux = fv.BuildAuxiliaryValues({true, true, false, false, true});
        R::EagerEngine engine(variant ? 2 : 0);
        const auto stream = engine.CreateCPUStream();
        for (int refresh = 0; refresh < 2; ++refresh)
        {
            const double amplitude = refresh ? .2 : .1;
            {
                auto write = state.WriteOwned();
                const auto flow = write.Block("flow"), sa = write.Block("rans");
                for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                {
                    const auto center = fv.Metrics().GetCellCent(iCell);
                    for (I j = 0; j < 5; ++j)
                        flow(iCell, j) = 0;
                    flow(iCell, 0) = 1;
                    flow(iCell, 2) = amplitude * std::sin(2 * pi * center[0]);
                    flow(iCell, 4) = 3;
                    sa(iCell, 0) = .02;
                }
            }
            fv.PrepareAuxValues(state, aux, gradients, engine, stream);
            // Independent discrete centered-difference oracle on this torus;
            // checks both owned and received gradients, including block offsets.
            const auto location = state.LocateBlock(0);
            const auto &field = gradients.fields[location.physicalField];
            const auto owned = field.Owned().Read(), ghost = field.Ghost().Read();
            const C::RHSFieldView values{owned.View<R::UniformTableRows>(), ghost.View<R::UniformTableRows>()};
            for (I iCell = 0; iCell < fv.Metrics().NumCellProc(); ++iCell)
            {
                const double x = fv.Metrics().GetCellCent(iCell)[0];
                const double expected = amplitude * std::cos(2 * pi * x) * std::sin(2 * pi * h) / h;
                for (I j = 0; j < 5; ++j)
                    for (I d = 0; d < 2; ++d)
                        CHECK(values(iCell, (location.firstComponent + j) * 2 + d) ==
                              doctest::Approx(j == 2 && d == 0 ? expected : 0.).epsilon(2e-11).scale(1));
            }
            CHECK(std::isfinite(fv.StableStep(state, aux, .5)));
        }
        // A retained handle cannot silently supply gradients for a newer state.
        {
            auto write = state.WriteOwned();
            if (fv.Metrics().NumCell())
                write.Block("flow")(0, 2) += .01;
        }
        C::AuxiliaryInputs staleGradientInputs;
        staleGradientInputs.meanGradients.Emplace(gradients);
        CHECK_THROWS(fv.PrepareAuxValues(state, aux, 0, {}, staleGradientInputs));
        fv.PrepareAuxValues(state, aux, gradients, engine, stream);
        {
            auto write = gradients.fields[0].Owned().Write();
            if (fv.Metrics().NumCell())
                write.View()(0, 0) += .01;
        }
        CHECK_THROWS(fv.ValidateAuxValues(state, aux));
    }
}

TEST_CASE("High-order SST auxiliary faces retain quadrature-dependent wall transport")
{
    auto mesh = CFVTest::CartesianHexes(mpi, 2);
    mesh->BuildNodeWallDist([](auto zone)
                            { return zone == 7; });
    auto settings = Settings();
    settings.mesh.dimension = 3;
    settings.numerics.gradient = "leastSquares";
    settings.numerics.reconstruction = "variational";
    settings.numerics.cfv.maxOrder = 2;
    settings.numerics.cfv.intOrder = 5;
    auto model = Equation(settings).RANS().Settings();
    model.model = "KOmegaSST";
    const auto equation = C::EquationSystem::Resolve(settings.equation).WithRANS(model);
    C::FiniteVolume fv(mesh, settings, equation);
    auto state = State(fv, true);
    constexpr double shear = 20, omega = 20;
    {
        auto write = state.WriteOwned();
        const auto flow = write.Block("flow"), rans = write.Block("rans");
        for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
        {
            const auto value = equation.Gas().Conservative({1, 0, shear * fv.Metrics().GetCellCent(iCell)[0], 0, 1});
            for (int j = 0; j < 5; ++j)
                flow(iCell, j) = value[j];
            rans(iCell, 0) = .02;
            rans(iCell, 1) = omega;
        }
    }
    auto gradients = fv.BuildMeanGradients(state);
    auto auxiliary = fv.BuildAuxiliaryValues({true, true});
    R::EagerEngine engine;
    const auto stream = engine.CreateCPUStream();
    fv.PrepareAuxValues(state, auxiliary, gradients, engine, stream);
    const auto geometry = fv.Metrics().AcquireRead();
    const auto metric = geometry.HostView();
    const auto topologyRead = mesh->AcquireRead(DNDS::Geom::MeshReadRequirements::CellFlux());
    const auto topology = topologyRead.HostView();
    const auto wall = C::WallDistanceSamples::Construct(mesh, settings.numerics.RHSIntegrationOrder(), settings.numerics.wallDistanceFloor);
    const auto wallRead = wall.AcquireRead();
    const auto wallValues = wallRead.HostView();
    const auto read = auxiliary.faceSpectralRadius->Read();
    const auto observed = read.View<R::TableRows>();
    // The least-squares fit omits extrapolation faces. The remaining affine
    // neighbor differences recover the full velocity slope. SST transport
    // depends on this strain and the sampled wall distance.
    // Independently reduce all physical samples, not just a face-center value.
    const auto diffusion = [&](double distance)
    {
        DNDS::Physics::RANS::Point point;
        point.state << 1, 0, 0, 0, 2.5, .02, omega;
        point.gradient(0, 2) = shear;
        point.wallDistance = distance;
        point.molecularViscosity = .001;
        point.cp = 3.5;
        const auto transport = equation.RANS().Transport(point);
        return std::max(4. / 3. * (.001 + transport.viscosity),
                        (.001 * 3.5 / settings.equation.prandtl + transport.conductivity) / 2.5);
    };
    bool wallChangesTransport = false;
    for (I iAux = 0; iAux < I(fv.AuxiliaryFaces().size()); ++iAux)
    {
        const I iFace = fv.AuxiliaryFaces()[iAux];
        const auto parents = topology.FaceCells(iFace);
        const I left = parents[0] >= 0 && parents[0] < fv.Metrics().NumCell() ? parents[0] : parents[1];
        const I right = parents[0] == left ? parents[1] : parents[0];
        double area = 0, speed = 0, bound = std::max(diffusion(wallValues.cellMean(left, 0)), diffusion(wallValues.cellMean(right == DNDS::UnInitIndex ? left : right, 0)));
        const I first = metric.FaceQuadratureBegin(iFace), last = metric.FaceQuadratureEnd(iFace);
        CHECK(last - first > 1);
        for (I q = first; q < last; ++q)
        {
            area += metric.GetFaceWeight(q);
            bound = std::max(bound, diffusion(wallValues.faces(iFace, q - first)));
            wallChangesTransport |= std::abs(diffusion(wallValues.faces(iFace, q - first)) - diffusion(wallValues.cellMean(left, 0))) > 1e-10;
            const double otherX = metric.GetCellCent(right == DNDS::UnInitIndex ? left : right)[0];
            speed = std::max(speed, shear * std::max(metric.GetCellCent(left)[0], otherX) * std::abs(metric.GetFaceNorm(q)[1]) + std::sqrt(1.4));
        }
        const double expected = bound * area * (1 / metric.GetCellVol(left) + 1 / metric.GetCellVol(right == DNDS::UnInitIndex ? left : right));
        CHECK(observed(iAux, 0) == doctest::Approx(speed).epsilon(1e-12));
        CHECK(observed(iAux, 1) == doctest::Approx(expected).epsilon(2e-11));
    }
    int changed = wallChangesTransport;
    MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_INT, MPI_MAX, mpi.comm);
    CHECK(changed == 1);
}

TEST_CASE("Two-equation auxiliary viscosity consumes current conservative mean gradients")
{
    auto mesh = CFVTest::CartesianHexes(mpi, 2);
    mesh->BuildNodeWallDist([](auto zone)
                            { return zone == 7; });
    for (const auto *name : {"KOmegaWilcox", "KOmegaSST", "RealizableKE"})
        for (int variant = 0; variant < 2; ++variant)
        {
            CAPTURE(name);
            CAPTURE(variant);
            auto settings = Settings();
            settings.mesh.dimension = 3;
            settings.execution.overlap = variant;
            settings.numerics.gradient = "leastSquares";
            auto modelSettings = Equation(settings).RANS().Settings();
            modelSettings.model = name;
            const auto equation = C::EquationSystem::Resolve(settings.equation).WithRANS(modelSettings);
            C::FiniteVolume fv(mesh, settings, equation);
            auto state = State(fv, variant);
            auto gradients = fv.BuildMeanGradients(state);
            auto aux = fv.BuildAuxiliaryValues({true, true, false, false, true});
            R::EagerEngine engine(variant ? 2 : 0);
            const auto stream = engine.CreateCPUStream();
            for (int refresh = 0; refresh < 2; ++refresh)
            {
                const double shear = refresh ? 2 : 1;
                {
                    auto write = state.WriteOwned();
                    const auto flow = write.Block("flow"), rans = write.Block("rans");
                    for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                    {
                        for (int j = 0; j < 5; ++j)
                            flow(iCell, j) = 0;
                        flow(iCell, 0) = 1;
                        flow(iCell, 2) = shear * fv.Metrics().GetCellCent(iCell)[0];
                        flow(iCell, 4) = 3;
                        rans(iCell, 0) = .02;
                        rans(iCell, 1) = 1e-4;
                    }
                }
                if (!refresh)
                    CHECK_THROWS(fv.PrepareAuxValues(state, aux));
                fv.PrepareAuxValues(state, aux, gradients, engine, stream);
                const auto read = aux.meanThermodynamics->Read();
                for (I iCell = 0; iCell < fv.Metrics().NumCellProc(); ++iCell)
                {
                    DNDS::Physics::RANS::Point point;
                    point.state << 1, 0, shear * fv.Metrics().GetCellCent(iCell)[0], 0, 3, .02, 1e-4;
                    // Least squares excludes extrapolation faces and uses the
                    // affine differences between neighboring cell means.
                    point.gradient(0, 2) = shear;
                    // Hex P1 nodal wall values: one center node at .5, seven zero.
                    point.wallDistance = .5 / 8;
                    point.molecularViscosity = .001;
                    point.cp = 3.5;
                    const auto transport = equation.RANS().Transport(point);
                    const double expected = std::max(4. / 3. * (.001 + transport.viscosity),
                                                     (.001 * 3.5 / settings.equation.prandtl + transport.conductivity) / 2.5);
                    CHECK(read.View()(iCell, 2) == doctest::Approx(expected).epsilon(2e-11));
                    if (equation.RANS().Kind() != DNDS::Physics::RANS::ModelKind::KOmegaWilcox)
                    {
                        point.gradient.setZero();
                        CHECK(equation.RANS().Transport(point).viscosity > 2 * transport.viscosity);
                    }
                }
                CHECK(std::isfinite(fv.StableStep(state, aux, .5)));
            }
        }
}

TEST_CASE("RANS final thermal increment compression retains Euler whole-vector scaling")
{
    auto mesh = CauchyTest::PeriodicQuads(mpi, 4);
    mesh->BuildNodeWallDist([](auto)
                            { return false; });
    for (const auto *model : {"SA", "KOmegaSST"})
        for (int split = 0; split < 2; ++split)
        {
            auto settings = Settings();
            settings.boundaries.clear();
            settings.numerics.positivity = true;
            auto modelSettings = Equation(settings).RANS().Settings();
            modelSettings.model = model;
            const auto equation = C::EquationSystem::Resolve(settings.equation).WithRANS(modelSettings);
            std::map<std::string, double> initial{{equation.RANS().ComponentNames()[0], .02}};
            if (equation.RANS().ComponentNumber() == 2)
                initial[equation.RANS().ComponentNames()[1]] = .1;
            settings.numerics.ransState.referenceConservative = initial;
            settings.numerics.ransState.referenceConservative["rho"] = 1;
            C::FiniteVolume fv(mesh, settings, equation);
            auto state = State(fv, split);
            fv.InitializeConstant(state, {1, 0, 0, 0, 1}, {}, 0, {}, initial);
            auto delta = C::EquationDofOperations::NewVector(state);
            C::EquationDofOperations::Fill(delta, 0);
            {
                auto write = delta.WriteOwned();
                const auto flow = write.Block("flow"), rans = write.Block("rans");
                for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                {
                    flow(iCell, 4) = -5;
                    for (I j = 0; j < rans.ComponentNumber(); ++j)
                        rans(iCell, j) = .001 * (j + 1);
                }
            }
            R::EagerEngine engine(split ? 2 : 0);
            const auto stream = engine.CreateCPUStream();
            C::NonlinearSolver solver(fv, state, fv.BuildReconstructionState(state), fv.BuildWorkspace(state), engine, stream,
                                      settings, A::ComponentSelection(state.ComponentNumber()));
            const auto report = solver.ApplyCorrection(state, delta);
            REQUIRE(report.second < 1);
            const auto read = state.ReadOwned();
            const auto flow = read.Block("flow"), rans = read.Block("rans");
            for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
            {
                // Infer the actual applied factor from the flow energy, not
                // the implementation's alpha helper or its diagnostic minimum.
                const double factor = (2.5 - flow(iCell, 4)) / 5;
                CHECK(factor > 0);
                CHECK(factor < 1);
                CHECK(flow(iCell, 0) == 1);
                for (I j = 0; j < rans.ComponentNumber(); ++j)
                    CHECK(rans(iCell, j) == doctest::Approx((j ? .1 : .02) + factor * .001 * (j + 1)).epsilon(1e-13));
            }
        }
}

TEST_CASE("P3 thermal reconstruction compression preserves admissible RANS linear coefficients")
{
    auto mesh = CauchyTest::PeriodicQuads(mpi, 4);
    mesh->BuildNodeWallDist([](auto)
                            { return false; });
    for (const auto *model : {"SA", "KOmegaSST"})
        for (int reference = 0; reference < 2; ++reference)
        {
            auto settings = Settings();
            settings.boundaries.clear();
            settings.numerics.reconstruction = "variational";
            settings.numerics.cfv.maxOrder = 3;
            settings.numerics.cfv.intOrder = 4;
            settings.numerics.positivity = true;
            settings.numerics.positivityCompressToMean = !reference;
            auto modelSettings = Equation(settings).RANS().Settings();
            modelSettings.model = model;
            const auto equation = C::EquationSystem::Resolve(settings.equation).WithRANS(modelSettings);
            std::map<std::string, double> initial{{equation.RANS().ComponentNames()[0], .02}};
            if (equation.RANS().ComponentNumber() == 2)
                initial[equation.RANS().ComponentNames()[1]] = .1;
            settings.numerics.ransState.referenceConservative = initial;
            settings.numerics.ransState.referenceConservative["rho"] = 1;
            C::FiniteVolume fv(mesh, settings, equation);
            auto state = State(fv, reference);
            fv.InitializeConstant(state, {1, 0, 0, 0, 1}, {}, 0, {}, initial);
            auto reconstruction = fv.BuildReconstructionState(state);
            auto work = fv.BuildWorkspace(state);
            auto guess = fv.ReconstructionGuess(*reconstruction);
            C::EquationDofOperations::Fill(guess, 0);
            const int modes = fv.PolynomialReconstruction()->NRecDOF();
            {
                auto write = guess.WriteOwned();
                const auto flow = write.Block("flow"), rans = write.Block("rans");
                for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                {
                    flow(iCell, 4 * modes + (reference ? 2 : 0)) = -300;
                    for (int j = 0; j < equation.RANS().ComponentNumber(); ++j)
                        rans(iCell, j * modes) = .0002 * (j + 1);
                }
            }
            const C::EquationDofOperations::Binding unchangedMeans(state), unchangedGuess(guess);
            fv.LimitReconstructionPP(state, *reconstruction, *work);
            CHECK_NOTHROW(unchangedMeans.Check(state, true));
            CHECK_NOTHROW(unchangedGuess.Check(guess, true));
            const auto stats = fv.PositivityReconstructionStats(*work);
            REQUIRE(stats.first > 0);
            REQUIRE(stats.second < 1);
            const auto read = fv.FluxReconstruction(*reconstruction, *work).ReadOwned();
            const auto flow = read.Block("flow"), rans = read.Block("rans");
            for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
            {
                CHECK(std::abs(flow(iCell, 4 * modes + (reference ? 2 : 0))) < 300);
                for (int j = 0; j < equation.RANS().ComponentNumber(); ++j)
                {
                    CHECK(rans(iCell, j * modes) == .0002 * (j + 1));
                    for (int mode = 1; mode < modes; ++mode)
                        CHECK(rans(iCell, j * modes + mode) == 0);
                }
            }
        }
}

TEST_CASE("SA reference-quality failure preserves thermally admissible uncompressed coefficients")
{
#ifndef USE_NS_SA_NUT_REDUCED_ORDER
    auto mesh = CauchyTest::PeriodicQuads(mpi, 4);
    mesh->BuildNodeWallDist([](auto)
                            { return false; });
    for (bool split : {false, true})
    {
        auto settings = Settings();
        settings.boundaries.clear();
        settings.numerics.reconstruction = "variational";
        settings.numerics.cfv.maxOrder = 3;
        settings.numerics.cfv.intOrder = 4;
        settings.numerics.positivity = true;
        settings.numerics.positivityCompressToMean = true;
        settings.numerics.ransState.referenceConservative = {{"rho", 1}, {"rhoNuTilde", .02}};
        C::FiniteVolume fv(mesh, settings, Equation(settings));
        auto state = State(fv, split);
        fv.InitializeConstant(state, {1, 0, 0, 0, 1}, {}, 0, {}, {{"rhoNuTilde", .02}});
        auto reconstruction = fv.BuildReconstructionState(state);
        auto work = fv.BuildWorkspace(state);
        auto guess = fv.ReconstructionGuess(*reconstruction);
        C::EquationDofOperations::Fill(guess, 0);
        const int modes = fv.PolynomialReconstruction()->NRecDOF();
        const I cells = fv.Metrics().NumCell();
        R::Array<I> pointCells(R::RowLayout::Dense(cells, 1));
        R::Array<double> points(R::RowLayout::Dense(cells, 3));
        {
            auto write = guess.WriteOwned();
            const auto flow = write.Block("flow"), scalar = write.Block("rans");
            auto cw = pointCells.Write();
            auto pw = points.Write();
            const auto c = cw.View();
            const auto p = pw.View();
            for (I iCell = 0; iCell < cells; ++iCell)
            {
                flow(iCell, 4 * modes) = .001;
                scalar(iCell, 0) = 1;
                c(iCell, 0) = iCell;
                const auto center = fv.Metrics().GetCellCent(iCell);
                for (int d = 0; d < 3; ++d)
                    p(iCell, d) = center[d] - (d == 0 ? .125 : 0);
            }
        }
        // Independent face-midpoint sample proves reference-quality failure;
        // the build's SA policy still permits the uncompressed polynomial.
        const auto location = state.LocateBlock("rans");
        DNDS::CFV::PolynomialSamplingPlan sampler(*fv.PolynomialReconstruction(), pointCells, points, false);
        R::Array<double> values(R::RowLayout::Dense(cells, I(state.PhysicalField(location.physicalField).Width())));
        sampler.Evaluate(state.PhysicalField(location.physicalField), guess.PhysicalField(location.physicalField), values);
        {
            const auto read = values.Read();
            for (I iCell = 0; iCell < cells; ++iCell)
                REQUIRE(read.View()(iCell, location.firstComponent) < 0);
        }
        fv.LimitReconstructionPP(state, *reconstruction, *work);
        const auto input = guess.ReadOwned(), output = fv.FluxReconstruction(*reconstruction, *work).ReadOwned();
        for (const auto *name : {"flow", "rans"})
        {
            const auto a = input.Block(name), b = output.Block(name);
            for (I iCell = 0; iCell < cells; ++iCell)
                for (I j = 0; j < a.ComponentNumber(); ++j)
                    CHECK(a(iCell, j) == b(iCell, j));
        }
        CHECK(fv.PositivityReconstructionStats(*work) == std::make_pair(I(0), 1.));
    }
#endif
}

TEST_CASE("RANS reconstruction PP preserves flow and scalar polynomials independently")
{
    auto mesh = CauchyTest::PeriodicQuads(mpi, 4);
    mesh->BuildNodeWallDist([](auto)
                            { return false; });
    for (const auto *modelName : {"SA", "KOmegaSST"})
        for (int scenario = 0; scenario < 3; ++scenario)
            for (int reference = 0; reference < 2; ++reference)
            {
                auto settings = Settings();
                settings.boundaries.clear();
                settings.numerics.reconstruction = "variational";
                settings.numerics.cfv.maxOrder = 3;
                settings.numerics.cfv.intOrder = 4;
                settings.numerics.positivity = true;
                settings.numerics.positivityCompressToMean = !reference;
                settings.numerics.ransState.referenceConservative = std::string(modelName) == "SA" ? std::map<std::string, double>{{"rho", .5}, {"rhoNuTilde", .02}} : std::map<std::string, double>{{"rho", .5}, {"rhoK", .02}, {"rhoOmega", .1}};
                auto model = Equation(settings).RANS().Settings();
                model.model = modelName;
                const auto equation = C::EquationSystem::Resolve(settings.equation).WithRANS(model);
                C::FiniteVolume fv(mesh, settings, equation);
                auto state = State(fv, reference);
                const bool sa = std::string(modelName) == "SA";
                const double scalarMean = scenario == 1 ? 1e-30 : .02;
                const std::map<std::string, double> initial = sa ? std::map<std::string, double>{{"rhoNuTilde", scalarMean}} : std::map<std::string, double>{{"rhoK", scalarMean}, {"rhoOmega", scalarMean * 5}};
                fv.InitializeConstant(state, {1, 0, 0, 0, 1}, {}, 0, {}, initial);
                auto reconstruction = fv.BuildReconstructionState(state);
                auto work = fv.BuildWorkspace(state);
                auto guess = fv.ReconstructionGuess(*reconstruction);
                C::EquationDofOperations::Fill(guess, 0);
                const int modes = fv.PolynomialReconstruction()->NRecDOF();
                const I cells = fv.Metrics().NumCell();
                {
                    auto write = guess.WriteOwned();
                    const auto flow = write.Block("flow"), rans = write.Block("rans");
                    for (I iCell = 0; iCell < cells; ++iCell)
                    {
                        flow(iCell, 4 * modes) = scenario == 2 ? 1000 : .001;
                        flow(iCell, 4 * modes + 2) = .002;
                        rans(iCell, 0) = scenario == 0 ? 1 : scenario == 2 ? .001
                                                                           : 0;
                        if (!sa)
                            rans(iCell, modes) = scenario == 1 ? 0 : .001;
                    }
                }
                // Linear scalar extrema occur at these face midpoints. This gives an
                // independent mean-based theta, without calling the policy under test.
                R::Array<I> pointCells(R::RowLayout::Dense(4 * cells, 1));
                R::Array<double> points(R::RowLayout::Dense(4 * cells, 3));
                {
                    auto cw = pointCells.Write();
                    auto pw = points.Write();
                    const auto c = cw.View();
                    const auto p = pw.View();
                    for (I iCell = 0; iCell < cells; ++iCell)
                        for (int side = 0; side < 4; ++side)
                        {
                            const auto center = fv.Metrics().GetCellCent(iCell);
                            const I q = 4 * iCell + side;
                            c(q, 0) = iCell;
                            for (int d = 0; d < 3; ++d)
                                p(q, d) = center[d] + (d == side / 2 ? (side % 2 ? .125 : -.125) : 0);
                        }
                }
                const auto location = state.LocateBlock("rans");
                DNDS::CFV::PolynomialSamplingPlan sampler(*fv.PolynomialReconstruction(), pointCells, points, false);
                R::Array<double> values(R::RowLayout::Dense(4 * cells, I(state.PhysicalField(location.physicalField).Width())));
                sampler.Evaluate(state.PhysicalField(location.physicalField), guess.PhysicalField(location.physicalField), values);
                std::vector<double> expected(size_t(cells), 1);
                {
                    const auto read = values.Read();
                    const auto v = read.View();
                    for (I iCell = 0; iCell < cells; ++iCell)
                    {
                        double minimum = scalarMean;
                        for (int side = 0; side < 4; ++side)
                            minimum = std::min(minimum, v(4 * iCell + side, location.firstComponent));
                        if (scenario == 0)
                        {
                            REQUIRE(minimum < 0);
                            expected[iCell] = .9 * scalarMean / (scalarMean - minimum + DNDS::verySmallReal);
#ifndef USE_NS_SA_NUT_REDUCED_ORDER
                            if (sa)
                                expected[iCell] = 1;
#endif
                        }
                    }
                }
                const C::EquationDofOperations::Binding meanBefore(state), guessBefore(guess);
                fv.LimitReconstructionPP(state, *reconstruction, *work);
                CHECK_NOTHROW(meanBefore.Check(state, true));
                CHECK_NOTHROW(guessBefore.Check(guess, true));
                if (scenario != 2)
                    CHECK(fv.PositivityReconstructionStats(*work).first == 0);
                const auto read = fv.FluxReconstruction(*reconstruction, *work).ReadOwned();
                const auto flow = read.Block("flow"), rans = read.Block("rans");
                for (I iCell = 0; iCell < cells; ++iCell)
                {
                    if (scenario == 2)
                        CHECK(flow(iCell, 4 * modes) != 1000);
                    else
                    {
                        CHECK(flow(iCell, 4 * modes) == .001);
                        CHECK(flow(iCell, 4 * modes + 2) == .002);
                    }
                    const double initialScalar = scenario == 0 ? 1 : scenario == 2 ? .001
                                                                                   : 0;
                    CHECK(rans(iCell, 0) == doctest::Approx(initialScalar * expected[iCell]).epsilon(2e-12));
                    if (!sa)
                        CHECK(rans(iCell, modes) == doctest::Approx((scenario == 1 ? 0 : .001) * expected[iCell]).epsilon(2e-12));
                    for (int mode = 1; mode < modes; ++mode)
                    {
                        CHECK(rans(iCell, mode) == 0);
                        if (!sa)
                            CHECK(rans(iCell, modes + mode) == 0);
                    }
                }
            }
}

TEST_CASE("SA implicit updates repair scalars after flow compression without unfreezing masked components")
{
    auto mesh = CauchyTest::PeriodicQuads(mpi, 4);
    mesh->BuildNodeWallDist([](auto)
                            { return false; });
    for (int variant = 0; variant < 2; ++variant)
    {
        auto settings = Settings();
        settings.boundaries.clear();
        settings.numerics.positivity = variant;
        CAPTURE(variant);
        settings.numerics.ransState.saUpperLimit = .05;
        settings.numerics.ransState.referenceConservative = {{"rho", 1}, {"rhoNuTilde", .02}};
        C::FiniteVolume fv(mesh, settings, Equation(settings));
        auto state = State(fv, variant);
        // Rest state isolates density compression from the kinetic-energy
        // constraint when the proposed density crosses zero.
        fv.InitializeConstant(state, {1, 0, 0, 0, 1}, {}, 0, {}, {{"rhoNuTilde", .02}});
        auto delta = C::EquationDofOperations::NewVector(state);
        R::EagerEngine engine(variant ? 2 : 0);
        const auto stream = engine.CreateCPUStream();
        C::NonlinearSolver solver(fv, state, fv.BuildReconstructionState(state), fv.BuildWorkspace(state), engine, stream, settings, A::ComponentSelection(6));
        C::EquationDofOperations::Fill(delta, 0);
        {
            auto write = delta.WriteOwned();
            const auto sa = write.Block("rans");
            for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                sa(iCell, 0) = -.04;
        }
        solver.ApplyCorrection(state, delta);
        {
            const auto read = state.ReadOwned();
            const auto sa = read.Block("rans"), flow = read.Block("flow");
#ifdef USE_NS_SA_ALLOW_NEGATIVE_MEAN
            const double expected = -.02;
#else
            const double expected = std::max(1e-6, .02 * std::exp(-.04 / (.02 + 1e-6)));
#endif
            for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
            {
                CHECK(sa(iCell, 0) == doctest::Approx(expected));
                CHECK(flow(iCell, 0) == 1);
                CHECK(flow(iCell, 4) == doctest::Approx(2.5));
            }
        }
        C::EquationDofOperations::Fill(delta, 0);
        {
            auto write = delta.WriteOwned();
            const auto flow = write.Block("flow"), sa = write.Block("rans");
            for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
            {
                flow(iCell, 0) = variant ? -1.01 : -.1;
                sa(iCell, 0) = 1;
            }
        }
        const auto report = solver.ApplyCorrection(state, delta);
        CAPTURE(report.second);
        if (variant)
            CHECK(report.second < 1);
        {
            const auto read = state.ReadOwned();
            const auto sa = read.Block("rans"), flow = read.Block("flow");
            for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                CHECK(sa(iCell, 0) == doctest::Approx(.05 * flow(iCell, 0)));
        }
        // Density-only correction must not silently lower a frozen SA value.
        C::EquationDofOperations::Fill(delta, 0);
        {
            const auto read = state.ReadOwned();
            auto write = delta.WriteOwned();
            const auto flow = read.Block("flow");
            const auto change = write.Block("flow");
            for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                change(iCell, 0) = mpi.rank == 0 ? -.01 * flow(iCell, 0) : 0;
        }
        const C::EquationDofOperations::Binding before(state);
        CHECK_THROWS(solver.ApplyCorrection(state, delta, 1, {0}));
        CHECK_NOTHROW(before.Check(state, true));
        C::EquationDofOperations::Fill(delta, 0);
        {
            auto write = delta.WriteOwned();
            const auto sa = write.Block("rans");
            for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                sa(iCell, 0) = -std::numeric_limits<double>::infinity();
        }
        CHECK_THROWS(solver.ApplyCorrection(state, delta));
        CHECK_NOTHROW(before.Check(state, true));
    }
}

TEST_CASE("RANS nonlinear stages recover a manufactured viscous source balance")
{
    auto mesh = CFVTest::CartesianHexes(mpi, 2);
    mesh->BuildNodeWallDist([](auto zone)
                            { return zone == 7; });
    for (const auto *model : {"SA", "KOmegaWilcox", "KOmegaSST", "RealizableKE"})
        for (int variant = 0; variant < 2; ++variant)
        {
            auto settings = Settings();
            settings.mesh.dimension = 3;
            settings.numerics.positivity = true;
            settings.execution.overlap = variant;
            settings.implicit.collectiveChecks = variant;
            settings.implicit.diagonal = "block";
            settings.implicit.jacobianAction = variant ? "semiMatrixFree" : "assembled";
            settings.implicit.linear.method = "gmres";
            settings.implicit.linear.preconditioner = variant ? "sgs" : "ilu";
            settings.implicit.linear.relativeTolerance = 1e-5;
            settings.implicit.absoluteTolerance = 1e-11;
            auto modelSettings = Equation(settings).RANS().Settings();
            modelSettings.model = model;
            const auto equation = C::EquationSystem::Resolve(settings.equation).WithRANS(modelSettings);
            const auto &rans = equation.RANS();
            std::map<std::string, double> initial{{rans.ComponentNames()[0], .02}};
            if (rans.ComponentNumber() == 2)
                initial[rans.ComponentNames()[1]] = .1;
            settings.numerics.ransState.referenceConservative = initial;
            settings.numerics.ransState.referenceConservative["rho"] = 1;
            C::FiniteVolume fv(mesh, settings, equation);
            auto target = State(fv, variant);
            fv.InitializeConstant(target, {1, 0, 0, 0, 1}, {}, 0, {}, initial);
            auto state = C::EquationDofOperations::NewVector(target);
            auto source = C::EquationDofOperations::NewVector(target);
            auto rhs = C::EquationDofOperations::NewVector(target);
            C::EquationDofOperations::Copy(state, target);
            R::EagerEngine engine(variant ? 2 : 0);
            const auto stream = engine.CreateCPUStream();
            auto targetReconstruction = fv.BuildReconstructionState(target);
            auto targetWork = fv.BuildWorkspace(target);
            fv.Evaluate(target, rhs, *targetReconstruction, *targetWork, engine, stream);
            {
                const auto read = target.ReadOwned(), rhsRead = rhs.ReadOwned();
                auto write = source.WriteOwned(), stateWrite = state.WriteOwned();
                for (const auto *block : {"flow", "rans"})
                {
                    const auto u = read.Block(block), r = rhsRead.Block(block);
                    const auto b = write.Block(block), trial = stateWrite.Block(block);
                    for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                        for (I j = 0; j < u.ComponentNumber(); ++j)
                        {
                            b(iCell, j) = 20 * u(iCell, j) - r(iCell, j) / fv.Metrics().GetCellVol(iCell);
                            trial(iCell, j) *= 1 + .005 * std::sin(fv.Metrics().Cells().LocalToGlobal(iCell) + 2 * j + 1);
                        }
                }
            }
            C::NonlinearSolver solver(fv, state, fv.BuildReconstructionState(state), fv.BuildWorkspace(state), engine, stream, settings, A::ComponentSelection(state.ComponentNumber()));
            const auto report = solver.Solve(state, source, 20, 1, 0);
            CAPTURE(variant);
            CAPTURE(model);
            CAPTURE(report.iterations);
            CAPTURE(report.residualTargetRatio);
            REQUIRE(report.converged);
            CHECK(report.linearIterations > 0);
            for (int j = 0; j < rans.ComponentNumber(); ++j)
                CHECK(report.residual[5 + j] < 1e-8);
            const auto actual = state.ReadOwned(), expected = target.ReadOwned();
            for (const auto *block : {"flow", "rans"})
            {
                const auto a = actual.Block(block), b = expected.Block(block);
                for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                    for (I j = 0; j < a.ComponentNumber(); ++j)
                        CHECK(std::abs(a(iCell, j) - b(iCell, j)) <= 2e-10 + 2e-8 * std::abs(b(iCell, j)));
            }
        }
}

TEST_CASE("SA cached corrections retain pre-RHS auxiliary publication across CPU launchers")
{
    auto mesh = CauchyTest::PeriodicQuads(mpi, 8);
    mesh->BuildNodeWallDist([](auto)
                            { return false; });
    for (const std::string sourceMode : {"center", "rhsQuadrature"})
        for (int workers : {0, 2})
        {
            auto settings = Settings();
            settings.boundaries.clear();
            settings.execution.overlap = bool(workers);
            settings.numerics.reconstruction = "variational";
            settings.numerics.cfv.maxOrder = 3;
            settings.numerics.reconstructionIterations = 1;
            settings.numerics.flux = "Roe_M1";
            settings.numerics.ransState.referenceConservative = {{"rho", 1}, {"rhoNuTilde", .02}};
            CAPTURE(sourceMode);
            settings.implicit.sourceJacobianMode = sourceMode;
            settings.implicit.pseudoCFL = .1;
            settings.implicit.linear.method = "ilu";
            settings.implicit.linear.stopping = "fixedCount";
            settings.implicit.linear.iterations = 2;
            settings.implicit.diagonal = "block";
            C::FiniteVolume fv(mesh, settings, Equation(settings));
            // Exercise ordered coupled-AoS nonlinear rows against the generic
            // permuted/split layouts, with identical physical states and controls.
            auto direct = C::EquationDofs::Coupled(fv.Equation().Schema(), fv.Metrics().BuildField(6));
            auto cached = State(fv, workers ? 1 : 0);
            Fill(direct, fv, true);
            C::EquationDofOperations::Copy(cached, direct);
            auto source = C::EquationDofOperations::NewVector(direct);
            auto rate = C::EquationDofOperations::NewVector(cached);
            C::EquationDofOperations::Fill(source, 0.);
            R::EagerEngine engine(workers);
            const auto stream = engine.CreateCPUStream();
            C::NonlinearSolver a(fv, direct, fv.BuildReconstructionState(direct), fv.BuildWorkspace(direct), engine, stream, settings, A::ComponentSelection(6));
            auto sharedWorkspace = fv.BuildWorkspace(cached);
            C::NonlinearSolver b(fv, cached, fv.BuildReconstructionState(cached), sharedWorkspace, engine, stream, settings, A::ComponentSelection(6));
            CHECK_THROWS_WITH(b.PreparedAuxValues(), doctest::Contains("not been prepared"));
            auto record = b.BuildSourceDerivative(cached);
            REQUIRE(bool(record) == (settings.implicit.sourceJacobianMode == "rhsQuadrature"));
            DNDS::OptionalRef<R::Array<DNDS::real>> derivative;
            if (record)
                derivative.Emplace(*record);
            b.EvaluateRate(cached, rate, .2, derivative);
            fv.ValidateAuxValues(cached, b.PreparedAuxValues(), .2);
            const auto meanVersion = b.PreparedAuxValues().meanThermodynamics->Version();
            const auto faceVersion = b.PreparedAuxValues().faceSpectralRadius->Version();
            const auto sumVersion = b.PreparedAuxValues().cellSpectralSum->Owned().Version();
            const auto oldOwnedVersion = cached.PhysicalField(0).Owned().Version();
            // A second coupled stage uses the same FV scratch, with a different
            // shear and scalar field. The first stage still owns its original
            // rate/auxiliary publication. Its correction must recover its own
            // centered gradient without overwriting those signals.
            auto other = C::EquationDofOperations::NewVector(cached);
            C::EquationDofOperations::Copy(other, cached);
            {
                auto write = other.WriteOwned();
                const auto flow = write.Block("flow");
                for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                    flow(iCell, 2) += .1 * std::sin(6.283185307179586 * fv.Metrics().GetCellCent(iCell)[0]);
            }
            auto otherReconstruction = fv.BuildReconstructionState(other);
            auto otherRate = C::EquationDofOperations::NewVector(other);
            fv.Evaluate(other, otherRate, *otherReconstruction, *sharedWorkspace, engine, stream, .3);
            const auto fresh = a.CorrectOnce(direct, source, 0., 1., .2);
            const auto reused = b.CorrectOnce(cached, source, 0., 1., .2, 0, {}, std::cref(rate), derivative);
            CHECK(fresh.linearIterations == reused.linearIterations);
            CHECK(cached.PhysicalField(0).Owned().Version() > oldOwnedVersion);
            CHECK(b.PreparedAuxValues().meanThermodynamics->Version() == meanVersion);
            CHECK(b.PreparedAuxValues().faceSpectralRadius->Version() == faceVersion);
            CHECK(b.PreparedAuxValues().cellSpectralSum->Owned().Version() == sumVersion);
            const auto x = direct.ReadOwned(), y = cached.ReadOwned();
            const auto xl = x.ComponentLayout(), yl = y.ComponentLayout();
            const auto xv = xl.View(), yv = yl.View();
            for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                for (I j = 0; j < 6; ++j)
                    CHECK(xv(iCell, j) == doctest::Approx(yv(iCell, j)).epsilon(2e-10).scale(1e-12));
        }
}

TEST_CASE("P0 jump-only face viscosity retains physical gradients in the SA volume source")
{
    auto mesh = CFVTest::CartesianHexes(mpi, 4);
    mesh->BuildNodeWallDist([](auto zone)
                            { return zone == 7; });
    for (const auto *reconstruction : {"gradient", "constant"})
    {
        CAPTURE(reconstruction);
        auto settings = Settings();
        settings.mesh.dimension = 3;
        settings.numerics.reconstruction = reconstruction;
        settings.numerics.gradient = "leastSquares";
        settings.numerics.firstOrderConvection = true;
        settings.numerics.cfv.maxOrder = 1;
        settings.numerics.wallDistanceFloor = 2;
        const auto equation = Equation(settings);
        C::FiniteVolume fv(mesh, settings, equation);
        const auto metricsRead = fv.Metrics().AcquireRead();
        const auto metric = metricsRead.HostView();
        auto state = C::EquationDofs::Coupled(equation.Schema(), fv.Metrics().BuildField(R::RowLayout::ColMajor(0, 6, {8, 1})));
        auto combined = C::EquationDofOperations::NewVector(state), sourceOnly = C::EquationDofOperations::NewVector(state);
        constexpr double shear = .2, nu = .02;
        {
            auto write = state.WriteOwned();
            const auto flow = write.Block("flow"), rans = write.Block("rans");
            for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
            {
                const auto point = metric.GetCellBary(iCell);
                const auto value = equation.Gas().Conservative({1, shear * point[1], 0, 0, 1});
                for (int j = 0; j < 5; ++j)
                    flow(iCell, j) = value[j];
                rans(iCell, 0) = nu;
            }
        }
        auto reconstructionState = fv.BuildReconstructionState(state);
        auto workspace = fv.BuildWorkspace(state);
        R::EagerEngine engine;
        const auto stream = engine.CreateCPUStream();
        fv.Evaluate(state, combined, *reconstructionState, *workspace, engine, stream);
        C::EquationDofOperations::Fill(sourceOnly, 0.);
        fv.AddSource(state, sourceOnly, *reconstructionState, *workspace);
        auto auxiliary = fv.BuildAuxiliaryValues({true, true});
        fv.PrepareCorrectionAux(state, *reconstructionState, *workspace, auxiliary, engine, stream, 0);
        R::Array<double> tau(R::RowLayout::Dense(fv.Metrics().NumCell(), 1));
        {
            auto write = tau.Write();
            for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                write.View()(iCell, 0) = 2;
        }
        auto matrix = fv.BuildLinearProblem(state, C::DiagonalStorage::Block);
        fv.PrepareJacobian(state, auxiliary, tau, *matrix, {3, .7, false}, 0, {},
                           C::FiniteVolume::JacobianContext{*reconstructionState, *workspace});
        const auto diagonalRead = matrix->Diagonal().Read();
        const auto diagonal = diagonalRead.View<R::TableRows>();
        const auto read = sourceOnly.ReadOwned();
        const auto observed = read.Block("rans");
        int checked = 0;
        for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
        {
            const auto x = metric.GetCellBary(iCell);
            if (x.minCoeff() <= .25 || x.maxCoeff() >= .75)
                continue;
            DNDS::Physics::RANS::Point point;
            const auto value = equation.Gas().Conservative({1, shear * x[1], 0, 0, 1});
            for (int j = 0; j < 5; ++j)
                point.state[j] = value[j];
            point.state[5] = nu;
            point.gradient.setZero();
            point.gradient(1, 1) = shear;
            point.gradient(1, 4) = shear * shear * x[1];
            point.wallDistance = 2;
            point.cellLength = .25;
            point.molecularViscosity = settings.equation.viscosity;
            const auto expected = equation.RANS().Source(point)[0] / 64;
            const auto destruction = equation.RANS().ImplicitSourceDiagonal(point)[0];
            // Flow and SA have the same scalar face diagonal here. Subtraction
            // isolates the mean-state source matrix without copying its oracle
            // from the implementation's gradient preparation or scratch arrays.
            CHECK(diagonal(iCell, 35) - diagonal(iCell, 0) == doctest::Approx(.7 * destruction / 64).epsilon(2e-10).scale(1e-12));
            point.gradient.setZero();
            const auto withoutGradient = equation.RANS().Source(point)[0] / 64;
            CHECK(std::abs(expected - withoutGradient) > 1e-10);
            CHECK(observed(iCell, 0) == doctest::Approx(expected).epsilon(2e-10).scale(1e-12));
            ++checked;
        }
        MPI_Allreduce(MPI_IN_PLACE, &checked, 1, MPI_INT, MPI_SUM, mpi.comm);
        CHECK(checked == 8);
    }
}

#ifdef DNDS_USE_CANTERA
TEST_CASE("Active RANS + Cantera reacting FV evaluates nonzero chemical and turbulence sources with finite Jacobian")
{
    auto mesh = CFVTest::CartesianHexes(mpi, 2);
    mesh->BuildNodeWallDist([](auto zone)
                            { return zone == 7; });
    auto settings = Settings();
    settings.mesh.dimension = 3;
    settings.equation.eos = "idealGasMixture";
    settings.equation.transport = "NewtonianFourier";
    settings.equation.source = "chemical";
    settings.equation.viscosity = 0;
    settings.equation.mixture.mechanismFile = "h2o2.yaml";
    settings.equation.mixture.rho0 = 1.0;
    settings.equation.mixture.U0 = 1.0;
    settings.equation.mixture.L0 = 1.0;
    settings.equation.mixture.T0 = 1.0;
    settings.equation.rans.model = "SA";
    settings.boundaries["7"].kind = "noSlipWall";
    settings.boundaries["7"].temperature = 1400.0;
    settings.numerics.reconstruction = "gradient";
    settings.numerics.cfv.maxOrder = 1;
    settings.implicit.diagonal = "block";
    settings.implicit.sourceJacobianMode = "rhsQuadrature";
    auto setup = C::PhysicsResources::Resolve(settings.equation);
    const auto &equation = setup.equation;
    const int nSpec = equation.Mixture().SpeciesNumber();
    const int nIndep = nSpec - 1;
    const I width = I(equation.Schema().LogicalComponents().size());
    REQUIRE(width == 5 + nIndep + 1);
    C::FiniteVolume fv(mesh, settings, equation);
    auto state = C::EquationDofs::Coupled(equation.Schema(), fv.Metrics().BuildField(width));
    auto residual = C::EquationDofOperations::NewVector(state);
    auto sourceOnly = C::EquationDofOperations::NewVector(state);
    {
        auto lease = setup.workers->Acquire();
        auto &chem = lease.Source();
        std::vector<double> Y(size_t(nSpec), 1e-6);
        const auto &names = equation.Mixture().SpeciesNames();
        for (int k = 0; k < nSpec; ++k)
        {
            if (names[size_t(k)] == "H2")
                Y[size_t(k)] = 0.025;
            else if (names[size_t(k)] == "O2")
                Y[size_t(k)] = 0.20;
            else if (names[size_t(k)] == "AR" || names[size_t(k)] == "N2")
                Y[size_t(k)] = 0.77;
        }
        double sumY = 0;
        for (double v : Y)
            sumY += v;
        for (double &v : Y)
            v /= sumY;
        const DNDS::Physics::Chemistry::ConstSpeciesBufferView yView{Y.data(), nSpec};
        const auto mRead = fv.Metrics().AcquireRead();
        const auto metric = mRead.HostView();
        auto write = state.WriteOwned();
        const auto flow = write.Block("flow");
        const auto species = write.Block("species");
        const auto rans = write.Block("rans");
        for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
        {
            const auto pt = metric.GetCellBary(iCell);
            const double T = 1600.0 + 20.0 * pt[0];
            const double p = 101325.0;
            const double rho = p / (chem.mixtureR(yView) * T);
            const double vx = 10.0 + 5.0 * pt[1];
            const double eInt = chem.mixtureIntEnergy(T, yView, p);
            flow(iCell, 0) = rho;
            flow(iCell, 1) = rho * vx;
            flow(iCell, 2) = 0.0;
            flow(iCell, 3) = 0.0;
            flow(iCell, 4) = rho * (eInt + 0.5 * vx * vx);
            for (int k = 0; k < nIndep; ++k)
                species(iCell, k) = rho * Y[size_t(k)];
            rans(iCell, 0) = 1e-4 * rho;
        }
    }
    auto recState = fv.BuildReconstructionState(state);
    auto work = fv.BuildWorkspace(state, setup.workers);
    R::EagerEngine engine;
    const auto stream = engine.CreateCPUStream();
    fv.Evaluate(state, residual, *recState, *work, engine, stream);
    C::EquationDofOperations::Fill(sourceOnly, 0.0);
    fv.AddSource(state, sourceOnly, *recState, *work);
    {
        const auto resR = residual.ReadOwned();
        const auto srcR = sourceOnly.ReadOwned();
        double specSrcNorm = 0.0, ransSrcNorm = 0.0;
        for (I iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
        {
            for (int j = 0; j < 5; ++j)
                CHECK(std::isfinite(resR.Block("flow")(iCell, j)));
            for (int k = 0; k < nIndep; ++k)
            {
                const double s = srcR.Block("species")(iCell, k);
                CHECK(std::isfinite(s));
                specSrcNorm += s * s;
            }
            const double r = srcR.Block("rans")(iCell, 0);
            CHECK(std::isfinite(r));
            ransSrcNorm += r * r;
        }
        specSrcNorm = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(specSrcNorm, mpi.comm);
        ransSrcNorm = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(ransSrcNorm, mpi.comm);
        CHECK(specSrcNorm > 0.0);
        CHECK(ransSrcNorm > 0.0);
    }
}
#endif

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
