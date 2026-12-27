#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Cauchy/Implicit/CPU/JacobianKernels.hpp"
#include "Cauchy/Implicit/CPU/ACMJacobianKernels.hpp"
#include "Cauchy/Boundary/ACMBoundary.hpp"
#include "Cauchy/Physics/PhysicalFlux.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "../CFV/ReconstructionFixture.hpp"
#include "../CFV/RotatedSectorFixture.hpp"
#include "CartesianFixture.hpp"

namespace C = DNDS::Cauchy;
namespace R = DNDS::Runtime;
static DNDS::MPIInfo mpi;

TEST_CASE("ACM boundary rejects extra transported components in a mechanical block")
{
    const C::ACM::Parameters physics{};
    const std::array<DNDS::real, 3> normal{1, 0, 0}, wall{};
    const std::array<DNDS::real, 4> inside{1, 0, 0, 1};
    std::array<DNDS::real, 6> prescribed{};
    std::array<DNDS::real, 4> result{};
    CHECK_FALSE(C::ACM::Exterior(physics, C::BoundaryKind::Farfield, inside, prescribed, wall, normal, result, 5));
    CHECK(result[0] == 0);
    CHECK(C::ACM::Exterior(physics, C::BoundaryKind::NoSlipWall, inside, prescribed, wall, normal, result, 4));
    CHECK(result[0] == -1);
}

namespace
{
    C::EquationDofs Bind(const C::FiniteVolume &fv, const DNDS::CFV::FVField &field)
    {
        return C::EquationDofs::Coupled(fv.Equation().Schema(), field);
    }
    void InitializeFlow(const C::FiniteVolume &fv, DNDS::CFV::FVField &field,
                        const C::FlowProfileSettings &profile, const C::FlowState &primitive)
    {
        auto state = Bind(fv, field);
        fv.Initialize(state, profile, primitive);
    }
}

TEST_CASE("ACM temporal Jacobian distinguishes pressure pseudo mass from differential physical mass")
{
    const std::array<double, 6> q{2, -1, 0.5, -12, 0.2, 0.9};
    Eigen::Matrix<double, 6, 6> block;
    C::ACM::FillACMTemporalBlock<6>(q, 3., 4., 7., 0.5, 2., block);
    for (int j = 0; j < 6; ++j)
        for (int i = 0; i < 6; ++i)
        {
            double expected = i == j ? 33. : 0.;
            if (j == 3)
                expected = i < 3 ? 9 * q[i] : i == 3 ? 6.
                                                     : 6 * q[i];
            CHECK(block(i, j) == doctest::Approx(expected));
        }
    C::ACM::FillACMTemporalBlock<6>(q, 3., 4., 0., 0.5, 2., block);
    CHECK(block(3, 3) == 6.);
    CHECK(block(4, 3) == 0.);
    CHECK(block(5, 5) == 12.);
}

TEST_CASE("ACM Euler scalar wall mode adds only the prepared spectral diagonal" * doctest::test_suite("rank-local"))
{
    auto mesh = CFVTest::CartesianHexes(mpi, 1);
    C::DomainSettings settings;
    settings.mesh.dimension = 3;
    settings.equation.system = "incompressibleACM";
    settings.equation.eos = "none";
    settings.equation.transport = "Newtonian";
    settings.equation.viscosity = .015;
    settings.equation.acmBeta2 = 4;
    settings.numerics.reconstruction = "constant";
    settings.numerics.viscousGradient = "polynomial";
    settings.numerics.flux = "Roe";
    settings.boundaries["7"].kind = "noSlipWall";
    C::FiniteVolume fv(mesh, settings, C::EquationSystem::Resolve(settings.equation));
    auto state = Bind(fv, fv.Metrics().BuildField(4));
    {
        auto write = state.WriteOwned();
        for (int j = 0; j < 4; ++j)
            write.Block("flow")(0, j) = j == 3 ? 1 : 0;
    }
    C::AuxiliaryRequest auxRequest;
    auxRequest.faceSpectralRadius = true;
    auto auxiliary = fv.BuildAuxiliaryValues(auxRequest);
    fv.PrepareAuxValues(state, auxiliary);
    R::Array<double> inverseTau(R::RowLayout::Dense(1, 1));
    inverseTau.Write().View()(0, 0) = 2;
    auto matrix = fv.BuildLinearProblem(state, C::DiagonalStorage::Block, C::OffDiagonalStorage::Assembled);

    C::JacobianPreparation controls;
    controls.physicalMass = 5;
    controls.residualScale = .7;
    fv.PrepareJacobian(state, auxiliary, inverseTau, *matrix, controls);
    const double pressurePseudoMass = .5;
    CHECK(matrix->Diagonal().Read().View()(0, 15) == doctest::Approx(pressurePseudoMass));

    controls.scalarBoundaryDerivative = false;
    fv.PrepareJacobian(state, auxiliary, inverseTau, *matrix, controls);
    const auto radiusRead = auxiliary.faceSpectralRadius->Read();
    const auto radius = radiusRead.View();
    REQUIRE(radius.RowCount() == 6);
    // The unit cube has six unit-area walls and one unit-volume cell.
    double spectral = 0;
    for (DNDS::index face = 0; face < radius.RowCount(); ++face)
        spectral += .5 * controls.residualScale * (radius(face, 0) + radius(face, 1));
    CHECK(spectral > 0);
    const auto diagonal = matrix->Diagonal().Read();
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 4; ++i)
        {
            const double expected = i == j ? spectral + (i == 3 ? pressurePseudoMass : 7.) : 0.;
            CHECK(diagonal.View()(0, i + 4 * j) == doctest::Approx(expected));
        }
}

TEST_CASE("Scheme A characteristic action reproduces the differentiated mechanical flux")
{
    C::ACM::Parameters parameters;
    parameters.alpha = .8;
    parameters.beta2 = 3;
    const std::array<double, 4> state{1.3, -.4, .7, -2};
    const std::array<double, 3> normal{.6, .8, 0};
    const double direction[4]{-.1, .3, .5, -.6};
    struct Identity
    {
        double operator()(double x) const { return x; }
        double Divided(double, double) const { return 1; }
    };
    double primal[4]{};
    C::ACM::ApplyWaveFunction(parameters, state, normal, direction, Identity{}, primal);
    const double un = .6 * state[0] + .8 * state[1], dun = .6 * direction[0] + .8 * direction[1];
    CHECK(primal[3] == doctest::Approx(parameters.beta2 * dun));
    for (int d = 0; d < 3; ++d)
        CHECK(primal[d] == doctest::Approx(un * direction[d] - parameters.alpha * state[d] * dun + normal[d] * direction[3]));
    const double gridNormal = .71;
    C::ACM::ApplyWaveFunction(parameters, state, normal, direction, Identity{}, primal, gridNormal);
    for (int row = 0; row < 4; ++row)
    {
        double gammaAction = 0, fluxAction = 0;
        for (int col = 0; col < 4; ++col)
        {
            gammaAction += C::ACM::GammaEntry(parameters, state, row, col) * primal[col];
            fluxAction += C::ACM::FluxJacobianEntry(state, normal, row, col, gridNormal) * direction[col];
        }
        CHECK(gammaAction == doctest::Approx(fluxAction));
    }
    // Every conserved face flux must cancel when neighboring cells exchange
    // left/right conventions, including the passive transport by continuity flux.
    const std::array<double, 6> left{1, .1, -.6, -2, .01, 4}, right{.75, -.3, .2, -.4, .2, 1.5};
    const std::array<double, 3> reverse{-.6, -.8, 0};
    for (bool roe : {false, true})
    {
        parameters.roe = roe;
        std::array<double, 6> a{}, b{};
        C::ACM::NumericalFlux(parameters, left, right, normal, a, 6, gridNormal);
        C::ACM::NumericalFlux(parameters, right, left, reverse, b, 6, -gridNormal);
        for (int j = 0; j < 6; ++j)
            CHECK(a[j] == doctest::Approx(-b[j]).epsilon(1e-13));
    }
}

TEST_CASE("ACM passive scalar columns agree with full flux differences and analytic convection diffusion")
{
    const auto check = [](auto width)
    {
        constexpr int Cn = decltype(width)::value;
        using State = std::array<double, Cn>;
        for (bool roe : {false, true})
            for (int seed = 0; seed < 12; ++seed)
            {
                CAPTURE(Cn);
                CAPTURE(roe);
                CAPTURE(seed);
                C::ACM::Parameters parameters;
                parameters.roe = roe;
                parameters.alpha = .2;
                parameters.beta2 = 3;
                parameters.entropyFix = .1;
                const std::array<double, 3> normal{.6, 0, .8};
                State left{}, right{};
                for (int j = 0; j < Cn; ++j)
                {
                    left[j] = .2 + .11 * std::sin(.3 * (j + 1) * (seed + 1));
                    right[j] = -.1 + .19 * std::cos(.7 * (j + 1) * (seed + 1));
                }
                const double grid = -.4 + .08 * seed, viscous = .017, weight = .73;
                Eigen::Matrix<double, Cn, Cn> a = Eigen::Matrix<double, Cn, Cn>::Zero(), b = a;
                REQUIRE(C::ACM::AddACMScalarColumns<Cn>(parameters, left, right, normal, grid, viscous, weight, a, b));
                State flux{};
                C::ACM::NumericalFlux(parameters, left, right, normal, flux, Cn, grid);
                const double transport = flux[3] - grid;
                const auto evaluate = [&](const State &l, const State &r)
                {
                    State out{};
                    C::ACM::NumericalFlux(parameters, l, r, normal, out, Cn, grid);
                    for (int i = 0; i < Cn; ++i)
                        if (i != 3)
                            out[i] -= viscous * (r[i] - l[i]);
                    return out;
                };
                for (int j = 4; j < Cn; ++j)
                    for (bool own : {false, true})
                    {
                        auto plus = own ? left : right, minus = plus;
                        // A larger independent difference step avoids using
                        // the production perturbation as its own oracle.
                        plus[j] += 1e-5;
                        minus[j] -= 1e-5;
                        const auto fp = own ? evaluate(plus, right) : evaluate(left, plus);
                        const auto fm = own ? evaluate(minus, right) : evaluate(left, minus);
                        const double derivative = own ? (transport >= 0 ? transport : 0) + viscous
                                                      : (transport < 0 ? transport : 0) - viscous;
                        for (int i = 0; i < Cn; ++i)
                        {
                            const double numerical = weight * (fp[i] - fm[i]) / (plus[j] - minus[j]);
                            const double expected = i == j ? weight * derivative : 0;
                            CHECK(numerical == doctest::Approx(expected).epsilon(2e-8).scale(1));
                            CHECK((own ? a(i, j) : b(i, j)) == doctest::Approx(expected).epsilon(2e-8).scale(1));
                        }
                    }
            }
    };
    check(std::integral_constant<int, 5>{});
    check(std::integral_constant<int, 6>{});
}

TEST_CASE("Rotational periodic ACM matrix differentiates the production face residual in stored axes")
{
    auto mesh = CFVTest::Sector(mpi);
    C::DomainSettings settings;
    settings.equation.system = "incompressibleACM";
    settings.equation.eos = "none";
    settings.numerics.reconstruction = "constant";
    settings.numerics.flux = "rusanov";
    settings.numerics.faceFallback = false;
    settings.boundaries["12"].kind = settings.boundaries["13"].kind = "slipWall";
    SUBCASE("fixed sector") {}
    SUBCASE("sector rotating about its periodic axis")
    {
        settings.motion.angularVelocity = {0, 0, .19};
    }
    const auto equation = C::EquationSystem::Resolve(settings.equation);
    C::FiniteVolume fv(mesh, settings, equation);
    const auto makeState = [&]
    { return Bind(fv, fv.Metrics().BuildField(4)); };
    auto state = makeState(), direction = makeState(), product = makeState(), plus = makeState(), minus = makeState();
    auto workspace = fv.BuildWorkspace(state);
    auto reconstruction = fv.BuildReconstructionState(state);
    R::EagerEngine engine;
    const auto stream = engine.CreateCPUStream();
    auto setState = [&](double h)
    {
        auto u = state.WriteOwned(), du = direction.WriteOwned();
        for (DNDS::index i = 0; i < fv.Metrics().NumCell(); ++i)
            for (int j = 0; j < 4; ++j)
            {
                const auto id = fv.Metrics().Cells().LocalToGlobal(i);
                const double delta = .3 * std::cos(.7 * id + .9 * j);
                u.Block("flow")(i, j) = .2 + .1 * id - .12 * j + h * delta;
                du.Block("flow")(i, j) = delta;
            }
    };
    const double h = 1e-5;
    setState(h);
    fv.Evaluate(state, plus, *reconstruction, *workspace, engine, stream);
    setState(-h);
    fv.Evaluate(state, minus, *reconstruction, *workspace, engine, stream);
    setState(0);
    fv.BindHalo(state.CoupledField()).Begin().Wait();
    fv.BindHalo(direction.CoupledField()).Begin().Wait();
    C::AuxiliaryRequest request;
    request.faceSpectralRadius = true;
    auto aux = fv.BuildAuxiliaryValues(request);
    fv.PrepareAuxValues(state, aux);
    R::Array<double> tau(R::RowLayout::Dense(fv.Metrics().NumCell(), 1));
    {
        auto write = tau.Write();
        for (DNDS::index i = 0; i < tau.RowCount(); ++i)
            write.View()(i, 0) = 0;
    }
    auto matrix = fv.BuildLinearProblem(state, C::DiagonalStorage::Block, C::OffDiagonalStorage::Assembled);
    fv.PrepareJacobian(state, aux, tau, *matrix, {0, 1, false});
    matrix->Apply(direction, product);
    const auto pos = plus.ReadOwned(), neg = minus.ReadOwned(), action = product.ReadOwned();
    for (DNDS::index i = 0; i < fv.Metrics().NumCell(); ++i)
        for (int j = 0; j < 4; ++j)
        {
            const auto derivative = (pos.Block("flow")(i, j) - neg.Block("flow")(i, j)) / (2 * h);
            CHECK(std::abs(action.Block("flow")(i, j) + derivative) < 3e-7);
        }
}

TEST_CASE("Six-component frozen face leaves retain EOS coupling and additive matrix and strided product semantics" * doctest::test_suite("rank-local"))
{
    std::array<DNDS::real, 6> mean{1.2, .31, -.18, .07, 3.1, .13};
    // A nonzero composition column rules out a perfect-gas/passive shortcut.
    std::array<DNDS::real, 6> dp{.08, -.09, .04, -.02, .37, .17};
    std::array<DNDS::real, 36> matrix{};
    for (int j = 0; j < 36; ++j)
        matrix[j] = .001 * (j + 1);
    const auto initial = matrix;
    const C::Vector3 normal{.6, .8, 0}, grid{.03, -.07, .02};
    constexpr DNDS::real pressure = 1.1, factor = .27, lambda = 1.8;
    C::CPU::AddFrozenFluxBlock6({mean.data(), 6}, {dp.data(), 6}, pressure, normal, grid, factor, lambda, {matrix.data(), 36});
    const C::FlowState flow{mean[0], mean[1], mean[2], mean[3], mean[4]};
    for (int column = 0; column < 6; ++column)
    {
        C::FlowState direction{};
        if (column < 5)
            direction[column] = 1;
        const auto derivative = C::PrepareCompressibleFluxDerivative(flow, direction, pressure, dp[column], normal, grid);
        DNDS::real speed = 0, deltaSpeed = 0;
        for (int d = 0; d < 3; ++d)
        {
            speed += (flow[1 + d] / flow[0] - grid[d]) * normal[d];
            deltaSpeed += (direction[1 + d] - flow[1 + d] / flow[0] * direction[0]) / flow[0] * normal[d];
        }
        for (int row = 0; row < 6; ++row)
        {
            const auto value = row < 5 ? derivative[row] : C::PrepareAdvectedScalarFluxDerivative(mean[5], DNDS::real(column == 5), speed, deltaSpeed);
            CHECK(matrix[6 * column + row] == doctest::Approx(initial[6 * column + row] + factor * (value - lambda * DNDS::real(row == column))).epsilon(3e-12).scale(1));
        }
    }
    for (DNDS::index stride : {1, 3})
    {
        std::array<DNDS::real, 18> direction{};
        std::array<DNDS::real, 6> product{};
        for (DNDS::index j = 0; j < 6; ++j)
        {
            direction[j * stride] = .03 * (j + 1) - .11;
            product[j] = -.02 * (j + 1);
        }
        const auto original = product;
        C::CPU::AddFrozenFluxProduct6({mean.data(), 6}, {dp.data(), 6}, pressure, normal, grid,
                                      factor, lambda, {direction.data(), 6, stride}, {product.data(), 6});
        for (DNDS::index row = 0; row < 6; ++row)
        {
            DNDS::real expected = original[row];
            for (DNDS::index column = 0; column < 6; ++column)
                expected += (matrix[row + 6 * column] - initial[row + 6 * column]) * direction[column * stride];
            CHECK(product[row] == doctest::Approx(expected).epsilon(3e-12).scale(1));
        }
    }
}

TEST_CASE("Integrated approximate Jacobian matches frozen-spectral flux differences on periodic and physical boundaries")
{
    for (bool periodic : {false, true})
    {
        const auto mesh = periodic ? CauchyTest::PeriodicQuads(mpi, 6) : CFVTest::CartesianHexes(mpi, 3);
        C::DomainSettings settings;
        settings.mesh.dimension = periodic ? 2 : 3;
        settings.numerics.reconstruction = "constant";
        settings.numerics.cfv.maxOrder = 1;
        if (!periodic)
        {
            settings.boundaries["7"].kind = "slipWall";
            settings.motion.angularVelocity = {.2, -.1, .3};
            settings.motion.translationVelocity = {.07, -.03, .02};
            settings.motion.center = {.3, -.2, .1};
        }
        const double time = .4;
        const auto frame = C::RigidMotion(settings.motion, settings.mesh.dimension).At(time);
        const auto equation = C::EquationSystem::Resolve(settings.equation);
        C::BoundarySystem boundaries(settings.boundaries, equation.Gas());
        C::FiniteVolume fv(mesh, settings, equation);
        auto state = fv.Metrics().BuildField(5), delta = fv.Metrics().BuildField(5), action = fv.Metrics().BuildField(5);
        R::Array<double> inverseTau(R::RowLayout::Dense(fv.Metrics().NumCell(), 1));
        {
            auto write = state.Owned().Write(), direction = delta.Owned().Write(), pseudo = inverseTau.Write();
            for (DNDS::index iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
            {
                const auto point = fv.Metrics().GetCellCent(iCell);
                const auto value = equation.Gas().Conservative({1 + .02 * point[0], .2 + .03 * point[1], -.1, .05, 1 + .01 * point[0]});
                for (int j = 0; j < 5; ++j)
                {
                    write.View()(iCell, j) = value[j];
                    direction.View()(iCell, j) = .03 * (j + 1) * std::cos(2 * point[0] + point[1]) + .02 * point[2];
                }
                pseudo.View()(iCell, 0) = 2 + point[0];
            }
        }
        auto meanBinding = fv.Metrics().BindHalo(state), directionBinding = fv.Metrics().BindHalo(delta);
        meanBinding.Begin().Wait();
        directionBinding.Begin().Wait();
        C::AuxiliaryRequest request;
        request.faceSpectralRadius = request.meanThermodynamics = true;
        // Exercise the same independent flux-difference oracle through the
        // optional shared property table, including a non-thermo column.
        if (periodic)
            request.derived = {C::DerivedQuantity::Temperature, C::DerivedQuantity::MolecularViscosity};
        auto auxiliary = fv.BuildAuxiliaryValues(request);
        auto logicalState = Bind(fv, state);
        auto workspace = fv.BuildWorkspace(logicalState);
        fv.PrepareAuxValues(logicalState, auxiliary, time);
        const auto stateVersion = state.Owned().Version();
        for (auto diagonal : {C::DiagonalStorage::Entries, C::DiagonalStorage::Block})
            for (auto mode : {C::OffDiagonalStorage::Assembled, C::OffDiagonalStorage::SemiMatrixFree})
            {
                // The scalar Euler diagonal intentionally omits physical-BC
                // derivatives. Full block/Roe mode supplies them for this oracle.
                if (!periodic && diagonal == C::DiagonalStorage::Entries)
                    continue;
                auto problem = fv.BuildLinearProblem(logicalState, diagonal, mode);
                C::JacobianPreparation controls;
                controls.physicalMass = 3;
                controls.residualScale = .7;
                controls.roeDissipation = !periodic;
                fv.PrepareJacobian(logicalState, auxiliary, inverseTau, *problem, controls, time, {},
                                   C::FiniteVolume::JacobianContext{*workspace});
                problem->InvertDiagonal();
                problem->Apply(delta, action);
                auto geometry = fv.Metrics().AcquireRead();
                const auto metric = geometry.HostView();
                auto topologyRead = mesh->AcquireRead(DNDS::Geom::MeshReadRequirements::CellFlux());
                const auto topology = topologyRead.HostView();
                const auto own = state.Owned().Read(), ghost = state.Ghost().Read();
                const auto direction = delta.Owned().Read(), remoteDirection = delta.Ghost().Read();
                const C::RHSFieldView u{own.View<R::UniformTableRows>(), ghost.View<R::UniformTableRows>()};
                const C::RHSFieldView du{direction.View<R::UniformTableRows>(), remoteDirection.View<R::UniformTableRows>()};
                const auto faceRead = auxiliary.faceSpectralRadius->Read(), pseudo = inverseTau.Read(), result = action.Owned().Read();
                const auto radius = faceRead.View();
                const auto perturbed = [&](DNDS::index iCell, double h)
                {
                    C::FlowState value;
                    for (int j = 0; j < 5; ++j)
                        value[j] = u(iCell, j) + h * du(iCell, j);
                    return value;
                };
                const auto residual = [&](DNDS::index iCell, double h)
                {
                    const auto left = perturbed(iCell, h);
                    auto value = frame.RotationSource(left);
                    for (auto &component : value)
                        component *= metric.GetCellVol(iCell);
                    const auto faces = topology.CellFaces(iCell);
                    for (DNDS::rowsize slot = 0; slot < DNDS::rowsize(faces.size()); ++slot)
                    {
                        const auto iFace = faces[slot];
                        const auto auxiliaryFaces = fv.AuxiliaryFaces();
                        const auto found = std::lower_bound(auxiliaryFaces.begin(), auxiliaryFaces.end(), iFace);
                        REQUIRE(found != auxiliaryFaces.end());
                        const auto iAux = found - auxiliaryFaces.begin();
                        const auto other = topology.CellFaceOther(iCell, iFace, slot);
                        const int sign = topology.CellIsFaceBack(iCell, iFace, slot) ? 1 : -1;
                        for (DNDS::index q = metric.FaceQuadratureBegin(iFace); q < metric.FaceQuadratureEnd(iFace); ++q)
                        {
                            const DNDS::Geom::tPoint normal = sign * metric.GetFaceNorm(q);
                            const C::Vector3 n{normal[0], normal[1], normal[2]};
                            const auto point = metric.GetFacePoint(q);
                            const C::Vector3 location{point[0], point[1], point[2]};
                            const auto gridVelocity = frame.GridVelocity(location);
                            const auto right = other == DNDS::UnInitIndex ? boundaries.At(topology.GetFaceZone(iFace)).Exterior(equation.Gas(), left, n, location, time, DNDS::OptionalRef<const C::RigidFrame>(frame)) : perturbed(other, h);
                            double lambda = radius(iAux, 0) + radius(iAux, 1);
                            if (controls.roeDissipation)
                            {
                                // Full-block Rusanov uses pointwise frozen
                                // signals; the auxiliary radius is a face max.
                                // Rotation makes w.n vary along one face.
                                const auto baseLeft = perturbed(iCell, 0);
                                const auto baseRight = other == DNDS::UnInitIndex ? boundaries.At(topology.GetFaceZone(iFace)).Exterior(equation.Gas(), baseLeft, n, location, time, DNDS::OptionalRef<const C::RigidFrame>(frame)) : perturbed(other, 0);
                                const auto signal = [&](const C::FlowState &u)
                                {
                                    double speed = 0;
                                    for (int d = 0; d < 3; ++d)
                                        speed += (u[1 + d] / u[0] - gridVelocity[d]) * n[d];
                                    return std::abs(speed) + std::sqrt(equation.Gas().gamma * equation.Gas().Pressure(u) / u[0]);
                                };
                                lambda = std::max(signal(baseLeft), signal(baseRight)) + radius(iAux, 1);
                            }
                            const auto a = C::Riemann::PhysicalFlux(equation.PrepareFluxState(left).flow, n, gridVelocity);
                            const auto b = C::Riemann::PhysicalFlux(equation.PrepareFluxState(right).flow, n, gridVelocity);
                            for (int j = 0; j < 5; ++j)
                                value[j] -= .5 * metric.GetFaceWeight(q) * (a[j] + b[j] - lambda * (right[j] - left[j]));
                        }
                    }
                    return value;
                };
                constexpr double h = 1e-6;
                for (DNDS::index iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                {
                    const auto plus = residual(iCell, h), minus = residual(iCell, -h);
                    for (int j = 0; j < 5; ++j)
                    {
                        const double expected = metric.GetCellVol(iCell) * (pseudo.View()(iCell, 0) + controls.physicalMass) * du(iCell, j) - controls.residualScale * (plus[j] - minus[j]) / (2 * h);
                        CHECK(result.View()(iCell, j) == doctest::Approx(expected).epsilon(8e-8).scale(1));
                    }
                }
                CHECK(state.Owned().Version() == stateVersion);
            }
        auto problem = fv.BuildLinearProblem(Bind(fv, state), C::DiagonalStorage::Entries);
        CHECK_THROWS(fv.PrepareJacobian(Bind(fv, state), auxiliary, inverseTau, *problem, {0, 1, true}));
        CHECK_THROWS(fv.PrepareJacobian(Bind(fv, state), auxiliary, inverseTau, *problem, {-1, 1, false}));
        const auto outputVersion = problem->Diagonal().Version();
        {
            auto writer = state.Owned().Write();
        }
        CHECK_THROWS(fv.PrepareJacobian(Bind(fv, state), auxiliary, inverseTau, *problem));
        CHECK(problem->Diagonal().Version() == outputVersion);
    }
}
namespace
{
    void EqualFields(const DNDS::CFV::FVField &a, const DNDS::CFV::FVField &b)
    {
        const auto x = a.Owned().Read(), y = b.Owned().Read();
        const auto u = x.View<R::UniformTableRows>(), v = y.View<R::UniformTableRows>();
        for (DNDS::index iCell = 0; iCell < u.RowCount(); ++iCell)
            for (int j = 0; j < 5; ++j)
                CHECK(u(iCell, j) == doctest::Approx(v(iCell, j)).epsilon(8e-13).scale(1));
    }
}
TEST_CASE("Frozen physical semi-matrix-free blocks agree with assembled action, split SGS and local ILU")
{
    for (int meshKind = 0; meshKind < 4; ++meshKind)
    {
        const auto mesh = meshKind == 0 ? CauchyTest::PeriodicQuads(mpi, 6) : meshKind == 1 ? CFVTest::CartesianHexes(mpi, 3)
                                                                          : meshKind == 2   ? CFVTest::Sector(mpi)
                                                                                            : CauchyTest::PeriodicQuads(mpi, 1);
        C::DomainSettings settings;
        settings.mesh.dimension = meshKind == 1 ? 3 : 2;
        settings.numerics.reconstruction = "constant";
        settings.numerics.cfv.maxOrder = 1;
        settings.numerics.flux = "Roe_M1";
        settings.equation.transport = "NewtonianFourier";
        settings.equation.viscosity = .03;
        if (meshKind == 1)
        {
            settings.boundaries["7"].kind = "noSlipWall";
            settings.motion.angularVelocity = {.2, -.1, .3};
            settings.motion.translationVelocity = {.07, -.03, .02};
        }
        if (meshKind == 2)
            settings.boundaries["12"].kind = settings.boundaries["13"].kind = "slipWall";
        const auto equation = C::EquationSystem::Resolve(settings.equation);
        C::FiniteVolume fv(mesh, settings, equation);
        for (int layout = 0; layout < 3; ++layout)
        {
            const auto shape = layout == 0 ? R::RowLayout::Dense(0, 5, 8) : layout == 1 ? R::RowLayout::ColMajor(0, 5, {8, 1})
                                                                                        : R::RowLayout::TiledColMajor(0, 5, 32);
            auto state = fv.Metrics().BuildField(shape), delta = fv.Metrics().BuildField(shape), rhs = fv.Metrics().BuildField(shape);
            auto assembled = fv.Metrics().BuildField(shape), evaluated = fv.Metrics().BuildField(shape), split = fv.Metrics().BuildField(shape);
            auto forwardA = fv.Metrics().BuildField(shape), forwardM = fv.Metrics().BuildField(shape);
            R::Array<double> inverseTau(R::RowLayout::Dense(fv.Metrics().NumCell(), 1));
            {
                auto u = state.Owned().Write(), x = delta.Owned().Write(), b = rhs.Owned().Write(), tau = inverseTau.Write();
                for (DNDS::index iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                {
                    const auto p = fv.Metrics().GetCellCent(iCell);
                    const auto mean = equation.Gas().Conservative({1 + .02 * p[0], .4 + .03 * p[1], -.2 + .01 * p[0], .1, 1 + .02 * p[1]});
                    for (int j = 0; j < 5; ++j)
                    {
                        u.View<R::UniformTableRows>()(iCell, j) = mean[j];
                        x.View<R::UniformTableRows>()(iCell, j) = .02 * (j + 1) * std::cos(2 * p[0] + p[1]) + .01 * p[2];
                        b.View<R::UniformTableRows>()(iCell, j) = .2 + .03 * p[0] + .04 * j;
                    }
                    tau.View()(iCell, 0) = 2 + p[0];
                }
            }
            auto meanHalo = fv.Metrics().BindHalo(state), deltaHalo = fv.Metrics().BindHalo(delta);
            auto forwardAHalo = fv.Metrics().BindHalo(forwardA), forwardMHalo = fv.Metrics().BindHalo(forwardM);
            meanHalo.Begin().Wait();
            deltaHalo.Begin().Wait();
            C::AuxiliaryRequest request;
            request.faceSpectralRadius = request.meanThermodynamics = request.cellWaveJump = request.cellPressureMinimum = true;
            auto auxiliary = fv.BuildAuxiliaryValues(request);
            auto logicalState = Bind(fv, state);
            auto workspace = fv.BuildWorkspace(logicalState);
            fv.PrepareAuxValues(logicalState, auxiliary);
            fv.Metrics().BindHalo(*auxiliary.cellWaveJump).Begin().Wait();
            fv.Metrics().BindHalo(*auxiliary.cellPressureMinimum).Begin().Wait();
            for (int approximation = 0; approximation < 3; ++approximation)
            {
                const auto mode = approximation == 0 ? C::DiagonalStorage::Entries : C::DiagonalStorage::Block;
                auto a = fv.BuildLinearProblem(logicalState, mode);
                auto m = fv.BuildLinearProblem(logicalState, mode, C::OffDiagonalStorage::SemiMatrixFree);
                CHECK_FALSE(m->HasAssembledOffDiagonal());
                CHECK_THROWS(m->OffDiagonal());
                CHECK_THROWS(m->ReadOffDiagonal());
                C::JacobianPreparation controls{3, .7, approximation == 2};
                fv.PrepareJacobian(logicalState, auxiliary, inverseTau, *a, controls, 0, {},
                                   C::FiniteVolume::JacobianContext{*workspace});
                fv.PrepareJacobian(logicalState, auxiliary, inverseTau, *m, controls, 0, {},
                                   C::FiniteVolume::JacobianContext{*workspace});
                if (layout == 1 && approximation < 2)
                {
                    // Compare the logical physical producer with the established
                    // flow5 approximation, including periodic images, self
                    // incidences, moving-frame sources and both storage modes.
                    auto semantic = C::EquationDofs::Coupled(equation.Schema(), state);
                    auto packet = fv.BuildAuxiliaryValues(request);
                    fv.PrepareAuxValues(semantic, packet);
                    for (auto storage : {C::OffDiagonalStorage::Assembled, C::OffDiagonalStorage::SemiMatrixFree})
                    {
                        auto logical = fv.BuildLinearProblem(semantic, mode, storage);
                        fv.PrepareJacobian(semantic, packet, inverseTau, *logical, controls);
                        if (meshKind == 0 && approximation == 0 && storage == C::OffDiagonalStorage::Assembled)
                        {
                            auto unsupported = controls;
                            unsupported.roeDissipation = true;
                            const auto version = logical->Diagonal().Version();
                            CHECK_THROWS(fv.PrepareJacobian(semantic, packet, inverseTau, *logical, unsupported));
                            CHECK(logical->Diagonal().Version() == version);
                        }
                        const auto oldD = a->Diagonal().Read(), newD = logical->Diagonal().Read();
                        for (DNDS::index iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                            for (DNDS::index j = 0; j < oldD.View().RowSize(iCell); ++j)
                                CHECK(newD.View()(iCell, j) == doctest::Approx(oldD.View()(iCell, j)).epsilon(3e-12).scale(1));
                        const auto expected = a->ReadOffDiagonal(), actual = logical->ReadOffDiagonal();
                        expected.WithBlocks([&](const auto &x)
                                            { actual.WithBlocks([&](const auto &y)
                                                                {
                                for (DNDS::index iCell=0;iCell<fv.Metrics().NumCell();++iCell)
                                    for (DNDS::index k=0;k<DNDS::index(a->Columns()[iCell].size());++k)
                                    {
                                        const auto first=x(iCell,k);
                                        const auto second=y(iCell,k);
                                        CHECK((first-second).cwiseAbs().maxCoeff()<3e-12*std::max(1.,first.cwiseAbs().maxCoeff()));
                                    } }); });
                    }
                }
                a->InvertDiagonal();
                m->InvertDiagonal();
                a->Apply(delta, assembled);
                m->Apply(delta, evaluated);
                EqualFields(assembled, evaluated);
                {
                    const auto generation = m->OffDiagonalGeneration(), diagonalVersion = m->Diagonal().Version();
                    auto held = m->ReadOffDiagonal();
                    CHECK_THROWS(m->PublishOffDiagonalEvaluator(m->PreparedOffDiagonalEvaluator()));
                    CHECK_THROWS(fv.PrepareJacobian(Bind(fv, state), auxiliary, inverseTau, *m, controls));
                    CHECK(m->OffDiagonalGeneration() == generation);
                    CHECK(m->Diagonal().Version() == diagonalVersion);
                }
                {
                    auto exchange = deltaHalo.Begin();
                    m->Apply(delta, split, C::LinearRegion::Core);
                    bool ghostColumn = false;
                    for (const auto &row : m->Columns())
                        for (auto column : row)
                            ghostColumn |= column >= fv.Metrics().NumCell();
                    if (ghostColumn)
                        CHECK_THROWS(m->Apply(delta, split, C::LinearRegion::HaloDependent));
                    exchange.Wait();
                    m->Apply(delta, split, C::LinearRegion::HaloDependent);
                }
                EqualFields(assembled, split);
                for (bool middle : {false, true})
                {
                    auto exchange = deltaHalo.Begin();
                    auto sa = a->BeginSGS(rhs, delta, forwardA, assembled, middle);
                    auto sm = m->BeginSGS(rhs, delta, forwardM, evaluated, middle);
                    sa.Lower(C::LinearRegion::Core);
                    sm.Lower(C::LinearRegion::Core);
                    exchange.Wait();
                    sa.Lower(C::LinearRegion::HaloDependent);
                    sm.Lower(C::LinearRegion::HaloDependent);
                    if (middle)
                    {
                        forwardAHalo.Begin().Wait();
                        forwardMHalo.Begin().Wait();
                    }
                    sa.Upper(C::LinearRegion::HaloDependent);
                    sm.Upper(C::LinearRegion::HaloDependent);
                    sa.Upper(C::LinearRegion::Core);
                    sm.Upper(C::LinearRegion::Core);
                    sa.Finish();
                    sm.Finish();
                    EqualFields(assembled, evaluated);
                }
                for (int fill : {0, 1})
                {
                    a->PrepareILUStructure(fill);
                    m->PrepareILUStructure(fill);
                    a->FactorizeILU();
                    m->FactorizeILU();
                    a->ApplyILU(rhs, forwardA, assembled);
                    m->ApplyILU(rhs, forwardM, evaluated);
                    EqualFields(assembled, evaluated);
                    const auto diagonalVersion = m->Diagonal().Version();
                    m->PublishOffDiagonalEvaluator(m->PreparedOffDiagonalEvaluator());
                    CHECK(m->Diagonal().Version() == diagonalVersion);
                    CHECK_FALSE(m->ILUFactorsCurrent());
                    CHECK_THROWS(m->ApplyILU(rhs, forwardM, evaluated));
                    m->FactorizeILU();
                    CHECK(m->ILUFactorsCurrent());
                }
                // A fresh snapshot may reuse geometry without changing action.
                a->Apply(delta, assembled);
                const auto old = m->PreparedOffDiagonalEvaluator();
                fv.PrepareJacobian(logicalState, auxiliary, inverseTau, *m, controls, 0, {},
                                   C::FiniteVolume::JacobianContext{*workspace});
                CHECK(old != m->PreparedOffDiagonalEvaluator());
                m->Apply(delta, evaluated);
                EqualFields(assembled, evaluated);
            }
            // Live mean mutation must not change an already prepared operator.
            auto frozen = fv.BuildLinearProblem(Bind(fv, state), C::DiagonalStorage::Entries, C::OffDiagonalStorage::SemiMatrixFree);
            fv.PrepareJacobian(Bind(fv, state), auxiliary, inverseTau, *frozen);
            frozen->Apply(delta, assembled);
            {
                auto u = state.Owned().Write();
                const auto values = u.View<R::UniformTableRows>();
                for (DNDS::index iCell = 0; iCell < values.RowCount(); ++iCell)
                    values(iCell, 1) += .1;
            }
            meanHalo.Begin().Wait();
            frozen->Apply(delta, evaluated);
            EqualFields(assembled, evaluated);
            CHECK_THROWS(fv.PrepareJacobian(Bind(fv, state), auxiliary, inverseTau, *frozen)); // stale aux, before writes
        }
    }
}
TEST_CASE("Selected physical Jacobians are principal matrices after periodic frame transformation")
{
    for (bool rotated : {false, true})
    {
        const auto mesh = rotated ? CFVTest::Sector(mpi) : CauchyTest::PeriodicQuads(mpi, 1);
        C::DomainSettings settings;
        settings.numerics.reconstruction = "constant";
        settings.numerics.cfv.maxOrder = 1;
        if (rotated)
            settings.boundaries["12"].kind = settings.boundaries["13"].kind = "slipWall";
        C::FiniteVolume fv(mesh, settings, C::EquationSystem::Resolve(settings.equation));
        auto state = fv.Metrics().BuildField(5), direction = fv.Metrics().BuildField(5), projected = fv.Metrics().BuildField(5);
        auto expected = fv.Metrics().BuildField(5), actual = fv.Metrics().BuildField(5);
        InitializeFlow(fv, state, {}, {1.1, .4, -.2, .1, 1});
        {
            auto x = direction.Owned().Write(), p = projected.Owned().Write();
            for (DNDS::index iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                for (int j = 0; j < 5; ++j)
                {
                    const double value = .03 * (j + 1) * std::cos(fv.Metrics().Cells().LocalToGlobal(iCell) + j);
                    x.View()(iCell, j) = value;
                    p.View()(iCell, j) = j == 1 || j == 4 ? value : 0;
                }
        }
        fv.Metrics().BindHalo(state).Begin().Wait();
        fv.Metrics().BindHalo(direction).Begin().Wait();
        fv.Metrics().BindHalo(projected).Begin().Wait();
        C::AuxiliaryRequest request;
        request.faceSpectralRadius = true;
        auto auxiliary = fv.BuildAuxiliaryValues(request);
        fv.PrepareAuxValues(Bind(fv, state), auxiliary);
        R::Array<double> inverseTau(R::RowLayout::Dense(fv.Metrics().NumCell(), 1));
        {
            auto write = inverseTau.Write();
            for (DNDS::index iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                write.View()(iCell, 0) = 3;
        }
        auto semantic = C::EquationDofs::Coupled(C::EquationSystem::Resolve(settings.equation).Schema(), state);
        auto workspace = fv.BuildWorkspace(semantic);
        auto packet = fv.BuildAuxiliaryValues(request);
        fv.PrepareAuxValues(semantic, packet);
        for (auto diagonal : {C::DiagonalStorage::Entries, C::DiagonalStorage::Block})
            for (auto storage : {C::OffDiagonalStorage::Assembled, C::OffDiagonalStorage::SemiMatrixFree})
            {
                auto full = fv.BuildLinearProblem(semantic, diagonal, storage),
                     subset = fv.BuildLinearProblem(semantic, diagonal, storage);
                // The logical producer's scalar approximation must project
                // after periodic transformation in both diagonal layouts.
                auto logicalFull = fv.BuildLinearProblem(semantic, diagonal, storage), logicalSubset = fv.BuildLinearProblem(semantic, diagonal, storage);
                C::JacobianPreparation logicalControls{2, .7, false};
                fv.PrepareJacobian(semantic, packet, inverseTau, *logicalFull, logicalControls);
                logicalControls.updateComponents = {4, 1};
                fv.PrepareJacobian(semantic, packet, inverseTau, *logicalSubset, logicalControls);
                auto reference = C::EquationDofs::Coupled(semantic.Schema(), fv.Metrics().BuildField(5));
                auto result = C::EquationDofs::Coupled(semantic.Schema(), fv.Metrics().BuildField(5));
                logicalFull->Apply(C::EquationDofs::Coupled(semantic.Schema(), projected), reference);
                logicalSubset->Apply(C::EquationDofs::Coupled(semantic.Schema(), direction), result);
                {
                    const auto x = direction.Owned().Read(), a = result.CoupledField().Owned().Read(), b = reference.CoupledField().Owned().Read();
                    for (DNDS::index iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                        for (int j = 0; j < 5; ++j)
                            CHECK(a.View()(iCell, j) == doctest::Approx(j == 1 || j == 4 ? b.View()(iCell, j) : x.View()(iCell, j)).epsilon(3e-12).scale(1));
                }
                C::JacobianPreparation controls{2, .7, diagonal == C::DiagonalStorage::Block};
                fv.PrepareJacobian(semantic, auxiliary, inverseTau, *full, controls, 0, {},
                                   C::FiniteVolume::JacobianContext{*workspace});
                controls.updateComponents = {4, 1};
                fv.PrepareJacobian(semantic, auxiliary, inverseTau, *subset, controls, 0, {},
                                   C::FiniteVolume::JacobianContext{*workspace});
                full->Apply(projected, expected);
                subset->Apply(direction, actual);
                const auto x = direction.Owned().Read(), a = actual.Owned().Read(), b = expected.Owned().Read();
                for (DNDS::index iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                    for (int j = 0; j < 5; ++j)
                        CHECK(a.View()(iCell, j) == doctest::Approx(j == 1 || j == 4 ? b.View()(iCell, j) : x.View()(iCell, j)).epsilon(1e-13).scale(1));
                // Every stored/evaluated entry is compared to the original
                // matrix, independent of the action implementation above.
                const auto fd = full->Diagonal().Read(), sd = subset->Diagonal().Read();
                for (DNDS::index iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                    for (int j = 0; j < 5; ++j)
                        for (int k = 0; k < 5; ++k)
                        {
                            if (diagonal == C::DiagonalStorage::Entries && j != k)
                                continue;
                            const auto slot = diagonal == C::DiagonalStorage::Block ? 5 * k + j : j;
                            const bool selected = (j == 1 || j == 4) && (k == 1 || k == 4);
                            CHECK(sd.View()(iCell, slot) == (selected ? fd.View()(iCell, slot) : double(j == k)));
                        }
                auto fRead = full->ReadOffDiagonal(), sRead = subset->ReadOffDiagonal();
                fRead.WithBlocks([&](const auto &f)
                                 { sRead.WithBlocks([&](const auto &s)
                                                    {
                    for (DNDS::index iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
                        for (DNDS::index entry = 0; entry < DNDS::index(full->Columns()[iCell].size()); ++entry)
                        {
                            const auto fb = f(iCell, entry); const auto sb = s(iCell, entry);
                            for (int j = 0; j < 5; ++j)
                                for (int k = 0; k < 5; ++k)
                                    CHECK(sb(j, k) == ((j == 1 || j == 4) && (k == 1 || k == 4) ? fb(j, k) : 0));
                        } }); });
            }
    }
}

TEST_CASE("RANS viscous and noSlipWall Jacobian has finite coupled blocks and positive destruction diagonal")
{
    auto mesh = CFVTest::CartesianHexes(mpi, 2);
    mesh->BuildNodeWallDist([](auto zone)
                            { return zone == 7; });
    for (const auto *model : {"SA", "KOmegaSST"})
    {
        CAPTURE(model);
        C::DomainSettings settings;
        settings.mesh.dimension = 3;
        settings.equation.transport = "NewtonianFourier";
        settings.equation.viscosity = 1e-3;
        settings.equation.rans.model = model;
        settings.boundaries["7"].kind = "noSlipWall";
        settings.boundaries["7"].temperature = 1.0;
        settings.numerics.reconstruction = "gradient";
        settings.numerics.viscousGradient = "polynomial";
        settings.numerics.cfv.maxOrder = 1;
        settings.implicit.diagonal = "block";
        settings.implicit.sourceJacobianMode = "rhsQuadrature";
        const auto equation = C::EquationSystem::Resolve(settings.equation);
        C::FiniteVolume fv(mesh, settings, equation);
        const DNDS::index width = equation.Schema().LogicalComponents().size();
        auto state = C::EquationDofs::Coupled(equation.Schema(), fv.Metrics().BuildField(width));
        auto residual = C::EquationDofs::Coupled(equation.Schema(), fv.Metrics().BuildField(width));
        auto dir = C::EquationDofs::Coupled(equation.Schema(), fv.Metrics().BuildField(width));
        auto action = C::EquationDofs::Coupled(equation.Schema(), fv.Metrics().BuildField(width));
        {
            auto write = state.CoupledField().Owned().Write();
            auto dW = dir.CoupledField().Owned().Write();
            for (DNDS::index iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
            {
                const auto p = fv.Metrics().GetCellCent(iCell);
                const auto flow = equation.Gas().Conservative({1.1 + 0.05 * p[0], 0.3 + 0.1 * p[1], -0.1, 0.05, 1.0});
                for (int j = 0; j < 5; ++j)
                    write.View()(iCell, j) = flow[j];
                if (width == 6)
                    write.View()(iCell, 5) = 0.02 * flow[0];
                else
                {
                    write.View()(iCell, 5) = 0.01 * flow[0];
                    write.View()(iCell, 6) = 5.0 * flow[0];
                }
                for (DNDS::index j = 0; j < width; ++j)
                    dW.View()(iCell, j) = 1e-2 * (j + 1);
            }
        }
        auto recState = fv.BuildReconstructionState(state);
        auto work = fv.BuildWorkspace(state);
        auto sourceDerivative = fv.BuildSourceDerivative(state);
        REQUIRE(sourceDerivative);
        R::EagerEngine engine;
        const auto stream = engine.CreateCPUStream();
        auto aux = fv.BuildAuxiliaryValues({true, true});
        fv.Evaluate(state, residual, *recState, *work, aux, engine, stream, 0, std::ref(*sourceDerivative));
        R::Array<double> invTau(R::RowLayout::Dense(fv.Metrics().NumCell(), 1));
        {
            auto tW = invTau.Write();
            for (DNDS::index i = 0; i < fv.Metrics().NumCell(); ++i)
                tW.View()(i, 0) = 0.0;
        }
        auto matrix = fv.BuildLinearProblem(state, C::DiagonalStorage::Block, C::OffDiagonalStorage::Assembled);
        C::FiniteVolume::JacobianContext jacCtx{*recState, *work};
        jacCtx.sourceDerivative.Emplace(*sourceDerivative);
        fv.PrepareJacobian(state, aux, invTau, *matrix, {0.0, 1.0, false}, 0.0, {}, jacCtx);
        const auto dRead = matrix->Diagonal().Read();
        for (DNDS::index iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
        {
            for (DNDS::index k = 0; k < width * width; ++k)
                CHECK(std::isfinite(dRead.View()(iCell, k)));
            for (DNDS::index j = 0; j < width; ++j)
                CHECK(dRead.View()(iCell, j * width + j) > 0.0);
        }
        matrix->Apply(dir, action);
        const auto aR = action.CoupledField().Owned().Read();
        double normSq = 0.0;
        for (DNDS::index iCell = 0; iCell < fv.Metrics().NumCell(); ++iCell)
            for (DNDS::index j = 0; j < width; ++j)
            {
                const double v = aR.View()(iCell, j);
                CHECK(std::isfinite(v));
                normSq += v * v;
            }
        CHECK(normSq > 0.0);
    }
}
int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    mpi.setWorld();
    doctest::Context context;
    context.applyCommandLine(argc, argv);
    const int result = context.run();
    DNDS::MPI::Finalize();
    return result;
}
