#include "CartesianTreeCellFixture.hpp"
#include "CartesianTreeP1Fixture.hpp"
#include "Cauchy/Physics/PhysicsResources.hpp"
#include "Cauchy/Operators/Source/ChemicalSource.hpp"
#include <numeric>

namespace
{
    namespace T = CartesianTreeCellTest;
    struct Record
    {
        T::Matrix rate, derivative, viscosity;
    };

    Record Run(const T::C::FiniteVolume &host, const T::Geometry &geometry, int backend)
    {
        const auto device = backend == 2 ? T::TestDevice() : T::R::Device::Host();
        const T::R::ExecutionContext copy{device, nullptr};
        const auto plan = device == T::R::Device::Host() ? host : host.Placed(device, copy);
        const bool acm = plan.Equation().IsACM();
        const int flow = acm ? 4 : 5, rans = plan.Equation().RANS().ComponentNumber(), width = flow + rans;
        auto state = T::C::EquationDofs::Coupled(plan.Equation().Schema(), plan.Metrics().BuildField(width));
        auto rate = T::C::EquationDofOperations::NewVector(state);
        auto reconstruction = plan.BuildReconstructionState(state);
        auto workspace = plan.BuildWorkspace(state, {}, T::C::FiniteVolume::WorkspaceOptions(backend == 0 ? T::C::FiniteVolume::RHSKernelPolicy::Generic : T::C::FiniteVolume::RHSKernelPolicy::Auto));
        T::Matrix means(geometry.physical.owned, width);
        for (T::I cell = 0; cell < means.rows(); ++cell)
        {
            const auto &point = geometry.physical.centers[size_t(cell)];
            means.row(cell).head(flow) = T::State(point, acm, 1).transpose();
            means(cell, flow) = .025 * (1 + .07 * point[0] - .03 * point[1]);
            if (rans == 2)
                means(cell, flow + 1) = .43 * (1 + .04 * point[1]);
            if (!geometry.active[size_t(cell)])
                means.row(cell).setConstant(T::Poison);
        }
        T::Upload(state.CoupledField().Owned(), means, copy);
        T::Upload(state.CoupledField().Ghost(), T::Matrix::Constant(state.CoupledField().Ghost().RowCount(), width, T::Poison), copy);
        T::Upload(rate.CoupledField().Owned(), T::Matrix::Constant(means.rows(), width, T::Sentinel), copy);
        T::R::Array<double> derivative(T::R::RowLayout::Dense(means.rows(), width * width), device);
        T::Upload(derivative, T::Matrix::Constant(means.rows(), width * width, T::Sentinel), copy);
        T::C::AuxiliaryRequest request;
        request.meanThermodynamics = request.cellTurbulentViscosity = request.cellSpectralSum = true;
        auto auxiliary = plan.BuildAuxiliaryValues(request);
        auto execution = host.Settings().execution;
        execution.device = device == T::R::Device::Host() ? "cpu" : "cuda";
        execution.deviceOrdinal = device == T::R::Device::Host() ? 0 : device.ordinal;
        execution.hostThreads = backend == 1 ? 1 : 0;
        T::C::DomainExecutionContext context(execution);
        plan.Execute(state, *reconstruction, *workspace, context,
                     T::C::FiniteVolumeEvaluation::Spatial(rate, .2, std::ref(auxiliary), std::ref(derivative)));
        Record result{T::Read(rate.CoupledField().Owned()), T::Read(derivative), T::Read(*auxiliary.cellTurbulentViscosity)};
        for (T::I cell = 0; cell < means.rows(); ++cell)
            if (!geometry.active[size_t(cell)])
            {
                for (int component = 0; component < width; ++component)
                    CHECK(result.rate(cell, component) == 0);
                // The paired derivative is an additive source record; holes
                // are explicitly zeroed before constitutive kernels execute.
                for (int component = 0; component < width * width; ++component)
                    CHECK(result.derivative(cell, component) == 0);
            }
        return result;
    }

    void Compare(const Record &actual, const Record &expected, const T::Geometry &a, const T::Geometry &b)
    {
        for (T::I row = 0; row < a.physical.owned; ++row)
            if (a.active[size_t(row)])
            {
                const auto found = std::find_if(b.physical.centers.begin(), b.physical.centers.begin() + b.physical.owned,
                                                [&](const auto &point)
                                                { return (point - a.physical.centers[size_t(row)]).norm() < 2e-12; });
                REQUIRE(found != b.physical.centers.begin() + b.physical.owned);
                const T::I other = T::I(found - b.physical.centers.begin());
                for (const auto pair : {std::make_pair(&actual.rate, &expected.rate),
                                        std::make_pair(&actual.derivative, &expected.derivative),
                                        std::make_pair(&actual.viscosity, &expected.viscosity)})
                    T::Check(pair.first->row(row), pair.second->row(other), 3e-7);
            }
    }

    template <int dim>
    void Paired()
    {
        T::Fixture<dim> fixture(false, T::Solid::Low);
        auto mesh = T::ActiveBoxes(fixture);
        // Same represented staircase wall, same nodal scalar sampling policy.
        mesh->BuildNodeWallDist([](auto zone)
                                { return zone == T::WallZone; });
        for (bool acm : {false, true})
            for (const char *model : {"SA", "KOmegaWilcox", "KOmegaSST", "RealizableKE"})
                for (bool modal : {false, true})
                {
                    INFO("dimension=", dim, ", acm=", acm, ", model=", std::string(model), ", modal=", modal);
                    auto settings = T::Settings(fixture.geometry, acm);
                    settings.equation.transport = acm ? "Newtonian" : "NewtonianFourier";
                    settings.equation.viscosity = .002;
                    settings.equation.rans.model = model;
                    settings.equation.rans.desScale = .8; // Exercise arithmetic Cartesian cell lengths.
                    settings.boundaries[std::to_string(T::WallZone)].kind = "noSlipWall";
                    settings.numerics.viscousGradient = "polynomial";
                    settings.numerics.reconstruction = modal ? "variational" : "gradient";
                    settings.numerics.cfv.maxOrder = modal ? 2 : 1;
                    settings.numerics.cfv.intOrder = settings.numerics.metricOrder = 4;
                    settings.numerics.cfv.SORInstead = false;
                    settings.numerics.reconstructionIterations = 2;
                    settings.numerics.reconstructionTolerance = 1e-30;
                    settings.execution.reconstructionKernel = "fp64";
                    settings.numerics.faceFallback = false;
                    settings.numerics.firstLayerCenterWallDistance = true;
                    settings.implicit.sourceJacobianMode = "rhsQuadrature";
                    const auto equation = T::C::EquationSystem::Resolve(settings.equation);
                    const T::C::FiniteVolume tree(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), settings, equation);
                    const T::C::FiniteVolume stored(mesh, settings, equation);
                    const auto u = CartesianTreeP1Test::StoredGeometry(stored, fixture.geometry);
                    const auto cpu = Run(tree, fixture.geometry, 0), oracle = Run(stored, u, 0);
                    Compare(cpu, oracle, fixture.geometry, u);
                    Compare(Run(tree, fixture.geometry, 1), cpu, fixture.geometry, fixture.geometry);
                    if (T::TestDevice() != T::R::Device::Host())
                    {
                        if (settings.equation.rans.model == "RealizableKE")
                        {
                            // This closure is CPU-only on both geometries.
                            const T::R::ExecutionContext copy{T::TestDevice(), nullptr};
                            CHECK_THROWS(tree.Placed(T::TestDevice(), copy));
                            CHECK_THROWS(stored.Placed(T::TestDevice(), copy));
                            continue;
                        }
                        Compare(Run(tree, fixture.geometry, 2), cpu, fixture.geometry, fixture.geometry);
                        Compare(Run(stored, u, 2), oracle, u, u);
                        if (modal)
                        {
                            auto staged = settings;
                            staged.execution.kernels.rhsMapping = "ctaSegments";
                            staged.execution.kernels.rhsReduction = "serial";
                            const T::C::FiniteVolume cta(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), staged, equation);
                            Compare(Run(cta, fixture.geometry, 2), cpu, fixture.geometry, fixture.geometry);
                        }
                    }
                }
    }
}

TEST_CASE("Cartesian RANS wall source residual auxiliary and Jacobian pair unstructured CPU and CUDA in 2D")
{
    Paired<2>();
}

TEST_CASE("Cartesian RANS wall source residual auxiliary and Jacobian pair unstructured CPU and CUDA in 3D")
{
    Paired<3>();
}

#ifdef DNDS_USE_CANTERA
TEST_CASE("Cartesian CPU reacting mixture and SA use the same worker source path as unstructured cells")
{
    T::Fixture<2> fixture(false, T::Solid::Low);
    auto mesh = T::ActiveBoxes(fixture);
    mesh->BuildNodeWallDist([](auto zone)
                            { return zone == T::WallZone; });
    auto settings = T::Settings(fixture.geometry, false);
    settings.equation.eos = "idealGasMixture";
    settings.equation.transport = "NewtonianFourier";
    settings.equation.source = "chemical";
    settings.equation.viscosity = 0;
    settings.equation.mixture.mechanismFile = "h2o2.yaml";
    settings.equation.mixture.rho0 = settings.equation.mixture.U0 = settings.equation.mixture.L0 = settings.equation.mixture.T0 = 1;
    settings.equation.rans.model = "SA";
    settings.boundaries[std::to_string(T::WallZone)].kind = "noSlipWall";
    settings.numerics.reconstruction = "gradient";
    settings.numerics.viscousGradient = "polynomial";
    settings.numerics.faceFallback = false;
    settings.implicit.sourceJacobianMode = "rhsQuadrature";
    auto resources = T::C::PhysicsResources::Resolve(settings.equation);
    const auto &equation = resources.equation;
    const T::C::FiniteVolume tree(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), settings, equation);
    const T::C::FiniteVolume stored(mesh, settings, equation);
    const auto u = CartesianTreeP1Test::StoredGeometry(stored, fixture.geometry);
    const auto execute = [&](const auto &plan, const auto &geometry)
    {
        const int ns = equation.Mixture().SpeciesNumber(), width = int(equation.Schema().LogicalComponents().size());
        auto state = T::C::EquationDofs::Coupled(equation.Schema(), plan.Metrics().BuildField(width));
        auto rate = T::C::EquationDofOperations::NewVector(state);
        auto rec = plan.BuildReconstructionState(state);
        auto work = plan.BuildWorkspace(state, resources.workers);
        {
            auto worker = resources.workers->Acquire();
            auto &chemistry = worker.Source();
            std::vector<double> fractions(size_t(ns), 1e-6);
            for (int species = 0; species < ns; ++species)
            {
                const auto &name = equation.Mixture().SpeciesNames()[size_t(species)];
                if (name == "H2")
                    fractions[size_t(species)] = .025;
                if (name == "O2")
                    fractions[size_t(species)] = .20;
                if (name == "N2" || name == "AR")
                    fractions[size_t(species)] = .77;
            }
            const double sum = std::accumulate(fractions.begin(), fractions.end(), 0.);
            for (auto &value : fractions)
                value /= sum;
            const DNDS::Physics::Chemistry::ConstSpeciesBufferView composition{fractions.data(), ns};
            auto write = state.WriteOwned();
            const auto flow = write.Block("flow"), species = write.Block("species"), rans = write.Block("rans");
            for (T::I cell = 0; cell < geometry.physical.owned; ++cell)
            {
                if (!geometry.active[size_t(cell)])
                {
                    for (auto block : {flow, species, rans})
                        for (T::I j = 0; j < block.ComponentNumber(); ++j)
                            block(cell, j) = T::Poison;
                    continue;
                }
                const auto &point = geometry.physical.centers[size_t(cell)];
                const double temperature = 1600 + 20 * point[0], pressure = 101325;
                const double rho = pressure / (chemistry.mixtureR(composition) * temperature), velocity = 10 + 5 * point[1];
                flow(cell, 0) = rho;
                flow(cell, 1) = rho * velocity;
                flow(cell, 2) = flow(cell, 3) = 0;
                flow(cell, 4) = rho * (chemistry.mixtureIntEnergy(temperature, composition, pressure) + .5 * velocity * velocity);
                for (int k = 0; k < ns - 1; ++k)
                    species(cell, k) = rho * fractions[size_t(k)];
                rans(cell, 0) = 1e-4 * rho;
            }
        }
        T::R::Array<double> derivative(T::R::RowLayout::Dense(geometry.physical.owned, width * width));
        T::C::DomainExecutionContext context(settings.execution);
        plan.Execute(state, *rec, *work, context, T::C::FiniteVolumeEvaluation::Spatial(rate, 0, {}, std::ref(derivative)));
        auto advanced = T::C::EquationDofOperations::NewVector(state);
        const auto before = T::Read(state.CoupledField().Owned());
        T::C::AdvanceChemicalSource(plan.Metrics(), equation, state, advanced, *resources.workers, 1e-9);
        T::CheckHoleCopy(geometry, advanced.CoupledField().Owned(), before);
        const auto after = T::Read(advanced.CoupledField().Owned());
        for (T::I cell = 0; cell < geometry.physical.owned; ++cell)
            if (geometry.active[size_t(cell)])
                for (int component = 0; component < width; ++component)
                    CHECK(std::isfinite(after(cell, component)));
        return Record{T::Read(rate.CoupledField().Owned()), T::Read(derivative), T::Matrix::Zero(geometry.physical.owned, 1)};
    };
    const auto actual = execute(tree, fixture.geometry), expected = execute(stored, u);
    Compare(actual, expected, fixture.geometry, u);
}
#endif
