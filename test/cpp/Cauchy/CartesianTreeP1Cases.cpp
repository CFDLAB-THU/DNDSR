#include "CartesianTreeP1Fixture.hpp"

namespace
{
    namespace Q = CartesianTreeP1Test;
    std::vector<Q::Mode> Modes(bool acm)
    {
        std::vector<Q::Mode> result(5);
        result[1].gradient = "greenGauss";
        result[1].limiter = "Barth";
        result[1].viscous = result[1].noSlip = true;
        result[2].gradient = "ggmp";
        result[2].limiter = "WBAP";
        result[3].limiter = "WBAP";
        result[3].characteristics = !acm;
        result[3].viscous = result[3].polynomialViscosity = result[3].noSlip = true;
        result[4].limiter = "WBAP_Barth";
        result[4].characteristics = result[4].compact = result[4].positivity = !acm;
        result[4].viscous = true;
        return result;
    }
    template <int dim>
    void Paired()
    {
        for (bool acm : {false, true})
        {
            const auto modes = Modes(acm);
            for (size_t scenario = 0; scenario < modes.size(); ++scenario)
            {
                INFO("paired P1 dimension=", dim, ", ACM=", acm, ", scenario=", scenario);
                Q::Fixture<dim> fixture(false, scenario ? Q::Solid::Low : Q::Solid::None, 0,
                                        scenario % 2, false, 2,
                                        scenario % 2 ? Q::D::SfcOrdering::Hilbert : Q::D::SfcOrdering::Morton);
                const auto settings = Q::P1Settings(fixture.geometry, acm, modes[scenario]);
                const Q::C::PreparedDomainGeometry tree(fixture.space, fixture.mask), stored(Q::ActiveBoxes(fixture));
                const Q::C::FiniteVolume storedPlan(stored, settings, Q::C::EquationSystem::Resolve(settings.equation));
                const auto storedGeometry = Q::StoredGeometry(storedPlan, fixture.geometry);
                const auto nativeCPU = Q::Run(tree, fixture.geometry, settings, acm, 0, Q::Profile::Smooth, true);
                const auto storedCPU = Q::Run(stored, storedGeometry, settings, acm, 0, Q::Profile::Smooth, true);
                Q::CompareActive(nativeCPU, storedCPU, fixture.geometry, storedGeometry, 7e-10);
                if (scenario == 0 || scenario == 2)
                    Q::Compare(Q::Run(tree, fixture.geometry, settings, acm, 1, Q::Profile::Smooth, true), nativeCPU);
                if (Q::TestDevice() != Q::R::Device::Host())
                {
                    const auto nativeGPU = Q::Run(tree, fixture.geometry, settings, acm, 2, Q::Profile::Smooth, true);
                    const auto storedGPU = Q::Run(stored, storedGeometry, settings, acm, 2, Q::Profile::Smooth, true);
                    Q::Compare(nativeGPU, nativeCPU, 2e-8);
                    Q::Compare(storedGPU, storedCPU, 2e-8);
                    Q::CompareActive(nativeGPU, storedGPU, fixture.geometry, storedGeometry, 2e-8);
                }
                for (const auto count : nativeCPU.characteristicFallbacks)
                    CHECK(count == 0);
            }
        }
    }

    template <int dim>
    void Affine()
    {
        for (bool adaptive : {false, true})
            for (bool acm : {false, true})
            {
                Q::InteriorFixture<dim> fixture(adaptive, true,
                                                adaptive ? Q::D::SfcOrdering::Hilbert : Q::D::SfcOrdering::Morton);
                const auto settings = Q::P1Settings(fixture.geometry, acm, {});
                const Q::C::PreparedDomainGeometry source(fixture.space, fixture.mask);
                const auto cpu = Q::Run(source, fixture.geometry, settings, acm, 0, Q::Profile::Affine, true);
                Q::CheckAffineGradients(cpu, fixture.geometry, acm, adaptive);
                if (!adaptive)
                    Q::CheckAffineResidual(cpu, fixture.geometry, acm);
                const auto other = Q::Run(source, fixture.geometry, settings, acm,
                                          Q::TestDevice() == Q::R::Device::Host() ? 1 : 2, Q::Profile::Affine, true);
                Q::Compare(other, cpu);
                Q::CheckAffineGradients(other, fixture.geometry, acm, adaptive);
                if (!adaptive)
                    Q::CheckAffineResidual(other, fixture.geometry, acm);
            }
    }

    template <int dim>
    void Adaptive()
    {
        for (bool acm : {false, true})
            for (int scenario = 0; scenario < 3; ++scenario)
            {
                const bool solid = scenario != 0;
                Q::Fixture<dim> fixture(true, solid ? Q::Solid::Low : Q::Solid::None, 0,
                                        scenario == 2, scenario == 2, 2,
                                        scenario == 2 ? Q::D::SfcOrdering::Hilbert : Q::D::SfcOrdering::Morton, true);
                if (scenario == 1)
                {
                    CHECK(Q::Global(fixture.geometry.parentOneWalls) > 0);
                    CHECK(Q::Global(fixture.geometry.splitWalls) > 0);
                }
                if constexpr (dim == 3)
                    if (scenario == 0)
                    {
                        Q::I general = 0;
                        for (const auto &faces : fixture.geometry.physical.cells)
                            general += faces.size() > 8;
                        CHECK(Q::Global(general) > 0);
                    }
                auto mode = Modes(acm)[size_t(scenario + 2)];
                mode.viscous = true;
                mode.noSlip = scenario == 1;
                const auto settings = Q::P1Settings(fixture.geometry, acm, mode);
                const Q::C::PreparedDomainGeometry source(fixture.space, fixture.mask);
                const auto cpu = Q::Run(source, fixture.geometry, settings, acm, 0, Q::Profile::Smooth, true);
                const auto other = Q::Run(source, fixture.geometry, settings, acm, 2, Q::Profile::Smooth, true);
                Q::Compare(other, cpu, 2e-8);
                // The characteristic representation is an implementation
                // choice, not a new numerical limiter or a different stencil.
                if (!acm && mode.characteristics)
                {
                    auto alternate = settings;
                    alternate.numerics.gradientCharacteristics = mode.compact ? Q::C::GradientCharacteristics::Dense : Q::C::GradientCharacteristics::MatrixFree;
                    alternate.numerics.characteristicDiagnostics = mode.compact;
                    auto expected = cpu;
                    expected.gradient.clear();
                    Q::Compare(Q::Run(source, fixture.geometry, alternate, acm, 0), expected, 2e-8);
                }
            }
    }

    template <int dim>
    void Couette()
    {
        Q::InteriorFixture<dim> fixture(false, dim == 3, Q::D::SfcOrdering::Hilbert);
        const Q::C::PreparedDomainGeometry source(fixture.space, fixture.mask);
        for (bool acm : {false, true})
        {
            auto settings = Q::P1Settings(fixture.geometry, acm, {});
            const auto base = Q::Run(source, fixture.geometry, settings, acm, 0, Q::Profile::Couette);
            for (bool polynomial : {false, true})
            {
                if (acm && !polynomial)
                    continue; // ACM has direct velocity gradients, no flow5 primitive conversion.
                Q::Mode mode;
                mode.viscous = true;
                mode.polynomialViscosity = polynomial;
                settings = Q::P1Settings(fixture.geometry, acm, mode);
                const auto viscous = Q::Run(source, fixture.geometry, settings, acm, 0, Q::Profile::Couette);
                Q::CheckCouette(viscous, base, fixture.geometry, acm);
                if (Q::TestDevice() != Q::R::Device::Host())
                {
                    const auto gpu = Q::Run(source, fixture.geometry, settings, acm, 2, Q::Profile::Couette);
                    Q::Compare(gpu, viscous, 3e-10);
                    Q::CheckCouette(gpu, base, fixture.geometry, acm);
                }
            }
        }
    }

    template <int dim>
    void EmptyAndOwnership()
    {
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        for (int scenario = 0; scenario < 3; ++scenario)
        {
            const auto solid = scenario == 0 ? Q::Solid::None : scenario == 1 ? Q::Solid::All
                                                                              : Q::Solid::Low;
            Q::Fixture<dim> fixture(false, solid, 0, false, false, scenario == 2 ? 2 : 0);
            const auto &g = fixture.geometry;
            if (mpi.size > 1)
            {
                if (scenario == 2)
                {
                    CHECK(Q::Global(g.ownedHoleGhostActive) > 0);
                    CHECK(Q::Global(Q::ActiveCount(g) == 0 && g.physical.owned > 0) > 0);
                }
                else
                    CHECK(Q::Global(g.physical.owned == 0) > 0);
            }
            for (bool acm : {false, true})
            {
                auto mode = Modes(acm).back();
                const Q::C::PreparedDomainGeometry source(fixture.space, fixture.mask);
                if (scenario == 0)
                {
                    // Every boundary sample is excluded for this all-
                    // extrapolated singleton. Keep the same full-rank LS
                    // rejection as the U baseline, including empty ranks.
                    const auto deficient = Q::P1Settings(g, acm, mode);
                    CHECK_THROWS(Q::C::FiniteVolume(source, deficient, Q::C::EquationSystem::Resolve(deficient.equation)));
                    mode.gradient = "greenGauss";
                }
                const auto settings = Q::P1Settings(g, acm, mode);
                const auto cpu = Q::Run(source, g, settings, acm, 0, Q::Profile::Rest, true);
                const auto other = Q::Run(source, g, settings, acm,
                                          Q::TestDevice() == Q::R::Device::Host() ? 1 : 2, Q::Profile::Rest, true);
                Q::Compare(cpu, other);
                for (const auto &residual : cpu.residual)
                    Q::Check(residual, Q::Matrix::Zero(residual.rows(), residual.cols()));
            }
        }
    }
}

TEST_CASE("Cartesian direct P1 pairs unstructured gradients limiters characteristics and laminar viscosity in 2D")
{
    Paired<2>();
}
TEST_CASE("Cartesian direct P1 pairs unstructured gradients limiters characteristics and laminar viscosity in 3D")
{
    Paired<3>();
}
TEST_CASE("Cartesian least squares reproduces affine physical gradients across rotated coarse-fine patches")
{
    Affine<2>();
    Affine<3>();
}
TEST_CASE("Cartesian P1 adaptive general-face kernels preserve solid receivers and poisoned holes")
{
    Adaptive<2>();
    Adaptive<3>();
}
TEST_CASE("Cartesian laminar viscous heating matches independent Couette stress on rotated roots")
{
    Couette<2>();
    Couette<3>();
}
TEST_CASE("Cartesian P1 supports empty ranks all-solid trees and ghost-active owned-hole walls")
{
    EmptyAndOwnership<2>();
    EmptyAndOwnership<3>();
}

TEST_CASE("Cartesian direct P1 thermal positivity activates on a velocity jump without modal storage")
{
    Q::Fixture<2> fixture(false, Q::Solid::None);
    const Q::C::PreparedDomainGeometry source(fixture.space, fixture.mask);
    for (bool barth : {false, true})
    {
        Q::Mode mode;
        mode.positivity = true;
        mode.limiter = barth ? "Barth" : "none";
        const auto settings = Q::P1Settings(fixture.geometry, false, mode);
        const auto cpu = Q::Run(source, fixture.geometry, settings, false, 0, Q::Profile::Jump);
        for (const auto &stats : cpu.positivity)
            if (barth)
            {
                CHECK(stats.first == 0);
                CHECK(stats.second == 1);
            }
            else
            {
                CHECK(stats.first > 0);
                CHECK(stats.second > 0);
                CHECK(stats.second < 1);
            }
        const auto other = Q::Run(source, fixture.geometry, settings, false,
                                  Q::TestDevice() == Q::R::Device::Host() ? 1 : 2, Q::Profile::Jump);
        Q::Compare(other, cpu, 2e-8);
    }
}

TEST_CASE("Cartesian derived caches bind numerical activity and skip poisoned owned and ghost solids")
{
    using Quantity = Q::C::DerivedQuantity;
    Q::Fixture<2> fixture(false, Q::Solid::Low);
    Q::Mode mode;
    mode.viscous = true;
    const auto settings = Q::P1Settings(fixture.geometry, false, mode);
    const auto equation = Q::C::EquationSystem::Resolve(settings.equation);
    const Q::C::PreparedDomainGeometry source(fixture.space, fixture.mask);
    const Q::C::FiniteVolume plan(source, settings, equation), separatelyPrepared(source, settings, equation);
    const auto same = plan;
    const auto otherMask = Q::Fixture<2>::BuildMask(fixture.space, Q::Solid::Low, 0);
    const Q::C::FiniteVolume other(Q::C::PreparedDomainGeometry(fixture.space, otherMask), settings, equation);
    const Q::C::DerivedRequest request{Quantity::Temperature, Quantity::Pressure, Quantity::MolecularViscosity};
    Q::C::DerivedFields owned(plan.Metrics(), request), ghosts(plan.Metrics(), request, true);
    CHECK_NOTHROW(owned.ValidateFor(same.Metrics()));
    const auto expanded = plan.Metrics().WithCellQuadratures({{2, false, true, true}});
    CHECK(plan.Metrics().SameNumericalDomain(expanded));
    CHECK_NOTHROW(owned.ValidateFor(expanded));
    // Equal geometry/row counts do not alias independently prepared DofSpace
    // publications. The changed-mask case also owns a different DofSpace, so
    // its rejection does not isolate the mask predicate from row identity.
    CHECK_FALSE(plan.Metrics().Space().Same(separatelyPrepared.Metrics().Space()));
    CHECK_THROWS(owned.ValidateFor(separatelyPrepared.Metrics()));
    CHECK_THROWS(owned.ValidateFor(other.Metrics()));
    Q::C::DerivedFields legacy(plan.Metrics().Space(), request);
    CHECK_THROWS(legacy.ValidateFor(plan.Metrics()));
    auto state = Q::Field(plan, 1);
    Q::R::EagerEngine engine(1, std::make_shared<Q::R::AccessTrackingContext>());
    const auto lane = engine.CreateCPUStream();
    auto halo = plan.BindHalo(state.CoupledField());
    for (int pass = 0; pass < 2; ++pass)
    {
        Q::Matrix values(fixture.geometry.physical.owned, 5);
        for (Q::I row = 0; row < values.rows(); ++row)
            values.row(row) = Q::Sample(fixture.geometry, row, false, Q::Profile::Smooth, pass).transpose();
        Q::Upload(state.CoupledField().Owned(), Q::PoisonHoles(fixture.geometry, std::move(values)), lane.Context());
        CHECK_FALSE(owned.Current(state, equation));
        halo.Begin().Wait();
        for (auto *field : {&owned, &ghosts})
        {
            // The prior published temperature remains a legal guess for active
            // rows, while NaN hole states must never enter EOS or guess logic.
            if (pass)
            {
                Q::C::RefreshDerivedFields(engine, lane, state, equation, *field);
                engine.Synchronize();
            }
            else
                CHECK(Q::C::RefreshDerivedFields(state, equation, *field));
            CHECK(field->Current(state, equation));
            const auto read = field->ReadCurrent(state, equation);
            const Q::I offset = field->GhostPart() ? fixture.geometry.physical.owned : 0;
            for (Q::I row = 0; row < field->RowNumber(); ++row)
            {
                const auto u = Q::Sample(fixture.geometry, row + offset, false, Q::Profile::Smooth, pass);
                const double p = .4 * (u[4] - .5 * u.segment<3>(1).squaredNorm() / u[0]);
                const bool active = fixture.geometry.active[size_t(row + offset)];
                CHECK(read.Field(Quantity::Temperature)(row, 0) == doctest::Approx(active ? p / u[0] : 0).epsilon(3e-12));
                CHECK(read.Field(Quantity::Pressure)(row, 0) == doctest::Approx(active ? p : 0).epsilon(3e-12));
                CHECK(read.Field(Quantity::MolecularViscosity)(row, 0) == (active ? .02 : 0));
            }
        }
    }
    // The historical all-active cache remains valid for the actual U owner.
    const Q::C::FiniteVolume stored(Q::C::PreparedDomainGeometry(Q::ActiveBoxes(fixture)), settings, equation);
    Q::C::DerivedFields storedLegacy(stored.Metrics().Space(), request);
    CHECK_NOTHROW(storedLegacy.ValidateFor(stored.Metrics()));
    const auto direct = Q::Run(source, fixture.geometry, settings, false, 0);
    const auto cached = Q::Run(source, fixture.geometry, settings, false, 1, Q::Profile::Smooth, false, true);
    Q::Compare(cached, direct);
    if (Q::TestDevice() != Q::R::Device::Host())
    {
        const auto device = plan.Placed(Q::TestDevice(), {Q::TestDevice(), nullptr});
        CHECK_THROWS(Q::C::DerivedFields(device.Metrics(), request));
        Q::C::AuxiliaryRequest auxiliary;
        auxiliary.derived = request;
        CHECK_THROWS(device.BuildAuxiliaryValues(auxiliary));
        auxiliary.derived = {};
        auxiliary.meanThermodynamics = true;
        CHECK_NOTHROW(device.BuildAuxiliaryValues(auxiliary));
    }
}
