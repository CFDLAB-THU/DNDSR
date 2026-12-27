#include "CartesianTreeFixture.hpp"

namespace
{
    namespace T = CartesianTreeCauchyTest;
    template <int dim>
    void Paired()
    {
        for (bool acm : {false, true})
            for (int variant = 0; variant < 3; ++variant)
            {
                INFO("dimension=", dim, ", acm=", acm, ", variant=", variant);
                const bool solid = variant != 0, constant = variant == 0;
                T::Fixture<dim> fixture(false, solid ? T::Solid::Low : T::Solid::None, 0, variant == 1);
                const auto settings = T::Settings(fixture.geometry, acm, false, variant);
                const auto equation = T::C::EquationSystem::Resolve(settings.equation);
                const T::C::FiniteVolume tree(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), settings, equation);
                const T::C::FiniteVolume stored(T::C::PreparedDomainGeometry(T::ActiveBoxes(fixture)), settings, equation);
                CHECK(tree.PreparedGeometry().IsCartesian());
                CHECK_FALSE(stored.PreparedGeometry().IsCartesian());
                T::CheckBoundary(tree, fixture.geometry);
                const auto &g = fixture.geometry.physical;
                const auto centers = T::Centers(stored);
                std::vector<T::I> treeRows;
                for (T::I row = 0; row < stored.Metrics().NumCell(); ++row)
                {
                    const auto found = std::find_if(g.centers.begin(), g.centers.begin() + g.owned,
                                                    [&](const auto &center)
                                                    { return (center - centers[size_t(row)]).norm() < 2e-12; });
                    REQUIRE(found != g.centers.begin() + g.owned);
                    const auto leaf = T::I(found - g.centers.begin());
                    REQUIRE(fixture.geometry.active[size_t(leaf)]);
                    treeRows.push_back(std::count(fixture.geometry.active.begin(), fixture.geometry.active.begin() + leaf, uint8_t(1)));
                }
                const std::vector<uint8_t> storedActive(centers.size(), 1);
                const bool capture = variant != 2, auxiliary = variant != 0;
                const auto nativeCPU = T::Run(tree, g.centers, fixture.geometry.active, acm, variant, 0, capture, auxiliary, constant);
                const auto storedCPU = T::Run(stored, centers, storedActive, acm, variant, 0, capture, auxiliary, constant);
                for (int pass = 0; pass < 2; ++pass)
                {
                    T::Check(nativeCPU.residual[size_t(pass)], T::Expected(fixture.geometry, acm, pass, constant));
                    T::Matrix selected(stored.Metrics().NumCell(), acm ? 4 : 5);
                    for (T::I row = 0; row < selected.rows(); ++row)
                        selected.row(row) = nativeCPU.residual[size_t(pass)].row(treeRows[size_t(row)]);
                    T::Check(storedCPU.residual[size_t(pass)], selected);
                    if (constant)
                        T::Check(selected, T::Matrix::Zero(selected.rows(), selected.cols()));
                }
                const auto worker = T::Run(tree, g.centers, fixture.geometry.active, acm, variant, 1, capture, auxiliary, constant);
                for (int pass = 0; pass < 2; ++pass)
                    T::Check(worker.residual[size_t(pass)], nativeCPU.residual[size_t(pass)]);
                if (T::TestDevice() != T::R::Device::Host())
                {
                    const auto nativeGPU = T::Run(tree, g.centers, fixture.geometry.active, acm, variant, 2, capture, auxiliary, constant);
                    const auto storedGPU = T::Run(stored, centers, storedActive, acm, variant, 2, capture, auxiliary, constant);
                    for (int pass = 0; pass < 2; ++pass)
                    {
                        T::Check(nativeGPU.residual[size_t(pass)], nativeCPU.residual[size_t(pass)], 2e-10);
                        T::Check(storedGPU.residual[size_t(pass)], storedCPU.residual[size_t(pass)], 2e-10);
                    }
                }
            }
    }
}

TEST_CASE("Cartesian P0 Execute pairs real uniform unstructured grids for ACM and compressible flow in 2D")
{
    Paired<2>();
}

TEST_CASE("Cartesian P0 Execute pairs real uniform unstructured grids for ACM and compressible flow in 3D")
{
    Paired<3>();
}

TEST_CASE("Cartesian P0 CUDA mappings share the existing numerical kernel and field contract")
{
    if (T::TestDevice() == T::R::Device::Host())
        return;
    T::Fixture<2> fixture(false, T::Solid::Low);
    const auto good = T::Settings(fixture.geometry, false);
    const auto equation = T::C::EquationSystem::Resolve(good.equation);
    const T::R::ExecutionContext context{T::TestDevice(), nullptr};
    const auto &g = fixture.geometry.physical;
    const T::C::FiniteVolume baseline(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), good, equation);
    const auto expected = T::Run(baseline, g.centers, fixture.geometry.active, false, 0, 0, true, true, false);
    for (int selector = 0; selector < 4; ++selector)
    {
        auto settings = good;
        auto &kernel = settings.execution.kernels;
        if (selector == 0)
            kernel.rhsMapping = "ctaSegments";
        if (selector == 1)
        {
            kernel.rhsMapping = "ctaSegments";
            kernel.rhsDoubleBuffer = true;
        }
        if (selector == 2)
            kernel.rhsHoistFaceRows = true;
        if (selector == 3)
        {
            kernel.rhsMapping = "ctaSegments";
            kernel.rhsReduction = "warpTree";
        }
        const T::C::FiniteVolume host(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), settings, equation);
        const auto actual = T::Run(host, g.centers, fixture.geometry.active, false, 0, 2, true, true, false);
        for (int pass = 0; pass < 2; ++pass)
            T::Check(actual.residual[size_t(pass)], expected.residual[size_t(pass)], 2e-10);
    }
    const T::C::FiniteVolume host(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), good, equation);
    const auto plan = host.Placed(T::TestDevice(), context);
    for (const auto &layout : {T::R::RowLayout::ColMajor(0, 5, {8, 1}), T::R::RowLayout::TiledColMajor(0, 5, 32)})
    {
        auto unsupported = T::C::EquationDofs::Coupled(equation.Schema(), plan.Metrics().BuildField(layout));
        CHECK_THROWS(plan.BuildWorkspace(unsupported));
    }
    auto supported = T::C::EquationDofs::Coupled(equation.Schema(), plan.Metrics().BuildField(T::R::RowLayout::Dense(0, 5)));
    CHECK_NOTHROW(plan.BuildWorkspace(supported));
}

TEST_CASE("Cartesian P0 rejects equal-sized foreign state and workspace owners before changing residuals")
{
    T::Fixture<2> a(false, T::Solid::None), b(false, T::Solid::None);
    const auto settings = T::Settings(a.geometry, false);
    const auto equation = T::C::EquationSystem::Resolve(settings.equation);
    const T::C::FiniteVolume first(T::C::PreparedDomainGeometry(a.space, a.mask), settings, equation);
    const T::C::FiniteVolume second(T::C::PreparedDomainGeometry(b.space, b.mask), settings, equation);
    REQUIRE(first.Metrics().NumCell() == second.Metrics().NumCell());
    auto own = T::C::EquationDofs::Coupled(equation.Schema(), first.Metrics().BuildField(5));
    auto foreign = T::C::EquationDofs::Coupled(equation.Schema(), second.Metrics().BuildField(5));
    CHECK_THROWS(first.BuildReconstructionState(foreign));
    CHECK_THROWS(first.BuildWorkspace(foreign));
    auto ownReconstruction = first.BuildReconstructionState(own), foreignReconstruction = second.BuildReconstructionState(foreign);
    auto ownWorkspace = first.BuildWorkspace(own), foreignWorkspace = second.BuildWorkspace(foreign);
    auto residual = T::C::EquationDofOperations::NewVector(own);
    {
        auto values = own.CoupledField().Owned().Write(), other = foreign.CoupledField().Owned().Write();
        auto output = residual.CoupledField().Owned().Write();
        const auto constant = T::State(T::Point::Zero(), false, 0, true);
        for (T::I row = 0; row < first.Metrics().NumCell(); ++row)
            for (T::I col = 0; col < 5; ++col)
            {
                values.View()(row, col) = other.View()(row, col) = constant[col];
                output.View()(row, col) = T::Sentinel;
            }
    }
    T::C::DomainExecutionContext context(settings.execution);
    CHECK_THROWS(first.Execute(own, *foreignReconstruction, *ownWorkspace, context, T::C::FiniteVolumeEvaluation::Spatial(residual)));
    CHECK_THROWS(first.Execute(own, *ownReconstruction, *foreignWorkspace, context, T::C::FiniteVolumeEvaluation::Spatial(residual)));
    {
        const auto output = residual.CoupledField().Owned().Read();
        for (T::I row = 0; row < first.Metrics().NumCell(); ++row)
            for (T::I col = 0; col < 5; ++col)
                CHECK(output.View()(row, col) == T::Sentinel);
    }
    CHECK_NOTHROW(first.Execute(own, *ownReconstruction, *ownWorkspace, context, T::C::FiniteVolumeEvaluation::Spatial(residual)));
    const auto output = residual.CoupledField().Owned().Read();
    for (T::I row = 0; row < first.Metrics().NumCell(); ++row)
        for (T::I col = 0; col < 5; ++col)
            CHECK(std::abs(output.View()(row, col)) < 4e-11);
}

TEST_CASE("Boundary packets alias separately prepared plans only for the same geometry and solid publication")
{
    T::Fixture<2> fixture(false, T::Solid::None), other(false, T::Solid::None);
    const auto settings = T::Settings(fixture.geometry, false);
    const auto equation = T::C::EquationSystem::Resolve(settings.equation);
    const T::C::FiniteVolume first(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), settings, equation);
    const T::C::FiniteVolume same(T::C::PreparedDomainGeometry(fixture.space, fixture.mask), settings, equation);
    const T::C::FiniteVolume foreign(T::C::PreparedDomainGeometry(other.space, other.mask), settings, equation);
    const auto differentMask = T::T::CartesianSolidMask<2>::Prepare(fixture.space, {});
    const T::C::FiniteVolume changed(T::C::PreparedDomainGeometry(fixture.space, differentMask), settings, equation);
    const auto publish = [](const auto &plan)
    {
        auto packet = plan.BuildBoundaryInputs();
        for (auto *field : {&packet.FaceCenterValues(), &packet.QuadratureValues()})
        {
            auto write = field->CoupledField().Owned().Write();
            const auto constant = T::State(T::Point::Zero(), false, 0, true);
            for (T::I row = 0; row < write.View().RowCount(); ++row)
                for (T::I col = 0; col < 5; ++col)
                    write.View()(row, col) = constant[col];
        }
        plan.PublishBoundaryInputs(packet, .25);
        return packet;
    };
    auto packet = publish(first);
    const auto alias = same.AliasBoundaryInputs(packet);
    CHECK(alias.SamePublication(packet));
    CHECK(alias.FaceCenterValues().CoupledField().Owned().SharedStorage() == packet.FaceCenterValues().CoupledField().Owned().SharedStorage());
    CHECK_NOTHROW(same.ValidateBoundaryInputs(alias, .25));
    CHECK_THROWS(foreign.AliasBoundaryInputs(packet));
    CHECK_THROWS(changed.AliasBoundaryInputs(packet));
    {
        auto write = packet.FaceCenterValues().CoupledField().Owned().Write();
        if (write.View().RowCount())
            write.View()(0, 0) += .01;
    }
    CHECK_THROWS(same.AliasBoundaryInputs(packet));

    // Existing pMG consumers use different reconstruction plans on one U owner.
    // A center-only consumer keeps the fine packet's quadrature section alive.
    const auto mesh = T::ActiveBoxes(fixture);
    auto fineSettings = settings;
    fineSettings.numerics.reconstruction = "variational";
    fineSettings.numerics.cfv.maxOrder = 2;
    fineSettings.numerics.cfv.intOrder = 3;
    const T::C::FiniteVolume fine(mesh, fineSettings, equation), coarse(mesh, settings, equation);
    auto incoming = publish(fine);
    const auto coarsePacket = coarse.AliasBoundaryInputs(incoming);
    CHECK(coarsePacket.SamePublication(incoming));
    CHECK(coarsePacket.QuadratureValues().CoupledField().Owned().SharedStorage() == incoming.QuadratureValues().CoupledField().Owned().SharedStorage());
    CHECK(coarsePacket.FaceCenterValues().CoupledField().Owned().SharedStorage() == incoming.FaceCenterValues().CoupledField().Owned().SharedStorage());
    CHECK_NOTHROW(coarse.ValidateBoundaryInputs(coarsePacket, .25));
    const auto centersOnly = publish(coarse);
    CHECK_THROWS(fine.AliasBoundaryInputs(centersOnly));
}
