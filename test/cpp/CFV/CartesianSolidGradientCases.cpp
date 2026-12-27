#include "doctest.h"
#include "CartesianSolidNumericsFixture.hpp"
#include "CFV/Plans/LimitedVRPlan.hpp"

namespace
{
    namespace S = CartesianSolidNumericsTest;
    namespace P = S::P;
    namespace F = S::F;
    namespace R = S::R;
    using I = S::I;
    using Matrix = S::Matrix;

    template <int dim>
    void Gradients(S::T::D::SfcOrdering ordering, bool adaptive, S::SolidCase kind, bool rotated, bool unionSpace = false)
    {
        INFO("dimension=", dim, ", ordering=", int(ordering), ", adaptive=", adaptive, ", solid=", int(kind));
        S::Fixture<dim> fixture(ordering, adaptive, kind, rotated);
        const auto g = unionSpace ? S::Fixture<dim>::BuildGeometry(fixture.space, kind, false) : fixture.geometry;
        CHECK(fixture.mask.Faces().NumReceivers() == 0);
        {
            const auto rawRead = fixture.space.Mesh().AcquireRead();
            const auto rawMesh = rawRead.HostView();
            const auto solidRead = fixture.mask.AcquireRead();
            const auto solid = solidRead.HostView();
            for (I cell = 0; cell < rawMesh.ownedCells; ++cell)
                for (const auto &face : solid.faces.CellFaces(cell))
                {
                    // Historical "back" means canonical raw parent zero;
                    // never infer its sign from the English name.
                    CHECK(face.back == (rawMesh.FaceCells(face.face)[0] == cell));
                    const auto metric = rawMesh.FaceGeometry(face.face);
                    S::Point outward = S::Point::Zero();
                    for (int axis = 0; axis < dim; ++axis)
                        outward[axis] = (face.back ? 1 : -1) * metric.normal[size_t(axis)];
                    const auto &faces = g.leafPhysical.cells[size_t(cell)];
                    const auto found = std::find_if(faces.begin(), faces.end(), [&](const auto &expected)
                                                    { return expected.id == face.face; });
                    REQUIRE(found != faces.end());
                    CHECK((outward - found->normal).norm() < 3e-13);
                }
        }
        if (ordering == S::T::D::SfcOrdering::Morton && adaptive && kind == S::SolidCase::Low && !rotated)
        {
            const auto parentOne = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(g.parentOneWalls, MPI_COMM_WORLD);
            const auto split = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(g.splitWalls, MPI_COMM_WORLD);
            CHECK(parentOne > 0);
            CHECK(split > 0);
        }
        F::FiniteVolumeMetricOptions options;
        options.wbapMirrorZones = {S::WallZone, 7};
        if (unionSpace)
            options.cartesianNumbering = std::make_shared<S::C::CartesianCellNumbering>(
                S::C::CartesianCellNumbering::Build(fixture.space.Cells(), std::vector<uint8_t>(size_t(fixture.space.Cells().NumOwned()), 1)));
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(fixture.space, fixture.mask, options);
        S::CheckMask(g, metrics);
        const auto resident = S::TestDevice() == R::Device::Host() ? metrics : metrics.Placed(S::TestDevice(), S::Context());
        constexpr int components = 9;
        auto mean = resident.BuildField(S::Layout(ordering, components));
        auto raw = resident.BuildField(S::Layout(ordering, components * dim));
        auto limited = resident.BuildField(S::Layout(ordering, components * dim));
        const auto means = P::Means(g.physical, components, false);
        S::Upload(mean, S::Poison(g, means));
        const Matrix sentinel = Matrix::Constant(metrics.NumCell(), components * dim, S::Sentinel);
        for (auto method : {F::GradientMethod::GreenGauss, F::GradientMethod::LeastSquares, F::GradientMethod::GGMP})
        {
            const auto host = F::GradientPlan::Prepare(metrics, method);
            const auto plan = host.Placed(resident, S::Context());
            auto packet = host.BuildBoundaryValues(components);
            P::FillBoundary(g.physical, host, packet, components, false);
            const auto boundary = packet.To(S::TestDevice(), S::Context());
            std::vector<P::Operator> operators(size_t(metrics.NumCell()));
            for (I cell = 0; cell < metrics.NumCell(); ++cell)
                operators[size_t(cell)] = P::Assemble(g.physical, cell, method);
            const auto expected = P::Evaluate(g.physical, operators, means, components, false);
            S::Upload(raw.Owned(), sentinel);
            plan.Evaluate(mean, boundary, raw);
            S::Check(g, raw.Owned(), expected);
            auto work = plan.BuildWorkspace(components);
            R::EagerEngine engine(2);
            const auto stream = S::Stream(engine);
            S::Upload(raw.Owned(), sentinel);
            S::Upload(limited.Owned(), sentinel);
            {
                auto halo = resident.BindHalo(mean);
                auto transfer = halo.Begin(S::Context());
                plan.Evaluate(engine, stream, mean, boundary, raw, work, F::ReconstructionRegion::Core);
                transfer.Wait();
            }
            plan.Evaluate(engine, stream, mean, boundary, raw, work, F::ReconstructionRegion::HaloDependent);
            engine.Synchronize();
            S::Check(g, raw.Owned(), expected);
            plan.EvaluateBarth(engine, stream, mean, boundary, raw, limited, work);
            engine.Synchronize();
            S::Check(g, limited.Owned(), P::Barth(g.physical, means, expected));
            // A sole operator owner may retire after enqueue; the retained
            // metric publication also owns the solid mask during execution.
            auto owner = std::make_unique<F::GradientPlan>(host.Placed(resident, S::Context()));
            auto ownedWork = owner->BuildWorkspace(components);
            owner->Evaluate(engine, stream, mean, boundary, raw, ownedWork);
            owner.reset();
            engine.Synchronize();
            S::Check(g, raw.Owned(), expected);
        }
        // Excluding only the solid wall samples still leaves a full rank LS
        // stencil for these half-domain fixtures. Poison excluded BC packets.
        const auto weighted = F::GradientPlan::Prepare(metrics, F::GradientMethod::LeastSquares, 1e-13, {}, {1, -1}, {S::WallZone});
        const auto weightedPlan = weighted.Placed(resident, S::Context());
        auto packet = weighted.BuildBoundaryValues(components);
        P::FillBoundary(g.physical, weighted, packet, components, false, {S::WallZone});
        const auto boundary = packet.To(S::TestDevice(), S::Context());
        const auto ops = P::Assemble(g.physical, F::GradientMethod::LeastSquares, {1, -1}, 1e-13, {S::WallZone});
        S::Upload(raw.Owned(), sentinel);
        weightedPlan.Evaluate(mean, boundary, raw);
        S::Check(g, raw.Owned(), P::Evaluate(g.physical, ops, means, components, false));

        const auto host = F::GradientPlan::Prepare(metrics);
        const auto plan = host.Placed(resident, S::Context());
        auto input = resident.BuildField(S::Layout(ordering, components * dim));
        const auto inputValues = P::InputGradients(g.physical, components);
        S::Upload(input, S::Poison(g, inputValues));
        R::Array<double> indicator(R::RowLayout::Dense(metrics.NumCell(), 1), S::TestDevice());
        Eigen::VectorXd activation = Eigen::VectorXd::Constant(metrics.NumCell(), .75);
        S::Upload(indicator, S::Poison(g, activation));
        auto work = plan.BuildWorkspace(components, {1}, true);
        R::EagerEngine engine(2);
        const auto stream = S::Stream(engine);
        S::Upload(limited.Owned(), sentinel);
        plan.LimitWBAP3(engine, stream, input, limited, work, {}, F::ReconstructionRegion::Core, std::cref(indicator), .5, 3.25);
        plan.LimitWBAP3(engine, stream, input, limited, work, {}, F::ReconstructionRegion::HaloDependent, std::cref(indicator), .5, 3.25);
        engine.Synchronize();
        plan.CheckStatus(work);
        S::Check(g, limited.Owned(), P::WBAP(g.physical, inputValues, options.wbapMirrorZones, true, false, activation));

        std::vector<uint8_t> used(size_t(metrics.NumFaceProc()), 0);
        for (const auto &faces : g.physical.cells)
            for (const auto &face : faces)
                if (face.other != DNDS::UnInitIndex || std::find(options.wbapMirrorZones.begin(), options.wbapMirrorZones.end(), face.zone) != options.wbapMirrorZones.end())
                    used[size_t(face.id)] = 1;
        auto transform = host.BuildFaceTransform(2, 3);
        {
            auto forward = transform.forward.Write(), inverse = transform.inverse.Write();
            for (I face = 0; face < metrics.NumFaceProc(); ++face)
            {
                const Eigen::Matrix3d a = P::Characteristic(face), b = a.inverse();
                for (int col = 0; col < 3; ++col)
                    for (int row = 0; row < 3; ++row)
                    {
                        forward.View()(face, row + 3 * col) = used[size_t(face)] ? a(row, col) : std::numeric_limits<double>::quiet_NaN();
                        inverse.View()(face, row + 3 * col) = used[size_t(face)] ? b(row, col) : std::numeric_limits<double>::quiet_NaN();
                    }
            }
        }
        host.FinalizeFaceTransform(transform, true);
        const auto placedTransform = plan.PlaceFaceTransform(transform, S::Context());
        auto characteristicWork = plan.BuildWorkspace(components, {1}, true);
        S::Upload(limited.Owned(), sentinel);
        plan.LimitWBAP3(engine, stream, input, limited, characteristicWork, std::cref(placedTransform),
                        F::ReconstructionRegion::All, std::cref(indicator), .5, 3.25);
        engine.Synchronize();
        plan.CheckStatus(characteristicWork);
        S::Check(g, limited.Owned(), P::WBAP(g.physical, inputValues, options.wbapMirrorZones, true, true, activation));

        auto settings = S::Q::Settings(3, metrics.IntegrationOrder());
        F::ReconstructionCapabilities capabilities;
        capabilities.sweeps = capabilities.wbap = capabilities.linearSystem = capabilities.localPreconditioner = capabilities.inverseDiagnostics = false;
        const auto reconstruction = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, capabilities);
        const I modes = reconstruction.NRecDOF();
        auto coefficients = resident.BuildField(S::Layout(ordering, components * modes));
        Matrix wanted = Matrix::Zero(metrics.NumCellProc(), components * modes);
        for (I cell = 0; cell < wanted.rows(); ++cell)
            for (int c = 0; c < components; ++c)
                wanted.row(cell).segment(c * modes, dim) = .5 * g.physical.side[size_t(cell)] *
                                                           inputValues.row(cell).segment(c * dim, dim) * g.physical.axes.topLeftCorner(dim, dim);
        S::Upload(coefficients.Owned(), Matrix::Constant(metrics.NumCell(), components * modes, S::Sentinel));
        Matrix selected = Matrix::Constant(metrics.NumCell(), components * modes, S::Sentinel);
        selected.middleCols(2 * modes, 3 * modes) = wanted.topRows(metrics.NumCell()).middleCols(2 * modes, 3 * modes);
        plan.SetLinearCoefficients(engine, stream, input, reconstruction, coefficients, 2, 3);
        engine.Synchronize();
        S::Check(g, coefficients.Owned(), selected);
        plan.ConvertToCoefficients(engine, stream, input, reconstruction, coefficients);
        engine.Synchronize();
        S::Check(g, coefficients.Owned(), wanted.topRows(metrics.NumCell()));
        S::Upload(coefficients, S::Poison(g, wanted));
        S::Upload(raw.Owned(), sentinel);
        S::Upload(raw.Ghost(), Matrix::Constant(metrics.Cells().NumGhost(), components * dim, S::Sentinel));
        plan.ExtractLinearGradients(engine, stream, coefficients, reconstruction, raw);
        plan.ExtractLinearGradients(engine, stream, coefficients, reconstruction, raw, true);
        engine.Synchronize();
        S::Check(g, raw.Owned(), inputValues.topRows(metrics.NumCell()));
        S::Check(g, raw.Ghost(), inputValues.bottomRows(metrics.Cells().NumGhost()), S::Sentinel, metrics.NumCell());
        const auto unmasked = F::FiniteVolumePlan::ConstructMetrics(S::G::MeshFacade(fixture.space));
        const auto wrongRec = F::VariationalReconstructionPlan::ConstructRecCoeff(unmasked, settings, capabilities);
        const auto version = raw.Owned().Version();
        CHECK_THROWS(plan.ExtractLinearGradients(engine, stream, coefficients, wrongRec, raw));
        CHECK(raw.Owned().Version() == version);
        for (const auto &table : host.StorageReport().tables)
            CHECK(table.name != "Gradient/weights");
    }

    template <int dim>
    void Scalar(S::T::D::SfcOrdering ordering)
    {
        S::Fixture<dim> fixture(ordering, true, S::SolidCase::Low, false);
        const auto &g = fixture.geometry;
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(fixture.space, fixture.mask);
        const auto resident = S::TestDevice() == R::Device::Host() ? metrics : metrics.Placed(S::TestDevice(), S::Context());
        const auto plan = F::LimitedVRPlan::Prepare(metrics).Placed(resident, S::Context());
        auto values = resident.BuildField(S::Layout(ordering, 4));
        auto output = resident.BuildField(S::Layout(ordering, 4));
        Matrix input(metrics.NumCellProc(), 4);
        for (I cell = 0; cell < input.rows(); ++cell)
            for (I col = 0; col < 4; ++col)
                input(cell, col) = .05 * (1 + int(fixture.space.Cells().LocalToGlobal(g.cellToLeaf[size_t(cell)]) % 7)) + .03 * col;
        Matrix expected = input.topRows(metrics.NumCell());
        for (I cell = 0; cell < metrics.NumCell(); ++cell)
            for (const auto &face : g.physical.cells[size_t(cell)])
                if (face.other != DNDS::UnInitIndex)
                    for (int col : {0, 1, 3})
                        expected(cell, col) = std::max(expected(cell, col), input(face.other, col));
        S::Upload(values, S::Poison(g, input));
        S::Upload(output.Owned(), Matrix::Constant(metrics.NumCell(), 4, S::Sentinel));
        R::EagerEngine engine(2);
        const auto stream = S::Stream(engine);
        plan.NeighborMaximum(engine, stream, values, output, {true, true, false, true}, false, false, {1, 1, 1, 1}, F::ReconstructionRegion::Core);
        plan.NeighborMaximum(engine, stream, values, output, {true, true, false, true}, false, false, {1, 1, 1, 1}, F::ReconstructionRegion::HaloDependent);
        engine.Synchronize();
        S::Check(g, output.Owned(), expected);

        auto settings = F::LimitedVRSettings::ForVariant("v3");
        settings.weakAlphaMax = .5;
        REQUIRE(settings.GateWidth() == 4);
        auto scalar = resident.BuildField(S::Layout(ordering, 2));
        S::Upload(scalar, S::Poison(g, Matrix::Ones(metrics.NumCellProc(), 2)));
        R::Array<double> prior(R::RowLayout::Dense(metrics.NumCell(), 3), S::TestDevice());
        S::Upload(prior, S::Poison(g, Matrix::Zero(metrics.NumCell(), 3)));
        Matrix seeds = Matrix::Zero(metrics.NumCell(), 4);
        seeds.col(3) = expected.col(3);
        S::Upload(output.Owned(), Matrix::Constant(metrics.NumCell(), 4, S::Sentinel));
        plan.BuildExtremumSeeds(engine, stream, scalar, values, prior, output, settings);
        engine.Synchronize();
        S::Check(g, output.Owned(), seeds);

        R::Array<double> history(R::RowLayout::Dense(metrics.NumCell(), 3), S::TestDevice());
        R::Array<double> penalty(R::RowLayout::Dense(metrics.NumCell(), 1), S::TestDevice());
        S::Upload(history, Matrix::Constant(metrics.NumCell(), 3, S::Sentinel));
        S::Upload(penalty, Matrix::Constant(metrics.NumCell(), 1, S::Sentinel));
        plan.PublishNeighborMaximum(engine, stream, values, {true, true, false, true}, false, false,
                                    {1, 1, 1, 1}, F::ReconstructionRegion::All, {}, 0, history, penalty, {1, 1, 0, false, true});
        engine.Synchronize();
        Matrix expectedHistory(metrics.NumCell(), 3), expectedPenalty(metrics.NumCell(), 1);
        expectedHistory.col(0) = expected.col(0);
        expectedHistory.col(1) = expected.col(1);
        expectedHistory.col(2) = expected.col(3);
        for (I cell = 0; cell < metrics.NumCell(); ++cell)
            expectedPenalty(cell, 0) = expectedHistory.row(cell).maxCoeff();
        S::Check(g, history, expectedHistory);
        S::Check(g, penalty, expectedPenalty);
    }
}

TEST_CASE("Cartesian solid gradient operators never consume hole values and preserve inactive outputs")
{
    for (auto ordering : {S::T::D::SfcOrdering::Morton, S::T::D::SfcOrdering::Hilbert})
    {
        Gradients<2>(ordering, false, S::SolidCase::High, true);
        Gradients<3>(ordering, true, S::SolidCase::Low, false);
        Scalar<2>(ordering);
        Scalar<3>(ordering);
    }
    Gradients<2>(S::T::D::SfcOrdering::Morton, true, S::SolidCase::All, false);
    Gradients<3>(S::T::D::SfcOrdering::Hilbert, false, S::SolidCase::All, true);
    Gradients<2>(S::T::D::SfcOrdering::Morton, true, S::SolidCase::Low, false, true);
}

TEST_CASE("Cartesian solid numerical publications distinguish masks while retaining placement identity")
{
    S::Fixture<2> fixture(S::T::D::SfcOrdering::Morton, true, S::SolidCase::Low, false);
    const auto otherMask = S::Fixture<2>::BuildMask(fixture.space, S::SolidCase::High);
    const auto metrics = F::FiniteVolumePlan::ConstructMetrics(fixture.space, fixture.mask);
    const auto other = F::FiniteVolumePlan::ConstructMetrics(fixture.space, otherMask);
    CHECK_FALSE(metrics.Cells().SameOrder(other.Cells()));
    CHECK_FALSE(metrics.SameNumericalDomain(other));
    const auto resident = S::TestDevice() == R::Device::Host() ? metrics : metrics.Placed(S::TestDevice(), S::Context());
    CHECK(metrics.SameNumericalDomain(resident));
    const auto gradient = F::GradientPlan::Prepare(metrics);
    CHECK_THROWS(gradient.Placed(other, R::ExecutionContext::Host()));
    const auto foreignSpace = S::P::Space<2>(S::T::D::SfcOrdering::Morton, true, 2, 1, MPI_COMM_WORLD, false);
    CHECK_THROWS(F::FiniteVolumePlan::ConstructMetrics(foreignSpace, fixture.mask));
}
