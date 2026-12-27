#include "doctest.h"
#include "CartesianSolidNumericsFixture.hpp"
#include "CFV/Detail/CartesianReconstructionBank.hpp"

namespace
{
    namespace S = CartesianSolidNumericsTest;
    namespace F = S::F;
    namespace R = S::R;
    using I = S::I;
    using Matrix = S::Matrix;

    template <int dim>
    void Reconstruction(int degree, S::T::D::SfcOrdering ordering, bool adaptive, S::SolidCase kind, bool sor,
                        int zeroRootProfile = 0, bool unionSpace = false)
    {
        INFO("dimension=", dim, ", degree=", degree, ", ordering=", int(ordering), ", adaptive=", adaptive, ", solid=", int(kind), ", SOR=", sor);
        S::Fixture<dim> fixture(ordering, adaptive, kind, !adaptive, 2, zeroRootProfile != 0);
        const auto g = unionSpace ? S::Fixture<dim>::BuildGeometry(fixture.space, kind, false) : fixture.geometry;
        auto settings = S::Q::Settings(degree);
        settings.SORInstead = sor;
        settings.sorBlockCells = 3;
        settings.coreFirst = true;
        settings.bcWeight = 1.2;
        settings.boundaryZoneWeights[S::WallZone] = {.8, .15, .04, .01};
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = settings.intOrder;
        options.wbapMirrorZones = {S::WallZone, 7};
        if (unionSpace)
            options.cartesianNumbering = std::make_shared<S::C::CartesianCellNumbering>(
                S::C::CartesianCellNumbering::Build(fixture.space.Cells(), std::vector<uint8_t>(size_t(fixture.space.Cells().NumOwned()), 1)));
        if (zeroRootProfile == 2)
        {
            settings.boundaryZoneWeights[0] = {.65, .2, .03, .01};
            options.wbapMirrorZones = {S::WallZone, 0};
        }
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(fixture.space, fixture.mask, options);
        S::CheckMask(g, metrics);
        if (zeroRootProfile)
        {
            bool hasZeroBoundary = false;
            for (const auto &faces : g.physical.cells)
                for (const auto &face : faces)
                    hasZeroBoundary = hasZeroBoundary || (face.other == DNDS::UnInitIndex && face.zone == 0);
            const auto read = metrics.AcquireRead();
            read.VisitTyped([&](const auto &view)
                            {
                using View = std::decay_t<decltype(view)>;
                if constexpr (std::is_same_v<View, F::CartesianFiniteVolumeView<dim>>)
                {
                    R::Array<double> rule(R::RowLayout::Dense(view.faceRule.RowCount(), 4));
                    {
                        auto write = rule.Write();
                        for (I row = 0; row < rule.RowCount(); ++row)
                            for (I col = 0; col < 4; ++col) write.View()(row, col) = view.faceRule(row, col);
                    }
                    // WBAP consumes boundary policy. A sampling-only bank
                    // deliberately omits both templates and the BC palette.
                    const auto bank = F::Detail::CartesianReconstructionBank<dim>::Build(view.NumericalTopology(),
                        settings, rule, F::ReconstructionCapabilities{false, true, false, false, false}, options.wbapMirrorZones);
                    const auto bankRead = bank.AcquireRead();
                    if (hasZeroBoundary)
                    {
                        // Zone IDs are labels. Class zero is reserved for
                        // interior; a physical zone zero still has class >=1.
                        CHECK(bankRead.View().BoundaryClass(0) > 0);
                        CHECK(bankRead.View().Mirror(0) == (zeroRootProfile == 2));
                    }
                } });
        }
        const auto host = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings);
        const auto resident = S::TestDevice() == R::Device::Host() ? metrics : metrics.Placed(S::TestDevice(), S::Context());
        F::ReconstructionResidencyOptions residency;
        residency.retainHostPayloads = false;
        const auto plan = S::TestDevice() == R::Device::Host() ? host : host.Place(S::TestDevice(), S::Context(), residency, &resident);
        const auto polynomial = S::Q::MakePolynomial(fixture.space, degree);
        const auto [means, original] = S::PolynomialValues(fixture, polynomial, true, &g);
        const I width = original.cols();
        const auto operators = S::Operators(g, settings, polynomial);
        const auto expected = S::Linear(g, operators, means, original);
        auto input = plan.BuildCoefficients(S::Q::Components, S::Layout(ordering, width));
        auto output = plan.BuildCoefficients(S::Q::Components, S::Layout(ordering, width));
        auto rhs = plan.BuildCoefficients(S::Q::Components, S::Layout(ordering, width));
        auto mean = resident.BuildField(S::Layout(ordering, S::Q::Components));
        const Matrix sentinel = Matrix::Constant(metrics.NumCell(), width, S::Sentinel);
        const auto reset = [&]
        {
            S::Upload(input, S::Poison(g, original));
            S::Upload(output.Owned(), sentinel);
            S::Upload(rhs.Owned(), sentinel);
        };
        reset();
        S::Upload(mean, S::Poison(g, means));
        auto hostBoundary = host.BuildBoundaryValues(S::Q::Components);
        {
            auto values = hostBoundary.values.Write();
            I priorFace = -1;
            for (I q = 0; q < host.NumBoundaryQuadrature(); ++q)
            {
                const auto point = host.GetBoundaryQuadrature(q);
                REQUIRE(g.active[size_t(point.cell)]);
                CHECK(point.face >= priorFace);
                priorFace = point.face;
                const auto &faces = g.physical.cells[size_t(point.cell)];
                const auto found = std::find_if(faces.begin(), faces.end(), [&](const auto &face)
                                                { return face.id == point.face; });
                REQUIRE(found != faces.end());
                CHECK(found->other == DNDS::UnInitIndex);
                CHECK((point.normal - found->normal).norm() < 3e-13);
                CHECK(std::abs((point.point - found->center).dot(found->normal)) < 3e-13);
                for (int c = 0; c < S::Q::Components; ++c)
                    values.View()(q, c) = polynomial.Evaluate(point.point, c);
            }
        }
        const auto boundary = S::TestDevice() == R::Device::Host() ? hostBoundary : plan.PlaceBoundaryValues(hostBoundary);
        plan.ApplyLinearOperator(input, output);
        S::Check(g, output.Owned(), expected.action);
        plan.BuildRightHandSide(mean, boundary, rhs);
        S::Check(g, rhs.Owned(), expected.rhs);
        plan.ComputeResidual(rhs, input, output);
        S::Check(g, output.Owned(), expected.rhs - expected.action);
        {
            auto halo = plan.BindHalo(input);
            auto transfer = halo.Begin(S::Context());
            plan.ApplyLocalPreconditioner(input, output);
            transfer.Wait();
        }
        S::Check(g, output.Owned(), expected.inverse);
        for (I cell = 0; cell < metrics.NumCell(); ++cell)
            if (!g.active[size_t(cell)])
                CHECK_THROWS(host.GetCellInverseDiagnostics(cell));

        auto work = plan.BuildWorkspace(S::Q::Components, S::Layout(ordering, width));
        S::Upload(work.temporary.Owned(), sentinel);
        const auto sweep = S::Sweep(g, operators, settings, means, original);
        plan.DoReconstructionIterTo(mean, input, work, boundary);
        S::Check(g, work.temporary.Owned(), sweep);
        plan.CommitReconstruction(input, work);
        S::Check(g, input.Owned(), sweep, std::numeric_limits<double>::quiet_NaN());
        reset();
        S::Upload(work.temporary.Owned(), sentinel);
        R::EagerEngine engine(2);
        const auto stream = S::Stream(engine);
        {
            auto halo = plan.BindHalo(input);
            auto transfer = halo.Begin(S::Context());
            plan.SubmitReconstructionIterTo(engine, stream, mean, input, work, boundary, F::ReconstructionRegion::Core);
            transfer.Wait();
        }
        plan.SubmitReconstructionIterTo(engine, stream, mean, input, work, boundary, F::ReconstructionRegion::HaloDependent);
        engine.Synchronize();
        plan.CheckStatus(work);
        S::Check(g, work.temporary.Owned(), sweep);

        Matrix targets = -.4 * original;
        Eigen::VectorXd penalties(metrics.NumCell());
        for (I cell = 0; cell < metrics.NumCell(); ++cell)
            penalties[cell] = std::array<double, 3>{0, .37, 1}[size_t(cell) % 3];
        auto target = plan.BuildCoefficients(S::Q::Components, S::Layout(ordering, width));
        S::Upload(target, S::Poison(g, targets));
        R::Array<double> alpha(R::RowLayout::Dense(metrics.NumCell(), 1), S::TestDevice());
        S::Upload(alpha, S::Poison(g, penalties));
        const auto limited = S::Sweep(g, operators, settings, means, original, &targets, &penalties);
        reset();
        S::Upload(work.temporary.Owned(), sentinel);
        plan.DoReconstructionIterLimitedTo(mean, input, work, boundary, target, alpha);
        S::Check(g, work.temporary.Owned(), limited);
        auto owner = std::make_unique<F::VariationalReconstructionPlan>(plan);
        owner->SubmitReconstructionIterLimitedTo(engine, stream, mean, input, work, boundary, target, alpha, F::ReconstructionRegion::Core);
        owner->SubmitReconstructionIterLimitedTo(engine, stream, mean, input, work, boundary, target, alpha, F::ReconstructionRegion::HaloDependent);
        owner->SubmitCommitReconstruction(engine, stream, input, work);
        owner.reset();
        engine.Synchronize();
        plan.CheckStatus(work);
        S::Check(g, input.Owned(), limited, std::numeric_limits<double>::quiet_NaN());

        auto limiterWork = plan.BuildWorkspace(S::Q::Components, S::Layout(ordering, width), {0});
        Eigen::VectorXd activation = Eigen::VectorXd::Constant(metrics.NumCell(), .75);
        S::Upload(alpha, S::Poison(g, activation));
        for (int order = degree; order >= 1; --order)
        {
            S::Upload(input, S::Poison(g, original));
            S::Upload(limiterWork.temporary.Owned(), sentinel);
            const auto wanted = S::WBAP(g, settings, original, order, options.wbapMirrorZones, {0}, activation);
            plan.DoLimiterWBAP_3OrderTo(input, limiterWork, order, {}, F::ReconstructionRegion::All, std::cref(alpha), .5);
            S::Check(g, limiterWork.temporary.Owned(), wanted);
            plan.SubmitLimiterWBAP_3OrderTo(engine, stream, input, limiterWork, order, {}, F::ReconstructionRegion::Core, std::cref(alpha), .5);
            plan.SubmitLimiterWBAP_3OrderTo(engine, stream, input, limiterWork, order, {}, F::ReconstructionRegion::HaloDependent, std::cref(alpha), .5);
            engine.Synchronize();
            plan.CheckStatus(limiterWork);
            S::Check(g, limiterWork.temporary.Owned(), wanted);
            if (order == 1 && kind != S::SolidCase::All)
            {
                auto noSolidZones = options.wbapMirrorZones;
                noSolidZones.erase(std::remove(noSolidZones.begin(), noSolidZones.end(), S::WallZone), noSolidZones.end());
                const auto noSolidMirror = S::WBAP(g, settings, original, order, noSolidZones, {0}, activation);
                double difference = (wanted - noSolidMirror).squaredNorm();
                MPI_Allreduce(MPI_IN_PLACE, &difference, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
                CHECK(difference > 1e-15);
            }
        }

        // The zero reconstruction is an independent WBAP fixed point for every
        // degree, including mirrored solid faces and split secondary patches.
        // NaN hole coefficients and indicators must not enter that fixed point.
        const Matrix zero = Matrix::Zero(metrics.NumCellProc(), width);
        S::Upload(input, S::Poison(g, zero));
        S::Upload(alpha, S::Poison(g, Matrix::Ones(metrics.NumCell(), 1)));
        S::Upload(work.temporary.Owned(), sentinel);
        plan.DoLimiterWBAP_3OrderTo(input, work, degree, {}, F::ReconstructionRegion::All, std::cref(alpha), .5);
        S::Check(g, work.temporary.Owned(), zero.topRows(metrics.NumCell()));
        plan.SubmitLimiterWBAP_3OrderTo(engine, stream, input, work, degree, {}, F::ReconstructionRegion::Core, std::cref(alpha), .5);
        plan.SubmitLimiterWBAP_3OrderTo(engine, stream, input, work, degree, {}, F::ReconstructionRegion::HaloDependent, std::cref(alpha), .5);
        engine.Synchronize();
        plan.CheckStatus(work);
        S::Check(g, work.temporary.Owned(), zero.topRows(metrics.NumCell()));
        for (const auto &table : host.StorageReport().tables)
        {
            if (table.name == "moments" || table.name == "faceBasis" || table.name == "matrixAInvB" ||
                table.name == "rawMatrixA" || table.name == "rawMatrixB" || table.name == "localInverse")
                CHECK(table.payloadBytes == 0);
        }
    }
}

TEST_CASE("Cartesian solid reconstruction matches independent active face integration and skips poisoned holes")
{
    for (int degree : {1, 2, 3})
        for (auto ordering : {S::T::D::SfcOrdering::Morton, S::T::D::SfcOrdering::Hilbert})
        {
            Reconstruction<2>(degree, ordering, true, S::SolidCase::Low, degree % 2 == 0);
            Reconstruction<3>(degree, ordering, false, S::SolidCase::High, degree % 2 != 0);
        }
    Reconstruction<2>(3, S::T::D::SfcOrdering::Hilbert, false, S::SolidCase::All, true);
    Reconstruction<3>(2, S::T::D::SfcOrdering::Morton, true, S::SolidCase::All, false);
    Reconstruction<2>(2, S::T::D::SfcOrdering::Morton, true, S::SolidCase::Low, false, 0, true);
}

TEST_CASE("Cartesian default root zone zero retains finite boundary classes weights and mirror policy")
{
    for (int profile : {1, 2})
    {
        Reconstruction<2>(2, S::T::D::SfcOrdering::Morton, true, S::SolidCase::Low, false, profile);
        Reconstruction<3>(2, S::T::D::SfcOrdering::Hilbert, false, S::SolidCase::High, false, profile);
    }
}
