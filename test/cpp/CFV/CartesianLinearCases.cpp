#include "doctest.h"
#include "CartesianPolynomialFixture.hpp"
#include <limits>

namespace CartesianLinearTest
{
    DNDS::Runtime::Device TestDevice();
}

namespace
{
    namespace P = CartesianPolynomialTest;
    namespace F = P::F;
    namespace R = P::R;
    using I = DNDS::index;

    template <int dim>
    void CheckLinear(int degree, P::T::D::SfcOrdering ordering, bool adaptive, bool rotated,
                     bool derivativePenalty = false, bool truncate = false, unsigned level = 1)
    {
        INFO("dimension=", dim, ", degree=", degree, ", ordering=", int(ordering), ", adaptive=", adaptive,
             ", rotated=", rotated, ", boundary penalties=", derivativePenalty, ", truncated=", truncate, ", level=", level);
        const auto device = CartesianLinearTest::TestDevice();
        const auto context = device == R::Device::Host() ? R::ExecutionContext::Host() : R::ExecutionContext::CUDA(device.ordinal);
        const auto space = P::T::Space<dim>(ordering, adaptive, rotated, level);
        auto settings = P::Settings(degree);
        if (derivativePenalty)
        {
            settings.bcWeight = 1.3;
            settings.boundaryDerivativeWeights = {.7, .4, .2, .1};
        }
        if (truncate)
            settings.svdTolerance = 1;
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = settings.intOrder;
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(space), options);
        const auto host = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings);
        const auto placedMetrics = device == R::Device::Host() ? metrics : metrics.Placed(device, context);
        F::ReconstructionResidencyOptions residency;
        residency.retainHostPayloads = false;
        const auto placed = [&](const F::VariationalReconstructionPlan &source)
        { return device == R::Device::Host() ? source : source.Place(device, context, residency, &placedMetrics); };
        const auto plan = placed(host);
        const auto polynomial = P::MakePolynomial(space, degree);
        const I width = polynomial.Modes() * P::Components;
        const auto layout = ordering == P::T::D::SfcOrdering::Morton ? R::RowLayout::Dense(metrics.NumCell(), width, width + 5) : R::RowLayout::ColMajorWithPitch(metrics.NumCell(), width, metrics.NumCellProc() + 3);
        auto means = metrics.BuildField(P::Components), coefficients = host.BuildCoefficients(P::Components, layout);
        auto boundary = host.BuildBoundaryValues(P::Components);
        P::Fill(space, host, polynomial, means, coefficients, boundary, true);
        const auto expected = P::Linear(space, settings, polynomial, means, coefficients);
        auto input = plan.BuildCoefficients(P::Components, layout), actual = plan.BuildCoefficients(P::Components, layout);
        auto rhs = plan.BuildCoefficients(P::Components, layout), inspected = host.BuildCoefficients(P::Components, layout);
        auto inputMeans = placedMetrics.BuildField(P::Components);
        input.Owned().CopyFrom(coefficients.Owned(), context).Wait();
        input.Ghost().CopyFrom(coefficients.Ghost(), context).Wait();
        inputMeans.Owned().CopyFrom(means.Owned(), context).Wait();
        inputMeans.Ghost().CopyFrom(means.Ghost(), context).Wait();
        const auto inputBoundary = device == R::Device::Host() ? boundary : plan.PlaceBoundaryValues(boundary);
        const auto check = [&](const F::FVField &field, const Eigen::MatrixXd &want)
        {
            inspected.Owned().CopyFrom(field.Owned(), context).Wait();
            P::CheckField(inspected, want, 8e-10);
        };
        plan.ApplyLinearOperator(input, actual);
        check(actual, expected.action);
        plan.BuildRightHandSide(inputMeans, inputBoundary, rhs);
        check(rhs, expected.rhs);
        plan.ComputeResidual(rhs, input, actual);
        check(actual, expected.rhs - expected.action);
        plan.ApplyLocalPreconditioner(input, actual);
        check(actual, expected.inverse);
        // A block-local inverse must not acquire ghost input or output. A halo
        // owns the input ghost writer while the inverse consumes owned values.
        {
            auto binding = plan.BindHalo(input);
            auto transfer = binding.Begin(context);
            plan.ApplyLocalPreconditioner(input, actual);
            transfer.Wait();
        }
        check(actual, expected.inverse);

        // Selective capability preparation must implement the original raw
        // operator even when the filtered inverse has discarded every mode.
        const auto rawHost = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, {false, false, true, false, false});
        const auto inverseHost = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, {false, false, false, true, false});
        const auto raw = placed(rawHost), inverse = placed(inverseHost);
        auto rawBoundary = rawHost.BuildBoundaryValues(P::Components);
        rawBoundary.values.CopyFrom(boundary.values).Wait();
        const auto rawBC = device == R::Device::Host() ? rawBoundary : raw.PlaceBoundaryValues(rawBoundary);
        raw.ApplyLinearOperator(input, actual);
        check(actual, expected.action);
        raw.BuildRightHandSide(inputMeans, rawBC, rhs);
        check(rhs, expected.rhs);
        raw.ComputeResidual(rhs, input, actual);
        check(actual, expected.rhs - expected.action);
        inverse.ApplyLocalPreconditioner(input, actual);
        check(actual, expected.inverse);
        const auto version = actual.Owned().Version();
        CHECK_THROWS(raw.ApplyLocalPreconditioner(input, actual));
        CHECK_THROWS(inverse.ApplyLinearOperator(input, actual));
        CHECK_THROWS(raw.GetInverseDiagnostics());
        CHECK(actual.Owned().Version() == version);

        if (truncate)
        {
            CHECK(expected.inverse.isZero());
            double actionNorm = expected.action.squaredNorm();
            MPI_Allreduce(MPI_IN_PLACE, &actionNorm, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            CHECK(actionNorm > 0);
            const auto diagnostics = host.GetInverseDiagnostics();
            CHECK(diagnostics.cells > 0);
            CHECK(diagnostics.rankZeroCells == diagnostics.cells);
            CHECK(diagnostics.rankCounts[0] == diagnostics.cells);
            const auto diagnosticHost = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, {false, false, false, false, true});
            const auto diagnostic = placed(diagnosticHost);
            CHECK(diagnostic.GetInverseDiagnostics().rankCounts == diagnostics.rankCounts);
            for (I cell = 0; cell < metrics.NumCell(); ++cell)
            {
                CHECK(diagnosticHost.GetCellInverseDiagnostics(cell).rank == 0);
                if (device != R::Device::Host())
                    CHECK_THROWS(diagnostic.GetCellInverseDiagnostics(cell));
            }
        }
    }

    void CheckRejectedInput()
    {
        const auto device = CartesianLinearTest::TestDevice();
        const auto context = device == R::Device::Host() ? R::ExecutionContext::Host() : R::ExecutionContext::CUDA(device.ordinal);
        const auto space = P::T::Space<2>(P::T::D::SfcOrdering::Hilbert, true, true);
        const auto settings = P::Settings(2);
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = settings.intOrder;
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(space), options);
        const auto host = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings);
        const auto placedMetrics = device == R::Device::Host() ? metrics : metrics.Placed(device, context);
        const auto plan = device == R::Device::Host() ? host : host.Place(device, context, {}, &placedMetrics);
        const auto polynomial = P::MakePolynomial(space, 2);
        auto means = metrics.BuildField(P::Components), coefficients = host.BuildCoefficients(P::Components);
        auto boundary = host.BuildBoundaryValues(P::Components);
        P::Fill(space, host, polynomial, means, coefficients, boundary, true);
        auto input = plan.BuildCoefficients(P::Components), output = plan.BuildCoefficients(P::Components);
        auto residualRhs = plan.BuildCoefficients(P::Components);
        auto inputMeans = placedMetrics.BuildField(P::Components);
        const auto upload = [&]
        {
            input.Owned().CopyFrom(coefficients.Owned(), context).Wait();
            input.Ghost().CopyFrom(coefficients.Ghost(), context).Wait();
            inputMeans.Owned().CopyFrom(means.Owned(), context).Wait();
            inputMeans.Ghost().CopyFrom(means.Ghost(), context).Wait();
        };
        upload();
        residualRhs.Owned().CopyFrom(coefficients.Owned(), context).Wait();
        auto inputBoundary = device == R::Device::Host() ? boundary : plan.PlaceBoundaryValues(boundary);
        const auto version = input.Owned().Version();
        CHECK_THROWS(plan.ApplyLinearOperator(input, input));
        CHECK_THROWS(plan.ApplyLocalPreconditioner(input, input));
        CHECK_THROWS(plan.ComputeResidual(input, output, input));
        CHECK(input.Owned().Version() == version);
        const auto outputVersion = output.Owned().Version();
        CHECK_THROWS(plan.ApplyLinearOperator(input, output, {1})); // A 3-vector cannot start at component one of three.
        auto malformed = inputBoundary;
        malformed.plan = {};
        CHECK_THROWS(plan.BuildRightHandSide(inputMeans, malformed, output));
        auto wrongWidth = placedMetrics.BuildField(4);
        CHECK_THROWS(plan.ApplyLinearOperator(wrongWidth, output));
        CHECK(output.Owned().Version() == outputVersion);

        if (metrics.NumCell())
        {
            {
                auto write = coefficients.Owned().Write();
                write.View()(0, 0) = std::numeric_limits<double>::quiet_NaN();
            }
            upload();
            CHECK_THROWS(plan.ApplyLinearOperator(input, output));
            CHECK_THROWS(plan.ApplyLocalPreconditioner(input, output));
            CHECK_THROWS(plan.ComputeResidual(residualRhs, input, output));
            {
                auto write = means.Owned().Write();
                write.View()(0, 0) = std::numeric_limits<double>::infinity();
            }
            inputMeans.Owned().CopyFrom(means.Owned(), context).Wait();
            CHECK_THROWS(plan.BuildRightHandSide(inputMeans, inputBoundary, output));
            // These direct operations do not promise atomic output on a
            // numerical failure. Fresh valid input and a full rerun recover it.
        }
        P::Fill(space, host, polynomial, means, coefficients, boundary, true);
        upload();
        const auto expected = P::Linear(space, settings, polynomial, means, coefficients);
        plan.ApplyLinearOperator(input, output);
        auto inspected = host.BuildCoefficients(P::Components);
        inspected.Owned().CopyFrom(output.Owned(), context).Wait();
        P::CheckField(inspected, expected.action, 8e-10);
    }
}

TEST_CASE("Cartesian raw linear operators and inverse match physical quadrature on CPU and CUDA")
{
    for (int degree : {1, 2, 3})
        for (auto ordering : {P::T::D::SfcOrdering::Morton, P::T::D::SfcOrdering::Hilbert})
            for (bool adaptive : {false, true})
            {
                CheckLinear<2>(degree, ordering, adaptive, adaptive);
                CheckLinear<3>(degree, ordering, adaptive, adaptive);
            }
}

TEST_CASE("Cartesian raw operators retain boundary penalties and survive complete inverse truncation")
{
    CheckLinear<2>(3, P::T::D::SfcOrdering::Morton, true, true, true, false);
    CheckLinear<3>(3, P::T::D::SfcOrdering::Hilbert, true, true, true, false);
    CheckLinear<2>(3, P::T::D::SfcOrdering::Hilbert, false, true, false, true);
    CheckLinear<3>(3, P::T::D::SfcOrdering::Morton, false, false, false, true);
    CheckLinear<2>(2, P::T::D::SfcOrdering::Morton, false, false, false, false, 0);
    CheckLinear<3>(2, P::T::D::SfcOrdering::Hilbert, false, true, false, false, 0);
}

TEST_CASE("Cartesian raw operations reject aliases malformed identities and nonfinite inputs")
{
    CheckRejectedInput();
}
