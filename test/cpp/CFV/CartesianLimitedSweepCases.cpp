#include "doctest.h"
#include "CartesianPolynomialFixture.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include <limits>

namespace CartesianLimitedSweepTest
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
    void CheckLimited(int degree, P::T::D::SfcOrdering ordering, bool sor, bool coreFirst,
                      bool adaptive = true, unsigned level = 1)
    {
        INFO("dim=", dim, ", degree=", degree, ", ordering=", int(ordering), ", sor=", sor,
             ", coreFirst=", coreFirst, ", adaptive=", adaptive, ", level=", level);
        const auto device = CartesianLimitedSweepTest::TestDevice();
        const auto context = device == R::Device::Host() ? R::ExecutionContext::Host() : R::ExecutionContext::CUDA(device.ordinal);
        const auto space = P::T::Space<dim>(ordering, adaptive, true, level);
        auto settings = P::Settings(degree);
        settings.SORInstead = sor;
        settings.sorBlockCells = 3;
        settings.coreFirst = coreFirst;
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = settings.intOrder;
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(space), options);
        const auto host = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, P::V::Capabilities());
        const auto placedMetrics = device == R::Device::Host() ? metrics : metrics.Placed(device, context);
        F::ReconstructionResidencyOptions residency;
        residency.retainHostPayloads = false;
        const auto plan = device == R::Device::Host() ? host : host.Place(device, context, residency, &placedMetrics);
        const auto polynomial = P::MakePolynomial(space, degree);
        const I width = polynomial.Modes() * P::Components;
        const auto layout = ordering == P::T::D::SfcOrdering::Morton ? R::RowLayout::Dense(metrics.NumCell(), width, width + 5) : R::RowLayout::ColMajorWithPitch(metrics.NumCell(), width, metrics.NumCellProc() + 3);
        auto means = metrics.BuildField(P::Components), coefficients = host.BuildCoefficients(P::Components, layout);
        auto target = host.BuildCoefficients(P::Components, layout), inspected = host.BuildCoefficients(P::Components, layout);
        auto boundary = host.BuildBoundaryValues(P::Components);
        P::Fill(space, host, polynomial, means, coefficients, boundary, true);
        R::Array<double> alpha(R::RowLayout::Dense(metrics.NumCell(), 1, 3));
        {
            const auto old = coefficients.Owned().Read();
            auto values = target.Owned().Write();
            for (I cell = 0; cell < metrics.NumCell(); ++cell)
                for (I column = 0; column < width; ++column)
                    values.View()(cell, column) = -.4 * old.View()(cell, column) + .013 * std::sin(double(cell + 3 * column));
        }
        auto input = plan.BuildCoefficients(P::Components, layout), inputTarget = plan.BuildCoefficients(P::Components, layout);
        auto inputMeans = placedMetrics.BuildField(P::Components);
        auto work = plan.BuildWorkspace(P::Components, layout);
        inputMeans.Owned().CopyFrom(means.Owned(), context).Wait();
        inputMeans.Ghost().CopyFrom(means.Ghost(), context).Wait();
        inputTarget.Owned().CopyFrom(target.Owned(), context).Wait();
        const auto inputBoundary = device == R::Device::Host() ? boundary : plan.PlaceBoundaryValues(boundary);
        const auto reset = [&]
        {
            input.Owned().CopyFrom(coefficients.Owned(), context).Wait();
            input.Ghost().CopyFrom(coefficients.Ghost(), context).Wait();
        };
        for (int policy : {0, 1, 2})
        {
            CAPTURE(policy);
            {
                auto write = alpha.Write();
                for (I cell = 0; cell < metrics.NumCell(); ++cell)
                    write.View()(cell, 0) = policy == 0 ? 0 : policy == 1 ? 1
                                                                          : std::array<double, 3>{0, .37, 1}[size_t(cell) % 3];
            }
            auto penalty = alpha.To(device, context);
            const auto expected = P::LimitedSweep(space, settings, polynomial, means, coefficients,
                                                  target, alpha, settings.sorBlockCells, coreFirst);
            reset();
            const auto version = input.Owned().Version();
            // Target ghosts may be owned by an in-flight halo, even for All.
            {
                auto binding = plan.BindHalo(inputTarget);
                auto transfer = binding.Begin(context);
                plan.DoReconstructionIterLimitedTo(inputMeans, input, work, inputBoundary, inputTarget, penalty);
                transfer.Wait();
            }
            CHECK(input.Owned().Version() == version);
            inspected.Owned().CopyFrom(work.temporary.Owned(), context).Wait();
            P::CheckField(inspected, expected, 1e-9);
            if (!sor || coreFirst)
            {
                reset();
                {
                    auto meanBinding = placedMetrics.BindHalo(inputMeans), recBinding = plan.BindHalo(input);
                    auto meanTransfer = meanBinding.Begin(context), recTransfer = recBinding.Begin(context);
                    plan.DoReconstructionIterLimitedTo(inputMeans, input, work, inputBoundary, inputTarget, penalty, F::ReconstructionRegion::Core);
                    meanTransfer.Wait();
                    recTransfer.Wait();
                }
                plan.DoReconstructionIterLimitedTo(inputMeans, input, work, inputBoundary, inputTarget, penalty, F::ReconstructionRegion::HaloDependent);
                inspected.Owned().CopyFrom(work.temporary.Owned(), context).Wait();
                P::CheckField(inspected, expected, 1e-9);
            }
            reset();
            {
                R::EagerEngine engine;
                const auto stream = device == R::Device::Host() ? engine.CreateCPUStream() : engine.CreateStream(std::make_shared<R::CUDALauncher>(device.ordinal));
                auto owner = std::make_unique<F::VariationalReconstructionPlan>(plan);
                if (!sor || coreFirst)
                {
                    owner->SubmitReconstructionIterLimitedTo(engine, stream, inputMeans, input, work, inputBoundary, inputTarget, penalty, F::ReconstructionRegion::Core);
                    owner->SubmitReconstructionIterLimitedTo(engine, stream, inputMeans, input, work, inputBoundary, inputTarget, penalty, F::ReconstructionRegion::HaloDependent);
                }
                else
                    owner->SubmitReconstructionIterLimitedTo(engine, stream, inputMeans, input, work, inputBoundary, inputTarget, penalty);
                owner->SubmitCommitReconstruction(engine, stream, input, work);
                owner.reset();
                engine.Synchronize();
                plan.CheckStatus(work);
            }
            inspected.Owned().CopyFrom(input.Owned(), context).Wait();
            P::CheckField(inspected, expected, 1e-9);
        }
    }

    void CheckQueuedFailure(bool sor)
    {
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        const bool distributed = mpi.size > 1;
        INFO("queued limited failure, SOR=", sor, ", MPI ranks=", mpi.size);
        const auto device = CartesianLimitedSweepTest::TestDevice();
        const auto context = device == R::Device::Host() ? R::ExecutionContext::Host() : R::ExecutionContext::CUDA(device.ordinal);
        const auto space = P::T::Space<2>(P::T::D::SfcOrdering::Hilbert, false, true,
                                          distributed ? 3 : 2, distributed ? MPI_COMM_WORLD : MPI_COMM_SELF);
        auto settings = P::Settings(2);
        settings.SORInstead = sor;
        settings.coreFirst = true;
        settings.sorBlockCells = 0;
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = settings.intOrder;
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(space), options);
        const auto host = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, P::V::Capabilities());
        const auto placedMetrics = device == R::Device::Host() ? metrics : metrics.Placed(device, context);
        const auto plan = device == R::Device::Host() ? host : host.Place(device, context, {}, &placedMetrics);
        const auto polynomial = P::MakePolynomial(space, 2);
        auto means = metrics.BuildField(P::Components), coefficients = host.BuildCoefficients(P::Components);
        auto target = host.BuildCoefficients(P::Components), inspected = host.BuildCoefficients(P::Components);
        auto boundary = host.BuildBoundaryValues(P::Components);
        P::Fill(space, host, polynomial, means, coefficients, boundary, true);
        R::Array<double> alpha(R::RowLayout::Dense(metrics.NumCell(), 1));
        {
            const auto old = coefficients.Owned().Read();
            auto goal = target.Owned().Write(), penalty = alpha.Write();
            for (I cell = 0; cell < metrics.NumCell(); ++cell)
            {
                penalty.View()(cell, 0) = .37;
                for (I column = 0; column < target.Width(); ++column)
                    goal.View()(cell, column) = -.3 * old.View()(cell, column) + .17;
            }
        }
        const auto expected = P::LimitedSweep(space, settings, polynomial, means, coefficients, target, alpha, 0, true);
        I failureCell = DNDS::UnInitIndex;
        std::vector<I> dependent;
        {
            const auto read = space.Mesh().AcquireRead();
            const auto mesh = read.View();
            for (I cell = 0; cell < mesh.ownedCells; ++cell)
            {
                bool core = true;
                for (I face : mesh.CellFaces(cell))
                {
                    const I neighbor = mesh.OtherCell(cell, face);
                    if (neighbor != DNDS::UnInitIndex && neighbor >= mesh.ownedCells)
                        core = false;
                }
                if (core && failureCell == DNDS::UnInitIndex)
                    failureCell = cell;
                if (!core)
                    dependent.push_back(cell);
            }
        }
        int victim = failureCell != DNDS::UnInitIndex && !dependent.empty() ? mpi.rank : mpi.size;
        if (distributed)
        {
            MPI_Allreduce(MPI_IN_PLACE, &victim, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
            REQUIRE(victim < mpi.size);
        }
        const bool fails = !distributed || mpi.rank == victim;
        if (fails)
        {
            REQUIRE(failureCell != DNDS::UnInitIndex);
            if (distributed)
                REQUIRE_FALSE(dependent.empty());
        }
        auto input = plan.BuildCoefficients(P::Components), inputTarget = plan.BuildCoefficients(P::Components);
        auto published = plan.BuildCoefficients(P::Components), inputMeans = placedMetrics.BuildField(P::Components);
        auto work = plan.BuildWorkspace(P::Components);
        input.Owned().CopyFrom(coefficients.Owned(), context).Wait();
        input.Ghost().CopyFrom(coefficients.Ghost(), context).Wait();
        published.Owned().CopyFrom(coefficients.Owned(), context).Wait();
        inputMeans.Owned().CopyFrom(means.Owned(), context).Wait();
        inputMeans.Ghost().CopyFrom(means.Ghost(), context).Wait();
        inputTarget.Owned().CopyFrom(target.Owned(), context).Wait();
        const auto inputBoundary = device == R::Device::Host() ? boundary : plan.PlaceBoundaryValues(boundary);
        const auto saved = coefficients.Owned().Clone();
        constexpr double sentinel = -4321;
        {
            auto write = inspected.Owned().Write();
            for (I cell = 0; cell < metrics.NumCell(); ++cell)
                for (I column = 0; column < inspected.Width(); ++column)
                    write.View()(cell, column) = sentinel;
        }
        work.temporary.Owned().CopyFrom(inspected.Owned(), context).Wait();
        if (fails)
        {
            auto write = alpha.Write();
            write.View()(failureCell, 0) = std::numeric_limits<double>::quiet_NaN();
        }
        auto penalty = alpha.To(device, context);
        {
            R::EagerEngine engine;
            const auto stream = device == R::Device::Host() ? engine.CreateCPUStream() : engine.CreateStream(std::make_shared<R::CUDALauncher>(device.ordinal));
            plan.SubmitReconstructionIterLimitedTo(engine, stream, inputMeans, input, work, inputBoundary, inputTarget, penalty, F::ReconstructionRegion::Core);
            engine.Synchronize();
        }
        if (fails)
            CHECK_THROWS(plan.CheckStatus(work));
        else
            CHECK_NOTHROW(plan.CheckStatus(work));
        // Remove the original error before dependent execution. Any rejection
        // must now come from the retained failed-sweep status, not validation.
        if (fails)
        {
            auto write = alpha.Write();
            write.View()(failureCell, 0) = .37;
        }
        penalty.CopyFrom(alpha, context).Wait();
        {
            R::EagerEngine engine;
            const auto stream = device == R::Device::Host() ? engine.CreateCPUStream() : engine.CreateStream(std::make_shared<R::CUDALauncher>(device.ordinal));
            plan.SubmitReconstructionIterLimitedTo(engine, stream, inputMeans, input, work, inputBoundary, inputTarget, penalty, F::ReconstructionRegion::HaloDependent);
            plan.SubmitCommitReconstruction(engine, stream, published, work);
            engine.Synchronize();
        }
        if (fails)
        {
            CHECK_THROWS(plan.CheckStatus(work));
            inspected.Owned().CopyFrom(work.temporary.Owned(), context).Wait();
            const auto read = inspected.Owned().Read();
            for (I cell : dependent)
                for (I column = 0; column < inspected.Width(); ++column)
                    CHECK(read.View()(cell, column) == sentinel);
            if (!distributed)
                for (I cell = 0; cell < metrics.NumCell(); ++cell)
                    for (I column = 0; column < inspected.Width(); ++column)
                        CHECK(read.View()(cell, column) == sentinel);
        }
        else
            CHECK_NOTHROW(plan.CheckStatus(work));
        inspected.Owned().CopyFrom(input.Owned(), context).Wait();
        {
            const auto before = saved.Read(), after = inspected.Owned().Read();
            for (I cell = 0; cell < metrics.NumCell(); ++cell)
                for (I column = 0; column < inspected.Width(); ++column)
                    CHECK(after.View()(cell, column) == before.View()(cell, column));
        }
        inspected.Owned().CopyFrom(published.Owned(), context).Wait();
        if (fails)
        {
            const auto before = saved.Read(), after = inspected.Owned().Read();
            for (I cell = 0; cell < metrics.NumCell(); ++cell)
                for (I column = 0; column < inspected.Width(); ++column)
                    CHECK(after.View()(cell, column) == before.View()(cell, column));
        }
        else
            P::CheckField(inspected, expected, 1e-9);
        {
            R::EagerEngine engine;
            const auto stream = device == R::Device::Host() ? engine.CreateCPUStream() : engine.CreateStream(std::make_shared<R::CUDALauncher>(device.ordinal));
            plan.SubmitReconstructionIterLimitedTo(engine, stream, inputMeans, input, work, inputBoundary, inputTarget, penalty, F::ReconstructionRegion::Core);
            plan.SubmitReconstructionIterLimitedTo(engine, stream, inputMeans, input, work, inputBoundary, inputTarget, penalty, F::ReconstructionRegion::HaloDependent);
            plan.SubmitCommitReconstruction(engine, stream, published, work);
            engine.Synchronize();
        }
        CHECK_NOTHROW(plan.CheckStatus(work));
        inspected.Owned().CopyFrom(published.Owned(), context).Wait();
        P::CheckField(inspected, expected, 1e-9);
    }

    void CheckValidationAndBypass(bool sor, double relaxation)
    {
        const auto device = CartesianLimitedSweepTest::TestDevice();
        const auto context = device == R::Device::Host() ? R::ExecutionContext::Host() : R::ExecutionContext::CUDA(device.ordinal);
        const auto space = P::T::Space<2>(P::T::D::SfcOrdering::Morton, false, false, 2, MPI_COMM_SELF);
        auto settings = P::Settings(2);
        settings.SORInstead = sor;
        settings.sorBlockCells = 3;
        settings.coreFirst = true;
        settings.jacobiRelax = relaxation;
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = settings.intOrder;
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(space), options);
        const auto host = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, P::V::Capabilities());
        const auto placedMetrics = device == R::Device::Host() ? metrics : metrics.Placed(device, context);
        const auto plan = device == R::Device::Host() ? host : host.Place(device, context, {}, &placedMetrics);
        const auto polynomial = P::MakePolynomial(space, 2);
        auto means = metrics.BuildField(P::Components), coefficients = host.BuildCoefficients(P::Components);
        auto target = host.BuildCoefficients(P::Components), inspected = host.BuildCoefficients(P::Components);
        auto boundary = host.BuildBoundaryValues(P::Components);
        P::Fill(space, host, polynomial, means, coefficients, boundary, true);
        target.Owned().CopyFrom(coefficients.Owned()).Wait();
        auto input = plan.BuildCoefficients(P::Components), inputTarget = plan.BuildCoefficients(P::Components);
        auto inputMeans = placedMetrics.BuildField(P::Components);
        auto work = plan.BuildWorkspace(P::Components);
        R::Array<double> alpha(R::RowLayout::Dense(metrics.NumCell(), 1));
        {
            auto write = alpha.Write();
            for (I cell = 0; cell < metrics.NumCell(); ++cell)
                write.View()(cell, 0) = 1;
            auto values = target.Owned().Write();
            for (I cell = 0; cell < metrics.NumCell(); ++cell)
                for (I column = 0; column < target.Width(); ++column)
                    values.View()(cell, column) += .2;
        }
        Eigen::MatrixXd expected(metrics.NumCell(), target.Width());
        {
            const auto old = coefficients.Owned().Read(), goal = target.Owned().Read();
            for (I cell = 0; cell < metrics.NumCell(); ++cell)
                for (I column = 0; column < target.Width(); ++column)
                    expected(cell, column) = (1 - relaxation) * old.View()(cell, column) + relaxation * goal.View()(cell, column);
        }
        // These values are deliberately unused for alpha=1. Copy no invalid
        // coefficient: the old self state still participates in relaxation.
        {
            auto write = means.Owned().Write();
            for (I cell = 0; cell < metrics.NumCell(); ++cell)
                for (I column = 0; column < means.Width(); ++column)
                    write.View()(cell, column) = std::numeric_limits<double>::quiet_NaN();
            auto bc = boundary.values.Write();
            for (I row = 0; row < boundary.values.RowCount(); ++row)
                for (I column = 0; column < P::Components; ++column)
                    bc.View()(row, column) = std::numeric_limits<double>::quiet_NaN();
        }
        input.Owned().CopyFrom(coefficients.Owned(), context).Wait();
        input.Ghost().CopyFrom(coefficients.Ghost(), context).Wait();
        inputMeans.Owned().CopyFrom(means.Owned(), context).Wait();
        inputMeans.Ghost().CopyFrom(means.Ghost(), context).Wait();
        inputTarget.Owned().CopyFrom(target.Owned(), context).Wait();
        auto penalty = alpha.To(device, context);
        const auto inputBoundary = device == R::Device::Host() ? boundary : plan.PlaceBoundaryValues(boundary);
        plan.DoReconstructionIterLimitedTo(inputMeans, input, work, inputBoundary, inputTarget, penalty);
        inspected.Owned().CopyFrom(work.temporary.Owned(), context).Wait();
        P::CheckField(inspected, expected);
        const auto version = work.temporary.Owned().Version();
        CHECK_THROWS(plan.DoReconstructionIterLimitedTo(inputMeans, input, work, inputBoundary, work.temporary, penalty));
        CHECK(work.temporary.Owned().Version() == version);
        const auto saved = coefficients.Owned().Clone();
        for (double invalid : {-0.1, 1.1, std::numeric_limits<double>::quiet_NaN()})
        {
            {
                auto write = alpha.Write();
                write.View()(0, 0) = invalid;
            }
            penalty.CopyFrom(alpha, context).Wait();
            CHECK_THROWS(plan.DoReconstructionIterLimitedTo(inputMeans, input, work, inputBoundary, inputTarget, penalty, F::ReconstructionRegion::Core));
            {
                auto write = alpha.Write();
                for (I row = 0; row < metrics.NumCell(); ++row)
                    write.View()(row, 0) = 1;
            }
            penalty.CopyFrom(alpha, context).Wait();
            CHECK_THROWS(plan.DoReconstructionIterLimitedTo(inputMeans, input, work, inputBoundary, inputTarget, penalty, F::ReconstructionRegion::HaloDependent));
            CHECK_THROWS(plan.CommitReconstruction(input, work));
        }
        // Even an inactive target contribution must satisfy the finite-target
        // contract; validation is independent of alpha's numerical branch.
        {
            auto write = alpha.Write();
            write.View()(0, 0) = 0;
            auto value = target.Owned().Write();
            value.View()(0, 0) = std::numeric_limits<double>::infinity();
        }
        penalty.CopyFrom(alpha, context).Wait();
        inputTarget.Owned().CopyFrom(target.Owned(), context).Wait();
        CHECK_THROWS(plan.DoReconstructionIterLimitedTo(inputMeans, input, work, inputBoundary, inputTarget, penalty));
        CHECK_THROWS(plan.CommitReconstruction(input, work));
        inspected.Owned().CopyFrom(input.Owned(), context).Wait();
        {
            const auto before = saved.Read(), after = inspected.Owned().Read();
            for (I row = 0; row < metrics.NumCell(); ++row)
                for (I column = 0; column < inspected.Width(); ++column)
                    CHECK(before.View()(row, column) == after.View()(row, column));
        }
        // Recovery uses the complete valid target-only pass, while unused
        // mean and boundary NaNs remain in place.
        target.Owned().CopyFrom(coefficients.Owned()).Wait();
        {
            auto write = alpha.Write();
            write.View()(0, 0) = 1;
        }
        penalty.CopyFrom(alpha, context).Wait();
        inputTarget.Owned().CopyFrom(target.Owned(), context).Wait();
        plan.DoReconstructionIterLimitedTo(inputMeans, input, work, inputBoundary, inputTarget, penalty);
        plan.CommitReconstruction(input, work);
        inspected.Owned().CopyFrom(input.Owned(), context).Wait();
        {
            const auto before = saved.Read(), after = inspected.Owned().Read();
            for (I row = 0; row < metrics.NumCell(); ++row)
                for (I column = 0; column < inspected.Width(); ++column)
                    CHECK(after.View()(row, column) == doctest::Approx(before.View()(row, column)).epsilon(1e-13).scale(1));
        }
    }
}

TEST_CASE("Cartesian limited Jacobi and SOR match independent penalty-weighted face systems")
{
    for (int degree : {1, 2, 3})
        for (auto ordering : {P::T::D::SfcOrdering::Morton, P::T::D::SfcOrdering::Hilbert})
            for (bool sor : {false, true})
                for (bool coreFirst : {false, true})
                {
                    CheckLimited<2>(degree, ordering, sor, coreFirst);
                    CheckLimited<3>(degree, ordering, sor, coreFirst);
                }
}
TEST_CASE("Cartesian limited sweeps preserve uniform neighbors and empty ranks")
{
    for (unsigned level : {0u, 1u})
    {
        CheckLimited<2>(2, P::T::D::SfcOrdering::Morton, true, true, false, level);
        CheckLimited<3>(3, P::T::D::SfcOrdering::Hilbert, false, true, false, level);
    }
}
TEST_CASE("Cartesian limited sweeps validate owned data and bypass unused neighbor arithmetic")
{
    for (bool sor : {false, true})
    {
        for (double relaxation : {.5, .8, 1., 1.5})
            CheckValidationAndBypass(sor, relaxation);
    }
    auto settings = P::Settings(2);
    settings.jacobiRelax = 0;
    CHECK_THROWS(settings.Validate());
}
TEST_CASE("Cartesian queued limited failure preserves dependent rows and guards commit until recovery")
{
    CheckQueuedFailure(false);
    CheckQueuedFailure(true);
}
