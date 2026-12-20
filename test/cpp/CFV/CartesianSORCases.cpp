#include "doctest.h"
#include "CartesianPolynomialFixture.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include <limits>

namespace CartesianSORTest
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
    void CheckSOR(int degree, P::T::D::SfcOrdering ordering, bool adaptive, I blockCells,
                  bool coreFirst, unsigned level = 1)
    {
        INFO("dim=", dim, ", degree=", degree, ", order=", int(ordering), ", adaptive=", adaptive,
             ", blockCells=", blockCells, ", coreFirst=", coreFirst, ", uniformLevel=", level);
        const auto device = CartesianSORTest::TestDevice();
        const auto context = device == R::Device::Host() ? R::ExecutionContext::Host() : R::ExecutionContext::CUDA(device.ordinal);
        const auto space = P::T::Space<dim>(ordering, adaptive, adaptive, level);
        auto settings = P::Settings(degree);
        settings.SORInstead = true;
        settings.sorBlockCells = blockCells;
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
        auto boundary = host.BuildBoundaryValues(P::Components);
        P::Fill(space, host, polynomial, means, coefficients, boundary, true);
        const auto expected = P::OrderedSweep(space, settings, polynomial, means, coefficients, blockCells, coreFirst);
        if (blockCells == 1)
        {
            const auto jacobi = P::Sweep(space, settings, polynomial, means, coefficients);
            CHECK((expected - jacobi).norm() <= 5e-10 * std::max(1., jacobi.norm()));
        }
        auto input = plan.BuildCoefficients(P::Components, layout), inspected = host.BuildCoefficients(P::Components, layout);
        auto inputMeans = placedMetrics.BuildField(P::Components);
        auto work = plan.BuildWorkspace(P::Components, layout);
        const auto upload = [&]
        {
            input.Owned().CopyFrom(coefficients.Owned(), context).Wait();
            input.Ghost().CopyFrom(coefficients.Ghost(), context).Wait();
            inputMeans.Owned().CopyFrom(means.Owned(), context).Wait();
            inputMeans.Ghost().CopyFrom(means.Ghost(), context).Wait();
        };
        upload();
        const auto inputBoundary = device == R::Device::Host() ? boundary : plan.PlaceBoundaryValues(boundary);
        const auto check = [&]
        {
            inspected.Owned().CopyFrom(work.temporary.Owned(), context).Wait();
            P::CheckField(inspected, expected, 8e-10);
        };
        const auto version = input.Owned().Version();
        plan.DoReconstructionIterTo(inputMeans, input, work, inputBoundary);
        CHECK(input.Owned().Version() == version);
        check();
        plan.CommitReconstruction(input, work);
        inspected.Owned().CopyFrom(input.Owned(), context).Wait();
        P::CheckField(inspected, expected, 8e-10);

        if (coreFirst)
        {
            upload();
            {
                auto meanBinding = placedMetrics.BindHalo(inputMeans), recBinding = plan.BindHalo(input);
                auto meanTransfer = meanBinding.Begin(context), recTransfer = recBinding.Begin(context);
                plan.DoReconstructionIterTo(inputMeans, input, work, inputBoundary, F::ReconstructionRegion::Core);
                meanTransfer.Wait();
                recTransfer.Wait();
            }
            plan.DoReconstructionIterTo(inputMeans, input, work, inputBoundary, F::ReconstructionRegion::HaloDependent);
            check();
        }

        // A queued call owns the plan and scheduling metadata through completion.
        upload();
        {
            R::EagerEngine engine;
            const auto stream = device == R::Device::Host() ? engine.CreateCPUStream() : engine.CreateStream(std::make_shared<R::CUDALauncher>(device.ordinal));
            auto owner = std::make_unique<F::VariationalReconstructionPlan>(plan);
            owner->SubmitReconstructionIterTo(engine, stream, inputMeans, input, work, inputBoundary);
            owner->SubmitCommitReconstruction(engine, stream, input, work);
            owner.reset();
            engine.Synchronize();
            plan.CheckStatus(work);
        }
        inspected.Owned().CopyFrom(input.Owned(), context).Wait();
        P::CheckField(inspected, expected, 8e-10);
    }

    void CheckFailure(bool distributed)
    {
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        if (distributed && mpi.size == 1)
            return;
        const auto device = CartesianSORTest::TestDevice();
        const auto context = device == R::Device::Host() ? R::ExecutionContext::Host() : R::ExecutionContext::CUDA(device.ordinal);
        const auto space = P::T::Space<2>(P::T::D::SfcOrdering::Hilbert, false, true,
                                          distributed ? 3 : 2, distributed ? MPI_COMM_WORLD : MPI_COMM_SELF);
        auto settings = P::Settings(3);
        settings.SORInstead = settings.coreFirst = true;
        settings.sorBlockCells = distributed ? 0 : 3;
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = settings.intOrder;
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(space), options);
        const auto host = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, P::V::Capabilities());
        const auto placedMetrics = device == R::Device::Host() ? metrics : metrics.Placed(device, context);
        const auto plan = device == R::Device::Host() ? host : host.Place(device, context, {}, &placedMetrics);
        const auto polynomial = P::MakePolynomial(space, 3);
        auto means = metrics.BuildField(P::Components), coefficients = host.BuildCoefficients(P::Components);
        auto boundary = host.BuildBoundaryValues(P::Components);
        P::Fill(space, host, polynomial, means, coefficients, boundary, true);
        auto input = plan.BuildCoefficients(P::Components), inputMeans = placedMetrics.BuildField(P::Components);
        auto work = plan.BuildWorkspace(P::Components);
        auto inspected = host.BuildCoefficients(P::Components);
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
            REQUIRE(failureCell != DNDS::UnInitIndex);
        input.Owned().CopyFrom(coefficients.Owned(), context).Wait();
        input.Ghost().CopyFrom(coefficients.Ghost(), context).Wait();
        inputMeans.Owned().CopyFrom(means.Owned(), context).Wait();
        inputMeans.Ghost().CopyFrom(means.Ghost(), context).Wait();
        const auto inputBoundary = device == R::Device::Host() ? boundary : plan.PlaceBoundaryValues(boundary);
        if (fails)
        {
            auto write = means.Owned().Write();
            write.View()(failureCell, 0) = std::numeric_limits<double>::quiet_NaN();
        }
        inputMeans.Owned().CopyFrom(means.Owned(), context).Wait();
        const auto saved = coefficients.Owned().Clone();
        {
            auto write = inspected.Owned().Write();
            for (I cell = 0; cell < metrics.NumCell(); ++cell)
                for (I column = 0; column < inspected.Width(); ++column)
                    write.View()(cell, column) = -1234;
        }
        work.temporary.Owned().CopyFrom(inspected.Owned(), context).Wait();
        for (auto region : {F::ReconstructionRegion::Core, F::ReconstructionRegion::HaloDependent})
            if (fails)
                CHECK_THROWS(plan.DoReconstructionIterTo(inputMeans, input, work, inputBoundary, region));
            else
                CHECK_NOTHROW(plan.DoReconstructionIterTo(inputMeans, input, work, inputBoundary, region));
        if (fails)
        {
            CHECK_THROWS(plan.CommitReconstruction(input, work));
            inspected.Owned().CopyFrom(work.temporary.Owned(), context).Wait();
            const auto read = inspected.Owned().Read();
            for (I cell : dependent)
                for (I column = 0; column < inspected.Width(); ++column)
                    CHECK(read.View()(cell, column) == -1234);
        }
        inspected.Owned().CopyFrom(input.Owned(), context).Wait();
        {
            const auto before = saved.Read(), after = inspected.Owned().Read();
            for (I row = 0; row < metrics.NumCell(); ++row)
                for (I column = 0; column < inspected.Width(); ++column)
                    CHECK(before.View()(row, column) == after.View()(row, column));
        }
        P::Fill(space, host, polynomial, means, coefficients, boundary, true);
        inputMeans.Owned().CopyFrom(means.Owned(), context).Wait();
        const auto expected = P::OrderedSweep(space, settings, polynomial, means, coefficients, settings.sorBlockCells, true);
        plan.DoReconstructionIterTo(inputMeans, input, work, inputBoundary);
        plan.CommitReconstruction(input, work);
        inspected.Owned().CopyFrom(input.Owned(), context).Wait();
        P::CheckField(inspected, expected, 8e-10);
    }
}

TEST_CASE("Cartesian frozen SOR blocks match independent ordered recurrence on CPU and CUDA")
{
#if defined(DNDS_USE_OMP) && defined(DNDS_DIST_MT_USE_OMP)
    CHECK(DNDS::OMP::DistributedThreads() == std::max(1, DNDS::get_env_DNDS_DIST_OMP_NUM_THREADS()));
#endif
    for (int degree : {1, 2, 3})
        for (auto ordering : {P::T::D::SfcOrdering::Morton, P::T::D::SfcOrdering::Hilbert})
            for (I blockCells : {I(0), I(1), I(3)})
                for (bool coreFirst : {false, true})
                {
                    CheckSOR<2>(degree, ordering, true, blockCells, coreFirst);
                    CheckSOR<3>(degree, ordering, true, blockCells, coreFirst);
                }
}

TEST_CASE("Cartesian SOR preserves uniform neighbors and empty ranks")
{
    for (unsigned level : {0u, 1u})
    {
        CheckSOR<2>(2, P::T::D::SfcOrdering::Morton, false, 3, true, level);
        CheckSOR<3>(3, P::T::D::SfcOrdering::Hilbert, false, 3, true, level);
    }
}

TEST_CASE("Cartesian SOR failure survives dependent work and prevents coefficient publication")
{
    CheckFailure(false);
    CheckFailure(true);
}

TEST_CASE("Cartesian SOR reference fixture distinguishes Jacobi and different logical block memberships")
{
    const auto space = P::T::Space<2>(P::T::D::SfcOrdering::Morton, false, true, 2, MPI_COMM_SELF);
    const auto settings = P::Settings(2);
    F::FiniteVolumeMetricOptions options;
    options.integrationOrder = settings.intOrder;
    const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(space), options);
    const auto plan = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, P::V::Capabilities());
    const auto polynomial = P::MakePolynomial(space, 2);
    auto mean = metrics.BuildField(P::Components), coefficients = plan.BuildCoefficients(P::Components);
    auto boundary = plan.BuildBoundaryValues(P::Components);
    P::Fill(space, plan, polynomial, mean, coefficients, boundary, true);
    const auto serial = P::OrderedSweep(space, settings, polynomial, mean, coefficients, 0, false);
    const auto jacobi = P::OrderedSweep(space, settings, polynomial, mean, coefficients, 1, false);
    const auto blocked = P::OrderedSweep(space, settings, polynomial, mean, coefficients, 3, false);
    CHECK((serial - jacobi).norm() > 1e-8);
    CHECK((serial - blocked).norm() > 1e-8);
    CHECK((blocked - jacobi).norm() > 1e-8);
}
