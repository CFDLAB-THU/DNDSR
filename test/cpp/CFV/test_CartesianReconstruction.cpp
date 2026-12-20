#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CartesianReconstructionFixture.hpp"
#include "DNDS/Runtime/Execution/EagerEngine.hpp"
#include <map>
#include <limits>

namespace
{
    namespace V = CartesianReconstructionTest;
    namespace F = V::F;
    namespace R = V::R;
    using I = DNDS::index;

    template <int dim>
    void CheckSampling(const F::FiniteVolumePlan &metrics, const F::VariationalReconstructionPlan &plan,
                       const V::T::C::CartesianCellSpace<dim> &space, F::FVField &mean, F::FVField &coefficients)
    {
        plan.BindHalo(coefficients).Begin().Wait();
        const auto read = space.Mesh().AcquireRead();
        const auto mesh = read.View();
        const auto axes = V::Axes(space.Mesh().Root());
        R::Array<I> ids(R::RowLayout::Dense(metrics.NumCellProc(), 1));
        R::Array<double> points(R::RowLayout::Dense(metrics.NumCellProc(), 3));
        R::Array<double> values(R::RowLayout::Dense(metrics.NumCellProc(), V::Components));
        {
            auto id = ids.Write();
            auto coordinates = points.Write();
            for (I cell = 0; cell < metrics.NumCellProc(); ++cell)
            {
                auto point = V::Center(mesh, cell);
                for (int axis = 0; axis < dim; ++axis)
                    point.template head<dim>() += axes.col(axis) * (.13 * (axis + 1) * mesh.CellSide(cell));
                id.View()(cell, 0) = cell;
                for (int axis = 0; axis < 3; ++axis)
                    coordinates.View()(cell, axis) = point[axis];
            }
        }
        plan.Evaluate(mean, coefficients, ids, points, values);
        {
            const auto result = values.Read(), coordinates = points.Read();
            for (I cell = 0; cell < metrics.NumCellProc(); ++cell)
            {
                V::G::tPoint point;
                for (int axis = 0; axis < 3; ++axis)
                    point[axis] = coordinates.View()(cell, axis);
                for (int component = 0; component < V::Components; ++component)
                    CHECK(result.View()(cell, component) == doctest::Approx(V::Value(point, component, dim)).epsilon(2e-11).scale(1));
            }
        }
        for (int axis = 0; axis < dim; ++axis)
        {
            plan.EvaluateDerivative(mean, coefficients, ids, points, values, axis + 1);
            const auto result = values.Read();
            for (I cell = 0; cell < metrics.NumCellProc(); ++cell)
                for (int component = 0; component < V::Components; ++component)
                    CHECK(result.View()(cell, component) == doctest::Approx(V::Gradient(component, dim)[axis]).epsilon(3e-11).scale(1));
        }
    }
    template <int dim>
    void CheckSweep(V::T::D::SfcOrdering ordering, bool adaptive, bool rotated, unsigned level)
    {
        const auto space = V::T::Space<dim>(ordering, adaptive, rotated, level);
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(V::G::MeshFacade(space));
        const auto settings = V::Settings();
        const auto plan = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, V::Capabilities());
        REQUIRE(plan.NRecDOF() == dim);
        CHECK(plan.Space().Same(metrics.Space()));
        auto means = metrics.BuildField(V::Components);
        auto coefficients = plan.BuildCoefficients(V::Components);
        auto boundary = plan.BuildBoundaryValues(V::Components);
        auto work = plan.BuildWorkspace(V::Components);
        V::Fill(metrics, plan, space, means, coefficients, boundary, true);
        const auto expected = V::SweepOracle(space, means, coefficients, settings.jacobiRelax);
        plan.DoReconstructionIter(means, coefficients, work, boundary);
        V::CheckCoefficients(coefficients, expected);

        // Core work must not acquire ghosts while their transfer owns writers.
        V::Fill(metrics, plan, space, means, coefficients, boundary, true);
        {
            auto meanBinding = metrics.BindHalo(means), recBinding = plan.BindHalo(coefficients);
            auto meanTransfer = meanBinding.Begin(), recTransfer = recBinding.Begin();
            plan.DoReconstructionIterTo(means, coefficients, work, boundary, F::ReconstructionRegion::Core);
            meanTransfer.Wait();
            recTransfer.Wait();
        }
        plan.DoReconstructionIterTo(means, coefficients, work, boundary, F::ReconstructionRegion::HaloDependent);
        plan.CommitReconstruction(coefficients, work);
        V::CheckCoefficients(coefficients, expected);

        V::Fill(metrics, plan, space, means, coefficients, boundary, false);
        const auto original = coefficients.Owned().Clone();
        plan.DoReconstructionIter(means, coefficients, work, boundary);
        {
            const auto input = original.Read(), output = coefficients.Owned().Read();
            for (I cell = 0; cell < metrics.NumCell(); ++cell)
                for (int col = 0; col < dim * V::Components; ++col)
                    CHECK(output.View()(cell, col) == doctest::Approx(input.View()(cell, col)).epsilon(3e-11).scale(1));
        }
        CheckSampling(metrics, plan, space, means, coefficients);
        CHECK_THROWS(plan.Require(F::ReconstructionOperation::WBAP));
        CHECK_THROWS(plan.Require(F::ReconstructionOperation::LinearSystem));
        CHECK_THROWS(plan.Require(F::ReconstructionOperation::LocalPreconditioner));
    }

    template <int dim>
    void CheckRecovery()
    {
        const auto space = V::T::Space<dim>(V::T::D::SfcOrdering::Morton, true, true);
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(V::G::MeshFacade(space));
        const auto plan = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, V::Settings(), V::Capabilities());
        auto mean = metrics.BuildField(V::Components), coefficients = plan.BuildCoefficients(V::Components);
        auto boundary = plan.BuildBoundaryValues(V::Components);
        auto workspace = plan.BuildWorkspace(V::Components);
        V::Fill(metrics, plan, space, mean, coefficients, boundary, false);
        const auto exact = coefficients.Owned().Clone();
        {
            auto write = coefficients.Owned().Write();
            for (I row = 0; row < metrics.NumCell(); ++row)
                for (int col = 0; col < dim * V::Components; ++col)
                    write.View()(row, col) = 0;
        }
        const auto expected = exact.Read();
        const auto geometryRead = space.Mesh().AcquireRead();
        const auto geometry = geometryRead.View();
        auto halo = plan.BindHalo(coefficients);
        double globalError = 1;
        int iteration = 0;
        for (; iteration < 500 && globalError > 2e-10; ++iteration)
        {
            halo.Begin().Wait();
            int valid = 1;
            try
            {
                plan.DoReconstructionIter(mean, coefficients, workspace, boundary);
            }
            catch (const std::exception &error)
            {
                INFO(error.what());
                CHECK(false);
                valid = 0;
            }
            int globallyValid = 0;
            MPI_Allreduce(&valid, &globallyValid, 1, MPI_INT, MPI_MIN, metrics.Communicator());
            REQUIRE(globallyValid == 1);
            double localError = 0;
            {
                const auto actual = coefficients.Owned().Read();
                for (I row = 0; row < metrics.NumCell(); ++row)
                    for (int col = 0; col < dim * V::Components; ++col)
                        localError = std::max(localError, std::abs(actual.View()(row, col) - expected.View()(row, col)) /
                                                              (.5 * geometry.CellSide(row)));
            }
            MPI_Allreduce(&localError, &globalError, 1, MPI_DOUBLE, MPI_MAX, metrics.Communicator());
        }
        INFO("dimension=", dim, " iterations=", iteration, " normalized coefficient error=", globalError);
        REQUIRE(globalError <= 2e-10);
    }
}

TEST_CASE("Cartesian shared reconstruction matches independent physical face assembly and affine fixed points")
{
    for (auto ordering : {V::T::D::SfcOrdering::Morton, V::T::D::SfcOrdering::Hilbert})
        for (bool adaptive : {false, true})
            for (bool rotated : {false, true})
            {
                CheckSweep<2>(ordering, adaptive, rotated, 1);
                CheckSweep<3>(ordering, adaptive, rotated, 1);
            }
}

TEST_CASE("Cartesian shared reconstruction retains empty-rank behavior")
{
    CheckSweep<2>(V::T::D::SfcOrdering::Morton, false, false, 0);
    CheckSweep<3>(V::T::D::SfcOrdering::Hilbert, false, true, 0);
}

TEST_CASE("Cartesian halo-backed Jacobi recovers affine coefficients from zero")
{
    CheckRecovery<2>();
    CheckRecovery<3>();
}

TEST_CASE("Cartesian reconstruction unsupported profiles fail before a valid retry")
{
    const auto space = V::T::Space<2>(V::T::D::SfcOrdering::Morton, true);
    const auto metrics = F::FiniteVolumePlan::ConstructMetrics(V::G::MeshFacade(space));
    auto settings = V::Settings();
    CHECK_NOTHROW(F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings));
    settings.maxOrder = 4;
    CHECK_THROWS(F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, V::Capabilities()));
    settings = V::Settings();
    settings.SORInstead = true;
    CHECK_NOTHROW(F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, V::Capabilities()));
    settings = V::Settings();
    CHECK_NOTHROW(F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, V::Capabilities()));
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    if (mpi.size > 1)
        for (int mismatch = 0; mismatch < 2; ++mismatch)
        {
            settings = V::Settings();
            if (mpi.rank == 0)
            {
                if (mismatch == 0)
                    settings.jacobiRelax = .7;
                else
                    settings.functional.manualDirWeights[1] = .5;
            }
            CHECK_THROWS(F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, V::Capabilities()));
            CHECK_NOTHROW(F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, V::Settings(), V::Capabilities()));
        }
}

TEST_CASE("Cartesian same-device placement validates shared rules and retains host execution storage")
{
    const auto space = V::T::Space<2>(V::T::D::SfcOrdering::Morton, true);
    const auto metrics = F::FiniteVolumePlan::ConstructMetrics(V::G::MeshFacade(space));
    const auto plan = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, V::Settings(), V::Capabilities());
    F::FiniteVolumeMetricOptions otherOptions;
    otherOptions.integrationOrder = 3;
    const auto otherMetrics = F::FiniteVolumePlan::ConstructMetrics(V::G::MeshFacade(space), otherOptions);
    F::ReconstructionResidencyOptions residency;
    residency.retainHostPayloads = false;
    CHECK_THROWS(plan.Place(R::Device::Host(), R::ExecutionContext::Host(), residency, &otherMetrics));
    const auto placed = plan.Place(R::Device::Host(), R::ExecutionContext::Host(), residency, &metrics);
    CHECK(placed.RetainsHostPayloads());
    CHECK(placed.Space().Same(plan.Space()));
    CHECK(placed.NumBoundaryQuadrature() == plan.NumBoundaryQuadrature());
    if (plan.NumBoundaryQuadrature())
        CHECK(placed.GetBoundaryQuadrature(0).point.isApprox(plan.GetBoundaryQuadrature(0).point));
}

TEST_CASE("Cartesian split failure survives an empty dependent phase and prevents commit")
{
    const auto space = V::T::Space<2>(V::T::D::SfcOrdering::Morton, false, false, 1, MPI_COMM_SELF);
    const auto metrics = F::FiniteVolumePlan::ConstructMetrics(V::G::MeshFacade(space));
    const auto plan = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, V::Settings(), V::Capabilities());
    auto mean = metrics.BuildField(V::Components), coefficients = plan.BuildCoefficients(V::Components);
    auto boundary = plan.BuildBoundaryValues(V::Components);
    auto workspace = plan.BuildWorkspace(V::Components);
    V::Fill(metrics, plan, space, mean, coefficients, boundary, false);
    {
        auto write = coefficients.Owned().Write();
        write.View()(0, 0) = std::numeric_limits<double>::quiet_NaN();
    }
    const auto original = coefficients.Owned().Clone();
    R::EagerEngine engine;
    const auto stream = engine.CreateCPUStream();
    plan.SubmitReconstructionIterTo(engine, stream, mean, coefficients, workspace, boundary, F::ReconstructionRegion::Core);
    plan.SubmitReconstructionIterTo(engine, stream, mean, coefficients, workspace, boundary, F::ReconstructionRegion::HaloDependent);
    plan.SubmitCommitReconstruction(engine, stream, coefficients, workspace);
    engine.Synchronize();
    CHECK_THROWS(plan.CheckStatus(workspace));
    {
        const auto expected = original.Read(), actual = coefficients.Owned().Read();
        for (I row = 0; row < metrics.NumCell(); ++row)
            for (int col = 0; col < 2 * V::Components; ++col)
                if (std::isnan(expected.View()(row, col)))
                    CHECK(std::isnan(actual.View()(row, col)));
                else
                    CHECK(actual.View()(row, col) == expected.View()(row, col));
    }
    V::Fill(metrics, plan, space, mean, coefficients, boundary, false);
    CHECK_NOTHROW(plan.DoReconstructionIter(mean, coefficients, workspace, boundary));
    R::Array<I> ids(R::RowLayout::Dense(metrics.NumCell(), 1));
    R::Array<double> points(R::RowLayout::Dense(metrics.NumCell(), 3));
    {
        auto write = ids.Write();
        for (I row = 0; row < metrics.NumCell(); ++row)
            write.View()(row, 0) = row;
    }
    CHECK_THROWS(plan.Evaluate(mean, coefficients, ids, points, mean.Owned()));
}

TEST_CASE("Cartesian shared operator banks do not grow with repeated geometric classes")
{
    // SELF isolates the storage oracle from changes in rank placement and in
    // which boundary classes a rank happens to own. Levels2/3 both contain
    // every uniform cube boundary class, while cell count grows by eight.
    std::map<std::string, uint64_t> reference;
    for (unsigned level : {2u, 3u})
    {
        const auto space = V::T::Space<3>(V::T::D::SfcOrdering::Morton, false, false, level, MPI_COMM_SELF);
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(V::G::MeshFacade(space));
        const auto plan = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, V::Settings(), V::Capabilities());
        std::map<std::string, uint64_t> bank;
        const auto report = plan.StorageReport();
        for (const auto &table : report.tables)
        {
            if (table.name == "Cartesian/rawLookup" ||
                table.name == "Cartesian/levelInverse" || table.name == "Cartesian/faceCoupling" ||
                table.name == "Cartesian/referenceRule")
            {
                REQUIRE(table.allocated);
                bank.emplace(table.name, table.payloadBytes);
            }
            // Legacy metric/basis/operator arrays must not be populated to
            // manufacture compatibility with array-shaped unstructured reads.
            if (table.name == "moments" || table.name == "faceBasis" || table.name == "matrixAInvB" ||
                table.name == "rawMatrixA" || table.name == "rawMatrixB" || table.name == "localInverse" ||
                table.name == "Cartesian/canonicalA")
                CHECK(table.payloadBytes == 0);
        }
        // Sweeps consume inverse and face coupling; retaining raw A would
        // serve only the separately requested linear-system capability.
        REQUIRE(bank.size() == 4);
        if (level == 2)
            reference = bank;
        else
            CHECK(bank == reference);
    }
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    int result = doctest::Context(argc, argv).run();
    MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    DNDS::MPI::Finalize();
    return result;
}
