#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CartesianReconstructionFixture.hpp"
#include "DNDS/Runtime/Storage/AllocationDiagnostics.hpp"
#include <cuda_runtime.h>
#include <set>

namespace
{
    namespace V = CartesianReconstructionTest;
    namespace F = V::F;
    namespace R = V::R;
    using I = DNDS::index;

    std::set<std::pair<uint64_t, size_t>> BankAllocations(R::Device device)
    {
        std::set<std::pair<uint64_t, size_t>> result;
        for (const auto &allocation : R::AllocationDiagnostics::Snapshot().allocations)
            if (allocation.device == device)
                for (const auto &name : allocation.names)
                    if (name.rfind("CFV/CartesianVR/", 0) == 0)
                    {
                        result.emplace(allocation.identity, allocation.bytes);
                        break;
                    }
        return result;
    }

    template <int dim>
    void CheckDevice(V::T::D::SfcOrdering ordering, bool adaptive, bool rotated, int ordinal)
    {
        INFO("dimension=", dim, ", ordering=", int(ordering), ", adaptive=", adaptive, ", rotated=", rotated);
        struct DiagnosticsScope
        {
            bool enabled = R::AllocationDiagnostics::Enabled();
            DiagnosticsScope() { R::AllocationDiagnostics::Enable(); }
            ~DiagnosticsScope()
            {
                if (!enabled)
                    R::AllocationDiagnostics::Enable(false);
            }
        } diagnostics;
        const auto space = V::T::Space<dim>(ordering, adaptive, rotated);
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(V::G::MeshFacade(space));
        const auto host = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, V::Settings(), V::Capabilities());
        const auto context = R::ExecutionContext::CUDA(ordinal);
        const auto deviceMetrics = metrics.Placed(context.device, context);
        F::ReconstructionResidencyOptions residency;
        residency.arbitraryPointSampling = true;
        residency.retainHostPayloads = true;
        const auto retained = host.Place(context.device, context, residency, &deviceMetrics);
        CHECK(retained.RetainsHostPayloads());
        const auto bankAllocations = BankAllocations(context.device);
        REQUIRE_FALSE(bankAllocations.empty());
        residency.retainHostPayloads = false;
        const auto resident = retained.Place(context.device, context, residency, &deviceMetrics);
        CHECK(BankAllocations(context.device) == bankAllocations);
        CHECK_FALSE(resident.RetainsHostPayloads());
        CHECK(retained.RetainsHostPayloads());
        CHECK(resident.Space().Same(retained.Space()));
        auto restore = residency;
        restore.retainHostPayloads = true;
        CHECK_THROWS(resident.Place(context.device, context, restore));
        CHECK_THROWS(resident.Place(context.device, context, restore, &deviceMetrics));
        CHECK_FALSE(resident.Place(context.device, context, residency).RetainsHostPayloads());
        if (host.NumBoundaryQuadrature())
        {
            CHECK(retained.GetBoundaryQuadrature(0).point.isApprox(host.GetBoundaryQuadrature(0).point));
            CHECK_THROWS(resident.GetBoundaryQuadrature(0));
        }
        F::FiniteVolumeMetricOptions otherOptions;
        otherOptions.integrationOrder = 3;
        const auto otherMetrics = F::FiniteVolumePlan::ConstructMetrics(V::G::MeshFacade(space), otherOptions);
        const auto otherDeviceMetrics = otherMetrics.Placed(context.device, context);
        CHECK_THROWS(host.Place(context.device, context, residency, &otherDeviceMetrics));
        CHECK_THROWS(retained.Place(context.device, context, residency, &otherDeviceMetrics));
        CHECK_THROWS(resident.Place(context.device, context, residency, &otherDeviceMetrics));
        REQUIRE(resident.SupportsKernel(F::ReconstructionDeviceKernel::FP64));
        CHECK(resident.Space().Same(host.Space()));
        auto mean = metrics.BuildField(V::Components), input = host.BuildCoefficients(V::Components);
        auto boundary = host.BuildBoundaryValues(V::Components);
        auto deviceMean = deviceMetrics.BuildField(V::Components), deviceCoefficients = resident.BuildCoefficients(V::Components);
        auto output = host.BuildCoefficients(V::Components);
        auto workspace = resident.BuildWorkspace(V::Components);
        auto upload = [&]
        {
            deviceMean.Owned().CopyFrom(mean.Owned(), context).Wait();
            deviceMean.Ghost().CopyFrom(mean.Ghost(), context).Wait();
            deviceCoefficients.Owned().CopyFrom(input.Owned(), context).Wait();
            deviceCoefficients.Ghost().CopyFrom(input.Ghost(), context).Wait();
        };
        V::Fill(metrics, host, space, mean, input, boundary, true);
        const auto expected = V::SweepOracle(space, mean, input, V::Settings().jacobiRelax);
        upload();
        {
            INFO("uploaded means and coefficients");
            const auto uploadedMean = deviceMean.Owned().To(R::Device::Host(), context);
            const auto uploadedCoefficients = deviceCoefficients.Owned().To(R::Device::Host(), context);
            const auto referenceMean = mean.Owned().Read(), actualMean = uploadedMean.Read();
            const auto referenceCoefficients = input.Owned().Read(), actualCoefficients = uploadedCoefficients.Read();
            for (I row = 0; row < mean.Owned().RowCount(); ++row)
            {
                for (I column = 0; column < V::Components; ++column)
                    CHECK(actualMean.View()(row, column) == referenceMean.View()(row, column));
                for (I column = 0; column < dim * V::Components; ++column)
                    CHECK(actualCoefficients.View()(row, column) == referenceCoefficients.View()(row, column));
            }
        }
        auto deviceBoundary = resident.PlaceBoundaryValues(boundary);
        resident.DoReconstructionIterTo(deviceMean, deviceCoefficients, workspace, deviceBoundary);
        resident.CheckStatus(workspace);
        {
            INFO("sweep temporary before commit");
            output.Owned().CopyFrom(workspace.temporary.Owned(), context).Wait();
            V::CheckCoefficients(output, expected);
        }
        resident.CommitReconstruction(deviceCoefficients, workspace);
        output.Owned().CopyFrom(deviceCoefficients.Owned(), context).Wait();
        V::CheckCoefficients(output, expected);

        V::Fill(metrics, host, space, mean, input, boundary, false);
        upload();
        resident.DoReconstructionIter(deviceMean, deviceCoefficients, workspace, deviceBoundary);
        resident.BindHalo(deviceCoefficients).Begin(context).Wait();
        const auto geometricRead = space.Mesh().AcquireRead();
        const auto geometric = geometricRead.View();
        const auto axes = V::Axes(space.Mesh().Root());
        R::Array<I> ids(R::RowLayout::Dense(metrics.NumCellProc(), 1));
        R::Array<double> points(R::RowLayout::Dense(metrics.NumCellProc(), 3));
        {
            auto id = ids.Write();
            auto point = points.Write();
            for (I cell = 0; cell < metrics.NumCellProc(); ++cell)
            {
                id.View()(cell, 0) = cell;
                auto coordinate = V::Center(geometric, cell);
                for (int axis = 0; axis < dim; ++axis)
                    coordinate.template head<dim>() += axes.col(axis) * (.13 * (axis + 1) * geometric.CellSide(cell));
                for (int axis = 0; axis < 3; ++axis)
                    point.View()(cell, axis) = coordinate[axis];
            }
        }
        const auto deviceIds = ids.To(context.device, context);
        const auto devicePoints = points.To(context.device, context);
        const auto coordinates = points.Read();
        R::Array<double> deviceValues(R::RowLayout::Dense(metrics.NumCellProc(), V::Components), context.device);
        for (int derivative = 0; derivative <= dim; ++derivative)
        {
            resident.EvaluateDerivative(deviceMean, deviceCoefficients, deviceIds, devicePoints, deviceValues, derivative);
            const auto values = deviceValues.To(R::Device::Host(), context);
            const auto read = values.Read();
            for (I cell = 0; cell < metrics.NumCellProc(); ++cell)
                for (int component = 0; component < V::Components; ++component)
                {
                    V::G::tPoint coordinate;
                    for (int axis = 0; axis < 3; ++axis)
                        coordinate[axis] = coordinates.View()(cell, axis);
                    const double reference = derivative ? V::Gradient(component, dim)[derivative - 1] : V::Value(coordinate, component, dim);
                    CHECK(read.View()(cell, component) == doctest::Approx(reference).epsilon(3e-11).scale(1));
                }
        }
        REQUIRE(cudaGetLastError() == cudaSuccess);
    }
}

TEST_CASE("Cartesian shared reconstruction CUDA matches independent systems and physical sampling")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    int devices = 0;
    REQUIRE(cudaGetDeviceCount(&devices) == cudaSuccess);
    REQUIRE(devices > 0);
    const int ordinal = devices == 1 ? 0 : mpi.rank;
    REQUIRE(ordinal < devices);
    REQUIRE(cudaSetDevice(ordinal) == cudaSuccess);
    for (auto ordering : {V::T::D::SfcOrdering::Morton, V::T::D::SfcOrdering::Hilbert})
        for (bool adaptive : {false, true})
            for (bool rotated : {false, true})
            {
                CheckDevice<2>(ordering, adaptive, rotated, ordinal);
                CheckDevice<3>(ordering, adaptive, rotated, ordinal);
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
