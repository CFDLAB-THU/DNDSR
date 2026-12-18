#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "CartesianPolynomialFixture.hpp"
#include "CartesianSplitPatchFixture.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include <cuda_runtime.h>

namespace
{
    namespace P = CartesianPolynomialTest;
    namespace F = P::F;
    namespace R = P::R;
    using I = DNDS::index;
    int deviceOrdinal = 0;

    template <int dim>
    void CheckPolynomial(const P::T::C::CartesianCellSpace<dim> &space, int degree, int ordinal, bool derivativePenalty)
    {
        auto settings = P::Settings(degree);
        if (derivativePenalty)
        {
            settings.bcWeight = 1.3;
            settings.boundaryDerivativeWeights = {.7, .4, .2, .1};
        }
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = settings.intOrder;
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(space), options);
        const auto host = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, P::V::Capabilities());
        const auto polynomial = P::MakePolynomial(space, degree);
        REQUIRE(host.NRecDOF() == polynomial.Modes());
        const auto context = R::ExecutionContext::CUDA(ordinal);
        const auto placedMetrics = metrics.Placed(context.device, context);
        F::ReconstructionResidencyOptions residency;
        residency.retainHostPayloads = false;
        residency.arbitraryPointSampling = true;
        residency.basisDerivativeOrder = degree;
        const auto device = host.Place(context.device, context, residency, &placedMetrics);
        auto means = metrics.BuildField(P::Components), coefficients = host.BuildCoefficients(P::Components);
        auto boundary = host.BuildBoundaryValues(P::Components);
        auto deviceMeans = placedMetrics.BuildField(P::Components), deviceCoefficients = device.BuildCoefficients(P::Components);
        auto output = host.BuildCoefficients(P::Components);
        auto work = device.BuildWorkspace(P::Components);
        const auto upload = [&]
        {
            deviceMeans.Owned().CopyFrom(means.Owned(), context).Wait();
            deviceMeans.Ghost().CopyFrom(means.Ghost(), context).Wait();
            deviceCoefficients.Owned().CopyFrom(coefficients.Owned(), context).Wait();
            deviceCoefficients.Ghost().CopyFrom(coefficients.Ghost(), context).Wait();
        };
        P::Fill(space, host, polynomial, means, coefficients, boundary, true);
        const auto expected = P::Sweep(space, settings, polynomial, means, coefficients);
        upload();
        const auto deviceBoundary = device.PlaceBoundaryValues(boundary);
        device.DoReconstructionIterTo(deviceMeans, deviceCoefficients, work, deviceBoundary);
        output.Owned().CopyFrom(work.temporary.Owned(), context).Wait();
        P::CheckField(output, expected);
        device.CommitReconstruction(deviceCoefficients, work);
        output.Owned().CopyFrom(deviceCoefficients.Owned(), context).Wait();
        P::CheckField(output, expected);

        P::Fill(space, host, polynomial, means, coefficients, boundary, false);
        upload();
        // Homogeneous boundary derivative penalties change the discrete
        // solution. Sampling still checks the exact manufactured coefficients.
        if (!derivativePenalty)
            device.DoReconstructionIter(deviceMeans, deviceCoefficients, work, deviceBoundary);
        output.Owned().CopyFrom(deviceCoefficients.Owned(), context).Wait();
        {
            const auto reference = coefficients.Owned().Read(), actual = output.Owned().Read();
            for (I cell = 0; cell < metrics.NumCell(); ++cell)
                for (I col = 0; col < polynomial.Modes() * P::Components; ++col)
                    CHECK(actual.View()(cell, col) == doctest::Approx(reference.View()(cell, col)).epsilon(3e-10).scale(1));
        }
        device.BindHalo(deviceCoefficients).Begin(context).Wait();
        R::Array<I> cells(R::RowLayout::Dense(metrics.NumCellProc(), 1));
        R::Array<double> points(R::RowLayout::Dense(metrics.NumCellProc(), 3));
        {
            auto ids = cells.Write();
            auto positions = points.Write();
            const auto read = space.Mesh().AcquireRead();
            const auto mesh = read.View();
            const auto axes = P::V::Axes(mesh.root);
            for (I cell = 0; cell < metrics.NumCellProc(); ++cell)
            {
                ids.View()(cell, 0) = cell;
                auto point = P::V::Center(mesh, cell);
                for (int axis = 0; axis < dim; ++axis)
                    point.template head<dim>() += axes.col(axis) * (.08 * (axis + 1) * mesh.CellSide(cell));
                for (int axis = 0; axis < 3; ++axis)
                    positions.View()(cell, axis) = point[axis];
            }
        }
        const auto deviceCells = cells.To(context.device, context);
        const auto devicePoints = points.To(context.device, context);
        R::Array<double> values(R::RowLayout::Dense(metrics.NumCellProc(), P::Components, P::Components + 3), context.device);
        const auto pointRead = points.Read();
        for (int derivative = 0; derivative <= polynomial.Modes(); ++derivative)
        {
            device.EvaluateDerivative(deviceMeans, deviceCoefficients, deviceCells, devicePoints, values, derivative);
            const auto copy = values.To(R::Device::Host(), context);
            const auto actual = copy.Read();
            for (I cell = 0; cell < metrics.NumCellProc(); ++cell)
            {
                P::G::tPoint point;
                for (int axis = 0; axis < 3; ++axis)
                    point[axis] = pointRead.View()(cell, axis);
                for (int component = 0; component < P::Components; ++component)
                    CHECK(actual.View()(cell, component) == doctest::Approx(polynomial.Evaluate(point, component, derivative)).epsilon(2e-9).scale(1));
            }
        }
        REQUIRE(cudaGetLastError() == cudaSuccess);
    }

    template <int dim>
    void CheckPolynomial(int degree, P::T::D::SfcOrdering ordering, bool adaptive, bool rotated, int ordinal,
                         bool derivativePenalty = false)
    {
        INFO("degree=", degree, ", dim=", dim, ", ordering=", int(ordering), ", adaptive=", adaptive, ", rotated=", rotated);
        CheckPolynomial(P::T::Space<dim>(ordering, adaptive, rotated), degree, ordinal, derivativePenalty);
    }
}

TEST_CASE("Cartesian cubic CUDA sweeps include all 24 patches of a fully split cell")
{
    CheckPolynomial(P::T::FullySplitSpace(), 3, deviceOrdinal, false);
}

TEST_CASE("Cartesian quadratic and cubic CUDA sweeps and all physical derivatives match independent polynomials")
{
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    for (int degree : {2, 3})
        for (auto ordering : {P::T::D::SfcOrdering::Morton, P::T::D::SfcOrdering::Hilbert})
            for (bool adaptive : {false, true})
                for (bool rotated : {false, true})
                {
                    CheckPolynomial<2>(degree, ordering, adaptive, rotated, deviceOrdinal);
                    CheckPolynomial<3>(degree, ordering, adaptive, rotated, deviceOrdinal);
                }
}

TEST_CASE("Cartesian CUDA homogeneous boundary derivative penalties match independent discrete sweeps")
{
    for (int degree : {2, 3})
        for (bool adaptive : {false, true})
        {
            CheckPolynomial<2>(degree, P::T::D::SfcOrdering::Hilbert, adaptive, true, deviceOrdinal, true);
            CheckPolynomial<3>(degree, P::T::D::SfcOrdering::Hilbert, adaptive, true, deviceOrdinal, true);
        }
}

int main(int argc, char **argv)
{
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
        return 1;
    int devices = 0;
    const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
    int valid = cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0;
    deviceOrdinal = devices == 1 ? 0 : mpi.rank;
    valid = valid && deviceOrdinal < devices;
    MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!valid)
    {
        DNDS::MPI::Finalize();
        return 2;
    }
    if (cudaSetDevice(deviceOrdinal) != cudaSuccess)
    {
        DNDS::MPI::Finalize();
        return 3;
    }
    int result = doctest::Context(argc, argv).run();
    MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    DNDS::MPI::Finalize();
    return result;
}
