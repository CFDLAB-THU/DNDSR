#include "doctest.h"
#include "CartesianPolynomialFixture.hpp"
#include "CFV/Plans/PolynomialSamplingPlan.hpp"
#include "CFV/Plans/CartesianPointBasisView.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include "DNDS/Runtime/Storage/AllocationDiagnostics.hpp"
#include <limits>
#include <set>
#ifdef DNDS_CARTESIAN_SAMPLING_TEST_CUDA
#    include <cuda_runtime_api.h>
#endif

namespace
{
    namespace P = CartesianPolynomialTest;
    namespace F = P::F;
    namespace R = P::R;
    using I = DNDS::index;
    constexpr double Sentinel = 17;

    template <int dim>
    void CheckPointGeometry(const F::CartesianPointGeometryView<dim> &point,
                            const P::G::Cartesian::CartesianMeshKernelView<dim> &mesh)
    {
        CHECK_NOTHROW(point.ValidateDevice(R::Device::Host()));
        CHECK(point.publicationIdentity == mesh.publicationIdentity);
        CHECK(point.cellKeys.data == mesh.cellKeys.data);
        CHECK(point.faceCells.data == mesh.faceCells.data);
        CHECK(point.parentMaps.data == mesh.parentMaps.data);
        CHECK(point.ownedCells == mesh.ownedCells);
        CHECK(point.ownedFaces == mesh.ownedFaces);
        CHECK(point.Geometry().publicationIdentity == mesh.publicationIdentity);
        for (I cell = 0; cell < mesh.localCells; ++cell)
        {
            CHECK(point.CellCenter(cell) == mesh.CellCenter(cell));
            CHECK(point.CellSide(cell) == mesh.CellSide(cell));
        }
        for (I face = 0; face < mesh.localFaces; ++face)
            for (unsigned side = 0; side < 2; ++side)
            {
                CHECK(point.FaceCells(face)[side] == mesh.FaceCells(face)[side]);
                if (mesh.FaceCells(face)[side] != DNDS::UnInitIndex)
                {
                    const auto expected = mesh.FaceInParent(face, side), actual = point.FaceInParent(face, side);
                    CHECK(actual.boxSide == expected.boxSide);
                    CHECK(actual.subface == expected.subface);
                    CHECK(actual.orientation == expected.orientation);
                }
            }
        // Point/basis readers retain only three borrowed arrays. Unrelated
        // incidence placement cannot become an implicit admission dependency.
        auto unrelated = mesh;
        unrelated.cellFaces.device = R::Device::CUDA(0);
        unrelated.cellFaceBits.device = R::Device::CUDA(0);
        unrelated.faceKeys.device = R::Device::CUDA(0);
        CHECK_NOTHROW(F::CartesianPointGeometryView<dim>::From(unrelated).ValidateDevice(R::Device::Host()));
        for (int defect = 0; defect < 10; ++defect)
        {
            INFO("point geometry admission defect=", defect);
            auto invalid = point;
            if (defect == 0)
                invalid.publicationIdentity = nullptr;
            if (defect == 1)
                invalid.ownedCells = invalid.localCells + 1;
            if (defect == 2)
                invalid.ownedFaces = invalid.localFaces + 1;
            if (defect == 3)
                invalid.cellKeys.width = dim;
            if (defect == 4)
                invalid.faceCells.width = 1;
            if (defect == 5)
                invalid.parentMaps.width = 2;
            if (defect == 6)
                invalid.cellKeys.device = R::Device::CUDA(0);
            if (defect == 7)
                ++invalid.cellKeys.rows;
            if (defect == 8)
                ++invalid.faceCells.rows;
            if (defect == 9)
                ++invalid.parentMaps.rows;
            CHECK_THROWS(invalid.ValidateDevice(R::Device::Host()));
        }
        CHECK_NOTHROW(point.ValidateDevice(R::Device::Host()));
    }

    std::set<uint64_t> ReconstructionAllocations()
    {
        std::set<uint64_t> result;
        for (const auto &allocation : R::AllocationDiagnostics::Snapshot().allocations)
            for (const auto &name : allocation.names)
                if (name.rfind("CFV/CartesianVR/", 0) == 0)
                    result.insert(allocation.identity);
        return result;
    }
    void FillOutput(R::Array<double> &output, R::ExecutionContext context)
    {
        R::Array<double> seed(output.Layout());
        {
            auto write = seed.Write();
            for (I row = 0; row < seed.RowCount(); ++row)
                for (I component = 0; component < P::Components; ++component)
                    write.View()(row, component) = Sentinel;
        }
        output.CopyFrom(seed, context).Wait();
    }
    void CheckSamples(const R::Array<double> &output, const R::Array<double> &points,
                      const P::Polynomial &polynomial, int derivative, R::ExecutionContext context)
    {
        const auto host = output.To(R::Device::Host(), context);
        const auto read = host.Read(), coordinates = points.Read();
        for (I row = 0; row < output.RowCount(); ++row)
            for (int component = 0; component < P::Components; ++component)
            {
                CAPTURE(row);
                CAPTURE(component);
                CAPTURE(derivative);
                const I query = row / 2;
                double expected = Sentinel;
                if (row % 2 == 1 && query < points.RowCount())
                {
                    P::G::tPoint point;
                    for (int axis = 0; axis < 3; ++axis)
                        point[axis] = coordinates.View()(query, axis);
                    expected = polynomial.Evaluate(point, component, derivative);
                }
                CHECK(read.View()(row, component) == doctest::Approx(expected).epsilon(2e-9).scale(1));
            }
    }

    template <int dim>
    void CheckSampling(int degree, bool includeGhost, bool adaptive, R::Device device)
    {
        INFO("degree=", degree, ", dimension=", dim, ", ghosts=", includeGhost, ", adaptive=", adaptive);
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
        const auto banksBefore = ReconstructionAllocations();
        const auto space = P::T::Space<dim>(P::T::D::SfcOrdering::Hilbert, adaptive, true);
        const auto settings = P::Settings(degree);
        const auto polynomial = P::MakePolynomial(space, degree);
        F::FiniteVolumeMetricOptions metricOptions;
        metricOptions.integrationOrder = settings.intOrder;
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(space), metricOptions);
        const auto context = device == R::Device::Host() ? R::ExecutionContext::Host() : R::ExecutionContext::CUDA(device.ordinal);
        const auto placedMetrics = device == R::Device::Host() ? metrics : metrics.Placed(device, context);
        const auto meanLayout = R::RowLayout::Dense(metrics.NumCell(), P::Components, P::Components + 4);
        const auto modalLayout = R::RowLayout::ColMajorWithPitch(metrics.NumCell(), P::Components * polynomial.Modes(), metrics.NumCellProc() + 5);
        auto mean = metrics.BuildField(meanLayout, R::Device::Host());
        auto coefficients = metrics.BuildField(modalLayout, R::Device::Host());
        const I sourceRows = includeGhost ? metrics.NumCellProc() : metrics.NumCell();
        const I queries = sourceRows ? sourceRows + 2 : 0, outputRows = 2 * queries + 3;
        R::Array<I> ids(R::RowLayout::Dense(queries, 1)), destinations(R::RowLayout::Dense(queries, 1));
        R::Array<double> points(R::RowLayout::Dense(queries, 3, 5));
        {
            auto cellWrite = ids.Write(), outputWrite = destinations.Write();
            auto pointWrite = points.Write();
            const auto read = space.Mesh().AcquireRead();
            const auto mesh = read.View();
            const auto axes = P::V::Axes(mesh.root);
            for (I q = 0; q < queries; ++q)
            {
                const I cell = sourceRows - 1 - q % sourceRows;
                cellWrite.View()(q, 0) = cell;
                outputWrite.View()(q, 0) = 2 * q + 1;
                auto point = P::V::Center(mesh, cell);
                for (int axis = 0; axis < dim; ++axis)
                    point.template head<dim>() += axes.col(axis) * ((.09 + .03 * axis) * mesh.CellSide(cell));
                for (int axis = 0; axis < 3; ++axis)
                    pointWrite.View()(q, axis) = point[axis];
            }
        }
        R::Array<I> emptyIds(R::RowLayout::Dense(0, 1));
        R::Array<double> emptyPoints(R::RowLayout::Dense(0, 3));
        std::optional<F::PolynomialSamplingPlan> sampling, emptySampling;
        {
            const auto reconstruction = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, P::V::Capabilities());
            emptySampling.emplace(F::PolynomialSamplingPlan(reconstruction, emptyIds, emptyPoints).WithOutputRows(emptyIds, 3));
            auto boundary = reconstruction.BuildBoundaryValues(P::Components);
            P::Fill(space, reconstruction, polynomial, mean, coefficients, boundary, false);
            if (queries)
            {
                // Invalid setup must reject even in optimized builds and leave
                // the valid publication reusable for the following setup.
                auto invalidPoints = points.Clone();
                for (int axis = 0; axis < 3; ++axis)
                {
                    {
                        auto write = invalidPoints.Write();
                        write.View()(0, axis) = std::numeric_limits<double>::quiet_NaN();
                    }
                    CHECK_THROWS(F::PolynomialSamplingPlan(reconstruction, ids, invalidPoints, true));
                    invalidPoints.CopyFrom(points).Wait();
                }
                auto invalidIds = ids.Clone();
                {
                    auto write = invalidIds.Write();
                    write.View()(0, 0) = metrics.NumCellProc();
                }
                CHECK_THROWS(F::PolynomialSamplingPlan(reconstruction, invalidIds, points, true));
            }
            {
                auto read = reconstruction.AcquireBasisRead();
                bool cartesian = false;
                read.VisitTyped([&](const auto &view)
                                {
                    using View = std::decay_t<decltype(view)>;
                    if constexpr (std::is_same_v<View, F::CartesianPointBasisView<dim>>)
                    {
                        cartesian = true;
                        CHECK(view.modes == polynomial.Modes());
                        CHECK(view.availableDerivatives == polynomial.Modes() + 1);
                        const auto geometry = space.Mesh().AcquireRead();
                        CheckPointGeometry(view.mesh, geometry.View());
                    } });
                CHECK(cartesian);
                CHECK_THROWS(read.HostView());
                read.Complete(R::Completion::Record(R::ExecutionContext::Host()));
                CHECK_THROWS(read.VisitTyped([](const auto &) {}));
            }
            if (device != R::Device::Host() && degree == 3)
            {
                F::ReconstructionResidencyOptions residency;
                residency.retainHostPayloads = false;
                residency.arbitraryPointSampling = true;
                residency.basisDerivativeOrder = degree;
                const auto resident = reconstruction.Place(device, context, residency, &placedMetrics);
                CHECK_FALSE(resident.RetainsHostPayloads());
                {
                    auto read = resident.AcquireBasisRead(context);
                    bool cartesian = false;
                    read.VisitTyped([&](const auto &view)
                                    {
                        if constexpr (std::is_same_v<std::decay_t<decltype(view)>, F::CartesianPointBasisView<dim>>)
                        {
                            cartesian = true;
                            CHECK(view.modes == polynomial.Modes());
                        } });
                    CHECK(cartesian);
                    read.Complete(R::Completion::Record(context));
                    CHECK_THROWS(read.VisitTyped([](const auto &) {}));
                }
                sampling.emplace(F::PolynomialSamplingPlan(placedMetrics, resident, ids, points, true, context)
                                     .WithOutputRows(destinations, outputRows));
            }
            else
                sampling.emplace(F::PolynomialSamplingPlan(reconstruction, ids, points, true).WithOutputRows(destinations, outputRows));
        }
        CHECK(ReconstructionAllocations() == banksBefore);
        CHECK_THROWS(sampling->BasisStorage());
        CHECK(sampling->CachedDerivativeNumber() == 0);
        CHECK(sampling->QueryNumber() == queries);
        CHECK(sampling->Size() == outputRows);
        if (device != R::Device::Host())
        {
            sampling = sampling->Placed(device, context);
            emptySampling = emptySampling->Placed(device, context);
        }
        CHECK(ReconstructionAllocations() == banksBefore);
        auto placedMean = placedMetrics.BuildField(meanLayout, device);
        auto placedCoefficients = placedMetrics.BuildField(modalLayout, device);
        placedMean.Owned().CopyFrom(mean.Owned(), context).Wait();
        placedMean.Ghost().CopyFrom(mean.Ghost(), context).Wait();
        placedCoefficients.Owned().CopyFrom(coefficients.Owned(), context).Wait();
        placedCoefficients.Ghost().CopyFrom(coefficients.Ghost(), context).Wait();
        {
            // A one-rank CUDA run has no empty owner rank. Exercise the empty
            // query/nonempty scatter extent explicitly on every placement.
            R::Array<double> emptyOutput(R::RowLayout::Dense(3, P::Components, P::Components + 3), device);
            FillOutput(emptyOutput, context);
            emptySampling->EvaluateValues(placedMean, placedCoefficients, emptyOutput);
            CheckSamples(emptyOutput, emptyPoints, polynomial, 0, context);
            emptySampling.reset();
        }
        R::Array<double> output(R::RowLayout::Dense(outputRows, P::Components, P::Components + 3), device);
        for (int derivative = 0; derivative <= polynomial.Modes(); ++derivative)
        {
            FillOutput(output, context);
            sampling->Evaluate(placedMean, placedCoefficients, output, derivative);
            CheckSamples(output, points, polynomial, derivative, context);
        }
        {
            const auto valuesOnly = sampling->WithDerivativeOrder(0);
            FillOutput(output, context);
            valuesOnly.EvaluateValues(placedMean, placedCoefficients, output);
            CheckSamples(output, points, polynomial, 0, context);
            CHECK_THROWS(valuesOnly.Evaluate(placedMean, placedCoefficients, output, 1));
        }
        {
            std::array<R::Array<double>, 3> gradients;
            F::PolynomialSampleOutputs outputs;
            outputs.values.Emplace(output);
            FillOutput(output, context);
            for (int axis = 0; axis < dim; ++axis)
            {
                gradients[axis] = R::Array<double>(R::RowLayout::ColMajorWithPitch(outputRows, P::Components, outputRows + 5), device);
                FillOutput(gradients[axis], context);
                outputs.gradients[axis].Emplace(gradients[axis]);
            }
            sampling->EvaluateValueGradient(placedMean, placedCoefficients, outputs);
            CheckSamples(output, points, polynomial, 0, context);
            for (int axis = 0; axis < dim; ++axis)
                CheckSamples(gradients[axis], points, polynomial, axis + 1, context);
        }
        if (device == R::Device::Host() && !includeGhost)
        {
            FillOutput(output, context);
            auto meanBinding = metrics.BindHalo(placedMean), coefficientBinding = metrics.BindHalo(placedCoefficients);
            auto meanTransfer = meanBinding.Begin(), coefficientTransfer = coefficientBinding.Begin();
            sampling->EvaluateValues(placedMean, placedCoefficients, output);
            meanTransfer.Wait();
            coefficientTransfer.Wait();
            CheckSamples(output, points, polynomial, 0, context);
        }
        FillOutput(output, context);
        {
            R::EagerEngine engine;
            const auto stream = device == R::Device::Host() ? engine.CreateCPUStream() : engine.CreateStream(std::make_shared<R::CUDALauncher>(device.ordinal));
            auto owner = std::make_unique<F::PolynomialSamplingPlan>(std::move(*sampling));
            sampling.reset();
            owner->Evaluate(engine, stream, placedMean, placedCoefficients, output, polynomial.Modes());
            owner.reset();
            engine.Synchronize();
        }
        CheckSamples(output, points, polynomial, polynomial.Modes(), context);
    }
}

TEST_CASE("Cartesian arithmetic sampling preserves independent ownership maps layouts and queued lifetimes")
{
    R::Device device = R::Device::Host();
#ifdef DNDS_CARTESIAN_SAMPLING_TEST_CUDA
    int ordinal = 0;
    REQUIRE(cudaGetDevice(&ordinal) == cudaSuccess);
    device = R::Device::CUDA(ordinal);
#endif
    for (int degree : {2, 3})
        for (bool ghosts : {false, true})
        {
            CheckSampling<2>(degree, ghosts, true, device);
            CheckSampling<3>(degree, ghosts, true, device);
        }
    CheckSampling<2>(2, true, false, device);
    CheckSampling<3>(3, true, false, device);
}
