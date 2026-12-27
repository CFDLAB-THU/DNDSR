#pragma once

#include "CartesianSolidNumericsFixture.hpp"
#include "CFV/Plans/CellPolynomialSampling.hpp"
#include "Geom/IO/NativeMeshCGNS.hpp"
#include "Geom/Unstructured/UnstructuredMeshHelpers.hpp"
#include <Eigen/Geometry>
#ifdef __CUDACC__
#    include "DNDS/Runtime/Execution/CUDAStream.hpp"
#    include <cuda_runtime.h>
#endif

namespace CartesianVolumeTest
{
    namespace S = CartesianSolidNumericsTest;
    namespace F = S::F;
    namespace R = S::R;
    namespace G = S::G;
    namespace Q = S::Q;
    namespace T = S::T;
    using I = DNDS::index;
    using Point = Eigen::Vector3d;
    constexpr double Sentinel = -719.25;
    R::Device TestDevice();
    inline R::ExecutionContext Context()
    {
        return TestDevice() == R::Device::Host() ? R::ExecutionContext::Host()
                                                 : R::ExecutionContext::CUDA(TestDevice().ordinal);
    }
    inline I RuleCount(int order, int dimension)
    {
        I result = 1;
        for (int i = 0; i < dimension; ++i)
            result *= order / 2 + 1;
        return result;
    }
    inline R::Array<double> Filled(I rows, I width, double value = Sentinel)
    {
        R::Array<double> host(R::RowLayout::Dense(rows, width, width + 2));
        {
            auto write = host.Write();
            for (I row = 0; row < rows; ++row)
                for (I column = 0; column < width; ++column)
                    write.View()(row, column) = value;
        }
        return host.To(TestDevice(), Context());
    }
    template <int dim>
    struct Case
    {
        T::C::CartesianCellSpace<dim> space;
        T::C::CartesianSolidMask<dim> mask;
        S::Geometry geometry;
        static T::C::CartesianCellSpace<dim> Space(T::D::SfcOrdering order, bool adaptive, unsigned level)
        {
            auto base = S::Fixture<dim>::BuildSpace(order, adaptive, true, level, false);
            if constexpr (dim == 3)
            {
                auto root = base.Mesh().Root();
                Eigen::Matrix3d axes = (Eigen::AngleAxisd(.37, Point::UnitZ()) *
                                        Eigen::AngleAxisd(.29, Point::UnitX()) * Eigen::AngleAxisd(-.19, Point::UnitY()))
                                           .toRotationMatrix();
                if (order == T::D::SfcOrdering::Hilbert)
                    axes.col(0) *= -1;
                for (int a = 0; a < dim; ++a)
                    for (int b = 0; b < dim; ++b)
                        root.axes[a][b] = axes(a, b);
                base = T::C::CartesianCellSpace<dim>::Build(T::C::CartesianTreeMesh<dim>::Build(
                    base.Mesh().Topology(), root, nullptr, base.Mesh().BoundaryZones()));
            }
            return base;
        }
        Case(T::D::SfcOrdering order, bool adaptive, S::SolidCase kind, unsigned level = 2)
            : space(Space(order, adaptive, level)), mask(S::Fixture<dim>::BuildMask(space, kind)),
              geometry(S::Fixture<dim>::BuildGeometry(space, kind)) {}
    };
    template <class View, class Output>
    DNDS_DEVICE_CALLABLE void VolumeRow(View view, Output output, I cell)
    {
        for (I q = view.Begin(cell); q < view.End(cell); ++q)
        {
            const auto point = view.GetPoint(q);
            for (int axis = 0; axis < 3; ++axis)
                output(q, axis) = point[axis];
            output(q, 3) = view.GetWeight(q);
            output(q, 4) = view.IsActive(cell);
        }
    }
    template <class View, class Input, class Output>
    DNDS_DEVICE_CALLABLE void SampleRow(View view, Input coefficients, Output output,
                                        I cell, int modes, int derivatives, int components)
    {
        if (!view.IsActive(cell))
            return;
        for (I q = view.quadrature.Begin(cell); q < view.quadrature.End(cell); ++q)
        {
            const auto point = view.PreparePoint(cell, q);
            for (int component = 0; component < components; ++component)
                for (int derivative = 0; derivative < derivatives; ++derivative)
                {
                    double value = derivative == 0 ? coefficients(cell, component * (modes + 1)) : 0;
                    for (int mode = 0; mode < modes; ++mode)
                        value += coefficients(cell, component * (modes + 1) + mode + 1) *
                                 view.EvaluateAtPoint(cell, q, point, derivative, mode);
                    output(q, component * derivatives + derivative) = value;
                }
        }
    }
    template <class View, class Output>
    DNDS_DEVICE_CALLABLE void PenaltyRow(View view, Output output, I face)
    {
        if (view.NumericalTopology().ActiveParentSlot(face) < 0)
            return;
        for (I q = view.FaceQuadratureBegin(face); q < view.FaceQuadratureEnd(face); ++q)
            output(q, 0) = view.GetFacePenaltyDistance(face, q);
    }
#ifdef __CUDACC__
    template <class View, class Output>
    __global__ void VolumeKernel(View view, Output output)
    {
        for (I cell = I(blockIdx.x) * blockDim.x + threadIdx.x; cell < view.ParentCount(); cell += I(gridDim.x) * blockDim.x)
            VolumeRow(view, output, cell);
    }
    template <class View, class Input, class Output>
    __global__ void SampleKernel(View view, Input coefficients, Output output, int modes, int derivatives, int components)
    {
        for (I cell = I(blockIdx.x) * blockDim.x + threadIdx.x; cell < view.quadrature.ParentCount(); cell += I(gridDim.x) * blockDim.x)
            SampleRow(view, coefficients, output, cell, modes, derivatives, components);
    }
    template <class View, class Output>
    __global__ void PenaltyKernel(View view, Output output, I faces)
    {
        for (I face = I(blockIdx.x) * blockDim.x + threadIdx.x; face < faces; face += I(gridDim.x) * blockDim.x)
            PenaltyRow(view, output, face);
    }
#endif
    inline R::Array<double> Volume(F::CellQuadratureRead &read, I rows)
    {
        auto output = Filled(rows, 5);
        {
            auto write = output.Write(Context());
            read.VisitTyped([&](const auto &view)
                            {
                                view.ValidateDevice(TestDevice());
#ifdef __CUDACC__
                                if (view.ParentCount())
                                    VolumeKernel<<<8, 64, 0, R::CUDAStream(Context())>>>(view, write.View());
                                REQUIRE(cudaGetLastError() == cudaSuccess);
#else
                                for (I cell = 0; cell < view.ParentCount(); ++cell)
                                    VolumeRow(view, write.View(), cell);
#endif
                            });
            const auto completion = R::Completion::Record(Context());
            read.Complete(completion);
            write.Complete(completion);
            read.Wait();
        }
        CHECK_THROWS(read.VisitTyped([](const auto &) {}));
        return output.To(R::Device::Host(), Context());
    }
    inline R::Array<double> Sample(F::CellPolynomialSamplingRead &read, const R::Array<double> &coefficients,
                                   int modes, int derivatives, int components, I rows)
    {
        auto output = Filled(rows, components * derivatives);
        {
            const auto input = coefficients.Read(Context());
            auto write = output.Write(Context());
            read.VisitTyped([&](const auto &view)
                            {
                                view.ValidateDevice(TestDevice());
#ifdef __CUDACC__
                                if (view.quadrature.ParentCount())
                                    SampleKernel<<<8, 64, 0, R::CUDAStream(Context())>>>(view, input.View(), write.View(), modes, derivatives, components);
                                REQUIRE(cudaGetLastError() == cudaSuccess);
#else
                                for (I cell = 0; cell < view.quadrature.ParentCount(); ++cell)
                                    SampleRow(view, input.View(), write.View(), cell, modes, derivatives, components);
#endif
                            });
            const auto completion = R::Completion::Record(Context());
            read.Complete(completion);
            write.Complete(completion);
            read.Wait();
        }
        CHECK_THROWS(read.VisitTyped([](const auto &) {}));
        return output.To(R::Device::Host(), Context());
    }
    template <int dim>
    void CheckVolume(T::D::SfcOrdering ordering, bool adaptive, unsigned level = 2)
    {
        Case<dim> fixture(ordering, adaptive, S::SolidCase::Low, level);
        const auto base = F::FiniteVolumePlan::ConstructMetrics(fixture.space, fixture.mask);
        CHECK(base.NumCell() == fixture.geometry.physical.owned);
        CHECK(base.NumCellProc() == I(fixture.geometry.cellToLeaf.size()));
        CHECK_THROWS(base.AcquireVolumeQuadratureRead(6));
        CHECK_THROWS(base.WithCellQuadratures({{0, false, true, true}}));
        const auto sparse = base.WithCellQuadratures({{6, false, false, false}});
        CHECK(sparse.SameNumericalDomain(base));
        CHECK_FALSE(sparse.VolumeQuadrature(6).HasCoordinates());
        CHECK_FALSE(sparse.VolumeQuadrature(6).HasWeights());
        const auto complete = sparse.WithCellQuadratures({{6, true, true, false}, {6, false, false, true}, {1, false, true, true}, {3, true, true, true}});
        CHECK_FALSE(sparse.VolumeQuadrature(6).FullLocal());
        CHECK(complete.VolumeQuadrature(6).FullLocal());
        const auto &geometry = fixture.geometry.physical;
        for (int order : {1, 3, 6})
        {
            INFO("volume dimension=", dim, ", order=", order, ", adaptive=", adaptive);
            const auto &rule = complete.VolumeQuadrature(order);
            CHECK(rule.IsArithmetic());
            CHECK(rule.PointLayout().IsUniform());
            CHECK_THROWS(rule.Offsets());
            CHECK_THROWS(rule.Points());
            CHECK_THROWS(rule.Weights());
            const I parents = rule.FullLocal() ? complete.NumCellProc() : complete.NumCell();
            const I pointsPerCell = RuleCount(order, dim);
            auto read = [&]
            {
                const auto temporary = complete.Placed(TestDevice(), Context());
                return temporary.AcquireVolumeQuadratureRead(order, Context());
            }();
            read.VisitTyped([&](const auto &view)
                            {
                CHECK(view.ParentCount() == parents);
                CHECK(view.TotalSamples() == parents * pointsPerCell);
                CHECK(view.HasCoordinates());
                CHECK(view.HasWeights());
                for (I cell = 0; cell < parents; ++cell)
                {
                    CHECK(view.Begin(cell) == cell * pointsPerCell);
                    CHECK(view.End(cell) == (cell + 1) * pointsPerCell);
                } });
            auto moved = std::move(read);
            CHECK_THROWS(read.VisitTyped([](const auto &) {}));
            if (TestDevice() != R::Device::Host())
                CHECK_THROWS(moved.Complete(R::Completion::Record(R::ExecutionContext::Host())));
            const auto samples = Volume(moved, parents * pointsPerCell);
            const auto values = samples.Read();
            const auto v = values.View();
            for (I cell = 0; cell < parents; ++cell)
            {
                const double side = geometry.side[size_t(cell)], volume = std::pow(side, dim);
                for (I q = cell * pointsPerCell; q < (cell + 1) * pointsPerCell; ++q)
                {
                    CHECK(v(q, 4) == double(fixture.geometry.active[size_t(cell)]));
                    CHECK(std::isfinite(v(q, 3)));
                    CHECK(v(q, 3) > 0);
                }
                for (int a = 0; a <= order; ++a)
                    for (int b = 0; b <= order - a; ++b)
                        for (int c = 0; c <= (dim == 3 ? order - a - b : 0); ++c)
                        {
                            double integral = 0;
                            for (I q = cell * pointsPerCell; q < (cell + 1) * pointsPerCell; ++q)
                            {
                                const Point point{v(q, 0), v(q, 1), v(q, 2)};
                                const Point xi = geometry.axes.transpose() * (point - geometry.centers[size_t(cell)]) / (.5 * side);
                                integral += v(q, 3) * std::pow(xi[0], a) * std::pow(xi[1], b) * std::pow(xi[2], c);
                            }
                            const double mean = a % 2 || b % 2 || c % 2 ? 0. : 1. / ((a + 1) * (b + 1) * (c + 1));
                            CHECK(integral / volume == doctest::Approx(mean).epsilon(4e-12).scale(1));
                        }
            }
        }
    }
    template <int dim>
    void CheckSampling(T::D::SfcOrdering ordering, S::SolidCase kind, int degree)
    {
        Case<dim> fixture(ordering, true, kind);
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = 6;
        const auto base = F::FiniteVolumePlan::ConstructMetrics(fixture.space, fixture.mask, options);
        const auto layoutOnly = base.WithCellQuadratures({{6, true, false, false}});
        const auto complete = base.WithCellQuadratures({{6, true, true, true}});
        auto settings = Q::Settings(degree, 6);
        settings.cacheDiffBase = ordering == T::D::SfcOrdering::Hilbert;
        settings.cacheDiffBaseOrder = 0;
        const F::ReconstructionCapabilities capabilities{false, false, false, false, false};
        const auto reconstruction = F::VariationalReconstructionPlan::ConstructRecCoeff(base, settings, capabilities);
        const auto polynomial = Q::MakePolynomial(fixture.space, degree);
        const I modes = polynomial.Modes(), components = Q::Components, derivatives = I(Q::Orders(dim, degree).size());
        R::Array<double> host(R::RowLayout::Dense(base.NumCellProc(), components * (modes + 1)));
        {
            const auto geometry = fixture.space.Mesh().AcquireRead();
            auto write = host.Write();
            for (I cell = 0; cell < base.NumCellProc(); ++cell)
            {
                const auto key = geometry.View().CellKey(fixture.geometry.cellToLeaf[size_t(cell)]);
                Point center = Point::Zero();
                const double half = std::ldexp(.5, -int(key.level));
                for (int axis = 0; axis < dim; ++axis)
                    center[axis] = std::ldexp(double(key.anchor[axis]), -int(geometry.View().height)) + half;
                for (int component = 0; component < components; ++component)
                {
                    const auto coefficient = polynomial.CellCoefficients(center, half, component);
                    for (I mode = 0; mode <= modes; ++mode)
                        write.View()(cell, component * (modes + 1) + mode) = !fixture.geometry.active[size_t(cell)]
                                                                                 ? std::numeric_limits<double>::quiet_NaN()
                                                                             : mode == 0 ? polynomial.CellMean(center, half, component)
                                                                                         : coefficient[mode];
                }
            }
        }
        const auto coefficients = host.To(TestDevice(), Context());
        auto volumeRead = complete.AcquireVolumeQuadratureRead(6);
        const I count = base.NumCellProc() * RuleCount(6, dim);
        R::Array<double> samplePoints(R::RowLayout::Dense(count, 3));
        {
            auto write = samplePoints.Write();
            volumeRead.VisitTyped([&](const auto &view)
                                  {
                for (I q = 0; q < count; ++q)
                    for (int axis = 0; axis < 3; ++axis) write.View()(q,axis) = view.GetPoint(q)[axis]; });
        }
        const auto points = samplePoints.Read();
        for (bool withCoordinates : {false, true})
        {
            const auto metrics = withCoordinates ? complete : layoutOnly;
            const F::CellPolynomialSampling sampling(metrics, reconstruction, 6, degree);
            CHECK(sampling.CachedDerivativeNumber() == derivatives);
            CHECK_THROWS(sampling.BasisStorage());
            CHECK_THROWS(sampling.PointStorage());
            CHECK_THROWS(sampling.MomentStorage());
            auto read = [&]
            {
                const auto resident = metrics.Placed(TestDevice(), Context());
                const auto vr = TestDevice() == R::Device::Host() ? reconstruction
                                                                  : reconstruction.Place(TestDevice(), Context(), {}, &resident);
                const auto temporary = sampling.Placed(resident, vr, Context());
                return temporary.AcquireRead(Context());
            }();
            read.VisitTyped([&](const auto &view)
                            {
                if constexpr (std::is_same_v<std::decay_t<decltype(view)>, F::CartesianCellPolynomialSamplingView<dim>>)
                {
                    CHECK(view.referenceBasis.RowCount() == RuleCount(6, dim));
                    CHECK(view.referenceBasis.Width() == modes * derivatives);
                }
                else FAIL("Cartesian sampling lost its typed volume table"); });
            const auto result = Sample(read, coefficients, int(modes), int(derivatives), int(components), count);
            const auto value = result.Read();
            for (I cell = 0; cell < base.NumCellProc(); ++cell)
                for (I q = cell * RuleCount(6, dim); q < (cell + 1) * RuleCount(6, dim); ++q)
                    for (int component = 0; component < components; ++component)
                        for (int derivative = 0; derivative < derivatives; ++derivative)
                        {
                            const Point point{points.View()(q, 0), points.View()(q, 1), points.View()(q, 2)};
                            const double expected = fixture.geometry.active[size_t(cell)] ? polynomial.Evaluate(point, component, derivative) : Sentinel;
                            CHECK(value.View()(q, component * derivatives + derivative) == doctest::Approx(expected).epsilon(3e-9).scale(1));
                        }
        }
        const auto foreign = F::FiniteVolumePlan::ConstructMetrics(G::MeshFacade(fixture.space), options).WithCellQuadratures({{6, true, true, true}});
        CHECK_THROWS(F::CellPolynomialSampling(foreign, reconstruction, 6, degree));
    }
    template <int dim>
    void CheckPenalty()
    {
        // Axis-aligned low-side solid meets a coarse active cell across fine
        // patches, making the 3D lower clamp distinguishable from h/2.
        S::Fixture<dim> fixture(T::D::SfcOrdering::Morton, true, S::SolidCase::Low, false);
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = 6;
        options.facePenaltyDistances = true;
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(fixture.space, fixture.mask, options);
        const auto resident = metrics.Placed(TestDevice(), Context());
        CHECK_THROWS(resident.FacePenaltyDistances());
        std::vector<double> expected(size_t(metrics.NumFaceProc()), Sentinel);
        I splitCoarse = 0;
        const auto &g = fixture.geometry.physical;
        for (I cell = 0; cell < metrics.NumCell(); ++cell)
            for (const auto &face : g.cells[size_t(cell)])
            {
                const double volume = std::pow(g.side[size_t(cell)], dim);
                const bool boundary = face.other == DNDS::UnInitIndex;
                const Point delta = boundary ? Point(2 * (face.center - g.centers[size_t(cell)]))
                                             : Point(g.centers[size_t(face.other)] - g.centers[size_t(cell)]);
                const double otherVolume = boundary ? volume : std::pow(g.side[size_t(face.other)], dim);
                const double scale = 2 * std::min(volume, otherVolume) / face.area;
                const double distance = std::clamp(std::abs(delta.dot(face.normal)), .25 * scale, 2 * scale) * (boundary ? .5 : 1);
                expected[size_t(face.id)] = distance;
                if (face.zone == S::WallZone && std::pow(face.area, 1. / (dim - 1)) < .75 * g.side[size_t(cell)])
                {
                    ++splitCoarse;
                    CHECK(distance == doctest::Approx((dim == 3 ? 1. : .5) * g.side[size_t(cell)]));
                }
            }
        CHECK(DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Sum>(splitCoarse, MPI_COMM_WORLD) > 0);
        // A local material face can have only a ghost active parent when this
        // rank owns its solid neighbor. Its geometric provider is still valid.
        // Reconstruct that remaining patch directly from integer keys.
        {
            const auto geometry = fixture.space.Mesh().AcquireRead();
            const auto raw = geometry.View();
            Point origin = Point::Zero();
            for (int axis = 0; axis < dim; ++axis)
                origin[axis] = raw.root.origin[axis];
            for (I face = 0; face < raw.localFaces; ++face)
            {
                if (expected[size_t(face)] != Sentinel)
                    continue;
                const auto parents = raw.FaceCells(face);
                I active = DNDS::UnInitIndex, other = DNDS::UnInitIndex;
                for (int p = 0; p < 2; ++p)
                    if (parents[p] != DNDS::UnInitIndex && fixture.geometry.leafActive[size_t(parents[p])])
                    {
                        if (active == DNDS::UnInitIndex)
                            active = fixture.geometry.leafToCell[size_t(parents[p])];
                        else
                            other = fixture.geometry.leafToCell[size_t(parents[p])];
                    }
                if (active == DNDS::UnInitIndex)
                    continue;
                const auto key = raw.IntegrationFaceKey(face);
                const double span = std::ldexp(1., -int(key.level));
                Point local = Point::Zero();
                for (int axis = 0; axis < dim; ++axis)
                    local[axis] = std::ldexp(double(key.anchor[axis]), -int(raw.height)) + (axis == key.axis ? 0 : .5 * span);
                const Point center = origin + raw.root.side * g.axes * local;
                const Point normal = g.axes.col(key.axis);
                const bool boundary = other == DNDS::UnInitIndex;
                const Point delta = boundary ? Point(2 * (center - g.centers[size_t(active)]))
                                             : Point(g.centers[size_t(other)] - g.centers[size_t(active)]);
                const double volume = std::pow(g.side[size_t(active)], dim);
                const double scale = 2 * std::min(volume, boundary ? volume : std::pow(g.side[size_t(other)], dim)) /
                                     std::pow(raw.root.side * span, dim - 1);
                expected[size_t(face)] = std::clamp(std::abs(delta.dot(normal)), .25 * scale, 2 * scale) * (boundary ? .5 : 1);
            }
        }
        auto output = Filled(metrics.NumFaceProc() * RuleCount(6, dim - 1), 1);
        auto read = resident.AcquireRead(Context());
        {
            auto write = output.Write(Context());
            read.VisitTyped([&](const auto &view)
                            {
                using View = std::decay_t<decltype(view)>;
                if constexpr (!std::is_same_v<View,F::FiniteVolumeHostView>)
                {
#ifdef __CUDACC__
                    if (metrics.NumFaceProc()) PenaltyKernel<<<8,64,0,R::CUDAStream(Context())>>>(view,write.View(),metrics.NumFaceProc());
                    REQUIRE(cudaGetLastError() == cudaSuccess);
#else
                    for (I face = 0; face < metrics.NumFaceProc(); ++face) PenaltyRow(view,write.View(),face);
#endif
                } });
            const auto done = R::Completion::Record(Context());
            read.Complete(done);
            write.Complete(done);
            read.Wait();
        }
        const auto host = output.To(R::Device::Host(), Context());
        const auto values = host.Read();
        for (I face = 0; face < metrics.NumFaceProc(); ++face)
            for (I q = face * RuleCount(6, dim - 1); q < (face + 1) * RuleCount(6, dim - 1); ++q)
                CHECK(values.View()(q, 0) == doctest::Approx(expected[size_t(face)]).epsilon(4e-12).scale(1));
    }
    template <int dim>
    void CheckStorage()
    {
        std::array<uint64_t, 2> bytes{};
        for (unsigned level : {2u, 3u})
        {
            const auto space = T::Space<dim>(T::D::SfcOrdering::Hilbert, false, true, level);
            const auto metrics = F::FiniteVolumePlan::ConstructMetrics(G::MeshFacade(space))
                                     .WithCellQuadratures({{1, true, true, true}, {3, true, true, true}, {6, true, true, true}});
            for (int order : {1, 3, 6})
                bytes[level - 2] += metrics.VolumeQuadrature(order).PayloadBytes();
        }
        CHECK(bytes[0] == bytes[1]);
        CHECK(bytes[0] == uint64_t(4 * sizeof(double) * (RuleCount(1, dim) + RuleCount(3, dim) + RuleCount(6, dim))));
    }
    inline void CheckStored()
    {
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        std::string path = __FILE__;
        for (int i = 0; i < 4; ++i)
            path = path.substr(0, path.find_last_of('/'));
        G::PartitionOptions partition;
        partition.metisSeed = 42;
        G::AutoAppendName2ID names;
        const auto mesh = G::ReadNativeMeshFromCGNS(mpi, 2, path + "/data/mesh/Uniform_3x3_wall.cgns", partition,
                                                    [&](const std::string &name)
                                                    { return names(name); });
        mesh->PrepareNativeTopology();
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = 6;
        options.facePenaltyDistances = true;
        options.cellQuadratures = {{6, true, true, true}};
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(mesh, options);
        const auto &rule = metrics.VolumeQuadrature(6);
        REQUIRE_FALSE(rule.IsArithmetic());
        const auto offsetRead = rule.Offsets().Read();
        const auto pointRead = rule.Points().Read(), weightRead = rule.Weights().Read();
        const I total = offsetRead.View()(metrics.NumCellProc(), 0);
        const auto resident = metrics.Placed(TestDevice(), Context());
        auto volume = resident.AcquireVolumeQuadratureRead(6, Context());
        const auto sampled = Volume(volume, total);
        {
            const auto values = sampled.Read();
            for (I q = 0; q < total; ++q)
            {
                for (int axis = 0; axis < 3; ++axis)
                    CHECK(values.View()(q, axis) == pointRead.View()(q, axis));
                CHECK(values.View()(q, 3) == weightRead.View()(q, 0));
                CHECK(values.View()(q, 4) == 1);
            }
        }
        {
            const auto penalties = metrics.FacePenaltyDistances().Read();
            const auto read = metrics.AcquireRead();
            for (I face = 0; face < metrics.NumFaceProc(); ++face)
                for (I q = read.HostView().FaceQuadratureBegin(face); q < read.HostView().FaceQuadratureEnd(face); ++q)
                    CHECK(read.HostView().GetFacePenaltyDistance(face, q) == penalties.View()(q, 0));
        }
        R::Array<double> coefficients(R::RowLayout::Dense(metrics.NumCellProc(), 3));
        {
            auto write = coefficients.Write();
            for (I cell = 0; cell < metrics.NumCellProc(); ++cell)
            {
                const auto bary = metrics.GetCellBary(cell);
                write.View()(cell, 0) = 1 + 2 * bary[0] - .5 * bary[1];
                write.View()(cell, 1) = 2 * metrics.GetCellScale(cell);
                write.View()(cell, 2) = -.5 * metrics.GetCellScale(cell);
            }
        }
        const auto placedCoefficients = coefficients.To(TestDevice(), Context());
        for (bool cached : {false, true})
        {
            auto settings = Q::Settings(1, 6);
            settings.cacheDiffBase = cached;
            settings.cacheDiffBaseOrder = 1;
            const F::ReconstructionCapabilities capabilities{false, false, false, false, false};
            const auto reconstruction = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, capabilities);
            const F::CellPolynomialSampling sampling(metrics, reconstruction, 6, 1);
            CHECK(sampling.CachedDerivativeNumber() == (cached ? 3 : 0));
            if (TestDevice() != R::Device::Host())
                CHECK_THROWS(reconstruction.Place(TestDevice(), Context(), {}, &resident));
            F::ReconstructionResidencyOptions residency;
            residency.sweeps = false;
            residency.basis = true;
            residency.arbitraryPointSampling = true;
            // A complete volume cache reads VR only as logical metadata.
            const auto placedVR = TestDevice() == R::Device::Host() || cached ? reconstruction
                                                                              : reconstruction.Place(TestDevice(), Context(), residency, &resident);
            auto read = [&]
            {
                const auto temporary = sampling.Placed(resident, placedVR, Context());
                return temporary.AcquireRead(Context());
            }();
            const I parents = cached ? metrics.NumCell() : metrics.NumCellProc();
            read.VisitTyped([&](const auto &view)
                            { CHECK(view.quadrature.ParentCount() == parents); });
            const I rows = offsetRead.View()(parents, 0);
            const auto result = Sample(read, placedCoefficients, 2, 3, 1, rows);
            const auto value = result.Read();
            for (I q = 0; q < rows; ++q)
            {
                const double x = pointRead.View()(q, 0), y = pointRead.View()(q, 1);
                CHECK(value.View()(q, 0) == doctest::Approx(1 + 2 * x - .5 * y).epsilon(3e-11).scale(1));
                CHECK(value.View()(q, 1) == doctest::Approx(2).epsilon(3e-11));
                CHECK(value.View()(q, 2) == doctest::Approx(-.5).epsilon(3e-11));
            }
            if (cached && TestDevice() != R::Device::Host())
            {
                const auto residentVR = reconstruction.Place(TestDevice(), Context(), residency, &resident);
                auto fullyPlaced = sampling.Placed(resident, residentVR, Context()).AcquireRead(Context());
                const auto repeated = Sample(fullyPlaced, placedCoefficients, 2, 3, 1, rows);
                const auto repeatedRead = repeated.Read();
                for (I q = 0; q < rows; ++q)
                    for (int column = 0; column < 3; ++column)
                        CHECK(repeatedRead.View()(q, column) == value.View()(q, column));
            }
        }
    }
}

TEST_CASE("Cartesian optional volume quadrature retains arithmetic geometry and merged request ranges")
{
    namespace V = CartesianVolumeTest;
    for (auto ordering : {V::T::D::SfcOrdering::Morton, V::T::D::SfcOrdering::Hilbert})
        for (bool adaptive : {false, true})
        {
            V::CheckVolume<2>(ordering, adaptive);
            V::CheckVolume<3>(ordering, adaptive);
        }
    V::CheckVolume<2>(V::T::D::SfcOrdering::Morton, false, 0);
    V::CheckVolume<3>(V::T::D::SfcOrdering::Hilbert, false, 0);
}
TEST_CASE("Cartesian cell volume sampling reproduces physical polynomial derivatives without stored points")
{
    namespace V = CartesianVolumeTest;
    for (int degree : {1, 2, 3})
    {
        V::CheckSampling<2>(V::T::D::SfcOrdering::Hilbert, V::S::SolidCase::Low, degree);
        V::CheckSampling<3>(V::T::D::SfcOrdering::Morton, V::S::SolidCase::High, degree);
    }
    V::CheckSampling<2>(V::T::D::SfcOrdering::Morton, V::S::SolidCase::All, 3);
}
TEST_CASE("Cartesian physical solid penalty distances preserve the split patch volume-area clamp")
{
    CartesianVolumeTest::CheckPenalty<2>();
    CartesianVolumeTest::CheckPenalty<3>();
}
TEST_CASE("Shared volume rules have cell-count independent numerical payload")
{
    CartesianVolumeTest::CheckStorage<2>();
    CartesianVolumeTest::CheckStorage<3>();
}
TEST_CASE("Typed stored volume and polynomial sampling preserve legacy arrays and cached owned ranges")
{
    CartesianVolumeTest::CheckStored();
}
