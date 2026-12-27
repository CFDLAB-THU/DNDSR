#include "doctest.h"
#include "CartesianPolynomialFixture.hpp"
#include "Geom/Cartesian/CartesianSolid.hpp"
#include "Geom/Cartesian/CartesianCellNumbering.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include "CFV/Detail/ReconstructionDeviceKernels.hpp"
#include <map>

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
    using Matrix = Eigen::MatrixXd;
    using Kernel = F::ReconstructionDeviceKernel;
    double Scale(int component) { return 1 + .17 * component; }
    Matrix Expand(const Matrix &original, int modes, int components)
    {
        Matrix result(original.rows(), modes * components);
        for (int c = 0; c < components; ++c)
            result.middleCols(c * modes, modes) = Scale(c) * original.middleCols((c % P::Components) * modes, modes);
        return result;
    }
    Matrix Read(const R::Array<double> &array)
    {
        const auto host = array.To(R::Device::Host());
        const auto read = host.Read();
        Matrix result(host.RowCount(), host.Layout().Width());
        for (I row = 0; row < result.rows(); ++row)
            for (I column = 0; column < result.cols(); ++column)
                result(row, column) = read.View()(row, column);
        return result;
    }
    void Write(R::Array<double> &array, const Matrix &values, R::ExecutionContext context)
    {
        R::Array<double> host(array.Layout());
        REQUIRE(host.RowCount() == values.rows());
        REQUIRE(I(host.Layout().Width()) == values.cols());
        {
            auto write = host.Write();
            for (I row = 0; row < values.rows(); ++row)
                for (I col = 0; col < values.cols(); ++col)
                    write.View()(row, col) = values(row, col);
        }
        array.CopyFrom(host, context).Wait();
    }
    void Compare(const R::Array<double> &array, const Matrix &expected, double tolerance)
    {
        const Matrix actual = Read(array);
        REQUIRE(actual.rows() == expected.rows());
        REQUIRE(actual.cols() == expected.cols());
        for (I row = 0; row < actual.rows(); ++row)
            for (I col = 0; col < actual.cols(); ++col)
                CHECK(actual(row, col) == doctest::Approx(expected(row, col)).epsilon(tolerance).scale(1));
    }
    std::vector<Kernel> Selectors()
    {
        return {Kernel::FP64, Kernel::FP64V2, Kernel::FP64V2SIMT, Kernel::FP64V2MMA,
                Kernel::FP64Pipelined, Kernel::FP64MatrixShared, Kernel::FP64TensorCoreAsync,
                Kernel::FP32, Kernel::FP32FullAccumulation, Kernel::FP32Pipelined,
                Kernel::TF32TensorCore, Kernel::TF32Pipelined,
                Kernel::FP32FloatFloatAccumulation, Kernel::FloatFloatPipelined};
    }
    bool Limited(Kernel kernel)
    {
        return kernel == Kernel::FP64 || F::IsV2Sweep(kernel) || kernel == Kernel::FP64Pipelined;
    }

    template <int dim>
    Matrix RawExpected(const P::T::C::CartesianCellSpace<dim> &space, const F::ReconstructionSettings &settings,
                       const P::Polynomial &polynomial, const F::FVField &means, const F::FVField &input, bool packed)
    {
        const auto operators = P::Operators(space, settings);
        const auto right = P::Linear(space, settings, polynomial, means, input).rhs;
        const Matrix owned = Read(input.Owned()), ghost = Read(input.Ghost());
        const auto read = space.Mesh().AcquireRead();
        const auto mesh = read.HostView();
        const int modes = polynomial.Modes();
        Matrix result = owned;
        for (I cell = 0; cell < owned.rows(); ++cell)
        {
            Matrix inverse = operators[size_t(cell)].inverse;
            if (settings.storage.inverseTriangle)
                for (int col = 0; col < modes; ++col)
                    for (int row = 0; row < col; ++row)
                        inverse(row, col) = inverse(col, row);
            if (packed && settings.storage.PackedInverse())
                inverse = inverse.cast<float>().cast<double>().eval();
            for (int c = 0; c < P::Components; ++c)
            {
                Eigen::VectorXd rhs = right.row(cell).segment(c * modes, modes).transpose();
                for (const auto &face : operators[size_t(cell)].faces)
                {
                    const auto other = mesh.OtherCell(cell, face.face);
                    if (other == DNDS::UnInitIndex)
                        continue;
                    Matrix coupling = face.coupling;
                    if (packed && settings.storage.PackedRawB())
                        coupling = coupling.cast<float>().cast<double>().eval();
                    const auto &values = other < mesh.ownedCells ? owned : ghost;
                    const I row = other < mesh.ownedCells ? other : other - mesh.ownedCells;
                    rhs.noalias() += coupling * values.row(row).segment(c * modes, modes).transpose();
                }
                result.row(cell).segment(c * modes, modes) =
                    (1 - settings.jacobiRelax) * owned.row(cell).segment(c * modes, modes) + settings.jacobiRelax * (inverse * rhs).transpose();
            }
        }
        return result;
    }

    template <int dim>
    void SweepCase(int degree, int components, int storage, bool quantized = false, bool emptyRanks = false)
    {
        INFO("dimension=", dim, ", degree=", degree, ", components=", components, ", storage=", storage, ", quantized=", quantized);
        const auto device = CartesianLimitedSweepTest::TestDevice();
        if (quantized && device == R::Device::Host())
            return;
        const auto context = device == R::Device::Host() ? R::ExecutionContext::Host() : R::ExecutionContext::CUDA(device.ordinal);
        const auto space = P::T::Space<dim>(storage % 2 ? P::T::D::SfcOrdering::Hilbert : P::T::D::SfcOrdering::Morton,
                                            !emptyRanks, true, 0);
        auto settings = P::Settings(degree);
        settings.SORInstead = false;
        settings.cudaSweep.threads = storage % 2 ? 64 : 128;
        settings.cudaSweep.gridBlocks = 2;
        settings.storage.representation = storage ? "raw" : "precomputed";
        settings.storage.inverseTriangle = storage == 4;
        settings.storage.rawBPrecision = storage == 2 || storage == 4 ? "fp32" : "fp64";
        settings.storage.inversePrecision = storage == 3 || storage == 4 ? "fp32" : "fp64";
        settings.storage.aosRowPadding = storage >= 3 ? 16 : 1;
        settings.storage.allocationAlignmentBytes = storage >= 3 ? 256 : 0;
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = settings.intOrder;
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(space), options);
        const auto host = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, P::V::Capabilities());
        const auto polynomial = P::MakePolynomial(space, degree);
        const int modes = polynomial.Modes();
        auto mean3 = metrics.BuildField(P::Components), input3 = host.BuildCoefficients(P::Components);
        auto boundary3 = host.BuildBoundaryValues(P::Components);
        P::Fill(space, host, polynomial, mean3, input3, boundary3, true);
        const Matrix expected3 = storage ? RawExpected(space, settings, polynomial, mean3, input3, device != R::Device::Host())
                                         : P::Sweep(space, settings, polynomial, mean3, input3);
        const Matrix expected = Expand(expected3, modes, components);
        F::ReconstructionResidencyOptions residency;
        residency.retainHostPayloads = false;
        residency.matrixPrecision = quantized ? F::ReconstructionMatrixPrecision::FP32 : F::ReconstructionMatrixPrecision::FP64;
        const auto plan = [&]
        {
            if (device == R::Device::Host())
                return host;
            const auto originalMetrics = metrics.Placed(device, context);
            const auto original = host.Place(device, context, residency, &originalMetrics);
            const auto replacementMetrics = metrics.Placed(device, context);
            // All original device-owner variables die here. The returned
            // descriptor must point into its retained replacement publication.
            return original.Place(device, context, residency, &replacementMetrics);
        }();
        F::FVField mean(plan.Space(), components, 0, device);
        auto input = plan.BuildCoefficients(components);
        auto work = plan.BuildWorkspace(components);
        auto target = plan.BuildCoefficients(components);
        auto boundaryHost = host.BuildBoundaryValues(components);
        Write(boundaryHost.values, Expand(Read(boundary3.values), 1, components), R::ExecutionContext::Host());
        const auto boundary = device == R::Device::Host() ? boundaryHost : plan.PlaceBoundaryValues(boundaryHost);
        Write(mean.Owned(), Expand(Read(mean3.Owned()), 1, components), context);
        Write(mean.Ghost(), Expand(Read(mean3.Ghost()), 1, components), context);
        const Matrix old = Expand(Read(input3.Owned()), modes, components);
        Write(input.Owned(), old, context);
        Write(input.Ghost(), Expand(Read(input3.Ghost()), modes, components), context);
        const Matrix goal = -.4 * old + Matrix::Constant(old.rows(), old.cols(), .13);
        Write(target.Owned(), goal, context);
        R::Array<double> alpha(R::RowLayout::Dense(metrics.NumCell(), 1), device);
        Matrix penalties(metrics.NumCell(), 1);
        for (I row = 0; row < penalties.rows(); ++row)
            penalties(row, 0) = std::array<double, 3>{0., .37, 1.}[size_t(row) % 3];
        Write(alpha, penalties, context);
        std::vector<Kernel> executed;
        for (const auto kernel : Selectors())
        {
            if (!plan.SupportsKernel(kernel))
                continue;
            INFO("kernel=", int(kernel));
            R::EagerEngine engine;
            const auto lane = device == R::Device::Host() ? engine.CreateCPUStream() : engine.CreateStream(std::make_shared<R::CUDALauncher>(device.ordinal));
            if ((kernel == Kernel::FP64V2SIMT || kernel == Kernel::FP64V2MMA) && (components < 4 || components > 7))
            {
                CHECK_THROWS(plan.SubmitReconstructionIterTo(engine, lane, mean, input, work, boundary, F::ReconstructionRegion::All, kernel));
                continue;
            }
            const bool tf32 = kernel == Kernel::TF32TensorCore || kernel == Kernel::TF32Pipelined;
            const double tolerance = tf32 ? 4e-3 : quantized  ? 4e-5
                                               : storage >= 2 ? 3e-6
                                                              : 2e-9;
            plan.SubmitReconstructionIterTo(engine, lane, mean, input, work, boundary, F::ReconstructionRegion::All, kernel);
            engine.Synchronize();
            plan.CheckStatus(work);
            Compare(work.temporary.Owned(), expected, tolerance);
            executed.push_back(kernel);
            plan.SubmitReconstructionIterTo(engine, lane, mean, input, work, boundary, F::ReconstructionRegion::Core, kernel);
            plan.SubmitReconstructionIterTo(engine, lane, mean, input, work, boundary, F::ReconstructionRegion::HaloDependent, kernel);
            engine.Synchronize();
            plan.CheckStatus(work);
            Compare(work.temporary.Owned(), expected, tolerance);
            if (Limited(kernel) && (!F::IsV2Sweep(kernel) || modes >= 5))
            {
                Matrix limited = expected;
                for (I row = 0; row < limited.rows(); ++row)
                    limited.row(row) = (1 - penalties(row, 0)) * (expected.row(row) - (1 - settings.jacobiRelax) * old.row(row)) +
                                       settings.jacobiRelax * penalties(row, 0) * goal.row(row) + (1 - settings.jacobiRelax) * old.row(row);
                plan.SubmitReconstructionIterLimitedTo(engine, lane, mean, input, work, boundary, target, alpha, F::ReconstructionRegion::All, kernel);
                engine.Synchronize();
                plan.CheckStatus(work);
                Compare(work.temporary.Owned(), limited, tolerance);
            }
        }
        REQUIRE_FALSE(executed.empty());
#if defined(DNDS_USE_CUDA) && defined(DNDS_CFV_CUDA_ENABLE_V1_KERNELS)
        // This exact M=19/C=5 precomputed recipe is the admitted V1 comparison
        // profile. A successful generic selector must not hide missing V1
        // dispatches in the provider-enabled validation build.
        if (device != R::Device::Host() && modes == 19 && components == 5 && storage == 0)
        {
            const bool asynchronous = F::Detail::TF32TensorCoreAvailable(device);
            std::vector<Kernel> required = quantized ? std::vector<Kernel>{Kernel::FP32, Kernel::FP32FullAccumulation} : std::vector<Kernel>{Kernel::FP64MatrixShared};
            if (asynchronous)
            {
                if (quantized)
                    required.insert(required.end(), {Kernel::FP32Pipelined, Kernel::TF32TensorCore, Kernel::TF32Pipelined});
                else
                {
                    required.push_back(Kernel::FP64Pipelined);
                    if (F::Detail::FP64TensorCoreAvailable(device))
                        required.push_back(Kernel::FP64TensorCoreAsync);
                }
            }
#    ifdef DNDS_USE_CCCL_COMPUTE
            if (quantized)
                required.push_back(Kernel::FP32FloatFloatAccumulation);
            else if (asynchronous)
                required.push_back(Kernel::FloatFloatPipelined);
#    endif
            for (const auto kernel : required)
            {
                INFO("required executed V1 selector=", int(kernel));
                CHECK(plan.SupportsKernel(kernel));
                CHECK(std::find(executed.begin(), executed.end(), kernel) != executed.end());
            }
        }
#endif
    }

    std::map<std::string, uint64_t> SweepBytes(const F::VariationalReconstructionPlan &plan)
    {
        std::map<std::string, uint64_t> result;
        for (const auto &table : plan.StorageReport().tables)
            if (table.name.find("Cartesian/sweep") == 0 || table.name.find("Cartesian/launch") == 0)
                result[table.name] = table.allocationBytes;
        REQUIRE_FALSE(result.empty());
        return result;
    }
    void BoundedStorage()
    {
        const auto device = CartesianLimitedSweepTest::TestDevice();
        const auto context = device == R::Device::Host() ? R::ExecutionContext::Host() : R::ExecutionContext::CUDA(device.ordinal);
        std::map<std::string, uint64_t> previous;
        for (unsigned level : {2u, 3u})
        {
            const auto space = P::T::Space<2>(P::T::D::SfcOrdering::Morton, false, false, level, MPI_COMM_SELF);
            auto settings = P::Settings(3);
            settings.storage.representation = "raw";
            settings.storage.aosRowPadding = 16;
            settings.storage.allocationAlignmentBytes = 256;
            F::FiniteVolumeMetricOptions options;
            options.integrationOrder = settings.intOrder;
            const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(space), options);
            const auto host = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, P::V::Capabilities());
            const auto placedMetrics = device == R::Device::Host() ? metrics : metrics.Placed(device, context);
            const auto plan = device == R::Device::Host() ? host : host.Place(device, context, {}, &placedMetrics);
            const auto current = SweepBytes(plan);
            // Both grids represent exactly the same Cartesian boundary/interior
            // classes at one level, although the latter has four times cells.
            if (!previous.empty())
                CHECK(current == previous);
            previous = current;
        }
    }
    void ExcludedInputs(bool unionSpace)
    {
        const auto device = CartesianLimitedSweepTest::TestDevice();
        const auto context = device == R::Device::Host() ? R::ExecutionContext::Host() : R::ExecutionContext::CUDA(device.ordinal);
        const auto space = P::T::Space<2>(P::T::D::SfcOrdering::Morton, false, false, 2);
        P::G::AnalyticFrame frame;
        frame.origin = P::G::tPoint(-5, 0, 0);
        const auto body = P::T::C::SolidBodyCertificate::Analytic(71, 23,
                                                                  P::G::AnalyticRegion::Box(2, P::G::tPoint(5, 10, 0), frame));
        const auto mask = P::T::C::CartesianSolidMask<2>::Prepare(space, {body});
        auto settings = P::Settings(2);
        settings.SORInstead = false;
        settings.storage.representation = "raw";
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = settings.intOrder;
        if (unionSpace)
            options.cartesianNumbering = std::make_shared<P::T::C::CartesianCellNumbering>(
                P::T::C::CartesianCellNumbering::Build(space.Cells(), std::vector<uint8_t>(size_t(space.Cells().NumOwned()), 1)));
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(space, mask, options);
        const auto host = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, P::V::Capabilities());
        const auto placedMetrics = device == R::Device::Host() ? metrics : metrics.Placed(device, context);
        const auto plan = device == R::Device::Host() ? host : host.Place(device, context, {}, &placedMetrics);
        constexpr int components = 4, modes = 5;
        constexpr double sentinel = -671.25;
        const double poison = std::numeric_limits<double>::quiet_NaN();
        auto mean = placedMetrics.BuildField(components), input = plan.BuildCoefficients(components), target = plan.BuildCoefficients(components);
        auto workspace = plan.BuildWorkspace(components);
        auto boundaryHost = host.BuildBoundaryValues(components);
        Write(boundaryHost.values, Matrix::Constant(boundaryHost.values.RowCount(), components, poison), R::ExecutionContext::Host());
        const auto boundary = device == R::Device::Host() ? boundaryHost : plan.PlaceBoundaryValues(boundaryHost);
        Write(mean.Owned(), Matrix::Constant(metrics.NumCell(), components, poison), context);
        Write(mean.Ghost(), Matrix::Constant(mean.Ghost().RowCount(), components, poison), context);
        Matrix old = Matrix::Constant(metrics.NumCell(), components * modes, .43);
        Matrix goal = Matrix::Constant(metrics.NumCell(), components * modes, .17);
        Matrix expected = Matrix::Constant(metrics.NumCell(), components * modes, sentinel);
        Matrix penalty = Matrix::Constant(metrics.NumCell(), 1, 1);
        I active = 0, inactive = 0;
        {
            const auto read = space.Mesh().AcquireRead();
            const auto mesh = read.HostView();
            for (I leaf = 0; leaf < mesh.ownedCells; ++leaf)
            {
                const auto center = mesh.CellCenter(leaf);
                inactive += center[0] + .5 * mesh.CellSide(leaf) <= 0;
            }
            for (I cell = 0; cell < metrics.NumCell(); ++cell)
            {
                const auto leaf = metrics.CartesianNumbering().CellToLeaf(cell);
                const auto center = mesh.CellCenter(leaf);
                const bool hole = center[0] + .5 * mesh.CellSide(leaf) <= 0;
                if (hole)
                {
                    old.row(cell).setConstant(poison);
                    goal.row(cell).setConstant(poison);
                    penalty(cell, 0) = poison;
                }
                else
                {
                    ++active;
                    expected.row(cell).setConstant((1 - settings.jacobiRelax) * .43 + settings.jacobiRelax * .17);
                }
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, &active, 1, DNDS::DNDS_MPI_INDEX, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &inactive, 1, DNDS::DNDS_MPI_INDEX, MPI_SUM, MPI_COMM_WORLD);
        REQUIRE(active > 0);
        REQUIRE(inactive > 0);
        Write(input.Owned(), old, context);
        Write(input.Ghost(), Matrix::Constant(input.Ghost().RowCount(), components * modes, poison), context);
        Write(target.Owned(), goal, context);
        R::Array<double> alpha(R::RowLayout::Dense(metrics.NumCell(), 1), device);
        Write(alpha, penalty, context);
        for (const auto kernel : {Kernel::FP64, Kernel::FP64V2, Kernel::FP64V2SIMT, Kernel::FP64V2MMA, Kernel::FP64Pipelined})
        {
            if (!plan.SupportsKernel(kernel))
                continue;
            INFO("excluded-input kernel=", int(kernel));
            Write(workspace.temporary.Owned(), Matrix::Constant(metrics.NumCell(), components * modes, sentinel), context);
            R::EagerEngine engine;
            const auto lane = device == R::Device::Host() ? engine.CreateCPUStream() : engine.CreateStream(std::make_shared<R::CUDALauncher>(device.ordinal));
            plan.SubmitReconstructionIterLimitedTo(engine, lane, mean, input, workspace, boundary, target, alpha, F::ReconstructionRegion::All, kernel);
            engine.Synchronize();
            plan.CheckStatus(workspace);
            Compare(workspace.temporary.Owned(), expected, 2e-13);
            const auto actual = Read(workspace.temporary.Owned());
            for (I cell = 0; cell < expected.rows(); ++cell)
                if (std::isnan(old(cell, 0)))
                    for (I j = 0; j < actual.cols(); ++j)
                        CHECK(actual(cell, j) == sentinel);
        }
    }
}

TEST_CASE("Cartesian sweep storage and actual CUDA selectors preserve independent physical operators")
{
    SweepCase<2>(1, 4, 0);
    SweepCase<2>(2, 6, 1);
    SweepCase<2>(2, 4, 2);
    SweepCase<2>(2, 5, 3);
    SweepCase<2>(3, 4, 4);
    SweepCase<3>(3, 5, 0);
#if defined(DNDS_USE_CUDA) && defined(DNDS_CFV_CUDA_ENABLE_V1_KERNELS)
    // Quantized maps belong to the optional comparison profiles, which have
    // no admitted selector in the normal V1-disabled build.
    SweepCase<3>(3, 5, 0, true);
#endif
    SweepCase<3>(2, 8, 1);
    SweepCase<2>(1, 4, 0, false, true);
}
TEST_CASE("Cartesian shared sweep storage is bounded by represented classes rather than cell count")
{
    BoundedStorage();
}
TEST_CASE("Cartesian cooperative limited sweeps exclude physical inputs at alpha one and preserve holes")
{
    ExcludedInputs(false);
    ExcludedInputs(true);
}
