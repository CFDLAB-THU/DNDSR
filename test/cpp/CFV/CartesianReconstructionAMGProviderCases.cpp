#include "CartesianReconstructionAMGFixture.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include <optional>

namespace
{
    namespace T = CartesianReconstructionAMGTest;
    namespace F = T::F;
    namespace R = T::R;
    using T::I;
    using T::Matrix;

    void CheckProviderMatrix(const F::ReconstructionAMGPlan &amg, const T::Problem &problem)
    {
        F::ReconstructionAMGOperator op{amg.RowOffsets(), amg.Columns(),
                                        amg.MatrixValues().To(R::Device::Host()), int(problem.plan.NRecDOF())};
        T::CheckOperator(op, problem);
    }

    void Provider(T::Problem &problem, bool requireDecrease)
    {
        REQUIRE(DNDS::Algebra::AmgXPreconditioner::Available());
        REQUIRE(DNDS::MPIInfo(MPI_COMM_WORLD).size == 1);
        const auto device = T::S::TestDevice();
        REQUIRE(device.space == R::MemorySpace::CUDA);
        const I modes = problem.plan.NRecDOF(), width = modes * T::Components;
        const auto held = T::HeldRows(problem);
        const auto initialDefect = T::Defect(problem, problem.coefficients);
        const double initial = T::Norm(problem, initialDefect);
        std::optional<Matrix> uploaded;
        for (const auto storage : {F::ReconstructionAMGStorage::PublicUpload, F::ReconstructionAMGStorage::NativeStorage})
        {
            const bool native = storage == F::ReconstructionAMGStorage::NativeStorage;
            INFO("native storage=", native, ", modes=", modes, ", rows=", problem.metrics.NumCell());
            R::EagerEngine engine;
            const auto stream = engine.CreateStream(std::make_shared<R::CUDALauncher>(device.ordinal));
            const auto resident = problem.metrics.Placed(device, stream.Context());
            F::ReconstructionResidencyOptions residency;
            residency.sweeps = false;
            residency.retainHostPayloads = false;
            const auto bank = problem.plan.Place(device, stream.Context(), residency, &resident);
            CHECK_FALSE(bank.Capabilities().sweeps);
            DNDS::Algebra::AmgXSettings controls;
            controls.cycles = 2;
            auto amg = F::ReconstructionAMGPlan::Prepare(problem.plan, stream.Context(), storage, controls, &resident, &bank);
            CheckProviderMatrix(amg, problem);
            auto mean = resident.BuildField(T::Components), input = bank.BuildCoefficients(T::Components);
            auto output = bank.BuildCoefficients(T::Components);
            mean.Owned().CopyFrom(problem.mean.Owned(), stream.Context()).Wait();
            input.Owned().CopyFrom(problem.input.Owned(), stream.Context()).Wait();
            T::S::Upload(output.Owned(), held);
            auto work = amg.BuildWorkspace(T::Components);
            T::S::Upload(work.defect, Matrix::Constant(problem.metrics.NumCell(), width, std::numeric_limits<double>::quiet_NaN()));
            const auto boundary = amg.PlaceBoundaryValues(problem.boundary);
            amg.SubmitDefectCorrection(engine, stream, mean, input, boundary, output, work);
            engine.Synchronize();
            T::CheckValues(work.defect, initialDefect, 5e-8);
            T::CheckHeld(problem.geometry, output.Owned(), held);
            const Matrix observed = T::Values(output.Owned());
            for (I row = 0; row < observed.rows(); ++row)
                if (problem.geometry.active[size_t(row)])
                    CHECK(observed.row(row).allFinite());
            const double final = T::Norm(problem, T::Defect(problem, observed));
            CHECK(std::isfinite(final));
            if (requireDecrease)
            {
                REQUIRE(initial > 1e-8);
                CHECK(final < initial);
            }
            if (!native)
                uploaded = observed;
            else
                for (I row = 0; row < observed.rows(); ++row)
                    if (problem.geometry.active[size_t(row)])
                        CHECK((observed.row(row) - uploaded->row(row)).norm() <= 2e-8 * std::max(1., uploaded->row(row).norm()));

            const auto packed = T::Values(work.packedCorrection);
            for (I cell = 0; cell < problem.metrics.NumCell(); ++cell)
                if (!problem.geometry.active[size_t(cell)])
                    for (I mode = 0; mode < modes; ++mode)
                        CHECK(packed(cell * modes + mode, 0) == 0);
            const auto memory = amg.MemorySnapshot();
            REQUIRE_FALSE(memory.levels.empty());
            CHECK(memory.nativeStorage == native);
            CHECK(memory.copies.applications == uint64_t(T::Components));
            if (native)
            {
                CHECK(memory.copies.matrixDeviceToDevice == 0);
                CHECK(memory.levels.front().numericBorrowed == uint64_t(amg.MatrixValues().RowCount()) * sizeof(double));
                CHECK(memory.levels.front().numericOwned == 0);
            }
            else
            {
                CHECK(memory.copies.matrixDeviceToDevice > 0);
                CHECK(memory.levels.front().numericBorrowed == 0);
                CHECK(memory.levels.front().numericOwned > 0);
            }
            // Retired stream first, retained immutable AMG publication second:
            // no pin may fence a destroyed stream during later destruction.
            engine.Close();
        }
    }

    template <int dim>
    void Wrapped()
    {
        for (int degree = 1; degree <= 3; ++degree)
        {
            auto self = T::Periodic<dim>(degree, 0, false, true, degree == 3, T::P::D::SfcOrdering::Morton);
            Provider(self, true);
            auto repeated = T::Periodic<dim>(degree, 1, false, true, false, T::P::D::SfcOrdering::Hilbert);
            Provider(repeated, false);
        }
        auto adaptive = T::Periodic<dim>(2, 1, true, false, false, T::P::D::SfcOrdering::Morton);
        Provider(adaptive, false);
    }
}

TEST_CASE("Cartesian real AMG providers preserve self and repeated-neighbor projected operators in 2D and 3D")
{
    Wrapped<2>();
    Wrapped<3>();
}

TEST_CASE("Cartesian real AMG providers skip poisoned solid physics and preserve held inactive output bytes")
{
    auto planar = T::Solid<2>(3, T::W::Profile::Power, true, false, T::S::SolidCase::Low, T::P::D::SfcOrdering::Morton);
    REQUIRE(planar.geometry.parentOneWalls > 0);
    REQUIRE(planar.geometry.splitWalls > 0);
    Provider(planar, false);
    auto volume = T::Solid<3>(3, T::W::Profile::Manual, true, true, T::S::SolidCase::Low, T::P::D::SfcOrdering::Hilbert);
    Provider(volume, false);
    auto allHole = T::Solid<3>(1, T::W::Profile::Manual, false, false, T::S::SolidCase::All, T::P::D::SfcOrdering::Morton);
    REQUIRE(std::count(allHole.geometry.active.begin(), allHole.geometry.active.end(), uint8_t(1)) == 0);
    Provider(allHole, false);
    auto constrained = T::Solid<2>(1, T::W::Profile::Manual, false, false, T::S::SolidCase::Low, T::P::D::SfcOrdering::Morton, false);
    Provider(constrained, true);
}

TEST_CASE("Cartesian AMG validates publication identity before writes and retains shared resident owners")
{
    const auto device = T::S::TestDevice();
    R::EagerEngine engine;
    const auto stream = engine.CreateStream(std::make_shared<R::CUDALauncher>(device.ordinal));
    auto problem = T::Periodic<2>(2, 1, false, true, false, T::P::D::SfcOrdering::Morton);
    auto foreign = T::Periodic<2>(2, 1, false, true, false, T::P::D::SfcOrdering::Morton);
    const auto resident = problem.metrics.Placed(device, stream.Context());
    const auto otherMetrics = foreign.metrics.Placed(device, stream.Context());
    const auto bank = problem.plan.Place(device, stream.Context(), {}, &resident);
    const auto otherBank = foreign.plan.Place(device, stream.Context(), {}, &otherMetrics);
    CHECK_THROWS(F::ReconstructionAMGPlan::Prepare(problem.plan, stream.Context(), F::ReconstructionAMGStorage::NativeStorage, {}, &otherMetrics));
    CHECK_THROWS(F::ReconstructionAMGPlan::Prepare(problem.plan, stream.Context(), F::ReconstructionAMGStorage::NativeStorage, {}, &resident, &otherBank));
    CHECK_THROWS(F::ReconstructionAMGPlan::ExportCartesianOperator(bank));
    auto amg = F::ReconstructionAMGPlan::Prepare(problem.plan, stream.Context(), F::ReconstructionAMGStorage::NativeStorage, {}, &resident, &bank);
    auto mean = resident.BuildField(T::Components), input = bank.BuildCoefficients(T::Components), output = bank.BuildCoefficients(T::Components);
    mean.Owned().CopyFrom(problem.mean.Owned(), stream.Context()).Wait();
    input.Owned().CopyFrom(problem.input.Owned(), stream.Context()).Wait();
    const auto boundary = amg.PlaceBoundaryValues(problem.boundary);
    auto work = amg.BuildWorkspace(T::Components);
    const auto held = T::HeldRows(problem);
    T::S::Upload(output.Owned(), held);
    auto alienMean = otherMetrics.BuildField(T::Components);
    CHECK_THROWS(amg.SubmitDefectCorrection(engine, stream, alienMean, input, boundary, output, work));
    T::CheckValues(output.Owned(), held);
    CHECK_THROWS(amg.PlaceBoundaryValues(foreign.boundary));
    CHECK_THROWS(amg.SubmitDefectCorrection(engine, stream, mean, input, boundary, input, work));
    const auto reference = T::Defect(problem, problem.coefficients);
    amg.SubmitDefectCorrection(engine, stream, mean, input, boundary, output, work);
    engine.Synchronize();
    T::CheckValues(work.defect, reference, 5e-8);

    // Return only retained numerical publications and fields from the source
    // scope. The next correction must not depend on the host/placed owners.
    struct Held
    {
        F::ReconstructionAMGPlan plan;
        F::FVField mean, input, output;
        F::ReconstructionBoundaryValues boundary;
        F::ReconstructionAMGWorkspace work;
        Matrix expected;
    };
    auto detached = [&]
    {
        auto source = T::Periodic<3>(1, 0, false, true, false, T::P::D::SfcOrdering::Hilbert);
        const auto geometry = source.metrics.Placed(device, stream.Context());
        F::ReconstructionResidencyOptions residency;
        residency.sweeps = false;
        residency.retainHostPayloads = false;
        const auto coefficients = source.plan.Place(device, stream.Context(), residency, &geometry);
        auto owner = F::ReconstructionAMGPlan::Prepare(source.plan, stream.Context(), F::ReconstructionAMGStorage::PublicUpload, {}, &geometry, &coefficients);
        auto a = geometry.BuildField(T::Components), b = coefficients.BuildCoefficients(T::Components), c = coefficients.BuildCoefficients(T::Components);
        a.Owned().CopyFrom(source.mean.Owned(), stream.Context()).Wait();
        b.Owned().CopyFrom(source.input.Owned(), stream.Context()).Wait();
        return Held{owner, a, b, c, owner.PlaceBoundaryValues(source.boundary), owner.BuildWorkspace(T::Components), T::Defect(source, source.coefficients)};
    }();
    detached.plan.SubmitDefectCorrection(engine, stream, detached.mean, detached.input, detached.boundary, detached.output, detached.work);
    engine.Close();
    T::CheckValues(detached.work.defect, detached.expected, 5e-8);
    CHECK(T::Values(detached.output.Owned()).allFinite());
}
