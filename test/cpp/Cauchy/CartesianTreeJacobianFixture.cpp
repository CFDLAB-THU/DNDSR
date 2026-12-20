#include "CartesianTreeJacobianFixture.hpp"
#include <Eigen/LU>

namespace CartesianTreeJacobianTest
{
    namespace
    {
        Matrix CanonicalDiagonal(const C::LinearProblemContext &problem)
        {
            const auto raw = Read(problem.Diagonal());
            const I width = problem.Components();
            Matrix result = Matrix::Zero(raw.rows(), width * width);
            for (I row = 0; row < raw.rows(); ++row)
                for (I i = 0; i < width; ++i)
                    for (I j = 0; j < width; ++j)
                        result(row, i * width + j) = problem.DiagonalMode() == C::DiagonalStorage::Entries ? (i == j ? raw(row, i) : 0) : raw(row, problem.RowMajorBlocks() ? i * width + j : j * width + i);
            return result;
        }
        Matrix ProbeValues(const std::vector<Point> &centers, const std::vector<uint8_t> &active, I width, bool poison)
        {
            Matrix values(I(centers.size()), width);
            for (I row = 0; row < values.rows(); ++row)
                if (active[size_t(row)])
                    values.row(row) = Probe(centers[size_t(row)], width).transpose();
                else
                    for (I j = 0; j < width; ++j)
                        values(row, j) = poison ? Poison : 17 + .3 * j;
            return values;
        }
        void CheckNumericalRows(const Matrix &actual, const Matrix &expected, double tolerance)
        {
            REQUIRE(actual.rows() == expected.rows());
            REQUIRE(actual.cols() == expected.cols());
            for (I i = 0; i < actual.rows(); ++i)
                for (I j = 0; j < actual.cols(); ++j)
                {
                    INFO("Jacobian row=", i, ", column=", j);
                    if (std::isnan(expected(i, j)))
                        CHECK(std::isnan(actual(i, j)));
                    else
                        CHECK(actual(i, j) == doctest::Approx(expected(i, j)).epsilon(tolerance).scale(1));
                }
        }
        bool CheckNativeStorage(const C::LinearProblemContext &problem, R::ExecutionContext context)
        {
            const auto columns = problem.Columns();
            const I owned = I(columns.size());
            std::vector<int> ownedOffsets{0};
            I ownedBlocks = 0, ghostBlocks = 0;
            for (const auto &row : columns)
            {
                for (const I column : row)
                    column < owned ? ++ownedBlocks : ++ghostBlocks;
                ownedOffsets.push_back(int(ownedBlocks));
            }
            const auto &offDiagonal = problem.OffDiagonal();
            const auto &partition = offDiagonal.Partition();
            const bool mixed = ownedBlocks > 0 && ghostBlocks > 0;
            CHECK(partition.ownedOffsets.empty() == !mixed);
            if (mixed)
            {
                const auto offsets = partition.ownedOffsets.CopyTo(R::Device::Host(), context);
                REQUIRE(offsets.size() == ownedOffsets.size());
                for (size_t row = 0; row < ownedOffsets.size(); ++row)
                    CHECK(offsets[row] == ownedOffsets[row]);
                CHECK(partition.ghostBlocks == ghostBlocks);
            }
            CHECK(offDiagonal.Values().RowCount() == ownedBlocks + ghostBlocks);
            const size_t blockBytes = size_t(problem.Components() * problem.Components()) * sizeof(double);
            if (problem.Device() == R::Device::Host())
            {
                REQUIRE(problem.NativeCPUAMGOffDiagonal());
                const auto &principal = *problem.NativeCPUAMGOffDiagonal();
                CHECK(principal.RowCount() == ownedBlocks);
                if (ownedBlocks)
                    CHECK(principal.Storage().SameRange(offDiagonal.Values().Storage().Subspan(size_t(ghostBlocks) * blockBytes, size_t(ownedBlocks) * blockBytes)));
            }
            else
            {
                REQUIRE(problem.HasNativeAMGXValues());
                const auto &principal = problem.NativeAMGXValues();
                CHECK(principal.RowCount() == ownedBlocks + owned);
                if (ownedBlocks)
                    CHECK(principal.Storage().Subspan(0, size_t(ownedBlocks) * blockBytes).SameRange(offDiagonal.Values().Storage().Subspan(size_t(ghostBlocks) * blockBytes, size_t(ownedBlocks) * blockBytes)));
                if (owned)
                    CHECK(principal.Storage().Subspan(size_t(ownedBlocks) * blockBytes, size_t(owned) * blockBytes).SameRange(problem.Diagonal().Storage()));
            }
            return mixed;
        }
        void CheckBlocks(const C::LinearProblemContext &problem, const Oracle &oracle, double tolerance, bool projectionOnly, bool acm, bool native)
        {
            const auto columns = problem.Columns();
            const I width = problem.Components();
            const auto compare = [&](I row, I slot, const auto &block)
            {
                const auto found = oracle[size_t(row)].neighbors.find(columns[size_t(row)][size_t(slot)]);
                REQUIRE(found != oracle[size_t(row)].neighbors.end());
                for (I i = 0; i < width; ++i)
                    for (I j = 0; j < width; ++j)
                    {
                        if (projectionOnly && Selected(i, acm) && Selected(j, acm))
                            continue;
                        CHECK(block(i, j) == doctest::Approx(found->second(i, j)).epsilon(tolerance).scale(1));
                    }
            };
            if (problem.HasAssembledOffDiagonal())
            {
                const auto values = Read(problem.OffDiagonal().Values());
                I ghostBlocks = 0;
                for (const auto &row : columns)
                    for (const I column : row)
                        ghostBlocks += column >= I(columns.size());
                I flat = 0, ownedOrdinal = 0, ghostOrdinal = 0;
                for (I row = 0; row < I(columns.size()); ++row)
                    for (I slot = 0; slot < I(columns[size_t(row)].size()); ++slot, ++flat)
                    {
                        // Decode the declared physical layout independently of
                        // BlockColumnPartition::Slot and its borrowed views.
                        const I physical = !native ? flat : columns[size_t(row)][size_t(slot)] < I(columns.size()) ? ghostBlocks + ownedOrdinal++
                                                                                                                   : ghostOrdinal++;
                        Matrix block(width, width);
                        for (I i = 0; i < width; ++i)
                            for (I j = 0; j < width; ++j)
                                block(i, j) = values(physical, problem.RowMajorBlocks() ? i * width + j : j * width + i);
                        compare(row, slot, block);
                    }
            }
            else if (problem.Device() == R::Device::Host())
            {
                const auto read = problem.ReadOffDiagonal();
                read.WithBlocks([&](const auto &blocks)
                                {
                    for (I row = 0; row < I(columns.size()); ++row)
                        for (I slot = 0; slot < I(columns[size_t(row)].size()); ++slot) compare(row, slot, blocks(row, slot)); });
            }
        }
    }

    Record Run(const C::PreparedDomainGeometry &source, const std::vector<Point> &centers,
               const std::vector<uint8_t> &active, const Geometry *geometry,
               const C::DomainSettings &inputSettings, bool acm, Mode mode, int backend)
    {
        const bool device = backend == 2 && TestDevice() != R::Device::Host();
        INFO("implicit backend=", backend, ", CUDA=", device, ", ACM=", acm,
             ", block=", mode.full, ", evaluated=", mode.evaluated, ", row major=", mode.rowMajor,
             ", physical BC derivative=", mode.physicalBoundary, ", Roe=", mode.roe, ", component subset=", mode.selected, ", native AMG storage=", mode.native);
        auto settings = inputSettings;
        if (mode.roe)
        {
            settings.numerics.flux = "Roe";
            settings.numerics.riemann.useStencil = false;
        }
        settings.execution.device = device ? "cuda" : "cpu";
        settings.execution.deviceOrdinal = device ? TestDevice().ordinal : 0;
        settings.execution.hostThreads = backend == 1 ? 1 : 0;
        settings.execution.overlap = backend != 1;
        settings.execution.layout = device ? "aos" : backend == 1 ? "soa"
                                                 : backend == 2   ? "aosoa32"
                                                                  : "aos";
        C::DomainExecutionContext context(settings.execution);
        auto &engine = context.Engine();
        const auto &lane = context.ComputeStream();
        std::optional<C::FiniteVolume> plan;
        plan.emplace(source, settings, C::EquationSystem::Resolve(settings.equation));
        if (device)
            *plan = plan->Placed(TestDevice(), lane.Context());
        const I width = acm ? 4 : 5, owned = plan->Metrics().NumCell(), local = plan->Metrics().NumCellProc();
        REQUIRE(I(centers.size()) == owned);
        REQUIRE(active.size() == centers.size());
        auto state = Field(*plan, backend), probe = C::EquationDofOperations::NewVector(state);
        auto rhs = C::EquationDofOperations::NewVector(state), output = C::EquationDofOperations::NewVector(state);
        auto split = C::EquationDofOperations::NewVector(state), zero = C::EquationDofOperations::NewVector(state);
        auto halo = plan->BindHalo(probe.CoupledField());
        Matrix means(owned, width), forcing = Matrix::Zero(owned, width), times(owned, 1);
        for (I row = 0; row < owned; ++row)
            if (active[size_t(row)])
            {
                means.row(row) = State(centers[size_t(row)], acm, 1).transpose();
                forcing.row(row) = RightHandSide(centers[size_t(row)], width).transpose();
                if (mode.selected)
                    for (I j = 0; j < width; ++j)
                        if (!Selected(j, acm))
                            forcing(row, j) = 0;
                times(row, 0) = InverseTime(centers[size_t(row)]);
            }
            else
            {
                means.row(row).setConstant(Poison);
                times(row, 0) = Poison;
            }
        Upload(state.CoupledField().Owned(), means, lane.Context());
        Upload(state.CoupledField().Ghost(), Matrix::Constant(local - owned, width, Poison), lane.Context());
        Upload(rhs.CoupledField().Owned(), forcing, lane.Context());
        Upload(rhs.CoupledField().Ghost(), Matrix::Constant(local - owned, width, Poison), lane.Context());
        R::Array<double> inverseTau(R::RowLayout::Dense(owned, 1), lane.Context().device);
        Upload(inverseTau, times, lane.Context());
        C::LinearMatrixOptions storage;
        storage.rowMajorBlocks = mode.rowMajor;
        if (mode.rowMajor)
            storage.indices = C::LinearIndexStorage::Int32;
        storage.cpuAMG = mode.rowMajor && !device;
        storage.amgxNativeStorage = mode.native;
        auto matrix = plan->BuildLinearProblem(state, mode.full ? C::DiagonalStorage::Block : C::DiagonalStorage::Entries,
                                               mode.evaluated ? C::OffDiagonalStorage::DirectEvaluated : C::OffDiagonalStorage::Assembled, storage);
        {
            auto reconstruction = plan->BuildReconstructionState(state);
            auto workspace = plan->BuildWorkspace(state);
            if (mode.roe)
                REQUIRE(plan->HasRoeJacobianKernel(*workspace));
            C::AuxiliaryRequest request;
            request.meanThermodynamics = request.faceSpectralRadius = request.faceWaveJump = request.facePressureMinimum = true;
            auto auxiliary = plan->BuildAuxiliaryValues(request);
            for (auto *array : {&*auxiliary.meanThermodynamics, &*auxiliary.faceSpectralRadius,
                                &*auxiliary.faceWaveJump, &*auxiliary.facePressureMinimum})
                Upload(*array, Matrix::Constant(array->RowCount(), array->Layout().Width(), Poison), lane.Context());
            // Use the public schedule for state halo, boundary preparation and
            // auxiliary provenance. Never edit a sealed auxiliary to gain entry.
            plan->Execute(state, *reconstruction, *workspace, context,
                          C::FiniteVolumeEvaluation::Spatial(output, 0, std::ref(auxiliary)));
            C::JacobianPreparation controls{1.2, .67, mode.roe, {}, mode.physicalBoundary};
            if (mode.selected)
                for (I j = 0; j < width; ++j)
                    if (Selected(j, acm))
                        controls.updateComponents.push_back(j);
            const C::FiniteVolume::JacobianContext prepared{*reconstruction, *workspace, lane};
            plan->PrepareJacobian(state, auxiliary, inverseTau, *matrix, controls, 0, {}, prepared);
            const auto firstDiagonal = CanonicalDiagonal(*matrix);
            const auto oldProvider = matrix->PreparedOffDiagonalEvaluator();
            // Reprepare through the same fixed symbolic publication while the
            // previous evaluated numeric publication remains alive.
            plan->PrepareJacobian(state, auxiliary, inverseTau, *matrix, controls, 0, {}, prepared);
            CheckNumericalRows(CanonicalDiagonal(*matrix), firstDiagonal, 2e-13);
        }
        // Frozen operators must retain geometry/numbers after every FV scratch
        // and owner goes away, and must not borrow the producer's live means.
        plan.reset();
        Upload(state.CoupledField().Owned(), Matrix::Constant(owned, width, Poison), lane.Context());
        Upload(state.CoupledField().Ghost(), Matrix::Constant(local - owned, width, Poison), lane.Context());
        Upload(inverseTau, Matrix::Constant(owned, 1, Poison), lane.Context());

        const double tolerance = acm ? 2e-7 : 4e-11;
        const auto columns = matrix->Columns();
        REQUIRE(I(columns.size()) == owned);
        if (mode.native)
        {
            const I mixed = CheckNativeStorage(*matrix, lane.Context());
            const I globalMixed = Global(mixed);
            // The rotated 3D fixtures retain several active children on some
            // ranks and remote neighbors, including the adaptive split walls.
            if (geometry && geometry->physical.dim == 3 && !geometry->physical.axes.isApprox(Eigen::Matrix3d::Identity()) && DNDS::MPIInfo(MPI_COMM_WORLD).size > 1)
                CHECK(globalMixed > 0);
        }
        for (I row = 0; row < owned; ++row)
            if (!active[size_t(row)])
                CHECK(columns[size_t(row)].empty());
        Record result;
        result.diagonal = CanonicalDiagonal(*matrix);
        Oracle oracle;
        if (geometry)
        {
            // Roe uses real-U and CPU/CUDA pairing below. Only its geometric
            // neighbor/strength maps come from the scalar oracle; never compare
            // its characteristic matrix to the scalar-dissipation numbers.
            auto oracleMode = mode;
            oracleMode.roe = false;
            oracle = BuildOracle(*geometry, acm, oracleMode);
            for (I row = 0; row < owned; ++row)
            {
                REQUIRE(columns[size_t(row)].size() == oracle[size_t(row)].neighbors.size());
                for (const I column : columns[size_t(row)])
                {
                    CHECK(geometry->active[size_t(column)]);
                    CHECK(oracle[size_t(row)].neighbors.count(column) == 1);
                }
                for (I i = 0; i < width; ++i)
                    for (I j = 0; j < width; ++j)
                    {
                        const double expected = oracle[size_t(row)].diagonal(i, j);
                        if (!active[size_t(row)])
                            CHECK(result.diagonal(row, i * width + j) == expected);
                        else if (mode.selected && (!Selected(i, acm) || !Selected(j, acm)))
                            CHECK(result.diagonal(row, i * width + j) == (i == j ? 1 : 0));
                        else if (!mode.roe)
                            CHECK(result.diagonal(row, i * width + j) == doctest::Approx(expected).epsilon(tolerance).scale(1));
                    }
            }
            if (!mode.roe || mode.selected)
                CheckBlocks(*matrix, oracle, tolerance, mode.roe, acm, mode.native);
        }
        if (mode.rowMajor)
        {
            CHECK(matrix->HostPattern().UsesInt32());
            const auto weights = Read(matrix->GeometricWeights());
            I flat = 0;
            for (I row = 0; row < owned; ++row)
                for (const I column : columns[size_t(row)])
                {
                    CHECK(std::isfinite(weights(flat, 0)));
                    CHECK(weights(flat, 0) > 0);
                    if (geometry)
                        CHECK(weights(flat, 0) == doctest::Approx(oracle[size_t(row)].strengths.at(column)).epsilon(3e-12));
                    ++flat;
                }
            CHECK(flat == weights.rows());
        }

        matrix->PrepareDiagonalInverse(lane.Context());
        matrix->SubmitInvertDiagonal(engine, lane);
        context.Synchronize();
        matrix->ObserveDiagonalInverse();
        for (int variant = 0; variant < (mode.selected ? 3 : 2); ++variant)
        {
            const bool poison = variant == 1;
            auto input = ProbeValues(centers, active, width, poison);
            if (variant == 2)
                for (I row = 0; row < owned; ++row)
                    if (active[size_t(row)])
                        for (I j = 0; j < width; ++j)
                            if (!Selected(j, acm))
                                input(row, j) = 17 + 3 * j;
            Upload(probe.CoupledField().Owned(), input, lane.Context());
            Upload(probe.CoupledField().Ghost(), Matrix::Constant(local - owned, width, Poison), lane.Context());
            halo.Begin(lane.Context()).Wait();
            matrix->SubmitApply(engine, lane, probe, output);
            matrix->CheckQueuedActions(engine, lane);
            context.Synchronize();
            auto action = Read(output.CoupledField().Owned());
            if (variant == 0)
                result.action = action;
            for (I row = 0; row < owned; ++row)
                if (!active[size_t(row)])
                    for (I j = 0; j < width; ++j)
                    {
                        if (poison)
                            CHECK(std::isnan(action(row, j)));
                        else
                            CHECK(action(row, j) == input(row, j));
                    }
                else
                    for (I j = 0; j < width; ++j)
                        if (mode.selected && !Selected(j, acm))
                            CHECK(action(row, j) == input(row, j));
                        else
                            CHECK(action(row, j) == doctest::Approx(result.action(row, j)).epsilon(2e-13).scale(1));
            if (geometry && !mode.roe)
            {
                auto expected = input;
                for (I row = 0; row < owned; ++row)
                    if (active[size_t(row)])
                    {
                        Eigen::VectorXd value = oracle[size_t(row)].diagonal * input.row(row).transpose();
                        for (const auto &[other, block] : oracle[size_t(row)].neighbors)
                            value += block * Probe(geometry->physical.centers[size_t(other)], width);
                        expected.row(row) = value.transpose();
                    }
                CheckNumericalRows(action, expected, tolerance);
            }
            // Disjoint row submissions must be equivalent to All. Core does
            // not need ghost access, while dependent rows use the completed halo.
            matrix->SubmitApply(engine, lane, probe, split, C::LinearRegion::Core);
            matrix->SubmitApply(engine, lane, probe, split, C::LinearRegion::HaloDependent);
            matrix->CheckQueuedActions(engine, lane);
            context.Synchronize();
            CheckNumericalRows(Read(split.CoupledField().Owned()), action, 2e-12);
            matrix->SubmitJacobi(engine, lane, rhs, probe, output);
            matrix->CheckQueuedActions(engine, lane);
            matrix->SubmitJacobiZero(engine, lane, rhs, zero);
            context.Synchronize();
            const auto correction = Read(output.CoupledField().Owned()), zeroCorrection = Read(zero.CoupledField().Owned());
            if (variant == 0)
                result.jacobi = correction;
            for (I row = 0; row < owned; ++row)
            {
                if (!active[size_t(row)])
                    for (I j = 0; j < width; ++j)
                    {
                        CHECK(correction(row, j) == 0);
                        CHECK(zeroCorrection(row, j) == 0);
                    }
                else
                {
                    for (I j = 0; j < width; ++j)
                        CHECK(correction(row, j) == doctest::Approx(result.jacobi(row, j)).epsilon(2e-12).scale(1));
                    if (mode.selected)
                        for (I j = 0; j < width; ++j)
                            if (!Selected(j, acm))
                            {
                                CHECK(correction(row, j) == 0);
                                CHECK(zeroCorrection(row, j) == 0);
                            }
                    if (geometry && !mode.roe)
                    {
                        Eigen::VectorXd right = forcing.row(row).transpose();
                        for (const auto &[other, block] : oracle[size_t(row)].neighbors)
                            right -= block * Probe(geometry->physical.centers[size_t(other)], width);
                        const Eigen::VectorXd expected = oracle[size_t(row)].diagonal.fullPivLu().solve(right);
                        const Eigen::VectorXd expectedZero = oracle[size_t(row)].diagonal.fullPivLu().solve(forcing.row(row).transpose());
                        for (I j = 0; j < width; ++j)
                        {
                            CHECK(correction(row, j) == doctest::Approx(expected[j]).epsilon(tolerance).scale(1));
                            CHECK(zeroCorrection(row, j) == doctest::Approx(expectedZero[j]).epsilon(tolerance).scale(1));
                        }
                    }
                }
            }
            if (!device)
            {
                matrix->Apply(probe, split);
                CheckNumericalRows(Read(split.CoupledField().Owned()), action, 2e-12);
                matrix->Jacobi(rhs, probe, split);
                CheckNumericalRows(Read(split.CoupledField().Owned()), correction, 2e-12);
            }
        }
        return result;
    }
}
