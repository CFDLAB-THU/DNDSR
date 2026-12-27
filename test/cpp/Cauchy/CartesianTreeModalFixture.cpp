#include "CartesianTreeModalFixture.hpp"
#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/Config/CUDAKernelDefaults.hpp"
#include "CFV/Plans/CartesianPointBasisView.hpp"
#include <tuple>

namespace CartesianTreeModalTest
{
    C::DomainSettings Settings(const Geometry &g, bool acm, Mode mode)
    {
        CartesianTreeP1Test::Mode p1;
        p1.viscous = mode.viscous;
        p1.polynomialViscosity = true;
        p1.noSlip = mode.noSlip;
        auto settings = CartesianTreeP1Test::P1Settings(g, acm, p1);
        settings.numerics.reconstruction = "variational";
        settings.numerics.gradient = "greenGauss";
        settings.numerics.cfv.maxOrder = mode.degree;
        settings.numerics.cfv.intOrder = settings.numerics.metricOrder = 6;
        settings.numerics.cfv.cacheDiffBase = mode.cache;
        settings.numerics.cfv.cacheDiffBaseOrder = mode.cacheOrder;
        settings.numerics.cfv.SORInstead = false;
        settings.numerics.cfv.jacobiRelax = .7;
        settings.numerics.reconstructionIterations = mode.sweeps;
        settings.numerics.reconstructionTolerance = mode.sweeps ? 1e-30 : 0;
        settings.numerics.reconstructionResidualCheckInterval = 1;
        settings.numerics.limiter = mode.limiter ? "WBAP" : "none";
        settings.numerics.characteristicLimiter = mode.characteristic;
        settings.numerics.positivity = mode.positivity;
        settings.numerics.positivityBetaCutoff = 0;
        settings.numerics.faceFallback = false;
        settings.execution.reconstructionKernel = "fp64";
        return settings;
    }

    uint64_t CheckCache(const C::FiniteVolume &plan, const Geometry &g, int degree)
    {
        const auto reconstruction = plan.PolynomialReconstruction();
        REQUIRE(bool(reconstruction));
        if (!plan.PreparedGeometry().IsCartesian())
            return 0;
        const I modes = I(PolynomialMath::Orders(g.physical.dim, degree).size()) - 1;
        const I derivatives = modes + 1;
        const bool lowOrder = plan.Settings().numerics.cfv.intOrder == 3;
        const I linePoints = lowOrder ? 2 : 4;
        const I points = g.physical.dim == 2 ? linePoints : linePoints * linePoints;
        const I classes = g.physical.dim == 2 ? 12 : 30;
        const uint64_t expected = uint64_t(classes * points * modes * derivatives) * sizeof(double);
        uint64_t reported = 0;
        for (const auto &table : reconstruction->StorageReport().tables)
            if (table.name == "Cartesian/referenceFaceBasis")
            {
                CHECK(table.allocated);
                reported += table.payloadBytes;
            }
        CHECK(reported == expected);
        // Inspect the actual retained view as well as accounting. Its extent
        // has no owned-cell, local-face, or tree-level multiplier.
        const auto read = reconstruction->AcquireBasisRead();
        read.VisitTyped([&](const auto &basis)
                        {
            using View = std::decay_t<decltype(basis)>;
            if constexpr (std::is_same_v<View, DNDS::CFV::CartesianPointBasisView<2>> ||
                          std::is_same_v<View, DNDS::CFV::CartesianPointBasisView<3>>)
            {
                CHECK(basis.facePoints == points);
                CHECK(basis.cachedDerivatives == derivatives);
                for (I face = 0; face < basis.mesh.localFaces; ++face)
                    for (int side = 0; side < 2; ++side)
                    {
                        const I cell = basis.mesh.FaceCells(face)[side];
                        if (cell < 0 || cell >= basis.mesh.ownedCells || !basis.IsActive(cell))
                            continue;
                        for (I q : {I(0), points - 1})
                        {
                            const auto global = basis.PrepareFaceRow(cell, face * points + q, side, derivatives);
                            const auto local = basis.PrepareLocalFaceRow(cell, face, q, side, derivatives);
                            CHECK(global.values == local.values);
                            CHECK(global.inverseScale == local.inverseScale);
                        }
                    }
                CHECK(uint64_t(basis.referenceFaceBasis.RowCount() * basis.referenceFaceBasis.Width()) * sizeof(double) == expected);
            } });
        const Analytic polynomial(g, degree, false);
        const auto geometryRead = plan.Metrics().AcquireRead();
        I largestFace = -1;
        for (const auto &faces : g.physical.cells)
            for (const auto &face : faces)
                largestFace = std::max(largestFace, face.id);
        std::set<std::tuple<int, int, bool, bool>> seen;
        I parentWitness[2]{};
        geometryRead.VisitTyped([&](const auto &metric)
                                {
            using View = std::decay_t<decltype(metric)>;
            if constexpr (!std::is_same_v<View, DNDS::CFV::FiniteVolumeHostView>)
            for (I cell = 0; cell < g.physical.owned; ++cell)
                if (g.active[size_t(cell)])
                    for (const auto &face : g.physical.cells[size_t(cell)])
                    {
                        const int side = metric.mesh.FaceCells(face.id)[1] == cell ? 1 : 0;
                        const bool split = face.area < .9 * std::pow(g.physical.side[size_t(cell)], g.physical.dim - 1);
                        const auto key = std::make_tuple(side, face.side, split, face.zone == WallZone);
                        if (!seen.insert(key).second && face.id != largestFace)
                            continue;
                        ++parentWitness[side];
                        const auto coefficients = polynomial.Coefficients(g.physical.centers[size_t(cell)], g.physical.side[size_t(cell)]);
                        const auto mean = polynomial.Mean(g.physical.centers[size_t(cell)], g.physical.side[size_t(cell)]);
                        const I begin = metric.FaceQuadratureBegin(face.id), end = metric.FaceQuadratureEnd(face.id);
                        for (const I point : {I(-1), begin, end - 1})
                        {
                            const Point location = point < 0 ? metric.GetFaceCent(face.id) : metric.GetFacePoint(point);
                            DNDS::CFV::Math::SmallMatrix scratch;
                            const auto full = read.FaceBasis(face.id, side, point, degree, scratch);
                            REQUIRE(full.derivatives == I(polynomial.orders.size()));
                            REQUIRE(full.modes == modes);
                            for (int derivative = 0; derivative < full.derivatives; ++derivative)
                            {
                                const auto exact = polynomial.Differential(location, derivative);
                                for (int component = 0; component < polynomial.width; ++component)
                                {
                                    double actual = derivative ? 0 : mean[component];
                                    for (I mode = 0; mode < modes; ++mode)
                                        actual += coefficients(component, mode + 1) * full(derivative, int(mode));
                                    CHECK(actual == doctest::Approx(exact[component]).epsilon(4e-9).scale(1));
                                }
                            }
                            if (point >= 0)
                            {
                                // The debug getter takes a LOCAL quadrature
                                // ordinal; the retained reader above takes a
                                // GLOBAL ordinal, including distant face IDs.
                                const auto table = reconstruction->GetCachedFaceBasis(face.id, side, int(point - begin));
                                REQUIRE(table.rows() == derivatives);
                                REQUIRE(table.cols() == modes);
                                for (I derivative = 0; derivative < derivatives; ++derivative)
                                    for (I mode = 0; mode < modes; ++mode)
                                        CHECK(table(derivative, mode) == doctest::Approx(full(int(derivative), int(mode))).epsilon(3e-12).scale(1));
                            }
                        }
                    } });
        const I active = Global(ActiveCount(g));
        const I parents0 = Global(parentWitness[0]), parents1 = Global(parentWitness[1]);
        if (active > 2)
        {
            CHECK(parents0 > 0);
            CHECK(parents1 > 0);
        }
        return expected;
    }

    namespace
    {
        void CheckHeldRows(const Matrix &a, const Matrix &b, const Geometry &g, bool holesOnly)
        {
            REQUIRE(a.rows() == b.rows());
            REQUIRE(a.cols() == b.cols());
            for (I row = 0; row < a.rows(); ++row)
                if (!holesOnly || !g.active[size_t(row)])
                    for (I col = 0; col < a.cols(); ++col)
                        CHECK(std::memcmp(&a(row, col), &b(row, col), sizeof(double)) == 0);
        }
        void CheckActiveMatrix(const Matrix &a, const Matrix &b, double tolerance)
        {
            REQUIRE(a.rows() == b.rows());
            REQUIRE(a.cols() == b.cols());
            for (I row = 0; row < a.rows(); ++row)
                for (I col = 0; col < a.cols(); ++col)
                    if (std::isnan(a(row, col)) || std::isnan(b(row, col)))
                        CHECK(std::isnan(a(row, col)) == std::isnan(b(row, col)));
                    else
                        CHECK(a(row, col) == doctest::Approx(b(row, col)).epsilon(tolerance).scale(1));
        }
    }

    Record Run(const C::PreparedDomainGeometry &source, const Geometry &g, C::DomainSettings settings, bool acm, Mode mode,
               int backend, Seed seed, bool immediatePP)
    {
        const bool device = backend == 2 && TestDevice() != R::Device::Host();
        INFO("modal degree=", mode.degree, ", dimension=", g.physical.dim, ", ACM=", acm,
             ", backend=", backend, ", cache=", mode.cache, ", seed=", int(seed), ", immediate PP=", immediatePP);
        settings.execution.device = device ? "cuda" : "cpu";
        settings.execution.deviceOrdinal = device ? TestDevice().ordinal : 0;
        settings.execution.hostThreads = backend == 1 ? 1 : 0;
        settings.execution.overlap = backend != 1;
        settings.execution.layout = device ? "aos" : backend == 1 ? "soa"
                                                 : backend == 2   ? "aosoa32"
                                                                  : "aos";
        C::DomainExecutionContext execution(settings.execution);
        auto &engine = execution.Engine();
        const auto &lane = execution.ComputeStream();
        C::FiniteVolume plan(source, settings, C::EquationSystem::Resolve(settings.equation));
        Record result;
        result.faceCacheBytes = CheckCache(plan, g, mode.degree);
        const Analytic polynomial(g, mode.degree, acm);
        const I width = polynomial.width, owned = g.physical.owned;
        result.modes = int(polynomial.orders.size()) - 1;
        const auto meanValues = InitialMeans(g, polynomial, seed);
        const auto coefficientValues = InitialCoefficients(g, polynomial, seed);
        const I queries = ActiveCount(g);
        R::Array<I> ids(R::RowLayout::Dense(queries, 1));
        R::Array<double> points(R::RowLayout::Dense(queries, 3));
        {
            auto id = ids.Write();
            auto coordinates = points.Write();
            I q = 0;
            for (I cell = 0; cell < owned; ++cell)
                if (g.active[size_t(cell)])
                {
                    id.View()(q, 0) = cell;
                    Point point = g.physical.centers[size_t(cell)];
                    for (int axis = 0; axis < g.physical.dim; ++axis)
                        point += g.physical.side[size_t(cell)] * (.11 - .14 * axis) * g.physical.axes.col(axis);
                    for (int axis = 0; axis < 3; ++axis)
                        coordinates.View()(q, axis) = point[axis];
                    ++q;
                }
        }
        auto sampling = DNDS::CFV::PolynomialSamplingPlan(*plan.PolynomialReconstruction(), ids, points)
                            .WithOutputRows(ids, owned)
                            .WithDerivativeOrder(1);
        if (device)
        {
            sampling = sampling.Placed(TestDevice(), lane.Context());
            plan = plan.Placed(TestDevice(), lane.Context());
            if (settings.execution.reconstructionKernel == "auto")
            {
                const auto expected = C::UsesA100KernelDefaults(TestDevice()) ? "fp64V2" : "fp64";
                CHECK(plan.Settings().execution.reconstructionKernel == expected);
            }
        }
        auto state = Field(plan, backend), output = C::EquationDofOperations::NewVector(state);
        auto reconstruction = plan.BuildReconstructionState(state);
        auto workspace = plan.BuildWorkspace(state);
        const auto storage = plan.InspectReconstructionStorage(*reconstruction);
        CHECK(storage.polynomialPlan);
        CHECK(storage.coefficientFields == (mode.limiter || mode.positivity ? 2 : 1));
        CHECK(storage.coefficientTransferBindings == (mode.limiter || mode.positivity ? 2 : 1));
        CHECK(storage.distinctFinalized == (mode.limiter || mode.positivity));
        Upload(state.CoupledField().Owned(), meanValues, lane.Context());
        Upload(state.CoupledField().Ghost(), Matrix::Constant(plan.Metrics().NumCellProc() - owned, width, Poison), lane.Context());
        auto input = C::EquationDofOperations::NewVector(plan.ReconstructionGuess(*reconstruction));
        Upload(input.CoupledField().Owned(), coefficientValues, lane.Context());
        plan.RestoreReconstructionGuess(*reconstruction, input, {}, lane);
        if (seed == Seed::Perturbed && Global(ActiveCount(g)))
        {
            auto invalid = C::EquationDofOperations::NewVector(input);
            auto bad = coefficientValues;
            const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
            int invalidRank = ActiveCount(g) ? mpi.rank : mpi.size;
            MPI_Allreduce(MPI_IN_PLACE, &invalidRank, 1, MPI_INT, MPI_MIN, mpi.comm);
            // Only one rank invalidates an active coefficient; peers and
            // empty owners must still reject the same collective transaction.
            if (mpi.rank == invalidRank)
                for (I row = 0; row < owned; ++row)
                    if (g.active[size_t(row)])
                    {
                        bad(row, 0) = Poison;
                        break;
                    }
            Upload(invalid.CoupledField().Owned(), bad, lane.Context());
            const auto before = Read(plan.ReconstructionGuess(*reconstruction).CoupledField().Owned());
            CHECK_THROWS(plan.RestoreReconstructionGuess(*reconstruction, invalid, {}, lane));
            CheckHeldRows(Read(plan.ReconstructionGuess(*reconstruction).CoupledField().Owned()), before, g, false);
            CHECK_NOTHROW(plan.RestoreReconstructionGuess(*reconstruction, input, {}, lane));
        }
        Matrix held;
        if (immediatePP)
        {
            REQUIRE(!device);
            REQUIRE(mode.positivity);
            auto finalized = C::EquationDofOperations::NewVector(input);
            held = coefficientValues;
            for (I row = 0; row < owned; ++row)
                if (!g.active[size_t(row)])
                    for (I col = 0; col < held.cols(); ++col)
                        held(row, col) = col % 2 ? Poison : Sentinel;
            Upload(finalized.CoupledField().Owned(), held, lane.Context());
            plan.RestoreReconstructionState(*reconstruction, input, finalized, {}, lane);
            plan.LimitReconstructionPP(state, *reconstruction, *workspace);
            result.residual = Matrix::Zero(owned, width);
        }
        else
        {
            Upload(output.CoupledField().Owned(), Matrix::Constant(owned, width, Sentinel), lane.Context());
            plan.Execute(state, *reconstruction, *workspace, execution, C::FiniteVolumeEvaluation::Spatial(output));
            result.residual = Read(output.CoupledField().Owned());
        }
        engine.Synchronize();
        if (mode.compareFaces)
        {
            // Match each canonical integral before advancing. The CUDA
            // reduction consumes the complete resident face table. The CPU
            // oracle requests it explicitly from the prepared flux operator.
            REQUIRE_FALSE(immediatePP);
            if (device)
                result.integratedFlux = Read(workspace->faceFlux);
            else
            {
                auto integrals = plan.BuildFaceFluxBuffer(width);
                plan.EvaluateFlux(state, output, *reconstruction, *workspace, DNDS::CFV::ReconstructionRegion::All, 0, std::ref(integrals));
                result.integratedFlux = Read(integrals);
            }
            REQUIRE(result.integratedFlux.allFinite());
        }
        CheckHeldRows(Read(state.CoupledField().Owned()), meanValues, g, false);
        result.warm = Read(plan.ReconstructionGuess(*reconstruction).CoupledField().Owned());
        const auto publication = plan.AcquireFinalizedReconstruction(*reconstruction);
        result.finalized = Read(publication.Values().CoupledField().Owned());
        result.positivity = plan.PositivityReconstructionStats(*workspace);
        result.update = plan.LastReconstructionUpdate(*workspace);
        if (immediatePP)
        {
            CheckHeldRows(result.finalized, held, g, true);
            CheckHeldRows(result.warm, coefficientValues, g, false);
        }
        if (mode.sweeps == 1 && !immediatePP)
        {
            double norms[2]{};
            for (I cell = 0; cell < owned; ++cell)
                if (g.active[size_t(cell)])
                {
                    norms[0] += (result.warm.row(cell) - coefficientValues.row(cell)).squaredNorm();
                    norms[1] += result.warm.row(cell).squaredNorm();
                }
            MPI_Allreduce(MPI_IN_PLACE, norms, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            CHECK(result.update == doctest::Approx(std::sqrt(norms[0] / std::max(norms[1], 1e-300))).epsilon(5e-10).scale(1));
        }
        R::Array<double> samples(R::RowLayout::Dense(owned, width), lane.Context().device);
        result.physicalSamples = Matrix::Zero(owned, width * (g.physical.dim + 1));
        for (int derivative = 0; derivative <= g.physical.dim; ++derivative)
        {
            Upload(samples, Matrix::Zero(owned, width), lane.Context());
            sampling.Evaluate(engine, lane, state.CoupledField(), publication.Values().CoupledField(), samples, derivative);
            engine.Synchronize();
            result.physicalSamples.middleCols(derivative * width, width) = Read(samples);
        }
        for (I cell = 0; cell < owned; ++cell)
            for (I component = 0; component < width; ++component)
            {
                CHECK(std::isfinite(result.residual(cell, component)));
                if (!g.active[size_t(cell)])
                    CHECK(result.residual(cell, component) == 0);
            }
        return result;
    }

    Record Run(const C::PreparedDomainGeometry &source, const Geometry &g, bool acm, Mode mode,
               int backend, Seed seed, bool immediatePP)
    {
        return Run(source, g, Settings(g, acm, mode), acm, mode, backend, seed, immediatePP);
    }

    void Compare(const Record &a, const Record &b, bool coefficients, double tolerance)
    {
        Check(a.residual, b.residual, tolerance);
        if (a.integratedFlux.size() || b.integratedFlux.size())
            Check(a.integratedFlux, b.integratedFlux, tolerance);
        Check(a.physicalSamples, b.physicalSamples, tolerance);
        if (coefficients)
        {
            CheckActiveMatrix(a.warm, b.warm, tolerance);
            CheckActiveMatrix(a.finalized, b.finalized, tolerance);
            if (std::isfinite(a.update) || std::isfinite(b.update))
                CHECK(a.update == doctest::Approx(b.update).epsilon(tolerance).scale(1));
        }
        CHECK(a.positivity.first == b.positivity.first);
        CHECK(a.positivity.second == doctest::Approx(b.positivity.second).epsilon(tolerance).scale(1));
    }
    void CompareActive(const Record &tree, const Record &stored, const Geometry &g, const Geometry &u, double tolerance)
    {
        Record selected;
        selected.positivity = tree.positivity;
        const auto filter = [&](const Matrix &input)
        {
            Matrix output(u.physical.owned, input.cols());
            for (I row = 0; row < output.rows(); ++row)
            {
                const auto &center = u.physical.centers[size_t(row)];
                const auto found = std::find_if(g.physical.centers.begin(), g.physical.centers.begin() + g.physical.owned,
                                                [&](const Point &point)
                                                { return (point - center).norm() < 3e-12; });
                REQUIRE(found != g.physical.centers.begin() + g.physical.owned);
                output.row(row) = input.row(I(found - g.physical.centers.begin()));
            }
            return output;
        };
        selected.residual = filter(tree.residual);
        selected.physicalSamples = filter(tree.physicalSamples);
        // U uses world-AABB normalized coefficients and the tree root axes.
        // Compare the represented field/derivatives, never those raw vectors
        // or their coordinate-dependent Euclidean update norm.
        Compare(selected, stored, false, tolerance);
    }
}
