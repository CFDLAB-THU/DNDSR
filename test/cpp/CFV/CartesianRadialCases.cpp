#include "doctest.h"
#include "CartesianGradientFixture.hpp"
#include "CFV/Plans/CellPolynomialSampling.hpp"
#include "Geom/Cartesian/CartesianSolid.hpp"
#include "Geom/Cartesian/CartesianCellNumbering.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include "../Geom/NativeMeshOverlapFixture.hpp"
#include "../Geom/NativePeriodicFixtures.hpp"
#include <Eigen/LU>
#include <Eigen/SVD>
#include <limits>

namespace CartesianRadialTest
{
    DNDS::Runtime::Device TestDevice();
}

namespace
{
    namespace F = DNDS::CFV;
    namespace G = DNDS::Geom;
    namespace C = G::Cartesian;
    namespace D = G::DyadicTree;
    namespace R = DNDS::Runtime;
    namespace P = CartesianGradientTest;
    using I = DNDS::index;
    using Matrix = Eigen::MatrixXd;
    using Vector = Eigen::VectorXd;
    using Point = Eigen::Vector3d;
    using Powers = std::array<int, 2>;
    constexpr double Sentinel = -731.25;
    constexpr int Components = 5;

    R::ExecutionContext Context()
    {
        const auto device = CartesianRadialTest::TestDevice();
        return device == R::Device::Host() ? R::ExecutionContext::Host() : R::ExecutionContext::CUDA(device.ordinal);
    }
    R::ExecutionStream Stream(R::EagerEngine &engine)
    {
        return CartesianRadialTest::TestDevice() == R::Device::Host() ? engine.CreateCPUStream() : engine.CreateStream(std::make_shared<R::CUDALauncher>(CartesianRadialTest::TestDevice().ordinal));
    }
    Matrix Read(const R::Array<double> &array)
    {
        const auto host = array.To(R::Device::Host(), {array.GetDevice(), nullptr});
        const auto read = host.Read();
        Matrix result(array.RowCount(), array.Layout().Width());
        for (I row = 0; row < result.rows(); ++row)
            for (I column = 0; column < result.cols(); ++column)
                result(row, column) = read.View()(row, column);
        return result;
    }
    void Upload(R::Array<double> &array, const Matrix &values)
    {
        REQUIRE(array.RowCount() == values.rows());
        R::Array<double> host(R::RowLayout::Dense(values.rows(), values.cols()));
        {
            auto write = host.Write();
            for (I row = 0; row < values.rows(); ++row)
                for (I column = 0; column < values.cols(); ++column)
                    write.View()(row, column) = values(row, column);
        }
        array.CopyFrom(host, {array.GetDevice(), nullptr}).Wait();
    }
    void Upload(F::FVField &field, const Matrix &values)
    {
        Upload(field.Owned(), values.topRows(field.Owned().RowCount()));
        Upload(field.Ghost(), values.bottomRows(field.Ghost().RowCount()));
    }
    std::vector<Powers> Orders(int degree)
    {
        std::vector<Powers> result;
        for (int sum = 0; sum <= degree; ++sum)
            for (int y = 0; y <= sum; ++y)
                result.push_back({sum - y, y});
        return result;
    }
    double Factorial(int value) { return value < 2 ? 1 : value == 2 ? 2
                                                                    : 6; }
    double Monomial(const Powers &powers, const Point &point, Powers derivative = {0, 0})
    {
        double value = 1;
        for (int axis = 0; axis < 2; ++axis)
        {
            if (powers[axis] < derivative[axis])
                return 0;
            value *= Factorial(powers[axis]) / Factorial(powers[axis] - derivative[axis]) *
                     std::pow(point[axis], powers[axis] - derivative[axis]);
        }
        return value;
    }
    struct Gauss
    {
        std::array<double, 4> x, w;
        Gauss()
        {
            const double a = std::sqrt((3 + 2 * std::sqrt(6. / 5)) / 7), b = std::sqrt((3 - 2 * std::sqrt(6. / 5)) / 7);
            const double wa = (18 - std::sqrt(30.)) / 36, wb = (18 + std::sqrt(30.)) / 36;
            x = {-a, -b, b, a};
            w = {wa, wb, wb, wa};
        }
    };
    struct Fixture
    {
        C::CartesianCellSpace<2> space;
        C::CartesianSolidMask<2> solid;
        P::Geometry physical;
        std::vector<uint8_t> active;
        std::vector<uint8_t> leafActive;
        std::vector<I> leafToCell, cellToLeaf;
        Fixture(D::SfcOrdering order, bool adaptive, bool rotated, bool holes, unsigned level = 2)
            : space(Build(order, adaptive, rotated, level)), solid(Mask(space, holes)), physical(P::MakeGeometry(space))
        {
            active.assign(physical.centers.size(), 1);
            if (holes)
                for (I cell = 0; cell < I(active.size()); ++cell)
                {
                    bool inside = true;
                    for (int vertex = 0; vertex < 4; ++vertex)
                    {
                        Point point = physical.centers[size_t(cell)];
                        for (int axis = 0; axis < 2; ++axis)
                            point += .5 * physical.side[size_t(cell)] * (vertex & (1 << axis) ? 1 : -1) * physical.axes.col(axis);
                        inside = inside && point[0] <= .31;
                    }
                    active[size_t(cell)] = !inside;
                }
            for (I cell = 0; cell < physical.owned; ++cell)
                for (auto &face : physical.cells[size_t(cell)])
                    if (face.other != DNDS::UnInitIndex && !active[size_t(face.other)])
                        face.other = DNDS::UnInitIndex, face.zone = 23;
            leafActive = active;
            leafToCell.assign(active.size(), DNDS::UnInitIndex);
            for (I leaf = 0; leaf < I(active.size()); ++leaf)
                if (active[size_t(leaf)])
                {
                    leafToCell[size_t(leaf)] = I(cellToLeaf.size());
                    cellToLeaf.push_back(leaf);
                }
            P::Geometry compact;
            compact.dim = physical.dim;
            compact.axes = physical.axes;
            compact.faces = physical.faces;
            for (const auto leaf : cellToLeaf)
            {
                compact.centers.push_back(physical.centers[size_t(leaf)]);
                compact.side.push_back(physical.side[size_t(leaf)]);
                if (leaf < physical.owned)
                {
                    ++compact.owned;
                    compact.cells.push_back(physical.cells[size_t(leaf)]);
                    for (auto &face : compact.cells.back())
                        if (face.other != DNDS::UnInitIndex)
                            face.other = leafToCell[size_t(face.other)];
                }
            }
            physical = std::move(compact);
            active.assign(cellToLeaf.size(), 1);
        }
        static C::CartesianCellSpace<2> Build(D::SfcOrdering order, bool adaptive, bool rotated, unsigned level)
        {
            auto tree = D::DistributedDyadicTree<2>::Uniform(R::CommunicationContext::Duplicate(MPI_COMM_WORLD), 6, adaptive ? 1 : level, order);
            if (adaptive)
            {
                std::vector<uint8_t> refine(size_t(tree.OwnedCount()));
                for (I cell = 0; cell < tree.OwnedCount(); ++cell)
                    refine[size_t(cell)] = tree.OwnedNode(cell).anchor[0] == 0;
                tree = tree.RefineOwned(refine).Balance(6);
            }
            C::CartesianRoot<2> root;
            if (rotated)
            {
                const double angle = .37;
                root.axes[0] = {std::cos(angle), -std::sin(angle)};
                root.axes[1] = {std::sin(angle), std::cos(angle)};
                root.origin[1] = .2;
            }
            return C::CartesianCellSpace<2>::Build(C::CartesianTreeMesh<2>::Build(tree, root, nullptr, {7, 8, 9, 10}));
        }
        static C::CartesianSolidMask<2> Mask(const C::CartesianCellSpace<2> &space, bool holes)
        {
            if (!holes)
                return C::CartesianSolidMask<2>::Prepare(space, {});
            G::AnalyticFrame frame;
            frame.origin = Point(-4.845, 0, 0);
            return C::CartesianSolidMask<2>::Prepare(space, {C::SolidBodyCertificate::Analytic(37, 23,
                                                                                               G::AnalyticRegion::Box(2, Point(5.155, 10, 0), frame))});
        }
        Point Bary(I cell) const
        {
            Point first = Point::Zero();
            double volume = 0;
            const Gauss rule;
            const double half = .5 * physical.side[size_t(cell)];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                {
                    const Point point = physical.centers[size_t(cell)] + half * physical.axes * Point(rule.x[i], rule.x[j], 0);
                    const double weight = half * half * rule.w[i] * rule.w[j] * point[1];
                    first += weight * point;
                    volume += weight;
                }
            return first / volume;
        }
        Vector Moments(I cell, const std::vector<Powers> &orders) const
        {
            Vector result = Vector::Zero(orders.size());
            double volume = 0;
            const double half = .5 * physical.side[size_t(cell)];
            const Gauss rule;
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                {
                    const Point local(rule.x[i], rule.x[j], 0);
                    const Point point = physical.centers[size_t(cell)] + half * physical.axes * local;
                    const double weight = half * half * rule.w[i] * rule.w[j] * point[1];
                    volume += weight;
                    for (I mode = 0; mode < result.size(); ++mode)
                        result[mode] += weight * Monomial(orders[size_t(mode)], local);
                }
            return result / volume;
        }
    };
    F::FiniteVolumePlan Metrics(const Fixture &fixture)
    {
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = 6;
        options.axisymmetric = true;
        options.facePenaltyDistances = true;
        options.cellQuadratures.push_back({6, true, true, true});
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(fixture.space, fixture.solid, options);
        CHECK(metrics.NumCell() == fixture.physical.owned);
        CHECK(metrics.NumCellProc() == I(fixture.cellToLeaf.size()));
        for (I leaf = 0; leaf < I(fixture.leafToCell.size()); ++leaf)
            CHECK(metrics.CartesianNumbering().LeafToCell(leaf) == fixture.leafToCell[size_t(leaf)]);
        return metrics;
    }
    F::ReconstructionSettings Settings(int degree)
    {
        F::ReconstructionSettings settings;
        settings.maxOrder = degree;
        settings.intOrder = 6;
        settings.jacobiRelax = .73;
        settings.functional.dirWeightScheme = F::ReconstructionFunctionalSettings::DirectionalWeight::ManualDirWeight;
        settings.functional.manualDirWeights = {1, .7, .25, .08};
        settings.boundaryDerivativeWeights = {.8, .2, .05, .01};
        settings.bcWeight = 1.2;
        settings.boundaryZoneWeights[23] = {.6, .3, .07, .02};
        return settings;
    }
    double BoundaryValue(const Point &p, int component)
    {
        return 2 + .2 * component + (.3 + .01 * component) * p[0] - .2 * p[1] + .07 * p[0] * p[1];
    }
    void Check(const Fixture &fixture, const R::Array<double> &actual, const Matrix &expected, double tolerance = 3e-9)
    {
        const auto got = Read(actual);
        REQUIRE(got.rows() == expected.rows());
        REQUIRE(got.cols() == expected.cols());
        for (I cell = 0; cell < got.rows(); ++cell)
            for (I column = 0; column < got.cols(); ++column)
                if (fixture.active[size_t(cell)])
                    CHECK(got(cell, column) == doctest::Approx(expected(cell, column)).epsilon(tolerance).scale(1));
                else
                    CHECK(got(cell, column) == Sentinel);
    }
    struct FaceOperator
    {
        I other;
        Matrix coupling, injection;
        Vector mean;
    };
    struct CellOperator
    {
        Matrix matrix, inverse;
        std::vector<FaceOperator> faces;
    };
    std::vector<CellOperator> Operators(const Fixture &fixture, const F::ReconstructionSettings &settings)
    {
        const auto &g = fixture.physical;
        const auto orders = Orders(settings.maxOrder);
        const I modes = I(orders.size()) - 1;
        const Gauss rule;
        std::vector<CellOperator> result(size_t(g.owned));
        for (I cell = 0; cell < g.owned; ++cell)
        {
            auto &op = result[size_t(cell)];
            op.matrix = op.inverse = Matrix::Zero(modes, modes);
            if (!fixture.active[size_t(cell)])
                continue;
            const double half = .5 * g.side[size_t(cell)];
            const auto ownMoments = fixture.Moments(cell, orders);
            for (const auto &face : g.cells[size_t(cell)])
            {
                const bool boundary = face.other == DNDS::UnInitIndex;
                const auto otherMoments = boundary ? ownMoments : fixture.Moments(face.other, orders);
                const double otherHalf = boundary ? half : .5 * g.side[size_t(face.other)];
                const double distance = boundary ? std::abs(2 * (face.center - fixture.Bary(cell)).dot(face.normal)) : (fixture.Bary(face.other) - fixture.Bary(cell)).norm();
                double length = distance;
                const auto box = [&](I material)
                {
                    Point extent = (fixture.Bary(material) - g.centers[size_t(material)]).cwiseAbs();
                    for (int axis = 0; axis < 2; ++axis)
                        extent += .5 * g.side[size_t(material)] * g.axes.col(axis).cwiseAbs();
                    return extent;
                };
                if (settings.functional.scaleType == F::ReconstructionFunctionalSettings::LengthScale::MeanAACBB)
                {
                    const Point extent = boundary ? box(cell) : Point(.5 * (box(cell) + box(face.other)));
                    length = std::sqrt(extent.head<2>().squaredNorm() / 2);
                }
                if (settings.functional.scaleType == F::ReconstructionFunctionalSettings::LengthScale::CellMax)
                    length = boundary ? box(cell).maxCoeff() : std::max(box(cell).maxCoeff(), box(face.other).maxCoeff());
                FaceOperator block{face.other, Matrix::Zero(modes, modes), Matrix::Zero(modes, Components), Vector::Zero(modes)};
                const auto override = settings.boundaryZoneWeights.find(face.zone);
                const auto bc = override == settings.boundaryZoneWeights.end() ? settings.boundaryDerivativeWeights : override->second;
                for (int q = 0; q < 4; ++q)
                {
                    const Point point = face.center + .5 * face.area * rule.x[q] * g.axes.col(1 - face.side / 2);
                    const double weight = .5 * face.area * rule.w[q] * point[1];
                    const Point own = g.axes.transpose() * (point - g.centers[size_t(cell)]) / half;
                    const Point other = boundary ? own : Point(g.axes.transpose() * (point - g.centers[size_t(face.other)]) / otherHalf);
                    for (I derivative = 0; derivative < I(orders.size()); ++derivative)
                    {
                        const auto powers = orders[size_t(derivative)];
                        const int order = powers[0] + powers[1];
                        const double factor = settings.functional.manualDirWeights[size_t(order)] *
                                              std::pow(length * settings.functional.scaleMultiplier, order) * (boundary ? settings.bcWeight * bc[size_t(order)] : 1);
                        const double w = weight * factor * factor * Factorial(order) / (Factorial(powers[0]) * Factorial(powers[1]));
                        Vector left(modes), right(modes);
                        for (I mode = 0; mode < modes; ++mode)
                        {
                            left[mode] = Monomial(orders[size_t(mode + 1)], own, powers) / std::pow(half, order) - (derivative ? 0 : ownMoments[mode + 1]);
                            right[mode] = Monomial(orders[size_t(mode + 1)], other, powers) / std::pow(otherHalf, order) - (derivative ? 0 : otherMoments[mode + 1]);
                        }
                        op.matrix += w * left * left.transpose();
                        if (!boundary)
                            block.coupling += w * left * right.transpose();
                        if (!derivative)
                        {
                            block.mean += w * left;
                            if (boundary)
                                for (int c = 0; c < Components; ++c)
                                    block.injection.col(c) += w * left * BoundaryValue(point, c);
                        }
                    }
                }
                op.faces.push_back(std::move(block));
            }
            Eigen::JacobiSVD<Matrix> svd(op.matrix, Eigen::ComputeFullU | Eigen::ComputeFullV);
            REQUIRE(svd.info() == Eigen::Success);
            const auto singular = svd.singularValues();
            for (I mode = 0; mode < modes; ++mode)
                if (singular[mode] > settings.svdAbsoluteTolerance && singular[mode] > settings.svdTolerance * singular[0])
                    op.inverse += svd.matrixV().col(mode) * svd.matrixU().col(mode).transpose() / singular[mode];
        }
        return result;
    }
    void CheckOperators(int degree, bool rotated, bool holes, bool raw, bool packed,
                        F::ReconstructionFunctionalSettings::LengthScale length = F::ReconstructionFunctionalSettings::LengthScale::BaryDiff)
    {
        INFO("radial degree=", degree, ", rotated=", rotated, ", holes=", holes, ", raw=", raw, ", packed=", packed, ", length=", int(length));
        Fixture fixture(rotated ? D::SfcOrdering::Hilbert : D::SfcOrdering::Morton, true, rotated, holes);
        const auto metrics = Metrics(fixture);
        auto settings = Settings(degree);
        settings.functional.scaleType = length;
        settings.cacheDiffBase = !rotated;
        if (raw)
        {
            settings.storage.representation = "raw";
            settings.storage.inverseTriangle = true;
            if (packed)
                settings.storage.rawBPrecision = settings.storage.inversePrecision = "fp32";
        }
        const auto host = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, {}, {}, packed);
        const auto device = CartesianRadialTest::TestDevice();
        const auto resident = device == R::Device::Host() ? metrics : metrics.Placed(device, Context());
        F::ReconstructionResidencyOptions residency;
        residency.retainHostPayloads = false;
        const auto plan = device == R::Device::Host() ? host : host.Place(device, Context(), residency, &resident);
        const I modes = host.NRecDOF(), local = metrics.NumCellProc(), owned = metrics.NumCell();
        const auto reference = Operators(fixture, settings);
        uint64_t physicalBytes = 0, rootBytes = 0;
        for (const auto &table : plan.StorageReport().tables)
        {
            if (table.name == "Cartesian/referenceFaceBasis")
                physicalBytes += table.payloadBytes;
            if (table.name == "Cartesian/radialRootBasis")
                rootBytes += table.payloadBytes;
        }
        CHECK(physicalBytes == 12 * 4 * modes * (modes + 1) * sizeof(double));
        CHECK(rootBytes == (rotated ? physicalBytes : 0));
        Matrix means(local, Components), coefficients(local, modes * Components);
        for (I cell = 0; cell < local; ++cell)
            for (int component = 0; component < Components; ++component)
            {
                means(cell, component) = BoundaryValue(fixture.Bary(cell), component);
                for (I mode = 0; mode < modes; ++mode)
                    coefficients(cell, component * modes + mode) = .03 * std::sin(.7 * component + .31 * mode + fixture.physical.centers[size_t(cell)].sum());
                if (!fixture.active[size_t(cell)])
                {
                    means(cell, component) = std::numeric_limits<double>::quiet_NaN();
                    coefficients.row(cell).setConstant(std::numeric_limits<double>::quiet_NaN());
                }
            }
        auto mean = resident.BuildField(Components), input = plan.BuildCoefficients(Components), output = plan.BuildCoefficients(Components);
        Upload(mean, means);
        Upload(input, coefficients);

        // A point query must retain the radial basis flag on CPU and CUDA.
        // At the box center each nonconstant raw monomial is zero, leaving
        // only its independently integrated volume-weighted mean to subtract.
        for (I cell = 0; cell < owned; ++cell)
        {
            if (!fixture.active[size_t(cell)])
                continue;
            R::Array<I> ids(R::RowLayout::Dense(1, 1));
            {
                auto write = ids.Write();
                write.View()(0, 0) = cell;
            }
            R::Array<double> points(R::RowLayout::Dense(1, 3), device), values(R::RowLayout::Dense(1, Components), device);
            Upload(points, fixture.physical.centers[size_t(cell)].transpose());
            const auto selected = device == R::Device::Host() ? ids : ids.To(device, Context());
            plan.Evaluate(mean, input, selected, points, values);
            const auto actual = Read(values);
            const auto moments = fixture.Moments(cell, Orders(degree));
            for (int c = 0; c < Components; ++c)
            {
                const double expected = means(cell, c) - coefficients.row(cell).segment(c * modes, modes).dot(moments.tail(modes));
                CHECK(actual(0, c) == doctest::Approx(expected).epsilon(2e-12).scale(1));
            }
            break;
        }
        auto packet = host.BuildBoundaryValues(Components);
        {
            auto write = packet.values.Write();
            for (I q = 0; q < host.NumBoundaryQuadrature(); ++q)
                for (int c = 0; c < Components; ++c)
                    write.View()(q, c) = BoundaryValue(host.GetBoundaryQuadrature(q).point, c);
        }
        const auto boundary = device == R::Device::Host() ? packet : plan.PlaceBoundaryValues(packet);
        Matrix action = Matrix::Zero(owned, modes * Components), rhs = action, inverse = action, sweep = action;
        for (I cell = 0; cell < owned; ++cell)
        {
            if (!fixture.active[size_t(cell)])
                continue;
            const auto &op = reference[size_t(cell)];
            for (int c = 0; c < Components; ++c)
            {
                const Vector own = coefficients.block(cell, c * modes, 1, modes).transpose();
                Vector a = op.matrix * own, b = Vector::Zero(modes), neighbors = Vector::Zero(modes);
                for (const auto &face : op.faces)
                    if (face.other == DNDS::UnInitIndex)
                        b += face.injection.col(c) - face.mean * means(cell, c);
                    else
                    {
                        const Vector coupling = face.coupling * coefficients.block(face.other, c * modes, 1, modes).transpose();
                        a -= coupling;
                        neighbors += coupling;
                        b += face.mean * (means(face.other, c) - means(cell, c));
                    }
                action.block(cell, c * modes, 1, modes) = a.transpose();
                rhs.block(cell, c * modes, 1, modes) = b.transpose();
                inverse.block(cell, c * modes, 1, modes) = (op.inverse * own).transpose();
                sweep.block(cell, c * modes, 1, modes) = ((1 - settings.jacobiRelax) * own + settings.jacobiRelax * op.inverse * (b + neighbors)).transpose();
            }
        }
        const auto reset = [&]
        { Upload(output.Owned(), Matrix::Constant(owned, modes * Components, Sentinel)); };
        reset();
        plan.ApplyLinearOperator(input, output);
        Check(fixture, output.Owned(), action);
        reset();
        plan.BuildRightHandSide(mean, boundary, output);
        Check(fixture, output.Owned(), rhs);
        reset();
        plan.ApplyLocalPreconditioner(input, output);
        Check(fixture, output.Owned(), inverse);
        auto workspace = plan.BuildWorkspace(Components);
        for (auto kernel : {F::ReconstructionDeviceKernel::FP64, F::ReconstructionDeviceKernel::FP64Pipelined,
                            F::ReconstructionDeviceKernel::FP64V2, F::ReconstructionDeviceKernel::FP64V2SIMT, F::ReconstructionDeviceKernel::FP64V2MMA})
        {
            if (!plan.SupportsKernel(kernel))
                continue;
            INFO("radial kernel=", int(kernel));
            Upload(workspace.temporary.Owned(), Matrix::Constant(owned, modes * Components, Sentinel));
            R::EagerEngine engine(2);
            const auto stream = Stream(engine);
            plan.SubmitReconstructionIterTo(engine, stream, mean, input, workspace, boundary, F::ReconstructionRegion::All, kernel);
            engine.Synchronize();
            plan.CheckStatus(workspace);
            Check(fixture, workspace.temporary.Owned(), sweep, packed ? 2e-5 : 5e-9);
            // alpha=1 must bypass radial factorization and every poisoned neighbor.
            R::Array<double> alpha(R::RowLayout::Dense(owned, 1), device);
            Upload(alpha, Matrix::Constant(owned, 1, 1));
            auto target = plan.BuildCoefficients(Components);
            Matrix desired = Matrix::Constant(local, modes * Components, .17);
            Upload(target, desired);
            Upload(workspace.temporary.Owned(), Matrix::Constant(owned, modes * Components, Sentinel));
            const auto submitLimited = [&]
            {
                plan.SubmitReconstructionIterLimitedTo(engine, stream, mean, input, workspace, boundary, target, alpha, F::ReconstructionRegion::All, kernel);
                engine.Synchronize();
            };
            if (kernel == F::ReconstructionDeviceKernel::FP64V2SIMT && modes < 5)
            {
                // Forced V2 supports the ordinary P1 sweep. The limited P1
                // sweep requires the automatic V2 or generic FP64 selector.
                CHECK_THROWS(submitLimited());
                continue;
            }
            submitLimited();
            plan.CheckStatus(workspace);
            const Matrix limited = (1 - settings.jacobiRelax) * coefficients.topRows(owned) + settings.jacobiRelax * desired.topRows(owned);
            Check(fixture, workspace.temporary.Owned(), limited, packed ? 2e-5 : 5e-9);
        }
        // Omitting all numerical operators remains a valid sampling-only plan.
        const auto samplingOnly = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, {false, false, false, false, false});
        CHECK_FALSE(samplingOnly.Capabilities().sweeps);
        const F::CellPolynomialSampling sampler(metrics, samplingOnly, 6, degree);
        const auto samples = sampler.AcquireRead();
        samples.VisitTyped([&](const auto &view)
                           {
            for (I cell = 0; cell < owned; ++cell)
            {
                if (!fixture.active[size_t(cell)]) continue;
                Vector integral = Vector::Zero(modes);
                for (I q = view.quadrature.Begin(cell); q < view.quadrature.End(cell); ++q)
                {
                    const auto point = view.PreparePoint(cell, q);
                    for (I mode = 0; mode < modes; ++mode) integral[mode] += view.quadrature.GetWeight(q) * view.EvaluateAtPoint(cell, q, point, 0, int(mode));
                }
                CHECK(integral.norm() < 2e-12);
            } });
    }
}

TEST_CASE("Radial Cartesian physical operators match independent weighted quadrature")
{
    for (int degree = 1; degree <= 3; ++degree)
    {
        CheckOperators(degree, false, true, false, false);
        CheckOperators(degree, true, false, true, false);
        CheckOperators(degree, true, true, true, true);
    }
    CheckOperators(3, true, false, false, false, F::ReconstructionFunctionalSettings::LengthScale::MeanAACBB);
    CheckOperators(3, true, false, false, false, F::ReconstructionFunctionalSettings::LengthScale::CellMax);
}

TEST_CASE("Radial Cartesian metrics and all gradients preserve affine fields at the axis")
{
    for (bool rotated : {false, true})
    {
        Fixture fixture(rotated ? D::SfcOrdering::Hilbert : D::SfcOrdering::Morton, true, rotated, true);
        const auto metrics = Metrics(fixture);
        const auto read = metrics.AcquireRead();
        read.VisitTyped([&](const auto &view)
                        {
            if constexpr (std::is_same_v<std::decay_t<decltype(view)>, F::CartesianFiniteVolumeView<2>>)
                for (I cell = 0; cell < metrics.NumCell(); ++cell)
                {
                    const double h = fixture.physical.side[size_t(cell)], volume = h * h * fixture.physical.centers[size_t(cell)][1];
                    CHECK(view.GetCellVol(cell) == doctest::Approx(volume).epsilon(2e-13));
                    CHECK((view.GetCellBary(cell) - fixture.Bary(cell)).norm() < 2e-13);
                    CHECK(view.GetCellScale(cell) == h / 2);
                    CHECK(view.IsActive(cell) == bool(fixture.active[size_t(cell)]));
                    if (!view.IsActive(cell)) continue;
                    for (const auto &face : fixture.physical.cells[size_t(cell)])
                    {
                        CHECK(view.GetFaceArea(face.id) == doctest::Approx(face.area * face.center[1]).epsilon(2e-13).scale(1));
                        CHECK(view.GetFaceMeanNorm(face.id).norm() == doctest::Approx(1).epsilon(2e-13));
                        for (I q = view.FaceQuadratureBegin(face.id); q < view.FaceQuadratureEnd(face.id); ++q)
                            CHECK(view.GetFacePenaltyDistance(face.id, q) > 0);
                    }
                } });
        const auto device = CartesianRadialTest::TestDevice();
        const auto resident = device == R::Device::Host() ? metrics : metrics.Placed(device, Context());
        for (const auto method : {F::GradientMethod::GreenGauss, F::GradientMethod::LeastSquares, F::GradientMethod::GGMP})
        {
            const auto host = F::GradientPlan::Prepare(metrics, method);
            const auto plan = host.Placed(resident, Context());
            auto mean = resident.BuildField(1), gradient = resident.BuildField(2);
            Matrix values(metrics.NumCellProc(), 1), expected = Matrix::Zero(metrics.NumCell(), 2);
            for (I cell = 0; cell < values.rows(); ++cell)
                values(cell, 0) = fixture.active[size_t(cell)] ? 2 + .3 * fixture.Bary(cell)[0] - .7 * fixture.Bary(cell)[1] : std::numeric_limits<double>::quiet_NaN();
            for (I cell = 0; cell < expected.rows(); ++cell)
                expected.row(cell) << .3, -.7;
            Upload(mean, values);
            Upload(gradient.Owned(), Matrix::Constant(metrics.NumCell(), 2, Sentinel));
            auto packet = host.BuildBoundaryValues(1), boundary = plan.BuildBoundaryValues(1);
            {
                auto write = packet.Write();
                for (I q = 0; q < host.NumBoundaryQuadrature(); ++q)
                {
                    const auto point = host.GetBoundaryQuadrature(q).point;
                    write.View()(q, 0) = 2 + .3 * point[0] - .7 * point[1];
                }
            }
            boundary.CopyFrom(packet, Context()).Wait();
            plan.Evaluate(mean, boundary, gradient);
            Check(fixture, gradient.Owned(), expected, 3e-10);
        }
    }
}

TEST_CASE("Optional unstructured radial volume rules integrate radius exactly")
{
    // This is an independent U-baseline regression for the optional-rule bug:
    // order-one used radial cellVolume while higher orders omitted y entirely.
    auto mesh = G::OverlapTest::BuildNativeFixture(DNDS::MPIInfo(MPI_COMM_WORLD), true).mesh;
    const auto metrics = F::FiniteVolumePlan::ConstructMetrics(mesh, 6, true).WithCellQuadratures({{6, false, true, true}});
    const auto read = metrics.AcquireVolumeQuadratureRead(6);
    double volume = 0, radialMoment = 0;
    read.VisitTyped([&](const auto &view)
                    {
        for (I cell = 0; cell < view.ParentCount(); ++cell)
            for (I q = view.Begin(cell); q < view.End(cell); ++q)
            {
                volume += view.GetWeight(q);
                radialMoment += view.GetWeight(q) * view.GetPoint(q)[1];
            } });
    MPI_Allreduce(MPI_IN_PLACE, &volume, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &radialMoment, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    CHECK(volume == doctest::Approx(.5).epsilon(3e-13));
    CHECK(radialMoment == doctest::Approx(1. / 3).epsilon(3e-13));
}

namespace
{
    std::shared_ptr<G::UnstructuredMesh> RadialActiveBoxes(const Fixture &fixture)
    {
        // Construct genuine Quad4 cells with the same owned active boxes.
        // Geometry/topology construction is independent of CFV templates.
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        const auto node = [](I x, I y)
        { return x + 5 * y; };
        const auto read = fixture.space.Mesh().AcquireRead();
        const auto view = read.HostView();
        std::vector<std::vector<I>> cones, boundaries;
        std::vector<int> zones;
        const std::array<std::array<int, 2>, 4> edge{{{3, 0}, {1, 2}, {0, 1}, {2, 3}}};
        for (I cell = 0; cell < view.ownedCells; ++cell)
        {
            if (!fixture.leafActive[size_t(cell)])
                continue;
            const auto key = view.CellKey(cell);
            REQUIRE(key.level == 2);
            const I step = I(1) << (view.height - key.level);
            const I x = key.anchor[0] / step, y = key.anchor[1] / step;
            cones.push_back({node(x, y), node(x + 1, y), node(x + 1, y + 1), node(x, y + 1)});
            for (const auto &face : fixture.physical.cells[size_t(fixture.leafToCell[size_t(cell)])])
                if (face.other == DNDS::UnInitIndex)
                {
                    boundaries.push_back({cones.back()[size_t(edge[size_t(face.side)][0])],
                                          cones.back()[size_t(edge[size_t(face.side)][1])]});
                    zones.push_back(face.zone);
                }
        }
        const auto nodes = G::EntitySpace::CreateOwned(G::EntityKind::Node, mpi, mpi.rank == 0 ? 25 : 0);
        const auto cells = nodes.CreateSibling(G::EntityKind::Cell, I(cones.size()));
        const auto bnd = nodes.CreateSibling(G::EntityKind::Bnd, I(boundaries.size()));
        G::NativeMeshInput input{mpi, 2, cells, nodes, bnd, NativePeriodicFixtures::Rows(cones), NativePeriodicFixtures::Rows(boundaries),
                                 R::Array<double>(R::RowLayout::Dense(nodes.NumOwned(), 3)), R::Array<G::ElemInfo>(R::RowLayout::Dense(cells.NumOwned(), 1)),
                                 R::Array<G::ElemInfo>(R::RowLayout::Dense(bnd.NumOwned(), 1))};
        {
            auto coords = input.coordinates.Write();
            const auto &root = fixture.space.Mesh().Root();
            for (I id = 0; id < nodes.NumOwned(); ++id)
            {
                Point point(root.origin[0], root.origin[1], 0);
                point += root.side * fixture.physical.axes * Point(double(id % 5) / 4, double(id / 5) / 4, 0);
                for (int d = 0; d < 3; ++d)
                    coords.View()(id, d) = point[d];
            }
            auto cellInfo = input.cellInfo.Write(), boundaryInfo = input.boundaryInfo.Write();
            for (I cell = 0; cell < cells.NumOwned(); ++cell)
                cellInfo.View()(cell, 0) = {G::Elem::Quad4, G::INTERNAL_ZONE};
            for (I face = 0; face < bnd.NumOwned(); ++face)
                boundaryInfo.View()(face, 0) = {G::Elem::Line2, zones[size_t(face)]};
        }
        auto result = G::UnstructuredMesh::FromNative(mpi, G::ConstructNativeMesh(std::move(input)));
        result->PrepareNativeTopology();
        return result;
    }

    Matrix RadialRootToWorld(const Fixture &fixture, int degree, double worldScale)
    {
        // Expand powers of Q^T (x-center)/half into world monomials.
        // Subtracting each basis's radial mean preserves this linear map.
        const auto powers = Orders(degree);
        const I modes = I(powers.size()) - 1;
        const double half = fixture.space.Mesh().Root().side / 8;
        Matrix result = Matrix::Zero(modes, modes);
        for (I rootMode = 0; rootMode < modes; ++rootMode)
        {
            std::map<Powers, double> terms{{Powers{0, 0}, 1}};
            for (int rootAxis = 0; rootAxis < 2; ++rootAxis)
                for (int factor = 0; factor < powers[size_t(rootMode + 1)][rootAxis]; ++factor)
                {
                    std::map<Powers, double> next;
                    for (const auto &[power, value] : terms)
                        for (int worldAxis = 0; worldAxis < 2; ++worldAxis)
                        {
                            auto exponent = power;
                            ++exponent[worldAxis];
                            next[exponent] += value * worldScale / half * fixture.physical.axes(worldAxis, rootAxis);
                        }
                    terms = std::move(next);
                }
            for (I mode = 0; mode < modes; ++mode)
                if (const auto found = terms.find(powers[size_t(mode + 1)]); found != terms.end())
                    result(mode, rootMode) = found->second;
        }
        return result;
    }

    void RadialUnstructuredPair(int degree, bool rotated, bool holes)
    {
        INFO("radial real U pair degree=", degree, ", rotated=", rotated, ", holes=", holes);
        Fixture fixture(rotated ? D::SfcOrdering::Hilbert : D::SfcOrdering::Morton, false, rotated, holes);
        const auto tree = Metrics(fixture);
        const auto mesh = RadialActiveBoxes(fixture);
        const auto stored = F::FiniteVolumePlan::ConstructMetrics(mesh, 6, true);
        auto settings = Settings(degree);
        settings.SORInstead = false;
        const auto treeHost = F::VariationalReconstructionPlan::ConstructRecCoeff(tree, settings);
        const auto storedHost = F::VariationalReconstructionPlan::ConstructRecCoeff(stored, settings);
        const auto device = CartesianRadialTest::TestDevice();
        const auto residentA = device == R::Device::Host() ? tree : tree.Placed(device, Context());
        const auto residentB = device == R::Device::Host() ? stored : stored.Placed(device, Context());
        const auto a = device == R::Device::Host() ? treeHost : treeHost.Place(device, Context(), {}, &residentA);
        const auto b = device == R::Device::Host() ? storedHost : storedHost.Place(device, Context(), {}, &residentB);
        const I modes = a.NRecDOF();
        REQUIRE(modes == b.NRecDOF());
        std::vector<I> treeRows(size_t(stored.NumCell()));
        std::vector<Matrix> transforms;
        for (I cell = 0; cell < stored.NumCellProc(); ++cell)
        {
            transforms.push_back(RadialRootToWorld(fixture, degree, stored.GetCellScale(cell)));
            if (cell >= stored.NumCell())
                continue;
            const Point center = stored.GetCellCent(cell);
            const auto end = fixture.physical.centers.begin() + tree.NumCell();
            const auto found = std::find_if(fixture.physical.centers.begin(), end, [&](const Point &point)
                                            { return (point - center).norm() < 3e-12; });
            REQUIRE(found != end);
            const I row = I(found - fixture.physical.centers.begin());
            treeRows[size_t(cell)] = row;
            REQUIRE(fixture.active[size_t(row)]);
            CHECK(stored.GetCellVol(cell) == doctest::Approx(tree.GetCellVol(row)).epsilon(3e-12));
            CHECK((stored.GetCellBary(cell) - fixture.Bary(row)).norm() < 3e-12);
            REQUIRE(treeHost.GetCellInverseDiagnostics(row).rank == modes);
            REQUIRE(storedHost.GetCellInverseDiagnostics(cell).rank == modes);
        }
        const auto fillValues = [&](const F::FiniteVolumePlan &metrics, bool rootBasis, Matrix &means, Matrix &coefficients)
        {
            means.resize(metrics.NumCellProc(), Components);
            coefficients.resize(metrics.NumCellProc(), modes * Components);
            for (I cell = 0; cell < metrics.NumCellProc(); ++cell)
                for (int c = 0; c < Components; ++c)
                {
                    means(cell, c) = BoundaryValue(metrics.GetCellBary(cell), c);
                    for (I mode = 0; mode < modes; ++mode)
                        coefficients(cell, c * modes + mode) = .03 * std::sin(.7 * c + .31 * mode + metrics.GetCellCent(cell).sum());
                    if (!rootBasis)
                        coefficients.row(cell).segment(c * modes, modes) =
                            (coefficients.row(cell).segment(c * modes, modes) * transforms[size_t(cell)].transpose()).eval();
                    else if (!fixture.active[size_t(cell)])
                    {
                        means(cell, c) = std::numeric_limits<double>::quiet_NaN();
                        coefficients.row(cell).segment(c * modes, modes).setConstant(std::numeric_limits<double>::quiet_NaN());
                    }
                }
        };
        Matrix meansA, coeffA, meansB, coeffB;
        fillValues(tree, true, meansA, coeffA);
        fillValues(stored, false, meansB, coeffB);
        auto meanA = residentA.BuildField(Components), meanB = residentB.BuildField(Components);
        auto inputA = a.BuildCoefficients(Components), inputB = b.BuildCoefficients(Components);
        // Stored U raw linear/inverse wrappers are CPU-only; its supported
        // sweeps and gradients below remain genuinely paired on the device.
        auto hostMeanB = stored.BuildField(Components), hostInputB = storedHost.BuildCoefficients(Components);
        auto outputA = a.BuildCoefficients(Components), outputB = storedHost.BuildCoefficients(Components);
        auto rhsA = a.BuildCoefficients(Components), rhsB = storedHost.BuildCoefficients(Components);
        Upload(meanA, meansA);
        Upload(meanB, meansB);
        Upload(inputA, coeffA);
        Upload(inputB, coeffB);
        Upload(hostMeanB, meansB);
        Upload(hostInputB, coeffB);
        auto packetA = treeHost.BuildBoundaryValues(Components), packetB = storedHost.BuildBoundaryValues(Components);
        const auto fillBoundary = [](const auto &plan, auto &packet)
        {
            auto write = packet.values.Write();
            for (I q = 0; q < plan.NumBoundaryQuadrature(); ++q)
                for (int c = 0; c < Components; ++c)
                    write.View()(q, c) = BoundaryValue(plan.GetBoundaryQuadrature(q).point, c);
        };
        fillBoundary(treeHost, packetA);
        fillBoundary(storedHost, packetB);
        const auto boundaryA = device == R::Device::Host() ? packetA : a.PlaceBoundaryValues(packetA);
        const auto boundaryB = device == R::Device::Host() ? packetB : b.PlaceBoundaryValues(packetB);
        const auto compare = [&](const R::Array<double> &left, const R::Array<double> &right, bool coefficients)
        {
            const Matrix actual = Read(left), reference = Read(right);
            for (I cell = 0; cell < stored.NumCell(); ++cell)
                for (int c = 0; c < Components; ++c)
                {
                    Matrix map = transforms[size_t(cell)];
                    if (coefficients)
                        map = map.inverse().transpose().eval();
                    const Eigen::RowVectorXd expected = reference.row(cell).segment(c * modes, modes) * map;
                    CHECK((actual.row(treeRows[size_t(cell)]).segment(c * modes, modes) - expected).norm() < 4e-8 * std::max(1., expected.norm()));
                }
        };
        a.ApplyLinearOperator(inputA, outputA);
        storedHost.ApplyLinearOperator(hostInputB, outputB);
        compare(outputA.Owned(), outputB.Owned(), false);
        a.BuildRightHandSide(meanA, boundaryA, rhsA);
        storedHost.BuildRightHandSide(hostMeanB, packetB, rhsB);
        compare(rhsA.Owned(), rhsB.Owned(), false);
        a.ApplyLocalPreconditioner(rhsA, outputA);
        storedHost.ApplyLocalPreconditioner(rhsB, outputB);
        compare(outputA.Owned(), outputB.Owned(), true);
        auto workA = a.BuildWorkspace(Components), workB = b.BuildWorkspace(Components);
        a.DoReconstructionIterTo(meanA, inputA, workA, boundaryA);
        b.DoReconstructionIterTo(meanB, inputB, workB, boundaryB);
        compare(workA.temporary.Owned(), workB.temporary.Owned(), true);
        if (degree != 1)
            return;
        for (const auto method : {F::GradientMethod::GreenGauss, F::GradientMethod::LeastSquares, F::GradientMethod::GGMP})
        {
            const auto hostA = F::GradientPlan::Prepare(tree, method), hostB = F::GradientPlan::Prepare(stored, method);
            const auto gradientA = hostA.Placed(residentA, Context()), gradientB = hostB.Placed(residentB, Context());
            const auto affine = [](const Point &point, int c)
            { return 2 + .2 * c + (.3 + .01 * c) * point[0] - (.7 - .02 * c) * point[1]; };
            for (I cell = 0; cell < meansA.rows(); ++cell)
                for (int c = 0; c < Components; ++c)
                    meansA(cell, c) = fixture.active[size_t(cell)] ? affine(tree.GetCellBary(cell), c) : std::numeric_limits<double>::quiet_NaN();
            for (I cell = 0; cell < meansB.rows(); ++cell)
                for (int c = 0; c < Components; ++c)
                    meansB(cell, c) = affine(stored.GetCellBary(cell), c);
            Upload(meanA, meansA);
            Upload(meanB, meansB);
            auto physicalA = residentA.BuildField(2 * Components), physicalB = residentB.BuildField(2 * Components);
            const auto makeBoundary = [&](const auto &host, const auto &placed)
            {
                auto packet = host.BuildBoundaryValues(Components), result = placed.BuildBoundaryValues(Components);
                {
                    auto write = packet.Write();
                    for (I q = 0; q < host.NumBoundaryQuadrature(); ++q)
                        for (int c = 0; c < Components; ++c)
                            write.View()(q, c) = affine(host.GetBoundaryQuadrature(q).point, c);
                }
                result.CopyFrom(packet, Context()).Wait();
                return result;
            };
            const auto bcA = makeBoundary(hostA, gradientA), bcB = makeBoundary(hostB, gradientB);
            auto gwA = gradientA.BuildWorkspace(Components), gwB = gradientB.BuildWorkspace(Components);
            R::EagerEngine engine(2);
            const auto stream = Stream(engine);
            gradientA.Evaluate(engine, stream, meanA, bcA, physicalA, gwA);
            gradientB.Evaluate(engine, stream, meanB, bcB, physicalB, gwB);
            engine.Synchronize();
            gradientA.CheckStatus(gwA);
            gradientB.CheckStatus(gwB);
            const Matrix actual = Read(physicalA.Owned()), reference = Read(physicalB.Owned());
            for (I cell = 0; cell < stored.NumCell(); ++cell)
                for (int c = 0; c < Components; ++c)
                    for (int d = 0; d < 2; ++d)
                    {
                        const double expected = d == 0 ? .3 + .01 * c : -.7 + .02 * c;
                        CHECK(actual(treeRows[size_t(cell)], 2 * c + d) == doctest::Approx(expected).epsilon(3e-9).scale(1));
                        CHECK(reference(cell, 2 * c + d) == doctest::Approx(expected).epsilon(3e-9).scale(1));
                    }
        }
    }
}

TEST_CASE("Radial Cartesian and genuine unstructured operators agree in physical coordinates")
{
    for (int degree = 1; degree <= 3; ++degree)
    {
        RadialUnstructuredPair(degree, false, false);
        RadialUnstructuredPair(degree, true, true);
    }
}
