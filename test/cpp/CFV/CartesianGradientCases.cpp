#include "doctest.h"
#include "CartesianGradientFixture.hpp"
#include "CartesianReconstructionFixture.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include <limits>

namespace
{
    namespace P = CartesianGradientTest;
    namespace F = P::F;
    namespace R = P::R;
    namespace T = P::T;
    using I = P::I;
    using Matrix = P::Matrix;

    R::ExecutionContext Context()
    {
        const auto device = P::TestDevice();
        return device == R::Device::Host() ? R::ExecutionContext::Host() : R::ExecutionContext::CUDA(device.ordinal);
    }
    R::ExecutionStream Stream(R::EagerEngine &engine)
    {
        const auto device = P::TestDevice();
        return device == R::Device::Host() ? engine.CreateCPUStream() : engine.CreateStream(std::make_shared<R::CUDALauncher>(device.ordinal));
    }
    R::RowLayout Layout(T::D::SfcOrdering order, I width)
    {
        return order == T::D::SfcOrdering::Morton ? R::RowLayout::Dense(0, width, width + 3) : R::RowLayout::TiledColMajor(0, width, 16);
    }
    void Upload(R::Array<double> &array, const Matrix &values, I begin = 0)
    {
        R::Array<double> host(array.Layout());
        P::Fill(host, values, begin);
        array.CopyFrom(host, Context()).Wait();
    }
    void FillMean(const F::FiniteVolumePlan &metrics, F::FVField &mean, const Matrix &values)
    {
        Upload(mean.Owned(), values);
        metrics.BindHalo(mean).Begin(Context()).Wait();
    }
    F::FiniteVolumePlan Placed(const F::FiniteVolumePlan &metrics)
    {
        return P::TestDevice() == R::Device::Host() ? metrics : metrics.Placed(P::TestDevice(), Context());
    }

    template <int dim>
    void CheckOperators(T::D::SfcOrdering ordering, bool adaptive, unsigned level)
    {
        INFO("dimension=", dim, ", ordering=", int(ordering), ", adaptive=", adaptive, ", level=", level);
        const auto space = P::Space<dim>(ordering, adaptive, level);
        const auto geometry = P::MakeGeometry(space);
        if constexpr (dim == 3)
            if (adaptive)
            {
                I maximumFaces = 0;
                for (const auto &faces : geometry.cells)
                    maximumFaces = std::max(maximumFaces, I(faces.size()));
                maximumFaces = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Max>(maximumFaces, MPI_COMM_WORLD);
                CHECK(maximumFaces > 8);
            }
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(space));
        const auto resident = Placed(metrics);
        constexpr int components = 9;
        for (auto method : {F::GradientMethod::GreenGauss, F::GradientMethod::LeastSquares, F::GradientMethod::GGMP})
            for (bool weighted : {false, true})
            {
                if (weighted && method != F::GradientMethod::LeastSquares)
                    continue;
                const F::LeastSquaresWeights weights = weighted ? F::LeastSquaresWeights{1, -1} : F::LeastSquaresWeights{};
                // Removing one root side leaves full-rank Cartesian LS rows.
                const std::vector<int> excluded = weighted ? std::vector<int>{7} : std::vector<int>{};
                const auto host = F::GradientPlan::Prepare(metrics, method, 1e-13, {}, weights, excluded);
                CHECK(host.IsCartesian());
                CHECK(host.Metrics().Space().Same(metrics.Space()));
                const auto plan = host.Placed(resident, Context());
                const auto operators = P::Assemble(geometry, method, weights, 1e-13, excluded);
                for (const auto &op : operators)
                    CHECK(op.rank == dim);
                auto mean = resident.BuildField(Layout(ordering, components));
                auto raw = resident.BuildField(Layout(ordering, components * dim));
                auto limited = resident.BuildField(Layout(ordering, components * dim));
                auto packet = host.BuildBoundaryValues(components);
                auto boundary = plan.BuildBoundaryValues(components);
                auto work = plan.BuildWorkspace(components);
                for (bool affine : {true, false})
                {
                    const auto means = P::Means(geometry, components, affine);
                    FillMean(resident, mean, means);
                    P::FillBoundary(geometry, host, packet, components, affine, excluded);
                    boundary.CopyFrom(packet, Context()).Wait();
                    const auto expected = P::Evaluate(geometry, operators, means, components, affine);
                    plan.Evaluate(mean, boundary, raw);
                    P::Check(raw.Owned(), expected);
                    if (affine && (method != F::GradientMethod::GreenGauss || !adaptive))
                    {
                        Matrix exact(geometry.owned, components * dim);
                        for (I cell = 0; cell < exact.rows(); ++cell)
                            for (int c = 0; c < components; ++c)
                                exact.block(cell, c * dim, 1, dim) = P::Derivative(geometry.centers[size_t(cell)], c, true).head(dim).transpose();
                        P::Check(raw.Owned(), exact);
                    }
                    R::EagerEngine engine(2);
                    const auto stream = Stream(engine);
                    {
                        auto ghost = mean.Ghost().Write(Context());
                        plan.Evaluate(engine, stream, mean, boundary, raw, work, F::ReconstructionRegion::Core);
                    }
                    plan.Evaluate(engine, stream, mean, boundary, raw, work, F::ReconstructionRegion::HaloDependent);
                    engine.Synchronize();
                    P::Check(raw.Owned(), expected);
                    auto halo = resident.BindHalo(mean);
                    auto transfer = halo.Begin(Context());
                    plan.Evaluate(engine, stream, mean, boundary, raw, work, F::ReconstructionRegion::Core);
                    transfer.Wait();
                    plan.Evaluate(engine, stream, mean, boundary, raw, work, F::ReconstructionRegion::HaloDependent);
                    engine.Synchronize();
                    P::Check(raw.Owned(), expected);
                    plan.EvaluateBarth(engine, stream, mean, boundary, raw, limited, work);
                    engine.Synchronize();
                    P::Check(raw.Owned(), expected);
                    P::Check(limited.Owned(), P::Barth(geometry, means, expected));
                    const auto version = raw.Owned().Version();
                    CHECK_THROWS(plan.EvaluateBarth(engine, stream, mean, boundary, raw, raw, work));
                    CHECK(raw.Owned().Version() == version);
                    CHECK_THROWS(plan.Evaluate(engine, stream, mean, boundary, raw, work, F::ReconstructionRegion(-1)));
                    auto other = F::GradientPlan::Prepare(metrics, method, 1e-13, {}, weights, excluded).Placed(resident, Context());
                    CHECK_THROWS(other.Evaluate(engine, stream, mean, boundary, raw, work));
                }
                // A fresh sole plan owner may retire immediately after enqueue.
                const auto means = P::Means(geometry, components, false);
                auto fresh = std::make_unique<F::GradientPlan>(F::GradientPlan::Prepare(metrics, method, 1e-13, {}, weights, excluded).Placed(resident, Context()));
                auto freshWork = fresh->BuildWorkspace(components);
                R::EagerEngine engine(2);
                const auto stream = Stream(engine);
                fresh->Evaluate(engine, stream, mean, boundary, raw, freshWork);
                fresh.reset();
                engine.Synchronize();
                P::Check(raw.Owned(), P::Evaluate(geometry, operators, means, components, false));
            }
    }

    template <int dim>
    void CheckConversions(T::D::SfcOrdering order, bool adaptive, bool rotated = true, bool perturbed = false,
                          bool hostMetadataOnly = false)
    {
        const auto space = P::Space<dim>(order, adaptive, 2, 1, MPI_COMM_WORLD, rotated, perturbed);
        const auto geometry = P::MakeGeometry(space);
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(space));
        const auto resident = Placed(metrics);
        const auto gradientPlan = F::GradientPlan::Prepare(metrics).Placed(resident, Context());
        auto settings = CartesianReconstructionTest::Settings();
        settings.maxOrder = 3;
        F::ReconstructionCapabilities capability;
        capability.sweeps = capability.wbap = capability.linearSystem = capability.localPreconditioner = capability.inverseDiagnostics = false;
        const auto hostVR = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, capability);
        const auto vr = hostMetadataOnly || P::TestDevice() == R::Device::Host()
                            ? hostVR
                            : hostVR.Place(P::TestDevice(), Context(), {}, &resident);
        constexpr int components = 9;
        const I modes = vr.NRecDOF();
        const auto physical = P::InputGradients(geometry, components);
        auto gradient = resident.BuildField(Layout(order, components * dim));
        auto recovered = resident.BuildField(Layout(order, components * dim));
        auto coefficients = hostMetadataOnly ? resident.BuildField(Layout(order, components * modes))
                                             : vr.BuildCoefficients(components, Layout(order, components * modes));
        if (hostMetadataOnly)
        {
            // Conversion consumes reconstruction metadata, not placed reconstruction arrays.
            REQUIRE(vr.Device() == R::Device::Host());
            REQUIRE(gradientPlan.Device() == P::TestDevice());
            REQUIRE(coefficients.Owned().GetDevice() == P::TestDevice());
            REQUIRE(gradient.Owned().GetDevice() == P::TestDevice());
            REQUIRE(recovered.Owned().GetDevice() == P::TestDevice());
        }
        Upload(gradient.Owned(), physical);
        Matrix expected = Matrix::Zero(metrics.NumCellProc(), components * modes);
        for (I cell = 0; cell < expected.rows(); ++cell)
            for (int c = 0; c < components; ++c)
                expected.block(cell, c * modes, 1, dim) = .5 * geometry.side[size_t(cell)] *
                                                          physical.block(cell, c * dim, 1, dim) * geometry.axes.topLeftCorner(dim, dim);
        gradientPlan.ConvertToCoefficients(gradient, vr, coefficients);
        P::Check(coefficients.Owned(), expected.topRows(metrics.NumCell()));
        gradientPlan.ExtractLinearGradients(coefficients, vr, recovered);
        P::Check(recovered.Owned(), physical.topRows(metrics.NumCell()), perturbed ? 1e-14 : 2e-11);
        // Higher modes do not contaminate a projection of the linear part.
        Matrix withHigher = expected;
        for (I cell = 0; cell < expected.rows(); ++cell)
            for (int c = 0; c < components; ++c)
                for (I mode = dim; mode < modes; ++mode)
                    withHigher(cell, c * modes + mode) = 17 + .1 * c + .02 * mode;
        Upload(coefficients.Owned(), withHigher);
        R::EagerEngine engine(2);
        const auto stream = Stream(engine);
        gradientPlan.ExtractLinearGradients(engine, stream, coefficients, vr, recovered);
        engine.Synchronize();
        P::Check(recovered.Owned(), physical.topRows(metrics.NumCell()), perturbed ? 1e-14 : 2e-11);
        gradientPlan.SetLinearCoefficients(engine, stream, gradient, vr, coefficients, 2, 3);
        engine.Synchronize();
        withHigher.middleCols(2 * modes, 3 * modes) = expected.middleCols(2 * modes, 3 * modes);
        P::Check(coefficients.Owned(), withHigher.topRows(metrics.NumCell()));
        auto halo = hostMetadataOnly ? resident.BindHalo(coefficients) : vr.BindHalo(coefficients);
        halo.Begin(Context()).Wait();
        Upload(recovered.Owned(), Matrix::Constant(metrics.NumCell(), components * dim, -91.));
        gradientPlan.ExtractLinearGradients(engine, stream, coefficients, vr, recovered, true);
        engine.Synchronize();
        P::Check(recovered.Ghost(), physical.bottomRows(metrics.Cells().NumGhost()), perturbed ? 1e-14 : 2e-11);
        P::Check(recovered.Owned(), Matrix::Constant(metrics.NumCell(), components * dim, -91.));
        const auto version = coefficients.Owned().Version();
        CHECK_THROWS(gradientPlan.SetLinearCoefficients(engine, stream, gradient, vr, coefficients, components - 1, 2));
        CHECK(coefficients.Owned().Version() == version);
        gradientPlan.ConvertToCoefficients(engine, stream, gradient, vr, coefficients);
        engine.Synchronize();
        P::Check(coefficients.Owned(), expected.topRows(metrics.NumCell()));
    }

    void FillTransform(F::GradientFaceCharacteristicTransform &transform, const P::Geometry &g)
    {
        Matrix forward(g.faces, 9), inverse(g.faces, 9);
        for (I face = 0; face < g.faces; ++face)
        {
            const Eigen::Matrix3d a = P::Characteristic(face), b = a.inverse();
            for (int col = 0; col < 3; ++col)
                for (int row = 0; row < 3; ++row)
                {
                    forward(face, row + 3 * col) = a(row, col);
                    inverse(face, row + 3 * col) = b(row, col);
                }
        }
        if (transform.forward.GetDevice() == R::Device::Host())
        {
            P::Fill(transform.forward, forward);
            P::Fill(transform.inverse, inverse);
        }
        else
        {
            Upload(transform.forward, forward);
            Upload(transform.inverse, inverse);
        }
    }
    template <int dim>
    void CheckLimiter(T::D::SfcOrdering order, bool adaptive, int components, bool mirror)
    {
        INFO("limiter dimension=", dim, ", components=", components, ", mirror=", mirror);
        const auto space = P::Space<dim>(order, adaptive);
        const auto geometry = P::MakeGeometry(space);
        const std::vector<int> mirrors = mirror ? std::vector<int>{7, 9} : std::vector<int>{};
        F::FiniteVolumeMetricOptions options;
        options.wbapMirrorZones = mirrors;
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(space), options);
        const auto resident = Placed(metrics);
        const auto host = F::GradientPlan::Prepare(metrics);
        const auto plan = host.Placed(resident, Context());
        const auto values = P::InputGradients(geometry, components);
        auto input = resident.BuildField(Layout(order, components * dim)), output = resident.BuildField(Layout(order, components * dim));
        FillMean(resident, input, values);
        R::Array<double> activation(R::RowLayout::Dense(metrics.NumCell(), 1), P::TestDevice());
        Eigen::VectorXd selected(metrics.NumCell());
        for (I cell = 0; cell < selected.size(); ++cell)
            selected[cell] = cell % 3 ? .5 : .25;
        Upload(activation, selected);
        const std::vector<I> vectors = components >= 4 ? std::vector<I>{1} : std::vector<I>{};
        auto work = plan.BuildWorkspace(components, vectors, true);
        R::EagerEngine engine(2);
        const auto stream = Stream(engine);
        for (bool characteristics : {false, true})
        {
            if (characteristics && components < 5)
                continue;
            auto transform = host.BuildFaceTransform(characteristics ? 2 : 0, characteristics ? 3 : 0);
            if (characteristics)
            {
                FillTransform(transform, geometry);
                host.FinalizeFaceTransform(transform, true);
            }
            const auto deviceTransform = plan.PlaceFaceTransform(transform, Context());
            const auto expected = P::WBAP(geometry, values, mirrors, !vectors.empty(), characteristics, selected);
            plan.LimitWBAP3(input, output, vectors, std::cref(deviceTransform), F::ReconstructionRegion::All, std::cref(activation), .5, 3.25);
            P::Check(output.Owned(), expected, 8e-11);
            {
                auto ghost = input.Ghost().Write(Context());
                plan.LimitWBAP3(engine, stream, input, output, work, std::cref(deviceTransform), F::ReconstructionRegion::Core,
                                std::cref(activation), .5, 3.25);
            }
            plan.LimitWBAP3(engine, stream, input, output, work, std::cref(deviceTransform), F::ReconstructionRegion::HaloDependent,
                            std::cref(activation), .5, 3.25);
            engine.Synchronize();
            plan.CheckStatus(work);
            P::Check(output.Owned(), expected, 8e-11);
            auto queued = plan.BuildQueuedFaceTransform(characteristics ? 2 : 0, characteristics ? 3 : 0);
            if (characteristics)
                FillTransform(queued, geometry);
            plan.LimitWBAP3(engine, stream, input, output, work, std::cref(queued), F::ReconstructionRegion::All,
                            std::cref(activation), .5, 3.25);
            engine.Synchronize();
            plan.CheckStatus(work);
            P::Check(output.Owned(), expected, 8e-11);
            if (characteristics)
            {
                auto stale = deviceTransform;
                {
                    auto mutation = stale.forward.Write(Context());
                }
                CHECK_THROWS(plan.LimitWBAP3(engine, stream, input, output, work, std::cref(stale)));
            }
        }
        const auto version = output.Owned().Version();
        CHECK_THROWS(plan.LimitWBAP3(engine, stream, input, input, work));
        CHECK_THROWS(plan.LimitWBAP3(engine, stream, input, output, work, {}, F::ReconstructionRegion::All, {}, 0, -1));
        CHECK(output.Owned().Version() == version);
        CHECK_THROWS(plan.BuildWorkspace(components, {components}, true));
        auto untouched = plan.BuildWorkspace(components, vectors, true);
        plan.LimitWBAP3(engine, stream, input, output, untouched, {}, F::ReconstructionRegion::All, std::cref(activation), .5, 3.25);
        engine.Synchronize();
        plan.CheckStatus(untouched);
        P::Check(output.Owned(), P::WBAP(geometry, values, mirrors, !vectors.empty(), false, selected), 8e-11);
    }

    template <int dim>
    void CheckCutoffsAndStorage()
    {
        const auto space = P::Space<dim>(T::D::SfcOrdering::Morton, true, 2, 1, MPI_COMM_SELF);
        const auto geometry = P::MakeGeometry(space);
        const auto operators = P::Assemble(geometry, F::GradientMethod::LeastSquares);
        double ratio = 1;
        for (const auto &op : operators)
            ratio = std::min(ratio, op.singular.back() / op.singular.front());
        REQUIRE(ratio > .05);
        REQUIRE(ratio < .99);
        const double cutoff = .5 * (ratio + 1);
        for (double scale : {std::ldexp(1., -10), 1., 3.5, std::ldexp(1., 10)})
        {
            const auto scaled = P::Space<dim>(T::D::SfcOrdering::Morton, true, 2, scale, MPI_COMM_SELF);
            const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(scaled));
            CHECK_NOTHROW(F::GradientPlan::Prepare(metrics, F::GradientMethod::LeastSquares, .5 * ratio));
            CHECK_THROWS(F::GradientPlan::Prepare(metrics, F::GradientMethod::LeastSquares, cutoff));
            const auto g = P::MakeGeometry(scaled);
            const auto host = F::GradientPlan::Prepare(metrics, F::GradientMethod::GGMP, 1.01);
            const auto resident = Placed(metrics);
            const auto plan = host.Placed(resident, Context());
            auto mean = resident.BuildField(1), result = resident.BuildField(dim);
            FillMean(resident, mean, P::Means(g, 1, false));
            auto packet = host.BuildBoundaryValues(1);
            P::FillBoundary(g, host, packet, 1, false);
            auto boundary = packet.To(P::TestDevice(), Context());
            plan.Evaluate(mean, boundary, result);
            P::Check(result.Owned(), Matrix::Zero(g.owned, dim));
        }
        uint64_t bytes = 0;
        for (unsigned level : {2u, 3u})
        {
            const auto uniform = P::Space<dim>(T::D::SfcOrdering::Morton, false, level, 1, MPI_COMM_SELF);
            const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(uniform));
            const auto plan = F::GradientPlan::Prepare(metrics);
            uint64_t current = 0;
            bool signatures = false, weights = false;
            for (const auto &table : plan.StorageReport().tables)
            {
                if (table.name == "Cartesian/gradient/signatures")
                    signatures = true, current += table.payloadBytes;
                if (table.name == "Cartesian/gradient/weights")
                    weights = true, current += table.payloadBytes;
                CHECK(table.name != "Gradient/weights");
            }
            CHECK(signatures);
            CHECK(weights);
            CHECK(current > 0);
            if (level == 2)
                bytes = current;
            else
                CHECK(current == bytes);
        }
        const auto single = P::Space<dim>(T::D::SfcOrdering::Morton, false, 0);
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(single));
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        CHECK_THROWS(F::GradientPlan::Prepare(metrics, F::GradientMethod::LeastSquares,
                                              mpi.rank == 0 ? -1 : 1e-13));
        std::vector<int> excluded;
        for (int side = 0; side < 2 * dim; ++side)
            excluded.push_back(side + 7);
        CHECK_THROWS(F::GradientPlan::Prepare(metrics, F::GradientMethod::LeastSquares, 1e-13, {}, {}, excluded));
        // Only LS interprets extrapolated samples. Evaluate GG/GGMP with this
        // same all-sides list to prove that they consume the BC packet.
        const auto geometrySingle = P::MakeGeometry(single);
        const auto resident = Placed(metrics);
        const auto means = P::Means(geometrySingle, 2, true);
        auto mean = resident.BuildField(2), result = resident.BuildField(2 * dim);
        FillMean(resident, mean, means);
        for (auto method : {F::GradientMethod::GreenGauss, F::GradientMethod::GGMP})
        {
            const auto host = F::GradientPlan::Prepare(metrics, method, 1e-13, {}, {}, excluded);
            const auto plan = host.Placed(resident, Context());
            auto packet = host.BuildBoundaryValues(2);
            P::FillBoundary(geometrySingle, host, packet, 2, true);
            const auto boundary = packet.To(P::TestDevice(), Context());
            plan.Evaluate(mean, boundary, result);
            P::Check(result.Owned(), P::Evaluate(geometrySingle,
                                                 P::Assemble(geometrySingle, method, {}, 1e-13, excluded), means, 2, true));
        }
        CHECK_NOTHROW(F::GradientPlan::Prepare(metrics));
    }

    template <int dim>
    void CheckPlacementAndInputIdentity()
    {
        const auto space = P::Space<dim>(T::D::SfcOrdering::Morton, true);
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(space));
        const auto host = F::GradientPlan::Prepare(metrics);
        const auto resident = Placed(metrics);
        const auto plan = host.Placed(resident, Context());
        CHECK(plan.Metrics().Space().Same(metrics.Space()));

        F::FiniteVolumeMetricOptions mirrorPolicy;
        mirrorPolicy.wbapMirrorZones = {7};
        const auto changedPolicy = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(space), mirrorPolicy);
        const auto wrongPolicy = Placed(changedPolicy);
        // Even a same-device placement must reject a different mirror policy
        // instead of returning early based only on the device ordinal.
        CHECK_THROWS(plan.Placed(wrongPolicy, Context()));

        const auto otherSpace = P::Space<dim>(T::D::SfcOrdering::Morton, true);
        const auto otherMetrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(otherSpace));
        const auto wrongIdentity = Placed(otherMetrics);
        CHECK_THROWS(plan.Placed(wrongIdentity, Context()));
        auto mean = wrongIdentity.BuildField(2);
        auto result = resident.BuildField(2 * dim);
        const auto packet = plan.BuildBoundaryValues(2);
        const auto version = result.Owned().Version();
        CHECK_THROWS(plan.Evaluate(mean, packet, result));
        CHECK(result.Owned().Version() == version);

        CHECK_THROWS(F::GradientPlan::Prepare(metrics, F::GradientMethod(-1)));
        CHECK_THROWS(F::GradientPlan::Prepare(metrics, F::GradientMethod::LeastSquares,
                                              std::numeric_limits<double>::quiet_NaN()));
        CHECK_THROWS(F::GradientPlan::Prepare(metrics, F::GradientMethod::LeastSquares, 1e-13, {},
                                              F::LeastSquaresWeights{std::numeric_limits<double>::infinity(), -1}));
        CHECK_NOTHROW(F::GradientPlan::Prepare(metrics));
    }

    template <int dim>
    void CheckStickyDeviceFailure()
    {
        if (P::TestDevice() == R::Device::Host())
            return; // The CPU facade reports input errors directly, without device status.
        const auto space = P::Space<dim>(T::D::SfcOrdering::Morton, true, 2, 1, MPI_COMM_SELF);
        const auto geometry = P::MakeGeometry(space);
        const std::vector<int> mirrors{7, 9};
        F::FiniteVolumeMetricOptions options;
        options.wbapMirrorZones = mirrors;
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(P::G::MeshFacade(space), options);
        const auto resident = Placed(metrics);
        const auto plan = F::GradientPlan::Prepare(metrics).Placed(resident, Context());
        constexpr I components = 9;
        const std::vector<I> vectors{1};
        const auto values = P::InputGradients(geometry, int(components));
        auto input = resident.BuildField(components * dim), output = resident.BuildField(components * dim);
        FillMean(resident, input, values);
        REQUIRE(metrics.NumCell() > 0);
        const Matrix sentinel = Matrix::Constant(metrics.NumCell(), components * dim, -327.);
        R::Array<double> activation(R::RowLayout::Dense(metrics.NumCell(), 1), P::TestDevice());
        Matrix validActivation = Matrix::Ones(metrics.NumCell(), 1);
        const Eigen::VectorXd selected = validActivation.col(0);
        auto work = plan.BuildWorkspace(components, vectors, true);
        CHECK_NOTHROW(plan.CheckStatus(work)); // Runtime initializes new status storage to zero.
        const auto run = [&](F::GradientWorkspace &workspace,
                             F::GradientFaceCharacteristicTransformRef transform = {}, bool validate = false)
        {
            R::EagerEngine engine(2);
            const auto stream = Stream(engine);
            if (validate)
            {
                REQUIRE(transform.has_value());
                plan.SubmitValidateFaceTransform(engine, stream, transform->get(), workspace);
            }
            plan.LimitWBAP3(engine, stream, input, output, workspace, transform,
                            F::ReconstructionRegion::All, std::cref(activation), .5, 3.25);
            engine.Synchronize();
        };

        Upload(output.Owned(), sentinel);
        Matrix invalidActivation = validActivation;
        invalidActivation(0, 0) = std::numeric_limits<double>::quiet_NaN();
        Upload(activation, invalidActivation);
        run(work);
        CHECK_THROWS(plan.CheckStatus(work));
        P::Check(output.Owned(), sentinel, 0);
        // A valid producer does not erase the earlier validation failure.
        Upload(activation, validActivation);
        run(work);
        CHECK_THROWS(plan.CheckStatus(work));
        P::Check(output.Owned(), sentinel, 0);
        auto recovered = plan.BuildWorkspace(components, vectors, true);
        run(recovered);
        CHECK_NOTHROW(plan.CheckStatus(recovered));
        P::Check(output.Owned(), P::WBAP(geometry, values, mirrors, true, false, selected), 8e-11);

        // Optional matrix validation writes the same sticky status and must
        // precede the numerical leaf on its stream. Repairing matrix contents
        // alone must not re-enable that failed workspace.
        // Raw face numbering says nothing about numerical use. Select one
        // interior and one mirrored face from the independent geometry oracle;
        // unmirrored boundary matrices are deliberately not consumed.
        I interior = DNDS::UnInitIndex, mirrored = DNDS::UnInitIndex;
        for (const auto &faces : geometry.cells)
            for (const auto &face : faces)
                if (face.other != DNDS::UnInitIndex)
                    interior = face.id;
                else if (std::find(mirrors.begin(), mirrors.end(), face.zone) != mirrors.end())
                    mirrored = face.id;
        REQUIRE(interior != DNDS::UnInitIndex);
        REQUIRE(mirrored != DNDS::UnInitIndex);
        for (const I invalidFace : {interior, mirrored})
        {
            INFO("invalid consumed characteristic face=", invalidFace);
            auto transform = plan.BuildQueuedFaceTransform(2, 3);
            FillTransform(transform, geometry);
            auto invalidMatrix = transform.forward.To(R::Device::Host());
            {
                auto write = invalidMatrix.Write();
                write.View()(invalidFace, 0) = std::numeric_limits<double>::infinity();
            }
            transform.forward.CopyFrom(invalidMatrix, Context()).Wait();
            auto matrixWork = plan.BuildWorkspace(components, vectors, true);
            Upload(output.Owned(), sentinel);
            run(matrixWork, std::cref(transform), true);
            CHECK_THROWS(plan.CheckStatus(matrixWork));
            P::Check(output.Owned(), sentinel, 0);
            FillTransform(transform, geometry);
            run(matrixWork, std::cref(transform), true);
            CHECK_THROWS(plan.CheckStatus(matrixWork));
            P::Check(output.Owned(), sentinel, 0);
            auto matrixRecovered = plan.BuildWorkspace(components, vectors, true);
            run(matrixRecovered, std::cref(transform), true);
            CHECK_NOTHROW(plan.CheckStatus(matrixRecovered));
            P::Check(output.Owned(), P::WBAP(geometry, values, mirrors, true, true, selected), 8e-11);
        }
        P::Check(input.Owned(), values.topRows(metrics.NumCell()), 0);
    }
}

TEST_CASE("Cartesian gradients match independent physical GG LS GGMP and Barth assembly")
{
    for (auto ordering : {T::D::SfcOrdering::Morton, T::D::SfcOrdering::Hilbert})
        for (bool adaptive : {false, true})
        {
            CheckOperators<2>(ordering, adaptive, 2);
            CheckOperators<3>(ordering, adaptive, 2);
        }
    CheckOperators<2>(T::D::SfcOrdering::Hilbert, false, 0);
    CheckOperators<3>(T::D::SfcOrdering::Morton, false, 0);
}
TEST_CASE("Cartesian physical gradients convert root modal subsets and ghost rows")
{
    for (auto ordering : {T::D::SfcOrdering::Morton, T::D::SfcOrdering::Hilbert})
    {
        CheckConversions<2>(ordering, true);
        CheckConversions<3>(ordering, true);
    }
    CheckConversions<2>(T::D::SfcOrdering::Morton, false, false);
    CheckConversions<3>(T::D::SfcOrdering::Morton, false, false);
    CheckConversions<2>(T::D::SfcOrdering::Hilbert, true, true, true);
    CheckConversions<3>(T::D::SfcOrdering::Morton, true, true, true);
}
TEST_CASE("Cartesian CUDA gradient conversion accepts CPU reconstruction metadata")
{
    if (P::TestDevice() == R::Device::Host())
        return;
    for (auto ordering : {T::D::SfcOrdering::Morton, T::D::SfcOrdering::Hilbert})
    {
        CheckConversions<2>(ordering, true, true, false, true);
        CheckConversions<3>(ordering, true, true, false, true);
    }
}
TEST_CASE("Cartesian gradient WBAP preserves physical reflections characteristics and general widths")
{
    for (auto ordering : {T::D::SfcOrdering::Morton, T::D::SfcOrdering::Hilbert})
        for (bool mirror : {false, true})
        {
            CheckLimiter<2>(ordering, true, 9, mirror);
            CheckLimiter<3>(ordering, true, 9, mirror);
        }
    CheckLimiter<2>(T::D::SfcOrdering::Hilbert, true, 67, false);
    CheckLimiter<3>(T::D::SfcOrdering::Morton, false, 67, true);
    CheckLimiter<2>(T::D::SfcOrdering::Morton, false, 1, false);
}
TEST_CASE("Cartesian gradient cutoffs scale consistently and repeated cells share operator tables")
{
    CheckCutoffsAndStorage<2>();
    CheckCutoffsAndStorage<3>();
}
TEST_CASE("Cartesian gradient placement rejects incompatible publications and controls before mutation")
{
    CheckPlacementAndInputIdentity<2>();
    CheckPlacementAndInputIdentity<3>();
}
TEST_CASE("Cartesian device gradient validation remains sticky after repaired inputs until a fresh workspace")
{
    CheckStickyDeviceFailure<2>();
    CheckStickyDeviceFailure<3>();
}
