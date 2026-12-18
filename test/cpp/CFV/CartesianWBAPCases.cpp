#include "doctest.h"
#include "CartesianWBAPFixture.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include <limits>

namespace
{
    namespace W = CartesianWBAPTest;
    namespace P = W::P;
    namespace F = W::F;
    namespace R = W::R;
    using I = DNDS::index;

    template <int dim>
    void CheckLimiter(int degree, W::T::D::SfcOrdering ordering, bool adaptive, bool mirrors,
                      I components = 7, bool useCharacteristics = true, unsigned uniformLevel = 1)
    {
        INFO("dim=", dim, ", degree=", degree, ", ordering=", int(ordering), ", adaptive=", adaptive,
             ", mirrors=", mirrors, ", components=", components, ", characteristics=", useCharacteristics);
        const auto device = W::TestDevice();
        const auto context = device == R::Device::Host() ? R::ExecutionContext::Host() : R::ExecutionContext::CUDA(device.ordinal);
        const auto space = W::T::Space<dim>(ordering, adaptive, adaptive || ordering == W::T::D::SfcOrdering::Hilbert, uniformLevel);
        const auto settings = W::Settings(degree);
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = settings.intOrder;
        if (mirrors)
            options.wbapMirrorZones = {7, 10};
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(W::G::MeshFacade(space), options);
        const auto host = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, W::Capabilities());
        const auto placedMetrics = device == R::Device::Host() ? metrics : metrics.Placed(device, context);
        F::ReconstructionResidencyOptions residency;
        residency.retainHostPayloads = false;
        const auto plan = device == R::Device::Host() ? host : host.Place(device, context, residency, &placedMetrics);
        const I modes = host.NRecDOF();
        const auto layout = ordering == W::T::D::SfcOrdering::Morton ? R::RowLayout::Dense(metrics.NumCell(), modes * components, modes * components + 7) : R::RowLayout::ColMajorWithPitch(metrics.NumCell(), modes * components, metrics.NumCellProc() + 3);
        auto reference = host.BuildCoefficients(components, layout);
        auto actual = plan.BuildCoefficients(components, layout);
        auto inspected = host.BuildCoefficients(components, layout);
        const std::vector<I> vectors = components == 7 ? std::vector<I>{1} : std::vector<I>{};
        auto work = plan.BuildWorkspace(components, layout, vectors);
        W::Fill(space, reference, degree);
        metrics.BindHalo(reference).Begin().Wait();
        actual.Owned().CopyFrom(reference.Owned(), context).Wait();
        actual.Ghost().CopyFrom(reference.Ghost(), context).Wait();
        std::optional<F::FaceCharacteristicTransform> hostTransform, transform;
        if (useCharacteristics)
        {
            hostTransform.emplace(host.BuildFaceTransform(1, 3));
            W::FillTransform(*hostTransform);
            host.FinalizeFaceTransform(*hostTransform, true);
            transform = device == R::Device::Host() ? *hostTransform : plan.PlaceFaceTransform(*hostTransform);
        }
        F::FaceCharacteristicTransformRef selected;
        if (transform)
            selected = std::cref(*transform);
        R::Array<double> indicator(R::RowLayout::Dense(metrics.NumCell(), 1));
        {
            auto write = indicator.Write();
            for (I row = 0; row < metrics.NumCell(); ++row)
                write.View()(row, 0) = std::array<double, 3>{.4, .5, .8}[size_t(row) % 3];
        }
        auto placedIndicator = indicator.To(device, context);
        const F::LimiterIndicatorRef activation = std::cref(placedIndicator);
        const auto check = [&](const Eigen::MatrixXd &expected)
        {
            inspected.Owned().CopyFrom(work.temporary.Owned(), context).Wait();
            P::CheckField(inspected, expected, 2e-10);
        };
        for (int order = degree; order >= 1; --order)
        {
            CAPTURE(order);
            const auto expected = W::Limit(space, settings, reference, order, options.wbapMirrorZones,
                                           vectors, hostTransform ? &*hostTransform : nullptr, &indicator, .5);
            plan.DoLimiterWBAP_3OrderTo(actual, work, order, selected, F::ReconstructionRegion::All, activation, .5);
            check(expected);
            {
                auto binding = plan.BindHalo(actual);
                auto transfer = binding.Begin(context);
                plan.DoLimiterWBAP_3OrderTo(actual, work, order, selected, F::ReconstructionRegion::Core, activation, .5);
                transfer.Wait();
            }
            plan.DoLimiterWBAP_3OrderTo(actual, work, order, selected, F::ReconstructionRegion::HaloDependent, activation, .5);
            check(expected);
            plan.CommitReconstruction(actual, work);
            inspected.Owned().CopyFrom(actual.Owned(), context).Wait();
            P::CheckField(inspected, expected, 2e-10);
            // Continue the reference from its independent result, not from the
            // output being checked. Each lower order sees updated donor modes.
            W::SetOwned(reference, expected);
            metrics.BindHalo(reference).Begin().Wait();
            plan.BindHalo(actual).Begin(context).Wait();
        }

        // No indicator selects all rows. Queue the ordinary public limiter
        // and commit, releasing the caller's temporary plan before completion.
        W::Fill(space, reference, degree);
        metrics.BindHalo(reference).Begin().Wait();
        actual.Owned().CopyFrom(reference.Owned(), context).Wait();
        actual.Ghost().CopyFrom(reference.Ghost(), context).Wait();
        const auto expected = W::Limit(space, settings, reference, degree, options.wbapMirrorZones,
                                       vectors, hostTransform ? &*hostTransform : nullptr);
        {
            R::EagerEngine engine;
            const auto stream = device == R::Device::Host() ? engine.CreateCPUStream() : engine.CreateStream(std::make_shared<R::CUDALauncher>(device.ordinal));
            auto owner = std::make_unique<F::VariationalReconstructionPlan>(plan);
            owner->SubmitLimiterWBAP_3OrderTo(engine, stream, actual, work, degree, selected);
            owner->SubmitCommitReconstruction(engine, stream, actual, work);
            owner.reset();
            engine.Synchronize();
            plan.CheckStatus(work);
        }
        inspected.Owned().CopyFrom(actual.Owned(), context).Wait();
        P::CheckField(inspected, expected, 2e-10);

        // A nonfinite activation is a numerical failure: the temporary may
        // be partially written, but no owned coefficient publication is legal.
        if (metrics.NumCell())
        {
            R::Array<double> preserved(actual.Owned().Layout());
            preserved.CopyFrom(actual.Owned(), context).Wait();
            {
                auto write = indicator.Write();
                write.View()(0, 0) = std::numeric_limits<double>::quiet_NaN();
            }
            placedIndicator.CopyFrom(indicator, context).Wait();
            CHECK_THROWS(plan.DoLimiterWBAP_3OrderTo(actual, work, degree, selected, F::ReconstructionRegion::All, activation, .5));
            CHECK_THROWS(plan.CommitReconstruction(actual, work));
            const auto after = actual.Owned().To(R::Device::Host(), context);
            const auto oldRead = preserved.Read(), newRead = after.Read();
            for (I row = 0; row < actual.Owned().RowCount(); ++row)
                for (I col = 0; col < modes * components; ++col)
                    CHECK(oldRead.View()(row, col) == newRead.View()(row, col));
        }
    }

    template <int dim>
    void CheckQueuedCharacteristics()
    {
        const auto device = W::TestDevice();
        const auto context = device == R::Device::Host() ? R::ExecutionContext::Host() : R::ExecutionContext::CUDA(device.ordinal);
        const auto space = W::T::Space<dim>(W::T::D::SfcOrdering::Hilbert, true, true);
        const auto settings = W::Settings(3);
        F::FiniteVolumeMetricOptions options;
        options.integrationOrder = settings.intOrder;
        options.wbapMirrorZones = {7, 10};
        const auto metrics = F::FiniteVolumePlan::ConstructMetrics(W::G::MeshFacade(space), options);
        const auto host = F::VariationalReconstructionPlan::ConstructRecCoeff(metrics, settings, W::Capabilities());
        const auto placedMetrics = device == R::Device::Host() ? metrics : metrics.Placed(device, context);
        const auto plan = device == R::Device::Host() ? host : host.Place(device, context, {}, &placedMetrics);
        auto coefficients = host.BuildCoefficients(7), actual = plan.BuildCoefficients(7), inspected = host.BuildCoefficients(7);
        auto work = plan.BuildWorkspace(7, {1});
        W::Fill(space, coefficients, 3);
        metrics.BindHalo(coefficients).Begin().Wait();
        actual.Owned().CopyFrom(coefficients.Owned(), context).Wait();
        actual.Ghost().CopyFrom(coefficients.Ghost(), context).Wait();
        auto referenceTransform = host.BuildFaceTransform(1, 3);
        W::FillTransform(referenceTransform);
        host.FinalizeFaceTransform(referenceTransform, true);
        auto queued = plan.BuildQueuedFaceTransform(1, 3);
        queued.forward.CopyFrom(referenceTransform.forward, context).Wait();
        queued.inverse.CopyFrom(referenceTransform.inverse, context).Wait();
        const auto expected = W::Limit(space, settings, coefficients, 3, options.wbapMirrorZones, {1}, &referenceTransform);
        {
            R::EagerEngine engine;
            const auto stream = device == R::Device::Host() ? engine.CreateCPUStream() : engine.CreateStream(std::make_shared<R::CUDALauncher>(device.ordinal));
            plan.SubmitValidateFaceTransform(engine, stream, queued, work);
            plan.SubmitLimiterWBAP_3OrderTo(engine, stream, actual, work, 3, std::cref(queued));
            plan.SubmitCommitReconstruction(engine, stream, actual, work);
            engine.Synchronize();
            plan.CheckStatus(work);
        }
        inspected.Owned().CopyFrom(actual.Owned(), context).Wait();
        P::CheckField(inspected, expected, 2e-10);
        CHECK_THROWS(plan.FinalizeFaceTransform(queued));
        CHECK_THROWS(plan.BuildFaceTransform(0, 65));

        // A finite but incorrect inverse passes field-finiteness checks. The
        // optional diagnostic must survive the following whole limiter and
        // prevent its otherwise finite temporary from being committed.
        R::Array<double> preserved(actual.Owned().Layout());
        preserved.CopyFrom(actual.Owned(), context).Wait();
        auto badInverse = referenceTransform.inverse.Clone();
        {
            auto write = badInverse.Write();
            for (I row = 0; row < badInverse.RowCount(); ++row)
                for (I col = 0; col < 9; ++col)
                    write.View()(row, col) *= 2;
        }
        queued.inverse.CopyFrom(badInverse, context).Wait();
        auto invalidWork = plan.BuildWorkspace(7, std::vector<I>{1});
        {
            R::EagerEngine engine;
            const auto stream = device == R::Device::Host() ? engine.CreateCPUStream() : engine.CreateStream(std::make_shared<R::CUDALauncher>(device.ordinal));
            plan.SubmitValidateFaceTransform(engine, stream, queued, invalidWork);
            plan.SubmitLimiterWBAP_3OrderTo(engine, stream, actual, invalidWork, 3, std::cref(queued));
            plan.SubmitCommitReconstruction(engine, stream, actual, invalidWork);
            engine.Synchronize();
        }
        if (metrics.NumFaceProc())
            CHECK_THROWS(plan.CheckStatus(invalidWork));
        inspected.Owned().CopyFrom(actual.Owned(), context).Wait();
        const auto oldRead = preserved.Read(), newRead = inspected.Owned().Read();
        for (I row = 0; row < metrics.NumCell(); ++row)
            for (I col = 0; col < actual.Owned().Layout().Width(); ++col)
                CHECK(oldRead.View()(row, col) == newRead.View()(row, col));
    }
}

TEST_CASE("Cartesian WBAP matches independent modal substitutions and scalar characteristic limiting")
{
    for (int degree : {1, 2, 3})
        for (auto ordering : {W::T::D::SfcOrdering::Morton, W::T::D::SfcOrdering::Hilbert})
            for (bool adaptive : {false, true})
                for (bool mirrors : {false, true})
                {
                    const bool characteristics = ordering == W::T::D::SfcOrdering::Hilbert;
                    CheckLimiter<2>(degree, ordering, adaptive, mirrors, 7, characteristics);
                    CheckLimiter<3>(degree, ordering, adaptive, mirrors, 7, characteristics);
                }
    CheckLimiter<3>(3, W::T::D::SfcOrdering::Hilbert, true, true, 67, false);
    CheckLimiter<2>(3, W::T::D::SfcOrdering::Morton, false, true, 7, false, 0);
    CheckLimiter<3>(3, W::T::D::SfcOrdering::Hilbert, false, true, 7, true, 0);
}

TEST_CASE("Cartesian WBAP consumes queued characteristic publications through the common interface")
{
    CheckQueuedCharacteristics<2>();
    CheckQueuedCharacteristics<3>();
}
