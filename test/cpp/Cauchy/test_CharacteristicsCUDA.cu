#include "doctest.h"
#include "CUDATestStream.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeCharacteristicKernels.hpp"
#include "Cauchy/Discretization/GradientCharacteristicAction.hpp"
#include "Cauchy/Physics/EquationSystem.hpp"
#include "Cauchy/Config/SimulationConfig.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"
#include "DNDS/Runtime/Execution/KernelViews.hpp"

namespace C = DNDS::Cauchy;
namespace K = C::CUDA;
namespace R = DNDS::Runtime;
using I = DNDS::index;
using DNDS::real;

namespace
{
    // A test-only export makes the consumer's inline preparation observable.
    // Production WBAP consumes this tuple locally, without a global face table.
    __global__ void ExportInlineCharacteristics(
        K::CharacteristicGeometry geometry,
        R::PairReadView<real, R::AccessBoundsChecks, R::TableRows> means,
        C::PerfectGas gas, K::CharacteristicOutput compact,
        R::ArrayView<DNDS::NumericalStatus, R::AccessBoundsChecks, R::FixedRows<1>> status,
        R::ArrayView<int, R::AccessBoundsChecks, R::FixedRows<1>> fallback,
        bool checkInverse)
    {
        const auto &stencil = geometry.stencil(0, 0);
        for (I face = I(blockIdx.x) * blockDim.x + threadIdx.x; face < status.RowCount(); face += I(gridDim.x) * blockDim.x)
        {
            for (int j = 0; j < C::CompactGradientCharacteristics::Width; ++j)
                compact(face, j) = 0;
            status(face, 0) = {};
            fallback(face, 0) = 0;
            if (stencil.routing(face, 0).auxiliaryFace == C::FaceRouting::Absent)
                continue;
            const auto result = C::PrepareCompactGradientFace(stencil, means, 0, face, gas, checkInverse);
            status(face, 0) = result.status.At(-1, face);
            if (!result)
                continue;
            fallback(face, 0) = result.value.value[14] == 0;
            for (int j = 0; j < C::CompactGradientCharacteristics::Width; ++j)
                compact(face, j) = result.value.value[j];
        }
    }

    template <class T, class F>
    R::Array<T> Table(I rows, I width, F fill)
    {
        R::Array<T> result(R::RowLayout::Dense(rows, width));
        auto write = result.Write();
        for (I iRow = 0; iRow < rows; ++iRow)
            for (I j = 0; j < width; ++j)
                write.View()(iRow, j) = fill(iRow, j);
        return result;
    }
}

TEST_CASE("CUDA analytic mean characteristics match CPU inverse and canonical periodic face frames")
{
    bool checkInverse = false;
    SUBCASE("default skips identity products") {}
    SUBCASE("opt-in identity fallback") { checkInverse = true; }
    const auto equation = C::EquationSystem::Resolve(C::EquationSettings{});
    const auto &gas = equation.Gas();
    const std::array<C::FlowState, 4> states{
        gas.Conservative({1., .4, .2, -.1, 1.}),
        gas.Conservative({2., -.3, .1, .2, 1.3}),
        gas.Conservative({1., 1e6, 0, 0, 1.}),
        gas.Conservative({.8, .2, -.4, .3, .9})};
    const std::array<C::Vector3, 4> normals{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {.6, .8, 0}}};
    const std::array<std::array<I, 2>, 5> parents{{{0, 1}, {3, 1}, {0, DNDS::UnInitIndex}, {2, DNDS::UnInitIndex}, {DNDS::UnInitIndex, DNDS::UnInitIndex}}};
    const std::array<real, 9> rotation{0, 1, 0, -1, 0, 0, 0, 0, 1};
    auto cells = Table<I>(5, 2, [&](I iFace, I side)
                          { return parents[iFace][side]; });
    auto routing = Table<C::FaceRouting>(5, 1, [](I iFace, I)
                                         {
        C::FaceRouting result;
        if (iFace < 4)
            result.auxiliaryFace = static_cast<C::LocalIndex>(iFace);
        return result; });
    auto codes = Table<uint8_t>(5, 1, [](I iFace, I)
                                { return uint8_t(iFace == 1 ? 1 : 0); });
    auto parameters = Table<DNDS::CFV::FacePeriodicParameters>(1, 1, [&](I, I)
                                                               {
        DNDS::CFV::FacePeriodicParameters result;
        result.generators.rotation[1].map() = Eigen::Map<const Eigen::Matrix3d>(rotation.data());
        result.rotatedGenerators = 1;
        return result; });
    auto faceMeanNorm = Table<real>(5, 3, [&](I iFace, I j)
                                    { return iFace < 4 ? normals[iFace][j] : 0.; });
    std::array<C::FlowCharacteristics, 5> expected{};
    {
        for (I iFace = 0; iFace < 4; ++iFace)
        {
            const auto left = states[parents[iFace][0]];
            auto right = parents[iFace][1] == DNDS::UnInitIndex ? left : states[parents[iFace][1]];
            if (iFace == 1)
            {
                const Eigen::Map<const Eigen::Matrix3d> rotationMap(rotation.data());
                Eigen::Vector3d momentum{right[1], right[2], right[3]};
                momentum = (rotationMap.transpose() * momentum).eval();
                for (int d = 0; d < 3; ++d)
                    right[1 + d] = momentum[d];
            }
            const auto analytic = C::TryPerfectGasCharacteristics(gas, left, right, normals[iFace], checkInverse);
            REQUIRE(bool(analytic));
            expected[iFace] = checkInverse ? analytic.value : equation.PrepareCharacteristics(left, right, normals[iFace]);
            CHECK(analytic.value.componentwiseFallback == expected[iFace].componentwiseFallback);
            for (int j = 0; j < 25; ++j)
            {
                CHECK(analytic.value.forward[j] == doctest::Approx(expected[iFace].forward[j]).epsilon(2e-10).scale(1));
                CHECK(analytic.value.inverse[j] == doctest::Approx(expected[iFace].inverse[j]).epsilon(2e-10).scale(1));
            }
        }
    }
    CHECK(expected[3].componentwiseFallback == checkInverse);
    for (int j = 0; j < 25; ++j)
        expected[4].forward[j] = expected[4].inverse[j] = (j % 6 == 0);
    const auto device = R::Device::CUDA(0);
    auto dc = cells.To(device);
    auto dr = routing.To(device);
    auto dp = parameters.To(device);
    auto dk = codes.To(device);
    auto df = faceMeanNorm.To(device);
    CauchyTest::NonDefaultCUDAStream nonDefaultStream;
    const auto context = nonDefaultStream.Context();
    const auto cellRead = dc.Read(context);
    const auto routeRead = dr.Read(context);
    const auto parameterRead = dp.Read(context);
    const auto codeRead = dk.Read(context);
    const auto faceRead = df.Read(context);
    C::FiniteVolumeStencilView view;
    view.topology.faceCells = {cellRead.View<R::RowLayout>(), {}};
    view.routing = routeRead.View<R::FixedRows<1, 1>>();
    view.metric.faceMeanNorm = faceRead.View<R::FixedRows<3>>();
    view.metric.periodic = {codeRead.View<R::FixedRows<1>>(), parameterRead.View<R::FixedRows<1>>()};
    const auto publication = R::MetadataBuffer<C::FiniteVolumeStencilView>({view}).CopyTo(device, context);
    for (const I width : {I(5), I(6), I(7)})
    {
        auto means = Table<real>(3, width, [&](I iCell, I j)
                                 { return j < 5 ? states[iCell][j] : 1e8; });
        auto ghosts = Table<real>(1, width, [&](I, I j)
                                  { return j < 5 ? states[3][j] : -1e8; });
        auto dm = means.To(device), dg = ghosts.To(device);
        R::Array<real> forward(R::RowLayout::Dense(5, 25), device), inverse(forward.Layout(), device);
        R::Array<real> compact(R::RowLayout::Dense(5, C::CompactGradientCharacteristics::Width), device);
        R::Array<DNDS::NumericalStatus> status(R::RowLayout::Dense(5, 1), device);
        R::Array<DNDS::NumericalStatus> inlineStatus(status.Layout(), device);
        R::Array<int> fallback(R::RowLayout::Dense(5, 1), device);
        R::Array<int> inlineFallback(fallback.Layout(), device);
        R::EagerEngine engine;
        const auto stream = engine.CreateStream(std::make_shared<R::CUDALauncher>(0));
        const auto submit = [&](const auto &geometryPublication)
        {
            R::SubmitArrays(engine, stream, [gas, geometryPublication, checkInverse](R::ExecutionContext c, auto u, auto g, auto l, auto r, auto errors, auto flags)
                            { K::PrepareFaceCharacteristicMatrices(c, {R::ProjectKernelView<R::FixedRows<1, 1>>(R::MetadataArrayView(geometryPublication, c.device))}, {u, g}, gas, l, r, errors, flags, checkInverse); }, R::ReadAs<R::TableRows>(dm), R::ReadAs<R::TableRows>(dg), R::WriteAs<R::TableRows>(forward), R::WriteAs<R::TableRows>(inverse), R::WriteAs<R::FixedRows<1>>(status), R::WriteAs<R::FixedRows<1>>(fallback));
            R::SubmitArrays(engine, stream, [gas, geometryPublication, checkInverse](R::ExecutionContext c, auto u, auto g, auto small, auto errors, auto flags)
                            {
                ExportInlineCharacteristics<<<1, 32, 0, R::CUDAStream(c)>>>({R::ProjectKernelView<R::FixedRows<1, 1>>(R::MetadataArrayView(geometryPublication, c.device))}, {u, g}, gas, small, errors, flags, checkInverse);
                DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "inline characteristic test export launch failed"); }, R::ReadAs<R::TableRows>(dm), R::ReadAs<R::TableRows>(dg), R::WriteAs<R::TableRows>(compact), R::WriteAs<R::FixedRows<1>>(inlineStatus), R::WriteAs<R::FixedRows<1>>(inlineFallback));
        };
        submit(publication);
        engine.Synchronize();
        {
            const auto l = forward.To(R::Device::Host()), r = inverse.To(R::Device::Host());
            const auto s = status.To(R::Device::Host());
            const auto f = fallback.To(R::Device::Host());
            const auto compactHost = compact.To(R::Device::Host());
            const auto small = compactHost.Read();
            const auto inlineErrorsHost = inlineStatus.To(R::Device::Host());
            const auto inlineFlagsHost = inlineFallback.To(R::Device::Host());
            const auto inlineErrors = inlineErrorsHost.Read();
            const auto inlineFlags = inlineFlagsHost.Read();
            const auto left = l.Read(), right = r.Read();
            const auto errors = s.Read();
            const auto flags = f.Read();
            for (I iFace = 0; iFace < 5; ++iFace)
            {
                REQUIRE(bool(errors.View()(iFace, 0)));
                REQUIRE(bool(inlineErrors.View()(iFace, 0)));
                CHECK(flags.View()(iFace, 0) == int(expected[iFace].componentwiseFallback));
                CHECK(inlineFlags.View()(iFace, 0) == int(iFace < 4 && expected[iFace].componentwiseFallback));
                for (I j = 0; j < 25; ++j)
                {
                    CHECK(left.View()(iFace, j) == doctest::Approx(expected[iFace].forward[j]).epsilon(2e-10).scale(1));
                    CHECK(right.View()(iFace, j) == doctest::Approx(expected[iFace].inverse[j]).epsilon(2e-10).scale(1));
                }
                const auto expectedCompact = iFace < 4
                                                 ? C::CompactGradientCharacteristics::Prepare(normals[iFace], expected[iFace])
                                                 : C::CompactGradientCharacteristics{};
                for (I j = 0; j < C::CompactGradientCharacteristics::Width; ++j)
                    CHECK(small.View()(iFace, j) == doctest::Approx(expectedCompact.value[j]).epsilon(2e-10).scale(1));
            }
        }
        // Invalid physics is not relabeled as a successful component fallback.
        if (width == 5)
        {
            means.Write().At(0, 0) = -1;
            dm.CopyFrom(means, stream.Context()).Wait();
            submit(publication);
            engine.Synchronize();
            const auto host = status.To(R::Device::Host());
            const auto inlineHost = inlineStatus.To(R::Device::Host());
            const auto read = host.Read();
            const auto inlineRead = inlineHost.Read();
            CHECK_FALSE(bool(read.View()(0, 0)));
            CHECK_FALSE(bool(inlineRead.View()(0, 0)));
            CHECK(bool(read.View()(4, 0)));
            CHECK(bool(inlineRead.View()(4, 0)));

            // A malformed canonical normal remains an input error in both
            // paths; appended scalars and inactive faces do not affect it.
            means.Write().At(0, 0) = states[0][0];
            dm.CopyFrom(means, stream.Context()).Wait();
            auto badNormals = Table<real>(5, 3, [&](I face, I j)
                                          { return face == 0 ? 2 * normals[0][j] : face < 4 ? normals[face][j]
                                                                                            : 0.; });
            auto badDeviceNormals = badNormals.To(device);
            const auto badNormalRead = badDeviceNormals.Read(context);
            auto badView = view;
            badView.metric.faceMeanNorm = badNormalRead.View<R::FixedRows<3>>();
            const auto badPublication = R::MetadataBuffer<C::FiniteVolumeStencilView>({badView}).CopyTo(device, context);
            submit(badPublication);
            engine.Synchronize();
            const auto badStatusHost = status.To(R::Device::Host());
            const auto badInlineStatusHost = inlineStatus.To(R::Device::Host());
            const auto badStatus = badStatusHost.Read();
            const auto badInlineStatus = badInlineStatusHost.Read();
            CHECK(badStatus.View()(0, 0).code == DNDS::NumericalError::InvalidInput);
            CHECK(badInlineStatus.View()(0, 0).code == DNDS::NumericalError::InvalidInput);
            CHECK(bool(badStatus.View()(4, 0)));
            CHECK(bool(badInlineStatus.View()(4, 0)));
        }
    }
}
