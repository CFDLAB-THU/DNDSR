#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"
#include "CartesianTaylorOracle.hpp"
#include "DNDS/Runtime/Array/Array.hpp"
#include <cuda_runtime.h>

namespace R = DNDS::Runtime;
namespace T = CartesianTaylorTest;
namespace M = DNDS::CFV::Math;

template <bool IdentityFrame, class Scalar = double>
__global__ void EvaluateCartesianBasis(R::ArrayView<const M::CartesianTaylorBasisParameters> parameters,
                                       R::ArrayView<double> output, T::Point world, T::Point center, double scale)
{
    const auto &basis = parameters(0, 0);
    const int row = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= basis.basis.size * basis.basis.size)
        return;
    const int derivative = row / basis.basis.size, mode = row % basis.basis.size;
    const auto point = basis.Point<IdentityFrame, Scalar>(world, center, scale);
    output(row, 0) = basis.Derivative<IdentityFrame>(derivative, mode, point);
    output(row, 1) = basis.Moment(mode);
    output(row, 2) = basis.RadialMoment(mode, .5, .5, {1, 0, 0});
    output(row, 3) = mode ? basis.ReconstructionDerivative<IdentityFrame>(derivative, mode - 1, point) : 0;
}

TEST_CASE("CUDA float identity bypass centers world coordinates before narrowing")
{
    const auto device = R::Device::CUDA(0);
    const auto stream = R::CreateCUDAStream(0);
    const auto context = R::ExecutionContext::CUDA(0, stream);
    const auto basis = M::MakeCartesianTaylorBasis(3, 3);
    R::Array<M::CartesianTaylorBasisParameters> host(R::RowLayout::Dense(1, 1));
    {
        auto write = host.Write();
        write.View()(0, 0) = basis;
    }
    auto parameters = host.To(device, context);
    R::Array<double> fast(R::RowLayout::Dense(400, 4), device), general(R::RowLayout::Dense(400, 4), device);
    const T::Point center{1.e8, -1.e8, 1.e8}, world{1.e8 + .125, -1.e8 - .0625, 1.e8 + .1875};
    {
        const auto read = parameters.Read(context);
        auto f = fast.Write(context), g = general.Write(context);
        EvaluateCartesianBasis<true, float><<<4, 128, 0, R::CUDAStream(context)>>>(read.View(), f.View(), world, center, .25);
        EvaluateCartesianBasis<false, float><<<4, 128, 0, R::CUDAStream(context)>>>(read.View(), g.View(), world, center, .25);
        REQUIRE(cudaGetLastError() == cudaSuccess);
        REQUIRE(cudaStreamSynchronize(R::CUDAStream(context)) == cudaSuccess);
    }
    const auto f = fast.To(R::Device::Host(), context), g = general.To(R::Device::Host(), context);
    const auto fr = f.Read(), gr = g.Read();
    for (int derivative = 0; derivative < 20; ++derivative)
        for (int mode = 0; mode < 20; ++mode)
        {
            const int row = 20 * derivative + mode;
            for (int column = 0; column < 4; ++column)
                CHECK(fr.View()(row, column) == gr.View()(row, column));
            const auto expected = T::WorldDerivative(DNDS::Geom::tGPoint::Identity(), basis.basis.orders[mode],
                                                     basis.basis.orders[derivative], world, center, .25);
            CHECK(fr.View()(row, 0) == doctest::Approx(expected).epsilon(2e-6).scale(1));
        }
}

TEST_CASE("CUDA Cartesian Taylor kernels preserve the independent physical polynomial oracle")
{
    int count = 0;
    REQUIRE(cudaGetDeviceCount(&count) == cudaSuccess);
    REQUIRE(count > 0);
    const auto device = R::Device::CUDA(0);
    const auto stream = R::CreateCUDAStream(0);
    const auto context = R::ExecutionContext::CUDA(0, stream);
    for (int dim : {2, 3})
        for (int degree : {1, 2, 3})
            for (int frame : {0, 1, 2})
            {
                const auto q = frame == 0 ? DNDS::Geom::tGPoint::Identity().eval() : T::Axes(dim, frame == 2);
                const auto basis = M::MakeCartesianTaylorBasis(dim, degree, q);
                R::Array<M::CartesianTaylorBasisParameters> host(R::RowLayout::Dense(1, 1));
                {
                    auto write = host.Write();
                    write.View()(0, 0) = basis;
                }
                auto placed = host.To(device, context);
                R::Array<double> output(R::RowLayout::Dense(basis.basis.size * basis.basis.size, 4), device);
                const T::Point center{32, -16, dim == 3 ? 8. : 0.};
                const double scale = .125;
                const T::Point world{32. + .31 * scale, -16. - .43 * scale, center[2] + (dim == 3 ? .23 * scale : 0)};
                {
                    const auto read = placed.Read(context);
                    auto write = output.Write(context);
                    if (frame == 0)
                        EvaluateCartesianBasis<true><<<4, 128, 0, R::CUDAStream(context)>>>(read.View(), write.View(), world, center, scale);
                    else
                        EvaluateCartesianBasis<false><<<4, 128, 0, R::CUDAStream(context)>>>(read.View(), write.View(), world, center, scale);
                    REQUIRE(cudaGetLastError() == cudaSuccess);
                    REQUIRE(cudaStreamSynchronize(R::CUDAStream(context)) == cudaSuccess);
                }
                const auto values = output.To(R::Device::Host(), context);
                const auto read = values.Read();
                for (int derivative = 0; derivative < basis.basis.size; ++derivative)
                    for (int mode = 0; mode < basis.basis.size; ++mode)
                    {
                        const int row = derivative * basis.basis.size + mode;
                        const double expected = T::WorldDerivative(q, basis.basis.orders[mode], basis.basis.orders[derivative], world, center, scale);
                        CHECK(read.View()(row, 0) == doctest::Approx(expected).epsilon(3e-12).scale(1));
                        CHECK(read.View()(row, 1) == basis.Moment(mode));
                        CHECK(read.View()(row, 2) == doctest::Approx(basis.RadialMoment(mode, .5, .5, {1, 0, 0})).epsilon(2e-14));
                        if (mode)
                            CHECK(read.View()(row, 3) == doctest::Approx(expected - (derivative ? 0 : basis.Moment(mode))).epsilon(3e-12).scale(1));
                    }
            }
}
