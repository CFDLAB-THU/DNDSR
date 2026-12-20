#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest.h"
#include "CFV/Plans/QuadratureLayout.hpp"
#include <cuda_runtime.h>
#include <cstdint>

namespace F = DNDS::CFV;
namespace R = DNDS::Runtime;
using I = DNDS::index;

template <class Layout>
__global__ void SampleQuadrature(Layout layout, F::TypedSampledScalarRows<const double, Layout> samples,
                                 R::ArrayView<I> counts, R::ArrayView<double> sums)
{
    const I row = I(blockIdx.x * blockDim.x + threadIdx.x);
    if (row == 0)
    {
        counts(layout.ParentCount(), 0) = layout.ParentCount();
        counts(layout.ParentCount(), 1) = layout.TotalSamples();
        counts(layout.ParentCount(), 2) = layout.Residency().ordinal;
    }
    if (row >= layout.ParentCount())
        return;
    counts(row, 0) = layout.Begin(row);
    counts(row, 1) = layout.End(row);
    counts(row, 2) = layout.RowSize(row);
    double sum = 0;
    for (I q = 0; q < samples.RowSize(row); ++q)
        sum += samples(row, q);
    sums(row, 0) = sum;
}

template <class Index>
void CheckArithmetic(I parents)
{
    constexpr I points = 9;
    const auto device = R::Device::CUDA(0);
    const auto stream = R::CreateCUDAStream(0);
    const auto context = R::ExecutionContext::CUDA(0, stream);
    const auto uniform = F::UniformQuadratureView<Index>::Create(parents, points, device);
    R::Array<Index> hostPrefix(R::RowLayout::Dense(parents + 1, 1));
    R::Array<double> hostSamples(R::RowLayout::Dense(parents * points, 1));
    {
        auto prefix = hostPrefix.Write();
        auto values = hostSamples.Write();
        for (I row = 0; row <= parents; ++row)
            prefix.View()(row, 0) = Index(row * points);
        for (I q = 0; q < parents * points; ++q)
            values.View()(q, 0) = double(q) * .25;
    }
    const auto prefix = hostPrefix.To(device, context);
    const auto samples = hostSamples.To(device, context);
    R::Array<I> uniformCounts(R::RowLayout::Dense(parents + 1, 3), device), storedCounts(R::RowLayout::Dense(parents + 1, 3), device);
    R::Array<double> uniformSums(R::RowLayout::Dense(parents, 1), device), storedSums(R::RowLayout::Dense(parents, 1), device);
    {
        const auto prefixRead = prefix.Read(context);
        const auto sampleRead = samples.Read(context);
        const auto stored = F::StoredPrefixQuadratureView<Index>::Create(prefixRead.View().data, parents + 1, device);
        auto uc = uniformCounts.Write(context), sc = storedCounts.Write(context);
        auto us = uniformSums.Write(context), ss = storedSums.Write(context);
        SampleQuadrature<<<1, 64, 0, R::CUDAStream(context)>>>(uniform, F::MakeSampledScalarRows(sampleRead.View().data, uniform, device), uc.View(), us.View());
        SampleQuadrature<<<1, 64, 0, R::CUDAStream(context)>>>(stored, F::MakeSampledScalarRows(sampleRead.View().data, stored, device), sc.View(), ss.View());
        REQUIRE(cudaGetLastError() == cudaSuccess);
        REQUIRE(cudaStreamSynchronize(R::CUDAStream(context)) == cudaSuccess);
    }
    const auto uc = uniformCounts.To(R::Device::Host(), context), sc = storedCounts.To(R::Device::Host(), context);
    const auto us = uniformSums.To(R::Device::Host(), context), ss = storedSums.To(R::Device::Host(), context);
    const auto ucr = uc.Read(), scr = sc.Read();
    const auto usr = us.Read(), ssr = ss.Read();
    for (I row = 0; row < parents; ++row)
    {
        CHECK(ucr.View()(row, 0) == row * points);
        CHECK(ucr.View()(row, 1) == (row + 1) * points);
        CHECK(ucr.View()(row, 2) == points);
        for (I col = 0; col < 3; ++col)
            CHECK(ucr.View()(row, col) == scr.View()(row, col));
        const double expected = points * (row * points + (points - 1) / 2.) * .25;
        CHECK(usr.View()(row, 0) == expected);
        CHECK(ssr.View()(row, 0) == expected);
    }
    for (const auto *read : {&ucr, &scr})
    {
        CHECK(read->View()(parents, 0) == parents);
        CHECK(read->View()(parents, 1) == parents * points);
        CHECK(read->View()(parents, 2) == 0);
    }
}

TEST_CASE("CUDA typed uniform and stored quadrature arithmetic agree for both index widths and empty parents")
{
    int count = 0;
    REQUIRE(cudaGetDeviceCount(&count) == cudaSuccess);
    REQUIRE(count > 0);
    CheckArithmetic<int32_t>(17);
    CheckArithmetic<int64_t>(17);
    CheckArithmetic<int32_t>(0);
    CheckArithmetic<int64_t>(0);
}

TEST_CASE("CUDA quadrature owners retain placed prefixes and uniform descriptors through launches")
{
    const auto device = R::Device::CUDA(0);
    const auto stream = R::CreateCUDAStream(0);
    const auto context = R::ExecutionContext::CUDA(0, stream);
    R::Array<F::LocalIndex> prefix(R::RowLayout::Dense(3, 1));
    {
        auto write = prefix.Write();
        write.View()(0, 0) = 0;
        write.View()(1, 0) = 2;
        write.View()(2, 0) = 4;
    }
    const F::QuadratureLayout stored(prefix);
    for (const auto &host : {stored, F::QuadratureLayout::Uniform(2, 2)})
    {
        auto placed = host.To(device, context);
        const auto access = placed.AcquireRead(context);
        placed = F::QuadratureLayout(); // Retained scope owns the old payload.
        R::Array<double> source(R::RowLayout::Dense(4, 1));
        {
            auto write = source.Write();
            for (I q = 0; q < 4; ++q)
                write.View()(q, 0) = double(q);
        }
        const auto input = source.To(device, context);
        R::Array<I> counts(R::RowLayout::Dense(3, 3), device);
        R::Array<double> sums(R::RowLayout::Dense(2, 1), device);
        {
            const auto read = input.Read(context);
            auto c = counts.Write(context);
            auto s = sums.Write(context);
            access.Visit([&](auto layout)
                         { SampleQuadrature<<<1, 32, 0, R::CUDAStream(context)>>>(layout, F::MakeSampledScalarRows(read.View().data, layout, device), c.View(), s.View()); });
            REQUIRE(cudaGetLastError() == cudaSuccess);
            REQUIRE(cudaStreamSynchronize(R::CUDAStream(context)) == cudaSuccess);
        }
        const auto hostSums = sums.To(R::Device::Host(), context);
        const auto result = hostSums.Read();
        CHECK(result.View()(0, 0) == 1);
        CHECK(result.View()(1, 0) == 5);
    }
}
