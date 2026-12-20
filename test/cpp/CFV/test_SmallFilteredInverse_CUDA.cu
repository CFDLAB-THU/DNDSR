#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "SmallFilteredInverseFixture.hpp"
#include "DNDS/Runtime/Array/Array.hpp"
#include <cuda_runtime.h>

namespace
{
    namespace T = SmallFilteredInverseTest;
    namespace R = DNDS::Runtime;
    __global__ void Invert(R::ArrayView<const T::Input> inputs, R::ArrayView<T::Result> outputs)
    {
        const auto row = DNDS::index(blockIdx.x * blockDim.x + threadIdx.x);
        if (row < inputs.RowCount())
            T::Evaluate(inputs(row, 0), outputs(row, 0));
    }
    void DeviceCheck(const std::vector<T::Sample> &samples)
    {
        const auto device = R::Device::CUDA(0);
        const auto stream = R::CreateCUDAStream(0);
        const auto context = R::ExecutionContext::CUDA(0, stream);
        R::Array<T::Input> host(R::RowLayout::Dense(DNDS::index(samples.size()), 1));
        {
            auto write = host.Write();
            for (size_t i = 0; i < samples.size(); ++i)
                write.View()(DNDS::index(i), 0) = samples[i].input;
        }
        const auto inputs = host.To(device, context);
        R::Array<T::Result> outputs(R::RowLayout::Dense(DNDS::index(samples.size()), 1), device);
        {
            const auto read = inputs.Read(context);
            auto write = outputs.Write(context);
            Invert<<<unsigned((samples.size() + 31) / 32), 32, 0, R::CUDAStream(context)>>>(read.View(), write.View());
            REQUIRE(cudaGetLastError() == cudaSuccess);
            REQUIRE(cudaStreamSynchronize(R::CUDAStream(context)) == cudaSuccess);
        }
        const auto downloaded = outputs.To(R::Device::Host(), context);
        const auto read = downloaded.Read();
        std::vector<T::Result> result(samples.size());
        for (size_t i = 0; i < samples.size(); ++i)
            result[i] = read.View()(DNDS::index(i), 0);
        T::Check(samples, result);
        const auto cpu = T::Host(samples);
        T::Check(samples, cpu);
        for (size_t i = 0; i < samples.size(); ++i)
        {
            INFO(samples[i].name);
            REQUIRE(result[i].success == cpu[i].success);
            if (!result[i].success)
                continue;
            CHECK(result[i].diagnostics.rank == cpu[i].diagnostics.rank);
            const Eigen::Map<const T::Matrix> a(result[i].values, samples[i].input.columns, samples[i].input.rows);
            const Eigen::Map<const T::Matrix> b(cpu[i].values, samples[i].input.columns, samples[i].input.rows);
            const double scale = b.cwiseAbs().maxCoeff();
            if (scale == 0)
                CHECK(a.cwiseAbs().maxCoeff() == 0);
            else
                CHECK(((a - b) / scale).cwiseAbs().maxCoeff() < samples[i].tolerance);
        }
    }
}
TEST_CASE("CUDA bounded filtered inverse matches independent spectra and CPU arithmetic")
{
    DeviceCheck(T::Matrices());
}
TEST_CASE("CUDA bounded filtered inverse rejects invalid unresolved and unrepresentable inputs")
{
    DeviceCheck(T::Failures());
}
