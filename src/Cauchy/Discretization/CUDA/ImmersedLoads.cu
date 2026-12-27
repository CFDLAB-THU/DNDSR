#include "Cauchy/Discretization/ImmersedLoadKernels.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"

namespace DNDS::Cauchy::WallLoad
{
    namespace
    {
        using Rows = Runtime::ArrayView<Partial, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
        __global__ void Integrate(Input input, Rows partials)
        {
            const index row = index(blockIdx.x) * blockDim.x + threadIdx.x;
            if (row >= partials.RowCount())
                return;
            Partial partial;
            for (index i = row; i < input.sites.size(); i += partials.RowCount())
                partial.Add(Evaluate(input, i));
            partials(row, 0) = partial;
        }
        __global__ void Finish(Rows partials)
        {
            Partial result;
            for (index i = 0; i < partials.RowCount(); ++i)
                result.Add(partials(i, 0));
            partials(0, 0) = result;
        }
        __global__ void EvaluateRows(Input input, Rows rows)
        {
            const index i = index(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < rows.RowCount())
                rows(i, 0) = Evaluate(input, i);
        }
    }
    Partial EvaluateDevice(Runtime::ExecutionContext where, const Input &input, OptionalRef<std::vector<Partial>> captured)
    {
        if (captured)
            captured->clear();
        if (!input.sites.size())
            return {};
        const auto n = captured ? input.sites.size() : std::min<index>(4096, input.sites.size());
        Runtime::Array<Partial> array(Runtime::RowLayout::Dense(n, 1), where.device);
        const auto stream = Runtime::CUDAStream(where);
        {
            auto write = array.Write(where);
            const auto rows = write.View<Runtime::FixedRows<1>>();
            if (captured)
                EvaluateRows<<<(n + 127) / 128, 128, 0, stream>>>(input, rows);
            else
                Integrate<<<(n + 127) / 128, 128, 0, stream>>>(input, rows);
            DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "physical wall integration launch failed");
            if (!captured)
            {
                Finish<<<1, 1, 0, stream>>>(rows);
                DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "physical wall reduction launch failed");
            }
            DNDS_check_throw_info(cudaStreamSynchronize(stream) == cudaSuccess, "physical wall observation failed");
        }
        if (captured)
        {
            const auto host = array.To(Runtime::Device::Host(), where);
            const auto read = host.Read();
            Partial total;
            captured->reserve(size_t(n));
            for (index i = 0; i < n; ++i)
            {
                captured->push_back(read.View()(i, 0));
                total.Add(captured->back());
            }
            return total;
        }
        const auto result = Runtime::Array<Partial>::FromStorage(Runtime::RowLayout::Dense(1, 1), array.Storage().Subspan(0, sizeof(Partial)));
        const auto host = result.To(Runtime::Device::Host(), where);
        return host.Read().View()(0, 0);
    }
}
