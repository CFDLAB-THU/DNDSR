#include "ImmersedColumns.hpp"
#include "Cauchy/Discretization/ImmersedColumnKernels.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"

namespace DNDS::Cauchy::CUDA
{
    namespace
    {
        constexpr int Threads = 128;
        // As in fitted columns, the two forced solves reuse five 48-point tiles.
        constexpr int MixedThreads = 21;
        unsigned Blocks(index n, int threads = Threads) { return unsigned(std::min<index>(65535, (n + threads - 1) / threads)); }
        template <bool Mixed>
        __global__ void Match(PerfectGas gas, ColumnInput<ImmersedColumn> columns, ColumnInput<WallModel::PointRow> points,
                              ColumnTable<const real> means, ColumnTable<real> matches,
                              const __grid_constant__ WallModel::MixedControls controls, ColumnTable<const real> gradients,
                              ImmersedStationSampling sampling)
        {
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < columns.RowCount(); i += index(blockDim.x) * gridDim.x)
                SelectImmersedStation<Mixed, Mixed ? MixedThreads : Threads>(gas, columns(i, 0), points, means, matches, controls, gradients, sampling);
        }
        __global__ void Pack(SpanView<const ImmersedPolynomialPoint> queries, ColumnTable<const real> state,
                             ColumnTable<const real> finalized, ColumnTable<real> out)
        {
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < queries.size(); i += index(blockDim.x) * gridDim.x)
                SampleImmersedPolynomial(i, queries[i], state, finalized, out);
        }
        __global__ void SumColumns(ColumnInput<ImmersedFluxRow> faces, ColumnInput<ImmersedFluxWeight> weights,
                                   ColumnTable<const real> matches, ColumnTable<const real> ghosts, ColumnTable<real> traces)
        {
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < faces.RowCount(); i += index(blockDim.x) * gridDim.x)
                SumImmersedFlux(faces(i, 0), weights, matches.RowCount(), matches, ghosts, traces);
        }
    }
    void PackImmersedSamples(Runtime::ExecutionContext context, SpanView<const ImmersedPolynomialPoint> queries,
                             ColumnTable<const real> state, ColumnTable<const real> finalized, ColumnTable<real> out)
    {
        Runtime::ValidateViewDevices(context.device, state, finalized, out);
        Runtime::CheckKernelArgumentBudget<decltype(queries), decltype(state), decltype(finalized), decltype(out)>();
        if (!queries.size())
            return;
        Pack<<<Blocks(queries.size()), Threads, 0, Runtime::CUDAStream(context)>>>(queries, state, finalized, out);
        const auto status = cudaGetLastError();
        DNDS_check_throw_info(status == cudaSuccess, std::string("immersed sampling launch failed: ") + cudaGetErrorString(status));
    }
    void EvaluateImmersedColumns(Runtime::ExecutionContext context, PerfectGas gas, ColumnInput<ImmersedColumn> columns,
                                 ColumnInput<WallModel::PointRow> points,
                                 ColumnTable<const real> means, ColumnTable<real> matches,
                                 WallModel::MixedControls controls, ColumnTable<const real> gradients, ImmersedStationSampling sampling)
    {
        Runtime::ValidateViewDevices(context.device, columns, points, means, matches, gradients);
        DNDS_check_throw_info(matches.Width() == 6 && matches.stride == 6 &&
                                  (!columns.RowCount() || means.Width() == 5),
                              "invalid immersed wall model operands");
        const auto stream = Runtime::CUDAStream(context);
        if (matches.RowCount())
            DNDS_check_throw_info(cudaMemsetAsync(matches.data, 0, matches.RowCount() * 6 * sizeof(real), stream) == cudaSuccess,
                                  "immersed wall station reset failed");
        Runtime::CheckKernelArgumentBudget<PerfectGas, decltype(columns), decltype(points), decltype(means), decltype(matches),
                                           decltype(controls), decltype(gradients), decltype(sampling)>();
        if (columns.RowCount())
        {
            if (controls.NeedsShortColumn())
                Match<true><<<Blocks(columns.RowCount(), MixedThreads), MixedThreads, 0, stream>>>(gas, columns, points, means, matches, controls, gradients, sampling);
            else
                Match<false><<<Blocks(columns.RowCount()), Threads, 0, stream>>>(gas, columns, points, means, matches, controls, {}, sampling);
        }
        const auto status = cudaGetLastError();
        DNDS_check_throw_info(status == cudaSuccess, std::string("immersed wall column launch failed: ") + cudaGetErrorString(status));
    }

    void ProjectImmersedFlux(Runtime::ExecutionContext context, ColumnInput<ImmersedFluxRow> faces, ColumnInput<ImmersedFluxWeight> weights,
                             ColumnTable<const real> matches, ColumnTable<const real> ghosts, ColumnTable<real> traces)
    {
        Runtime::ValidateViewDevices(context.device, faces, weights, matches, ghosts, traces);
        DNDS_check_throw_info(traces.Width() == ShiftedWall::Width, "invalid immersed wall trace width");
        Runtime::CheckKernelArgumentBudget<decltype(faces), decltype(weights), decltype(matches), decltype(ghosts), decltype(traces)>();
        if (faces.RowCount())
            SumColumns<<<Blocks(faces.RowCount()), Threads, 0, Runtime::CUDAStream(context)>>>(faces, weights, matches, ghosts, traces);
        const auto status = cudaGetLastError();
        DNDS_check_throw_info(status == cudaSuccess, std::string("immersed wall projection launch failed: ") + cudaGetErrorString(status));
    }
}
