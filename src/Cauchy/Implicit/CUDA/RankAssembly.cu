#include "RankAssembly.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"

namespace DNDS::Cauchy::CUDA::Combined
{
    namespace
    {
        constexpr unsigned threads = 128;
        unsigned Grid(index n) { return unsigned(std::min<index>(65535, 1 + (n - 1) / threads)); }
        void Check() { DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "combined matrix launch failed"); }
        __global__ void ClearBlocks(MatrixWriteRows blocks)
        {
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < blocks.RowCount(); i += index(gridDim.x) * blockDim.x)
            {
                const auto row = blocks[i];
                for (index j = 0; j < row.size(); ++j)
                    row[j] = 0;
            }
        }
        __global__ void GatherCells(SpanView<const index> rows, bool apply, VectorReadRows u, VectorReadRows b,
                                    MatrixWriteRows means, MatrixWriteRows rhs, Flags<int> held, MatrixWriteRows diagonal)
        {
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < rows.size(); i += index(gridDim.x) * blockDim.x)
            {
                const index row = rows[i], n = means.Width();
                if (row < 0)
                    continue;
                held(row, 0) = !apply;
                for (index j = 0; j < n; ++j)
                {
                    means(row, j) = u(i, j);
                    rhs(row, j) = apply ? b(i, j) : 0;
                }
                if (!apply)
                    for (index j = 0; j < n * n; ++j)
                        diagonal(row, j) = real(j / n == j % n);
            }
        }
        __global__ void ScatterCells(SpanView<const index> rows, VectorReadRows x, MatrixWriteRows delta)
        {
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < rows.size(); i += index(gridDim.x) * blockDim.x)
                for (index j = 0; j < x.Width(); ++j)
                    delta(i, j) = rows[i] < 0 ? 0 : x(rows[i], j);
        }
        __global__ void ProjectHeld(Flags<const int> held, MatrixWriteRows x)
        {
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < x.RowCount(); i += index(gridDim.x) * blockDim.x)
                if (held(i, 0))
                    for (index j = 0; j < x.Width(); ++j)
                        x(i, j) = 0;
        }
        template <int N>
        struct Block
        {
            real data[N * N]{};
            __device__ real &operator()(int i, int j) { return data[i + N * j]; }
        };
        template <int N>
        __global__ void AddGroups(SpanView<const Group> rows, SpanView<const Sample> samples, const __grid_constant__ InterfacePhysics physics,
                                  real scale, VectorReadRows local, VectorReadRows remote, VectorReadRows radius,
                                  MatrixWriteRows diagonal, Blocks edges, Flags<int> error)
        {
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < rows.size(); i += index(gridDim.x) * blockDim.x)
                for (index k = rows[i].begin; k < rows[i].end; ++k)
                {
                    const auto &s = samples[k];
                    std::array<real, N> left{}, right{};
                    for (int j = 0; j < N; ++j)
                    {
                        left[j] = local(s.row, j);
                        right[j] = s.column < local.RowCount() ? local(s.column, j) : remote(s.column - local.RowCount(), j);
                    }
                    Block<N> own, other;
                    if (!s.metric.Evaluate<N>(physics, left, right, scale, radius(s.auxiliary, 0), radius(s.auxiliary, 1), own, other))
                    {
                        atomicOr(error.data, 1);
                        continue;
                    }
                    const auto edge = edges(s.row, s.slot);
                    for (int j = 0; j < N; ++j)
                        for (int l = 0; l < N; ++l)
                        {
                            const auto a = Algebra::DenseBlockEntry<N>(l, j, N, edges.rowMajorBlocks);
                            diagonal(s.row, a) += own(l, j);
                            edge[a] += other(l, j);
                        }
                }
        }
    }
    void Clear(Runtime::ExecutionContext ctx, Flags<int> flag, MatrixWriteRows blocks)
    {
        const auto stream = Runtime::CUDAStream(ctx);
        DNDS_check_throw_info(cudaMemsetAsync(flag.data, 0, sizeof(int), stream) == cudaSuccess, "combined status reset failed");
        if (!blocks.RowCount())
            return;
        // The rank owns the complete off-diagonal allocation. Clear its
        // directed and structural reverse entries once, independent of the
        // sparse numbering. Preserve padding in other physical layouts.
        if (blocks.kind == Runtime::RowLayoutKind::Table && blocks.stride == blocks.Width())
        {
            const auto bytes = size_t(blocks.RowCount()) * size_t(blocks.Width()) * sizeof(real);
            DNDS_check_throw_info(cudaMemsetAsync(blocks.data, 0, bytes, stream) == cudaSuccess, "combined matrix reset failed");
        }
        else
        {
            ClearBlocks<<<Grid(blocks.RowCount()), threads, 0, stream>>>(blocks);
            Check();
        }
    }
    void Gather(Runtime::ExecutionContext ctx, SpanView<const index> rows, bool apply, VectorReadRows u, VectorReadRows b,
                MatrixWriteRows means, MatrixWriteRows rhs, Flags<int> held, MatrixWriteRows diagonal)
    {
        if (!rows.size())
            return;
        GatherCells<<<Grid(rows.size()), threads, 0, Runtime::CUDAStream(ctx)>>>(rows, apply, u, b, means, rhs, held, diagonal);
        Check();
    }
    void Scatter(Runtime::ExecutionContext ctx, SpanView<const index> rows, VectorReadRows x, MatrixWriteRows delta)
    {
        if (!rows.size())
            return;
        ScatterCells<<<Grid(rows.size()), threads, 0, Runtime::CUDAStream(ctx)>>>(rows, x, delta);
        Check();
    }
    void Project(Runtime::ExecutionContext ctx, Flags<const int> held, MatrixWriteRows x)
    {
        if (!x.RowCount())
            return;
        ProjectHeld<<<Grid(x.RowCount()), threads, 0, Runtime::CUDAStream(ctx)>>>(held, x);
        Check();
    }
    void Accumulate(Runtime::ExecutionContext ctx, SpanView<const Group> rows, SpanView<const Sample> samples,
                    InterfacePhysics physics, real scale, VectorReadRows local, VectorReadRows remote, VectorReadRows radius,
                    MatrixWriteRows diagonal, Blocks edges, Flags<int> error)
    {
        if (!rows.size())
            return;
        const auto call = [&](auto n)
        {
            AddGroups<decltype(n)::value><<<Grid(rows.size()), threads, 0, Runtime::CUDAStream(ctx)>>>(
                rows, samples, physics, scale, local, remote, radius, diagonal, edges, error);
        };
        switch (local.Width())
        {
        case 4:
            call(std::integral_constant<int, 4>{});
            break;
        case 5:
            call(std::integral_constant<int, 5>{});
            break;
        case 6:
            call(std::integral_constant<int, 6>{});
            break;
        case 7:
            call(std::integral_constant<int, 7>{});
            break;
        default:
            DNDS_check_throw_info(false, "invalid coupled width");
        }
        Check();
    }
}
