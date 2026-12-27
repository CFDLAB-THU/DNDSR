#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "CFV/Operators/CUDA/DistributedInterfaceSamplingKernels.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include <cuda_runtime.h>
#include <climits>

namespace DNDS::CFV::CUDA
{
    namespace
    {
        constexpr int Threads = 128;
        struct IndexedBarycenter
        {
        };
        template <bool Gradient, class Geometry>
        __global__ void SampleRows(Detail::DirectDonorSamplingView request, Geometry geometry)
        {
            for (index iQuery = index(blockIdx.x) * blockDim.x + threadIdx.x;
                 iQuery < request.output.RowCount(); iQuery += index(gridDim.x) * blockDim.x)
            {
                const index iCell = request.cells(iQuery, 0);
                real offset[3]{};
                if constexpr (Gradient)
                {
                    if constexpr (std::is_same_v<Geometry, IndexedBarycenter>)
                    {
                        for (int d = 0; d < request.dimension; ++d)
                            offset[d] = request.points(iQuery, d) - request.cellBary(iCell, d);
                    }
                    else
                    {
                        const auto center = geometry.GetCellBary(iCell);
                        for (int d = 0; d < request.dimension; ++d)
                            offset[d] = request.points(iQuery, d) - center[d];
                    }
                }
                for (index j = 0; j < request.output.Width(); ++j)
                {
                    real value = request.means(iCell, j);
                    if constexpr (Gradient)
                        for (int d = 0; d < request.dimension; ++d)
                            value += request.gradients(iCell, j * request.dimension + d) *
                                     offset[d];
                    request.output(iQuery, j) = value;
                }
            }
        }
    }
    template <class Geometry>
    static void Launch(Runtime::ExecutionContext context, Detail::DirectDonorSamplingView request, const Geometry &geometry)
    {
        DNDS_check_throw_info(context.device.space == Runtime::MemorySpace::CUDA, "CUDA donor sampling requires a CUDA context");
        if constexpr (std::is_same_v<Geometry, IndexedBarycenter>)
        {
            request.ValidateDevice(context.device);
            DNDS_check_throw_info(!request.gradient || request.cellBary.RowCount() >= request.means.RowCount(), "CUDA donor barycenter extent differs");
        }
        else
        {
            geometry.ValidateDevice(context.device);
            Runtime::ValidateViewDevices(context.device, request.cells, request.means, request.output, request.points, request.gradients);
            DNDS_check_throw_info(request.gradient && geometry.NumCellProc() >= request.means.RowCount(), "CUDA Cartesian donor cell extent differs");
        }
        DNDS_check_throw_info(request.cells.RowCount() == request.output.RowCount() && request.means.Width() == request.output.Width() &&
                                  request.means.kind == Runtime::RowLayoutKind::Table && request.output.kind == Runtime::RowLayoutKind::Table,
                              "CUDA donor sampling shape or AoS layout differs");
        if (request.gradient)
            DNDS_check_throw_info(request.dimension >= 1 && request.dimension <= 3 && request.points.Width() == 3 &&
                                      request.points.RowCount() == request.output.RowCount() && request.gradients.RowCount() == request.means.RowCount() &&
                                      request.gradients.Width() == request.dimension * request.means.Width() &&
                                      request.gradients.kind == Runtime::RowLayoutKind::Table,
                                  "CUDA gradient donor sampling shape differs");
        Runtime::CheckKernelArgumentBudget<Detail::DirectDonorSamplingView, Geometry>();
        if (!request.output.RowCount())
            return;
        const unsigned blocks = unsigned(std::min<index>(INT_MAX, request.output.RowCount() / Threads + (request.output.RowCount() % Threads != 0)));
        const auto stream = ::DNDS::Runtime::CUDAStream(context);
        if (request.gradient)
            SampleRows<true><<<blocks, Threads, 0, stream>>>(request, geometry);
        else
            SampleRows<false><<<blocks, Threads, 0, stream>>>(request, geometry);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA direct donor sampling launch failed");
    }
    void EvaluateDirectDonors(Runtime::ExecutionContext context, Detail::DirectDonorSamplingView request)
    {
        Launch(context, request, IndexedBarycenter{});
    }
    template <int dim>
    void EvaluateDirectDonors(Runtime::ExecutionContext context, Detail::DirectDonorSamplingView request, const CartesianFiniteVolumeView<dim> &geometry)
    {
        Launch(context, request, geometry);
    }
    template void EvaluateDirectDonors(Runtime::ExecutionContext, Detail::DirectDonorSamplingView, const CartesianFiniteVolumeView<2> &);
    template void EvaluateDirectDonors(Runtime::ExecutionContext, Detail::DirectDonorSamplingView, const CartesianFiniteVolumeView<3> &);
}
