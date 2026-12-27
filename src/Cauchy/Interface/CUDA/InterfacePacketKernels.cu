#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "Cauchy/Interface/CUDA/InterfacePacketKernels.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include <cuda_runtime.h>
#include <climits>

namespace DNDS::Cauchy::CUDA
{
    namespace
    {
        constexpr int Threads = 128;
        unsigned Blocks(index rows)
        {
            return unsigned(std::min<index>(INT_MAX, rows / Threads + (rows % Threads != 0)));
        }
        struct DonorRow
        {
            PacketTable<real> values;
            index row;
            DNDS_DEVICE_CALLABLE real operator[](index j) const { return values(row, j); }
        };
        __global__ void CheckRows(AdmissibilityView policy, PacketScalar<const index> cells,
                                  PacketTable<const real> mean, PacketTable<real> values, PacketScalar<unsigned long long> counter)
        {
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < cells.RowCount(); i += index(gridDim.x) * blockDim.x)
            {
                if (policy.Admissible(DonorRow{values, i}))
                    continue;
                for (index j = 0; j < values.Width(); ++j)
                    values(i, j) = mean(cells(i, 0), j);
                atomicAdd(&counter(0, 0), 1ULL);
            }
        }
        __global__ void GatherShield(PacketScalar<real> values, PacketScalar<const index> cells, PacketTable<const real> turbulence)
        {
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < values.RowCount(); i += index(gridDim.x) * blockDim.x)
                values(i, 0) = cells.RowCount() ? turbulence(cells(i, 0), 1) : 1;
        }
        __global__ void ApplyShield(PacketScalar<const InterfacePacketRow> rows, PacketScalar<const real> values,
                                    PacketScalar<real> q, PacketScalar<real> f)
        {
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < values.RowCount(); i += index(gridDim.x) * blockDim.x)
            {
                const auto target = rows(i, 0);
                (target.faceCenter ? f : q)(target.row, 0) = values(i, 0);
            }
        }
        __global__ void PacketRows(InterfacePacketTableView request)
        {
            for (index iPoint = index(blockIdx.x) * blockDim.x + threadIdx.x;
                 iPoint < request.rows.RowCount(); iPoint += index(gridDim.x) * blockDim.x)
            {
                const auto row = request.rows(iPoint, 0);
                const auto destination = row.faceCenter ? request.faceCenters : request.quadrature;
                for (index j = 0; j < request.receiverComponents.size(); ++j)
                    destination(row.row, request.receiverComponents[j]) = request.values(iPoint, j);
                if (!request.rotation.donorActive && !request.rotation.receiverActive)
                    continue;
                for (const index first : request.vectorStarts)
                {
                    const auto rotated = request.rotation.Apply({destination(row.row, first), destination(row.row, first + 1), destination(row.row, first + 2)});
                    for (int d = 0; d < 3; ++d)
                        destination(row.row, first + d) = rotated[d];
                }
            }
        }
        __global__ void ValidateShields(Runtime::ArrayView<const BoundaryFaceRange, Runtime::AccessBoundsChecks, Runtime::FixedRows<1, 1>> ranges, PacketScalar<const real> q,
                                        PacketScalar<const real> f, PacketScalar<int> invalid)
        {
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < ranges.RowCount(); i += index(gridDim.x) * blockDim.x)
            {
                const auto range = ranges(i, 0);
                if (!range.interface)
                    continue;
                bool valid = f(i, 0) >= 0 && f(i, 0) <= 1;
                for (index j = 0; j < range.quadratureCount; ++j)
                {
                    const auto v = q(range.quadratureBegin + j, 0);
                    valid = valid && v >= 0 && v <= 1;
                }
                if (!valid)
                    atomicExch(&invalid(0, 0), 1);
            }
        }
    }
    void CheckShield(Runtime::ExecutionContext context, Runtime::ArrayView<const BoundaryFaceRange, Runtime::AccessBoundsChecks, Runtime::FixedRows<1, 1>> ranges, PacketScalar<const real> q,
                     PacketScalar<const real> f, PacketScalar<int> invalid)
    {
        Runtime::ValidateViewDevices(context.device, ranges, q, f, invalid);
        DNDS_check_throw_info(invalid.RowCount() == 1 && ranges.RowCount() == f.RowCount(), "CUDA shield check shape mismatch");
        const auto stream = Runtime::CUDAStream(context);
        DNDS_check_throw_info(cudaMemsetAsync(invalid.data, 0, sizeof(int), stream) == cudaSuccess, "CUDA shield status clear failed");
        Runtime::CheckKernelArgumentBudget<decltype(ranges), decltype(q), decltype(f), decltype(invalid)>();
        if (f.RowCount())
        {
            ValidateShields<<<Blocks(f.RowCount()), Threads, 0, stream>>>(ranges, q, f, invalid);
            DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA shield check failed");
        }
    }
    void ClearShield(Runtime::ExecutionContext context, PacketScalar<real> values)
    {
        values.ValidateDevice(context.device);
        if (values.RowCount())
            DNDS_check_throw_info(cudaMemsetAsync(values.data, 0xff, sizeof(real) * values.RowCount(), Runtime::CUDAStream(context)) == cudaSuccess,
                                  "failed to poison CUDA shield slots");
    }
    void CheckVolumeRows(Runtime::ExecutionContext context, AdmissibilityView policy, PacketScalar<const index> cells,
                         PacketTable<const real> mean, PacketTable<real> values, PacketScalar<unsigned long long> counter)
    {
        Runtime::ValidateViewDevices(context.device, cells, mean, values, counter);
        DNDS_check_throw_info(cells.RowCount() == values.RowCount() && mean.Width() == values.Width() &&
                                  policy.thermal.components == values.Width() && counter.RowCount() == 1 &&
                                  policy.thermal.speciesEnergies[0].empty() && policy.thermal.speciesEnergies[1].empty(),
                              "CUDA overset requires a complete perfect gas or ACM donor row");
        if (!cells.RowCount())
            return;
        Runtime::CheckKernelArgumentBudget<AdmissibilityView, decltype(cells), decltype(mean), decltype(values), decltype(counter)>();
        CheckRows<<<Blocks(values.RowCount()), Threads, 0, Runtime::CUDAStream(context)>>>(policy, cells, mean, values, counter);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA donor admissibility failed");
    }
    void SampleShield(Runtime::ExecutionContext context, PacketScalar<real> values, PacketScalar<const index> cells, PacketTable<const real> turbulence)
    {
        Runtime::ValidateViewDevices(context.device, values);
        if (turbulence.data || cells.RowCount())
        {
            Runtime::ValidateViewDevices(context.device, cells, turbulence);
            DNDS_check_throw_info(cells.RowCount() == values.RowCount() && turbulence.Width() >= 2, "CUDA shield donor shape differs");
        }
        if (!values.RowCount())
            return;
        Runtime::CheckKernelArgumentBudget<decltype(values), decltype(cells), decltype(turbulence)>();
        GatherShield<<<Blocks(values.RowCount()), Threads, 0, Runtime::CUDAStream(context)>>>(values, cells, turbulence);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA shield gather failed");
    }
    void ScatterShield(Runtime::ExecutionContext context, PacketScalar<const InterfacePacketRow> rows, PacketScalar<const real> values,
                       PacketScalar<real> q, PacketScalar<real> f)
    {
        Runtime::ValidateViewDevices(context.device, rows, values, q, f);
        DNDS_check_throw_info(rows.RowCount() == values.RowCount(), "CUDA shield mapping shape differs");
        if (!values.RowCount())
            return;
        Runtime::CheckKernelArgumentBudget<decltype(rows), decltype(values), decltype(q), decltype(f)>();
        ApplyShield<<<Blocks(values.RowCount()), Threads, 0, Runtime::CUDAStream(context)>>>(rows, values, q, f);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA shield scatter failed");
    }
    void FillInterfacePacket(Runtime::ExecutionContext context, InterfacePacketTableView request)
    {
        namespace R = Runtime;
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA, "CUDA interface packet requires CUDA execution");
        request.ValidateDevice(context.device);
        DNDS_check_throw_info(request.rows.RowCount() == request.values.RowCount() &&
                                  request.receiverComponents.size() == request.values.Width() &&
                                  request.quadrature.Width() == request.values.Width() && request.faceCenters.Width() == request.values.Width() &&
                                  request.values.kind == R::RowLayoutKind::Table && request.quadrature.kind == R::RowLayoutKind::Table && request.faceCenters.kind == R::RowLayoutKind::Table &&
                                  (!request.rows.RowCount() || (request.values.data != request.quadrature.data && request.values.data != request.faceCenters.data)) &&
                                  (!request.quadrature.RowCount() || !request.faceCenters.RowCount() || request.quadrature.data != request.faceCenters.data),
                              "CUDA interface packet requires disjoint complete AoS values");
        R::CheckKernelArgumentBudget<InterfacePacketTableView>();
        if (!request.rows.RowCount())
            return;
        const unsigned blocks = Blocks(request.rows.RowCount());
        PacketRows<<<blocks, Threads, 0, ::DNDS::Runtime::CUDAStream(context)>>>(request);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA interface packet launch failed");
    }
}
