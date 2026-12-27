#include "Cauchy/Config/BuildFeatures.hpp"
#include "InactiveResiduals.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels_Shapes.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels_Compute.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels_Segments.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include "DNDS/Runtime/Execution/KernelViews.hpp"
#if DNDS_CAUCHY_ENABLE_COMPRESSIBLE
#    include "FiniteVolumeRHSKernels_Instantiations.hpp"
#endif
#if DNDS_CAUCHY_ENABLE_ACM
#    include "FiniteVolumeACMFluxKernels_Instantiations.hpp"
#endif
#include "Cauchy/Discretization/CUDA/FiniteVolumeACMFluxKernels.hpp"
#include <cuda_runtime.h>
#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels_Gather.cuh"
#include "Cauchy/Discretization/CUDA/CartesianFiniteVolumeRHSKernels.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels_Validation.hpp"

namespace DNDS::Cauchy::CUDA
{
    namespace R = Runtime;
    namespace
    {
        __global__ void ClearInactive(InactiveRows rows, RHSOutput high, RHSOutput low, bool produceLow)
        {
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < rows.RowCount(); i += index(gridDim.x) * blockDim.x)
                for (index j = 0; j < high.Width(); ++j)
                {
                    high(rows(i, 0), j) = 0;
                    if (produceLow)
                        low(rows(i, 0), j) = 0;
                }
        }
    }
    void ClearHoleResiduals(R::ExecutionContext context, InactiveRows rows, RHSOutput high, RHSOutput low, bool produceLow)
    {
        if (!rows.RowCount())
            return;
        R::ValidateViewDevices(context.device, rows, high, low);
        const unsigned blocks = unsigned(std::min<index>((rows.RowCount() + 127) / 128, 1024));
        ClearInactive<<<blocks, 128, 0, R::CUDAStream(context)>>>(rows, high, low, produceLow);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "hole residual initialization failed");
    }
    using GeometryView = R::ArrayView<const RHSGeometry, R::AccessBoundsChecks, R::FixedRows<1>>;
    using ParametersView = R::ArrayView<const RHSKernelParameters, R::AccessBoundsChecks, R::FixedRows<1>>;
    void EvaluateFluxFaces(R::ExecutionContext context, const RHSGeometryPublication &geometry, ParametersView parameters,
                           RHSKernelControls controls, RHSFields fields, RHSFaceOutputs output, RHSIndices faces, bool requireGhost,
                           RHSFacePackageView packages)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && geometry.Device() == context.device, "CUDA RHS geometry/stream mismatch");
        RequireBuiltEquation(controls.mechanical, controls.dimension);
        controls.Validate();
        DNDS_check_throw_info(!geometry.CartesianDimension() || geometry.CartesianDimension() == controls.dimension,
                              "CUDA RHS dimension differs from Cartesian geometry");
        geometry.VisitHostDescriptor([&](const auto &g)
                                     {
        g.ValidateDevice(context.device);
        if (!controls.mechanical)
            parameters.ValidateDevice(context.device);
        const index owned = g.stencil.jacobianOffsets.RowCount() - 1, nFaces = g.stencil.stencilFaces.RowCount();
        DNDS_check_throw_info(controls.mechanical ? g.acm.RowCount() == 1 : parameters.RowCount() == 1 && !g.acm.RowCount(),
                              "CUDA RHS face output/profile mismatch");
        Detail::ValidateRHSFaceOperands(context.device, controls, fields, output, faces, owned, g.LocalCells(), nFaces, requireGhost);
        Detail::ValidateRHSBasis(g, controls);
        if (controls.components > (controls.mechanical ? 4 : 5))
        {
            const index wallRows = [&]()
            {
                if constexpr (std::is_same_v<std::decay_t<decltype(g)>, RHSGeometry>)
                    return g.faceOffsets.RowCount() - 1;
                else
                    return g.stencil.metric.Geometry().mesh.localFaces;
            }();
            DNDS_check_throw_info(g.hasWall && g.wallMean.RowCount() == g.LocalCells() && g.wallFaces.RowCount() == wallRows,
                                  "CUDA RANS RHS requires placed wall samples");
        } });
        R::CheckKernelArgumentBudget<GeometryView, ParametersView, RHSKernelControls, RHSFields, RHSFaceOutputs, RHSIndices>();
        if (!faces.RowCount())
            return;
#if DNDS_CAUCHY_ENABLE_ACM
        if (controls.mechanical)
        {
            const auto blocks = controls.mapping == RHSFaceMapping::CTASegments
                                    ? Detail::ValidateSegmentedFluxFaces(context, geometry, controls, faces, packages)
                                    : 0;
            const Detail::RHSFaceLaunch launch{context, geometry, parameters, controls, fields, output, faces, packages, blocks};
            if (Detail::TryLaunchFP64ACMRHS(launch))
            {
                DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA ACM static polynomial launch failed");
                return;
            }
            switch (controls.components)
            {
            case 4:
                Detail::LaunchACMFaces<4>(launch);
                break;
            case 5:
                Detail::LaunchACMFaces<5>(launch);
                break;
            case 6:
                Detail::LaunchACMFaces<6>(launch);
                break;
            }
            DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA ACM face launch failed");
            return;
        }
#endif
#if DNDS_CAUCHY_ENABLE_COMPRESSIBLE
        const unsigned segmentBlocks = controls.mapping == RHSFaceMapping::CTASegments
                                           ? Detail::ValidateSegmentedFluxFaces(context, geometry, controls, faces, packages)
                                           : 0;
        using P = DNDS::Math::ComputePrecision;
        if (controls.polynomialPrecision != P::FP64 || controls.fluxPrecision != P::FP64 || controls.dissipationPrecision != P::FP64)
        {
            Detail::LaunchComputeFluxFaces(context, geometry, parameters, controls, fields, output, faces);
            DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA RHS compute face launch failed");
            return;
        }
        const Detail::RHSFaceLaunch launch{context, geometry, parameters, controls, fields, output, faces, packages, segmentBlocks};
        Detail::LaunchFP64RHS(launch);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA RHS face launch failed");
#endif
    }
    void GatherFluxCells(R::ExecutionContext context, const RHSGeometryPublication &geometry, RHSInput highFaces, RHSInput lowFaces,
                         R::ArrayView<const NumericalStatus, R::AccessBoundsChecks, R::FixedRows<1>> faceStatus,
                         RHSOutput high, RHSOutput low, RHSStatus status, RHSIndices cells, bool produceLow)
    {
        if (geometry.CartesianDimension())
        {
            Detail::GatherCartesianFluxCells(context, geometry, highFaces, lowFaces, faceStatus, high, low, status, cells, produceLow);
            return;
        }
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && geometry.Device() == context.device, "CUDA RHS gather geometry/stream mismatch");
        const auto &g = geometry.HostDescriptor();
        g.ValidateDevice(context.device);
        R::ValidateViewDevices(context.device, highFaces, faceStatus, high, status, cells);
        if (produceLow)
            R::ValidateViewDevices(context.device, lowFaces, low);
        DNDS_check_throw_info(high.Width() >= (g.acm.RowCount() ? 4 : 5) && high.Width() <= (g.acm.RowCount() ? 6 : 7) && high.RowCount() + 1 == g.stencil.jacobianOffsets.RowCount() &&
                                  highFaces.Width() == high.Width() && highFaces.RowCount() == g.stencil.stencilFaces.RowCount() &&
                                  faceStatus.RowCount() == highFaces.RowCount() && status.RowCount() == high.RowCount() &&
                                  high.kind == R::RowLayoutKind::Table && highFaces.kind == R::RowLayoutKind::Table,
                              "CUDA RHS gather shape/layout mismatch");
        if (produceLow)
            DNDS_check_throw_info(high.Width() == 5 && low.Width() == 5 && lowFaces.Width() == 5 && low.RowCount() == high.RowCount() &&
                                      lowFaces.RowCount() == highFaces.RowCount() && low.kind == R::RowLayoutKind::Table && lowFaces.kind == R::RowLayoutKind::Table,
                                  "CUDA RHS low gather shape differs");
        R::CheckKernelArgumentBudget<GeometryView, RHSInput, RHSInput, decltype(faceStatus), RHSOutput, RHSOutput, RHSStatus, RHSIndices, bool, int>();
        if (!cells.RowCount())
            return;
        const unsigned blocks = unsigned(std::min<index>((cells.RowCount() + 127) / 128, 1024));
        const auto stream = ::DNDS::Runtime::CUDAStream(context);
        const int momentumFirst = g.acm.RowCount() ? 0 : 1;
        const auto launch = [&](auto count)
        {
            constexpr int C = decltype(count)::value;
            using Rows = R::FixedRows<C, C>;
            const auto faces = R::ProjectKernelView<Rows>(highFaces);
            const auto output = R::ProjectKernelView<Rows>(high);
            const auto lowFlux = produceLow ? R::ProjectKernelView<Rows>(lowFaces) : decltype(faces){};
            const auto lowOutput = produceLow ? R::ProjectKernelView<Rows>(low) : decltype(output){};
            Detail::GatherFluxCellRows<C><<<blocks, 128, 0, stream>>>(geometry.View(), faces, lowFlux, faceStatus,
                                                                      output, lowOutput, status, cells, produceLow, momentumFirst);
        };
        switch (high.Width())
        {
        case 4:
            launch(std::integral_constant<int, 4>{});
            break;
        case 5:
            launch(std::integral_constant<int, 5>{});
            break;
        case 6:
            launch(std::integral_constant<int, 6>{});
            break;
        case 7:
            launch(std::integral_constant<int, 7>{});
            break;
        }
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA RHS gather launch failed");
    }
}
