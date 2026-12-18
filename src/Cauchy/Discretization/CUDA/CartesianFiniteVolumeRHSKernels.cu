#include "Cauchy/Config/BuildFeatures.hpp"
#include "Cauchy/Discretization/CUDA/CartesianFiniteVolumeRHSKernels.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels_Gather.cuh"
#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels_Validation.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"

namespace DNDS::Cauchy::CUDA::Detail
{
    namespace R = Runtime;
    template <int dim>
    using Geometry = R::ArrayView<const CartesianRHSGeometry<dim>, R::AccessBoundsChecks, R::FixedRows<1>>;
    using StatusInput = R::ArrayView<const NumericalStatus, R::AccessBoundsChecks, R::FixedRows<1>>;

    template <int dim>
    void Gather(R::ExecutionContext context, const RHSGeometryPublication &publication, RHSInput faces, RHSInput lowFaces,
                StatusInput faceStatus, RHSOutput output, RHSOutput low, RHSStatus status, RHSIndices selected, bool produceLow)
    {
        const auto &geometry = publication.CartesianHostDescriptor<dim>();
        geometry.ValidateDevice(context.device);
        const index owned = geometry.stencil.jacobianOffsets.RowCount() - 1;
        const index count = geometry.stencil.stencilFaces.RowCount(), width = output.Width();
        R::ValidateViewDevices(context.device, faces, faceStatus, output, status, selected);
        DNDS_check_throw_info(width >= (geometry.acm.RowCount() ? 4 : 5) && width <= (geometry.acm.RowCount() ? 6 : 7) &&
                                  faces.RowCount() == count && faces.Width() == width && faceStatus.RowCount() == count &&
                                  output.RowCount() == owned && output.Width() == width && status.RowCount() == owned,
                              "Cartesian residual gather shapes differ");
        if (produceLow)
        {
            R::ValidateViewDevices(context.device, lowFaces, low);
            DNDS_check_throw_info(width == 5 && lowFaces.RowCount() == count && lowFaces.Width() == width &&
                                      low.RowCount() == owned && low.Width() == width,
                                  "Cartesian low residual shapes differ");
        }
        if (!selected.RowCount())
            return;
        const unsigned blocks = unsigned(std::min<index>((selected.RowCount() + 127) / 128, std::max(1, publication.MultiprocessorCount()) * 8));
        const auto stream = R::CUDAStream(context);
        const int momentum = geometry.acm.RowCount() ? 0 : 1;
        const auto launch = [&](auto components)
        {
            GatherFluxCellRows<decltype(components)::value><<<blocks, 128, 0, stream>>>(publication.CartesianView<dim>(), faces, lowFaces, faceStatus, output, low, status, selected, produceLow, momentum);
        };
        if (width == 4)
            launch(std::integral_constant<int, 4>{});
        else if (width == 5)
            launch(std::integral_constant<int, 5>{});
        else if (width == 6)
            launch(std::integral_constant<int, 6>{});
        else
            launch(std::integral_constant<int, 7>{});
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "Cartesian residual gather launch failed");
    }
    void GatherCartesianFluxCells(R::ExecutionContext context, const RHSGeometryPublication &geometry,
                                  RHSInput faces, RHSInput lowFaces, StatusInput faceStatus, RHSOutput output,
                                  RHSOutput low, RHSStatus status, RHSIndices selected, bool produceLow)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && context.device == geometry.Device(), "Cartesian gather stream differs");
        if (geometry.CartesianDimension() == 2)
            Gather<2>(context, geometry, faces, lowFaces, faceStatus, output, low, status, selected, produceLow);
        else
            Gather<3>(context, geometry, faces, lowFaces, faceStatus, output, low, status, selected, produceLow);
    }
}
