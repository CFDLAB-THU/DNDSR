#include "CFV/Detail/CartesianGradientKernels.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include <cuda_runtime.h>

namespace DNDS::CFV::Detail
{
    namespace R = Runtime;
    namespace
    {
        /// Kernel projection contains only the topology/weights actually read.
        /// This is a transient descriptor, not another mesh or numerical cache.
        template <int dim>
        struct Arguments
        {
            R::ArrayView<const uint32_t> cells, faces, signatures;
            R::ArrayView<const index> cellFaces, faceCells;
            R::ArrayView<const uint8_t> maps;
            R::ArrayView<const uint8_t> active;
            R::ArrayView<const Geom::TreeOverset::ActiveFaceIncidence> incidences;
            R::ArrayView<const int32_t> policies;
            R::ArrayView<const real> weights;
            R::ArrayView<const LocalIndex> boundaries;
            Geom::Cartesian::CartesianRoot<dim> root;
            Geom::Cartesian::PeriodicAxes<dim> periodic;
            std::array<std::array<real, 3>, 3> inverse;
            index ownedCells, localCells;
            unsigned height;
            bool identity;
            bool radial;
            GradientMethod method;
            LeastSquaresWeights leastSquares;
            real relativeCutoff;
            explicit Arguments(const CartesianGradientView<dim> &view)
                : cells(view.mesh.cellKeys), faces(view.mesh.faceKeys), signatures(view.signatures),
                  cellFaces(view.mesh.cellFaces), faceCells(view.mesh.faceCells), maps(view.mesh.parentMaps),
                  active(view.activeFaces.active), incidences(view.activeFaces.faces), policies(view.boundaryPolicies),
                  weights(view.weights), boundaries(view.boundaryFaces), root(view.mesh.root), periodic(view.mesh.periodic),
                  inverse(view.inverseAxes), ownedCells(view.mesh.ownedCells), localCells(view.mesh.localCells),
                  height(view.mesh.height), identity(view.identityAxes), radial(view.axisymmetric), method(view.method),
                  leastSquares(view.leastSquares), relativeCutoff(view.relativeCutoff) {}
            DNDS_DEVICE_CALLABLE CartesianGradientView<dim> Expand() const
            {
                CartesianGradientView<dim> result;
                result.mesh.cellKeys = cells;
                result.mesh.faceKeys = faces;
                result.mesh.cellFaces = cellFaces;
                result.mesh.faceCells = faceCells;
                result.mesh.parentMaps = maps;
                result.mesh.root = root;
                result.mesh.periodic = periodic;
                result.mesh.height = height;
                result.mesh.ownedCells = ownedCells;
                result.mesh.localCells = localCells;
                result.mesh.localFaces = faces.RowCount();
                result.activeFaces.active = active;
                result.activeFaces.faces = incidences;
                result.signatures = signatures;
                result.weights = weights;
                result.boundaryFaces = boundaries;
                result.boundaryPolicies = policies;
                result.inverseAxes = inverse;
                result.identityAxes = identity;
                result.axisymmetric = radial;
                result.method = method;
                result.leastSquares = leastSquares;
                result.relativeCutoff = relativeCutoff;
                return result;
            }
        };
        template <int dim>
        __global__ void Evaluate(Arguments<dim> arguments, LocalRowSelection selection, GradientVectorRanges vectors,
                                 GradientField mean, GradientInput boundary, GradientOutput raw, GradientOutput limited, bool barth)
        {
            const auto view = arguments.Expand();
            for (index row = index(blockIdx.x) * blockDim.x + threadIdx.x; row < selection.RowCount(); row += index(gridDim.x) * blockDim.x)
                CartesianGradientCell(view, vectors, mean, boundary, raw, limited, barth, selection.RowAt(row));
        }
        template <int dim>
        __global__ void Convert(Arguments<dim> arguments, GradientInput input, GradientOutput output,
                                index firstCell, index modes, bool toCoefficients, index first, index count)
        {
            const auto view = arguments.Expand();
            for (index row = index(blockIdx.x) * blockDim.x + threadIdx.x; row < output.RowCount(); row += index(gridDim.x) * blockDim.x)
                CartesianGradientConversionRow(view, input, output, row, firstCell, modes, toCoefficients, first, count);
        }
        __global__ void ValidateIndicator(GradientInput values, R::ArrayView<const uint8_t> active, R::ArrayView<int> status)
        {
            for (index row = index(blockIdx.x) * blockDim.x + threadIdx.x; row < values.RowCount(); row += index(gridDim.x) * blockDim.x)
                if (active(row, 0) && !isfinite(values(row, 0)))
                    atomicExch(&status(0, 0), 1);
        }
        template <int dim>
        __global__ void Limit(Arguments<dim> arguments, LocalRowSelection selection, GradientVectorRanges vectors,
                              GradientLimiterValues values, GradientOutput output, GradientOutput scratch, R::ArrayView<int> status)
        {
            if (status(0, 0))
                return;
            const index worker = index(blockIdx.x) * blockDim.x + threadIdx.x;
            if (worker >= scratch.RowCount())
                return;
            const auto view = arguments.Expand();
            const auto temporary = scratch[worker];
            for (index row = worker; row < selection.RowCount(); row += index(gridDim.x) * blockDim.x)
                if (const auto cell = selection.RowAt(row); view.IsActive(cell))
                    Math::LimitGradientCell(view, vectors, values, output, cell, {temporary.data(), temporary.size()});
        }
        unsigned Blocks(index rows) { return unsigned(std::min<index>(256, (rows + 127) / 128)); }
    }
    index CartesianGradientWorkerCount(R::Device device, index ownedCells)
    {
        DNDS_check_throw_info(device.space == R::MemorySpace::CUDA && ownedCells >= 0,
                              "invalid Cartesian gradient worker pool request");
        cudaDeviceProp properties{};
        DNDS_check_throw_info(cudaGetDeviceProperties(&properties, device.ordinal) == cudaSuccess && properties.multiProcessorCount > 0,
                              "cannot inspect CUDA gradient worker capacity");
        const index workBlocks = ownedCells / CartesianGradientThreads + (ownedCells % CartesianGradientThreads != 0);
        const index blocks = std::max<index>(1, std::min({index(256), index(properties.multiProcessorCount) * 2, workBlocks}));
        return blocks * CartesianGradientThreads;
    }
    template <int dim>
    void LaunchCartesianGradient(R::ExecutionContext context, CartesianGradientView<dim> view, LocalRowSelection selection,
                                 GradientVectorRanges vectors, GradientField mean, GradientInput boundary, GradientOutput raw, GradientOutput limited, bool barth)
    {
        R::CheckKernelArgumentBudget<Arguments<dim>, LocalRowSelection, GradientVectorRanges, GradientField, GradientInput, GradientOutput, GradientOutput, bool>();
        if (!selection.RowCount())
            return;
        Evaluate<<<Blocks(selection.RowCount()), 128, 0, R::CUDAStream(context)>>>(Arguments<dim>(view), selection, vectors, mean, boundary, raw, limited, barth);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "Cartesian gradient CUDA launch failed");
    }
    template <int dim>
    void LaunchCartesianGradientConversion(R::ExecutionContext context, CartesianGradientView<dim> view,
                                           GradientInput input, GradientOutput output, index firstCell, index modes, bool toCoefficients, index first, index count)
    {
        R::CheckKernelArgumentBudget<Arguments<dim>, GradientInput, GradientOutput, index, index, bool, index, index>();
        if (!output.RowCount())
            return;
        Convert<<<Blocks(output.RowCount()), 128, 0, R::CUDAStream(context)>>>(Arguments<dim>(view), input, output, firstCell, modes, toCoefficients, first, count);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "Cartesian gradient conversion CUDA launch failed");
    }
    template <int dim>
    void LaunchCartesianGradientLimiter(R::ExecutionContext context, CartesianGradientView<dim> view, LocalRowSelection selection,
                                        GradientVectorRanges vectors, GradientLimiterValues values, GradientOutput output, GradientOutput scratch,
                                        R::ArrayView<int> status, bool)
    {
        R::CheckKernelArgumentBudget<Arguments<dim>, LocalRowSelection, GradientVectorRanges, GradientLimiterValues, GradientOutput, GradientOutput, R::ArrayView<int>>();
        DNDS_check_throw_info(scratch.RowCount() >= CartesianGradientThreads && scratch.RowCount() % CartesianGradientThreads == 0 &&
                                  scratch.RowCount() <= 256 * CartesianGradientThreads && scratch.Width() >= 6 * output.Width(),
                              "Cartesian CUDA gradient worker scratch differs");
        const auto stream = R::CUDAStream(context);
        if (values.activated && values.indicator.RowCount())
            ValidateIndicator<<<Blocks(values.indicator.RowCount()), 128, 0, stream>>>(values.indicator, view.activeFaces.active, status);
        if (selection.RowCount())
            Limit<<<unsigned(scratch.RowCount() / CartesianGradientThreads), unsigned(CartesianGradientThreads), 0, stream>>>(Arguments<dim>(view), selection, vectors, values, output, scratch, status);
        DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "Cartesian gradient limiter CUDA launch failed");
    }
    template void LaunchCartesianGradient<2>(R::ExecutionContext, CartesianGradientView<2>, LocalRowSelection, GradientVectorRanges, GradientField, GradientInput, GradientOutput, GradientOutput, bool);
    template void LaunchCartesianGradient<3>(R::ExecutionContext, CartesianGradientView<3>, LocalRowSelection, GradientVectorRanges, GradientField, GradientInput, GradientOutput, GradientOutput, bool);
    template void LaunchCartesianGradientConversion<2>(R::ExecutionContext, CartesianGradientView<2>, GradientInput, GradientOutput, index, index, bool, index, index);
    template void LaunchCartesianGradientConversion<3>(R::ExecutionContext, CartesianGradientView<3>, GradientInput, GradientOutput, index, index, bool, index, index);
    template void LaunchCartesianGradientLimiter<2>(R::ExecutionContext, CartesianGradientView<2>, LocalRowSelection, GradientVectorRanges, GradientLimiterValues, GradientOutput, GradientOutput, R::ArrayView<int>, bool);
    template void LaunchCartesianGradientLimiter<3>(R::ExecutionContext, CartesianGradientView<3>, LocalRowSelection, GradientVectorRanges, GradientLimiterValues, GradientOutput, GradientOutput, R::ArrayView<int>, bool);
}
