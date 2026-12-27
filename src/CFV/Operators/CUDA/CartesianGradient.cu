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
            using Mesh = Geom::Cartesian::CartesianMeshKernelView<dim>;
            using Gradient = CartesianGradientView<dim>;
            decltype(Mesh::cellKeys) cells;
            decltype(Mesh::faceKeys) faces;
            decltype(Gradient::signatures) signatures;
            decltype(Mesh::cellFaces) cellFaces;
            decltype(Mesh::faceCells) faceCells;
            decltype(Mesh::parentMaps) maps;
            decltype(Geom::TreeOverset::ActiveCellFacesView::active) active;
            decltype(Geom::TreeOverset::ActiveCellFacesView::faces) incidences;
            decltype(Gradient::boundaryPolicies) policies;
            decltype(Gradient::weights) weights;
            decltype(Gradient::boundaryFaces) boundaries;
            Geom::Cartesian::CartesianRoot<dim> root;
            Geom::Cartesian::PeriodicAxes<dim> periodic;
            std::array<std::array<real, 3>, 3> inverse;
            index ownedCells, localCells;
            unsigned height;
            bool identity;
            bool radial, allLocalActive;
            GradientMethod method;
            LeastSquaresWeights leastSquares;
            real relativeCutoff;
            ImmersedRowView immersed;
            explicit Arguments(const CartesianGradientView<dim> &view)
                : cells(view.mesh.cellKeys), faces(view.mesh.faceKeys), signatures(view.signatures),
                  cellFaces(view.mesh.cellFaces), faceCells(view.mesh.faceCells), maps(view.mesh.parentMaps),
                  active(view.activeFaces.active), incidences(view.activeFaces.faces), policies(view.boundaryPolicies),
                  weights(view.weights), boundaries(view.boundaryFaces), root(view.mesh.root), periodic(view.mesh.periodic),
                  inverse(view.inverseAxes), ownedCells(view.mesh.ownedCells), localCells(view.mesh.localCells),
                  height(view.mesh.height), identity(view.identityAxes), radial(view.axisymmetric), allLocalActive(view.activeFaces.allLocalActive), method(view.method),
                  leastSquares(view.leastSquares), relativeCutoff(view.relativeCutoff), immersed(view.immersed) {}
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
                // The key array may also contain geometry-only parents.
                // Activity is defined on the numerical prefix alone.
                result.activeFaces.ownedCells = ownedCells;
                result.activeFaces.localCells = localCells;
                result.activeFaces.allLocalActive = allLocalActive;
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
                result.immersed = immersed;
                return result;
            }
        };
        /// Axis-aligned Green--Gauss has just one nonzero component per
        /// incidence. The signed area and normal distances depend only on
        /// the two levels and the parent side. In particular a hole across a
        /// finer patch still contributes the split area, at the boundary value.
        template <int dim, int components>
        __device__ void GreenGaussCell(const CartesianGradientView<dim> &plan, index cell, GradientField mean,
                                       GradientInput boundary, GradientOutput raw)
        {
            if (!plan.IsActive(cell))
                return;
            const auto incidences = plan.activeFaces.CellFaces(cell);
            const int level = plan.mesh.CellKey(cell).level;
            const real h = plan.mesh.CellSide(cell);
            const auto owner = mean.owned[cell];
            real gradients[components][dim]{}, center[components];
#pragma unroll
            for (int c = 0; c < components; ++c)
                center[c] = owner[c];
#pragma unroll 1
            for (rowsize slot = 0; slot < rowsize(incidences.size()); ++slot)
            {
                const auto link = incidences[slot];
                const auto other = link.neighbor;
                const bool prescribed = other == UnInitIndex;
                index sample = -1;
                if (prescribed)
                {
                    // Every immersed owner has a numerical boundary incidence.
                    // Its sparse least-squares row consumes the whole stencil.
                    if (plan.immersed.Find(cell) >= 0)
                        return;
                    sample = plan.BoundaryRow(link);
                    if (sample < 0)
                        continue;
                }
                const auto parent = plan.mesh.FaceInParent(link.face, link.back ? 0 : 1);
                const auto material = prescribed ? plan.mesh.FaceCells(link.face)[link.back ? 1 : 0] : other;
                const int adjacent = material == UnInitIndex ? level : int(plan.mesh.CellKey(material).level);
                const real area = adjacent > level ? 1. / (1 << (dim - 1)) : 1.;
                const real fraction = prescribed ? 1. : adjacent == level ? .5
                                                    : adjacent > level    ? 2. / 3
                                                                          : 1. / 3;
                const auto values = prescribed ? boundary[sample] : mean[other];
                const real weight = (parent.boxSide % 2 ? area : -area) * fraction / h;
#pragma unroll
                for (int c = 0; c < components; ++c)
                {
                    const real delta = values[c] - center[c];
#pragma unroll
                    for (int d = 0; d < dim; ++d)
                        if (parent.boxSide / 2 == d)
                            gradients[c][d] += weight * delta;
                }
            }
            const auto result = raw[cell];
#pragma unroll
            for (int c = 0; c < components; ++c)
#pragma unroll
                for (int d = 0; d < dim; ++d)
                    result[c * dim + d] = gradients[c][d];
        }

        template <int dim, int components>
        __global__ void EvaluateGreenGauss(Arguments<dim> arguments, LocalRowSelection selection,
                                           GradientField mean, GradientInput boundary, GradientOutput raw)
        {
            const auto view = arguments.Expand();
            for (index row = index(blockIdx.x) * blockDim.x + threadIdx.x; row < selection.RowCount(); row += index(gridDim.x) * blockDim.x)
                GreenGaussCell<dim, components>(view, selection.RowAt(row), mean, boundary, raw);
        }

        // Keeping the wall fit separate avoids allocating its register file
        // on the entire volume. Indexed work lists may be in arbitrary order.
        template <int dim>
        __global__ void EvaluateImmersedGradient(const __grid_constant__ Arguments<dim> arguments, const __grid_constant__ LocalRowSelection selection, index count,
                                                 const __grid_constant__ GradientField mean, const __grid_constant__ GradientInput boundary, const __grid_constant__ GradientOutput raw)
        {
            const auto view = arguments.Expand();
            const auto regions = selection.shape;
            for (index row = index(blockIdx.x) * blockDim.x + threadIdx.x; row < count; row += index(gridDim.x) * blockDim.x)
            {
                index entry = row;
                if (regions.form == R::RowSelectionForm::IndexList)
                {
                    entry = view.immersed.Find(selection.RowAt(row));
                    if (entry < 0)
                        continue;
                }
                else
                {
                    const auto cell = view.immersed.rows(entry, 0).cell;
                    if (!(regions.first.begin <= cell && cell < regions.first.end) &&
                        !(regions.second.begin <= cell && cell < regions.second.end))
                        continue;
                }
                ImmersedGradient<dim>(view, entry, mean, boundary, raw);
            }
        }

        template <int dim>
        __global__ void Evaluate(const __grid_constant__ Arguments<dim> arguments, const __grid_constant__ LocalRowSelection selection, const __grid_constant__ GradientVectorRanges vectors,
                                 const __grid_constant__ GradientField mean, const __grid_constant__ GradientInput boundary, const __grid_constant__ GradientOutput raw, const __grid_constant__ GradientOutput limited, bool barth)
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
        __global__ void ValidateIndicator(GradientInput values, Geom::GeometryRows<uint8_t, 1> active, R::ArrayView<int> status)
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
        const index width = mean.owned.Width();
        if (view.identityAxes && !view.axisymmetric && view.method == GradientMethod::GreenGauss && !barth &&
            (width == 4 || width == 5))
        {
            const auto arguments = Arguments<dim>(view);
            const auto stream = R::CUDAStream(context);
            const auto grid = unsigned(std::min<index>(4096, (selection.RowCount() + 127) / 128));
            if (width == 4)
                EvaluateGreenGauss<dim, 4><<<grid, 128, 0, stream>>>(arguments, selection, mean, boundary, raw);
            else
                EvaluateGreenGauss<dim, 5><<<grid, 128, 0, stream>>>(arguments, selection, mean, boundary, raw);
            DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "Cartesian Green-Gauss CUDA launch failed");
            if (view.immersed.rows.RowCount())
            {
                R::CheckKernelArgumentBudget<Arguments<dim>, LocalRowSelection, index, GradientField, GradientInput, GradientOutput>();
                const index count = selection.shape.form == R::RowSelectionForm::IndexList ? selection.RowCount() : view.immersed.rows.RowCount();
                EvaluateImmersedGradient<<<Blocks(count), 128, 0, stream>>>(arguments, selection, count, mean, boundary, raw);
                DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "Cartesian immersed gradient CUDA launch failed");
            }
            return;
        }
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
