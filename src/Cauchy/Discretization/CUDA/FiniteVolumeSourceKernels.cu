#include "Cauchy/Config/BuildFeatures.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeSourceKernels.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeSourceKernels_Launch.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include <cuda_runtime.h>
#include "DNDS/Algebra/BlockIndex.hpp"

namespace DNDS::Cauchy::CUDA
{
    namespace R = Runtime;
    namespace
    {
        template <class Cells>
        __global__ void ApplyDerivative(Cells cells, SourceInput source, decltype(SourceRequest::output) diagonal, index n, bool full, bool rowMajor, real scale)
        {
            const index width = full ? n * n : n;
            for (index i = index(blockIdx.x) * blockDim.x + threadIdx.x; i < source.RowCount() * width; i += index(gridDim.x) * blockDim.x)
            {
                const index cell = i / width, k = i % width;
                if (!cells.IsActive(cell))
                    continue;
                const index row = full ? k / n : k, col = full ? k % n : k;
                diagonal(cell, full ? Algebra::DenseBlockEntry(row, col, n, rowMajor) : row) += scale * source(cell, row * n + col);
            }
        }
        __global__ void Rotation(R::ArrayView<const real, false, R::FixedRows<1>> cells,
                                 RigidFrameParameters frame, SourceInput means, SourceOutput output,
                                 SourceOutput low, bool produceLow, LocalRowSelection selected, int firstMomentum)
        {
            for (index iRow = index(blockIdx.x) * blockDim.x + threadIdx.x; iRow < selected.RowCount(); iRow += index(gridDim.x) * blockDim.x)
            {
                const index iCell = selected.Visit([&](auto rows)
                                                   { return rows(iRow); });
                const auto source = frame.MomentumSource({means(iCell, firstMomentum), means(iCell, firstMomentum + 1), means(iCell, firstMomentum + 2)});
                for (int d = 0; d < 3; ++d)
                {
                    const real force = cells(iCell, 0) * source[d];
                    output(iCell, firstMomentum + d) += force;
                    if (produceLow)
                        low(iCell, firstMomentum + d) += force;
                }
            }
        }
        unsigned Blocks(index rows) { return unsigned(std::min<index>((rows + 127) / 128, 1024)); }
        template <Detail::VolumeSourceModel Model, int C, int D>
        void LaunchCells(cudaStream_t stream, SourceRequest request, LocalRowSelection rows)
        {
            const unsigned blocks = Blocks(rows.RowCount());
            constexpr int flow = Model == Detail::VolumeSourceModel::ACM ? 4 : 5;
            const int modes = Detail::SourceGeometry(request).ModeCount();
            if constexpr (C == flow)
            {
                DNDS_check_throw_info(modes == 0 && !request.constitutive, "cell-mean forcing must not sample a reconstructed source");
                Detail::LaunchVolumeSourceCells<Model, C, D, 0>(stream, request, rows, blocks);
            }
            else
            {
                if (modes == 0)
                    Detail::LaunchVolumeSourceCells<Model, C, D, 0>(stream, request, rows, blocks);
                else if (modes == D)
                    Detail::LaunchVolumeSourceCells<Model, C, D, D>(stream, request, rows, blocks);
                else if (modes == (D == 2 ? 5 : 9))
                    Detail::LaunchVolumeSourceCells<Model, C, D, D == 2 ? 5 : 9>(stream, request, rows, blocks);
                else if (modes == (D == 2 ? 9 : 19))
                    Detail::LaunchVolumeSourceCells<Model, C, D, D == 2 ? 9 : 19>(stream, request, rows, blocks);
                else
                    DNDS_check_throw_info(false, "unsupported modal source dimension or order");
            }
        }
        template <Detail::VolumeSourceModel Model, int C>
        void LaunchCells(cudaStream_t stream, SourceRequest request, LocalRowSelection rows)
        {
            constexpr bool acm = Model == Detail::VolumeSourceModel::ACM;
            if (request.dimension == 2)
            {
                if constexpr (BuiltForEquation(acm, 2))
                    LaunchCells<Model, C, 2>(stream, request, rows);
            }
            else if constexpr (BuiltForEquation(acm, 3))
                LaunchCells<Model, C, 3>(stream, request, rows);
        }
        void CheckLaunch() { DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA volume source launch failed"); }
        template <Detail::VolumeSourceModel Model, int C, int D>
        void LaunchCartesianCells(cudaStream_t stream, Detail::CartesianSourceRequest<D> request,
                                  int modes, LocalRowSelection rows)
        {
            const auto blocks = Blocks(rows.RowCount());
            constexpr int flow = Model == Detail::VolumeSourceModel::ACM ? 4 : 5;
            if constexpr (C == flow)
                Detail::LaunchVolumeSourceCells<Model, C, D, 0>(stream, request, rows, blocks);
            else if (modes == 0)
                Detail::LaunchVolumeSourceCells<Model, C, D, 0>(stream, request, rows, blocks);
            else if (modes == D)
                Detail::LaunchVolumeSourceCells<Model, C, D, D>(stream, request, rows, blocks);
            else if (modes == (D == 2 ? 5 : 9))
                Detail::LaunchVolumeSourceCells<Model, C, D, D == 2 ? 5 : 9>(stream, request, rows, blocks);
            else if (modes == (D == 2 ? 9 : 19))
                Detail::LaunchVolumeSourceCells<Model, C, D, D == 2 ? 9 : 19>(stream, request, rows, blocks);
            else
                DNDS_check_throw_info(false, "unsupported Cartesian source modal shape");
        }
        template <class View>
        void CheckTable(View view, index rows, index width)
        {
            DNDS_check_throw_info((view.kind == R::RowLayoutKind::Table || view.kind == R::RowLayoutKind::ColMajorTable || view.kind == R::RowLayoutKind::TiledColMajorTable) && view.RowCount() == rows && view.Width() == width,
                                  "CUDA source requires a correctly shaped combined AoS table");
        }
    }
    static void AddSources(R::ExecutionContext context, SourceRequest request, LocalRowSelection selected)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA, "CUDA source requires a CUDA context");
        const bool mechanical = request.acm.RowCount() != 0;
        RequireBuiltEquation(mechanical, request.dimension);
        if (mechanical)
            request.acm.ValidateDevice(context.device);
        else
            request.parameters.ValidateDevice(context.device);
        const int flow = mechanical ? 4 : 5;
        R::ValidateViewDevices(context.device, request.means, request.output, request.status, selected);
        const bool mean = request.evaluation == SourceEvaluation::MeanDestruction;
        const bool jacobian = request.evaluation != SourceEvaluation::QuadratureResidual;
        DNDS_check_throw_info(request.components >= flow && request.components <= flow + 2 &&
                                  (!request.constitutive || request.components > flow) && (request.dimension == 2 || request.dimension == 3) &&
                                  request.evaluation >= SourceEvaluation::QuadratureResidual && request.evaluation <= SourceEvaluation::QuadratureDestruction &&
                                  std::isfinite(request.scale) && (mechanical ? request.acm.RowCount() : request.parameters.RowCount()) == 1,
                              "unsupported CUDA volume source shape/policy");
        DNDS_check_throw_info(std::isfinite(request.forcing.rate) && request.forcing.rate >= 0, "invalid body-forcing rate");
        for (const auto velocity : request.forcing.wallVelocity)
            DNDS_check_throw_info(std::isfinite(velocity), "invalid body-forcing wall velocity");
        const index cells = request.means.RowCount();
        if (request.preparedDerivative.data)
        {
            request.preparedDerivative.ValidateDevice(context.device);
            DNDS_check_throw_info(!jacobian && request.preparedDerivative.RowCount() == cells &&
                                      (request.preparedDerivative.Width() == request.components ||
                                       request.preparedDerivative.Width() == request.components * request.components),
                                  "invalid integrated RANS source derivative destination");
        }
        CheckTable(request.means, cells, request.components);
        DNDS_check_throw_info(request.means.kind == R::RowLayoutKind::Table && request.means.stride == request.components,
                              "CUDA volume source requires compact combined AoS means");
        CheckTable(request.output, cells, jacobian && request.fullBlock ? request.components * request.components : request.components);
        DNDS_check_throw_info(request.status.RowCount() == cells, "CUDA source status extent differs");
        if (request.lowOutput.data)
        {
            request.lowOutput.ValidateDevice(context.device);
            CheckTable(request.lowOutput, cells, request.components);
            DNDS_check_throw_info(!jacobian && request.lowOutput.data != request.output.data && request.lowOutput.data != request.means.data,
                                  "invalid low-order source destination");
        }
        const int modes = Detail::SourceGeometry(request).ModeCount();
        if (request.constitutive)
        {
            R::ValidateViewDevices(context.device, request.lengths);
            // Mesh geometry is a whole owned+ghost publication. Numerical means,
            // status and outputs are owned-only here; do not slice the geometry
            // descriptors or require an otherwise redundant owned-only copy.
            DNDS_check_throw_info(request.lengths.RowCount() >= cells, "CUDA source cell fields differ");
            if (mean)
            {
                R::ValidateViewDevices(context.device, request.wallMean);
                DNDS_check_throw_info(request.wallMean.RowCount() >= cells, "CUDA mean source geometry differs");
                request.cells.ValidateDevice(context.device);
                DNDS_check_throw_info(request.cells.RowCount() >= cells, "CUDA mean source volumes differ");
            }
            else
            {
                R::ValidateViewDevices(context.device, request.wallPoints);
                R::ValidateViewDevices(context.device, request.offsets, request.weights);
                DNDS_check_throw_info(request.offsets.RowCount() >= cells + 1, "CUDA source prefixes differ");
                if (modes > 0)
                {
                    DNDS_check_throw_info(modes <= 19, "source modal order exceeds P3");
                    request.coefficients.ValidateDevice(context.device);
                    R::ValidateViewDevices(context.device, request.basis.points, request.basis.cached, request.basis.moments, request.basis.cellCent, request.basis.cellScale);
                    CheckTable(request.coefficients, cells, request.components * modes);
                    DNDS_check_throw_info(request.coefficients.kind == R::RowLayoutKind::Table && request.coefficients.stride == request.coefficients.Width(),
                                          "CUDA modal source requires compact combined AoS coefficients");
                }
                else if (!request.cellInputs)
                {
                    request.samples.ValidateDevice(context.device);
                    CheckTable(request.samples, request.weights.RowCount(), request.components);
                }
                DNDS_check_throw_info(request.wallPoints.RowCount() >= cells, "CUDA quadrature source geometry differs");
            }
            for (int d = 0; modes == 0 && d < request.dimension; ++d)
            {
                const auto gradient = request.gradients[d];
                gradient.values.ValidateDevice(context.device);
                DNDS_check_throw_info(gradient.componentStride > 0 && gradient.direction >= 0 && gradient.direction < gradient.componentStride &&
                                          gradient.values.kind == R::RowLayoutKind::Table && gradient.values.RowCount() == ((mean || request.cellInputs) ? cells : request.samples.RowCount()) &&
                                          gradient.values.Width() > (request.components - 1) * gradient.componentStride + gradient.direction,
                                      "CUDA source derivative field is incomplete");
            }
        }
        R::CheckKernelArgumentBudget<SourceRequest, LocalRowSelection>();
        if (!selected.RowCount())
            return;
        const auto stream = ::DNDS::Runtime::CUDAStream(context);
        if (mechanical && request.components == 4)
            LaunchCells<Detail::VolumeSourceModel::ACM, 4>(stream, request, selected);
        else if (mechanical && request.components == 5)
            LaunchCells<Detail::VolumeSourceModel::ACM, 5>(stream, request, selected);
        else if (mechanical)
            LaunchCells<Detail::VolumeSourceModel::ACM, 6>(stream, request, selected);
        else if (request.components == 5)
            LaunchCells<Detail::VolumeSourceModel::PerfectGas, 5>(stream, request, selected);
        else if (request.components == 6)
            LaunchCells<Detail::VolumeSourceModel::PerfectGas, 6>(stream, request, selected);
        else
            LaunchCells<Detail::VolumeSourceModel::PerfectGas, 7>(stream, request, selected);
        CheckLaunch();
    }
    void AddRANSSources(R::ExecutionContext context, SourceRequest request, LocalRowSelection selected)
    {
        AddSources(context, request, selected);
    }
    template <class Geometry>
    void AddVolumeSources(R::ExecutionContext context, SourceRequestT<Geometry> request, LocalRowSelection selected)
    {
        request.geometry.ValidateDevice(context.device);
        DNDS_check_throw_info(request.geometry.cells.NumCell() == request.means.RowCount(), "source geometry and means differ");
        if constexpr (std::is_same_v<Geometry, StoredVolumeSourceGeometry>)
        {
            // Stored callers retain the original shape kernels. This borrowed
            // projection adds no cache and does not duplicate their C/D/M bank.
            SourceRequest stored = request;
            const auto &geometry = request.geometry;
            const auto &sampling = geometry.sampling;
            const auto rebind = [](auto value, auto target)
            {
                using Target = decltype(target);
                return Target{value.data, value.offsets, value.rows, value.width, value.stride, value.sizes, value.kind, value.device};
            };
            stored.cells = geometry.cells.volume;
            if (geometry.quadrature)
            {
                const auto &rule = sampling.quadrature;
                stored.offsets = {rule.layout.Offsets(), nullptr, rule.layout.PrefixLength(), 1, 1, nullptr,
                                  R::RowLayoutKind::Table, rule.layout.Residency()};
                stored.weights = rebind(rule.weights, SourceScalar{});
                if (geometry.reconstructed)
                {
                    stored.basis.polynomial = sampling.basis.polynomial;
                    stored.basis.polynomial.size = sampling.modes + 1;
                    stored.basis.cachedDerivatives = sampling.cachedDerivatives;
                    stored.basis.points = rebind(rule.points, VolumeSourceBasis::Rows{});
                    stored.basis.cached = rebind(sampling.cached, VolumeSourceBasis::Rows{});
                    stored.basis.moments = rebind(sampling.basis.moments, VolumeSourceBasis::Rows{});
                    stored.basis.cellCent = rebind(sampling.basis.cellCent, VolumeSourceBasis::Rows{});
                    stored.basis.cellScale = rebind(sampling.basis.cellScale, VolumeSourceBasis::Rows{});
                }
            }
            DNDS_check_throw_info(!request.forcing.Enabled(), "unstructured sources have no physical-solid forcing mask");
            AddSources(context, stored, selected);
        }
        else
        {
            constexpr int dim = std::is_same_v<Geometry, CartesianVolumeSourceGeometry<2>> ? 2 : 3;
            const bool acm = request.acm.RowCount() != 0;
            const int flow = acm ? 4 : 5;
            const index cells = request.means.RowCount();
            const bool jacobian = request.evaluation != SourceEvaluation::QuadratureResidual;
            DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && request.dimension == dim &&
                                      request.components >= flow && request.components <= flow + 2 &&
                                      (!request.constitutive || request.components > flow) &&
                                      request.evaluation >= SourceEvaluation::QuadratureResidual && request.evaluation <= SourceEvaluation::QuadratureDestruction &&
                                      std::isfinite(request.scale) && std::isfinite(request.forcing.rate) && request.forcing.rate >= 0,
                                  "invalid Cartesian volume source shape or policy");
            RequireBuiltEquation(acm, dim);
            R::ValidateViewDevices(context.device, request.means, request.output, request.status, selected);
            if (acm)
                request.acm.ValidateDevice(context.device);
            else
                request.parameters.ValidateDevice(context.device);
            DNDS_check_throw_info((acm ? request.acm.RowCount() : request.parameters.RowCount()) == 1,
                                  "Cartesian source requires exactly one physics parameter record");
            DNDS_check_throw_info(request.status.RowCount() == cells,
                                  "Cartesian source status extent differs from owned means");
            DNDS_check_throw_info(request.means.kind == R::RowLayoutKind::Table && request.means.stride == request.components,
                                  "Cartesian source requires compact AoS means with component-sized row stride");
            for (const auto velocity : request.forcing.wallVelocity)
                DNDS_check_throw_info(std::isfinite(velocity), "invalid body-forcing wall velocity");
            CheckTable(request.means, cells, request.components);
            CheckTable(request.output, cells, jacobian && request.fullBlock ? request.components * request.components : request.components);
            if (request.preparedDerivative.data)
            {
                request.preparedDerivative.ValidateDevice(context.device);
                DNDS_check_throw_info(!jacobian, "prepared source record is produced with a residual");
                DNDS_check_throw_info(request.preparedDerivative.RowCount() == cells &&
                                          (request.preparedDerivative.Width() == request.components || request.preparedDerivative.Width() == request.components * request.components),
                                      "Cartesian source derivative shape differs");
            }
            if (request.lowOutput.data)
            {
                request.lowOutput.ValidateDevice(context.device);
                CheckTable(request.lowOutput, cells, request.components);
                DNDS_check_throw_info(!jacobian && request.lowOutput.data != request.output.data && request.lowOutput.data != request.means.data,
                                      "invalid low-order source destination");
            }
            const bool mean = request.evaluation == SourceEvaluation::MeanDestruction;
            const int modes = request.geometry.ModeCount();
            DNDS_check_throw_info(!mean || modes == 0, "mean source cannot consume modal samples");
            if (request.constitutive)
            {
                if (mean)
                {
                    request.wallMean.ValidateDevice(context.device);
                    DNDS_check_throw_info(request.wallMean.RowCount() >= cells, "Cartesian source mean wall field differs");
                }
                else
                {
                    request.wallPoints.ValidateDevice(context.device);
                    DNDS_check_throw_info(request.geometry.quadrature && request.wallPoints.RowCount() >= cells,
                                          "Cartesian constitutive source requires volume quadrature and wall samples");
                }
                if (modes)
                {
                    request.coefficients.ValidateDevice(context.device);
                    CheckTable(request.coefficients, cells, modes * request.components);
                    DNDS_check_throw_info(request.coefficients.kind == R::RowLayoutKind::Table && request.coefficients.stride == request.coefficients.Width(),
                                          "Cartesian modal source requires compact combined coefficients");
                }
                else
                {
                    DNDS_check_throw_info(request.cellInputs || mean, "Cartesian direct source requires cell means and physical gradients");
                    for (int direction = 0; direction < dim; ++direction)
                    {
                        const auto gradient = request.gradients[direction];
                        gradient.values.ValidateDevice(context.device);
                        DNDS_check_throw_info(gradient.componentStride > 0 && gradient.direction >= 0 && gradient.direction < gradient.componentStride &&
                                                  gradient.values.RowCount() == cells && gradient.values.Width() > (request.components - 1) * gradient.componentStride + gradient.direction,
                                              "Cartesian source physical-gradient field differs");
                    }
                }
            }
            if (!selected.RowCount())
                return;
            const auto compact = Detail::CartesianSourceRequest<dim>::From(request);
            R::CheckKernelArgumentBudget<decltype(compact), LocalRowSelection>();
            const auto stream = R::CUDAStream(context);
            if (acm)
            {
                if constexpr (BuiltForEquation(true, dim))
                {
                    if (request.components == 4)
                        LaunchCartesianCells<Detail::VolumeSourceModel::ACM, 4, dim>(stream, compact, modes, selected);
                    else if (request.components == 5)
                        LaunchCartesianCells<Detail::VolumeSourceModel::ACM, 5, dim>(stream, compact, modes, selected);
                    else
                        LaunchCartesianCells<Detail::VolumeSourceModel::ACM, 6, dim>(stream, compact, modes, selected);
                }
            }
            else if constexpr (BuiltForEquation(false, dim))
            {
                if (request.components == 5)
                    LaunchCartesianCells<Detail::VolumeSourceModel::PerfectGas, 5, dim>(stream, compact, modes, selected);
                else if (request.components == 6)
                    LaunchCartesianCells<Detail::VolumeSourceModel::PerfectGas, 6, dim>(stream, compact, modes, selected);
                else
                    LaunchCartesianCells<Detail::VolumeSourceModel::PerfectGas, 7, dim>(stream, compact, modes, selected);
            }
            CheckLaunch();
        }
    }
    template void AddVolumeSources(R::ExecutionContext, SourceRequestT<StoredVolumeSourceGeometry>, LocalRowSelection);
    template void AddVolumeSources(R::ExecutionContext, SourceRequestT<CartesianVolumeSourceGeometry<2>>, LocalRowSelection);
    template void AddVolumeSources(R::ExecutionContext, SourceRequestT<CartesianVolumeSourceGeometry<3>>, LocalRowSelection);
    template <class Cells>
    void ApplyVolumeSourceDerivative(R::ExecutionContext context, Cells cells, SourceInput source, decltype(SourceRequest::output) diagonal,
                                     index n, bool full, bool rowMajor, real scale)
    {
        R::ValidateViewDevices(context.device, cells, source, diagonal);
        DNDS_check_throw_info(cells.NumCell() == source.RowCount() && source.RowCount() == diagonal.RowCount() && source.Width() == n * n && diagonal.Width() == (full ? n * n : n) && (!source.data || source.data != diagonal.data),
                              "invalid source derivative block placement");
        if (!source.RowCount())
            return;
        R::CheckKernelArgumentBudget<Cells, SourceInput, decltype(diagonal), index, bool, bool, real>();
        ApplyDerivative<<<Blocks(source.RowCount() * diagonal.Width()), 128, 0, R::CUDAStream(context)>>>(cells, source, diagonal, n, full, rowMajor, scale);
        CheckLaunch();
    }
    void ApplyVolumeSourceDerivative(R::ExecutionContext context, SourceInput source, decltype(SourceRequest::output) diagonal,
                                     index n, bool full, bool rowMajor, real scale)
    {
        ApplyVolumeSourceDerivative(context, CellKernelDetail::SelectedRows{{}, source.RowCount()}, source, diagonal, n, full, rowMajor, scale);
    }
#define DNDS_INSTANTIATE_SOURCE_DERIVATIVE(Cells) \
    template void ApplyVolumeSourceDerivative(R::ExecutionContext, Cells, SourceInput, decltype(SourceRequest::output), index, bool, bool, real);
    DNDS_INSTANTIATE_SOURCE_DERIVATIVE(CellKernelDetail::SelectedRows)
    DNDS_INSTANTIATE_SOURCE_DERIVATIVE(CFV::StoredFiniteVolumeCellView)
    DNDS_INSTANTIATE_SOURCE_DERIVATIVE(CFV::CartesianFiniteVolumeCellView<2>)
    DNDS_INSTANTIATE_SOURCE_DERIVATIVE(CFV::CartesianFiniteVolumeCellView<3>)
#undef DNDS_INSTANTIATE_SOURCE_DERIVATIVE
    void AddRotationSource(R::ExecutionContext context, R::ArrayView<const real, false, R::FixedRows<1>> cells,
                           RigidFrameParameters frame, SourceInput means, SourceOutput output, SourceOutput low, bool produceLow, LocalRowSelection selected, int firstMomentum)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA, "CUDA rotation source requires a CUDA context");
        R::ValidateViewDevices(context.device, cells, means, output, selected);
        DNDS_check_throw_info((firstMomentum == 0 || firstMomentum == 1) && means.Width() >= firstMomentum + 4 && means.Width() <= firstMomentum + 6 && cells.RowCount() >= means.RowCount(), "CUDA rotation source shape differs");
        CheckTable(means, means.RowCount(), means.Width());
        CheckTable(output, means.RowCount(), means.Width());
        if (produceLow)
        {
            low.ValidateDevice(context.device);
            // The combined equation buffer may include RANS scalars. Rotation
            // contributes only to the three momentum components.
            CheckTable(low, means.RowCount(), means.Width());
        }
        R::CheckKernelArgumentBudget<decltype(cells), RigidFrameParameters, SourceInput, SourceOutput, SourceOutput, bool, LocalRowSelection, int>();
        if (!selected.RowCount() || !frame.moving)
            return;
        Rotation<<<Blocks(selected.RowCount()), 128, 0, ::DNDS::Runtime::CUDAStream(context)>>>(cells, frame, means, output, low, produceLow, selected, firstMomentum);
        CheckLaunch();
    }
}
