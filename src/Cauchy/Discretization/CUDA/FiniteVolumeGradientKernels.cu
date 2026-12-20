#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeGradientKernels.hpp"
#include "Cauchy/Discretization/GradientCharacteristicAction.hpp"
#include "Cauchy/Physics/PerfectGasPoint.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include "Cauchy/Discretization/CUDA/PositivityReduction.cuh"
#include "CFV/Math/WBAPScalar.hpp"
#include <cuda_runtime.h>

namespace DNDS::Cauchy::CUDA
{
    namespace R = Runtime;
    namespace
    {
        template <int Threads>
        struct InlineCharacteristicScratch
        {
            int codes[Threads / 32], details[Threads / 32], counts[Threads / 32];
            index rows[Threads / 32], points[Threads / 32];
        };
        template <int Threads>
        __device__ __forceinline__ void PublishInlineCharacteristics(NumericalStatus status, int fallbacks, GradientCharacteristicInputs output,
                                                                     InlineCharacteristicScratch<Threads> &scratch)
        {
            constexpr int Warps = Threads / 32;
            for (int offset = 16; offset > 0; offset /= 2)
            {
                const NumericalStatus other{NumericalError(__shfl_down_sync(0xffffffff, int(status.code), offset)),
                                            __shfl_down_sync(0xffffffff, status.detail, offset),
                                            index(__shfl_down_sync(0xffffffff, (long long)status.row, offset)),
                                            index(__shfl_down_sync(0xffffffff, (long long)status.point, offset))};
                const int otherCount = __shfl_down_sync(0xffffffff, fallbacks, offset);
                if ((threadIdx.x & 31) + offset < 32)
                {
                    status = PositivityReductionDetail::FirstFailure{}(status, other);
                    fallbacks += otherCount;
                }
            }
            if ((threadIdx.x & 31) == 0)
            {
                const int warp = threadIdx.x / 32;
                scratch.codes[warp] = int(status.code);
                scratch.details[warp] = status.detail;
                scratch.rows[warp] = status.row;
                scratch.points[warp] = status.point;
                scratch.counts[warp] = fallbacks;
            }
            __syncthreads();
            if (threadIdx.x == 0)
            {
                NumericalStatus result;
                int count = 0;
                for (int warp = 0; warp < Warps; ++warp)
                {
                    result = PositivityReductionDetail::FirstFailure{}(result, {NumericalError(scratch.codes[warp]), scratch.details[warp], scratch.rows[warp], scratch.points[warp]});
                    count += scratch.counts[warp];
                }
                output.preparationStatus(blockIdx.x, 0) = result;
                output.preparationFallbacks(blockIdx.x, 0) = count;
            }
        }
        template <int Components, int Dimension, bool CheckInverse, class Stencil>
        __global__ void MatrixFreeGradient(GradientLimiterGeometryT<Stencil> geometry, GradientMeans raw,
                                           GradientOutput output, LocalRowSelection selected, real centerWeight,
                                           GradientMeans means, GradientCharacteristicInputs preparation)
        {
            __shared__ InlineCharacteristicScratch<128> diagnostics;
            const auto &stencil = geometry.stencil(0, 0);
            const GradientStencilLimiterView<Stencil> plan{stencil, Dimension, stencil.metric.periodic};
            struct Values
            {
                GradientMeans input;
                index first = 0, count = 5;
                real threshold = 0, centerWeight;
                bool activated = false;
                GradientInput indicator;
            };
            const Values values{raw, 0, 5, 0, centerWeight, false, {}};
            const index vectorStart = 1;
            const CFV::Detail::GradientVectorRanges vectors{{&vectorStart, 1}};
            NumericalStatus status;
            int fallbacks = 0;
            for (index row = index(blockIdx.x) * blockDim.x + threadIdx.x; row < selected.RowCount(); row += index(gridDim.x) * blockDim.x)
            {
                real scratch[6 * Components * Dimension];
                const auto cell = selected.RowAt(row);
                if (!stencil.IsActive(cell))
                {
                    for (int j = 0; j < Components * Dimension; ++j)
                        output(cell, j) = 0;
                    continue;
                }
                CFV::Math::LimitGradientCell<Components, Dimension>(plan, vectors, values, output, cell,
                                                                    {scratch, 6 * Components * Dimension}, InlineCompactGradientAction<GradientMeans, Stencil>{stencil, means, preparation.gas, 0, cell, geometry.ownedCells, CheckInverse, status, fallbacks});
            }
            PublishInlineCharacteristics<128>(status, fallbacks, preparation, diagnostics);
        }
        template <int Components, class Stencil>
        __global__ void Barth(GradientLimiterGeometryT<Stencil> geometry, GradientMeans means, GradientInput source,
                              GradientOutput destination, LocalRowSelection selected, int dimension, int vectorStart, bool barth)
        {
            const auto &stencil = geometry.stencil(0, 0);
            for (index iRow = index(blockIdx.x) * blockDim.x + threadIdx.x; iRow < selected.RowCount(); iRow += index(gridDim.x) * blockDim.x)
            {
                const index iCell = selected.RowAt(iRow);
                if (!stencil.IsActive(iCell))
                {
                    for (int j = 0; j < Components * dimension; ++j)
                        destination(iCell, j) = 0;
                    continue;
                }
                std::array<real, Components> lower{}, upper{}, positive{}, negative{};
                for (int j = 0; j < Components; ++j)
                    lower[j] = upper[j] = means(iCell, j);
                if (barth)
                    for (rowsize slot = 0; slot < rowsize(stencil.topology.CellFaces(iCell).size()); ++slot)
                    {
                        const auto sample = stencil.GradientSample(iCell, slot);
                        const bool mirror = sample.other == UnInitIndex && stencil.mirrorBarthBounds && stencil.MirrorsBoundary(sample.face);
                        if (mirror || sample.other != UnInitIndex)
                        {
                            const index other = mirror ? iCell : sample.other;
                            std::array<real, Components> neighbor;
                            for (int j = 0; j < Components; ++j)
                                neighbor[j] = means(other, j);
                            if (mirror || sample.changesFrame)
                            {
                                const auto rotation = mirror ? GradientBoundaryReflection(stencil, sample.face) : Eigen::Map<const Geom::tGPoint>(sample.rotation.data()).eval();
                                const auto old = neighbor;
                                for (int d = 0; d < 3; ++d)
                                {
                                    neighbor[vectorStart + d] = 0;
                                    for (int k = 0; k < 3; ++k)
                                        neighbor[vectorStart + d] += rotation(d, k) * old[vectorStart + k];
                                }
                            }
                            for (int j = 0; j < Components; ++j)
                            {
                                lower[j] = std::min(lower[j], neighbor[j]);
                                upper[j] = std::max(upper[j], neighbor[j]);
                            }
                        }
                        const auto displacement = stencil.GradientDisplacement(iCell, slot);
                        for (int j = 0; j < Components; ++j)
                        {
                            real delta = 0;
                            for (int d = 0; d < dimension; ++d)
                                delta += source(iCell, j * dimension + d) * displacement[d];
                            positive[j] = std::max(positive[j], delta);
                            negative[j] = std::min(negative[j], delta);
                        }
                    }
                for (int j = 0; j < Components; ++j)
                {
                    real alpha = 1;
                    if (barth)
                    {
                        alpha = std::min(alpha, (upper[j] - means(iCell, j)) / (positive[j] + verySmallReal));
                        alpha = std::min(alpha, (means(iCell, j) - lower[j]) / (-negative[j] + verySmallReal));
                        alpha = std::max(real(0), std::min(real(1), alpha));
                    }
                    for (int d = 0; d < dimension; ++d)
                        destination(iCell, j * dimension + d) = alpha * source(iCell, j * dimension + d);
                }
            }
        }
        template <int Components, class Stencil>
        struct PointValues
        {
            std::array<real, Components> mean;
            std::array<Vector3, Components> gradients{};
            Runtime::ArrayView<const Stencil, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> stencil;
            index cell = 0;
            mutable index cachedPoint = -1;
            mutable Vector3 displacement{};
            GradientOutput stored;
            bool readStored = false;
            int dimension;
            DNDS_DEVICE_CALLABLE real operator()(index q, index j) const
            {
                real value = mean[j];
                if (cachedPoint != q)
                {
                    const auto point = stencil(0, 0).GradientDisplacement(cell, rowsize(q));
                    for (int d = 0; d < 3; ++d)
                        displacement[d] = point[d];
                    cachedPoint = q;
                }
                for (int d = 0; d < dimension; ++d)
                    value += (readStored ? stored(cell, j * dimension + d) : gradients[j][d]) * displacement[d];
                return value;
            }
        };
        template <int Components>
        struct MeanValues
        {
            const std::array<real, Components> &values;
            DNDS_DEVICE_CALLABLE real operator()(index, index j) const { return values[j]; }
        };
        template <int Components, class Stencil>
        DNDS_DEVICE_CALLABLE NumericalStatus PositiveCell(GradientLimiterGeometryT<Stencil> geometry, GradientInput means,
                                                          GradientOutput gradients, index iCell, GradientPositivityParameters p, real &outputBeta) noexcept
        {
            if (!geometry.stencil(0, 0).IsActive(iCell))
            {
                for (int j = 0; j < Components * p.dimension; ++j)
                    gradients(iCell, j) = 0;
                outputBeta = 1;
                return {};
            }
            PointValues<Components, Stencil> points;
            points.stencil = geometry.stencil;
            points.cell = iCell;
            points.dimension = p.dimension;
            for (int j = 0; j < Components; ++j)
            {
                points.mean[j] = means(iCell, j);
                for (int d = 0; d < p.dimension; ++d)
                    points.gradients[j][d] = gradients(iCell, j * p.dimension + d);
            }
            if (!p.bounds.Admissible(points.mean))
                return NumericalStatus{NumericalError::InvalidState, 1}.At(iCell);
            const MeanValues<Components> base{points.mean};
            const index begin = 0, end = index(geometry.stencil(0, 0).topology.CellFaces(iCell).size());
            real beta = p.bounds.ReconstructionFraction(points.mean, base, points, begin, end, p.betaPower, p.betaCutoff, 1, p.clippedPolicy);
            if (!(std::isfinite(beta) && beta >= 0 && beta <= 1))
                return NumericalStatus{NumericalError::InvalidState, 2}.At(iCell);
            const real ransScale = p.rans.Compute(base, points, 5, begin, end);
            if (!(std::isfinite(ransScale) && ransScale >= 0 && ransScale <= 1))
                return NumericalStatus{NumericalError::InvalidState, 3}.At(iCell);
            for (int j = 0; j < Components; ++j)
                for (int d = 0; d < p.dimension; ++d)
                    points.gradients[j][d] *= j < 5 ? beta : ransScale;
            points.stored = gradients;
            const auto publish = [&]()
            {
                for (int j = 0; j < Components; ++j)
                    for (int d = 0; d < p.dimension; ++d)
                        gradients(iCell, j * p.dimension + d) = points.gradients[j][d];
            };
            publish();
            points.readStored = true;
            const auto accepted = [&]()
            {
                bool good = true;
                for (index q = begin; q < end; ++q)
                    good = good && p.bounds.ClippedReferenceAdmissible(ThermalAdmissibilityDetail::PointRow<decltype(points)>{points, q});
                return good;
            };
            // PP POLICY -- retry the complete flow gradient, never individual
            // points/components. The actual endpoint predicate is unchanged.
            // Reuse the predicate for the published gradient: checking the
            // same stored values again after a successful loop exit is redundant.
            bool storedGood = accepted();
            for (int iteration = 0; iteration < 1000 && !storedGood; ++iteration)
            {
                const real previous = beta;
                beta = p.clippedPolicy == ReconstructionClippedReferencePolicy::FallbackToBase ? 0 : beta * .9;
                if (beta < p.betaCutoff)
                    beta = 0;
                if (!(previous > 0))
                    return NumericalStatus{NumericalError::InvalidState, 4}.At(iCell);
                for (int j = 0; j < 5; ++j)
                    for (int d = 0; d < p.dimension; ++d)
                        points.gradients[j][d] *= beta / previous;
                publish();
                storedGood = accepted();
            }
            if (!storedGood)
                return NumericalStatus{NumericalError::InvalidState, 5}.At(iCell);
            outputBeta = beta;
            return {};
        }
#include "Cauchy/Discretization/CUDA/GradientWBAPBarth.cuh"
#include "Cauchy/Discretization/CUDA/GradientMatrixFreeWBAPBarth.cuh"

        template <int Components, class Stencil>
        __global__ void Positive(GradientLimiterGeometryT<Stencil> geometry, GradientInput means, GradientOutput gradients,
                                 LocalRowSelection selected, GradientPositivityParameters p, ModalPositivitySummary partials)
        {
            NumericalStatus failure;
            index limited = 0;
            real minimum = 1;
            for (index iRow = index(blockIdx.x) * blockDim.x + threadIdx.x; iRow < selected.RowCount(); iRow += index(gridDim.x) * blockDim.x)
            {
                const index iCell = selected.RowAt(iRow);
                real beta = 1;
                const auto status = PositiveCell<Components>(geometry, means, gradients, iCell, p, beta);
                failure = PositivityReductionDetail::FirstFailure{}(failure, status);
                if (status && beta < 1)
                {
                    ++limited;
                    minimum = std::min(minimum, beta);
                }
            }
            PositivityReductionDetail::PublishPositivitySummary<128>({failure, limited, minimum}, partials);
        }
        template <class Cells>
        __global__ void Primitive(Cells cells, index firstCell, GradientInput input, GradientOutput output, PerfectGas gas, GradientStatus status)
        {
            for (index iCell = index(blockIdx.x) * blockDim.x + threadIdx.x; iCell < output.RowCount(); iCell += index(gridDim.x) * blockDim.x)
            {
                if (!cells.IsActive(firstCell + iCell))
                {
                    for (int j = 0; j < 5; ++j)
                        output(iCell, j) = 0;
                    status(iCell, 0) = {};
                    continue;
                }
                FlowState state;
                for (int j = 0; j < 5; ++j)
                    state[j] = input(iCell, j);
                const auto properties = TryPerfectGasPoint(gas, state, false);
                status(iCell, 0) = properties ? NumericalStatus{} : properties.status.At(iCell);
                if (properties)
                {
                    output(iCell, 0) = state[0];
                    for (int d = 0; d < 3; ++d)
                        output(iCell, 1 + d) = state[1 + d] / state[0];
                    output(iCell, 4) = properties.value.thermo.temperature;
                }
            }
        }
        unsigned Blocks(index count) { return unsigned(std::min<index>((count + 127) / 128, 1024)); }
        template <class Cells>
        __global__ void ZeroInactive(Cells cells, index firstCell, GradientOutput output)
        {
            for (index row = index(blockIdx.x) * blockDim.x + threadIdx.x; row < output.RowCount(); row += index(gridDim.x) * blockDim.x)
                if (!cells.IsActive(firstCell + row))
                    for (index j = 0; j < output.RowSize(row); ++j)
                        output(row, j) = 0;
        }
        void CheckLaunch() { DNDS_check_throw_info(cudaGetLastError() == cudaSuccess, "CUDA Cauchy gradient launch failed"); }
        template <class Stencil>
        void CheckGeometry(R::ExecutionContext context, const GradientLimiterGeometryT<Stencil> &geometry, index owned, int dimension)
        {
            geometry.stencil.ValidateDevice(context.device);
            DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && GradientDimensionMatches<Stencil>(dimension) &&
                                      geometry.stencil.RowCount() == 1 && geometry.stencil.Width() == 1 &&
                                      geometry.ownedCells == owned && geometry.allCells >= owned,
                                  "gradient geometry row space, dimension or device differs");
        }
        template <class View>
        void CheckTable(View view, index rows, index width)
        {
            DNDS_check_throw_info(view.kind == R::RowLayoutKind::Table && view.RowCount() == rows && view.Width() == width, "CUDA gradient table shape differs");
        }
    }
    template <class Stencil>
    void LimitPhysicalGradients(R::ExecutionContext context, GradientLimiterGeometryT<Stencil> geometry, GradientMeans means,
                                GradientInput source, GradientOutput destination, LocalRowSelection selected, int dimension, int vectorStart, bool barth, bool requireGhost)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && (dimension == 2 || dimension == 3), "CUDA gradient context/dimension differs");
        R::ValidateViewDevices(context.device, means, source, destination, selected);
        const index owned = means.owned.RowCount(), components = means.owned.Width();
        CheckGeometry(context, geometry, owned, dimension);
        DNDS_check_throw_info(components >= 4 && components <= 7 && vectorStart >= 0 && vectorStart + 3 <= components,
                              "CUDA gradients require a flow4/flow5 profile with its three-component velocity or momentum range");
        CheckTable(means.owned, owned, components);
        CheckTable(source, owned, components * dimension);
        CheckTable(destination, owned, components * dimension);
        if (barth && (requireGhost || means.ghost.RowCount()))
            CheckTable(means.ghost, geometry.allCells - owned, components);
        R::CheckKernelArgumentBudget<GradientLimiterGeometryT<Stencil>, GradientMeans, GradientInput, GradientOutput, LocalRowSelection, int, int, bool>();
        if (!selected.RowCount())
            return;
        const auto stream = ::DNDS::Runtime::CUDAStream(context);
        switch (components)
        {
        case 4:
            Barth<4><<<Blocks(selected.RowCount()), 128, 0, stream>>>(geometry, means, source, destination, selected, dimension, vectorStart, barth);
            break;
        case 5:
            Barth<5><<<Blocks(selected.RowCount()), 128, 0, stream>>>(geometry, means, source, destination, selected, dimension, vectorStart, barth);
            break;
        case 6:
            Barth<6><<<Blocks(selected.RowCount()), 128, 0, stream>>>(geometry, means, source, destination, selected, dimension, vectorStart, barth);
            break;
        case 7:
            Barth<7><<<Blocks(selected.RowCount()), 128, 0, stream>>>(geometry, means, source, destination, selected, dimension, vectorStart, barth);
            break;
        }
        CheckLaunch();
    }
    template <class Stencil>
    void LimitPositivePhysicalGradients(R::ExecutionContext context, GradientLimiterGeometryT<Stencil> geometry, GradientInput means,
                                        GradientOutput gradients, LocalRowSelection selected, GradientPositivityParameters p,
                                        ModalPositivitySummary partials)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && (p.dimension == 2 || p.dimension == 3), "CUDA gradient PP context/dimension differs");
        R::ValidateViewDevices(context.device, means, gradients, selected, partials, geometry.stencil);
        const index owned = means.RowCount(), components = means.Width();
        CheckGeometry(context, geometry, owned, p.dimension);
        DNDS_check_throw_info(components >= 5 && components <= 7 && p.bounds.components == components && p.bounds.flowFirst == 0 && p.bounds.independent == 0 &&
                                  p.bounds.speciesEnergies[0].empty() && p.bounds.speciesEnergies[1].empty() && p.rans.components + 5 == components &&
                                  p.betaPower >= 0 && std::isfinite(p.betaCutoff) && p.betaCutoff >= 0 && p.betaCutoff <= 1 &&
                                  (p.clippedPolicy == ReconstructionClippedReferencePolicy::FallbackToBase || p.clippedPolicy == ReconstructionClippedReferencePolicy::Backtracking) &&
                                  geometry.stencil.RowCount() == 1 && geometry.ownedCells == owned &&
                                  partials.status.RowCount() == GradientPositivitySummaryRows(selected.RowCount()) &&
                                  partials.count.RowCount() == partials.status.RowCount() && partials.minimum.RowCount() == partials.status.RowCount(),
                              "unsupported CUDA gradient PP profile/shape");
        CheckTable(means, owned, components);
        CheckTable(gradients, owned, components * p.dimension);
        R::CheckKernelArgumentBudget<GradientLimiterGeometryT<Stencil>, GradientInput, GradientOutput, LocalRowSelection, GradientPositivityParameters, ModalPositivitySummary>();
        if (!selected.RowCount())
            return;
        const auto stream = ::DNDS::Runtime::CUDAStream(context);
        switch (components)
        {
        case 5:
            Positive<5><<<Blocks(selected.RowCount()), 128, 0, stream>>>(geometry, means, gradients, selected, p, partials);
            break;
        case 6:
            Positive<6><<<Blocks(selected.RowCount()), 128, 0, stream>>>(geometry, means, gradients, selected, p, partials);
            break;
        case 7:
            Positive<7><<<Blocks(selected.RowCount()), 128, 0, stream>>>(geometry, means, gradients, selected, p, partials);
            break;
        }
        CheckLaunch();
    }
    index GradientPositivitySummaryRows(index selectedCells)
    {
        DNDS_check_throw_info(selectedCells >= 0, "gradient PP selected-cell count is negative");
        return index(Blocks(selectedCells));
    }
    template <class Stencil>
    void LimitMatrixFreePhysicalGradients(R::ExecutionContext context, GradientLimiterGeometryT<Stencil> geometry,
                                          GradientMeans raw, GradientOutput output,
                                          LocalRowSelection selected, int dimension, real centerWeight,
                                          GradientMeans means, GradientCharacteristicInputs preparation)
    {
        R::ValidateViewDevices(context.device, geometry.stencil, raw, means, output, selected,
                               preparation.preparationStatus, preparation.preparationFallbacks);
        DNDS_check_throw_info(dimension == 2 || dimension == 3, "matrix-free gradient dimension differs");
        const index components = output.Width() / dimension;
        CheckGeometry(context, geometry, output.RowCount(), dimension);
        preparation.gas.Validate();
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && (dimension == 2 || dimension == 3) &&
                                  components >= 5 && components <= 7 && output.Width() == dimension * components &&
                                  raw.owned.Width() == output.Width() && raw.owned.RowCount() == output.RowCount() &&
                                  std::isfinite(centerWeight) && centerWeight > 0,
                              "CUDA matrix-free gradient shape differs");
        CheckTable(raw.owned, output.RowCount(), output.Width());
        CheckTable(output, output.RowCount(), output.Width());
        CheckTable(means.owned, output.RowCount(), components);
        if (raw.ghost.RowCount() || means.ghost.RowCount())
        {
            CheckTable(raw.ghost, geometry.allCells - geometry.ownedCells, output.Width());
            CheckTable(means.ghost, geometry.allCells - geometry.ownedCells, components);
        }
        DNDS_check_throw_info(!output.data || (output.data != raw.owned.data && output.data != raw.ghost.data && output.data != means.owned.data && output.data != means.ghost.data), "matrix-free gradient output aliases an input");
        DNDS_check_throw_info(means.owned.Width() == components && means.owned.RowCount() == output.RowCount() &&
                                  preparation.preparationStatus.RowCount() == GradientPositivitySummaryRows(selected.RowCount()) &&
                                  preparation.preparationFallbacks.RowCount() == preparation.preparationStatus.RowCount(),
                              "inline characteristic summary shape differs");
        R::CheckKernelArgumentBudget<GradientLimiterGeometryT<Stencil>, GradientMeans, GradientOutput, LocalRowSelection, real, GradientMeans, GradientCharacteristicInputs>();
        if (!selected.RowCount())
            return;
        const auto stream = ::DNDS::Runtime::CUDAStream(context);
        const auto launch = [&](auto count, auto checked)
        {
            constexpr int n = decltype(count)::value;
            constexpr bool check = decltype(checked)::value;
            if (dimension == 3)
                MatrixFreeGradient<n, 3, check><<<Blocks(selected.RowCount()), 128, 0, stream>>>(geometry, raw, output, selected, centerWeight, means, preparation);
            else
                MatrixFreeGradient<n, 2, check><<<Blocks(selected.RowCount()), 128, 0, stream>>>(geometry, raw, output, selected, centerWeight, means, preparation);
        };
        const auto select = [&](auto count)
        {
            if (preparation.checkInverse)
                launch(count, std::true_type{});
            else
                launch(count, std::false_type{});
        };
        if (components == 5)
            select(std::integral_constant<int, 5>{});
        else if (components == 6)
            select(std::integral_constant<int, 6>{});
        else
            select(std::integral_constant<int, 7>{});
        CheckLaunch();
    }
    template <class Stencil>
    void LimitWBAPBarthPositivePhysicalGradients(R::ExecutionContext context, GradientLimiterGeometryT<Stencil> geometry,
                                                 GradientMeans means, GradientMeans raw, GradientOutput accepted,
                                                 LocalRowSelection selected, GradientPositivityParameters p,
                                                 ModalPositivitySummary partials, GradientCharacteristicInputs characteristic)
    {
        R::ValidateViewDevices(context.device, means, raw, accepted, selected, partials, geometry.stencil,
                               characteristic.forward, characteristic.inverse);
        const index owned = means.owned.RowCount();
        const index components = means.owned.Width();
        CheckGeometry(context, geometry, owned, p.dimension);
        const bool compact = characteristic.inlinePreparation;
        if (compact)
            characteristic.gas.Validate();
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && p.dimension == 3 &&
                                  components >= 5 && components <= 7 && p.bounds.components == components && p.bounds.flowFirst == 0 && p.bounds.independent == 0 &&
                                  p.bounds.speciesEnergies[0].empty() && p.bounds.speciesEnergies[1].empty() &&
                                  p.rans.components == components - 5 &&
                                  (compact || (components == 6 && p.rans.kind == Physics::RANS::ModelKind::SA)) &&
                                  geometry.stencil.RowCount() == 1 && geometry.ownedCells == owned &&
                                  partials.status.RowCount() == GradientPositivitySummaryRows(selected.RowCount()) &&
                                  partials.count.RowCount() == partials.status.RowCount() && partials.minimum.RowCount() == partials.status.RowCount() &&
                                  (compact || (characteristic.forward.Width() == 25 && characteristic.inverse.Width() == 25 &&
                                               characteristic.forward.RowCount() == characteristic.inverse.RowCount())) &&
                                  std::isfinite(characteristic.centerWeight) && characteristic.centerWeight > 0 &&
                                  p.betaPower >= 0 && std::isfinite(p.betaCutoff) && p.betaCutoff >= 0 && p.betaCutoff <= 1 &&
                                  (p.clippedPolicy == ReconstructionClippedReferencePolicy::FallbackToBase ||
                                   p.clippedPolicy == ReconstructionClippedReferencePolicy::Backtracking),
                              "unsupported CUDA fused WBAP/Barth/PP profile or shape");
        CheckTable(means.owned, owned, components);
        CheckTable(raw.owned, owned, 3 * components);
        if (raw.ghost.RowCount() || means.ghost.RowCount())
        {
            CheckTable(means.ghost, geometry.allCells - owned, components);
            CheckTable(raw.ghost, means.ghost.RowCount(), 3 * components);
        }
        CheckTable(accepted, owned, 3 * components);
        DNDS_check_throw_info(!accepted.data || (accepted.data != raw.owned.data && accepted.data != raw.ghost.data && accepted.data != means.owned.data && accepted.data != means.ghost.data), "fused gradient output aliases an input");
        R::CheckKernelArgumentBudget<GradientLimiterGeometryT<Stencil>, GradientMeans, GradientMeans, GradientOutput,
                                     LocalRowSelection, GradientPositivityParameters, ModalPositivitySummary, GradientCharacteristicInputs>();
        if (!selected.RowCount())
            return;
        if (compact)
        {
            R::ValidateViewDevices(context.device, characteristic.preparationStatus, characteristic.preparationFallbacks);
            DNDS_check_throw_info(characteristic.preparationStatus.RowCount() == partials.status.RowCount() &&
                                      characteristic.preparationFallbacks.RowCount() == partials.status.RowCount(),
                                  "inline characteristic summary shape differs");
        }
        const auto stream = ::DNDS::Runtime::CUDAStream(context);
        if (compact)
        {
            const auto launch = [&](auto count, auto checked)
            {
                constexpr int n = decltype(count)::value;
                constexpr bool check = decltype(checked)::value;
                constexpr int sharedBytes = 16 * 8 * (CompactGradientCharacteristics::Width + 1) * sizeof(real);
                DNDS_check_throw_info(cudaFuncSetAttribute(CompactGroupGradient<n, check, Stencil>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                           sharedBytes) == cudaSuccess,
                                      "inline characteristic shared-memory opt-in failed");
                CompactGroupGradient<n, check><<<Blocks(selected.RowCount()), 128, sharedBytes, stream>>>(
                    geometry, means, raw, accepted, selected, p, partials, characteristic);
            };
            const auto select = [&](auto count)
            {
                if (characteristic.checkInverse)
                    launch(count, std::true_type{});
                else
                    launch(count, std::false_type{});
            };
            if (components == 5)
                select(std::integral_constant<int, 5>{});
            else if (components == 6)
                select(std::integral_constant<int, 6>{});
            else
                select(std::integral_constant<int, 7>{});
        }
        else
            ComponentGroupGradient<8, 128><<<Blocks(selected.RowCount()), 128, 0, stream>>>(
                geometry, means, raw, accepted, selected, p, partials, characteristic);
        CheckLaunch();
    }
    template <class Cells>
    void FillPrimitiveMeans(R::ExecutionContext context, Cells cells, index firstCell, GradientInput input, GradientOutput output, PerfectGas gas, GradientStatus status)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA, "CUDA primitive means require a CUDA context");
        R::ValidateViewDevices(context.device, input, output, status);
        gas.Validate();
        cells.ValidateDevice(context.device);
        const index available = [&]
        { if constexpr (std::is_same_v<Cells, CellKernelDetail::SelectedRows>) return cells.NumCell(); else return cells.NumCellProc(); }();
        DNDS_check_throw_info(firstCell >= 0 && firstCell <= available && input.RowCount() <= available - firstCell && !CellKernelDetail::Aliases(cells, output.data), "primitive mean cell extent or alias differs");
        DNDS_check_throw_info(input.Width() >= 5 && input.Width() <= 7 && status.RowCount() == input.RowCount(), "CUDA primitive mean shape differs");
        CheckTable(input, input.RowCount(), input.Width());
        CheckTable(output, input.RowCount(), 5);
        R::CheckKernelArgumentBudget<Cells, index, GradientInput, GradientOutput, PerfectGas, GradientStatus>();
        if (!output.RowCount())
            return;
        Primitive<<<Blocks(output.RowCount()), 128, 0, ::DNDS::Runtime::CUDAStream(context)>>>(cells, firstCell, input, output, gas, status);
        CheckLaunch();
    }
    void FillPrimitiveMeans(R::ExecutionContext c, GradientInput in, GradientOutput out, PerfectGas gas, GradientStatus status)
    {
        FillPrimitiveMeans(c, CellKernelDetail::SelectedRows{{}, in.RowCount()}, 0, in, out, gas, status);
    }
    template <class Cells>
    void ZeroInactiveGradientRows(R::ExecutionContext context, Cells cells, index firstCell, GradientOutput output)
    {
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA, "CUDA inactive gradient publication requires a CUDA context");
        cells.ValidateDevice(context.device);
        output.ValidateDevice(context.device);
        DNDS_check_throw_info(firstCell >= 0 && firstCell <= cells.NumCellProc() &&
                                  output.RowCount() <= cells.NumCellProc() - firstCell &&
                                  !CellKernelDetail::Aliases(cells, output.data),
                              "inactive gradient cell extent or alias differs");
        R::CheckKernelArgumentBudget<Cells, index, GradientOutput>();
        if constexpr (!std::is_same_v<Cells, CFV::StoredFiniteVolumeCellView>)
        {
            if (!output.RowCount())
                return;
            ZeroInactive<<<Blocks(output.RowCount()), 128, 0, R::CUDAStream(context)>>>(cells, firstCell, output);
            CheckLaunch();
        }
    }
    template void ZeroInactiveGradientRows(R::ExecutionContext, CFV::StoredFiniteVolumeCellView, index, GradientOutput);
    template void ZeroInactiveGradientRows(R::ExecutionContext, CFV::CartesianFiniteVolumeCellView<2>, index, GradientOutput);
    template void ZeroInactiveGradientRows(R::ExecutionContext, CFV::CartesianFiniteVolumeCellView<3>, index, GradientOutput);
#define DNDS_INSTANTIATE_GRADIENT(Stencil)                                                                                                                                                                            \
    template void LimitPhysicalGradients(R::ExecutionContext, GradientLimiterGeometryT<Stencil>, GradientMeans, GradientInput, GradientOutput, LocalRowSelection, int, int, bool, bool);                              \
    template void LimitPositivePhysicalGradients(R::ExecutionContext, GradientLimiterGeometryT<Stencil>, GradientInput, GradientOutput, LocalRowSelection, GradientPositivityParameters, ModalPositivitySummary);     \
    template void LimitMatrixFreePhysicalGradients(R::ExecutionContext, GradientLimiterGeometryT<Stencil>, GradientMeans, GradientOutput, LocalRowSelection, int, real, GradientMeans, GradientCharacteristicInputs); \
    template void LimitWBAPBarthPositivePhysicalGradients(R::ExecutionContext, GradientLimiterGeometryT<Stencil>, GradientMeans, GradientMeans, GradientOutput, LocalRowSelection, GradientPositivityParameters, ModalPositivitySummary, GradientCharacteristicInputs);
    DNDS_INSTANTIATE_GRADIENT(FiniteVolumeStencilView)
    DNDS_INSTANTIATE_GRADIENT(CartesianFiniteVolumeStencilView<2>)
    DNDS_INSTANTIATE_GRADIENT(CartesianFiniteVolumeStencilView<3>)
#undef DNDS_INSTANTIATE_GRADIENT
#define DNDS_INSTANTIATE_PRIMITIVE(Cells) \
    template void FillPrimitiveMeans(R::ExecutionContext, Cells, index, GradientInput, GradientOutput, PerfectGas, GradientStatus);
    DNDS_INSTANTIATE_PRIMITIVE(CFV::StoredFiniteVolumeCellView)
    DNDS_INSTANTIATE_PRIMITIVE(CFV::CartesianFiniteVolumeCellView<2>)
    DNDS_INSTANTIATE_PRIMITIVE(CFV::CartesianFiniteVolumeCellView<3>)
    DNDS_INSTANTIATE_PRIMITIVE(CellKernelDetail::SelectedRows)
#undef DNDS_INSTANTIATE_PRIMITIVE

}
