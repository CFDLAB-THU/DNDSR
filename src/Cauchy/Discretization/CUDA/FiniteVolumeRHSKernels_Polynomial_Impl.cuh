#pragma once
#include "DNDS/Runtime/Execution/CUDAStream.hpp"
// Private CUDA implementation: included only by generated one-shape TUs.
#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels_Shapes.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels_CartesianModal.cuh"
#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels_Faces.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include <cuda_runtime.h>
#include <cuda_pipeline.h>

namespace DNDS::Cauchy::CUDA::Detail
{
    using RHSGeometryView = Runtime::ArrayView<const RHSGeometry, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    using RHSParametersView = Runtime::ArrayView<const RHSKernelParameters, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;

    template <int Modes>
    void LaunchModalCTA128(const RHSFaceLaunch &launch);

    /// Shared staging and reduction preserve complete face order.
    template <int Components, int Modes, int Dimension, int MaxThreads, class GeometryView>
    __global__ __launch_bounds__(MaxThreads) void PerfectGasFluxCTASegments(
        const __grid_constant__ GeometryView publication, const __grid_constant__ RHSParametersView parameters,
        const __grid_constant__ RHSKernelControls controls, const __grid_constant__ RHSShapeFields<Components, Modes, Dimension> fields,
        const __grid_constant__ RHSFaceOutputsT<Runtime::FixedRows<Components, Components>> output,
        const __grid_constant__ RHSFacePackageView prepared)
    {
        extern __shared__ real shared[];
        const index stageWords = index(prepared.maximumFaces) * 2 * prepared.shape.width;
        real *high = shared + stageWords * (controls.doubleBuffer ? 2 : 1);
        real *low = high + Components * int(blockDim.x);
        unsigned char *tail = reinterpret_cast<unsigned char *>(low + (controls.produceLow ? Components * int(blockDim.x) : 0));
        int *codes = reinterpret_cast<int *>(tail);
        int *details = codes + int(blockDim.x);
        index *rows = reinterpret_cast<index *>(details + int(blockDim.x));
        index *points = rows + int(blockDim.x);
        index *fallback = points + int(blockDim.x);
        const auto &geometry = publication(0, 0);
        const auto &physics = parameters(0, 0);
        const auto stage = [&](RHSFacePackage package, SpanView<real, false> bank)
        {
            if constexpr (Dimension == 3 && (Modes == 9 || (Components == 5 && Modes == 19)))
            {
                // Reuse each face descriptor for a warp's contiguous staging
                // words. The existing shared banks and point order are unchanged.
                for (int slot = int(threadIdx.x) / 32; slot < package.faces; slot += int(blockDim.x) / 32)
                {
                    const auto face = prepared.segments(package.firstSegment + slot, 0);
                    const auto parents = geometry.stencil.topology.FaceCells(geometry.stencil.stencilFaces(face.auxiliaryFace, 0));
                    for (int word = int(threadIdx.x) % 32; word < 2 * prepared.shape.width; word += 32)
                    {
                        const int side = word / prepared.shape.width;
                        const int column = word % prepared.shape.width;
                        const index iWord = index(slot) * 2 * prepared.shape.width + word;
                        const real *source = FaceStageSource(fields, controls, prepared.shape, parents[side], column);
                        if (source)
                        {
#if __CUDA_ARCH__ >= 800
                            __pipeline_memcpy_async(&bank[iWord], source, sizeof(real));
#else
                            bank[iWord] = *source;
#endif
                        }
                        else
                            bank[iWord] = 0;
                    }
                }
            }
            else
            {
                const index words = index(package.faces) * 2 * prepared.shape.width;
                for (index iWord = threadIdx.x; iWord < words; iWord += int(blockDim.x))
                {
                    const int slot = int(iWord / (2 * prepared.shape.width));
                    const int side = int(iWord / prepared.shape.width) % 2;
                    const int column = int(iWord % prepared.shape.width);
                    const auto face = prepared.segments(package.firstSegment + slot, 0);
                    // Staging needs only canonical parent IDs, not a quadrature
                    // sample's metric, boundary or periodic point data.
                    const auto parents = geometry.stencil.topology.FaceCells(geometry.stencil.stencilFaces(face.auxiliaryFace, 0));
                    const real *source = FaceStageSource(fields, controls, prepared.shape,
                                                         parents[side], column);
                    if (source)
                    {
#if __CUDA_ARCH__ >= 800
                        __pipeline_memcpy_async(&bank[iWord], source, sizeof(real));
#else
                        bank[iWord] = *source;
#endif
                    }
                    else
                        bank[iWord] = 0;
                }
            }
#if __CUDA_ARCH__ >= 800
            __pipeline_commit();
#endif
        };
        int activeBank = 0;
        if (controls.doubleBuffer && blockIdx.x < prepared.packages.RowCount())
            stage(prepared.packages(blockIdx.x, 0), {shared, stageWords});
        for (index iPackage = blockIdx.x; iPackage < prepared.packages.RowCount(); iPackage += gridDim.x)
        {
            const auto package = prepared.packages(iPackage, 0);
            const SpanView<real, false> bank{shared + activeBank * stageWords, stageWords};
            if (!controls.doubleBuffer)
                stage(package, bank);
#if __CUDA_ARCH__ >= 800
            __pipeline_wait_prior(0);
#endif
            __syncthreads();
            const index next = iPackage + gridDim.x;
            if (controls.doubleBuffer && next < prepared.packages.RowCount())
                stage(prepared.packages(next, 0), {shared + (1 - activeBank) * stageWords, stageWords});
            int ownSlot = -1;
            RHSFaceSegment segment{};
            for (int slot = 0; slot < package.faces; ++slot)
            {
                const auto candidate = prepared.segments(package.firstSegment + slot, 0);
                if (int(threadIdx.x) >= candidate.firstLane && int(threadIdx.x) < candidate.firstLane + candidate.lanes)
                {
                    ownSlot = slot;
                    segment = candidate;
                    break;
                }
            }
            const int localLane = ownSlot >= 0 ? int(threadIdx.x) - segment.firstLane : 0;
            constexpr bool cartesianModal = MaxThreads == 128 && std::is_same_v<std::decay_t<decltype(geometry)>, CartesianRHSGeometry<3>>;
            using Modal = std::conditional_t<cartesianModal, CartesianModalCTAOperands<Modes>, ModalCTAOperands<Modes>>;
            using Operands = std::conditional_t<MaxThreads == 128, Modal, StagedFaceFields<Components, Modes, Dimension>>;
            Operands staged{fields, {}};
            index firstPoint = 0;
            if (ownSlot >= 0)
            {
                const index face = geometry.stencil.stencilFaces(segment.auxiliaryFace, 0);
                const auto parents = geometry.stencil.topology.FaceCells(face);
                BindFaceStage(staged, bank, prepared.shape, ownSlot, parents[0], controls);
                firstPoint = geometry.FaceBegin(face);
                if constexpr (MaxThreads == 128)
                {
                    staged.face = face;
                    staged.parents = {parents[0], parents[1]};
                    if constexpr (cartesianModal)
                        staged.BindGeometry(geometry, controls, segment, package.tiles, firstPoint);
                }
            }
            std::array<real, Components> total{}, totalLow{};
            index totalFallback = 0;
            NumericalStatus faceFailure;
            const bool warpTree = controls.reduction == RHSFaceReduction::WarpTree && package.warpContained;
            for (int tile = 0; tile < package.tiles; ++tile)
            {
                std::array<real, Components> value{}, valueLow{};
                index localFallback = 0;
                NumericalStatus failure;
                const index q = index(tile) * segment.lanes + localLane;
                if (ownSlot >= 0 && q < segment.points)
                    failure = physics.physics.rans.Supported() && physics.physics.rans.ComponentNumber() + 5 == Components && physics.physics.dimension == Dimension &&
                                      (!controls.viscous || physics.physics.viscous)
                                  ? EvaluateFacePoint<Components, real, real, real>(geometry, physics, controls, staged, output,
                                                                                    segment.auxiliaryFace, firstPoint + q, value, valueLow, localFallback)
                                  : NumericalStatus{NumericalError::InvalidInput, 1};
                if (!warpTree)
                    for (int j = 0; j < Components; ++j)
                    {
                        high[Components * threadIdx.x + j] = value[j];
                        if (controls.produceLow)
                            low[Components * threadIdx.x + j] = valueLow[j];
                    }
                codes[threadIdx.x] = int(failure.code);
                details[threadIdx.x] = failure.detail;
                rows[threadIdx.x] = failure.row;
                points[threadIdx.x] = failure.point;
                fallback[threadIdx.x] = localFallback;
                __syncthreads();
                if (ownSlot >= 0 && localLane == 0)
                    for (int lane = 0; lane < segment.lanes; ++lane)
                    {
                        const int row = segment.firstLane + lane;
                        const NumericalStatus pointFailure{NumericalError(codes[row]), details[row], rows[row], points[row]};
                        if (faceFailure && !pointFailure)
                            faceFailure = pointFailure;
                        totalFallback += fallback[row];
                    }
                if (controls.reduction == RHSFaceReduction::Serial)
                {
                    if (ownSlot >= 0 && localLane == 0)
                        for (int lane = 0; lane < segment.lanes; ++lane)
                            for (int j = 0; j < Components; ++j)
                            {
                                total[j] += high[Components * (segment.firstLane + lane) + j];
                                if (controls.produceLow)
                                    totalLow[j] += low[Components * (segment.firstLane + lane) + j];
                            }
                }
                else if (warpTree)
                {
                    // All lanes participate. The setup proves that every
                    // active addition stays inside its face segment and warp.
                    for (int stride = 1; stride < package.maximumLanes; stride *= 2)
                    {
                        const bool add = ownSlot >= 0 && localLane % (2 * stride) == 0 &&
                                         localLane + stride < segment.lanes;
                        for (int j = 0; j < Components; ++j)
                        {
                            const real peer = __shfl_down_sync(0xffffffffu, value[j], stride);
                            if (add)
                                value[j] += peer;
                            if (controls.produceLow)
                            {
                                const real peerLow = __shfl_down_sync(0xffffffffu, valueLow[j], stride);
                                if (add)
                                    valueLow[j] += peerLow;
                            }
                        }
                    }
                    if (ownSlot >= 0 && localLane == 0)
                        for (int j = 0; j < Components; ++j)
                        {
                            total[j] += value[j];
                            if (controls.produceLow)
                                totalLow[j] += valueLow[j];
                        }
                }
                else
                {
                    // CTA-packed faces may cross a warp. Each fixed tree
                    // level publishes shared partials before the next one;
                    // a warp-only segmented primitive cannot perform this
                    // cross-warp merge on its own.
                    const int treeWidth = controls.reduction == RHSFaceReduction::Segmented ? int(blockDim.x) : package.maximumLanes;
                    for (int stride = 1; stride < treeWidth; stride *= 2)
                    {
                        if (ownSlot >= 0 && localLane % (2 * stride) == 0 && localLane + stride < segment.lanes)
                            for (int j = 0; j < Components; ++j)
                            {
                                high[Components * threadIdx.x + j] += high[Components * (threadIdx.x + stride) + j];
                                if (controls.produceLow)
                                    low[Components * threadIdx.x + j] += low[Components * (threadIdx.x + stride) + j];
                            }
                        __syncthreads();
                    }
                    if (ownSlot >= 0 && localLane == 0)
                        for (int j = 0; j < Components; ++j)
                        {
                            total[j] += high[Components * threadIdx.x + j];
                            if (controls.produceLow)
                                totalLow[j] += low[Components * threadIdx.x + j];
                        }
                }
                __syncthreads();
            }
            if (ownSlot >= 0 && localLane == 0)
            {
                output.status(segment.auxiliaryFace, 0) = faceFailure;
                output.fallbackCounts(segment.auxiliaryFace, 0) = totalFallback;
                if (faceFailure)
                    for (int j = 0; j < Components; ++j)
                    {
                        output.high(segment.auxiliaryFace, j) = total[j];
                        if (controls.produceLow)
                            output.low(segment.auxiliaryFace, j) = totalLow[j];
                    }
            }
            __syncthreads(); // bank/scratch retirement before next package
            if (controls.doubleBuffer)
                activeBank = 1 - activeBank;
        }
    }

    template <int Width>
    using NativeThreadRows = Runtime::PairReadView<real, Runtime::AccessBoundsChecks,
                                                   Runtime::FixedRows<(Width ? Width : 1), (Width ? Width : 1)>>;

    // Without row hoisting keep pointers into the grid-constant input.
    // These never reference a temporary projected field or a per-face copy.
    template <int Width>
    struct BorrowedFaceRows
    {
        const NativeThreadRows<Width> *pair = nullptr;
        __device__ __forceinline__ auto operator[](index cell) const { return (*pair)[cell]; }
        __device__ __forceinline__ real operator()(index cell, index column) const { return (*pair)(cell, column); }
    };

    template <int Width>
    struct BoundFaceRows
    {
        using Row = typename NativeThreadRows<Width>::RowType;
        index own = UnInitIndex;
        Row left, right;
        __device__ __forceinline__ Row operator[](index cell) const { return cell == own ? left : right; }
        __device__ __forceinline__ real operator()(index cell, index column) const { return (*this)[cell][column]; }
    };

    template <int C, int M, int D, bool Bind>
    __device__ __forceinline__ auto ThreadOperands(const RHSShapeFields<C, M, D> &input, const RHSKernelControls &controls,
                                                   const FiniteVolumeDetail::SampleRecord &anchor)
    {
        // The pitched prepared-mean prefix stays in the launch parameters.
        using Prepared = const decltype(input.preparedMean) &;
        using Native = StaticFaceOperands<C, M, D, BorrowedFaceRows, Prepared>;
        using Bound = StaticFaceOperands<C, M, D, BoundFaceRows, Prepared>;
        std::conditional_t<Bind, Bound, Native> fields{input, input.preparedMean};
        const auto source = [&](const auto &pair)
        {
            using Pair = std::decay_t<decltype(pair)>;
            constexpr int width = int(Pair::row_width);
            if constexpr (Bind)
            {
                using Row = typename Pair::RowType;
                return BoundFaceRows<width>{
                    anchor.cell, pair.RowCount() ? pair[anchor.cell] : Row{},
                    pair.RowCount() && anchor.other != UnInitIndex ? pair[anchor.other] : Row{}};
            }
            else
                return BorrowedFaceRows<width>{&pair};
        };
        fields.mean = source(input.mean);
        if constexpr (M == 0)
        {
            fields.gradients = source(input.reconstruction);
            if (controls.distinctViscous && !controls.primitiveGradient)
                fields.viscousGradients = source(input.viscous.gradients);
        }
        else
        {
            fields.coefficients = source(input.reconstruction);
            if (controls.distinctViscous && !controls.primitiveGradient)
                fields.viscousCoefficients = source(input.viscous.coefficients);
        }
        if (controls.primitiveGradient)
            fields.primitiveGradients = source(input.viscous.primitive);
        fields.waveJump = source(input.waveJump);
        fields.pressureMinimum = source(input.pressureMinimum);
        return fields;
    }

    template <bool Bind, int C, int M, int D, class Output, class Geometry>
    __device__ __forceinline__ NumericalStatus EvaluateThreadFace(const Geometry &geometry, const RHSKernelParameters &physics,
                                                                  const RHSKernelControls &controls, const RHSShapeFields<C, M, D> &input,
                                                                  const Output &output, index face, index &fallbacks)
    {
        const auto anchor = geometry.FaceAnchor(face);
        const auto point = ThreadOperands<C, M, D, Bind>(input, controls, anchor);
        return EvaluateFace<C, real, real, real>(geometry, physics, controls, point, output, face, fallbacks);
    }

    template <int Components, int Modes, int Dimension, class GeometryView>
    __global__ void PerfectGasFluxFaceThreads(
        const __grid_constant__ GeometryView publication, const __grid_constant__ RHSParametersView parameters,
        const __grid_constant__ RHSKernelControls controls, const __grid_constant__ RHSShapeFields<Components, Modes, Dimension> fields,
        const __grid_constant__ RHSFaceOutputsT<Runtime::FixedRows<Components, Components>> output,
        const __grid_constant__ RHSIndices selected)
    {
        const auto &geometry = publication(0, 0);
        const auto &physics = parameters(0, 0);
        const index thread = index(blockIdx.x) * blockDim.x + threadIdx.x;
        // Resolve only the index inside Visit. The full numerical body would
        // otherwise instantiate a large callback frame for each row shape.
        const auto count = selected.RowCount();
        for (index row = thread; row < count; row += index(gridDim.x) * blockDim.x)
        {
            const index face = selected.RowAt(row);
            index fallbacks = 0;
            NumericalStatus status{NumericalError::InvalidInput, 1};
            if (physics.physics.rans.Supported() && physics.physics.rans.ComponentNumber() + 5 == Components &&
                physics.physics.dimension == Dimension && (!controls.viscous || physics.physics.viscous))
            {
                status = controls.hoistFaceRows
                             ? EvaluateThreadFace<true>(geometry, physics, controls, fields, output, face, fallbacks)
                             : EvaluateThreadFace<false>(geometry, physics, controls, fields, output, face, fallbacks);
            }
            output.status(face, 0) = status;
            output.fallbackCounts(face, 0) = fallbacks;
        }
    }

    /// Resolve typed operand roles once; numerical work contains no host access,
    /// allocation, lease acquisition or synchronization.
    template <int Components, int Modes, int Dimension, int MaxThreads = 512>
    void LaunchRHSShape(const RHSFaceLaunch &a)
    {
        static_assert(Components >= 5 && Components <= 7 && (Dimension == 2 || Dimension == 3));
        DNDS_check_throw_info(a.controls.components == Components && a.controls.dimension == Dimension &&
                                  ((Modes == 0 && (a.controls.direct || a.controls.firstOrder)) ||
                                   (Modes > 0 && !a.controls.direct && !a.controls.firstOrder && a.controls.modes == Modes)) &&
                                  (a.controls.mapping == RHSFaceMapping::CTASegments || a.controls.mapping == RHSFaceMapping::Thread),
                              "CUDA RHS static C/M/D launch does not match the validated profile");
        if constexpr (MaxThreads == 512 && Components == 5 && Dimension == 3 && (Modes == 9 || Modes == 19))
            if (a.controls.mapping == RHSFaceMapping::CTASegments && a.controls.blockSize == 128)
                return LaunchModalCTA128<Modes>(a);
        const auto fields = ProjectRHSShapeFields<Components, Modes, Dimension>(a.controls, a.fields);
        const auto output = ProjectRHSOutputs<Components>(a.output);
        a.geometry.VisitDimensionView<Dimension>([&](auto publication)
                                                 {
        if constexpr (MaxThreads == 512)
        {
            if (a.controls.mapping == RHSFaceMapping::Thread)
            {
                Runtime::CheckKernelArgumentBudget<RHSGeometryView, RHSParametersView, RHSKernelControls,
                                                   decltype(fields), decltype(output), RHSIndices>();
                const index blocks = std::min<index>((a.selected.RowCount() + a.controls.blockSize - 1) / a.controls.blockSize,
                                                     a.controls.gridBlocks ? a.controls.gridBlocks : 1024);
                const auto form = Modes > 0 ? ReconstructionForm::Modal
                                            : (!a.controls.firstOrder && a.controls.linear
                                                   ? ReconstructionForm::DirectGradient
                                                   : ReconstructionForm::MeanOnly);
                PerfectGasFluxFaceThreads<Components, Modes, Dimension>
                    <<<unsigned(blocks), a.controls.blockSize, 0, Runtime::CUDAStream(a.context)>>>(
                        publication, a.parameters, a.ThreadControls(form), fields, output, a.selected);
                return;
            }
        }
        Runtime::CheckKernelArgumentBudget<RHSGeometryView, RHSParametersView, RHSKernelControls,
                                           decltype(fields), decltype(output), RHSFacePackageView>();
        PerfectGasFluxCTASegments<Components, Modes, Dimension, MaxThreads>
            <<<a.segmentBlocks, a.controls.blockSize, a.packages.sharedBytes, Runtime::CUDAStream(a.context)>>>(
                publication, a.parameters, a.controls, fields, output, a.packages); });
    }
}
