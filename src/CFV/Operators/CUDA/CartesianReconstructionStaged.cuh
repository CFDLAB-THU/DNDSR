#pragma once

#include "CFV/Operators/CUDA/ReconstructionDeviceKernels_Staged.cuh"
#include "CFV/Detail/CartesianReconstructionKernels.hpp"
#include "CFV/Detail/CartesianRadialReconstructionKernels.hpp"

namespace DNDS::CFV::Detail::CartesianStaged
{
    /// Geometry remains compact and immutable. Only the current cell's shared
    /// face map and coefficient row are staged, never a per-cell operator bank.
    template <bool Pipeline, bool Warp, int dim>
    __device__ void StageEntry(const CartesianSweepOperands<dim> &view,
                               const CartesianReconstructionCellTemplate &entry,
                               index cell, const Geom::TreeOverset::ActiveFaceIncidence &link,
                               real *destination, int rank, int teamSize,
                               CartesianRadialReconstructionRow<dim> *radial, int *failure)
    {
        const auto topology = view.geometry.BorrowTopology();
        const auto other = link.neighbor;
        const int modes = view.bank.modes, width = modes * int(view.components);
        if (other == cell || *failure)
            return;
        if (radial)
        {
            if (rank == 0 && (!radial->PrepareFace(link) || !radial->ProjectFace(view.quantizedSweepMaps)))
                *failure = 1;
            Staged::Join<Warp>();
            if (*failure)
                return;
            for (int i = rank; i < modes * modes; i += teamSize)
                destination[i] = radial->coupling[i];
            for (int i = rank; i < modes; i += teamSize)
                destination[modes * modes + width + i] = radial->mean[i];
            for (int i = rank; i < modes * radial->nq; i += teamSize)
                destination[modes * modes + width + modes + i] = radial->injection[i];
            Staged::Join<Warp>();
        }
        else
        {
            if (other == UnInitIndex)
                return;
            const auto ordinal = view.Ordinal(entry, topology, cell, link);
            const auto row = view.sweep.FaceRow(entry, ordinal);
            for (int i = rank; i < modes * modes; i += teamSize)
                if (view.sweep.matrices32.data)
                    Staged::CopyWord<Pipeline>(destination + i, &view.sweep.matrices32(row, i));
                else
                    Staged::CopyWord<Pipeline>(destination + i, &view.sweep.matrices(row, i));
        }
        if (other == UnInitIndex)
            return;
        for (int i = rank; i < width; i += teamSize)
            Staged::CopyWord<Pipeline>(destination + modes * modes + i, &view.coefficients(other, i));
    }

    template <class Scalar, bool Warp>
    __device__ void Convert(real *slot, int modes, int width, bool quantized, int rank, int teamSize)
    {
        static_assert(sizeof(Staged::Word<Scalar>) == sizeof(real));
        auto *values = reinterpret_cast<Staged::Word<Scalar> *>(slot);
        for (int i = rank; i < modes * modes + width; i += teamSize)
        {
            real value;
            if (i < modes * modes && quantized)
            {
                float stored;
                memcpy(&stored, slot + i, sizeof(stored));
                value = stored;
            }
            else
                value = slot[i];
            values[i].value = DNDS::Math::ScalarCast<Scalar>(value);
        }
        Staged::Join<Warp>();
    }

    template <int dim, class Arguments, class Scalar, bool Warp, bool Tensor, bool TF32, bool Pipeline, bool FullUpdate>
    __global__ void Sweep(const __grid_constant__ Arguments arguments, Runtime::ArrayView<int> status, int teamWords)
    {
        static_assert(!Tensor || Warp);
        const auto view = arguments.Borrow();
        extern __shared__ __align__(32) real shared[];
        const int team = Warp ? int(threadIdx.x / 32) : 0;
        const int rank = Warp ? int(threadIdx.x % 32) : int(threadIdx.x);
        const int teamSize = Warp ? 32 : int(blockDim.x), teams = Warp ? int(blockDim.x / 32) : 1;
        real *local = shared + team * teamWords;
        auto *failure = reinterpret_cast<int *>(local);
        // All members of a cooperative team observe the same entry status.
        // Later failures invalidate the transaction, but never diverge barriers.
        if (rank == 0)
            *failure = atomicAdd(&status(0, 0), 0);
        Staged::Join<Warp>();
        if (*failure)
            return;
        local += 4;
        const int modes = view.bank.modes, width = modes * int(view.components);
        const int entryWords = modes * modes + width + (view.geometry.axisymmetric ? modes * (1 + int(view.geometry.faceRule.RowCount())) : 0);
        const int slots = Pipeline ? 2 : 1;
        auto *right = reinterpret_cast<Staged::Word<Scalar> *>(local + slots * entryWords);
        const int tileOffset = ((slots * entryWords + width + 3) / 4) * 4;
        using Tile = std::conditional_t<TF32, Staged::TF32Tile, Algebra::CUDA::FP64Tile8>;
        auto *tile = reinterpret_cast<Tile *>(local + tileOffset);
        const int radialOffset = tileOffset + (Tensor ? int(sizeof(Tile) / sizeof(real)) : 0);
        auto *radial = view.geometry.axisymmetric ? reinterpret_cast<CartesianRadialReconstructionRow<dim> *>(local + radialOffset) : nullptr;
        const auto topology = view.geometry.BorrowTopology();
        const index stride = index(gridDim.x) * teams;
        for (index work = index(blockIdx.x) * teams + team; work < view.count; work += stride)
        {
            const index cell = view.all ? work : view.selected(work, 0);
            if (!topology.IsActive(cell))
                continue;
            if constexpr (dim == 3)
                if (arguments.exceptionsOnly && view.sweep.routes.Interior(cell))
                    continue;
            if (rank == 0)
                *failure = 0;
            Staged::Join<Warp>();
            const real penalty = view.limited ? view.alpha(cell, 0) : 0;
            const real weight = view.relaxation * (1 - penalty);
            if (weight == 0)
            {
                for (int i = rank; i < width; i += teamSize)
                {
                    real result;
                    if constexpr (FullUpdate)
                    {
                        const Scalar r = DNDS::Math::ScalarCast<Scalar>(view.relaxation), p = DNDS::Math::ScalarCast<Scalar>(penalty);
                        Scalar value = (Scalar(1) - r) * DNDS::Math::ScalarCast<Scalar>(view.coefficients(cell, i));
                        if (penalty > 0)
                            value += r * p * DNDS::Math::ScalarCast<Scalar>(view.target(cell, i));
                        result = DNDS::Math::ScalarCast<real>(value);
                    }
                    else
                    {
                        result = (1 - view.relaxation) * view.coefficients(cell, i);
                        if (penalty > 0)
                            result += view.relaxation * penalty * view.target(cell, i);
                    }
                    if (!std::isfinite(result))
                        atomicExch(&status(0, 0), 1);
                    view.output(cell, i) = result;
                }
                Staged::Join<Warp>();
                continue; // Alpha one reads no geometry map or physical input.
            }
            CartesianReconstructionCellTemplate entry;
            if (radial)
            {
                if (rank == 0)
                {
                    *radial = CartesianRadialReconstructionRow<dim>{};
                    // The row retains pointers into this leader's local view;
                    // only this same leader calls its geometry methods. Other
                    // lanes consume the resulting shared numeric arrays only.
                    if (view.radialParameters.RowCount() != 1 || !radial->PrepareCell(view.geometry, view.bank,
                                                                                      view.radialParameters(0, 0), view.radialBoundaryWeights, cell, true))
                        *failure = 1;
                }
                Staged::Join<Warp>();
                if (*failure)
                {
                    if (rank == 0)
                        atomicExch(&status(0, 0), 1);
                    continue;
                }
            }
            else
                entry = view.Select(topology, cell);
            const auto faces = topology.ActiveIncidences(cell);
            for (int i = rank; i < width; i += teamSize)
                right[i].value = Scalar(0);
            Staged::Join<Warp>();
            if constexpr (Pipeline)
                if (faces.size())
                {
                    StageEntry<true, Warp>(view, entry, cell, faces[0], local, rank, teamSize, radial, failure);
                    Staged::CommitCopies<true>();
                }
            for (index slot = 0; slot < faces.size(); ++slot)
            {
                real *current = local + (Pipeline ? int(slot % 2) * entryWords : 0);
                if constexpr (!Pipeline)
                    StageEntry<false, Warp>(view, entry, cell, faces[slot], current, rank, teamSize, radial, failure);
                Staged::WaitCopies<Warp, Pipeline>();
                if (*failure)
                    break;
                if constexpr (Pipeline)
                    if (slot + 1 < faces.size())
                    {
                        StageEntry<true, Warp>(view, entry, cell, faces[slot + 1], local + (1 - int(slot % 2)) * entryWords, rank, teamSize, radial, failure);
                        Staged::CommitCopies<true>();
                    }
                if (*failure)
                    break;
                const index face = faces[slot].face, other = faces[slot].neighbor;
                if (other == cell)
                {
                    Staged::Join<Warp>();
                    continue;
                }
                const auto ordinal = radial ? index(0) : view.Ordinal(entry, topology, cell, faces[slot]);
                if (other != UnInitIndex)
                {
                    Convert<Scalar, Warp>(current, modes, width, !radial && bool(view.sweep.matrices32.data), rank, teamSize);
                    const auto *matrix = reinterpret_cast<const Staged::Word<Scalar> *>(current);
                    const auto *coefficients = matrix + modes * modes;
                    if constexpr (Tensor)
                    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                        using Accumulator = std::conditional_t<TF32, Staged::TF32Accumulator, Algebra::CUDA::FP64Accumulator8>;
                        constexpr int Rows = TF32 ? 16 : 8, Columns = TF32 ? 16 : 8, Inner = TF32 ? 8 : 4;
                        for (int component = 0; component < view.components; component += Columns)
                            for (int mode = 0; mode < modes; mode += Rows)
                            {
                                Accumulator product;
                                for (int k = 0; k < modes; k += Inner)
                                {
                                    for (int i = rank; i < Rows * Inner; i += 32)
                                    {
                                        const int row = mode + i / Inner, column = k + i % Inner;
                                        auto value = row < modes && column < modes ? matrix[column * modes + row].value : Scalar(0);
                                        if constexpr (TF32)
                                            tile->a[i] = nvcuda::wmma::__float_to_tf32(DNDS::Math::ScalarCast<float>(value));
                                        else
                                            tile->a[i] = DNDS::Math::ScalarCast<real>(value);
                                    }
                                    for (int i = rank; i < Inner * Columns; i += 32)
                                    {
                                        const int c = component + i % Columns, row = k + i / Columns;
                                        auto value = c < view.components && row < modes ? coefficients[c * modes + row].value : Scalar(0);
                                        if constexpr (TF32)
                                            tile->b[i] = nvcuda::wmma::__float_to_tf32(DNDS::Math::ScalarCast<float>(value));
                                        else
                                            tile->b[i] = DNDS::Math::ScalarCast<real>(value);
                                    }
                                    __syncwarp();
                                    product.AddProduct(*tile);
                                    __syncwarp();
                                }
                                product.Store(*tile);
                                __syncwarp();
                                for (int i = rank; i < Rows * Columns; i += 32)
                                    if (mode + i / Columns < modes && component + i % Columns < view.components)
                                        right[(component + i % Columns) * modes + mode + i / Columns].value += DNDS::Math::ScalarCast<Scalar>(tile->c[i]);
                                __syncwarp();
                            }
#else
                        asm("trap;");
#endif
                    }
                    else
                        for (int i = rank; i < width; i += teamSize)
                        {
                            Scalar product(0);
                            for (int j = 0; j < modes; ++j)
                                product += matrix[j * modes + i % modes].value * coefficients[i / modes * modes + j].value;
                            right[i].value += product;
                        }
                    for (int i = rank; i < width; i += teamSize)
                        right[i].value += DNDS::Math::ScalarCast<Scalar>(radial ? current[modes * modes + width + i % modes] : view.sweep.Mean(entry, ordinal, i % modes)) *
                                          (DNDS::Math::ScalarCast<Scalar>(view.mean(other, i / modes)) - DNDS::Math::ScalarCast<Scalar>(view.mean(cell, i / modes)));
                }
                else
                {
                    index first = 0, end = view.boundaryFaces.RowCount();
                    while (first < end)
                    {
                        const index middle = first + (end - first) / 2;
                        if (view.boundaryFaces(middle, 0) < face)
                            first = middle + 1;
                        else
                            end = middle;
                    }
                    if (first == view.boundaryFaces.RowCount() || view.boundaryFaces(first, 0) != face)
                        atomicExch(&status(0, 0), 1);
                    else
                        for (int i = rank; i < width; i += teamSize)
                            for (index q = 0; q < view.geometry.faceRule.RowCount(); ++q)
                                right[i].value += DNDS::Math::ScalarCast<Scalar>(radial ? current[modes * modes + width + modes + q * modes + i % modes] : view.sweep.Injection(entry, ordinal, q, i % modes)) *
                                                  (DNDS::Math::ScalarCast<Scalar>(view.boundary(first * view.geometry.faceRule.RowCount() + q, i / modes)) -
                                                   DNDS::Math::ScalarCast<Scalar>(view.mean(cell, i / modes)));
                }
                Staged::Join<Warp>();
            }
            if (*failure)
            {
                if (rank == 0)
                    atomicExch(&status(0, 0), 1);
                Staged::Join<Warp>();
                continue;
            }
            for (int i = rank; i < width; i += teamSize)
            {
                Scalar correction = right[i].value;
                if (radial ? view.radialParameters(0, 0).raw : view.sweep.raw)
                {
                    correction = Scalar(0);
                    for (int j = 0; j < modes; ++j)
                        correction += DNDS::Math::ScalarCast<Scalar>(radial ? radial->inverse[i % modes + modes * j] : view.sweep.Inverse(entry, i % modes, j)) * right[(i / modes) * modes + j].value;
                }
                real result;
                if constexpr (FullUpdate)
                {
                    const Scalar r = DNDS::Math::ScalarCast<Scalar>(view.relaxation), p = DNDS::Math::ScalarCast<Scalar>(penalty);
                    Scalar value = (Scalar(1) - r) * DNDS::Math::ScalarCast<Scalar>(view.coefficients(cell, i)) + r * (Scalar(1) - p) * correction;
                    if (penalty > 0)
                        value += r * p * DNDS::Math::ScalarCast<Scalar>(view.target(cell, i));
                    result = DNDS::Math::ScalarCast<real>(value);
                }
                else
                {
                    result = (1 - view.relaxation) * view.coefficients(cell, i) + weight * DNDS::Math::ScalarCast<real>(correction);
                    if (penalty > 0)
                        result += view.relaxation * penalty * view.target(cell, i);
                }
                if (!std::isfinite(result))
                    atomicExch(&status(0, 0), 1);
                view.output(cell, i) = result;
            }
            Staged::Join<Warp>();
        }
    }

    template <int dim, class Scalar, bool Warp, bool Tensor, bool TF32, bool Pipeline, bool FullUpdate, class Arguments>
    void Launch(Runtime::ExecutionContext context, const CartesianReconstructionKernelView<dim> &view,
                Arguments arguments, Runtime::ArrayView<int> status)
    {
        Runtime::CheckKernelArgumentBudget<Arguments, decltype(status), int>();
        DNDS_check_throw_info(!view.sor, "cooperative Cartesian Jacobi cannot implement ordered SOR");
        if constexpr (Pipeline)
            DNDS_check_throw_info(TF32TensorCoreAvailable(context.device),
                                  "Cartesian asynchronous staging needs an sm80-or-newer compiled device image");
        const int threads = view.cudaSweepThreads ? view.cudaSweepThreads : (Warp ? 128 : 32);
        DNDS_check_throw_info(threads >= 32 && threads <= 1024 && threads % 32 == 0,
                              "Cartesian cooperative sweep needs whole warps");
        const int teams = Warp ? threads / 32 : 1;
        const index modes = view.bank.modes, width = modes * view.components;
        DNDS_check_throw_info(modes > 0 && modes <= 19 && view.components > 0 && width <= INT_MAX / 8,
                              "Cartesian sweep shape exceeds bounded arithmetic");
        const index entries = (Pipeline ? 2 : 1) * (modes * modes + width +
                                                    (view.geometry.axisymmetric ? modes * (1 + view.geometry.faceRule.RowCount()) : 0));
        const index teamWords = 4 + ((entries + width + 3) / 4) * 4 +
                                (Tensor ? index((TF32 ? sizeof(Staged::TF32Tile) : sizeof(Algebra::CUDA::FP64Tile8)) / sizeof(real)) : 0) +
                                (view.geometry.axisymmetric ? index((sizeof(CartesianRadialReconstructionRow<dim>) + 31) / 32) * 4 : 0);
        const index bytes = teamWords * teams * sizeof(real);
        cudaDeviceProp properties{};
        DNDS_check_throw_info(cudaGetDeviceProperties(&properties, context.device.ordinal) == cudaSuccess,
                              "Cartesian sweep device properties unavailable");
        DNDS_check_throw_info(bytes <= index(std::max(properties.sharedMemPerBlock, properties.sharedMemPerBlockOptin)) && teamWords <= INT_MAX,
                              "Cartesian sweep shared staging exceeds device capacity");
        if (bytes > index(properties.sharedMemPerBlock))
            DNDS_check_throw_info(cudaFuncSetAttribute(Sweep<dim, Arguments, Scalar, Warp, Tensor, TF32, Pipeline, FullUpdate>,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)) == cudaSuccess,
                                  "Cartesian sweep shared-memory opt-in failed");
        const auto blocks = view.cudaSweepBlocks ? view.cudaSweepBlocks : unsigned(std::min<index>(256, (view.count + teams - 1) / teams));
        if (view.count)
            Sweep<dim, Arguments, Scalar, Warp, Tensor, TF32, Pipeline, FullUpdate><<<blocks, threads, size_t(bytes), Runtime::CUDAStream(context)>>>(arguments, status, int(teamWords));
    }
}
