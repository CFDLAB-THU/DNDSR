#pragma once

#include "ImmersedKernels.hpp"

#include "CFV/Detail/CartesianReconstructionBank.hpp"
#include "CFV/Detail/CartesianSweepStorage.hpp"
#include "CFV/Detail/CartesianReconstructionLaunchView.hpp"
#include "CFV/Detail/CartesianRadialReconstructionKernels.hpp"
#include "DNDS/Math/ComputeScalar.hpp"
#include "CFV/Plans/CartesianFiniteVolumeView.hpp"
#include "CFV/Plans/CartesianPointBasisView.hpp"
#include "CFV/Math/CartesianTaylorBasis.hpp"
#include "DNDS/Runtime/Array/ArrayView.hpp"
#include "DNDS/Core/RowRanges.hpp"
#include "DNDS/Core/Span.hpp"

namespace DNDS::CFV::Detail
{
    DNDS_HD_INLINE bool CartesianPenaltyValid(Runtime::ArrayView<const real> target,
                                              Runtime::ArrayView<const real> alpha, index cell)
    {
        const real value = alpha(cell, 0);
        if (!std::isfinite(value) || value < 0 || value > 1)
            return false;
        for (index column = 0; column < target.Width(); ++column)
            if (!std::isfinite(target(cell, column)))
                return false;
        return true;
    }

    /// Borrow fixed tables from the placed descriptor and current fields from
    /// the launch. These references are created where the sweep executes and
    /// never cross the host/device boundary. CPU execution borrows both sets
    /// from its single kernel view.
    template <int dim>
    struct CartesianSweepOperands
    {
        const CartesianFiniteVolumeView<dim> &geometry;
        const CartesianReconstructionBankView<dim> &bank;
        const CartesianSweepView &sweep;
        const ImmersedRowView &immersed;
        const Geom::GeometryRows<CartesianRadialReconstructionParameters, 1> &radialParameters;
        const Geom::GeometryRows<real, 4> &radialBoundaryWeights;
        const Geom::GeometryRows<LocalIndex, 1> &boundaryFaces;
        const SpanView<const WorkerRowRanges> &workers;
        const SpanView<const LocalIndex> &coreFirstPosition;
        const Runtime::ArrayView<const index> &selected;
        const Runtime::PairReadView<real> &mean, &coefficients;
        const Runtime::ArrayView<const real> &boundary, &target, &alpha;
        const Runtime::ArrayView<real> &output;
        index components, count, coreCount;
        real relaxation;
        bool all, resetStatus, coreFirst, core, limited, quantizedSweepMaps;

        template <class Fixed, class Fields>
        DNDS_HD_INLINE CartesianSweepOperands(const Fixed &fixed, const Fields &fields)
            : geometry(fixed.geometry), bank(fixed.bank), sweep(fixed.sweep), immersed(fixed.immersed),
              radialParameters(fixed.radialParameters), radialBoundaryWeights(fixed.radialBoundaryWeights),
              boundaryFaces(fixed.boundaryFaces), workers(fixed.workers), coreFirstPosition(fixed.coreFirstPosition),
              selected(fields.selected), mean(fields.mean), coefficients(fields.coefficients), boundary(fields.boundary),
              target(fields.target), alpha(fields.alpha), output(fields.output), components(fields.components),
              count(fields.count), coreCount(fixed.coreCount), relaxation(fields.relaxation), all(fields.all),
              resetStatus(fields.resetStatus), coreFirst(fields.coreFirst), core(fields.core), limited(fields.limited),
              quantizedSweepMaps(fields.quantizedSweepMaps) {}

        DNDS_HD_INLINE index Position(index cell) const
        {
            return coreFirst ? index(coreFirstPosition[cell]) : cell;
        }

        // The host sweep deliberately retains independent geometric selection.
        template <bool Borrowed>
        DNDS_HD_INLINE CartesianReconstructionCellTemplate Select(const CartesianNumericalTopologyView<dim, Borrowed> &topology, index cell) const
        {
            if constexpr (dim == 3)
                if (sweep.routes.rows)
                    return sweep.routes.groups[sweep.routes.rows[cell]].entry;
            return bank.Select(topology, cell);
        }

        template <bool Borrowed>
        DNDS_HD_INLINE index Ordinal(const CartesianReconstructionCellTemplate &entry,
                                     const CartesianNumericalTopologyView<dim, Borrowed> &topology,
                                     index cell, const Geom::TreeOverset::ActiveFaceIncidence &link) const
        {
            if constexpr (dim == 3)
                if (sweep.routes.rows)
                    return sweep.routes.ordinals[geometry.activeFaces.faces.offsets[cell] + link.slot];
            return bank.RawFaceOrdinal(entry, topology.mesh, cell, link);
        }

        template <bool Ordered, bool Limited, class Compute = real, bool FullAccumulation = false, bool AllowRadial = dim == 2>
        DNDS_DEVICE_CALLABLE bool SweepCell(index cell, WorkerRowRanges worker = {}) const
        {
            // A local snapshot is faster for the 2D sweep. The larger 3D
            // sweep can read the fixed views directly from the plan.
            const CartesianNumericalTopologyView<dim, dim == 3> topology{geometry.mesh, geometry.activeFaces};
            if (!topology.IsActive(cell))
                return true;
            const real penalty = Limited ? alpha(cell, 0) : 0;
            const real scale = Limited ? relaxation * (1 - penalty) : relaxation;
            if constexpr (Limited)
                if (scale == 0)
                {
                    // The target bypasses the filtered inverse. In particular,
                    // alpha=1 must not read neighbor, mean, BC or inverse data.
                    for (index column = 0; column < components * bank.modes; ++column)
                    {
                        real value = (1 - relaxation) * coefficients(cell, column);
                        if (penalty > 0)
                            value += relaxation * penalty * target(cell, column);
                        if (!std::isfinite(value))
                            return false;
                        output(cell, column) = value;
                    }
                    return true;
                }
            index wall = -1;
#ifdef __CUDA_ARCH__
            if (dim == 3 && sweep.routes.rows)
                wall = -2 - index(sweep.routes.rows[cell]);
            else
#endif
                wall = immersed.Find(cell);
            if (const auto entry = wall; entry >= 0)
                return ImmersedSweep<Ordered, Limited>(*this, topology, entry, worker, scale, penalty);
            // The CUDA launcher can exclude the radial factorization from
            // the planar kernel's frame. CPU workers share the same body.
            if constexpr (AllowRadial)
                if (geometry.axisymmetric)
                    return CartesianRadialSweep<Ordered, Limited, Compute, FullAccumulation>(*this, cell, worker);
            const auto faces = topology.ActiveIncidences(cell);
#ifdef __CUDA_ARCH__
            const auto entry = Select(topology, cell);
#else
            uint8_t ordinals[CartesianReconstructionBankView<dim>::Capacity];
            const auto entry = bank.Select(topology, cell, ordinals);
            const auto firstRow = sweep.FaceRow(entry, 0);

#endif
            for (index component = 0; component < components; ++component)
            {
                Compute rhs[19]{};
                for (index slot = 0; slot < faces.size(); ++slot)
                {
                    const auto &link = faces[slot];
                    const index face = link.face, neighbor = link.neighbor;
#ifdef __CUDA_ARCH__
                    const index ordinal = Ordinal(entry, topology, cell, link);
                    const index matrixRow = sweep.FaceRow(entry, ordinal);
#else
                    const index matrixRow = firstRow + ordinals[slot];
#endif
                    // This image's coefficient coupling is already part of
                    // the shared effective diagonal, before its SVD inverse.
                    if (neighbor == cell)
                        continue;
                    const auto source = [&](index column)
                    { return sweep.sources32.data ? real(sweep.sources32(matrixRow, column)) : sweep.sources(matrixRow, column); };
                    if (neighbor != UnInitIndex)
                    {
                        bool completed = false;
                        if constexpr (Ordered)
                            completed = worker.Contains(neighbor) && Position(neighbor) < Position(cell);
                        const auto delta = DNDS::Math::ScalarCast<Compute>(mean(neighbor, component)) -
                                           DNDS::Math::ScalarCast<Compute>(mean(cell, component));
                        for (int i = 0; i < bank.modes; ++i)
                            rhs[i] += DNDS::Math::ScalarCast<Compute>(source(i)) * delta;
                        auto apply = [&](const auto &matrix)
                        {
                            for (int j = 0; j < bank.modes; ++j)
                            {
                                const auto col = bank.modes * component + j;
                                const auto value = DNDS::Math::ScalarCast<Compute>(completed ? output(neighbor, col) : coefficients(neighbor, col));
                                for (int i = 0; i < bank.modes; ++i)
                                    rhs[i] += DNDS::Math::ScalarCast<Compute>(real(matrix[j * bank.modes + i])) * value;
                            }
                        };
                        if (sweep.matrices32.data)
                            apply(sweep.matrices32[matrixRow]);
                        else
                            apply(sweep.matrices[matrixRow]);
                    }
                    else
                    {
                        index first = 0, end = boundaryFaces.RowCount();
                        while (first < end)
                        {
                            const index middle = first + (end - first) / 2;
                            if (boundaryFaces(middle, 0) < face)
                                first = middle + 1;
                            else
                                end = middle;
                        }
                        if (first == boundaryFaces.RowCount() || boundaryFaces(first, 0) != face)
                            return false;
                        for (index q = 0; q < geometry.faceRule.RowCount(); ++q)
                            for (int i = 0; i < bank.modes; ++i)
                                rhs[i] += DNDS::Math::ScalarCast<Compute>(source(bank.modes * (q + 1) + i)) *
                                          (DNDS::Math::ScalarCast<Compute>(boundary(first * geometry.faceRule.RowCount() + q, component)) - DNDS::Math::ScalarCast<Compute>(mean(cell, component)));
                    }
                }
                for (int i = 0; i < bank.modes; ++i)
                {
                    Compute correction = rhs[i];
                    if (sweep.raw)
                    {
                        correction = DNDS::Math::ScalarCast<Compute>(0);
                        for (int j = 0; j < bank.modes; ++j)
                            correction += DNDS::Math::ScalarCast<Compute>(sweep.Inverse(entry, i, j)) * rhs[j];
                    }
                    real value;
                    if constexpr (FullAccumulation)
                    {
                        const auto r = DNDS::Math::ScalarCast<Compute>(relaxation), p = DNDS::Math::ScalarCast<Compute>(penalty);
                        Compute result = r * (DNDS::Math::ScalarCast<Compute>(1) - p) * correction +
                                         (DNDS::Math::ScalarCast<Compute>(1) - r) * DNDS::Math::ScalarCast<Compute>(coefficients(cell, bank.modes * component + i));
                        if constexpr (Limited)
                            if (penalty > 0)
                                result += r * p * DNDS::Math::ScalarCast<Compute>(target(cell, bank.modes * component + i));
                        value = DNDS::Math::ScalarCast<real>(result);
                    }
                    else
                    {
                        value = scale * DNDS::Math::ScalarCast<real>(correction) + (1 - relaxation) * coefficients(cell, bank.modes * component + i);
                        if constexpr (Limited)
                            if (penalty > 0)
                                value += relaxation * penalty * target(cell, bank.modes * component + i);
                    }
                    if (!std::isfinite(value))
                        return false;
                    output(cell, bank.modes * component + i) = value;
                }
            }
            return true;
        }

        template <bool Ordered, bool Limited = false, class Compute = real, bool FullAccumulation = false, bool AllowRadial = dim == 2>
        DNDS_DEVICE_CALLABLE bool Sweep(index row) const
        {
            if constexpr (!Ordered)
                return SweepCell<false, Limited, Compute, FullAccumulation, AllowRadial>(all ? row : selected(row, 0));
            else
            {
                const auto worker = workers[row];
                // Each logical worker alone owns these output rows. Other
                // workers and remote cells always supply frozen input values.
                // Split calls use core-first ordering, including predecessors
                // already written by the completed core submission.
                const int phases = coreFirst ? 2 : 1;
                for (int phase = 0; phase < phases; ++phase)
                {
                    const bool corePhase = phase == 0;
                    if (coreFirst && !all && corePhase != core)
                        continue;
                    for (int run = 0; run < 2; ++run)
                    {
                        const auto range = run == 0 ? worker.first : worker.second;
                        for (index cell = range.begin; cell < range.end; ++cell)
                            if ((!coreFirst || (coreFirstPosition[cell] < coreCount) == corePhase) &&
                                !SweepCell<true, Limited, Compute, FullAccumulation, AllowRadial>(cell, worker))
                                return false;
                    }
                }
                return true;
            }
        }
    };

    template <int dim>
    struct CartesianReconstructionKernelView
    {
        CartesianFiniteVolumeView<dim> geometry;
        CartesianReconstructionBankView<dim> bank;
        CartesianSweepView sweep;
        ImmersedRowView immersed{};
        CartesianRegularSweep regular;
        Geom::GeometryRows<CartesianReconstructionLaunchView<dim>, 1> launchDescriptor;
        Geom::GeometryRows<CartesianRadialReconstructionParameters, 1> radialParameters;
        Geom::GeometryRows<real, 4> radialBoundaryWeights;
        Geom::GeometryRows<LocalIndex, 1> boundaryFaces;
        Runtime::ArrayView<const index> selected;
        Runtime::PairReadView<real> mean, coefficients;
        Runtime::ArrayView<const real> boundary, target, alpha;
        Runtime::ArrayView<real> output;
        SpanView<const WorkerRowRanges> workers;
        SpanView<const LocalIndex> coreFirstPosition;
        index components = 0, count = 0, coreCount = 0;
        ReconstructionDeviceKernel kernel = ReconstructionDeviceKernel::FP64;
        int cudaSweepThreads = 0, cudaSweepBlocks = 0;
        bool quantizedSweepMaps = false;
        real relaxation = 1;
        bool all = true, resetStatus = true, sor = false, coreFirst = false, core = false, limited = false;

        DNDS_HD_INLINE bool ValidPenalty(index cell) const
        {
            return !geometry.IsActive(cell) || CartesianPenaltyValid(target, alpha, cell);
        }

        template <bool Ordered, bool Limited = false, class Compute = real, bool FullAccumulation = false>
        DNDS_HD_INLINE bool Sweep(index row) const
        {
            return CartesianSweepOperands<dim>(*this, *this).template Sweep<Ordered, Limited, Compute, FullAccumulation>(row);
        }
    };

    /// Checked samples use the retained point basis directly. No reconstruction
    /// bank, solver scratch, or full FV geometry is needed for a point query.
    template <int dim>
    struct CartesianReconstructionSampleView
    {
        CartesianPointBasisView<dim> basis;
        Runtime::PairReadView<real> mean, coefficients;
        Runtime::ArrayView<real> output;
        index components = 0;

        template <bool IdentityFrame>
        DNDS_DEVICE_CALLABLE bool Sample(index row, Runtime::ArrayView<const index> cells,
                                         Runtime::ArrayView<const real> points, int derivative) const
        {
            const index cell = cells(row, 0);
            if (cell < 0 || cell >= basis.mesh.localCells)
                return false;
            if (!basis.IsActive(cell))
                return false;
            for (int axis = 0; axis < 3; ++axis)
                if (!std::isfinite(points(row, axis)))
                    return false;
            const auto point = basis.template PreparePointInFrame<IdentityFrame>(
                cell, {points(row, 0), points(row, 1), points(row, 2)});
            for (index component = 0; component < components; ++component)
            {
                real value = derivative ? 0 : mean(cell, component);
                for (int mode = 0; mode < basis.modes; ++mode)
                {
                    const real term = basis.template EvaluateAtPointInFrame<IdentityFrame>(cell, point, derivative, mode);
                    value += term * coefficients(cell, basis.modes * component + mode);
                }
                if (!std::isfinite(value))
                    return false;
                output(row, component) = value;
            }
            return true;
        }
    };

    void LaunchCartesianSweep(Runtime::ExecutionContext, CartesianReconstructionKernelView<2>, Runtime::ArrayView<int>);
    void LaunchCartesianSweep(Runtime::ExecutionContext, CartesianReconstructionKernelView<3>, Runtime::ArrayView<int>);
    void LaunchCartesianCommit(Runtime::ExecutionContext, Geom::GeometryRows<uint8_t, 1>, Runtime::ArrayView<const real>,
                               Runtime::ArrayView<real>, Runtime::ArrayView<const int>);
    void LaunchCartesianSample(Runtime::ExecutionContext, CartesianReconstructionSampleView<2>, Runtime::ArrayView<const index>,
                               Runtime::ArrayView<const real>, int, bool, Runtime::ArrayView<int>);
    void LaunchCartesianSample(Runtime::ExecutionContext, CartesianReconstructionSampleView<3>, Runtime::ArrayView<const index>,
                               Runtime::ArrayView<const real>, int, bool, Runtime::ArrayView<int>);
}
