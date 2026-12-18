#pragma once
#include "Cauchy/Physics/ThermalAdmissibility.hpp"
#include "Cauchy/Input/FlowProfileMath.hpp"
#include "Cauchy/Motion/RigidFrameParameters.hpp"
#include "DNDS/Config/IndexWidths.hpp"
#include "DNDS/Runtime/Array/Array.hpp"
#include "CFV/Plans/FiniteVolumeCellView.hpp"
#include "CFV/Plans/CellQuadratureRead.hpp"
#include <limits>

namespace DNDS::Cauchy::CUDA
{
    /// Rank-local reduction result. Admissibility returns value=1/0; CFL returns
    /// the minimum step. firstInvalid==-1 denotes success. Empty partitions use
    /// true or max(real), matching the CPU reductions. No MPI is hidden here.
    struct StateReductionValue
    {
        real value;
        index firstInvalid;
    };
    using StateInput = Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::TableRows>;
    using StateReductionInput = Runtime::ArrayView<const StateReductionValue, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    using StateReductionOutput = Runtime::ArrayView<StateReductionValue, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    inline constexpr StateReductionValue StableStepIdentity{std::numeric_limits<real>::max(), -1};
    /// Reserve this many rows once in an operator workspace, on the execution
    /// device. The result has one row. Both buffers remain owned by the caller.
    index StateReductionScratchRows(index ownedRows);
    using LimiterCountOutput = Runtime::ArrayView<index, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    using LimiterMinimumOutput = Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    /// Deterministic rank-local count(beta<1) and min(beta), shared by modal
    /// and gradient PP. Two launches, no allocation/host synchronization or
    /// atomic floating-point accumulation. Scratch uses StateReductionScratchRows
    /// rows (at most 256); scalar outputs have one row. Buffers must be disjoint.
    /// Numerical validity is checked by the separate mandatory status segment.
    void ReduceLimiterStatistics(Runtime::ExecutionContext, StateInput beta,
                                 LimiterCountOutput partialCount, LimiterMinimumOutput partialMinimum,
                                 LimiterCountOutput count, LimiterMinimumOutput minimum);
    /// Count nonzero byte flags into one exact integer. Same bounded scratch
    /// and stream-order contract; controller decides all/any after its drain.
    void CountFlags(Runtime::ExecutionContext,
                    Runtime::ArrayView<const uint8_t, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>,
                    LimiterCountOutput partialCount, LimiterCountOutput count);
    using StatusInput = Runtime::ArrayView<const NumericalStatus, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    using StatusOutput = Runtime::ArrayView<NumericalStatus, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    /// Begin a numerical segment with successful status, ordered on the same
    /// stream as its producers. This resets diagnostics, never solution data.
    void ClearNumericalStatus(Runtime::ExecutionContext, StatusOutput);
    /// Reduce two status tables into one device result without a host wait.
    /// Success is the identity; failures are ordered lexicographically by
    /// row, point, code and detail so scheduling does not choose the diagnostic.
    /// Scratch has at least StateReductionScratchRows(first.rows + second.rows)
    /// rows (at most 256), permitting reuse for different producer sizes. This
    /// mandatory error publication is independent of optional diagnostic counts.
    /// Result may alias a one-row input accumulator: all input reads complete
    /// in the first launch before the second overwrites the result. Scratch
    /// must be disjoint from every operand. This supports sticky segment errors.
    void ReduceNumericalStatus(Runtime::ExecutionContext, StatusInput first, StatusInput second,
                               StatusOutput scratch, StatusOutput result);
    /// One block-reduced atomic minimum launch, without allocation or host sync.
    /// An ordered memset seeds unsigned identities; at least one block publishes
    /// value=1/0 and the first invalid row, including empty selected sets.
    /// Only owned input is read, so a ghost exchange may proceed independently.
    /// Complete combined AoS, perfect-gas flow5/SA/2EQ policy only; no mixture
    /// coefficient pointers or host policy owners enter the kernel.
    void AdmissibleMeans(Runtime::ExecutionContext, StateInput means, AdmissibilityView,
                         StateReductionOutput result,
                         Runtime::ArrayView<const uint8_t, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> activeRows = {});
    template <class Cells>
    void AdmissibleMeans(Runtime::ExecutionContext, StateInput, AdmissibilityView, StateReductionOutput, Cells);
    /// One reduction launch with block-local minima and global atomic minima.
    /// identity is an immutable one-row device buffer containing StableStepIdentity;
    /// it resets result by stream-ordered device copy on every invocation. No
    /// partial array or fixed partial-count ceiling. Geometry volumes must be
    /// finite and positive (validated at setup); invalid radii report their first
    /// row. Empty input returns the identity. Caller retains all buffers through
    /// completion and serializes reuse of result across streams.
    void MinimumStableStep(Runtime::ExecutionContext, StateInput spectralSum,
                           Runtime::ArrayView<const real, false, Runtime::FixedRows<1>> cells, real cfl,
                           StateReductionInput identity, StateReductionOutput result);
    template <class Cells>
    void MinimumStableStep(Runtime::ExecutionContext, StateInput, Cells, real, StateReductionInput, StateReductionOutput);

    /// Prepared reference-coordinate quadrature, in the CPU oracle's exact
    /// element/quadrature order. FV owns points and Jacobian-weight columns. These
    /// are setup-owned immutable arrays, not reconstructed solution samples.
    /// The enclosing operator retains the geometry version and all allocations.
    /// Use INT_ORDER_MAX when comparing with CPU::MeasureFlowError, independently
    /// of the lower order optionally chosen for spatial residual integration.
    struct FlowProfileQuadrature
    {
        Runtime::ArrayView<const CFV::LocalIndex, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> offsets;
        Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::FixedRows<3>> points;
        Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> weights;
        Runtime::ArrayView<const real, false, Runtime::FixedRows<1>> cells;
        void ValidateDevice(Runtime::Device device) const
        {
            Runtime::ValidateViewDevices(device, offsets, points, weights, cells);
        }
        DNDS_DEVICE_CALLABLE index ParentCount() const { return offsets.RowCount() - 1; }
        DNDS_DEVICE_CALLABLE bool IsActive(index) const { return true; }
        DNDS_DEVICE_CALLABLE index Begin(index cell) const { return offsets(cell, 0); }
        DNDS_DEVICE_CALLABLE index End(index cell) const { return offsets(cell + 1, 0); }
        DNDS_DEVICE_CALLABLE Geom::tPoint GetPoint(index q) const { return {points(q, 0), points(q, 1), points(q, 2)}; }
        DNDS_DEVICE_CALLABLE real GetWeight(index q) const { return weights(q, 0); }
        DNDS_DEVICE_CALLABLE real GetCellVol(index cell) const { return cells(cell, 0); }
    };
    /// Typed volume sampling borrows the reference rule and cell keys already
    /// retained by CellQuadratureRead. Cartesian measure uses that same narrow
    /// geometry projection, never a duplicate mesh descriptor or volume array.
    template <class Quadrature>
    struct TypedFlowProfileQuadrature
    {
        Quadrature quadrature;
        Runtime::ArrayView<const real, false, Runtime::FixedRows<1>> storedVolumes;
        void ValidateDevice(Runtime::Device device) const
        {
            quadrature.ValidateDevice(device);
            DNDS_check_throw_info(quadrature.HasCoordinates() && quadrature.HasWeights(), "flow profile requires points and weights");
            if constexpr (std::is_same_v<Quadrature, CFV::StoredCellQuadratureView>)
            {
                storedVolumes.ValidateDevice(device);
                DNDS_check_throw_info(storedVolumes.RowCount() >= quadrature.ParentCount(), "flow profile stored volumes differ");
            }
        }
        DNDS_DEVICE_CALLABLE index ParentCount() const { return quadrature.ParentCount(); }
        DNDS_DEVICE_CALLABLE bool IsActive(index cell) const { return quadrature.IsActive(cell); }
        DNDS_DEVICE_CALLABLE index Begin(index cell) const { return quadrature.Begin(cell); }
        DNDS_DEVICE_CALLABLE index End(index cell) const { return quadrature.End(cell); }
        DNDS_DEVICE_CALLABLE Geom::tPoint GetPoint(index q) const { return quadrature.GetPoint(q); }
        DNDS_DEVICE_CALLABLE real GetWeight(index q) const { return quadrature.GetWeight(q); }
        DNDS_DEVICE_CALLABLE real GetCellVol(index cell) const
        {
            if constexpr (std::is_same_v<Quadrature, CFV::StoredCellQuadratureView>)
                return storedVolumes(cell, 0);
            else
                return quadrature.geometry.CellVolume(cell);
        }
    };
    /// Unnormalized rank-local L1/L2-squared/Linf contributions. A host reporting
    /// boundary performs MPI aggregation and final division/square root. A failed
    /// status invalidates the entire summary; failed cells are never silently
    /// accepted as zero error. Empty ranks produce zero contributions.
    struct FlowErrorReduction
    {
        std::array<FlowState, 3> errors{};
        real volume = 0;
        NumericalStatus status;
    };
    using FlowErrorOutput = Runtime::ArrayView<FlowErrorReduction, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    using FlowErrorCounter = Runtime::ArrayView<unsigned int, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    /// Preallocated scratch and operation-owned counter. The last arriving
    /// block performs the fixed-index tail in the same kernel; no grid spinning.
    /// Measures the first flow-five components of combined AoS 5/6/7 means.
    /// Auxiliary RANS components do not participate in the analytic flow oracle.
    /// No mesh access, quadrature construction, MPI or host wait in this wrapper.
    void MeasureFlowError(Runtime::ExecutionContext, FlowProfileQuadrature, StateInput means,
                          FlowProfileParameters, FlowState primitive, PerfectGas, RigidFrameParameters,
                          real time, FlowErrorOutput scratch, FlowErrorOutput result, FlowErrorCounter completed);
    template <class Geometry>
    void MeasureFlowError(Runtime::ExecutionContext, Geometry, StateInput, FlowProfileParameters, FlowState, PerfectGas,
                          RigidFrameParameters, real, FlowErrorOutput, FlowErrorOutput, FlowErrorCounter);
}
