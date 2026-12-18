#pragma once
#include "Cauchy/Config/LocalRows.hpp"
#include "Cauchy/Discretization/LimitedVREvaluation.hpp"
#include "Cauchy/Physics/PerfectGas.hpp"
#include "Cauchy/Physics/ReconstructionPositivity.hpp"
#include "CFV/Math/LimitedVR.hpp"
#include "DNDS/Runtime/Array/Array.hpp"
#include "DNDS/Core/NumericalStatus.hpp"
#include "CFV/Plans/FiniteVolumeCellView.hpp"

namespace DNDS::Cauchy::CUDA
{
    using LVRInput = Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::TableRows>;
    using LVROutput = Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::TableRows>;
    using LVRMeans = Runtime::PairReadView<real, Runtime::AccessBoundsChecks, Runtime::TableRows>;
    using LVRIndices = Runtime::ArrayView<const index, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    template <class Stencil>
    using LVRStencilT = Runtime::ArrayView<const Stencil, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    using LVRStencil = LVRStencilT<FiniteVolumeStencilView>;
    using LVRStatus = Runtime::ArrayView<NumericalStatus, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    template <class Cells>
    void PrepareLVRScalars(Runtime::ExecutionContext, Cells, LVRInput means, LVROutput scalars,
                           PerfectGas, index flowFirst, index firstCell, LVRStatus);
    void PrepareLVRScalarsAndTarget(Runtime::ExecutionContext, CFV::Detail::GradientCellGeometry,
                                    LVRInput means, LVRInput gradients, LVROutput scalars, LVROutput target,
                                    PerfectGas, int dimension, index modes, index flowFirst, LVRStatus);
    void BuildLVRFaceSensors(Runtime::ExecutionContext, LVRStencil, LVRMeans means, LVRMeans gradients, LVRMeans raw,
                             int dimension, index flowFirst, PerfectGas, ThermalBounds,
                             CFV::LimitedVRKernelParameters, LVROutput sensors, LVRStatus,
                             LocalRowSelection);
    template <class Stencil>
    void BuildLVRFaceSensors(Runtime::ExecutionContext, LVRStencilT<Stencil>, LVRMeans, LVRMeans, LVRMeans,
                             int, index, PerfectGas, ThermalBounds, CFV::LimitedVRKernelParameters,
                             LVROutput, LVRStatus, LocalRowSelection);
    /// Deterministic cell gather using the shared face routing and incidences.
    void GatherLVRBranches(Runtime::ExecutionContext, LVRStencil, LVRInput sensors,
                           Runtime::ArrayView<const NumericalStatus, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> faceStatus,
                           LVROutput branches, Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::FixedRows<2>> base, LVRStatus);
    template <class Stencil>
    void GatherLVRBranches(Runtime::ExecutionContext, LVRStencilT<Stencil>, LVRInput,
                           Runtime::ArrayView<const NumericalStatus, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>,
                           LVROutput, Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::FixedRows<2>>, LVRStatus);
    void MergeLVRBase(Runtime::ExecutionContext, Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::FixedRows<2>> base,
                      LVROutput seeds, int column);
    template <class Cells>
    void MergeLVRBase(Runtime::ExecutionContext, Cells,
                      Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::FixedRows<2>>, LVROutput, int);
    void PublishLVRPenalty(Runtime::ExecutionContext, LVRInput branches,
                           Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::TableRows> history,
                           Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> penalty, CFV::LimitedVRTemporalUpdate update = {});
    template <class Cells>
    void PublishLVRPenalty(Runtime::ExecutionContext, Cells, LVRInput, LVROutput,
                           Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>, CFV::LimitedVRTemporalUpdate = {});
}
