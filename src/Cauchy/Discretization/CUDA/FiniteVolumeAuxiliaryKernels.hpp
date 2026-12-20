#pragma once
#include "Cauchy/Discretization/CellSourceRateView.hpp"
#include "CFV/Plans/QuadratureLayout.hpp"
#include "Cauchy/Config/LocalRows.hpp"

#include "Cauchy/Discretization/PerfectGasKernelPoint.hpp"
#include "Cauchy/Discretization/ACMKernelPoint.hpp"
#include "Cauchy/Discretization/FiniteVolumeStencil.hpp"
#include "Cauchy/Motion/RigidFrameParameters.hpp"
#include "DNDS/Runtime/Storage/Buffer.hpp"

namespace DNDS::Cauchy::CUDA
{
    using AuxiliaryIndices = LocalRowSelection;
    using AuxiliaryInput = Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::TableRows>;
    using AuxiliaryOutput = Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::TableRows>;
    using AuxiliaryStatus = Runtime::ArrayView<NumericalStatus, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;

    /// Common numerical operands. The C++ operator owns the frozen metadata,
    /// field leases and status buffers. Empty optional views must carry no
    /// active use. Component ordering is flow5 followed by zero/one/two RANS.
    struct AuxiliaryStateInput
    {
        Runtime::ArrayView<const PerfectGasSpatialParameters, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> parameters;
        Runtime::PairReadView<real, Runtime::AccessBoundsChecks, Runtime::TableRows> mean, gradient;
        Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> wallMean;
        int components = 5, dimension = 3;
        bool hasGradient = false, hasWall = false;
        Runtime::ArrayView<const ACM::SpatialParameters, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> acm;
        AuxiliaryInput cellLength;
        Runtime::ArrayView<const uint32_t> cartesianLengthKeys;
        real cartesianLengthSide = 0;
        int cartesianLevelColumn = 0;
        DNDS_DEVICE_CALLABLE index CellLengthRows() const { return cartesianLevelColumn ? cartesianLengthKeys.RowCount() : cellLength.RowCount(); }
        DNDS_DEVICE_CALLABLE real CellLength(index cell) const
        {
            return cartesianLevelColumn ? std::ldexp(cartesianLengthSide, -int(cartesianLengthKeys(cell, cartesianLevelColumn))) : cellLength(cell, 0);
        }
        /// Optional immutable local/ghost activity, retained by the typed
        /// stencil read. Legacy unstructured requests have no activity mask.
        Runtime::ArrayView<const uint8_t> activity;
        bool hasActivity = false;
        DNDS_DEVICE_CALLABLE bool IsActive(index cell) const { return !hasActivity || activity(cell, 0) != 0; }
        void Validate(Runtime::Device device) const;
    };

    /// Face work is indexed by canonical auxiliary-face IDs. Optional outputs
    /// preserve the public auxiliary bundle: spectral [convection,diffusion],
    /// wave jump and pressure minimum may be omitted. Scratch [lambda,jump,p]
    /// serves cell reductions when a corresponding public face field is absent.
    /// Status is one record per auxiliary face, not an atomic global counter.
    template <class Stencil>
    struct AuxiliaryFaceRequestT
    {
        AuxiliaryStateInput state;
        Runtime::ArrayView<const Stencil, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> stencil;
        index faceNumber = 0, allCells = 0;
        Runtime::ArrayView<const BoundaryKind, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> conditions;
        CFV::SampledScalarRows<const real> wallFaces;
        AuxiliaryInput preparedMeans, incoming;
        AuxiliaryOutput spectral, wave, pressure, scratch;
        AuxiliaryStatus status;
        RigidFrameParameters frame;
        bool needSpectral = false, needWave = false, needPressure = false;
    };
    /// One row per owned cell. Face inputs must be ready on this stream; cell
    /// subsets are already classified by the mesh work-partition facility.
    template <class Stencil>
    struct AuxiliaryCellRequestT
    {
        Runtime::ArrayView<const Stencil, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> stencil;
        index ownedCells = 0, faceNumber = 0;
        AuxiliaryInput spectral, wave, pressure, scratch;
        AuxiliaryOutput spectralSum, waveMaximum, pressureMinimum;
        real angularSpeed = 0;
        CellSourceRateView sourceRate;
    };
    using AuxiliaryFaceRequest = AuxiliaryFaceRequestT<FiniteVolumeStencilView>;
    using AuxiliaryCellRequest = AuxiliaryCellRequestT<FiniteVolumeStencilView>;
    /// Host launchers validate residency and shape once and enqueue on context.
    /// No host wait/copy, lease acquisition, MPI, recovery or logging is hidden
    /// here. Caller retains all operands through completion, then checks status
    /// before publication. Mean status uses local-cell IDs; face status uses
    /// auxiliary-face IDs. Untouched rows retain their previous contents.
    void PrepareAuxiliaryMeans(Runtime::ExecutionContext context, const AuxiliaryStateInput &state,
                               AuxiliaryOutput output, AuxiliaryOutput viscosity, AuxiliaryStatus status, index first, index end);
    template <class Stencil>
    void PrepareAuxiliaryFaces(Runtime::ExecutionContext context, const AuxiliaryFaceRequestT<Stencil> &request, AuxiliaryIndices faces);
    template <class Stencil>
    void ReduceAuxiliaryCells(Runtime::ExecutionContext context, const AuxiliaryCellRequestT<Stencil> &request, AuxiliaryIndices cells);
}
