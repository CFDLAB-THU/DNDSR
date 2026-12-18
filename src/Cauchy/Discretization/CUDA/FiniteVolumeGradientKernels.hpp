#pragma once
#include "Cauchy/Config/LocalRows.hpp"
#include "Cauchy/Discretization/CellKernelViews.hpp"

#include "Cauchy/Discretization/FiniteVolumeStencil.hpp"
#include "Cauchy/Discretization/RANSReconstruction.hpp"
#include "Cauchy/Physics/ThermalAdmissibility.hpp"
#include "Cauchy/Discretization/CUDA/ModalPositivityKernels.hpp"

namespace DNDS::Cauchy::CUDA
{
    using GradientInput = Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::TableRows>;
    using GradientOutput = Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::TableRows>;
    using GradientMeans = Runtime::PairReadView<real, Runtime::AccessBoundsChecks, Runtime::TableRows>;
    using GradientStatus = Runtime::ArrayView<NumericalStatus, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    template <class Stencil>
    struct GradientLimiterGeometryT
    {
        Runtime::ArrayView<const Stencil, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> stencil;
        index ownedCells = 0, allCells = 0;
    };
    using GradientLimiterGeometry = GradientLimiterGeometryT<FiniteVolumeStencilView>;
    /// Independent Barth limiting of physical gradients. The output field may
    /// be the input field. The three velocity or momentum components starting at
    /// vectorStart are rotated on periodic neighbor reads.
    /// Core selections need no ghost view. Boundary values do not enter the
    /// Barth extrema, matching the current generic CPU operator.
    template <class Stencil>
    void LimitPhysicalGradients(Runtime::ExecutionContext, GradientLimiterGeometryT<Stencil>,
                                GradientMeans, GradientInput source, GradientOutput destination,
                                LocalRowSelection selected, int dimension, int vectorStart, bool barth, bool requireGhost = true);

    struct GradientPositivityParameters
    {
        ThermalView bounds{};
        RANSReconstructionView rans;
        int dimension = 0, betaPower = 1;
        real betaCutoff = 0;
        ReconstructionClippedReferencePolicy clippedPolicy = ReconstructionClippedReferencePolicy::FallbackToBase;
    };
    /// Dense tables or inline perfect-gas preparation for a combined flow row.
    /// Matrix-free consumers prepare from means without a face payload. Raw
    /// gradient/mean halos remain orchestrator dependencies of this consumer.
    struct GradientCharacteristicInputs
    {
        GradientInput forward, inverse;
        real centerWeight = 0;
        PerfectGas gas{};
        bool inlinePreparation = false, checkInverse = false;
        GradientStatus preparationStatus;
        Runtime::ArrayView<int, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> preparationFallbacks;
    };
    template <class Stencil>
    void LimitMatrixFreePhysicalGradients(Runtime::ExecutionContext, GradientLimiterGeometryT<Stencil>,
                                          GradientMeans raw, GradientOutput destination,
                                          LocalRowSelection, int dimension, real centerWeight,
                                          GradientMeans means, GradientCharacteristicInputs preparation);
    /// Eight threads share one 3-D flow5/SA/2EQ cell with at most eight faces.
    /// WBAP, Barth and endpoint PP
    /// consume immutable raw rows and publish the same accepted field. Core
    /// and dependent selections write disjoint compact diagnostic windows.
    template <class Stencil>
    void LimitWBAPBarthPositivePhysicalGradients(Runtime::ExecutionContext, GradientLimiterGeometryT<Stencil>,
                                                 GradientMeans means, GradientMeans raw, GradientOutput accepted,
                                                 LocalRowSelection, GradientPositivityParameters,
                                                 ModalPositivitySummary, GradientCharacteristicInputs);
    /** Cauchy physical-admissibility correction of already limited gradients.
     * PP POLICY -- common flow5 beta, independent RANS scalar correction, then
     * the selected whole-flow endpoint recovery. No mean increment is repaired.
     * Point samples are evaluated from bounded per-cell gradient scratch, so
     * the number of quadrature points imposes no local-memory array bound.
     * The producing CTA writes one status/count/minimum summary; a compact
     * finalizer merges summaries without rescanning cell fields.
     */
    template <class Stencil>
    void LimitPositivePhysicalGradients(Runtime::ExecutionContext, GradientLimiterGeometryT<Stencil>,
                                        GradientInput means, GradientOutput gradients, LocalRowSelection selected,
                                        GradientPositivityParameters,
                                        ModalPositivitySummary partials);
    index GradientPositivitySummaryRows(index selectedCells);
    /// Mean [rho,u,v,w,T] preparation, with explicit point failure status.
    /// Input may be any selected-profile combined AoS row; output has width5.
    template <class Cells>
    void FillPrimitiveMeans(Runtime::ExecutionContext, Cells cells, index firstCell, GradientInput input, GradientOutput output, PerfectGas gas, GradientStatus status);
    void FillPrimitiveMeans(Runtime::ExecutionContext, GradientInput input, GradientOutput output,
                            PerfectGas gas, GradientStatus status);
    /// Zero only inactive rows of the derivative window beginning at firstCell.
    /// Stored all-active geometry validates the request without a device launch.
    template <class Cells>
    void ZeroInactiveGradientRows(Runtime::ExecutionContext, Cells cells, index firstCell, GradientOutput output);
    // Preserve historical aggregate-call source compatibility.
    inline void LimitPhysicalGradients(Runtime::ExecutionContext c, GradientLimiterGeometry g, GradientMeans m, GradientInput s, GradientOutput d, LocalRowSelection rows, int dim, int vector, bool barth, bool ghost = true)
    {
        LimitPhysicalGradients<FiniteVolumeStencilView>(c, g, m, s, d, rows, dim, vector, barth, ghost);
    }
    inline void LimitMatrixFreePhysicalGradients(Runtime::ExecutionContext c, GradientLimiterGeometry g, GradientMeans raw, GradientOutput out, LocalRowSelection rows, int dim, real weight, GradientMeans m, GradientCharacteristicInputs p)
    {
        LimitMatrixFreePhysicalGradients<FiniteVolumeStencilView>(c, g, raw, out, rows, dim, weight, m, p);
    }
    inline void LimitWBAPBarthPositivePhysicalGradients(Runtime::ExecutionContext c, GradientLimiterGeometry g, GradientMeans m, GradientMeans raw, GradientOutput out, LocalRowSelection rows, GradientPositivityParameters p, ModalPositivitySummary summary, GradientCharacteristicInputs chars)
    {
        LimitWBAPBarthPositivePhysicalGradients<FiniteVolumeStencilView>(c, g, m, raw, out, rows, p, summary, chars);
    }
    inline void LimitPositivePhysicalGradients(Runtime::ExecutionContext c, GradientLimiterGeometry g, GradientInput m, GradientOutput out, LocalRowSelection rows, GradientPositivityParameters p, ModalPositivitySummary summary)
    {
        LimitPositivePhysicalGradients<FiniteVolumeStencilView>(c, g, m, out, rows, p, summary);
    }

}
