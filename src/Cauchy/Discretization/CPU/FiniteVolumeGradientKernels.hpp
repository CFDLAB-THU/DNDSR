#pragma once
#include "Cauchy/Config/LocalRows.hpp"
#include "DNDS/Core/NumericalStatus.hpp"
#include "Cauchy/Discretization/FiniteVolumeStencil.hpp"
#include "Cauchy/Physics/ThermalAdmissibility.hpp"
#include "Cauchy/State/RANSState.hpp"
#include "Cauchy/Discretization/RANSReconstruction.hpp"
#include "DNDS/Algebra/DofComponentView.hpp"
#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "CFV/Detail/GradientKernels.hpp"
#include "Cauchy/Discretization/CellKernelViews.hpp"

namespace DNDS::Cauchy::CPU
{
    using GradientReadView = Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>;
    using GradientWriteView = Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>;
    using GradientScratchView = Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::TableRows>;
    /// Matrix-free characteristic WBAP on immutable raw gradients. CPU supports
    /// the existing field layout and dimension; extra components remain scalars.
    template <class Stencil>
    void LimitMatrixFreePhysicalGradients(Stencil, CFV::Detail::GradientField raw,
                                          GradientReadView compact, GradientWriteView destination,
                                          LocalRowSelection, int dimension, index first,
                                          real centerWeight, GradientWriteView scratch);
    inline void LimitMatrixFreePhysicalGradients(FiniteVolumeStencilView s, CFV::Detail::GradientField raw, GradientReadView c,
                                                 GradientWriteView out, LocalRowSelection rows, int dim, index first, real weight, GradientWriteView scratch)
    {
        LimitMatrixFreePhysicalGradients<FiniteVolumeStencilView>(s, raw, c, out, rows, dim, first, weight, scratch);
    }
    template <class Stencil>
    struct GradientLimiterRequestT
    {
        Stencil stencil;
        std::decay_t<decltype(Stencil{}.metric)> metric;
        Algebra::DofComponentView<const real> means;
        SpanView<const GradientReadView> source;
        SpanView<const GradientWriteView> destination;
        SpanView<const index> logicalField, logicalComponent, vectorStarts;
        Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::TableRows> scratch;
        index components = 0;
        int dimension = 0;
        bool barth = false;
    };
    using GradientLimiterRequest = GradientLimiterRequestT<FiniteVolumeStencilView>;
    /// Componentwise Barth limiting of physical gradients, with periodic vector
    /// and spatial-frame transforms. A gradient input and its matching output
    /// may be the same field. Each cell reads only its own gradients.
    template <class Stencil>
    void LimitPhysicalGradients(const GradientLimiterRequestT<Stencil> &request);
    /// Each slot supplies six component-wide scratch rows. The operator owns
    /// and leases these disjoint arrays before submitting the kernel.
    template <class Stencil>
    void LimitPhysicalGradients(const GradientLimiterRequestT<Stencil> &, SpanView<const GradientScratchView> workers);
    template <class Stencil>
    struct GradientPositivityRequestT
    {
        Stencil stencil;
        Algebra::DofComponentView<const real> means;
        SpanView<const GradientWriteView> gradients;
        SpanView<const index> logicalField, logicalComponent;
        Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::TableRows> samples;
        ThermalView bounds;
        RANSReconstructionView rans;
        index components = 0, ransFirst = -1;
        int dimension = 0;
        real betaPower = 1, betaCutoff = 0;
        ReconstructionClippedReferencePolicy clippedPolicy = ReconstructionClippedReferencePolicy::FallbackToBase;
    };
    using GradientPositivityRequest = GradientPositivityRequestT<FiniteVolumeStencilView>;
    struct GradientPositivityResult
    {
        index limited = 0;
        real minimum = 1;
    };
    struct GradientPositivityWorkerScratch
    {
        /// At least the largest cell-face count rows by component count.
        GradientScratchView samples;
        NumericalResult<GradientPositivityResult> result{GradientPositivityResult{}};
    };
    /// Cauchy PP policy: locked flow/species beta, separate RANS repair and final
    /// clipped-composition EOS/T verification. Raw species gradients are retained.
    template <class Stencil>
    NumericalResult<GradientPositivityResult> LimitPositivePhysicalGradients(const GradientPositivityRequestT<Stencil> &request) noexcept;
    template <class Stencil>
    NumericalResult<GradientPositivityResult> LimitPositivePhysicalGradients(const GradientPositivityRequestT<Stencil> &,
                                                                             SpanView<GradientPositivityWorkerScratch>) noexcept;
    /// Pure perfect-gas mean conversion; caller has frozen physics selection.
    template <class Cells>
    void FillPrimitiveMeans(Cells cells, index firstCell, GradientReadView input, GradientWriteView output, const PerfectGas &gas);
    void FillPrimitiveMeans(GradientReadView input, GradientWriteView output, const PerfectGas &gas);
    /// Cauchy derivative publication uses zero for inactive rows. The field
    /// window starts at firstCell; active values and all input state stay unread.
    template <class Cells>
    void ZeroInactiveGradientRows(Cells cells, index firstCell, GradientWriteView output);

    inline void LimitPhysicalGradients(const GradientLimiterRequest &q) { LimitPhysicalGradients<FiniteVolumeStencilView>(q); }
    inline void LimitPhysicalGradients(const GradientLimiterRequest &q, SpanView<const GradientScratchView> w) { LimitPhysicalGradients<FiniteVolumeStencilView>(q, w); }
    inline NumericalResult<GradientPositivityResult> LimitPositivePhysicalGradients(const GradientPositivityRequest &q) noexcept { return LimitPositivePhysicalGradients<FiniteVolumeStencilView>(q); }
    inline NumericalResult<GradientPositivityResult> LimitPositivePhysicalGradients(const GradientPositivityRequest &q, SpanView<GradientPositivityWorkerScratch> w) noexcept { return LimitPositivePhysicalGradients<FiniteVolumeStencilView>(q, w); }
}
