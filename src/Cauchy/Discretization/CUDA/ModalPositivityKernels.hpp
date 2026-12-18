#pragma once

#include "Cauchy/Discretization/ModalPositivity.hpp"

namespace DNDS::Cauchy::CUDA
{
    enum class ModalPositivityMapping
    {
        WarpPerCell,
        BlockPerCell
    };
    /** @brief Runtime candidate selection; geometry and arithmetic stay identical.
     * @details Grid zero selects a bounded grid-stride launch. Unsupported block
     * sizes or shared-memory requirements are explicit errors, never a fallback.
     */
    struct ModalPositivityLaunch
    {
        ModalPositivityMapping mapping = ModalPositivityMapping::WarpPerCell;
        int threads = 128;
        index blocks = 0;
        // Setup-resolved native launch metadata; no capability queries occur
        // in a prepared production submission. Changing a selector reparses it.
        size_t sharedBytes = 0;
        int preparedDevice = -1, preparedSelection = -1, preparedGeometry = -1;
    };
    using ModalInput = Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::TableRows>;
    using ModalOutput = Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::TableRows>;
    using ModalScalar = Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    using ModalIndex = Runtime::ArrayView<index, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    using ModalStatus = Runtime::ArrayView<NumericalStatus, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    template <class Geometry>
    struct ModalPositivityRequestT
    {
        Geometry geometry;
        ModalPositivityPolicy policy;
        ModalInput means, initial;
        ModalOutput coefficients;
        // Optional per-cell diagnostics. Empty views omit all decision stores.
        // Inactive output coefficients are held even when refresh is true;
        // no inactive input is inspected and beta/degree are neutral.
        ModalScalar beta;
        ModalIndex degree;
        bool refresh = false;
    };
    using ModalPositivityRequest = ModalPositivityRequestT<ModalPositivityGeometry>;
    struct ModalPositivitySummary
    {
        ModalStatus status;
        ModalIndex count;
        ModalScalar minimum;
        void ValidateDevice(Runtime::Device device) const
        {
            Runtime::ValidateViewDevices(device, status, count, minimum);
        }
    };
    /// One row per launched CTA. The finalizer reads only these compact rows;
    /// no full-cell flag, status or beta scan is performed.
    index ModalPositivitySummaryRows(index cells, ModalPositivityLaunch);
    void PrepareModalPositivityLaunch(Runtime::Device, const ModalPositivityPolicy &,
                                      index maximumCellPoints, ModalPositivityLaunch &);
    template <class Geometry>
    void LimitPositiveModalCoefficients(Runtime::ExecutionContext, const ModalPositivityRequestT<Geometry> &,
                                        ModalPositivitySummary partials, ModalPositivityLaunch);
    inline void LimitPositiveModalCoefficients(Runtime::ExecutionContext c, const ModalPositivityRequest &q,
                                               ModalPositivitySummary s, ModalPositivityLaunch l)
    {
        LimitPositiveModalCoefficients<ModalPositivityGeometry>(c, q, s, l);
    }
    template <class Geometry>
    void PrepareModalPositivityLaunch(Runtime::Device, const ModalPositivityPolicy &, index, ModalPositivityLaunch &);
    void FinalizeModalPositivity(Runtime::ExecutionContext, ModalPositivitySummary partials, ModalPositivitySummary result);
}
