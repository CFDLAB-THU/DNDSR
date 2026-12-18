#include "Cauchy/Discretization/CPU/FiniteVolumeGradientKernels.hpp"
#include "Cauchy/Discretization/GradientCharacteristicAction.hpp"
#include "DNDS/Core/OMP.hpp"

namespace DNDS::Cauchy::CPU
{
    template <class Stencil>
    void LimitMatrixFreePhysicalGradients(Stencil stencil, CFV::Detail::GradientField raw,
                                          GradientReadView compact, GradientWriteView destination,
                                          LocalRowSelection selected, int dimension, index first,
                                          real centerWeight, GradientWriteView scratch)
    {
        stencil.ValidateDevice(Runtime::Device::Host());
        Runtime::ValidateViewDevices(Runtime::Device::Host(), raw, compact, destination, selected, scratch);
        DNDS_check_throw_info(scratch.RowCount() > 0 && scratch.Width() >= 6 * destination.Width() &&
                                  compact.Width() == CompactGradientCharacteristics::Width &&
                                  GradientDimensionMatches<Stencil>(dimension) && first >= 0 && (first + 5) * dimension <= raw.owned.Width(),
                              "CPU matrix-free WBAP shape differs");
        const GradientStencilLimiterView<Stencil> plan{stencil, dimension, stencil.metric.periodic};
        const CFV::Detail::GradientLimiterValues values{raw, {}, {}, {}, first, 5, 0, centerWeight, false};
        const index vectorStart = first + 1;
        const CFV::Detail::GradientVectorRanges vectors{{&vectorStart, 1}};
        const index slots = std::min(scratch.RowCount(), selected.RowCount());
        OMP::ForRows(0, slots, [&](index slot) noexcept
                     {
            const auto row = scratch[slot];
            for (index i = slot; i < selected.RowCount(); i += slots)
            {
                const index cell = selected.RowAt(i);
                if (!stencil.IsActive(cell))
                {
                    for (index j = 0; j < destination.Width(); ++j) destination(cell, j) = 0;
                    continue;
                }
                CFV::Math::LimitGradientCell(plan, vectors, values, destination, cell,
                                              {row.data(), row.size()}, CompactGradientAction<GradientReadView>{compact});
            } });
    }
    template <class Stencil>
    static void LimitPhysicalGradientRows(const GradientLimiterRequestT<Stencil> &request, index first, index last)
    {
        DNDS_assert(request.scratch.RowCount() >= 6 && request.scratch.Width() >= request.components);
        const index components = request.components;
        const int dim = request.dimension;
        const auto mean = request.scratch[0], neighbor = request.scratch[1],
                   lower = request.scratch[2], upper = request.scratch[3],
                   positive = request.scratch[4], negative = request.scratch[5];
        const auto gradient = [&](index logical, index iCell, int d)
        {
            const index field = request.logicalField[size_t(logical)];
            const index component = request.logicalComponent[size_t(logical)];
            return request.source[field](iCell, component * dim + d);
        };
        for (index iCell = first; iCell < last; ++iCell)
        {
            if (!request.stencil.IsActive(iCell))
            {
                for (index j = 0; j < components; ++j)
                    for (int d = 0; d < dim; ++d)
                        request.destination[request.logicalField[j]](iCell, request.logicalComponent[j] * dim + d) = 0;
                continue;
            }
            for (index j = 0; j < components; ++j)
            {
                mean[j] = request.means(iCell, j);
                lower[j] = upper[j] = mean[j];
                positive[j] = negative[j] = 0;
            }
            if (request.barth)
                for (rowsize slot = 0; slot < rowsize(request.stencil.topology.CellFaces(iCell).size()); ++slot)
                {
                    const auto sample = request.stencil.GradientSample(iCell, slot);
                    const bool mirror = sample.other == UnInitIndex && request.stencil.mirrorBarthBounds && request.stencil.MirrorsBoundary(sample.face);
                    if (mirror || sample.other != UnInitIndex)
                    {
                        const index other = mirror ? iCell : sample.other;
                        for (index j = 0; j < components; ++j)
                            neighbor[j] = request.means(other, j);
                        if (mirror || sample.changesFrame)
                            for (const index first : request.vectorStarts)
                            {
                                const Geom::tPoint value{
                                    neighbor[first], neighbor[first + 1],
                                    neighbor[first + 2]};
                                const Geom::tGPoint rotation = mirror ? GradientBoundaryReflection(request.stencil, sample.face) : Eigen::Map<const Geom::tGPoint>(sample.rotation.data()).eval();
                                const Geom::tPoint rotated = rotation * value;
                                for (int d = 0; d < 3; ++d)
                                    neighbor[first + d] = rotated[d];
                            }
                        for (index j = 0; j < components; ++j)
                        {
                            lower[j] = std::min(lower[j], neighbor[j]);
                            upper[j] = std::max(upper[j], neighbor[j]);
                        }
                    }
                    // Own the evaluated vector: both operands are temporary
                    // Eigen values, so an auto expression would dangle before
                    // the component loop (and depend on caller stack layout).
                    const Geom::tPoint displacement = request.stencil.GradientDisplacement(iCell, slot);
                    for (index j = 0; j < components; ++j)
                    {
                        real increment = 0;
                        for (int d = 0; d < dim; ++d)
                            increment += gradient(j, iCell, d) * displacement[d];
                        positive[j] = std::max(positive[j], increment);
                        negative[j] = std::min(negative[j], increment);
                    }
                }
            for (index j = 0; j < components; ++j)
            {
                real alpha = 1;
                if (request.barth)
                {
                    alpha = std::min(alpha,
                                     (upper[j] - mean[j]) /
                                         (positive[j] + verySmallReal));
                    alpha = std::min(alpha,
                                     (mean[j] - lower[j]) /
                                         (-negative[j] + verySmallReal));
                    alpha = std::max(real(0), std::min(real(1), alpha));
                }
                const index field = request.logicalField[size_t(j)];
                const index component = request.logicalComponent[size_t(j)];
                for (int d = 0; d < dim; ++d)
                    request.destination[field](iCell, component * dim + d) =
                        alpha * gradient(j, iCell, d);
            }
        }
    }
    template <class Stencil>
    static NumericalResult<GradientPositivityResult> LimitPositivePhysicalGradientRows(const GradientPositivityRequestT<Stencil> &request, index first, index last) noexcept
    {
        const index components = request.components;
        const int dim = request.dimension;
        const auto bounds = request.bounds;
        const auto rans = request.rans;
        // PP POLICY -- direct-P1 publication. This is the same locked
        // flow5/species beta and clipped EOS/T endpoint as modal PP, applied
        // directly to physical request.gradients. It imposes no simplex bound on
        // raw rhoY request.gradients; RANS uses its separate model scalar.
        const auto higher = request.samples;
        struct MeanValues
        {
            decltype(request.means) values;
            index cell;
            real operator()(index, index component) const
            {
                return values(cell, component);
            }
        } base{request.means, 0};
        GradientPositivityResult result;
        for (index iCell = first; iCell < last; ++iCell)
        {
            if (!request.stencil.IsActive(iCell))
            {
                for (index j = 0; j < components; ++j)
                    for (int d = 0; d < dim; ++d)
                        request.gradients[request.logicalField[j]](iCell, request.logicalComponent[j] * dim + d) = 0;
                continue;
            }
            const ThermalAdmissibilityDetail::PointRow<decltype(request.means)> mean{
                request.means, iCell};
            if (!(bounds.Admissible(mean)))
                return NumericalStatus{NumericalError::InvalidState, 1, iCell};
            // Gradient PP checks each face center once. The admissible mean
            // was checked above; it is not another sampled point. This is
            // independent of the parent domain's modal/source quadrature.
            const index points = index(request.stencil.topology.CellFaces(iCell).size());
            for (index q = 0; q < points; ++q)
            {
                const auto displacement = request.stencil.GradientDisplacement(iCell, rowsize(q));
                for (index j = 0; j < components; ++j)
                {
                    const index field = request.logicalField[size_t(j)];
                    const index component = request.logicalComponent[size_t(j)];
                    real value = mean[j];
                    for (int d = 0; d < dim; ++d)
                        value += request.gradients[field](iCell, component * dim + d) *
                                 displacement[d];
                    request.samples(q, j) = value;
                }
            }
            base.cell = iCell;
            const auto clippedPolicy = request.clippedPolicy;
            real beta = bounds.ReconstructionFraction(
                mean, base, higher, 0, points,
                request.betaPower,
                request.betaCutoff, 1,
                clippedPolicy);
            if (!(std::isfinite(beta) && beta >= 0 && beta <= 1))
                return NumericalStatus{NumericalError::InvalidState, 2, iCell};
            const real ransScale = rans.Compute(base, higher, request.ransFirst, 0, points);
            if (!(std::isfinite(ransScale) && ransScale >= 0 &&
                  ransScale <= 1))
                return NumericalStatus{NumericalError::InvalidState, 3, iCell};
            for (index j = 0; j < components; ++j)
            {
                real scale = bounds.CompressesReconstructionComponent(j) ? beta : 1;
                if (rans.components && j >= request.ransFirst &&
                    j < request.ransFirst + rans.components)
                    scale = ransScale;
                if (scale == 1)
                    continue;
                const index field = request.logicalField[size_t(j)];
                const index component = request.logicalComponent[size_t(j)];
                for (int d = 0; d < dim; ++d)
                    request.gradients[field](iCell, component * dim + d) *= scale;
            }

            // PP POLICY -- verify the actual scaled gradient storage. Raw
            // rhoY remains the advection/diffusion polynomial; only this
            // predicate constructs the temporary clipped EOS/T composition.
            for (int iteration = 0; iteration < 1000; ++iteration)
            {
                bool clippedGood = true;
                for (index q = 0; q < points; ++q)
                {
                    const auto displacement = request.stencil.GradientDisplacement(iCell, rowsize(q));
                    for (index j = 0; j < components; ++j)
                    {
                        const index field = request.logicalField[size_t(j)];
                        const index component = request.logicalComponent[size_t(j)];
                        real value = mean[j];
                        for (int d = 0; d < dim; ++d)
                            value += request.gradients[field](iCell, component * dim + d) * displacement[d];
                        request.samples(q, j) = value;
                    }
                    const auto point = request.samples[q];
                    clippedGood = clippedGood && bounds.ClippedReferenceAdmissible(point);
                }
                if (clippedGood)
                    break;
                const real previous = beta;
                if (clippedPolicy == ReconstructionClippedReferencePolicy::FallbackToBase)
                    beta = 0;
                else
                    beta *= .9;
                if (beta < request.betaCutoff)
                    beta = 0;
                if (!(previous > 0))
                    return NumericalStatus{NumericalError::InvalidState, 4, iCell};
                const real ratio = beta / previous;
                for (index j = 0; j < components; ++j)
                    if (bounds.CompressesReconstructionComponent(j))
                    {
                        const index field = request.logicalField[size_t(j)];
                        const index component = request.logicalComponent[size_t(j)];
                        for (int d = 0; d < dim; ++d)
                            request.gradients[field](iCell, component * dim + d) *= ratio;
                    }
            }
            if (beta < 1)
            {
                ++result.limited;
                result.minimum = std::min(result.minimum, beta);
            }
            for (index q = 0; q < points; ++q)
            {
                const auto displacement = request.stencil.GradientDisplacement(iCell, rowsize(q));
                for (index j = 0; j < components; ++j)
                {
                    const index field = request.logicalField[size_t(j)];
                    const index component = request.logicalComponent[size_t(j)];
                    real value = mean[j];
                    for (int d = 0; d < dim; ++d)
                        value += request.gradients[field](iCell, component * dim + d) * displacement[d];
                    request.samples(q, j) = value;
                }
                const auto point = request.samples[q];
                if (!(bounds.ClippedReferenceAdmissible(point)))
                    return NumericalStatus{NumericalError::InvalidState, 5, iCell};
            }
        }
        return result;
    }
    template <class Stencil>
    void LimitPhysicalGradients(const GradientLimiterRequestT<Stencil> &request)
    {
        DNDS_check_throw_info(GradientDimensionMatches<Stencil>(request.dimension), "physical gradient dimension differs");
        LimitPhysicalGradientRows(request, 0, request.means.ownedRows);
    }
    template <class Stencil>
    void LimitPhysicalGradients(const GradientLimiterRequestT<Stencil> &request, SpanView<const GradientScratchView> workers)
    {
        DNDS_check_throw_info(!workers.empty() && GradientDimensionMatches<Stencil>(request.dimension), "physical gradient workers or dimension differ");
        OMP::ForRows(0, workers.size(), [&](index iWorker)
                     {
            const index count = request.means.ownedRows;
            const index quotient = count / workers.size(), remainder = count % workers.size();
            const index first = iWorker * quotient + std::min(iWorker, remainder);
            auto local = request;
            local.scratch = workers[iWorker];
            LimitPhysicalGradientRows(local, first, first + quotient + (iWorker < remainder)); });
    }
    template <class Stencil>
    NumericalResult<GradientPositivityResult> LimitPositivePhysicalGradients(const GradientPositivityRequestT<Stencil> &request) noexcept
    {
        if (!GradientDimensionMatches<Stencil>(request.dimension))
            return NumericalStatus{NumericalError::InvalidInput};
        return LimitPositivePhysicalGradientRows(request, 0, request.means.ownedRows);
    }
    template <class Stencil>
    NumericalResult<GradientPositivityResult> LimitPositivePhysicalGradients(const GradientPositivityRequestT<Stencil> &request,
                                                                             SpanView<GradientPositivityWorkerScratch> workers) noexcept
    {
        if (workers.empty() || !GradientDimensionMatches<Stencil>(request.dimension))
            return NumericalStatus{NumericalError::InvalidInput};
        OMP::ForRows(0, workers.size(), [&](index iWorker)
                     {
            const index count = request.means.ownedRows;
            const index quotient = count / workers.size(), remainder = count % workers.size();
            const index first = iWorker * quotient + std::min(iWorker, remainder);
            auto local = request;
            local.samples = workers[iWorker].samples;
            workers[iWorker].result = LimitPositivePhysicalGradientRows(local, first, first + quotient + (iWorker < remainder)); });
        GradientPositivityResult result;
        for (const auto &worker : workers)
        {
            if (!worker.result)
                return worker.result.status;
            result.limited += worker.result.value.limited;
            result.minimum = std::min(result.minimum, worker.result.value.minimum);
        }
        return result;
    }
    template <class Cells>
    void FillPrimitiveMeans(Cells cells, index firstCell, GradientReadView from, GradientWriteView to, const PerfectGas &gas)
    {
        cells.ValidateDevice(Runtime::Device::Host());
        Runtime::ValidateViewDevices(Runtime::Device::Host(), from, to);
        DNDS_check_throw_info(!CellKernelDetail::Aliases(cells, to.data), "primitive output aliases cell geometry");
        const index available = [&]
        { if constexpr (std::is_same_v<Cells, CellKernelDetail::SelectedRows>) return cells.NumCell(); else return cells.NumCellProc(); }();
        DNDS_check_throw_info(firstCell >= 0 && firstCell <= available && to.RowCount() <= available - firstCell && from.RowCount() == to.RowCount() && from.Width() >= 5 && to.Width() == 5, "primitive mean row spaces differ");
        OMP::ForRows(0, to.RowCount(), [&](index iCell)
                     {
            if (!cells.IsActive(firstCell + iCell))
            {
                for (int j = 0; j < 5; ++j) to(iCell, j) = 0;
                return;
            }
            FlowState conservative;
            for (int j = 0; j < 5; ++j)
                conservative[j] = from(iCell, j);
            const auto value = gas.Primitive(conservative);
            const std::array<real, 5> converted{value.density, value.velocity[0], value.velocity[1], value.velocity[2], value.temperature};
            for (int j = 0; j < 5; ++j)
                to(iCell, j) = converted[j]; });
    }
    void FillPrimitiveMeans(GradientReadView from, GradientWriteView to, const PerfectGas &gas)
    {
        FillPrimitiveMeans(CellKernelDetail::SelectedRows{{}, to.RowCount()}, 0, from, to, gas);
    }
    template <class Cells>
    void ZeroInactiveGradientRows(Cells cells, index firstCell, GradientWriteView output)
    {
        cells.ValidateDevice(Runtime::Device::Host());
        output.ValidateDevice(Runtime::Device::Host());
        DNDS_check_throw_info(firstCell >= 0 && firstCell <= cells.NumCellProc() &&
                                  output.RowCount() <= cells.NumCellProc() - firstCell &&
                                  !CellKernelDetail::Aliases(cells, output.data),
                              "inactive gradient cell extent or alias differs");
        OMP::ForRows(0, output.RowCount(), [&](index row)
                     {
                if (!cells.IsActive(firstCell + row))
                    for (index j = 0; j < output.Width(); ++j)
                        output(row, j) = 0; });
    }
    template void ZeroInactiveGradientRows(CFV::StoredFiniteVolumeCellView, index, GradientWriteView);
    template void ZeroInactiveGradientRows(CFV::CartesianFiniteVolumeCellView<2>, index, GradientWriteView);
    template void ZeroInactiveGradientRows(CFV::CartesianFiniteVolumeCellView<3>, index, GradientWriteView);
#define DNDS_INSTANTIATE_GRADIENT(Stencil)                                                                                                                                            \
    template void LimitMatrixFreePhysicalGradients(Stencil, CFV::Detail::GradientField, GradientReadView, GradientWriteView, LocalRowSelection, int, index, real, GradientWriteView); \
    template void LimitPhysicalGradients(const GradientLimiterRequestT<Stencil> &);                                                                                                   \
    template void LimitPhysicalGradients(const GradientLimiterRequestT<Stencil> &, SpanView<const GradientScratchView>);                                                              \
    template NumericalResult<GradientPositivityResult> LimitPositivePhysicalGradients(const GradientPositivityRequestT<Stencil> &) noexcept;                                          \
    template NumericalResult<GradientPositivityResult> LimitPositivePhysicalGradients(const GradientPositivityRequestT<Stencil> &, SpanView<GradientPositivityWorkerScratch>) noexcept;
    DNDS_INSTANTIATE_GRADIENT(FiniteVolumeStencilView)
    DNDS_INSTANTIATE_GRADIENT(CartesianFiniteVolumeStencilView<2>)
    DNDS_INSTANTIATE_GRADIENT(CartesianFiniteVolumeStencilView<3>)
#undef DNDS_INSTANTIATE_GRADIENT
#define DNDS_INSTANTIATE_PRIMITIVE(Cells) \
    template void FillPrimitiveMeans(Cells, index, GradientReadView, GradientWriteView, const PerfectGas &);
    DNDS_INSTANTIATE_PRIMITIVE(CFV::StoredFiniteVolumeCellView)
    DNDS_INSTANTIATE_PRIMITIVE(CFV::CartesianFiniteVolumeCellView<2>)
    DNDS_INSTANTIATE_PRIMITIVE(CFV::CartesianFiniteVolumeCellView<3>)
    DNDS_INSTANTIATE_PRIMITIVE(CellKernelDetail::SelectedRows)
#undef DNDS_INSTANTIATE_PRIMITIVE

}
