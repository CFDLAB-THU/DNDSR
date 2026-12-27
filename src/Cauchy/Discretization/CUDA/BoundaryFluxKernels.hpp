#pragma once

#include "Cauchy/IO/BoundaryOutputGeometry.hpp"
#include "DNDS/Core/Span.hpp"
#include "DNDS/Core/RowRanges.hpp"
#include "Cauchy/Discretization/BoundaryNormalView.hpp"

namespace DNDS::Cauchy::CUDA
{
    namespace R = Runtime;

    inline constexpr index BoundaryFluxThreads = 128;

    /// ranges holds one partial interval per zone followed by one face
    /// interval per partial. Each partial covers at most one block of rows.
    template <class Normals>
    void AccumulateBoundaryFluxes(
        R::ExecutionContext context,
        R::ArrayView<const BoundaryOutputRow, R::AccessBoundsChecks, R::FixedRows<1>> rows,
        SpanView<const RowInterval> ranges,
        R::ArrayView<const real, R::AccessBoundsChecks, R::TableRows> faceFlux,
        R::ArrayView<const real, R::AccessBoundsChecks, R::FixedRows<3>> boundaryMomentum,
        Normals normals,
        BoundaryOutputDetail::Output partials,
        R::ArrayView<real, R::AccessBoundsChecks, R::TableRows> zoneTotals);
}
