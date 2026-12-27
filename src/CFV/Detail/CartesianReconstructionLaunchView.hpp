#pragma once

#include "ImmersedRows.hpp"

#include "CartesianReconstructionBank.hpp"
#include "CartesianSweepStorage.hpp"
#include "CartesianRadialReconstructionParameters.hpp"
#include "CFV/Plans/CartesianFiniteVolumeView.hpp"
#include "DNDS/Core/RowRanges.hpp"
#include "DNDS/Core/Span.hpp"

namespace DNDS::CFV::Detail
{
    /// One immutable descriptor per placed plan. It references retained
    /// geometry/shared operators only; solution/selection/write operands stay
    /// in the operation arguments. No per-cell metric or operator table.
    template <int dim>
    struct CartesianReconstructionLaunchView
    {
        CartesianFiniteVolumeView<dim> geometry;
        CartesianReconstructionBankView<dim> bank;
        CartesianSweepView sweep;
        ImmersedRowView immersed{};
        Geom::GeometryRows<LocalIndex, 1> boundaryFaces;
        Geom::GeometryRows<CartesianRadialReconstructionParameters, 1> radialParameters;
        Geom::GeometryRows<real, 4> radialBoundaryWeights;
        SpanView<const WorkerRowRanges> workers;
        SpanView<const LocalIndex> coreFirstPosition;
        index coreCount = 0;
    };
}
