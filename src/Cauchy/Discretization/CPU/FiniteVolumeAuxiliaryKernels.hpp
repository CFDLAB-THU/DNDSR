#pragma once
#include "Cauchy/Config/LocalRows.hpp"

#include "Cauchy/Discretization/FiniteVolumeStencil.hpp"
#include "Cauchy/Discretization/WallDistanceSamples.hpp"
#include "Cauchy/Discretization/FiniteVolumeViews.hpp"
#include "Cauchy/Boundary/BoundaryPointOperator.hpp"
#include "Cauchy/State/EquationDofs.hpp"
#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "Cauchy/Discretization/CPU/FiniteVolumePointKernels.hpp"
#include "Cauchy/Discretization/CellSourceRateView.hpp"

namespace DNDS::Cauchy::CPU
{
    /// Explicit numeric operands for one auxiliary phase. All field views are
    /// pinned by AuxiliaryPreparation, which also owns the worker lease.
    template <class Stencil>
    struct AuxiliaryKernelRequestT
    {
        Stencil stencil;
        SpanView<const EquationBlockReadView> blocks;
        SpanView<const RHSFieldView> gradients;
        SpanView<const EquationBlockLocation> locations;
        SpanView<const index> vectorStarts;
        SpanView<const BoundaryCondition> conditions;
        WallDistanceView wall;
        Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> cellLength;
        bool hasWall = false;
        std::optional<MeanThermodynamicView> derived;
        std::array<bool, 8> enabled{};
        std::array<RHSOutputView, 8> values;
        RHSOutputView scratch;
        bool useScratch = false;
        RHSScalarView incoming;
        RigidFrame frame;
        index components = 0, flowFirst = -1, speciesFirst = -1, ransFirst = -1;
        int dimension = 0, independentSpecies = 0;
        real time = 0;
        CellSourceRateView sourceRate;
        index CellLengthRows() const
        {
            if constexpr (std::is_same_v<Stencil, FiniteVolumeStencilView>)
                return cellLength.RowCount();
            else
                return stencil.metric.NumCellProc();
        }
        real CellLength(index cell) const
        {
            if constexpr (std::is_same_v<Stencil, FiniteVolumeStencilView>)
                return cellLength(cell, 0);
            else
                return stencil.metric.GetCellMaxLenScale(cell);
        }
    };
    using AuxiliaryKernelRequest = AuxiliaryKernelRequestT<FiniteVolumeStencilView>;
    /// Operator-allocated point scratch. Each worker has an exclusive evaluator;
    /// no chemistry state or dynamic point storage is shared across OMP rows.
    struct AuxiliaryWorkerScratch
    {
        PointEvaluator evaluator;
        EquationFVDetail::PointScratch left, right, face;
        NumericalStatus status;
        AuxiliaryWorkerScratch(PointEvaluator value, index components)
            : evaluator(std::move(value)), left(components), right(components), face(components) {}
    };
    template <class Stencil>
    NumericalStatus PrepareAuxiliaryMeans(const AuxiliaryKernelRequestT<Stencil> &request,
                                          const EquationSystem &equation, SpanView<AuxiliaryWorkerScratch> workers,
                                          index first, index end) noexcept;
    template <class Stencil>
    NumericalStatus PrepareAuxiliaryFaces(const AuxiliaryKernelRequestT<Stencil> &request,
                                          const EquationSystem &equation, const BoundaryPointOperator &boundary,
                                          SpanView<AuxiliaryWorkerScratch> workers,
                                          LocalRowSelection faces) noexcept;
    template <class Stencil>
    void ReduceAuxiliaryCells(const AuxiliaryKernelRequestT<Stencil> &request,
                              LocalRowSelection cells);
}
