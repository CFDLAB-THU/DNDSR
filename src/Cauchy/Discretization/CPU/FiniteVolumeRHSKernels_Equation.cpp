#include "Cauchy/Config/BuildFeatures.hpp"
#include "Cauchy/Discretization/CPU/FiniteVolumeRHSKernels_Equation_Impl.hxx"
#include "FiniteVolumeCPUFluxCatalog.hpp"

namespace DNDS::Cauchy::CPU
{
    namespace
    {
        template <class Stencil>
        NumericalResult<index> GenericFluxRows(const FluxRowsRequestT<Stencil> &a) noexcept
        {
            return DispatchCPUEquationLayouts([&](auto owned, auto remote, auto output, auto low)
                                              { return EvaluateEquationFluxRows<EquationPhysicsProfile::Generic, ReconstructionForm::Generic, -1, -1, -1>(
                                                    a.request, a.equation, a.boundary, a.flux, a.worker, owned, remote, output, low,
                                                    a.region, a.scratch, a.first, a.last, a.faces); }, a.owned, a.remote, a.destination, a.low);
        }

        template <EquationPhysicsProfile model, int width>
        NumericalResult<index> CartesianModalFlux(const FluxRowsRequestT<CartesianFiniteVolumeStencilView<2>> &a) noexcept
        {
            return EvaluateEquationFluxRows<model, ReconstructionForm::Modal, width, 2, 9>(
                a.request, a.equation, a.boundary, a.flux, a.worker,
                a.owned.CompactRows<width>(), a.remote.CompactRows<width>(),
                a.destination.CompactRows<width>(), a.low.CompactRows<width>(), a.region,
                a.scratch, a.first, a.last, a.faces);
        }

        template <class Stencil>
        FluxRowsKernelT<Stencil> SelectFlux(const EquationRHSRequestT<Stencil> &r, const EquationSystem &equation,
                                            EquationLayoutView<const real> owned, EquationLayoutView<const real> remote,
                                            EquationLayoutView<real> dest, EquationLayoutView<real> low)
        {
            const auto form = r.firstOrder || (r.direct && !r.linear) ? ReconstructionForm::MeanOnly : r.direct ? ReconstructionForm::DirectGradient
                                                                                                                : ReconstructionForm::Modal;
            if (!r.genericFluxOracle && owned.CompactHostTable(r.width) && remote.CompactHostTable(r.width) &&
                dest.CompactHostTable(r.width) && low.CompactHostTable(r.width) && CompactFluxOperands(r, form))
            {
                const auto profile = ResolveEquationPhysicsProfile(equation);
                const auto run = FindCPUFluxShape(profile, form, r.width, r.dimension,
                                                  form == ReconstructionForm::Modal ? r.modes : 0);
                if constexpr (std::is_same_v<Stencil, FiniteVolumeStencilView>)
                {
                    if (run)
                        return run;
                }
                else if constexpr (std::is_same_v<Stencil, CartesianFiniteVolumeStencilView<2>>)
                {
                    if (run && form == ReconstructionForm::Modal && r.dimension == 2 && r.modes == 9)
                    {
                        if (profile == EquationPhysicsProfile::PerfectGas && r.width == 5)
                            return CartesianModalFlux<EquationPhysicsProfile::PerfectGas, 5>;
                        if (profile == EquationPhysicsProfile::ACM && r.width == 4)
                            return CartesianModalFlux<EquationPhysicsProfile::ACM, 4>;
                    }
                }
            }
            return GenericFluxRows<Stencil>;
        }

    }
    template <class Stencil>
    static void ClearHoleResiduals(const EquationRHSRequestT<Stencil> &request, EquationLayoutView<real> destination,
                                   EquationLayoutView<real> low, CFV::ReconstructionRegion region)
    {
        if (region == CFV::ReconstructionRegion::HaloDependent)
            return;
        const auto holes = request.stencil.inactiveCells;
        if (!holes.RowCount())
            return;
        const auto highRows = destination.View();
        const auto lowRows = low.View();
        for (index row = 0; row < holes.RowCount(); ++row)
            for (int j = 0; j < request.width; ++j)
            {
                highRows(holes(row, 0), j) = 0;
                if (request.produceLow)
                    lowRows(holes(row, 0), j) = 0;
            }
    }

    template <class Stencil>
    NumericalResult<index> EvaluateEquationFlux(const EquationRHSRequestT<Stencil> &request, const EquationSystem &equation,
                                                const BoundaryPointOperator &boundary, const Riemann::RiemannFlux &flux,
                                                PointEvaluator &worker, EquationLayoutView<const real> owned,
                                                EquationLayoutView<const real> remote, EquationLayoutView<real> destination,
                                                EquationLayoutView<real> lowDestination, CFV::ReconstructionRegion region) noexcept
    {
        if (!BuiltForEquation(equation.IsACM(), request.dimension))
            return NumericalStatus{NumericalError::UnsupportedRequest};
        EquationRHSPointScratch scratch(request.width, request.species, request.produceLow);
        ClearHoleResiduals(request, destination, lowDestination, region);
        const auto run = SelectFlux(request, equation, owned, remote, destination, lowDestination);
        const auto phase = [&](bool faces)
        {
            return run({request, equation, boundary, flux, worker, owned, remote, destination, lowDestination,
                        region, scratch, 0, request.stencil.RHSRows(region, faces, request.ownedCells).RowCount(), faces});
        };
        const auto face = phase(true);
        if (!face)
            return face.status;
        const auto cells = phase(false);
        return cells ? face : cells;
    }
    template <class Stencil>
    NumericalResult<index> EvaluateEquationFlux(const EquationRHSRequestT<Stencil> &request, const EquationSystem &equation,
                                                const BoundaryPointOperator &boundary, const Riemann::RiemannFlux &flux,
                                                SpanView<EquationRHSWorkerScratch> workers, EquationLayoutView<const real> owned,
                                                EquationLayoutView<const real> remote, EquationLayoutView<real> destination,
                                                EquationLayoutView<real> lowDestination, CFV::ReconstructionRegion region) noexcept
    {
        if (!BuiltForEquation(equation.IsACM(), request.dimension))
            return NumericalStatus{NumericalError::UnsupportedRequest};
        if (workers.empty())
            return NumericalStatus{NumericalError::InvalidInput};
        ClearHoleResiduals(request, destination, lowDestination, region);
        const auto run = SelectFlux(request, equation, owned, remote, destination, lowDestination);
        index fallbacks = 0;
        // A face value may serve cells in several worker ranges. Complete
        // the face pass before any gather reads it; no scatter atomics.
        for (const bool faces : {true, false})
        {
            const index count = request.stencil.RHSRows(region, faces, request.ownedCells).RowCount();
            OMP::ForRows(0, workers.size(), [&](index iWorker)
                         {
                    const index quotient = count / workers.size(), remainder = count % workers.size();
                    const index first = iWorker * quotient + std::min(iWorker, remainder);
                    auto &worker = workers[iWorker];
                    worker.result = run({request, equation, boundary, flux, worker.evaluator, owned, remote,
                                         destination, lowDestination, region, worker.scratch, first,
                                         first + quotient + (iWorker < remainder), faces}); });
            // Fixed worker order preserves deterministic error selection and
            // diagnostic integer accumulation. FP sums remain cell-local.
            for (const auto &worker : workers)
            {
                if (!worker.result)
                    return worker.result.status;
                fallbacks += worker.result.value;
            }
        }
        return fallbacks;
    }

    template NumericalResult<index> EvaluateEquationFlux(const EquationRHSRequestT<FiniteVolumeStencilView> &, const EquationSystem &, const BoundaryPointOperator &, const Riemann::RiemannFlux &, PointEvaluator &, EquationLayoutView<const real>, EquationLayoutView<const real>, EquationLayoutView<real>, EquationLayoutView<real>, CFV::ReconstructionRegion) noexcept;
    template NumericalResult<index> EvaluateEquationFlux(const EquationRHSRequestT<FiniteVolumeStencilView> &, const EquationSystem &, const BoundaryPointOperator &, const Riemann::RiemannFlux &, SpanView<EquationRHSWorkerScratch>, EquationLayoutView<const real>, EquationLayoutView<const real>, EquationLayoutView<real>, EquationLayoutView<real>, CFV::ReconstructionRegion) noexcept;
    template NumericalResult<index> EvaluateEquationFlux(const EquationRHSRequestT<CartesianFiniteVolumeStencilView<2>> &, const EquationSystem &, const BoundaryPointOperator &, const Riemann::RiemannFlux &, PointEvaluator &, EquationLayoutView<const real>, EquationLayoutView<const real>, EquationLayoutView<real>, EquationLayoutView<real>, CFV::ReconstructionRegion) noexcept;
    template NumericalResult<index> EvaluateEquationFlux(const EquationRHSRequestT<CartesianFiniteVolumeStencilView<2>> &, const EquationSystem &, const BoundaryPointOperator &, const Riemann::RiemannFlux &, SpanView<EquationRHSWorkerScratch>, EquationLayoutView<const real>, EquationLayoutView<const real>, EquationLayoutView<real>, EquationLayoutView<real>, CFV::ReconstructionRegion) noexcept;
    template NumericalResult<index> EvaluateEquationFlux(const EquationRHSRequestT<CartesianFiniteVolumeStencilView<3>> &, const EquationSystem &, const BoundaryPointOperator &, const Riemann::RiemannFlux &, PointEvaluator &, EquationLayoutView<const real>, EquationLayoutView<const real>, EquationLayoutView<real>, EquationLayoutView<real>, CFV::ReconstructionRegion) noexcept;
    template NumericalResult<index> EvaluateEquationFlux(const EquationRHSRequestT<CartesianFiniteVolumeStencilView<3>> &, const EquationSystem &, const BoundaryPointOperator &, const Riemann::RiemannFlux &, SpanView<EquationRHSWorkerScratch>, EquationLayoutView<const real>, EquationLayoutView<const real>, EquationLayoutView<real>, EquationLayoutView<real>, CFV::ReconstructionRegion) noexcept;

}
