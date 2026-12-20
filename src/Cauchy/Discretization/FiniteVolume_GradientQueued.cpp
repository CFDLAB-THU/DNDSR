#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/Discretization/CPU/FiniteVolumeGradientKernels.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeGradientKernels.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"

namespace DNDS::Cauchy
{
#ifdef DNDS_USE_CUDA
    namespace
    {
        template <class Workspace>
        CUDA::GradientPositivityParameters GradientPPParameters(const Workspace &work)
        {
            CUDA::GradientPositivityParameters parameters;
            parameters.bounds = work.thermal.View();
            parameters.dimension = work.owner->metrics.Dimension();
            parameters.rans = work.owner->equation.HasRANS() ? ResolveRANSReconstructionPolicy(work.owner->equation) : RANSReconstructionView{};
            parameters.betaPower = work.owner->settings.numerics.positivityBetaPower;
            parameters.betaCutoff = work.owner->settings.numerics.positivityBetaCutoff;
            parameters.clippedPolicy = work.owner->settings.numerics.positivityClippedReferencePolicy == "backtracking"
                                           ? ReconstructionClippedReferencePolicy::Backtracking
                                           : ReconstructionClippedReferencePolicy::FallbackToBase;
            return parameters;
        }

        template <class View>
        View GradientSummaryWindow(View view, index first, index count)
        {
            DNDS_assert(first >= 0 && first + count <= view.rows && view.stride == 1);
            if (first)
                view.data += first;
            view.rows = count;
            return view;
        }
    }
#endif
    bool FiniteVolume::Workspace::SupportsFusedGradient(const EquationDofs &state) const
    {
        const bool common = prepareP1 && owner->settings.numerics.P1Limiter() == "WBAP_Barth" &&
                            owner->settings.PreparedP1Positivity() && fields.size() == 1 && state.PhysicalFieldNumber() == 1;
        if (!common)
            return false;
        const bool compact = (gradientFlowCompact || inlineGradientCharacteristics) && state.ComponentNumber() >= 5 && state.ComponentNumber() <= 7 &&
                             state.LocateBlock("flow").firstComponent == 0 &&
                             (state.ComponentNumber() == 5 ||
                              (owner->equation.HasRANS() && state.ComponentNumber() == 5 + owner->equation.RANS().ComponentNumber()));
        if (owner->metrics.Device() == R::Device::Host())
            return false;
        return owner->metrics.Dimension() == 3 && owner->maximumGradientPoints <= 8 &&
               (compact || (state.ComponentNumber() == 6 && owner->equation.HasRANS() && owner->equation.RANS().ComponentNumber() == 1 &&
                            gradientFlowCharacteristic && gradientFlowCharacteristic->first == 0 && gradientFlowCharacteristic->count == 5));
    }

    void FiniteVolume::Workspace::SubmitMatrixFreeGradient(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                                           const EquationDofs &state, CFV::ReconstructionRegion region)
    {
        DNDS_check_throw_info((gradientFlowCompact || inlineGradientCharacteristics) && prepareP1, "matrix-free gradient workspace missing");
        const auto stencil = owner->stencil.Read({owner->metrics.Device(), nullptr});
        const auto selection = stencil.VisitTyped([&](const auto &view)
                                                  { return view.RHSRows(region, false, owner->metrics.NumCell()); });
        const auto flow = state.LocateBlock("flow");
        const bool ghost = region != CFV::ReconstructionRegion::Core;
        for (index field = 0; field < index(fields.size()); ++field)
        {
            if (field != flowCharacteristicField)
            {
                owner->gradient.LimitWBAP3(engine, stream, *fields[field].gradient, directGradients[field],
                                           *fields[field].gradientExecution, std::nullopt, region, std::nullopt, 0,
                                           owner->settings.numerics.cfv.WBAP_nStd);
                continue;
            }
            const auto &raw = *fields[field].gradient;
            auto &accepted = directGradients[field].Owned();
            const int dimension = owner->metrics.Dimension();
            const real centerWeight = owner->settings.numerics.cfv.WBAP_nStd;
            if (owner->metrics.Device() == R::Device::Host())
                R::SubmitArrays(engine, stream, [stencil, selection, dimension, first = flow.firstComponent, centerWeight](R::ExecutionContext, auto raw, auto remote, auto compact, auto output, auto scratch)
                                { stencil.VisitTyped([&](const auto &view)
                                                     { CPU::LimitMatrixFreePhysicalGradients(view, {raw, remote}, compact, output, selection,
                                                                                             dimension, first, centerWeight, scratch); }); }, R::ReadAs<R::UniformTableRows>(raw.Owned()), R::ReadAs<R::UniformTableRows>(ghost ? raw.Ghost() : characteristicEmpty), R::ReadAs<R::UniformTableRows>(*gradientFlowCompact), R::WriteAs<R::UniformTableRows>(accepted), R::WriteAs<R::UniformTableRows>(fields[field].gradientExecution->limiterScratch));
            else
            {
#ifdef DNDS_USE_CUDA
                const auto &means = state.CoupledField();
                const index count = CUDA::GradientPositivitySummaryRows(selection.RowCount());
                const index first = region == CFV::ReconstructionRegion::HaloDependent ? CUDA::GradientPositivitySummaryRows(index(owner->partition.Core().size())) : 0;
                DNDS_check_throw_info(inlineCharacteristicStorage, "inline WBAP diagnostics missing");
                R::SubmitArrays(engine, stream, [stencil, owned = owner->metrics.NumCell(), all = owner->metrics.NumCellProc(), selection, dimension, centerWeight, first, count, gas = owner->equation.Gas(), check = owner->settings.numerics.characteristicFallbackCheck](R::ExecutionContext context, auto raw, auto remote, auto mean, auto meanGhost, auto output, auto status, auto flags)
                                {
                    CUDA::GradientCharacteristicInputs preparation;
                    preparation.gas = gas; preparation.inlinePreparation = true; preparation.checkInverse = check;
                    preparation.preparationStatus = GradientSummaryWindow(status, first, count);
                    preparation.preparationFallbacks = GradientSummaryWindow(flags, first, count);
                    stencil.VisitKernelDescriptor([&](auto descriptor)
                    {
                    using Stencil = std::remove_const_t<typename decltype(descriptor)::value_type>;
                    const CUDA::GradientLimiterGeometryT<Stencil> geometry{descriptor, owned, all};
                    CUDA::LimitMatrixFreePhysicalGradients(context, geometry, {raw, remote}, output, selection, dimension, centerWeight,
                                                           {mean, meanGhost}, preparation); }); }, R::ReadAs<R::TableRows>(raw.Owned()), R::ReadAs<R::TableRows>(ghost ? raw.Ghost() : characteristicEmpty), R::ReadAs<R::TableRows>(means.Owned()), R::ReadAs<R::TableRows>(ghost ? means.Ghost() : characteristicEmpty), R::WriteAs<R::TableRows>(accepted), R::ReadWriteAs<R::FixedRows<1>>(inlineCharacteristicStorage->status), R::ReadWriteAs<R::FixedRows<1>>(inlineCharacteristicStorage->flags));
#else
                DNDS_check_throw_info(false, "CUDA matrix-free gradients are not built");
#endif
            }
        }
    }

    void FiniteVolume::Workspace::PrepareFusedGradientStatistics()
    {
#ifdef DNDS_USE_CUDA
        const index core = owner->settings.execution.overlap ? index(owner->partition.Core().size()) : 0;
        PrepareGradientStatistics(CUDA::GradientPositivitySummaryRows(core) +
                                  CUDA::GradientPositivitySummaryRows(owner->metrics.NumCell() - core));
#endif
    }

    void FiniteVolume::Workspace::SubmitFusedGradient(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                                      const EquationDofs &state, CFV::ReconstructionRegion region)
    {
#ifdef DNDS_USE_CUDA
        DNDS_check_throw_info(SupportsFusedGradient(state) && gradientStatistics && preparationStatus && preparationStatus->pending,
                              "fused gradient workspace or profile differs");
        const auto &means = state.CoupledField();
        const auto &raw = *fields.front().gradient;
        auto &accepted = directGradients.front().Owned();
        const auto &forward = gradientFlowCharacteristic ? gradientFlowCharacteristic->forward : characteristicEmpty;
        const auto &inverse = gradientFlowCharacteristic ? gradientFlowCharacteristic->inverse : characteristicEmpty;
        auto &characteristicStatus = inlineCharacteristicStorage ? inlineCharacteristicStorage->status : characteristicStatusEmpty;
        auto &characteristicFlags = inlineCharacteristicStorage ? inlineCharacteristicStorage->flags : characteristicFlagsEmpty;
        DNDS_check_throw_info(!raw.Owned().Storage().Overlaps(accepted.Storage()) &&
                                  !raw.Ghost().Storage().Overlaps(accepted.Storage()),
                              "fused gradient output overlaps raw input");
        const auto stencil = owner->stencil.Read({owner->metrics.Device(), nullptr});
        const index owned = owner->metrics.NumCell();
        const auto selection = stencil.VisitTyped([&](const auto &view)
                                                  { return view.RHSRows(region, false, owned); });
        const index count = CUDA::GradientPositivitySummaryRows(selection.RowCount());
        if (!count)
            return;
        const index first = region == CFV::ReconstructionRegion::HaloDependent
                                ? CUDA::GradientPositivitySummaryRows(index(owner->partition.Core().size()))
                                : 0;
        const bool ghost = region != CFV::ReconstructionRegion::Core;
        const auto parameters = GradientPPParameters(*this);
        R::SubmitArrays(engine, stream, [stencil, owned, all = owner->metrics.NumCellProc(), selection, parameters, first, count, centerWeight = owner->settings.numerics.cfv.WBAP_nStd, gas = owner->equation.Gas(), inlinePreparation = inlineGradientCharacteristics, check = owner->settings.numerics.characteristicFallbackCheck](R::ExecutionContext context, auto means, auto remote, auto raw, auto rawGhost, auto forward, auto inverse, auto accepted, auto status, auto counts, auto minima, auto characteristicStatus, auto characteristicFlags)
                        {
            CUDA::GradientCharacteristicInputs characteristics{forward, inverse, centerWeight};
            characteristics.gas = gas; characteristics.inlinePreparation = inlinePreparation; characteristics.checkInverse = check;
            if (inlinePreparation)
            {
                characteristics.preparationStatus = GradientSummaryWindow(characteristicStatus, first, count);
                characteristics.preparationFallbacks = GradientSummaryWindow(characteristicFlags, first, count);
            }
            stencil.VisitKernelDescriptor([&](auto descriptor)
            {
            using Stencil = std::remove_const_t<typename decltype(descriptor)::value_type>;
            const CUDA::GradientLimiterGeometryT<Stencil> geometry{descriptor, owned, all};
            CUDA::LimitWBAPBarthPositivePhysicalGradients(context, geometry, {means, remote}, {raw, rawGhost},
                                                                        accepted, selection, parameters,
                                                                        {GradientSummaryWindow(status, first, count), GradientSummaryWindow(counts, first, count),
                                                                         GradientSummaryWindow(minima, first, count)},
                                                                        characteristics); }); }, R::ReadAs<R::TableRows>(means.Owned()), R::ReadAs<R::TableRows>(ghost ? means.Ghost() : owner->deviceEmpty), R::ReadAs<R::TableRows>(raw.Owned()), R::ReadAs<R::TableRows>(ghost ? raw.Ghost() : owner->deviceEmpty), R::ReadAs<R::TableRows>(forward), R::ReadAs<R::TableRows>(inverse), R::ReadWriteAs<R::TableRows>(accepted), R::ReadWriteAs<R::FixedRows<1>>(gradientStatistics->partialStatus), R::ReadWriteAs<R::FixedRows<1>>(gradientStatistics->partialCount), R::ReadWriteAs<R::FixedRows<1>>(gradientStatistics->partialMinimum), R::ReadWriteAs<R::FixedRows<1>>(characteristicStatus), R::ReadWriteAs<R::FixedRows<1>>(characteristicFlags));
#else
        DNDS_check_throw_info(false, "CUDA fused gradients are not built");
#endif
    }
    void FiniteVolume::Workspace::SubmitPrimitiveGradients(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                                           const EquationDofs &state, CFV::ReconstructionRegion region)
    {
        DNDS_check_throw_info(engine.Owns(stream) && stream.Context().device == owner->metrics.Device() && state.Device() == owner->metrics.Device(),
                              "gradient submission backend or stream differs");
        state.RequireSchema(owner->equation.Schema());
        DNDS_check_throw_info(region == CFV::ReconstructionRegion::All || region == CFV::ReconstructionRegion::Core ||
                                  region == CFV::ReconstructionRegion::HaloDependent,
                              "invalid gradient submission region");
        DNDS_check_throw_info(state.Space().Same(owner->metrics.Space()) && state.PhysicalFieldNumber() == index(fields.size()),
                              "gradient submission row space/grouping differs");
        if (!primitiveGradient)
            return;
        const auto geometry = std::make_shared<CFV::FiniteVolumeRead>(owner->metrics.AcquireRead({owner->metrics.Device(), nullptr}));
        DNDS_check_throw_info(primitive && primitiveBoundary && primitiveGradientExecution && state.PhysicalFieldNumber() == 1,
                              "primitive-gradient execution workspace is incomplete");
        const auto fill = [&](bool ghost)
        {
            const auto &source = ghost ? state.CoupledField().Ghost() : state.CoupledField().Owned();
            auto &target = ghost ? primitive->Ghost() : primitive->Owned();
            const auto gas = owner->equation.Gas();
            const index firstCell = ghost ? owner->metrics.NumCell() : 0;
            if (stream.Context().device == R::Device::Host())
                R::SubmitArrays(engine, stream, [geometry, gas, firstCell](R::ExecutionContext, auto input, auto output)
                                { geometry->VisitCells([&](const auto &cells)
                                                       { CPU::FillPrimitiveMeans(cells, firstCell, input, output, gas); }); }, R::ReadAs<R::UniformTableRows>(source), R::WriteAs<R::UniformTableRows>(target));
            else
            {
#ifdef DNDS_USE_CUDA
                DNDS_check_throw_info(preparationStatus && preparationStatus->pending, "primitive conversion requires a preparation status segment");
                auto &status = ghost ? preparationStatus->meanGhost : preparationStatus->meanOwned;
                R::SubmitArrays(engine, stream, [geometry, gas, firstCell](R::ExecutionContext context, auto input, auto output, auto status)
                                { geometry->VisitCells([&](const auto &cells)
                                                       { CUDA::FillPrimitiveMeans(context, cells, firstCell, input, output, gas, status); }); }, R::ReadAs<R::TableRows>(source), R::WriteAs<R::TableRows>(target), R::WriteAs<R::FixedRows<1>>(status));
                AppendPreparationStatus(engine, stream, status);
#else
                DNDS_check_throw_info(false, "CUDA primitive gradients are not built");
#endif
            }
        };
        if (region != CFV::ReconstructionRegion::HaloDependent)
            fill(false);
        if (region != CFV::ReconstructionRegion::Core)
            fill(true);
        owner->gradient.Evaluate(engine, stream, *primitive, *primitiveBoundary, *primitiveGradient, *primitiveGradientExecution, region);
        FiniteVolume(owner).SubmitInactiveGradientRows(engine, stream, primitiveGradient->Owned());
    }

    void FiniteVolume::Workspace::SubmitDeviceGradientLimiter(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                                              const EquationDofs &state, bool barth, bool inPlace, CFV::ReconstructionRegion region)
    {
#ifdef DNDS_USE_CUDA
        state.RequireSchema(owner->equation.Schema());
        DNDS_check_throw_info(prepareP1 && fields.size() == 1 && directGradients.size() == 1 && fields.front().gradient &&
                                  state.Space().Same(owner->metrics.Space()) && owner->metrics.Device().space == R::MemorySpace::CUDA &&
                                  engine.Owns(stream) && stream.Context().device == owner->metrics.Device() && state.Device() == owner->metrics.Device(),
                              "device direct-gradient limiter workspace or backend differs");
        const auto &source = fields.front().gradient->Owned();
        auto &target = directGradients.front().Owned();
        const auto &means = state.CoupledField();
        DNDS_check_throw_info(!source.Storage().Overlaps(target.Storage()) &&
                                  !means.Owned().Storage().Overlaps(target.Storage()) && !means.Ghost().Storage().Overlaps(target.Storage()),
                              "device gradient limiter requires disjoint output");
        struct Inputs
        {
            std::shared_ptr<const Data> owner;
            FiniteVolumeStencilStorage::ReadAccess stencil;
            explicit Inputs(std::shared_ptr<const Data> data) : owner(std::move(data)),
                                                                stencil(owner->stencil.Read({owner->metrics.Device(), nullptr})) {}
        };
        const auto pin = std::make_shared<Inputs>(owner);
        const bool ghosts = region != CFV::ReconstructionRegion::Core;
        const auto selection = pin->stencil.VisitTyped([&](const auto &view)
                                                       { return view.RHSRows(region, false, owner->metrics.NumCell()); });
        const auto limit = [pin, barth, ghosts, selection](R::ExecutionContext context, auto mean, auto remote, auto input, auto output)
        {
            pin->stencil.VisitKernelDescriptor([&](auto descriptor)
                                               {
            using Stencil = std::remove_const_t<typename decltype(descriptor)::value_type>;
            CUDA::GradientLimiterGeometryT<Stencil> geometry{descriptor, pin->owner->metrics.NumCell(), pin->owner->metrics.NumCellProc()};
            CUDA::LimitPhysicalGradients(context, geometry, {mean, remote}, input, output, selection, pin->owner->metrics.Dimension(), pin->owner->equation.IsACM() ? 0 : 1, barth, ghosts); });
        };
        const auto owned = R::ReadAs<R::TableRows>(means.Owned());
        const auto remote = R::ReadAs<R::TableRows>(ghosts ? means.Ghost() : owner->deviceEmpty);
        if (inPlace)
            R::SubmitArrays(engine, stream, [limit](R::ExecutionContext context, auto mean, auto ghost, auto gradient)
                            { limit(context, mean, ghost, gradient.ConstView(), gradient); }, owned, remote, R::ReadWriteAs<R::TableRows>(target));
        else
            R::SubmitArrays(engine, stream, limit, owned, remote, R::ReadAs<R::TableRows>(source), R::WriteAs<R::TableRows>(target));
#else
        DNDS_check_throw_info(false, "CUDA gradient limiting is not built");
#endif
    }

    void FiniteVolume::Workspace::SubmitDeviceGradientPositivity(R::EagerEngine &engine, const R::ExecutionStream &stream, const EquationDofs &state)
    {
#ifdef DNDS_USE_CUDA
        state.RequireSchema(owner->equation.Schema());
        DNDS_check_throw_info(prepareP1 && owner->settings.PreparedP1Positivity() && fields.size() == 1 && directGradients.size() == 1 &&
                                  state.Space().Same(owner->metrics.Space()) && owner->metrics.Device().space == R::MemorySpace::CUDA &&
                                  preparationStatus && preparationStatus->pending && gradientStatistics && engine.Owns(stream) &&
                                  stream.Context().device == owner->metrics.Device() && state.Device() == owner->metrics.Device(),
                              "device gradient positivity workspace or backend differs");
        const auto &means = state.CoupledField().Owned();
        auto &gradients = directGradients.front().Owned();
        DNDS_check_throw_info(!means.Storage().Overlaps(gradients.Storage()), "gradient positivity cannot mutate means");
        const auto parameters = GradientPPParameters(*this);
        // Only immutable sample geometry is pinned here. Mutable means,
        // gradients, beta and mandatory status are declared engine operands.
        const auto stencil = owner->stencil.Read({owner->metrics.Device(), nullptr});
        R::SubmitArrays(engine, stream, [stencil, parameters, count = owner->metrics.NumCell(), all = owner->metrics.NumCellProc()](R::ExecutionContext context, auto mean, auto gradients, auto status, auto counts, auto minima)
                        { stencil.VisitKernelDescriptor([&](auto descriptor)
                                                        {
                using Stencil = std::remove_const_t<typename decltype(descriptor)::value_type>;
                CUDA::GradientLimiterGeometryT<Stencil> geometry{descriptor, count, all};
                CUDA::LimitPositivePhysicalGradients(context, geometry, mean, gradients, R::RowSelectionShape::AllRows(count), parameters, {status, counts, minima}); }); }, R::ReadAs<R::TableRows>(means), R::ReadWriteAs<R::TableRows>(gradients), R::WriteAs<R::FixedRows<1>>(gradientStatistics->partialStatus), R::WriteAs<R::FixedRows<1>>(gradientStatistics->partialCount), R::WriteAs<R::FixedRows<1>>(gradientStatistics->partialMinimum));
#else
        DNDS_check_throw_info(false, "CUDA gradient positivity is not built");
#endif
    }
}
