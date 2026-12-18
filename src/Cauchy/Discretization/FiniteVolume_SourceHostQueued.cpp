#include "DNDS/Diagnostics/Timeline.hpp"
#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/Discretization/CPU/FiniteVolumeSourceKernels.hpp"
#include "Cauchy/Core/NumericalFailure.hpp"
#include "Cauchy/Physics/PointWorkerContexts.hpp"
#include "DNDS/Runtime/Execution/EagerArrayBatch.hpp"

namespace DNDS::Cauchy
{
    void FiniteVolume::Workspace::SubmitVolumeSource(
        R::EagerEngine &engine, const R::ExecutionStream &stream,
        const EquationDofs &state, EquationDofs &result, real time, CFV::ReconstructionRegion region,
        std::shared_ptr<PointEvaluator> evaluator, OptionalRef<EquationDofs> lowOrder, OptionalRef<R::Array<real>> sourceDerivative, std::shared_ptr<RHSSubmission> submission)
    {
        DNDS_check_throw_info(engine.Owns(stream) && stream.Context().device == owner->metrics.Device() && std::isfinite(time),
                              "source submission stream, placement or time differs");
        FiniteVolume(owner).ValidateWorkspace(state, *this);

        const auto checkOutput = [&](const EquationDofs &output)
        {
            state.RequireCompatible(output);
            EquationDofOperations::RequireDistinct(state, output);
            if (activeFluxCoefficients)
                EquationDofOperations::RequireDistinct(FluxCoefficients(), output);
            for (index iField = 0; iField < output.PhysicalFieldNumber(); ++iField)
            {
                const auto &target = output.PhysicalField(iField).Owned();
                if (!sourceSampling && ransFirst >= 0)
                    for (const auto &g : directGradients)
                        DNDS_check_throw_info(!target.Storage().Overlaps(g.Owned().Storage()), "source residual aliases direct gradients");
            }
        };
        checkOutput(result);
        if (lowOrder)
        {
            checkOutput(*lowOrder);
            EquationDofOperations::RequireDistinct(result, *lowOrder);
        }
        if (!owner->quadrature.source && !owner->motion.At(time).moving)
            return;
        if (owner->metrics.Device() != R::Device::Host())
        {
            SubmitDeviceVolumeSource(engine, stream, state, result, time, region, lowOrder, sourceDerivative);
            return;
        }
        const auto timing = BeginQueuedPhase(engine, stream, SourcePhase);
        struct Inputs
        {
            std::shared_ptr<const Data> owner;
            FiniteVolumeStencilStorage::ReadAccess stencil;
            VolumeSourceGeometryRead geometry;
            std::optional<WallDistanceRead> walls;
            std::optional<R::Array<real>::ReadLease> lengths;
            R::MetadataBuffer<index> logicalFirst;
            R::MetadataBuffer<EquationBlockLocation> locations;
            std::shared_ptr<PointEvaluator> evaluator;
            std::optional<Physics::Chemistry::ChemicalWorkerPool> workers;
            Physics::Thermodynamics::MixturePropertyRequest propertyRequest;
            std::vector<index> meanSlots, coefficientSlots, resultSlots;
            std::vector<std::array<index, 3>> gradientSlots;
            std::optional<EquationBlockLocation> ransMean, ransOutput, speciesOutput;
            EquationBlockLocation flowMean, flowOutput;
            std::optional<EquationBlockLocation> lowFlowOutput;
            std::optional<index> lowFlowSlot;
            index components = 0, flowFirst = -1, speciesFirst = -1, ransFirst = -1;
            bool chemical = false, interleavedGradients = false;
            std::optional<index> derivativeSlot;
            explicit Inputs(std::shared_ptr<const Data> data, const CFV::CellPolynomialSampling *sampling)
                : owner(std::move(data)), stencil(owner->stencil.Read({owner->metrics.Device(), nullptr})),
                  geometry(owner->metrics, sampling, owner->settings.numerics.RHSIntegrationOrder(),
                           owner->quadrature.constitutive, {owner->metrics.Device(), nullptr}) {}
        };
        auto pin = std::make_shared<Inputs>(owner, sourceSampling);
        const auto rows = pin->stencil.VisitTyped([&](const auto &stencil)
                                                  { return stencil.RHSRows(region, false, owner->metrics.NumCell()); });
        pin->evaluator = std::move(evaluator);
        pin->workers = workers;
        const bool viscous = !meanOnly && owner->equation.Viscous();
        pin->propertyRequest = {viscous || owner->equation.HasRANS(), viscous, viscous, chemical, chemical && bool(sourceDerivative)};
        const auto frame = owner->motion.At(time);
        using Input = R::ArrayOperand<real, false, R::UniformTableRows>;
        using Output = R::ArrayOperand<real, true, R::UniformTableRows>;
        if (frame.moving)
        {
            const auto flow = state.LocateBlock("flow"), target = result.LocateBlock("flow");
            const auto low = lowOrder ? std::optional<EquationBlockLocation>(lowOrder->LocateBlock("flow"))
                                      : std::optional<EquationBlockLocation>{};
            std::vector<Output> outputs{R::ReadWriteAs<R::UniformTableRows>(result.PhysicalField(target.physicalField).Owned())};
            if (low)
                outputs.push_back(R::ReadWriteAs<R::UniformTableRows>(lowOrder->PhysicalField(low->physicalField).Owned()));
            R::SubmitArrayBatch(engine, stream, [pin, flow, target, low, frame, rows, region](R::ExecutionContext, auto inputs, auto outputs, auto cells)
                                {
                const TimelineScope execution("Cauchy/CPU/RotationSource", int(region));
                const EquationBlockReadView mean{{inputs[0], flow.firstComponent, flow.componentNumber}, {{}, flow.firstComponent, flow.componentNumber}};
                const EquationBlockArrayView<real> output{outputs[0], target.firstComponent, target.componentNumber};
                std::optional<EquationBlockArrayView<real>> lowOutput;
                if (low) lowOutput.emplace(EquationBlockArrayView<real>{outputs[1], low->firstComponent, low->componentNumber});
                CFV::FiniteVolumeHostView metric;
                metric.cellVolume = cells;
                CPU::AddEquationRotationSource(metric, frame, mean, output, lowOutput, pin->owner->equation.IsACM() ? 0 : 1, rows); }, std::vector<Input>{R::ReadAs<R::UniformTableRows>(state.PhysicalField(flow.physicalField).Owned())}, std::move(outputs), std::make_tuple(R::ReadAs<R::FixedRows<1>>(owner->metrics.CellVolumes())));
        }
        if (!owner->quadrature.source)
        {
            EndQueuedPhase(engine, stream, timing);
            return;
        }
        if (sourceSampling)
            sourceSampling->Validate();
        if (ransFirst >= 0)
        {
            pin->walls.emplace(owner->metrics.WallDistance()->AcquireRead());
            if (!owner->metrics.IsCartesian())
                pin->lengths.emplace(owner->metrics.CellMaxLenScale().Read());
        }
        pin->logicalFirst = logicalFirst;
        pin->locations = R::MetadataBuffer<EquationBlockLocation>::Generate(state.BlockNumber(),
                                                                            [&](index iBlock)
                                                                            { return state.LocateBlock(iBlock); });
        pin->components = state.ComponentNumber();
        pin->flowFirst = flowFirst;
        pin->speciesFirst = speciesFirst;
        pin->ransFirst = ransFirst;
        pin->chemical = chemical;
        pin->interleavedGradients = !sourceSampling;
        pin->flowMean = state.LocateBlock("flow");
        pin->flowOutput = result.LocateBlock("flow");
        if (lowOrder)
            pin->lowFlowOutput = lowOrder->LocateBlock("flow");
        if (ransFirst >= 0)
        {
            pin->ransMean = state.LocateBlock("rans");
            pin->ransOutput = result.LocateBlock("rans");
        }
        if (speciesFirst >= 0)
            pin->speciesOutput = result.LocateBlock("species");
        std::vector<Input> inputs;
        std::vector<Output> outputs;
        const auto read = [&](const R::Array<real> &array)
        {
            const index slot = index(inputs.size());
            inputs.push_back(R::ReadAs<R::UniformTableRows>(array));
            return slot;
        };
        for (index iField = 0; iField < state.PhysicalFieldNumber(); ++iField)
            pin->meanSlots.push_back(read(state.PhysicalField(iField).Owned()));
        if (sourceSampling)
        {
            for (index f = 0; f < state.PhysicalFieldNumber(); ++f)
                pin->coefficientSlots.push_back(read(FluxCoefficients().PhysicalField(f).Owned()));
        }
        else if (ransFirst >= 0)
            for (const auto &gradient : directGradients)
            {
                const index slot = read(gradient.Owned());
                pin->gradientSlots.push_back({slot, slot, slot});
            }
        for (index iField = 0; iField < result.PhysicalFieldNumber(); ++iField)
        {
            pin->resultSlots.push_back(index(outputs.size()));
            outputs.push_back(R::ReadWriteAs<R::UniformTableRows>(result.PhysicalField(iField).Owned()));
        }
        if (pin->lowFlowOutput)
        {
            pin->lowFlowSlot = index(outputs.size());
            outputs.push_back(R::ReadWriteAs<R::UniformTableRows>(lowOrder->PhysicalField(pin->lowFlowOutput->physicalField).Owned()));
        }
        if (sourceDerivative)
        {
            pin->derivativeSlot = index(outputs.size());
            outputs.push_back(R::WriteAs<R::UniformTableRows>(*sourceDerivative));
        }
        R::SubmitArrayBatch(engine, stream, [pin, rows, region, submission](R::ExecutionContext, auto inputs, auto outputs)
                            {
            const TimelineScope execution("Cauchy/CPU/VolumeSource", int(region));
            // Reserve a chemistry worker only after predecessors execute.
            // Holding it while queueing could starve an earlier auxiliary
            // refresh that shares a one-worker pool.
            std::vector<RHSScalarView> samples;
            for (const index slot : pin->meanSlots) samples.push_back(inputs[slot]);
            std::vector<std::array<CPU::SourceGradientView, 3>> gradients(pin->gradientSlots.size());
            for (index iField = 0; iField < index(pin->gradientSlots.size()); ++iField)
                for (int d = 0; d < pin->owner->metrics.Dimension(); ++d)
                    gradients[iField][d] = {inputs[pin->gradientSlots[iField][d]],
                        pin->interleavedGradients ? pin->owner->metrics.Dimension() : 1,
                        pin->interleavedGradients ? d : 0};
            pin->geometry.VisitTyped([&](const auto &geometry)
            {
            CPU::SourceKernelRequestT<std::decay_t<decltype(geometry)>> request;
            request.geometry = geometry;
            request.forcing = pin->owner->settings.bodyForcing.KernelParameters();
            request.constitutive = pin->owner->quadrature.constitutive;
            if (pin->lengths) request.lengths = pin->lengths->template View<R::FixedRows<1>>();
            if (pin->walls) request.walls = pin->walls->HostView();
            request.rows = rows;
            request.components = pin->components;
            request.dimension = pin->owner->metrics.Dimension();
            request.flowFirst = pin->flowFirst;
            request.speciesFirst = pin->speciesFirst;
            request.ransFirst = pin->ransFirst;
            request.independentSpecies = pin->owner->equation.HasMixture() ? pin->owner->equation.Mixture().SpeciesNumber() - 1 : 0;
            request.chemical = pin->chemical;
            if (pin->derivativeSlot)
            {
                request.fullBlock = true;
                request.preparedDerivative = outputs[*pin->derivativeSlot];
            }
            request.cellInputs = pin->interleavedGradients;
            request.locations = pin->locations.HostView();
            request.logicalFirst = pin->logicalFirst.HostView();
            std::vector<RHSScalarView> coefficients;
            for(const index slot:pin->coefficientSlots) coefficients.push_back(inputs[slot]);
            request.coefficients={coefficients.data(),index(coefficients.size())};
            request.samples = {samples.data(), index(samples.size())};
            request.gradients = {gradients.data(), index(gradients.size())};
            const auto outputBlock = [&](EquationBlockLocation location)
            {
                return EquationBlockArrayView<real>{outputs[pin->resultSlots[location.physicalField]], location.firstComponent, location.componentNumber};
            };
            if (pin->speciesOutput) request.speciesOutput = outputBlock(*pin->speciesOutput);
            if (pin->ransOutput) request.ransOutput = outputBlock(*pin->ransOutput);
            request.flowOutput = outputBlock(pin->flowOutput);
            if (pin->lowFlowOutput)
                request.lowFlowOutput = {outputs[*pin->lowFlowSlot], pin->lowFlowOutput->firstComponent, pin->lowFlowOutput->componentNumber};
            request.flowMean = {{inputs[pin->meanSlots[pin->flowMean.physicalField]], pin->flowMean.firstComponent, pin->flowMean.componentNumber},
                                {{}, pin->flowMean.firstComponent, pin->flowMean.componentNumber}};
            if (pin->ransMean)
            {
                const auto location = *pin->ransMean;
                request.ransMean = {{inputs[pin->meanSlots[location.physicalField]], location.firstComponent, location.componentNumber},
                                   {{}, location.firstComponent, location.componentNumber}};
            }
            NumericalStatus status;
            if (pin->evaluator)
                status = CPU::EvaluateVolumeSource(request, pin->owner->equation, *pin->evaluator);
            else
            {
                auto workers = MakeCPUPointWorkers<CPU::SourceWorkerScratch>(pin->owner->equation, pin->workers,
                    pin->propertyRequest, pin->components);
                status = CPU::EvaluateVolumeSource(request, pin->owner->equation,
                    SpanView<CPU::SourceWorkerScratch>{workers.data(), index(workers.size())});
            }
            if (submission) submission->sourceStatus = status;
            else RequireNumericalSuccess(status, "queued volume source");
            }); }, std::move(inputs), std::move(outputs));
        EndQueuedPhase(engine, stream, timing);
    }
}
