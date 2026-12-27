#include "Cauchy/Discretization/BoundaryFluxInput.hpp"
#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Cauchy/Discretization/SpatialPreparation.hpp"
#include "Cauchy/Discretization/PublicationPin.hpp"
#include "Cauchy/Core/NumericalFailure.hpp"
#include "Cauchy/Core/OperatorSchedule.hpp"
#include "Cauchy/Core/TimeStageOperators.hpp"
#include "Cauchy/Discretization/CPU/FiniteVolumeStateKernels.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "Cauchy/Discretization/FiniteVolumeAuxiliaryInternal.hpp"
#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"
#include "Cauchy/Physics/PointProperties.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeStateKernels.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    using AuxiliaryDetail::EquationAuxiliaryArrays;
    MeanGradients FiniteVolume::BuildMeanGradients(EquationDofs &state) const
    {
        const MPIInfo control(Metrics().Communicator());
        MeanGradients result;
        std::vector<std::vector<SpatialPreparation::Halo>> slots(1);
        MPI::LocalStage(control, [&]
                        { SpatialPreparation::CollectMeanHalos(*this, state, result, slots.front()); });
        auto bindings = SpatialPreparation::BindHalos(control, slots);
        MPI::LocalStage(control, [&]
                        { SpatialPreparation::InstallMeanHalos(result, std::move(bindings.front())); });
        return result;
    }

    void SpatialPreparation::CollectMeanHalos(const FiniteVolume &plan, EquationDofs &state, MeanGradients &gradients,
                                              std::vector<Halo> &slots)
    {
        gradients = plan.BuildMeanGradientsImpl(state, {});
        for (index i = 0; i < state.PhysicalFieldNumber(); ++i)
            slots.push_back({plan, state.PhysicalField(i)});
        for (auto &field : gradients.fields)
            slots.push_back({plan, field});
    }

    void SpatialPreparation::InstallMeanHalos(MeanGradients &gradients, std::vector<R::TransferBinding> bindings)
    {
        const auto count = gradients.fields.size();
        DNDS_check_throw_info(gradients._data && bindings.size() == 2 * count, "standalone mean gradient binding count differs");
        auto &work = *gradients._data;
        work.meanHalo.reserve(count);
        work.gradientHalo.reserve(count);
        for (size_t i = 0; i < count; ++i)
        {
            work.meanHalo.push_back(std::move(bindings[i]));
            work.gradientHalo.push_back(std::move(bindings[count + i]));
        }
    }

    // Only allocate and alias local storage here. Workspaces borrow the
    // enclosing reconstruction's mean halo, while standalone preparations
    // request both sets of routes in CollectMeanHalos.
    MeanGradients FiniteVolume::BuildMeanGradientsImpl(EquationDofs &state, OptionalRef<Workspace> workspace) const
    {
        MeanGradients result;
        state.RequireSchema(_data->equation.Schema());
        DNDS_check_throw_info(state.Space().Same(Metrics().Space()) && state.Device() == Device(), "mean gradient state space/backend differs");
        result._data = std::make_shared<MeanGradients::Data>(_data);
        auto &work = *result._data;
        if (!workspace)
            work.stateBinding.emplace(state);
        for (index iField = 0; iField < state.PhysicalFieldNumber(); ++iField)
        {
            const auto &field = state.PhysicalField(iField);
            if (workspace && workspace->fields[iField].gradient)
                result.fields.push_back(*workspace->fields[iField].gradient);
            else
                result.fields.push_back(Metrics().BuildField(FiniteVolumeDetail::FieldLayout(field.Owned().Layout(), Metrics().NumCell(), field.Width() * Metrics().Dimension()), Device()));
            work.boundary.push_back(_data->gradient.BuildBoundaryValues(field.Width()));
            const auto name = "Cauchy/gradient/mean/" + state.Fields().Name(iField);
            result.fields.back().Owned().SetName(name + "/owned", DNDS_ALLOCATION_SITE());
            result.fields.back().Ghost().SetName(name + "/ghost", DNDS_ALLOCATION_SITE());
            work.boundary.back().SetName(name + "/boundaryValues", DNDS_ALLOCATION_SITE());
            work.vectors.emplace_back();
            for (index iBlock = 0; iBlock < state.BlockNumber(); ++iBlock)
            {
                const auto location = state.LocateBlock(iBlock);
                if (location.physicalField == iField)
                    for (auto first : state.Schema().blocks[iBlock].vectorStarts)
                        work.vectors.back().push_back(location.firstComponent + first);
            }
            if (workspace && workspace->fields[iField].gradientExecution)
                work.execution.push_back(*workspace->fields[iField].gradientExecution);
            else
                work.execution.push_back(_data->gradient.BuildWorkspace(field.Width(), work.vectors.back()));
        }
        work.fields = result.fields;
        if (Device().space == R::MemorySpace::CUDA && _data->BoundaryFaces().RowCount())
        {
#ifdef DNDS_USE_CUDA
            const index rows = _data->BoundaryFaces().RowCount();
            work.deviceBoundaryStatus.emplace(MeanGradients::Data::DeviceBoundaryStatus{
                R::Array<NumericalStatus>(R::RowLayout::Dense(rows, 1), Device()),
                R::Array<NumericalStatus>(R::RowLayout::Dense(CUDA::StateReductionScratchRows(rows), 1), Device()),
                R::Array<NumericalStatus>(R::RowLayout::Dense(1, 1), Device()),
                R::Array<NumericalStatus>(R::RowLayout::Dense(0, 1), Device())});
            work.deviceBoundaryStatus->rows.SetName("Cauchy/meanGradientBoundaryStatus", DNDS_ALLOCATION_SITE());
            work.deviceBoundaryStatus->partial.SetName("Cauchy/meanGradientBoundaryStatusPartials", DNDS_ALLOCATION_SITE());
            work.deviceBoundaryStatus->result.SetName("Cauchy/meanGradientBoundaryStatusResult", DNDS_ALLOCATION_SITE());
#else
            DNDS_check_throw_info(false, "CUDA mean gradients are not built");
#endif
        }
        return result;
    }
    void FiniteVolume::EnsureMeanGradientWorkspace(EquationDofs &state, Workspace &work) const
    {
        if (!work.meanGradients)
            work.meanGradients.emplace(BuildMeanGradientsImpl(state, OptionalRef<Workspace>(work)));
    }
    void FiniteVolume::SubmitMeanGradientRows(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                              const EquationDofs &state, MeanGradients &gradients,
                                              CFV::ReconstructionRegion region, OptionalRef<CFV::FVField> barthOutput) const
    {
        auto &work = *gradients._data;
        if (barthOutput)
        {
            DNDS_check_throw_info(state.PhysicalFieldNumber() == 1, "fused Barth needs a combined gradient field");
            _data->gradient.EvaluateBarth(engine, stream, state.PhysicalField(0), work.boundary[0],
                                          gradients.fields[0], *barthOutput, work.execution[0], region);
            SubmitInactiveGradientRows(engine, stream, gradients.fields[0].Owned());
            SubmitInactiveGradientRows(engine, stream, barthOutput->Owned());
            return;
        }
        for (index iField = 0; iField < state.PhysicalFieldNumber(); ++iField)
        {
            _data->gradient.Evaluate(engine, stream, state.PhysicalField(iField), work.boundary[iField],
                                     gradients.fields[iField], work.execution[iField], region);
            SubmitInactiveGradientRows(engine, stream, gradients.fields[iField].Owned());
        }
    }
    void FiniteVolume::PrepareAuxValues(EquationDofs &state, AuxiliaryValues &output, MeanGradients &gradients,
                                        Runtime::EagerEngine &engine, const Runtime::ExecutionStream &stream, real time,
                                        std::optional<Physics::Chemistry::ChemicalWorkerPool> workers,
                                        AuxiliaryInputs inputs) const
    {
        PrepareAuxValues(state, output, gradients, engine, stream, stream,
                         time, std::move(workers), std::move(inputs));
    }
    void FiniteVolume::PrepareAuxValues(EquationDofs &state, AuxiliaryValues &output, MeanGradients &gradients,
                                        Runtime::EagerEngine &engine,
                                        const Runtime::ExecutionStream &stream,
                                        const Runtime::ExecutionStream &communication,
                                        real time,
                                        std::optional<Physics::Chemistry::ChemicalWorkerPool> workers,
                                        AuxiliaryInputs inputs) const
    {
        std::optional<AuxiliaryPreparation> preparation;
        OperatorSchedule schedule(engine, stream, communication, _data->settings.execution.overlap);
        preparation.emplace(QueueMeanGradientAuxValues(state, output, gradients, engine, stream, communication,
                                                       time, std::move(workers), std::move(inputs), true));
        Metrics().Communication()->LocalStage([&]
                                              {
            schedule.Join();
            FinishMeanGradientAuxValues(state, output, gradients, *preparation); });
    }
    OptionalRef<const R::Array<real>> FiniteVolume::CheckGradientInputs(
        const EquationDofs &state, MeanGradients &gradients, real time, const AuxiliaryInputs &inputs, bool exchangeMeans) const
    {
        OptionalRef<const R::Array<real>> incoming;
        DNDS_check_throw_info(gradients._data && gradients._data->owner.lock() == _data,
                              "foreign mean gradient workspace");
        if (exchangeMeans)
            DNDS_check_throw_info(gradients._data->stateBinding, "standalone mean-gradient preparation needs a bound mean halo");
        if (gradients._data->stateBinding)
            gradients._data->stateBinding->Check(state);
        state.RequireSchema(_data->equation.Schema());
        DNDS_check_throw_info(gradients.fields.size() == gradients._data->fields.size(), "mean gradient fields replaced");
        for (index iField = 0; iField < state.PhysicalFieldNumber(); ++iField)
        {
            const auto &a = gradients.fields[iField], &b = gradients._data->fields[iField];
            Metrics().ValidateField(a, state.PhysicalField(iField).Width() * Metrics().Dimension());
            DNDS_check_throw_info(a.Owned().SharedStorage() == b.Owned().SharedStorage() && a.Ghost().SharedStorage() == b.Ghost().SharedStorage(), "mean gradient binding changed");
        }
        DNDS_check_throw_info(!HasInterfaces() || inputs.boundary,
                              "mean-gradient preparation needs an incoming interface packet");
        if (inputs.boundary)
        {
            if (inputs.deferBoundary)
                ValidateBoundaryLayout(*inputs.boundary);
            else
                ValidateBoundaryInputs(*inputs.boundary, time);
            incoming.Emplace(inputs.boundary->FaceCenterValues().CoupledField().Owned());
        }
        gradients._data->origin.reset();
        gradients._data->ghostsReady = false;
        return incoming;
    }

    FiniteVolume::AuxiliaryPreparation FiniteVolume::PrepareGradientProperties(
        EquationDofs &state, AuxiliaryValues &output, MeanGradients &gradients, real time,
        std::optional<Physics::Chemistry::ChemicalWorkerPool> workers, AuxiliaryInputs inputs) const
    {
        gradients._data->RecordQueued(state, time, false);
        DNDS_check_throw_info(!inputs.meanGradients, "mean gradient input is owned by this preparation call");
        inputs.meanGradients.Emplace(gradients);
        const auto boundary = inputs.boundary;
        if (inputs.deferBoundary)
            inputs.boundary = {};
        auto preparation = BeginAuxValues(state, output, time, workers, inputs);
        if (inputs.deferBoundary)
        {
            DNDS_check_throw_info(boundary, "deferred gradient preparation needs a boundary descriptor");
            preparation.BindBoundary(*boundary);
        }
        return preparation;
    }

    FiniteVolume::AuxiliaryPreparation FiniteVolume::QueueMeanGradientAuxValues(
        EquationDofs &state, AuxiliaryValues &output, MeanGradients &gradients,
        R::EagerEngine &engine, const R::ExecutionStream &stream, const R::ExecutionStream &communication,
        real time, std::optional<Physics::Chemistry::ChemicalWorkerPool> workers,
        AuxiliaryInputs inputs, bool exchangeMeans, OptionalRef<CFV::FVField> barthOutput) const
    {
        using namespace EquationFVDetail;
        const bool overlap = _data->settings.execution.overlap;
        OptionalRef<const R::Array<real>> incoming;
        Metrics().Communication()->LocalStage([&]
                                              {
            DNDS_check_throw_info(engine.Owns(stream) && engine.Owns(communication) &&
                                  stream.Context().device == Device() && communication.Context().device == Device(),
                                  "foreign mean gradient execution streams");
            incoming=CheckGradientInputs(state,gradients,time,inputs,exchangeMeans); });
        auto &work = *gradients._data;
        const auto gradient = [&](CFV::ReconstructionRegion region)
        {
            SubmitMeanGradientRows(engine, stream, state, gradients, region, barthOutput);
        };
        std::optional<AuxiliaryPreparation> preparation;
        // These closures and the retained preparation must outlive exceptional
        // schedule retirement as well as ordinary worker completion.
        OperatorSchedule schedule(engine, stream, communication, overlap);
        try
        {
            std::vector<R::TransferOperation> means;
            if (exchangeMeans)
                means = schedule.Begin(work.meanHalo);
            SubmitMeanGradientBoundary(engine, stream, state, gradients, time, workers, incoming);
            if (overlap)
                gradient(CFV::ReconstructionRegion::Core);
            schedule.Await(means);
            gradient(schedule.DependentRegion());
            preparation.emplace(PrepareGradientProperties(state, output, gradients, time, workers, inputs));
            auto halos = schedule.BeginAfterCompute(work.gradientHalo);
            work.RecordQueued(state, time, true);
            if (overlap)
                preparation->Apply(engine, stream, CFV::ReconstructionRegion::Core);
            schedule.Await(halos);
            preparation->Apply(engine, stream, schedule.DependentRegion());
            return std::move(*preparation);
        }
        catch (...)
        {
            MPI::AbortIfSolverFailure("Cauchy equation auxiliary preparation failed");
            try
            {
                schedule.Join();
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("Cauchy equation auxiliary preparation failed");
            }
            work.DiscardQueued();
            throw;
        }
    }
    void FiniteVolume::CheckMeanGradientBoundary(const MeanGradients &gradients) const
    {
        DNDS_check_throw_info(gradients._data && gradients._data->owner.lock() == _data,
                              "foreign mean-gradient publication");
        auto &work = *gradients._data;
        if (work.deviceBoundaryStatus)
        {
            const auto status = work.deviceBoundaryStatus->result.To(R::Device::Host());
            RequireNumericalSuccess(status.Read().View()(0, 0), "mean-gradient boundary");
        }
    }
    void FiniteVolume::FinishMeanGradientAuxValues(const EquationDofs &state, AuxiliaryValues &output,
                                                   MeanGradients &gradients, AuxiliaryPreparation &preparation) const
    {
        CheckMeanGradientBoundary(gradients);
        gradients._data->PublishQueued(state);
        preparation.Finish(output);
    }
    real FiniteVolume::StableStep(const EquationDofs &state, const AuxiliaryValues &values, real cfl, real time) const
    {
        real dt = std::numeric_limits<real>::max();
        MPI::LocalStage(MPIInfo(Metrics().Communicator()), [&]
                        {
            DNDS_check_throw_info(std::isfinite(cfl) && cfl > 0, "positive CFL required");
            ValidateAuxValues(state, values, time);
            DNDS_check_throw_info(values.cellSpectralSum, "CFL selection requires prepared cell spectral sums");
            R::EagerEngine engine;
            R::ExecutionStream stream;
            if (Device() == R::Device::Host()) stream = engine.CreateCPUStream();
#ifdef DNDS_USE_CUDA
            else stream = engine.CreateStream(std::make_shared<R::CUDALauncher>(Device().ordinal));
#else
            else DNDS_check_throw_info(false, "CUDA stable-step selection is not compiled");
#endif
            const TimeStageOperators operation(Metrics(), stream.Context());
            dt = operation.MinimumStableStep({engine, stream}, values.cellSpectralSum->Owned(), cfl); });
        dt = Reductions().Value<Runtime::Reduction::Min>(dt);
        return dt;
    }
    FiniteVolume::AuxiliaryPreparation FiniteVolume::BeginAuxValues(const EquationDofs &state, AuxiliaryValues &output, real time,
                                                                    std::optional<Physics::Chemistry::ChemicalWorkerPool> workers, AuxiliaryInputs inputs) const
    {
        Metrics().Validate();
        _data->partition.Validate();
        state.RequireSchema(_data->equation.Schema());
        if (state.Device() == R::Device::Host())
            _data->equation.ResolveKernelProfile(state.Device());
        else
        {
            if (!_data->equation.IsACM())
                PerfectGasSpatialParameters::FromEquation(_data->equation, Metrics().Dimension()).Validate(int(state.ComponentNumber()));
            const auto &field = state.CoupledField();
            DNDS_check_throw_info(field.Owned().Layout().Kind() == R::RowLayoutKind::Table &&
                                      field.Ghost().Layout().Kind() == R::RowLayoutKind::Table,
                                  "CUDA auxiliary preparation requires combined AoS fields");
            DNDS_check_throw_info(!output.derivedOwned && !output.derivedGhost,
                                  "queued CUDA derived-field publication is not connected yet");
        }
        DNDS_check_throw_info(state.Space().Same(Metrics().Space()) && state.Device() == Device() && std::isfinite(time), "equation auxiliary row space/device/time differs");
        DNDS_check_throw_info(_data->equation.HasMixture() == bool(workers), "equation auxiliary needs exactly its matching worker backend");
        DNDS_check_throw_info(!HasInterfaces() || inputs.boundary || inputs.deferBoundary,
                              "equation auxiliary preparation needs an incoming interface packet");
        DNDS_check_throw_info(!inputs.deferBoundary || !inputs.boundary,
                              "deferred auxiliary boundary already supplies a packet");
        if (inputs.boundary)
            ValidateBoundaryInputs(*inputs.boundary, time);
        _data->boundary.ValidateEquationProducers(_data->boundaryZones);
        const auto arrays = EquationAuxiliaryArrays(output);
        const index faces = _data->stencil.stencilFaces.RowCount();
        const index rows[10]{Metrics().NumCellProc(), faces, faces, faces, Metrics().NumCell(), Metrics().NumCell(), Metrics().NumCell(), Metrics().NumCellProc(), Metrics().NumCell(), Metrics().NumCellProc() - Metrics().NumCell()};
        const index widths[8]{_data->equation.HasMixture() ? 5 : 3, 2, 1, 2, 1, 1, 2, _data->fluxPolicy.UsesDESDissipation() ? 2 : 1};
        if (output.cellTurbulentViscosity)
            DNDS_check_throw_info(_data->equation.HasRANS() && output.cellTurbulentViscosity->Layout().Kind() == R::RowLayoutKind::Table,
                                  "cell turbulent viscosity requires RANS and a dense table");
        for (int k = 0; k < int(arrays.size()); ++k)
            if (arrays[k])
            {
                DNDS_check_throw_info(arrays[k]->GetDevice() == Device() && arrays[k]->RowCount() == rows[k] && !arrays[k]->Layout().IsVariable() && (k >= 8 || arrays[k]->Layout().Width() == widths[k]), "equation auxiliary output shape/device differs");
                for (index iField = 0; iField < state.PhysicalFieldNumber(); ++iField)
                    for (const auto *input : {&state.PhysicalField(iField).Owned(), &state.PhysicalField(iField).Ghost()})
                        DNDS_check_throw_info(!Algebra::Detail::Overlaps(input->Storage(), arrays[k]->Storage()), "equation auxiliary output aliases state");
                if (inputs.boundary)
                    FiniteVolumeDetail::RequireDistinctBoundaryOutput(*arrays[k], *inputs.boundary);
                if (inputs.meanGradients)
                    for (const auto &field : inputs.meanGradients->fields)
                        for (const auto *input : {&field.Owned(), &field.Ghost()})
                            DNDS_check_throw_info(!Algebra::Detail::Overlaps(input->Storage(), arrays[k]->Storage()), "equation auxiliary output aliases mean gradients");
                for (int j = 0; j < k; ++j)
                    if (arrays[j])
                        DNDS_check_throw_info(!Algebra::Detail::Overlaps(arrays[k]->Storage(), arrays[j]->Storage()), "equation auxiliary outputs overlap");
            }
        for (const auto *field : {&output.cellSpectralSum, &output.cellWaveJump})
            if (*field)
                Metrics().ValidateField(**field, 1);
        if (output.cellPressureMinimum)
            Metrics().ValidateField(*output.cellPressureMinimum, 2);
        for (int part = 0; part < 2; ++part)
        {
            const auto &derived = part ? output.derivedGhost : output.derivedOwned;
            if (derived)
            {
                DNDS_check_throw_info(derived->GhostPart() == bool(part), "equation derived row part differs");
                derived->ValidateFor(Metrics());
                (void)derived->Current(state, _data->equation);
            }
        }
        if (output._derivedThermodynamics)
        {
            DNDS_check_throw_info(output.derivedOwned && output.derivedGhost, "derived thermodynamics needs both row parts");
            for (const auto *field : {&*output.derivedOwned, &*output.derivedGhost})
            {
                for (auto q : {DerivedQuantity::Pressure, DerivedQuantity::SoundSpeed, DerivedQuantity::DiffusionBound})
                    DNDS_check_throw_info(field->Request().Has(q), "derived thermodynamic column missing");
                if (_data->equation.HasMixture())
                    for (auto q : {DerivedQuantity::TotalEnthalpy, DerivedQuantity::PressureInternalEnergyDerivative})
                        DNDS_check_throw_info(field->Request().Has(q), "mixture characteristic thermodynamic column missing");
            }
        }
        const bool needScratch = (arrays[4] && !arrays[1]) || (arrays[5] && !arrays[2]) || (arrays[6] && !arrays[3]);
        const index scratchWidth = arrays[6] ? 4 : 3;
        if (needScratch && (!output._faceScratch || output._faceScratch->RowCount() != faces || output._faceScratch->Layout().Width() != scratchWidth))
            output._faceScratch.emplace(R::RowLayout::Dense(faces, scratchWidth), Device());
        output._equationOrigin.reset();
        if (Device() != R::Device::Host())
            return AuxiliaryPreparation::BuildQueuedState(*this, state, output, time, inputs);
        return AuxiliaryPreparation::BuildState(
            *this, state, output, time, std::move(workers), inputs);
    }
    void FiniteVolume::PrepareAuxValues(const EquationDofs &state, AuxiliaryValues &output, real time,
                                        std::optional<Physics::Chemistry::ChemicalWorkerPool> workers, AuxiliaryInputs inputs) const
    {
        auto scope = BeginAuxValues(state, output, time, std::move(workers), inputs);
        if (Device() == R::Device::Host())
            scope.Apply();
        else
        {
#ifdef DNDS_USE_CUDA
            R::EagerEngine engine;
            const auto stream = engine.CreateStream(std::make_shared<R::CUDALauncher>(Device().ordinal));
            scope.Apply(engine, stream);
            engine.Synchronize();
#else
            DNDS_check_throw_info(false, "CUDA auxiliary preparation is not built");
#endif
        }
        scope.Finish(output);
    }
    void FiniteVolume::ValidateAuxValues(const EquationDofs &state, const AuxiliaryValues &values, real time) const
    {
        Metrics().Validate();
        state.RequireSchema(_data->equation.Schema());
        DNDS_check_throw_info(state.Space().Same(Metrics().Space()) && values._equationOrigin,
                              "equation auxiliary publication is missing or belongs to another path");
        const R::ExecutionContext context{state.Device(), nullptr};
        const auto unused = R::Completion::FromExternalCompletion(context);
        const Detail::PublicationPin read(state.ReadWithGhost(context), unused);
        const auto &origin = *values._equationOrigin;
        DNDS_check_throw_info(origin.owner.lock().get() == _data.get() && origin.time == time, "equation auxiliary plan/time is stale");
        if (origin.boundary)
            ValidateBoundaryInputs(*origin.boundary, time);
        else
            DNDS_check_throw_info(!HasInterfaces(), "equation auxiliary interface publication is missing");
        origin.source.Check(state, true);
        for (index k = 0; k < index(origin.gradientInputs.size()); ++k)
        {
            const Detail::PublicationPin gradientRead(origin.gradientInputs[k].Read(context), unused);
            DNDS_check_throw_info(origin.gradientInputs[k].Version() == origin.gradientVersions[k][0] &&
                                      origin.gradientInputs[k].ShapeVersion() == origin.gradientVersions[k][1],
                                  "equation auxiliary gradient input changed");
        }
        for (index iField = 0; iField < state.PhysicalFieldNumber(); ++iField)
            DNDS_check_throw_info(origin.ghostVersions[iField] == state.PhysicalField(iField).Ghost().Version(), "equation auxiliary ghosts changed");
        const auto arrays = EquationAuxiliaryArrays(values);
        for (int k = 0; k < int(arrays.size()); ++k)
        {
            const auto &stamp = origin.outputs[k];
            DNDS_check_throw_info(bool(stamp.storage) == bool(arrays[k]), "equation auxiliary selection changed");
            if (arrays[k])
            {
                const Detail::PublicationPin pin(arrays[k]->Read(context), unused);
                DNDS_check_throw_info(stamp.storage == arrays[k]->SharedStorage() && stamp.version == arrays[k]->Version() && stamp.shape == arrays[k]->ShapeVersion(), "equation auxiliary output changed");
            }
        }
        int k = 0;
        for (const auto *field : {&values.cellSpectralSum, &values.cellWaveJump, &values.cellPressureMinimum})
        {
            DNDS_check_throw_info(!*field || (*field)->Space().Same(state.Space()), "equation auxiliary cell space changed");
            DNDS_check_throw_info(origin.ghosts[k++] == (*field ? (*field)->Ghost().SharedStorage() : nullptr), "equation auxiliary cell ghost rebound");
        }
        for (const auto *field : {&values.derivedOwned, &values.derivedGhost})
            if (*field)
            {
                const auto pin = (*field)->ReadCurrent(state, _data->equation);
            }
    }
    std::optional<BoundaryInputs> FiniteVolume::PreparedBoundaryInputs(const AuxiliaryValues &values) const
    {
        if (values._equationOrigin)
            return values._equationOrigin->boundary;
        return std::nullopt;
    }
    bool FiniteVolume::AuxiliaryBoundaryCurrent(
        const AuxiliaryValues &values, const Workspace &workspace) const
    {
        const auto prepared = PreparedBoundaryInputs(values);
        const auto bound = PreparedBoundaryInputs(workspace);
        return prepared ? bound && prepared->SamePublication(*bound) : !bound;
    }
}
