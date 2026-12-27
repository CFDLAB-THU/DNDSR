#include "Cauchy/Discretization/BoundaryFluxInput.hpp"
#include "Cauchy/Discretization/ViscousReconstruction.hpp"
#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Cauchy/Discretization/SpatialPublication.hpp"
#include "Cauchy/Discretization/SpatialBatch.hpp"
#include "Cauchy/Discretization/SpatialPreparation.hpp"
#include "Cauchy/Core/DomainPlacement.hpp"
#include "Cauchy/Implicit/NonlinearNormSum.hpp"
#include "Cauchy/Implicit/IterationChecks.hpp"
#include "DNDS/Diagnostics/Timeline.hpp"
#include "Cauchy/State/CPU/FieldKernels.hpp"
#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/Discretization/FiniteVolumeAuxiliaryInternal.hpp"
#include "DNDS/Runtime/Communication/MPIProgress.hpp"
#include "DNDS/Runtime/Execution/SessionAccess.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "DNDS/Algebra/DofHalo.hpp"
#include "Cauchy/Core/DomainExecutionContext.hpp"
#include "Cauchy/Core/OperatorSchedule.hpp"
#include "Cauchy/Core/NumericalFailure.hpp"
#include "Cauchy/Physics/PointProperties.hpp"
#include "Cauchy/Physics/ViscousFlux.hpp"
#include "Cauchy/Physics/PhysicalFlux.hpp"
#include "Cauchy/Physics/ThermalAdmissibility.hpp"
#include "Cauchy/State/RANSState.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"
#include "Cauchy/State/EquationDofCommunication.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "ImmersedWall.hpp"
#include "ImmersedColumns.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    using namespace EquationFVDetail;

    struct FiniteVolume::ReconstructionState::ImmersedSampling
    {
        real time = 0;
        ImmersedTrace trace;
        std::optional<R::TransferBinding> transfer;

        bool Matches(const ImmersedWall &wall, real requested) const
        {
            return time == requested || wall.stationary;
        }
    };

    std::shared_ptr<const FiniteVolume::ReconstructionState::ImmersedSampling>
    FiniteVolume::ReconstructionState::PrepareImmersed(const FiniteVolume &volume, real time) const
    {
        // The controller selects the same reconstruction stage and physical
        // time on every member. Its immutable owner fixes geometry and policy.
        // binding.Check has already checked both mean allocations locally.
        // Never let a local buffer/version test select a collective rebind.
        if (immersedSampling && immersedSampling->Matches(*owner->geometry.Immersed(), time))
            return immersedSampling;

        std::shared_ptr<ImmersedSampling> candidate;
        std::optional<R::TransferOptions> options;
        OptionalRef<const R::Array<real>> owned;
        owner->metrics.Communication()->LocalStage([&]
                                                   {
            candidate = std::make_shared<ImmersedSampling>();
            candidate->time = time;
            options.emplace(owner->HaloTransferOptions("immersed-traces"));
            owned.Emplace(binding.snapshot.CoupledField().Owned()); });
        // The caller commits this replacement only after admitting its
        // transfer. A rejected candidate cannot invalidate the prior pose.
        candidate->transfer.emplace(candidate->trace.Prepare(volume, *owned, time, std::move(*options)));
        return candidate;
    }
    // Entry validation must allow ordered pending producers. Access reservations
    // belong to queued operators/transfers; immediate read/write probes would
    // incorrectly reject valid work on the same compute lane. A non-mutating
    // reservation preflight may reject external immediate leases before MPI.
    void FiniteVolume::PrepareCorrectionAux(EquationDofs &state, ReconstructionState &reconstruction,
                                            Workspace &work, AuxiliaryValues &auxiliary,
                                            Runtime::EagerEngine &engine, const Runtime::ExecutionStream &stream, real time) const
    {
        PrepareCorrectionAux(state, reconstruction, work, auxiliary, engine,
                             stream, stream, time);
    }
    void FiniteVolume::PrepareCorrectionAux(EquationDofs &state, ReconstructionState &reconstruction,
                                            Workspace &work, AuxiliaryValues &auxiliary,
                                            Runtime::EagerEngine &engine,
                                            const Runtime::ExecutionStream &stream,
                                            const Runtime::ExecutionStream &communication,
                                            real time,
                                            OptionalRef<const QueuedEvaluationDependency> dependency) const
    {
        SpatialBatch::PrepareCorrections(*Metrics().Communication(), engine, stream, communication,
                                         {{{*this, state, reconstruction, work, time}, auxiliary, true, dependency ? std::make_shared<QueuedEvaluationDependency>(*dependency) : nullptr, {}}});
    }
    void FiniteVolume::EnsureCenterSourceGradient(EquationDofs &state, ReconstructionState &reconstruction, Workspace &work,
                                                  R::EagerEngine &engine, const R::ExecutionStream &compute,
                                                  const R::ExecutionStream &communication, real time) const
    {
        if (!_data->equation.HasRANS() || _data->settings.implicit.sourceJacobianMode != "center")
            return;
        if (work.centerGradientInput && work.centerGradientInput->Current(state, work.incoming, time))
            return;
        auto reconstructionSession = reconstruction.session.Acquire();
        auto workspaceSession = work.session.Acquire();

        OptionalRef<const R::Array<real>> incoming;
        {
            ValidateWorkspace(state, work);
            DNDS_check_throw_info(reconstruction.owner == _data, "foreign equation reconstruction state");
            reconstruction.binding.Check(state);
            DNDS_check_throw_info(!HasInterfaces() || work.incoming, "centered gradient needs a current interface packet");
            if (work.incoming)
            {
                ValidateBoundaryInputs(*work.incoming, time);
                incoming.Emplace(work.incoming->FaceCenterValues().CoupledField().Owned());
            }
            if (_data->settings.CheckHaloFreshness())
                for (index field = 0; field < state.PhysicalFieldNumber(); ++field)
                    reconstruction.meanHalo[field].RequireCurrent(state.PhysicalField(field), reconstruction.meanEpoch);
        }
        // The only RANS IBM path has prepared shifted wall sites. A
        // projected ACM trace cannot require a turbulence source gradient.
        DNDS_check_throw_info(!_data->geometry.Immersed() || _data->shiftedWallSites,
                              "immersed RANS requires a reconstructed wall");
        EnsureMeanGradientWorkspace(state, work);
        auto &gradients = *work.meanGradients;
        OperatorSchedule schedule(engine, compute, communication, false);
        SubmitMeanGradientBoundary(engine, compute, state, gradients, time, work.workers, incoming);
        SubmitMeanGradientRows(engine, compute, state, gradients, CFV::ReconstructionRegion::All);
        {
            schedule.Join();
            CheckMeanGradientBoundary(gradients);
            work.centerGradientInput.emplace(state, work.incoming, time);
        }
    }
    void FiniteVolume::Evaluate(EquationDofs &state, EquationDofs &residual, ReconstructionState &reconstruction, Workspace &work,
                                Runtime::EagerEngine &engine, const Runtime::ExecutionStream &stream, real time, OptionalRef<R::Array<real>> sourceDerivative) const
    {
        EvaluateImpl(state, OptionalRef<EquationDofs>(residual), reconstruction,
                     work, engine, stream, stream, time, {}, {}, sourceDerivative);
    }
    void FiniteVolume::Evaluate(EquationDofs &state, EquationDofs &residual, ReconstructionState &reconstruction, Workspace &work,
                                AuxiliaryValues &auxiliary, Runtime::EagerEngine &engine,
                                const Runtime::ExecutionStream &stream, real time, OptionalRef<R::Array<real>> sourceDerivative) const
    {
        EvaluateImpl(state, OptionalRef<EquationDofs>(residual), reconstruction,
                     work, engine, stream, stream, time,
                     OptionalRef<AuxiliaryValues>(auxiliary), {}, sourceDerivative);
    }
    void FiniteVolume::PrepareReconstruction(EquationDofs &state, ReconstructionState &reconstruction, Workspace &work, Runtime::EagerEngine &engine,
                                             const Runtime::ExecutionStream &stream, real time) const
    {
        EvaluateImpl(state, {}, reconstruction, work, engine, stream, stream,
                     time);
    }
    void FiniteVolume::RefreshSamplingInputs(EquationDofs &state, ReconstructionState &reconstruction, Workspace &work, Runtime::EagerEngine &engine,
                                             const Runtime::ExecutionStream &stream,
                                             const Runtime::ExecutionStream &communication) const
    {
        SpatialBatch::Run({*Metrics().Communication()}, engine, stream, communication,
                          {{{*this, state, reconstruction, work, 0}}}, 0, 0, true);
    }
    void FiniteVolume::Execute(EquationDofs &state,
                               ReconstructionState &reconstruction,
                               Workspace &work,
                               DomainExecutionContext &context,
                               FiniteVolumeEvaluation evaluation) const
    {
        ExecuteImpl(state, reconstruction, work, context, std::move(evaluation), {});
    }
    void FiniteVolume::ExecuteImpl(EquationDofs &state, ReconstructionState &reconstruction, Workspace &work,
                                   DomainExecutionContext &context, FiniteVolumeEvaluation evaluation,
                                   OptionalRef<SpatialPublication> publication) const
    {
        auto &engine = context.Engine();
        const auto &stream = context.ComputeStream();
        const auto &communication = context.CommunicationStream();
        switch (evaluation.mode)
        {
        case FiniteVolumeEvaluationMode::SpatialResidual:
            DNDS_check_throw_info(evaluation.residual,
                                  "spatial FV evaluation requires a residual output");
            {
                auto dependency = context.AcquireEvaluationDependency();
                if (evaluation.auxiliary)
                    EvaluateImpl(state, OptionalRef<EquationDofs>(*evaluation.residual),
                                 reconstruction, work, engine, stream, communication,
                                 evaluation.time,
                                 OptionalRef<AuxiliaryValues>(*evaluation.auxiliary),
                                 dependency ? OptionalRef<const QueuedEvaluationDependency>(*dependency)
                                            : OptionalRef<const QueuedEvaluationDependency>{},
                                 evaluation.sourceDerivative, evaluation.submitResidualConsumer, publication);
                else
                    EvaluateImpl(state, OptionalRef<EquationDofs>(*evaluation.residual),
                                 reconstruction, work, engine, stream, communication,
                                 evaluation.time, {},
                                 dependency ? OptionalRef<const QueuedEvaluationDependency>(*dependency)
                                            : OptionalRef<const QueuedEvaluationDependency>{},
                                 evaluation.sourceDerivative, evaluation.submitResidualConsumer, publication);
                return;
            }
        case FiniteVolumeEvaluationMode::ReconstructionOnly:
            DNDS_check_throw_info(!evaluation.residual && !evaluation.auxiliary && !evaluation.sourceDerivative,
                                  "reconstruction-only FV evaluation accepts no spatial outputs");
            EvaluateImpl(state, {}, reconstruction, work, engine, stream,
                         communication, evaluation.time, {}, {}, {}, {}, {}, evaluation.seedSweep);
            return;
        case FiniteVolumeEvaluationMode::SamplingInputs:
            DNDS_check_throw_info(!evaluation.residual && !evaluation.auxiliary && !evaluation.sourceDerivative,
                                  "sampling-input FV evaluation accepts no spatial outputs");
            RefreshSamplingInputs(state, reconstruction, work, engine, stream,
                                  communication);
            return;
        }
        DNDS_check_throw_info(false, "unknown finite-volume evaluation mode");
    }
    void FiniteVolume::EvaluateMean(EquationDofs &state, EquationDofs &residual, MeanWorkspace &work,
                                    Runtime::EagerEngine &engine, const Runtime::ExecutionStream &stream, real time) const
    {
        EvaluateImpl(state, OptionalRef<EquationDofs>(residual),
                     *work.reconstruction, *work.work, engine, stream, stream,
                     time);
    }
    void FiniteVolume::ObserveBoundary(EquationDofs &state, EquationDofs &scratch, ReconstructionState &reconstruction,
                                       Workspace &work, DomainExecutionContext &context, real time) const
    {
        const bool valid = Reductions().Value<R::Reduction::Min>(int(reconstruction.FinalizedCurrent())) != 0;
        SpatialBatch(*context.Rank(), *this).ObserveBoundaries({{{*this, state, reconstruction, work, time}, scratch, valid}}, !valid);
    }

    void SpatialBatch::ObserveBoundaries(const std::vector<EndpointInput> &inputs, bool prepareWarm)
    {
        const TimelineScope timeline("Cauchy/FV/EndpointFlux");
        // Keep the previously reported solver diagnostics across an endpoint
        // flux refresh, including a failed refresh or warm-only restart.
        struct Saved
        {
            FiniteVolume::Workspace &work;
            decltype(work.iterations) iterations = work.iterations;
            decltype(work.relativeUpdate) relative = work.relativeUpdate;
            decltype(work.faceFallbacks) fallbacks = work.faceFallbacks;
            decltype(work.characteristicFallbacks) characteristic = work.characteristicFallbacks;
            decltype(work.directPPLimited) limited = work.directPPLimited;
            decltype(work.directPPMinimum) minimum = work.directPPMinimum;
            decltype(work.positivity) positivity = work.positivity;
            explicit Saved(FiniteVolume::Workspace &w) : work(w) {}
            ~Saved()
            {
                work.iterations = iterations;
                work.relativeUpdate = relative;
                work.faceFallbacks = fallbacks;
                work.characteristicFallbacks = characteristic;
                work.directPPLimited = limited;
                work.directPPMinimum = minimum;
                work.positivity = positivity;
            }
        };
        std::vector<std::unique_ptr<Saved>> saved;
        std::vector<Request> requests;
        std::vector<std::shared_ptr<FiniteVolume::ReconstructionState>> detached;
        try
        {
            const auto prepareRequests = [&](std::vector<FiniteVolume::ReconstructionRestore> &restores)
            {
                for (const auto &entry : inputs)
                {
                    const auto &in = entry.input;
                    auto &work = in.work;
                    auto &guard = *saved.emplace_back(std::make_unique<Saved>(work));
                    work.physicalLoads.reset();
                    if (!entry.finalized)
                    {
                        // A warm guess can predate limiter publication. Keep
                        // both the coefficients and PP decisions private.
                        auto &state = detached.at(entry.slot);
                        std::optional<R::ExecutionStream> lane;
                        if (in.plan.Device() != R::Device::Host())
                            lane = _rank.Compute();
                        restores.push_back(in.plan.ReserveReconstructionRestore(state, in.reconstruction.WarmValues(), {}, false, lane));
                        if (guard.positivity)
                            work.positivity = std::make_shared<FiniteVolume::PositivityWorkspace>(in.plan._data, in.state, work.workers, false);
                    }
                    auto &reconstruction = entry.finalized ? in.reconstruction : *detached.at(entry.slot);
                    requests.push_back({{in.plan, in.state, reconstruction, work, in.time}, std::ref(entry.scratch)});
                    requests.back().purpose = entry.finalized ? FiniteVolume::SpatialPurpose::Observe
                                                              : FiniteVolume::SpatialPurpose::FinalizeForObservation;
                }
            };
            std::vector<FiniteVolume::ReconstructionRestore> restores;
            if (prepareWarm)
            {
                const MPIInfo control(ControlCommunicator());
                std::vector<std::optional<SpatialPreparation::Reconstruction>> slots;
                MPI::LocalStage(control, [&]
                                {
                    slots.resize(SlotCount());
                    for (const auto &entry : inputs)
                        if (!entry.finalized)
                        {
                            auto &slot = slots.at(entry.slot);
                            DNDS_check_throw_info(!slot, "repeated warm endpoint reconstruction slot");
                            slot.emplace(SpatialPreparation::Reconstruction{entry.input.plan, entry.input.state});
                        } });
                detached = SpatialPreparation::Reconstruct(control, slots);
                // Admit all reservations before copying any coefficients.
                MPI::LocalStage(control, [&]
                                { prepareRequests(restores); }, "warm endpoint preparation failed on another rank");
                MPI::LocalStage(control, [&]
                                { for (auto &restore : restores) restore.Commit(); }, "warm endpoint copy failed on another rank");
            }
            else
                prepareRequests(restores);
            Run({*_control, *_transfers}, _rank.Engine(), _rank.Compute(), _rank.Communication(), requests, 0, _orders, false, std::ref(*this));
        }
        catch (...)
        {
            for (auto &slot : saved)
                slot->work.boundaryMomentumCurrent = slot->work.boundaryFacialFluxCurrent = false;
            throw;
        }
    }

    /// Stable local state between phases. All queued kernels borrow their
    /// ordinary views. A delayed publication holds the frame, including both
    /// session tickets, until the producer prefix is retired.
    struct FiniteVolume::SpatialFrame
    {
        const FiniteVolume &plan;
        EquationDofs &state;
        ReconstructionState &reconstruction;
        Workspace &work;
        real time;
        R::EagerEngine &engine;
        R::ExecutionStream stream, communication;
        OptionalRef<EquationDofs> residual;
        OptionalRef<AuxiliaryValues> auxiliary;
        OptionalRef<const QueuedEvaluationDependency> dependency;
        OptionalRef<R::Array<real>> sourceDerivative;
        OptionalRef<SpatialPublication> publication;
        bool seedSweep;
        SpatialPurpose purpose;

        const std::shared_ptr<const Data> &_data = plan._data;
        const NumericsSettings &numerics = _data->settings.numerics;
        R::SessionAccess::Lease reconstructionSession = reconstruction.session.Acquire();
        R::SessionAccess::Lease session = work.session.Acquire();
        Workspace::ActiveReconstruction activeReconstruction = work.BindReconstruction(reconstruction);
        const Workspace::PhaseTime total{work, Workspace::TotalPhase};
        const bool observation = purpose != SpatialPurpose::Solver;
        const bool frozen = purpose == SpatialPurpose::Observe;
        MeanGradients::Data::Pending pendingGradient;
        std::optional<AuxiliaryPreparation> auxiliaryPreparation;
        std::optional<BoundaryInputs> boundary;
        OptionalRef<const R::Array<real>> incoming, incomingCenters;
        std::vector<std::shared_ptr<Workspace::RHSSubmission>> rhsSubmissions;
        std::shared_ptr<Workspace::CharacteristicSubmission> characteristicSubmission;
        std::shared_ptr<Workspace::CharacteristicSubmission> inlineCharacteristicSubmission;
        std::shared_ptr<Workspace::GradientPositivitySubmission> gradientPositivitySubmission;
        OptionalRef<CFV::FVField> producerBarth;
        const bool overlap = _data->settings.execution.overlap;
        const bool variational = !work.meanOnly && numerics.reconstruction == "variational";
        const int sweeps = observation ? 0 : seedSweep ? 1
                                                       : numerics.reconstructionIterations;
        const bool firstSweep = overlap && variational && !_data->reconstructionAMG && !work.limitedVR && sweeps > 0;
        const bool directGradientWork = (!work.meanOnly && numerics.reconstruction == "gradient") ||
                                        (_data->equation.HasRANS() &&
                                         (numerics.reconstruction == "constant" ||
                                          work.meanOnly));

        CFV::ReconstructionRegion Rest() const
        {
            return overlap ? CFV::ReconstructionRegion::HaloDependent : CFV::ReconstructionRegion::All;
        }
        const CFV::ReconstructionRegion rest = Rest();
        const std::shared_ptr<IterationChecks> checks = publication ? publication->checks : nullptr;
        bool gradientAuxiliary = false, centerSourceGradient = false, needsAuxiliaryPreparation = false;
        bool separateMeanGradient = false, gradientWork = false, ransP1Overlay = false;
        bool fusedGradient = false, converged = false, measure = false;
        const bool useFluxScratch = reconstruction.distinctFinalized;
        const bool modalLimiter = !frozen && variational && numerics.limiter == "WBAP";
        const bool ppRefreshFromWarm = useFluxScratch && work.positivity && !modalLimiter;
        const bool separateViscous = useFluxScratch && _data->equation.Viscous() &&
                                     FiniteVolumeDetail::UsesUnlimitedViscousReconstruction(_data->settings);

        void Validate(bool samplingOnly)
        {
            if (samplingOnly)
            {
                plan.ValidateWorkspace(state, work);
                DNDS_check_throw_info(engine.Owns(stream) && engine.Owns(communication) &&
                                          stream.Context().device == plan.Device() && communication.Context().device == plan.Device(),
                                      "sampling refresh stream or placement differs");
                return;
            }
            if (!auxiliary && work.rhsAuxiliary)
                auxiliary.Emplace(*work.rhsAuxiliary);
            gradientAuxiliary = auxiliary && (_data->fluxPolicy.UsesDESDissipation() ||
                                              (_data->equation.HasRANS() && _data->equation.RANS().ComponentNumber() == 2));
            centerSourceGradient = auxiliary && _data->equation.HasRANS() &&
                                   _data->settings.implicit.sourceJacobianMode == "center";
            ransP1Overlay = !work.meanOnly && _data->settings.numerics.ransP1Overlay;
            needsAuxiliaryPreparation = auxiliary && !gradientAuxiliary;
            separateMeanGradient = !gradientAuxiliary &&
                                   (directGradientWork || centerSourceGradient || ransP1Overlay || bool(work.limitedVR));
            gradientWork = separateMeanGradient || bool(work.primitiveGradient);
            work.centerGradientInput.reset();
            work.rhsState.reset();
            work.rhsCoefficients.reset();
            work.rhsUnlimitedViscousCoefficients.reset();
            work.relativeUpdate = !work.meanOnly && _data->settings.numerics.reconstruction == "variational" ? std::numeric_limits<real>::infinity() : 0;
            work.faceFallbacks = {};
            work.diagnostics.Reset();
            work.characteristicFallbacks = 0;
            DNDS_check_throw_info(work.owner == _data && reconstruction.owner == _data &&
                                      std::isfinite(time) &&
                                      engine.Owns(stream) && engine.Owns(communication) &&
                                      stream.Context().device == plan.Device() &&
                                      communication.Context().device == plan.Device(),
                                  "foreign equation workspace/state, invalid time or stream placement");
            plan.ValidateWorkspace(state, work);
            reconstruction.binding.Check(state);
            if (residual)
            {
                DNDS_check_throw_info((!_data->fluxPolicy.UsesDESDissipation() && (work.meanOnly || !_data->settings.numerics.ransCellCenterViscosity)) ||
                                          (auxiliary && auxiliary->cellTurbulentViscosity),
                                      "RANS face viscosity or DES dissipation requires prepared cell turbulence");
                auto &output = *residual;
                output.RequireSchema(_data->equation.Schema());
                state.RequireCompatible(output);
                EquationDofOperations::RequireDistinct(state, output);
                if (reconstruction.coefficients)
                {
                    EquationDofOperations::RequireDistinct(reconstruction.WarmValues(), output);
                    EquationDofOperations::RequireDistinct(reconstruction.FinalizedValues(), output);
                }
                // Reject an external output reader on every checked rank before
                // posting any halo or mutating an earlier physical field. Late
                // RHS reservation alone is insufficient: a UT/library caller
                // could catch on one rank while peers enter the final reduction.
                // This is a dry run, not an immediate write lease or GPU fence.
                for (index iField = 0; iField < output.PhysicalFieldNumber(); ++iField)
                    output.PhysicalField(iField).Owned().Storage().ValidateReservation(
                        R::AccessMode::Write, plan.Device(), engine.ChecksAccess());
            }
            if (sourceDerivative)
            {
                DNDS_check_throw_info(residual, "source derivative needs a residual output");
                work.ValidateSourceDerivative(*sourceDerivative, state, *residual, reconstruction, engine);
            }
            DNDS_check_throw_info(!plan.HasInterfaces() || work.incoming || dependency,
                                  "FV evaluation needs a ready interface packet");
            if (dependency)
            {
                DNDS_check_throw_info(dependency->incoming,
                                      "queued interface evaluation requires stable receiver buffers");
                boundary = *dependency->incoming;
                plan.ValidateBoundaryLayout(*boundary);
            }
            else if (work.incoming)
            {
                boundary = *work.incoming;
                plan.ValidateBoundaryInputs(*boundary, time);
            }
            if (boundary)
            {
                incomingCenters.Emplace(boundary->FaceCenterValues().CoupledField().Owned());
                incoming.Emplace(FiniteVolumeDetail::BoundaryFluxInput(_data->stencil, *boundary));
            }
            _data->partition.Validate();
            work.boundaryMomentumCurrent = work.boundaryFacialFluxCurrent = false;
            DNDS_check_throw_info(!seedSweep || (variational && !_data->reconstructionAMG && !residual),
                                  "a local VR seed requires the Jacobi reconstruction operator");
        }

        bool NeedsHostTrace() const { return _data->geometry.Immersed() && !_data->shiftedWallSites; }

        void ApplyTrace()
        {
            const auto &traces = reconstruction.immersedSampling->trace.ApplyReady(_data->geometry.Immersed()->viscosity, work.immersed);
            incomingCenters.Emplace(traces);
            incoming.Emplace(traces);
        }

        void Prepare()
        {
            if (gradientAuxiliary || centerSourceGradient || ransP1Overlay)
                plan.EnsureMeanGradientWorkspace(state, work);
            // Mean-only Barth bounds require no raw-gradient halo. Publish both
            // outputs at the existing producer, leaving SST's raw halo and the
            // limited-gradient consumer halo in their original schedule positions.
            if (plan.Device().space == R::MemorySpace::CUDA && _data->equation.IsACM() && work.prepareP1 &&
                _data->settings.numerics.P1Limiter() == "Barth" && state.PhysicalFieldNumber() == 1 &&
                state.ComponentNumber() >= 4 && state.ComponentNumber() <= 6)
                producerBarth.Emplace(work.directGradients.front());
            if (needsAuxiliaryPreparation)
            {
                AuxiliaryInputs inputs;
                inputs.deferBoundary = bool(dependency);
                if (work.incoming && !dependency)
                    inputs.boundary.Emplace(*work.incoming);
                auxiliaryPreparation.emplace(plan.BeginAuxValues(state, *auxiliary, time, work.workers, inputs));
            }
            work.BeginNumericalStatus(engine, stream, bool(residual));
        }

        void Sweep(CFV::ReconstructionRegion region)
        {
            const TimelineScope vrTimeline("Cauchy/CFV/Reconstruction/Submit");
            const auto timing = work.BeginQueuedPhase(engine, stream, Workspace::VRPhase);
            if (_data->reconstructionAMG)
            {
                DNDS_check_throw_info(region == CFV::ReconstructionRegion::All,
                                      "AMG reconstruction is an unsplit single-device operator");
                for (index iField = 0; iField < state.PhysicalFieldNumber(); ++iField)
                {
                    auto &field = work.fields[iField];
                    DNDS_check_throw_info(field.reconstruction && field.reconstructionBoundary && field.reconstructionAMG,
                                          "AMG reconstruction workspace is incomplete");
                    _data->reconstructionAMG->SubmitDefectCorrection(
                        engine, stream, state.PhysicalField(iField), reconstruction.WarmValues().PhysicalField(iField),
                        *field.reconstructionBoundary, field.reconstruction->temporary, *field.reconstructionAMG);
                }
                work.EndQueuedPhase(engine, stream, timing);
                return;
            }
            for (index iField = 0; iField < state.PhysicalFieldNumber(); ++iField)
            {
                auto &field = work.fields[iField];
                DNDS_check_throw_info(_data->reconstruction && field.reconstruction &&
                                          field.reconstructionBoundary,
                                      "VR schedule lacks polynomial workspace");
                if (work.limitedVR)
                    _data->reconstruction->SubmitReconstructionIterLimitedTo(
                        engine, stream, state.PhysicalField(iField), reconstruction.WarmValues().PhysicalField(iField),
                        *field.reconstruction, *field.reconstructionBoundary, work.limitedVR->targetCoefficients[iField],
                        work.limitedVR->alpha, region, _data->reconstructionKernel);
                else
                    _data->reconstruction->SubmitReconstructionIterTo(
                        engine, stream, state.PhysicalField(iField), reconstruction.WarmValues().PhysicalField(iField),
                        *field.reconstruction, *field.reconstructionBoundary, region, _data->reconstructionKernel);
            }
            work.EndQueuedPhase(engine, stream, timing);
        }

        void Gradient(CFV::ReconstructionRegion region)
        {
            const auto timing = work.BeginQueuedPhase(engine, stream, Workspace::GradientPhase);
            if (work.meanGradients && !gradientAuxiliary)
                plan.SubmitMeanGradientRows(engine, stream, state, *work.meanGradients, region, producerBarth);
            work.SubmitPrimitiveGradients(engine, stream, state, region);
            work.EndQueuedPhase(engine, stream, timing);
        }

        void SubmitCore(OperatorSchedule &schedule)
        {
            if (auxiliaryPreparation && overlap)
            {
                if (dependency)
                    auxiliaryPreparation->ApplyInterfaceIndependent(engine, stream);
                else
                    auxiliaryPreparation->Apply(engine, stream, CFV::ReconstructionRegion::Core);
            }
            if (!dependency)
                work.SubmitBoundary(engine, stream, state, variational && numerics.reconstructionBoundaryFromPolynomial,
                                    time, {}, incoming, incomingCenters);
            const auto gradientBoundary = [&]
            {
                if (separateMeanGradient)
                    plan.SubmitMeanGradientBoundary(engine, stream, state, *work.meanGradients, time, work.workers, incomingCenters);
            };
            if (!dependency)
                gradientBoundary();
            if (gradientWork && overlap && !dependency)
                Gradient(CFV::ReconstructionRegion::Core);
            if (firstSweep && !dependency)
                Sweep(CFV::ReconstructionRegion::Core);
            if (dependency)
            {
                schedule.PublishAfter(dependency->completion, [plan = plan, publish = dependency->publish, boundary = boundary, time = time]
                                      {
                publish();
                plan.ValidateBoundaryPublication(*boundary, time); });
                if (needsAuxiliaryPreparation)
                {
                    // Binding declares known allocations now; the one-round slot
                    // becomes published on the ordered lane before numerical use.
                    auxiliaryPreparation->BindBoundary(*boundary);
                    if (overlap)
                        auxiliaryPreparation->Apply(engine, stream, CFV::ReconstructionRegion::Core);
                }
                work.SubmitBoundary(engine, stream, state, variational && numerics.reconstructionBoundaryFromPolynomial,
                                    time, {}, incoming, incomingCenters);
                gradientBoundary();
                // MPI-local core does not imply interface independence.
                if (gradientWork && overlap)
                    Gradient(CFV::ReconstructionRegion::Core);
                if (firstSweep)
                    Sweep(CFV::ReconstructionRegion::Core);
            }
        }

        void PrepareGradientProperties()
        {
            auto &gradients = *work.meanGradients;
            AuxiliaryInputs inputs;
            if (boundary)
                inputs.boundary.Emplace(*boundary);
            inputs.deferBoundary = bool(dependency);
            const auto centers = plan.CheckGradientInputs(state, gradients, time, inputs, false);
            plan.SubmitMeanGradientBoundary(engine, stream, state, gradients, time, work.workers, centers);
            if (overlap)
                plan.SubmitMeanGradientRows(engine, stream, state, gradients, CFV::ReconstructionRegion::Core, producerBarth);
            plan.SubmitMeanGradientRows(engine, stream, state, gradients, rest, producerBarth);
            pendingGradient.Begin(gradients._data);
            auxiliaryPreparation.emplace(plan.PrepareGradientProperties(state, *auxiliary, gradients, time, work.workers, inputs));
        }

        void CompleteGradients()
        {
            if (needsAuxiliaryPreparation || gradientAuxiliary)
                auxiliaryPreparation->Apply(engine, stream, rest);
            if (gradientWork)
                Gradient(rest);
            if (directGradientWork && !frozen)
            {
                for (index iField = 0; iField < index(work.fields.size()); ++iField)
                {
                    auto &field = work.fields[iField];
                    if (!work.meanOnly && numerics.reconstruction == "gradient" && !work.nativeDirectGradient)
                    {
                        DNDS_check_throw_info(_data->reconstruction,
                                              "gradient-to-modal conversion requires a polynomial plan");
                        _data->gradient.ConvertToCoefficients(engine, stream, *field.gradient, *_data->reconstruction,
                                                              reconstruction.WarmValues().PhysicalField(iField));
                    }
                    else if (_data->reconstruction)
                        Algebra::Fill(engine, stream, reconstruction.WarmValues().PhysicalField(iField), 0.);
                }
            }

            if (work.prepareP1)
            {
                fusedGradient = work.SupportsFusedGradient(state);
                if (fusedGradient)
                    work.PrepareFusedGradientStatistics();
            }
        }

        bool NeedsRawGradient() const
        {
            const bool refreshWeak = !observation && work.limitedVR && numerics.limitedVR.weakAlphaMax > 0 &&
                                     (!numerics.limitedVR.weakFreezeWithinImplicitStage || reconstruction.newLimitedVRStage);

            return work.prepareP1 && !gradientAuxiliary && (numerics.P1UsesWBAP() || refreshWeak);
        }

        void LimitGradient(CFV::ReconstructionRegion region)
        {
            if (fusedGradient)
            {
                work.SubmitFusedGradient(engine, stream, state, region);
                return;
            }
            if (work.gradientFlowCompact || work.inlineGradientCharacteristics)
            {
                work.SubmitMatrixFreeGradient(engine, stream, state, region);
                return;
            }
            for (index field = 0; field < index(work.fields.size()); ++field)
                _data->gradient.LimitWBAP3(
                    engine, stream, *work.fields[field].gradient, work.directGradients[field],
                    *work.fields[field].gradientExecution,
                    field == work.flowCharacteristicField && work.gradientFlowCharacteristic
                        ? CFV::GradientFaceCharacteristicTransformRef(std::cref(*work.gradientFlowCharacteristic))
                        : std::nullopt,
                    region, std::nullopt, 0, numerics.cfv.WBAP_nStd);
        }

        void SubmitGradientCore()
        {
            if (work.prepareP1 && numerics.P1UsesWBAP())
            {
                if (work.gradientFlowCharacteristic || work.gradientFlowCompact)
                    characteristicSubmission = work.SubmitCharacteristics(engine, stream, state, OptionalRef<const AuxiliaryValues>(auxiliary));

                if (overlap)
                    LimitGradient(CFV::ReconstructionRegion::Core);
            }
        }

        void FinishGradient()
        {
            if (work.prepareP1)
            {
                const auto &limiter = numerics.P1Limiter();
                const bool wbap = numerics.P1UsesWBAP();
                if (wbap)
                {

                    LimitGradient(rest);
                    if (work.inlineGradientCharacteristics)
                        inlineCharacteristicSubmission = work.FinalizeInlineCharacteristics(engine, stream);
                    if (!fusedGradient && limiter == "WBAP_Barth")
                        work.SubmitGradientLimiter(engine, stream, state, true, true);
                }
                else if (!producerBarth && (limiter == "Barth" || _data->settings.PreparedP1Positivity()))
                    work.SubmitGradientLimiter(engine, stream, state, limiter == "Barth");
                if (_data->settings.PreparedP1Positivity())
                {
                    const auto timing = work.BeginQueuedPhase(engine, stream, Workspace::PPPhase);
                    gradientPositivitySubmission = work.SubmitGradientPositivity(engine, stream, state, fusedGradient);
                    work.EndQueuedPhase(engine, stream, timing);
                }
            }
        }

        std::optional<LimitedVRWorkspace::Pass> limiter;
        void PrepareLimitedVR()
        {
            if (!work.limitedVR || observation)
                return;
            DNDS_check_throw_info(reconstruction.limitedVRHistory, "LVR reconstruction state has no history");
            const auto flow = state.LocateBlock("flow");
            limiter.emplace(LimitedVRWorkspace::Pass{*_data, state, work.directGradients, *work.fields[flow.physicalField].gradient,
                                                     *reconstruction.limitedVRHistory, R::LocalCompute(engine, stream), reconstruction.newLimitedVRStage});
            work.limitedVR->Prepare(*limiter);
        }

        bool Sweeping(int iteration) const { return variational && !converged && iteration < sweeps; }
        bool NeedsCoefficients(int iteration) const { return Sweeping(iteration) && !(iteration == 0 && firstSweep); }

        bool MeasuresSweep(int iteration) const
        {
            return numerics.reconstructionTolerance > 0 &&
                   ((iteration + 1) % numerics.reconstructionResidualCheckInterval == 0 || iteration + 1 == sweeps);
        }

        void FinishSweep(int iteration)
        {
            Sweep(_data->reconstructionAMG ? CFV::ReconstructionRegion::All : rest);
            measure = MeasuresSweep(iteration);
            if (measure)
                work.SubmitReconstructionNorm(engine, stream, reconstruction.WarmValues());
        }
        void CommitSweep(int iteration, const SpanView<const real> sums)
        {
            if (measure)
            {
                const auto norms = sums.size() ? std::array<real, 2>{sums[0], sums[1]} : work.ReadReconstructionNorm();
                work.relativeUpdate = std::sqrt(norms[0] / std::max(norms[1], real(1e-300)));
                converged = work.relativeUpdate <= numerics.reconstructionTolerance;
            }
            for (index iField = 0; iField < index(work.fields.size()); ++iField)
                _data->reconstruction->SubmitCommitReconstruction(engine, stream,
                                                                  reconstruction.WarmValues().PhysicalField(iField),
                                                                  *work.fields[iField].reconstruction);

            work.iterations = iteration + 1;
        }

        void PrepareLimiter()
        {
            if (!variational && !frozen && !directGradientWork && _data->reconstruction)
                for (index iField = 0; iField < index(work.fields.size()); ++iField)
                    Algebra::Fill(engine, stream, reconstruction.WarmValues().PhysicalField(iField), 0.);
            if (!frozen && useFluxScratch && !ppRefreshFromWarm)
                for (index iField = 0; iField < state.PhysicalFieldNumber(); ++iField)
                    Algebra::Copy(engine, stream, reconstruction.MutableFinalized().PhysicalField(iField),
                                  reconstruction.WarmValues().PhysicalField(iField));
            // Direct P1 is prepared before any VR sweep. The conventional
            // modal WBAP acts on the reconstructed polynomial here.

            if (modalLimiter && work.flowCharacteristic && !characteristicSubmission)
                characteristicSubmission = work.SubmitCharacteristics(engine, stream, state, OptionalRef<const AuxiliaryValues>(auxiliary));
        }

        void LimitModal(int order, CFV::ReconstructionRegion region)
        {
            for (index iField = 0; iField < index(work.fields.size()); ++iField)
                _data->reconstruction->SubmitLimiterWBAP_3OrderTo(
                    engine, stream, reconstruction.MutableFinalized().PhysicalField(iField),
                    *work.fields[iField].reconstruction, order,
                    iField == work.flowCharacteristicField && work.flowCharacteristic
                        ? CFV::FaceCharacteristicTransformRef(std::cref(*work.flowCharacteristic))
                        : std::nullopt,
                    region);
        }

        void CommitModal()
        {
            for (index iField = 0; iField < index(work.fields.size()); ++iField)
                _data->reconstruction->SubmitCommitReconstruction(
                    engine, stream, reconstruction.MutableFinalized().PhysicalField(iField),
                    *work.fields[iField].reconstruction);
        }

        void PrepareFlux()
        {
            const auto positivityTiming = !frozen && work.positivity
                                              ? work.BeginQueuedPhase(engine, stream, Workspace::PPPhase)
                                              : nullptr;
            if (!frozen && work.positivity)
            {
                // One controller sequence for inline CPU, worker CPU and CUDA.
                // PP performs point-local recovery inside its queued producer.
                // Only the enclosing reporting drain observes its compact
                // summary; no host decision interrupts local backtracking.
                work.positivity->Apply(engine, stream, state, reconstruction.WarmValues(),
                                       reconstruction.MutableFinalized(), ppRefreshFromWarm);
            }
            work.EndQueuedPhase(engine, stream, positivityTiming);
            if (ransP1Overlay && !frozen)
            {
                const auto block = state.LocateBlock("rans");
                const auto &meanGradient = work.meanGradients->fields[block.physicalField];
                const auto &fluxGradient = work.directGradients[block.physicalField];
                const auto force = [&](EquationDofs &coefficients, const CFV::FVField &gradient)
                {
                    _data->gradient.SetLinearCoefficients(engine, stream, gradient, *_data->reconstruction,
                                                          coefficients.PhysicalField(block.physicalField), block.firstComponent, block.componentNumber);
                };
                force(reconstruction.WarmValues(), separateViscous ? meanGradient : fluxGradient);
                if (useFluxScratch)
                    force(reconstruction.MutableFinalized(), fluxGradient);
            }
        }
        void SubmitOwnedFluxInputs()
        {
            if (const auto &columns = work.immersedColumns)
            {
                const auto &samples = columns->Polynomial() ? columns->local.polynomialSamples
                                                            : reconstruction.stationMeans.value().samples;
                columns->local.MatchReady({engine, stream}, samples, bool(columns->GradientBinding()));
                incoming.Emplace(columns->Traces());
            }
            else if (_data->shiftedWallSites)
                incoming.Emplace(*_data->shiftedWallSites);
            work.SubmitDirectGradients(engine, stream, state, false);
            if (residual)
                work.SubmitWallDonors(engine, stream, state);
        }

        void SubmitFluxCore()
        {
            if (overlap && residual)
                SubmitSpatialRows(CFV::ReconstructionRegion::Core);
        }
        void SubmitSpatialRows(CFV::ReconstructionRegion region)
        {
            rhsSubmissions.push_back(work.SubmitRHS(engine, stream, state, *residual,
                                                    region, time, {}, OptionalRef<const AuxiliaryValues>(auxiliary), {}, incoming,
                                                    boundary ? boundary->InterfaceShield(_data->stencil.quadratureBoundaryValues) : nullptr));
            const auto record = rhsSubmissions.back();
            if (checks)
            {
                if (record)
                    checks->CaptureHost(IterationPhase::Flux, [record]
                                        { return record->fluxStatus; });
                else
                    work.CaptureDeviceRHSStatus(*checks, false);
            }
            if (observation)
                return;
            // Flux initializes these residual rows; the volume term accumulates
            // into them before handing execution to a different region.
            work.SubmitVolumeSource(engine, stream, state, *residual, time, region, {},
                                    work.lowOrderResidual ? OptionalRef<EquationDofs>(*work.lowOrderResidual) : OptionalRef<EquationDofs>{}, sourceDerivative, record);
            if (checks)
            {
                if (record)
                    checks->CaptureHost(IterationPhase::Source, [record]
                                        { return record->sourceStatus; });
                else
                    work.CaptureDeviceRHSStatus(*checks, true);
            }
        }

        void CompleteFlux()
        {
            work.SubmitDirectGradients(engine, stream, state, true);
            if (residual)
                SubmitSpatialRows(rest);
        }

        void CheckPublication() const
        {
            if (_data->settings.CheckHaloFreshness())
                for (index iField = 0; iField < state.PhysicalFieldNumber(); ++iField)
                    reconstruction.meanHalo[iField].RequireCurrent(state.PhysicalField(iField), reconstruction.meanEpoch);
        }
        void Publish()
        {
            auto &preparation = auxiliaryPreparation;
            work.CheckNumericalStatus(bool(residual), residual && checks);
            if (separateMeanGradient)
                plan.CheckMeanGradientBoundary(*work.meanGradients);
            if (!frozen && work.positivity)
                (void)work.positivity->LocalStatistics();
            if (!frozen)
                reconstruction.PublishFinalized();
            CheckPublication();
            if (preparation)
            {
                if (gradientAuxiliary)
                {
                    plan.FinishMeanGradientAuxValues(state, *auxiliary, *work.meanGradients, *preparation);
                    pendingGradient.Published();
                }
                else
                    preparation->Finish(*auxiliary);
            }
            if (inlineCharacteristicSubmission)
                work.PublishCharacteristics(inlineCharacteristicSubmission);
            if (characteristicSubmission)
                work.PublishCharacteristics(characteristicSubmission);
            if (gradientPositivitySubmission)
                work.PublishGradientPositivity(gradientPositivitySubmission);
            work.PublishDirectGradients(state, false, time);
            work.PublishDirectGradients(state, true, time);
            for (const auto &record : rhsSubmissions)
                work.PublishRHS(record, bool(checks));
            work.PublishQueuedPhases();
            if (residual && !observation)
                work.PublishSpatialObservation(*residual);
            work.boundaryMomentumCurrent = bool(residual);
            work.boundaryFacialFluxCurrent = bool(residual) && work.captureBoundaryFlux;
            if (_data->fluxPolicy.UsesDESDissipation() && plan.HasInterfaces())
                work.rhsTurbulence = auxiliary->cellTurbulentViscosity;
            work.rhsState.emplace(state, boundary, time);
            if (reconstruction.coefficients)
            {
                work.rhsCoefficients.emplace(reconstruction.FinalizedValues());
                if (reconstruction.distinctFinalized && _data->equation.Viscous() && FiniteVolumeDetail::UsesUnlimitedViscousReconstruction(_data->settings))
                    work.rhsUnlimitedViscousCoefficients.emplace(reconstruction.WarmValues());
            }
            if (separateMeanGradient || gradientAuxiliary)
                work.centerGradientInput.emplace(state, boundary, time);
        }
    };

    namespace
    {
        /// One independent set of field exchanges. Each tracked halo retains
        /// its version ticket until the corresponding operation is accepted.
        /// Bindings for untracked workspaces need completion ordering only.
        class SpatialHalos
        {
            using Halo = Algebra::DofHalo<>;
            std::vector<const R::TransferBinding *> _fields;
            std::vector<std::pair<size_t, Halo::Prepared>> _tickets;
            std::vector<R::TransferOperation> _posted;
            std::exception_ptr _failure;

            void RecordFailure()
            {
                MPI::AbortIfSolverFailure("spatial batch preparation failed");
                if (!_failure)
                    _failure = std::current_exception();
            }

        public:
            // A local producer can reject input while a previous layer
            // is still live. Keep its first failure, retire that layer and
            // reject the next round before any of its payloads can post.
            template <class F>
            void Local(F &&run)
            {
                if (_failure)
                    return;
                try
                {
                    std::forward<F>(run)();
                }
                catch (...)
                {
                    RecordFailure();
                }
            }
            std::exception_ptr Failure() const { return _failure; }
            void Check() const
            {
                if (_failure)
                    std::rethrow_exception(_failure);
            }
            void Add(const std::vector<R::TransferBinding> &bindings)
            {
                for (const auto &binding : bindings)
                    _fields.push_back(&binding);
            }
            void Add(const R::TransferBinding &binding) { _fields.push_back(&binding); }
            void Add(Halo::Prepared ticket)
            {
                _fields.push_back(&ticket.Binding());
                _tickets.emplace_back(_fields.size() - 1, std::move(ticket));
            }
            void Post(const R::CommunicationContext &control, R::EagerEngine &engine,
                      const R::ExecutionStream &compute, const R::ExecutionStream &communication)
            {
                R::StreamEvent producer;
                Local([&]
                      { producer = compute.Record(); });
                _posted = R::TransferBatch::SubmitAfter(control, engine, communication, std::move(producer), _fields, _failure);
            }
            /// Put this edge after every independent row submission. On a
            /// portable CUDA bridge, progress all live sends before importing
            /// any individual receive. Controller ordering is mandatory.
            void Consume(OperatorSchedule &schedule, const R::ExecutionStream &compute)
            {
                R::MPIProgress::ProgressForConsumer(compute, _posted);
                size_t next = 0;
                for (size_t i = 0; i < _posted.size(); ++i)
                {
                    // A launcher can reject the consumer edge or the host
                    // publication after the transfer was posted. Retire the
                    // other edges and report the first local failure at the
                    // next common admission, before any rank can retry.
                    try
                    {
                        if (next < _tickets.size() && _tickets[next].first == i)
                            schedule.AwaitPublished(std::move(_tickets[next++].second).Accept(std::move(_posted[i])));
                        else
                            schedule.Await(_posted[i]);
                    }
                    catch (...)
                    {
                        RecordFailure();
                    }
                }
                _posted.clear();
                _fields.clear();
                _tickets.clear();
            }
        };
    }

    void SpatialBatch::Run(Admission checks, R::EagerEngine &engine,
                           const R::ExecutionStream &compute, const R::ExecutionStream &communication,
                           const std::vector<Request> &requests, int sweepCount, int limiterOrder, bool samplingOnly, OptionalRef<SpatialBatch> batch, bool asynchronous, OptionalRef<const std::vector<index>> explicitSlots)
    {
        const TimelineScope timeline("Cauchy/FV/Evaluate");
        using Frame = FiniteVolume::SpatialFrame;
        const auto &control = checks.local;
        const auto standalone = !batch && control.ChecksCollectivePreflight() &&
                                        !requests.front().input.plan.Settings().CheckTransferBatch()
                                    ? control.WithPreflight(false)
                                    : nullptr;
        const auto &admission = standalone ? *standalone : checks.transfers;
        std::vector<std::shared_ptr<Frame>> frames;
        // Destroy the schedule first on failure. Its cleanup orders retained
        // callbacks before releasing any workspace ticket.
        OperatorSchedule schedule(engine, compute, communication, true);
        SpatialHalos halos;
        OptionalRef<Frame> projected;
        halos.Local([&]
                    {
            for (const auto &r : requests)
            {
                const auto &in = r.input;
                auto &f = *frames.emplace_back(std::shared_ptr<Frame>(new Frame{
                    in.plan, in.state, in.reconstruction, in.work, in.time, engine, compute, communication,
                    r.residual, r.auxiliary, r.dependency, r.sourceDerivative, r.publication, r.seedSweep, r.purpose}));
                f.Validate(samplingOnly);
                if (!samplingOnly && f.NeedsHostTrace())
                {
                    DNDS_check_throw_info(requests.size() == 1 && (!batch || batch->SlotCount() == 1),
                                          "projected IBM requires a single spatial slot");
                    projected.Emplace(f);
                }
            } });
        // Moving ACM prepares geometry once per new pose. Its repeated
        // donor pulls share the mean layer with native IBM and fitted FV.
        std::shared_ptr<const FiniteVolume::ReconstructionState::ImmersedSampling> trace;
        if (!samplingOnly)
        {
            // The stage controller already agreed the stage and its clock.
            // A checked standalone call has no controller. Include the pose
            // and hit decision in the existing validation vote, before any
            // cold rank enters collective wall preparation. Choose this path
            // from the plan even if its local frame failed validation.
            const auto *direct = !batch && control.ChecksCollectivePreflight() ? requests.front().input.plan._data.get() : nullptr;
            if (direct && direct->geometry.Immersed() && !direct->shiftedWallSites)
            {
                std::array<real, 5> bounds{};
                if (!halos.Failure())
                {
                    const auto &frame = *frames.front();
                    const auto &cache = frame.reconstruction.immersedSampling;
                    const real hit = cache && cache->Matches(*direct->geometry.Immersed(), frame.time);
                    bounds = {1, frame.time, -frame.time, hit, -hit};
                }
                MPI::AllreduceInPlace<MPI::Reduction::Min>(bounds, control.Communicator());
                halos.Check();
                MPI::CheckPreflight(bounds[0] != 0, "projected IBM input failed on another rank");
                MPI::CheckPreflight(bounds[1] == -bounds[2] && bounds[3] == -bounds[4],
                                    "projected IBM time or trace cache selection differs across ranks");
            }
            else
                control.LocalStage([&]
                                   { halos.Check(); });
            // A direct call can reuse a workspace prepared in a group.
            // The session lease and validation above precede the first
            // standalone bind. Coordinated sweeps use packed sums only.
            if (!batch && sweepCount > 0)
                SpatialPreparation::BindStandaloneNorm(frames.front()->work);
            if (projected)
                trace = projected->reconstruction.PrepareImmersed(projected->plan, projected->time);
        }
        halos.Local([&]
                    {
            if (trace)
                halos.Add(*trace->transfer);
            for (auto &f : frames)
            {
                if (!samplingOnly)
                {
                    f->Prepare();
                    if (const auto &columns = f->work.immersedColumns; columns && !columns->Polynomial())
                        halos.Add(f->reconstruction.stationMeans.value().pull.value());
                }
                auto &rec = f->reconstruction;
                ++rec.meanEpoch;
                for (auto &halo : rec.meanHalo)
                    halos.Add(halo.Prepare(rec.meanEpoch, engine, compute));
                if (samplingOnly)
                    halos.Add(rec.FinalizedHalo());
                else if (f->firstSweep)
                    halos.Add(rec.coefficientHalo);
            } });
        halos.Post(admission, engine, compute, communication);
        // Reuse the mean round's existing admission for all pending poses.
        // No member publishes a new cache before the whole round succeeds.
        if (projected)
            projected->reconstruction.immersedSampling = std::move(trace);
        halos.Local([&]
                    {
            if (!samplingOnly)
                for (auto &f : frames)
                    if (!f->NeedsHostTrace())
                        f->SubmitCore(schedule); });
        halos.Consume(schedule, compute);
        halos.Local([&]
                    {
            if (projected)
            {
                // The CPU fit reads its payload synchronously. This local fence
                // is after every independent post and core submission.
                compute.Record().WaitHost();
                projected->ApplyTrace();
                projected->SubmitCore(schedule);
            } });
        if (samplingOnly)
        {
            control.LocalStage([&]
                               {
                halos.Check();
                compute.Record().WaitHost();
                for (auto &f : frames)
                    f->CheckPublication(); });
            return;
        }

        // The mean halo is already ready. SST and DES use the same raw
        // gradient twice, first locally and then on the received ghost rows.
        // Declare the issued ghost generation only after its write is reserved.
        halos.Local([&]
                    {
            for (auto &f : frames)
                if (f->gradientAuxiliary)
                {
                    f->PrepareGradientProperties();
                    halos.Add(f->work.meanGradients->_data->gradientHalo);
                } });
        halos.Post(admission, engine, compute, communication);
        halos.Local([&]
                    {
            for (auto &f : frames)
                if (f->gradientAuxiliary)
                {
                    f->work.meanGradients->_data->RecordQueued(f->state, f->time, true);
                    if (f->overlap)
                        f->auxiliaryPreparation->Apply(engine, compute, CFV::ReconstructionRegion::Core);
                } });
        halos.Consume(schedule, compute);
        halos.Local([&]
                    {
            for (auto &f : frames)
            {
                f->CompleteGradients();
                if (f->work.primitiveGradientHalo)
                    halos.Add(*f->work.primitiveGradientHalo);
                if (f->NeedsRawGradient())
                    halos.Add(f->work.directGradientInputHalo);
            } });
        halos.Post(admission, engine, compute, communication);
        halos.Local([&]
                    {
            for (auto &f : frames)
                f->SubmitGradientCore(); });
        halos.Consume(schedule, compute);
        halos.Local([&]
                    {
            for (auto &f : frames)
                f->FinishGradient(); });

        // Different gate widths, correction counts and stage-local weak
        // refresh choices may coexist. Only the shared controller interprets
        // the transfer roles. Inactive passes skip local kernels and bindings.
        const int layers = batch ? batch->_limiterLayers : frames.front()->work.limitedVR && !frames.front()->observation ? LimiterLayers(frames.front()->numerics)
                                                                                                                          : -1;
        if (layers >= 0)
        {
            using Region = CFV::ReconstructionRegion;
            control.LocalStage([&]
                               {
                halos.Check();
                for (auto &f : frames)
                {
                    f->PrepareLimitedVR();
                    if (f->limiter)
                    {
                        DNDS_check_throw_info(f->limiter->Layers() <= layers, "inconsistent LVR layer schedule");
                        halos.Add(f->work.directGradientHalo);
                    }
                } });
            halos.Post(admission, engine, compute, communication);
            halos.Local([&]
                        {
                for (auto &f : frames)
                    if (const auto &pass = f->limiter)
                    {
                        auto &limiter = *f->work.limitedVR;
                        limiter.PrepareScalars(*pass);
                        if (f->overlap)
                            limiter.Sample(*pass, Region::Core);
                    } });
            halos.Consume(schedule, compute);
            halos.Local([&]
                        {
                for (auto &f : frames)
                    if (const auto &pass = f->limiter)
                    {
                        auto &limiter = *f->work.limitedVR;
                        limiter.Sample(*pass, f->rest);
                        limiter.Gather(*pass);
                        if (pass->NeedsBranches())
                            halos.Add(f->work.limiterRoutes->branches);
                    } });
            halos.Post(admission, engine, compute, communication);
            halos.Local([&]
                        {
                for (auto &f : frames)
                    if (const auto &pass = f->limiter; pass && (!pass->NeedsBranches() || f->overlap))
                        f->work.limitedVR->Seed(*pass, pass->NeedsBranches() ? Region::Core : Region::All); });
            halos.Consume(schedule, compute);
            halos.Local([&]
                        {
                for (auto &f : frames)
                    if (const auto &pass = f->limiter)
                    {
                        if (pass->NeedsBranches())
                            f->work.limitedVR->Seed(*pass, f->rest);
                        f->work.limitedVR->Merge(*pass);
                    } });
            for (int layer = 0; layer < layers; ++layer)
            {
                halos.Local([&]
                            {
                    for (auto &f : frames)
                        if (f->limiter && layer < f->limiter->Layers())
                        {
                            auto &routes = *f->work.limiterRoutes;
                            halos.Add(layer % 2 ? routes.temporary : routes.seeds);
                        } });
                halos.Post(admission, engine, compute, communication);
                halos.Local([&]
                            {
                    for (auto &f : frames)
                        if (f->limiter && layer < f->limiter->Layers() && f->overlap)
                            f->work.limitedVR->Propagate(*f->limiter, layer, Region::Core); });
                halos.Consume(schedule, compute);
                halos.Local([&]
                            {
                    for (auto &f : frames)
                        if (f->limiter && layer < f->limiter->Layers())
                            f->work.limitedVR->Propagate(*f->limiter, layer, f->rest); });
            }
            control.LocalStage([&]
                               {
                halos.Check();
                if (std::any_of(frames.begin(), frames.end(), [](const auto &f){return bool(f->limiter);}))
                    schedule.Join();
                for(const auto &f: frames)
                    if(f->limiter)
                        RequireNumericalSuccess(f->work.limitedVR->Status(*f->limiter), "limited VR preparation");
                for(auto &f: frames)
                    if(f->limiter)
                    {
                        f->work.limitedVR->inactiveInitialized = true;
                        f->reconstruction.newLimitedVRStage = false;
                        f->limiter.reset();
                    } });
        }

        // A converged domain stays available to later phases but stops
        // issuing sweeps. Nonmembers still enter checked batch agreements.
        const auto slot = [&](size_t i)
        { return size_t(explicitSlots ? explicitSlots->at(i) : batch->_domains.at(i)); };
        for (int iteration = 0; iteration < sweepCount; ++iteration)
        {
            halos.Local([&]
                        {
                for (auto &f : frames)
                    if (f->NeedsCoefficients(iteration))
                    {
                        if (f->numerics.reconstructionBoundaryFromPolynomial)
                            f->work.SubmitBoundary(engine, compute, f->state, true, f->time, {}, f->incoming, f->incomingCenters);
                        halos.Add(f->reconstruction.coefficientHalo);
                    } });
            halos.Post(admission, engine, compute, communication);
            halos.Local([&]
                        {
                for (auto &f : frames)
                    if (f->NeedsCoefficients(iteration) && f->overlap && !f->_data->reconstructionAMG)
                        f->Sweep(CFV::ReconstructionRegion::Core); });
            halos.Consume(schedule, compute);
            // The observation schedule must survive one producer failing.
            // CUDA control-only ranks also join the same admission.
            const bool observe = batch ? ((explicitSlots && !asynchronous) || batch->_measureSweeps.at(iteration))
                                       : frames.front()->Sweeping(iteration) && frames.front()->MeasuresSweep(iteration);
            std::vector<PackedSums::Contribution> parts;
            halos.Local([&]
                        {
                for (size_t i = 0; i < frames.size(); ++i)
                {
                    auto &f = *frames[i];
                    if (!f.Sweeping(iteration))
                        continue;
                    f.FinishSweep(iteration);
                    DNDS_check_throw_info(!f.measure || observe, "unexpected sweep measure");
                    if (batch && f.measure)
                        parts.push_back({slot(i), f.work.reconstructionNorm->result});
                } });
            if (observe && batch)
                PackedSums::CombineBatch(control, batch->_sweepSums.get(), batch->_rank, parts, halos.Failure());
            else if (observe)
            {
                // Standalone FV has one local slot and a prepared one-domain binding.
                control.LocalStage([&]
                                   { halos.Check(); });
                frames.front()->work.reconstructionNorm->global->Submit(engine, compute);
                schedule.Join();
            }
            halos.Local([&]
                        {
                for (size_t i = 0; i < frames.size(); ++i)
                    if (frames[i]->Sweeping(iteration))
                        frames[i]->CommitSweep(iteration, batch && frames[i]->measure ? batch->_sweepSums->Read(slot(i)) : SpanView<const real>{}); });
        }

        halos.Local([&]
                    {
            for (auto &f : frames)
                f->PrepareLimiter(); });
        for (int order = limiterOrder; order > 0; --order)
        {
            const auto usesOrder = [order](const Frame &f)
            { return f.modalLimiter && order <= f.numerics.cfv.maxOrder; };
            halos.Local([&]
                        {
                for (auto &f : frames)
                    if (usesOrder(*f))
                        halos.Add(f->reconstruction.FinalizedHalo()); });
            halos.Post(admission, engine, compute, communication);
            halos.Local([&]
                        {
                for (auto &f : frames)
                    if (usesOrder(*f) && f->overlap)
                        f->LimitModal(order, CFV::ReconstructionRegion::Core); });
            halos.Consume(schedule, compute);
            halos.Local([&]
                        {
                for (auto &f : frames)
                    if (usesOrder(*f))
                    {
                        f->LimitModal(order, f->rest);
                        f->CommitModal();
                    } });
        }

        // Center samples rode the mean halo. Polynomial stations must see
        // the post-limiter/PP modes. A mixed column reads the direct or LVR
        // gradient before any subsequent reuse of its workspace.
        const bool lateStations = batch ? batch->_lateStations : LateStations(requests.front().input.plan.Settings());
        halos.Local([&]
                    {
            for (auto &f : frames)
            {
                f->PrepareFlux();
                if (const auto &columns = f->work.immersedColumns)
                {
                    if (columns->Polynomial())
                    {
                        columns->local.PackPolynomial({engine, compute}, f->state.PhysicalField(0).Owned(),
                                                f->reconstruction.FinalizedValues().PhysicalField(0).Owned());
                        halos.Add(columns->PolynomialBinding());
                    }
                    if (const auto &binding = columns->GradientBinding())
                        halos.Add(*binding);
                }
            } });
        if (lateStations)
        {
            halos.Post(admission, engine, compute, communication);
            halos.Consume(schedule, compute);
        }
        // Physical wall owners publish their matches in the final halo
        // round. Only the dependent Cartesian faces need the second edge.
        halos.Local([&]
                    {
            for (auto &f : frames)
            {
                f->SubmitOwnedFluxInputs();
                if (const auto &columns = f->work.immersedColumns)
                {
                    if (const auto &binding = columns->FluxBinding())
                        halos.Add(*binding);
                    else
                        columns->local.ProjectReady({engine, compute});
                }
                if (f->residual)
                    if (const auto binding = f->work.WallBinding())
                        halos.Add(*binding);
                if (!f->work.nativeDirectGradient)
                    halos.Add(f->reconstruction.FinalizedHalo());
                else if (!f->gradientAuxiliary || f->numerics.P1Limiter() != "none" || f->_data->settings.PreparedP1Positivity())
                    halos.Add(f->work.directGradientHalo);
                if (f->separateViscous)
                    halos.Add(f->reconstruction.coefficientHalo);
                if (!f->gradientAuxiliary || !f->work.nativeDirectGradient)
                    halos.Add(f->work.directViscousGradientHalo);
            } });
        halos.Post(admission, engine, compute, communication);
        halos.Local([&]
                    {
            for (auto &f : frames)
                if (!f->work.immersedColumns || !f->work.immersedColumns->FluxBinding())
                    f->SubmitFluxCore(); });
        halos.Consume(schedule, compute);
        control.LocalStage([&]
                           {
            halos.Check();
            for (auto &f : frames)
            {
                if (const auto &columns = f->work.immersedColumns; columns && columns->FluxBinding())
                {
                    columns->local.ProjectReady({engine, compute});
                    f->SubmitFluxCore();
                }
                f->CompleteFlux();
            }
            for (const auto &request : requests)
                if (request.submitResidualConsumer)
                    request.submitResidualConsumer();

            bool synchronous = false;
            for (auto &f : frames)
                if (f->publication)
                    f->publication->Set(schedule.RecordCompute(), [held = f]
                                        { held->Publish(); });
                else
                    synchronous = true;
            if (synchronous || (requests.empty() && !asynchronous))
            {
                // A synchronous public evaluation retires the full batch,
                // including queued launcher diagnostics, exactly once.
                schedule.Join();
                for (auto &f : frames)
                    if (!f->publication)
                        f->Publish();
            } });
    }

    void SpatialBatch::Seed(const std::vector<std::pair<index, SpatialInput>> &inputs)
    {
        std::vector<Request> requests;
        std::vector<index> slots;
        for (const auto &[id, input] : inputs)
        {
            DNDS_check_throw_info(std::binary_search(_domains.begin(), _domains.end(), id) &&
                                      (slots.empty() || slots.back() < id),
                                  "invalid local seed slot");
            slots.push_back(id);
            requests.push_back({input});
            requests.back().seedSweep = true;
        }
        Run({*_control, *_transfers}, _rank.Engine(), _rank.Compute(), _rank.Communication(), requests, 1, _orders, false, std::ref(*this), false, std::cref(slots));
    }

    void SpatialBatch::EvaluateMeans(const std::vector<MeanResidual> &inputs)
    {
        std::vector<Request> requests;
        for (const auto &r : inputs)
            requests.push_back({{r.plan, r.state, *r.workspace.reconstruction, *r.workspace.work, r.time}, std::ref(r.residual)});
        Run({*_control, *_transfers}, _rank.Engine(), _rank.Compute(), _rank.Communication(), requests, 0, 0, false, std::ref(*this));
    }

    void SpatialBatch::PrepareSpectral(std::vector<SpectralInput> &inputs)
    {
        RunSpectral(*_transfers, _rank.Engine(), _rank.Compute(), _rank.Communication(), inputs);
    }

    void SpatialBatch::PrepareCorrections(const R::CommunicationContext &control, R::EagerEngine &engine,
                                          const R::ExecutionStream &compute, const R::ExecutionStream &communication,
                                          const std::vector<CorrectionInput> &rows)
    {
        std::vector<SpectralInput> requests;
        std::vector<R::SessionAccess::Lease> sessions;
        control.LocalStage([&]
                           {
            for(const auto &r:rows)
            {
                if(!r.stale) continue;
                auto &[plan,state,rec,work,time]=r.input;
                sessions.push_back(rec.session.Acquire());
                sessions.push_back(work.session.Acquire());
                rec.binding.Check(state);
                plan.ValidateWorkspace(state,work);
                DNDS_check_throw_info(engine.Owns(compute) && engine.Owns(communication) &&
                            compute.Context().device==plan.Device() && communication.Context().device==plan.Device(),
                            "equation correction stream or placement differs");
                const auto &equation=plan.Equation();
                const bool gradient=plan._data->fluxPolicy.UsesDESDissipation() ||
                       (equation.HasRANS() && equation.RANS().ComponentNumber()==2);
                if(gradient) plan.EnsureMeanGradientWorkspace(state,work);
                AuxiliaryInputs inputs;
                inputs.deferBoundary=bool(r.dependency);
                if(r.dependency)
                {
                    DNDS_check_throw_info(r.dependency->incoming,"correction refresh has no incoming packet");
                    plan.ValidateBoundaryLayout(*r.dependency->incoming);
                    if(gradient) inputs.boundary.Emplace(*r.dependency->incoming);
                }
                else if(work.incoming)
                    inputs.boundary.Emplace(*work.incoming);
                requests.push_back({plan, state.NumericAlias(), r.values, {},
                    gradient ? OptionalRef<MeanGradients>(*work.meanGradients) : nullptr, work.workers, inputs, time, std::ref(rec),
                    r.dependency ? OptionalRef<const QueuedEvaluationDependency>(*r.dependency) : nullptr});
            } });
        RunSpectral(control, engine, compute, communication, requests);
        sessions.clear();
        control.LocalStage([&]
                           {
            size_t indexOfRequest=0;
            for(const auto &r:rows)
            {
                auto &[plan,state,rec,work,time]=r.input;
                if(r.stale)
                {
                    if(requests.at(indexOfRequest++).gradients)
                        work.centerGradientInput.emplace(state,work.incoming,time);
                    if(plan.Settings().CheckHaloFreshness())
                        for(index field=0;field<state.PhysicalFieldNumber();++field)
                            rec.meanHalo[field].RequireCurrent(state.PhysicalField(field),rec.meanEpoch);
                    work.PublishQueuedPhases();
                }
                plan.EnsureCenterSourceGradient(state,rec,work,engine,compute,communication,time);
                if(r.stale && r.publish) r.publish();
            } });
    }

    void SpatialBatch::RunSpectral(const R::CommunicationContext &control, R::EagerEngine &engine,
                                   const R::ExecutionStream &compute, const R::ExecutionStream &communication,
                                   std::vector<SpectralInput> &inputs)
    {
        using Region = CFV::ReconstructionRegion;
        using Preparation = FiniteVolume::AuxiliaryPreparation;
        // The schedule drains before the pending records unwind. A later
        // retry must never inherit another rank's abandoned gradient intent.
        std::vector<MeanGradients::Data::Pending> pendingGradients;
        std::vector<std::optional<Preparation>> preparations;
        OperatorSchedule schedule(engine, compute, communication, true);
        SpatialHalos halos;
        halos.Local([&]
                    {
            preparations.resize(inputs.size());
            pendingGradients.resize(inputs.size());
            for (auto &r : inputs)
            {
                if (auto rec = r.reconstruction)
                {
                    ++rec->meanEpoch;
                    for (auto &halo : rec->meanHalo)
                        halos.Add(halo.Prepare(rec->meanEpoch, engine, compute));
                }
                else
                    halos.Add(r.gradients ? r.gradients->_data->meanHalo : *r.means);
            } });
        halos.Post(control, engine, compute, communication);
        halos.Local([&]
                    {
            for (size_t i = 0; i < inputs.size(); ++i)
            {
                auto &r = inputs[i];
                if (r.gradients)
                    continue;
                preparations[i].emplace(r.plan.BeginAuxValues(r.state, r.values, r.time, r.workers, r.inputs));
                if (r.plan.Settings().execution.overlap)
                {
                    if (r.dependency)
                        preparations[i]->ApplyInterfaceIndependent(engine, compute);
                    else
                        preparations[i]->Apply(engine, compute, Region::Core);
                }
            }
            for (size_t i = 0; i < inputs.size(); ++i)
            {
                auto &r = inputs[i];
                const bool overlap = r.plan.Settings().execution.overlap;
                if (const auto dependency = r.dependency)
                {
                    schedule.PublishAfter(dependency->completion, [plan = r.plan, publish = dependency->publish, boundary = dependency->incoming, time = r.time]
                                          {
                        publish();
                        plan.ValidateBoundaryPublication(*boundary,time); });
                    if (preparations[i])
                    {
                        preparations[i]->BindBoundary(*dependency->incoming);
                        if (overlap)
                            preparations[i]->Apply(engine, compute, Region::Core);
                    }
                }
                if (r.gradients)
                {
                    auto centers = r.plan.CheckGradientInputs(r.state, *r.gradients, r.time, r.inputs, !r.reconstruction);
                    r.plan.SubmitMeanGradientBoundary(engine, compute, r.state, *r.gradients, r.time, r.workers, centers);
                    if (overlap)
                        r.plan.SubmitMeanGradientRows(engine, compute, r.state, *r.gradients, Region::Core);
                }
            } });
        halos.Consume(schedule, compute);
        halos.Local([&]
                    {
            for (size_t i = 0; i < inputs.size(); ++i)
            {
                auto &r = inputs[i];
                if (!r.gradients)
                    continue;
                const auto rest = r.plan.Settings().execution.overlap ? Region::HaloDependent : Region::All;
                r.plan.SubmitMeanGradientRows(engine, compute, r.state, *r.gradients, rest);
                pendingGradients[i].Begin(r.gradients->_data);
                preparations[i].emplace(r.plan.PrepareGradientProperties(r.state, r.values, *r.gradients, r.time, r.workers, r.inputs));
                halos.Add(r.gradients->_data->gradientHalo);
            } });
        halos.Post(control, engine, compute, communication);
        halos.Local([&]
                    {
            for (size_t i = 0; i < inputs.size(); ++i)
            {
                auto &r = inputs[i];
                if (!r.gradients)
                    continue;
                r.gradients->_data->RecordQueued(r.state, r.time, true);
                if (r.plan.Settings().execution.overlap)
                    preparations[i]->Apply(engine, compute, Region::Core);
            } });
        halos.Consume(schedule, compute);
        control.LocalStage([&]
                           {
            halos.Check();
            for (size_t i = 0; i < inputs.size(); ++i)
                preparations[i]->Apply(engine, compute, inputs[i].plan.Settings().execution.overlap ? Region::HaloDependent : Region::All);
            schedule.Join();
            for (size_t i = 0; i < inputs.size(); ++i)
            {
                auto &r = inputs[i];
                if (r.gradients)
                {
                    r.plan.FinishMeanGradientAuxValues(r.state, r.values, *r.gradients, *preparations[i]);
                    pendingGradients[i].Published();
                }
                else
                    preparations[i]->Finish(r.values);
            } });
    }

    std::vector<SpatialBatch::Request> SpatialBatch::DonorRequests(const std::vector<SpatialInput> &inputs) const
    {
        std::vector<Request> requests;
        requests.reserve(inputs.size());
        for (const auto &input : inputs)
            requests.push_back({input});
        DNDS_check_throw_info(inputs.size() == _domains.size(), "incomplete donor batch");
        return requests;
    }

    void SpatialBatch::PrepareDonors(const std::vector<SpatialInput> &inputs, bool reconstruct)
    {
        Run({*_control, *_transfers}, _rank.Engine(), _rank.Compute(), _rank.Communication(),
            DonorRequests(inputs), _sweeps, _orders, !reconstruct, std::ref(*this));
    }

    void SpatialBatch::ExchangeRestoredFields(const R::CommunicationContext &checked,
                                              const std::vector<std::vector<R::TransferBinding>> &bindings)
    {
        OperatorSchedule schedule(_rank.Engine(), _rank.Compute(), _rank.Communication(), true);
        SpatialHalos halos;
        checked.LocalStage([&]
                           {
            DNDS_check_throw_info(checked.ChecksCollectivePreflight() && bindings.size() == _slotCount,
                                  "checkpoint field exchange requires checked admission and all domain slots");
            for (const auto &slot : bindings)
                halos.Add(slot); });
        halos.Post(checked, _rank.Engine(), _rank.Compute(), _rank.Communication());
        halos.Consume(schedule, _rank.Compute());
        checked.LocalStage([&]
                           {
            halos.Check();
            schedule.RecordCompute().WaitHost(); });
    }

    void SpatialBatch::PrepareRestoredDonors(const R::CommunicationContext &checked, const std::vector<SpatialInput> &inputs)
    {
        std::vector<Request> requests;
        checked.LocalStage([&]
                           {
            DNDS_check_throw_info(checked.ChecksCollectivePreflight(), "checkpoint traces require checked admission");
            requests = DonorRequests(inputs); });
        Run({checked}, _rank.Engine(), _rank.Compute(), _rank.Communication(), requests, _sweeps, _orders, false, std::ref(*this));
    }

    void SpatialBatch::EvaluateExplicit(const std::vector<ExplicitResidual> &inputs)
    {
        DNDS_check_throw_info(inputs.size() == _domains.size(), "incomplete explicit RHS batch");
        std::vector<std::optional<QueuedEvaluationDependency>> dependencies;
        std::vector<Request> requests;
        dependencies.reserve(inputs.size());
        requests.reserve(inputs.size());
        for (const auto &r : inputs)
        {
            auto &dependency = dependencies.emplace_back(r.context.AcquireEvaluationDependency());
            requests.push_back({r.input, std::ref(r.residual), {}, dependency ? OptionalRef<const QueuedEvaluationDependency>(*dependency) : OptionalRef<const QueuedEvaluationDependency>{}});
        }
        Run({*_control, *_transfers}, _rank.Engine(), _rank.Compute(), _rank.Communication(), requests, _sweeps, _orders, false, std::ref(*this));
    }

    void SpatialBatch::EvaluateResiduals(const std::vector<SpatialResidual> &inputs)
    {
        DNDS_check_throw_info(inputs.size() == _domains.size(), "incomplete residual batch");
        EvaluateLevel(inputs, _domains, 0);
    }
    void SpatialBatch::EvaluateLevel(const std::vector<SpatialResidual> &inputs, const std::vector<index> &slots, index level)
    {
        DNDS_check_throw_info(inputs.size() == slots.size(), "missing level slots");
        std::vector<std::optional<QueuedEvaluationDependency>> dependencies;
        std::vector<Request> requests;
        requests.reserve(inputs.size());
        dependencies.reserve(inputs.size());
        for (const auto &r : inputs)
        {
            auto &dependency = dependencies.emplace_back(r.context.AcquireEvaluationDependency());
            requests.push_back({r.input, std::ref(r.residual), std::ref(r.auxiliary), dependency ? OptionalRef<const QueuedEvaluationDependency>(*dependency) : OptionalRef<const QueuedEvaluationDependency>{}, r.sourceDerivative, {}, std::ref(r.publication)});
        }
        Run({*_control, *_transfers}, _rank.Engine(), _rank.Compute(), _rank.Communication(), requests, level ? 0 : _sweeps, level ? 0 : _orders, false, std::ref(*this), true, std::cref(slots));
    }

    void FiniteVolume::EvaluateImpl(EquationDofs &state,
                                    OptionalRef<EquationDofs> residual,
                                    ReconstructionState &reconstruction, Workspace &work, Runtime::EagerEngine &engine,
                                    const Runtime::ExecutionStream &stream,
                                    const Runtime::ExecutionStream &communication, real time,
                                    OptionalRef<AuxiliaryValues> auxiliary,
                                    OptionalRef<const QueuedEvaluationDependency> dependency, OptionalRef<R::Array<real>> sourceDerivative,
                                    const std::function<void()> &submitResidualConsumer, OptionalRef<SpatialPublication> publication,
                                    bool seedSweep, SpatialPurpose purpose) const
    {

        const auto &numerics = _data->settings.numerics;
        const bool modal = !work.meanOnly && numerics.reconstruction == "variational";
        const int sweeps = !modal || purpose != SpatialPurpose::Solver ? 0 : seedSweep ? 1
                                                                                       : numerics.reconstructionIterations;
        const int orders = modal && numerics.limiter == "WBAP" ? numerics.cfv.maxOrder : 0;
        SpatialBatch::Run({*Metrics().Communication()}, engine, stream, communication,
                          {{{*this, state, reconstruction, work, time}, residual, auxiliary, dependency, sourceDerivative, submitResidualConsumer, publication, seedSweep, purpose}}, sweeps, orders, false);
    }
}
