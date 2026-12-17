#include "Cauchy/Implicit/NonlinearSolver.hpp"
#include "Cauchy/Core/NumericalFailure.hpp"

#include "Cauchy/Core/DomainExecutionContext.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "Cauchy/Implicit/NonlinearIteration.hpp"
#include "Cauchy/Implicit/NonlinearOperators.hpp"
#include "Cauchy/Implicit/NonlinearNormSum.hpp"
#include "Cauchy/Implicit/IterationChecks.hpp"
#include "Cauchy/Discretization/SpatialPublication.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"
#include "Cauchy/State/EquationDofCommunication.hpp"
#include "Cauchy/Physics/PointProperties.hpp"
#include "Cauchy/Physics/ThermalAdmissibility.hpp"
#include "Cauchy/State/RANSState.hpp"
#include "Cauchy/Implicit/PositivityReduction.hpp"
#include "Cauchy/Core/LocalStage.hpp"
#include "Cauchy/Implicit/LinearScaling.hpp"
#include "Cauchy/Implicit/NonlinearSolve.hpp"
#include "Cauchy/Implicit/RankLinearSystem.hpp"
#include <exception>
#include <fmt/format.h>

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    namespace
    {
        void RequireStageVolume(real volume, int stage)
        {
            if (std::isfinite(volume) && volume > 0)
                return;
            const auto message = fmt::format("Cauchy residual observation at stage {} has invalid global volume {}", stage, volume);
            MPI::AbortIfSolverFailure(message);
            DNDS_check_throw_info(false, message);
        }

        real StageResidualNorm(real sum, int normOrder, index component, int stage, const EquationSchema &schema)
        {
            const real norm = normOrder == 1 ? sum : std::sqrt(sum);
            if (std::isfinite(norm))
                return norm;
            const auto name = schema.LogicalComponents().at(size_t(component)).QualifiedName();
            const auto message = fmt::format(
                "Cauchy residual observation at stage {} has nonfinite L{} norm for {} (component {}, norm {}, global accumulator {})",
                stage, normOrder, name, component, norm, sum);
            // Report at the failure site before a stream owner can abort
            // during unwinding. A local caller without a solver scope can throw.
            MPI::AbortIfSolverFailure(message);
            DNDS_check_throw_info(false, message);
            return norm;
        }
    }

    struct NonlinearSolver::Data
    {
        // Declared first so it is destroyed last, after every stream, solver,
        // workspace and retained operation handle in this bound problem.
        std::optional<DomainExecutionContext> executionOwner;
        R::SessionAccess session;
        FiniteVolume discrete;
        std::shared_ptr<FiniteVolume::ReconstructionState> reconstruction;
        std::shared_ptr<FiniteVolume::Workspace> workspace;
        R::ExecutionStream stream;
        ImplicitSettings settings;
        MPIInfo mpi;
        EquationDofOperations::Binding binding;
        EquationDofs spatial, defect, candidate;
        R::Array<real> inversePseudoTime;
        std::optional<R::Array<real>> sourceDerivative;
        AuxiliaryValues auxiliary;
        std::optional<EquationDofOperations::Binding> auxiliaryState;
        std::vector<uint64_t> auxiliaryGhostVersions;
        real auxiliaryTime = 0;
        std::optional<Physics::Chemistry::ChemicalWorkerPool> workers;
        AdmissibilityPolicy admissibility;
        NonlinearOperators operators;
        std::shared_ptr<LinearProblemContext> problem;
        std::unique_ptr<DofLinearSolver> linear;
        bool resolvedCellOmega;
        bool positivity;
        std::shared_ptr<IterationChecks> checks;
        std::shared_ptr<const real> pressureGauge;
        AlphaReduction rhsFPPReduction = AlphaReduction::Cell;
        std::optional<R::Array<real>> cellRHSAlpha;
        real reconstructionTolerance;
        index flowFirst = -1, speciesFirst = -1, ransFirst = -1;
        std::shared_ptr<NonlinearSolveState> nonlinearState = std::make_shared<NonlinearSolveState>();
        std::unique_ptr<NonlinearSolveSetup> setup;

        /// Lifetime retained by every callback in one externally phased solve.
        /// It pins the session exclusion ticket and immutable call arguments;
        /// array/mesh scopes are still acquired only inside the named operator.
        struct ActiveSolve
        {
            std::shared_ptr<Data> owner;
            R::SessionAccess::Lease session;
            EquationDofs state;
            const EquationDofs source;
            real mass = 0, rhsScale = 1, time = 0;
            std::function<std::vector<real>()> observeNorms;
            real continuityRMS = 0;
            int stage = 0;
            Algebra::ComponentSelection selection;
            R::MetadataBuffer<uint8_t> activeComponents;
            OptionalRef<const EquationDofs> cachedRate;
            std::shared_ptr<NonlinearProfile> profile;
            std::unique_ptr<NonlinearDetail::PhaseTimer> total;

            SpatialPublication spatialPublication; // Retires before its borrowed solve state.

            ActiveSolve(std::shared_ptr<Data> data,
                        R::SessionAccess::Lease access, EquationDofs &stateIn,
                        const EquationDofs &sourceIn, real massIn,
                        real rhsScaleIn, real timeIn, int stageIn,
                        Algebra::ComponentSelection selectionIn,
                        R::MetadataBuffer<uint8_t> active,
                        OptionalRef<const EquationDofs> cached,
                        std::shared_ptr<NonlinearProfile> profileIn,
                        std::unique_ptr<NonlinearDetail::PhaseTimer> totalIn)
                : owner(std::move(data)), session(std::move(access)),
                  state(stateIn.NumericAlias()), source(sourceIn.NumericAlias()), mass(massIn),
                  rhsScale(rhsScaleIn), time(timeIn), stage(stageIn),
                  selection(std::move(selectionIn)),
                  activeComponents(std::move(active)), cachedRate(cached),
                  profile(std::move(profileIn)),
                  total(std::move(totalIn))
            {
            }
        };

        Data(const FiniteVolume &fv, EquationDofs &state,
             std::shared_ptr<FiniteVolume::ReconstructionState> reconstructionState,
             std::shared_ptr<FiniteVolume::Workspace> work,
             R::EagerEngine &executor, R::ExecutionStream lane, const DomainSettings &controls, ImplicitSettings implicit,
             std::optional<Physics::Chemistry::ChemicalWorkerPool> pool)
            : discrete(fv), reconstruction(std::move(reconstructionState)), workspace(std::move(work)), stream(std::move(lane)), settings(std::move(implicit)),
              mpi(fv.Metrics().Communicator()), binding(state), spatial(EquationDofOperations::NewVector(state)),
              defect(EquationDofOperations::NewVector(state)), candidate(EquationDofOperations::NewVector(state)),
              inversePseudoTime(R::RowLayout::Dense(fv.Metrics().NumCell(), 1), state.Device()), sourceDerivative(fv.BuildSourceDerivative(state)), workers(std::move(pool)),
              admissibility(fv.PrepareAdmissibility(workers)),
              operators(fv.Metrics(), admissibility, stream.Context(), fv.Reductions(), controls.numerics.positivity && state.Schema().AccumulationKind() == PhysicalAccumulationKind::Identity,
                        fv.WallFunctionConstraintMasks()),
              problem(controls.rankLocalLinear ? nullptr : fv.BuildLinearProblem(state, settings.diagonal == "block" ? DiagonalStorage::Block : DiagonalStorage::Entries, (settings.jacobianAction == "directEvaluated" || settings.jacobianAction == "semiMatrixFree") ? OffDiagonalStorage::DirectEvaluated : OffDiagonalStorage::Assembled, NonlinearDetail::ResolveMatrixStorage(settings.linear))),
              resolvedCellOmega(controls.numerics.resolvedCellOmega),
              positivity(controls.numerics.positivity && state.Schema().AccumulationKind() == PhysicalAccumulationKind::Identity), reconstructionTolerance(settings.requireConvergedReconstruction && controls.numerics.reconstruction == "variational" ? controls.numerics.reconstructionTolerance : 0)
        {
            spatial.Fields().SetName("Cauchy/nonlinear/spatial", DNDS_ALLOCATION_SITE());
            defect.Fields().SetName("Cauchy/nonlinear/defect", DNDS_ALLOCATION_SITE());
            candidate.Fields().SetName("Cauchy/nonlinear/candidate", DNDS_ALLOCATION_SITE());
            setup = std::make_unique<NonlinearSolveSetup>(
                settings, state.Schema(), mpi.rank, "singleStageImplicit",
                UpdatePolicyRequirements{
                    1, NonlinearDetail::ResidualObservation::BeforeUpdate,
                    false});
            AuxiliaryRequest request;
            // This solve always needs face spectra. Prepare each mean's
            // p/a/diffusion bound once, then consume it across incident faces;
            // the buffer is an explicit auxiliary output, not hidden state.
            request.meanThermodynamics = true;
            request.faceSpectralRadius = request.cellSpectralSum = true;
            auxiliary = fv.BuildAuxiliaryValues(fv.CompleteRHSAuxiliaryRequest(request));
            DNDS_check_throw_info(executor.Owns(stream), "nonlinear solver stream belongs to another runtime");
            rhsFPPReduction = settings.positivity.rhsFPPReduction == "cell" ? AlphaReduction::Cell : settings.positivity.rhsFPPReduction == "minimumLimited" ? AlphaReduction::MinimumLimited
                                                                                                                                                             : AlphaReduction::MinimumAll;
            if (positivity && settings.positivity.rhsFPPMode != "none" && rhsFPPReduction != AlphaReduction::Cell)
                cellRHSAlpha.emplace(R::RowLayout::Dense(fv.Metrics().NumCell(), 1), state.Device());
            inversePseudoTime.SetName("nonlinear/inversePseudoTime", DNDS_ALLOCATION_SITE());
            if (cellRHSAlpha)
                cellRHSAlpha->SetName("nonlinear/cellRHSAlpha", DNDS_ALLOCATION_SITE());
            index first = 0;
            for (const auto &block : state.Schema().blocks)
            {
                if (block.name == "flow")
                    flowFirst = first;
                if (block.name == "species")
                    speciesFirst = first;
                if (block.name == "rans")
                    ransFirst = first;
                first += index(block.components.size());
            }
        }
        template <class F>
        void Stage(F &&run) const
        {
            RunLocalStage(mpi, settings.collectiveChecks,
                          std::forward<F>(run), "equation nonlinear local phase failed");
        }
        std::map<std::pair<int, index>, std::shared_ptr<NonlinearNormSum>> normSlots;
        std::shared_ptr<NonlinearNormSum> NormSlot(int slot, index count)
        {
            auto &record = normSlots[{slot, count}];
            if (!record)
                record = std::make_shared<NonlinearNormSum>(count, discrete.Reductions(), mpi.size, stream, executionOwner ? executionOwner->CommunicationStream() : stream);
            DNDS_check_throw_info(record.unique(), "previous nonlinear norm observation still owns this slot");
            return record;
        }
        void PrepareLinear(EquationDofs &state, bool overlap)
        {
            LinearExecution execution{overlap, settings.collectiveChecks};
            execution.reductions = discrete.Reductions();
            execution.streams = LinearExecution::Streams{stream, executionOwner ? executionOwner->CommunicationStream() : stream};
            linear = std::make_unique<DofLinearSolver>(problem, state, [&](auto &field)
                                                       { return discrete.BindHalo(field); }, NonlinearDetail::ResolveLinear(settings), execution);
        }
        OptionalRef<IterationChecks> QueuedChecks() const
        {
            return checks ? OptionalRef<IterationChecks>(*checks) : OptionalRef<IterationChecks>{};
        }
        OptionalRef<R::Array<real>> CorrectionDerivative()
        {
            return sourceDerivative ? OptionalRef<R::Array<real>>(*sourceDerivative) : OptionalRef<R::Array<real>>{};
        }
        FiniteVolume::JacobianContext JacobianInput(OptionalRef<const R::Array<real>> derivative) const
        {
            FiniteVolume::JacobianContext input{*reconstruction, *workspace, stream};
            input.sourceDerivative = derivative;
            input.checks = QueuedChecks();
            return input;
        }
        // Owned means have already been prepared by the state-update stage.
        // Evaluation may refresh halos but must leave these means unchanged.
        void EvaluateSpatial(EquationDofs &state, real time,
                             R::EagerEngine &fallbackEngine, OptionalRef<R::Array<real>> derivative,
                             SpatialPublication &publication, std::function<void()> submitResidualConsumer = {})
        {
            if (executionOwner)
            {
                auto evaluation = FiniteVolumeEvaluation::Spatial(spatial, time, std::ref(auxiliary), derivative);
                evaluation.submitResidualConsumer = std::move(submitResidualConsumer);
                discrete.ExecuteImpl(state, *reconstruction, *workspace, *executionOwner, std::move(evaluation), std::ref(publication));
            }
            else
            {
                discrete.EvaluateImpl(state, std::ref(spatial), *reconstruction, *workspace, fallbackEngine, stream, stream, time,
                                      std::ref(auxiliary), {}, derivative, submitResidualConsumer, std::ref(publication));
            }
        }
        void PublishAuxiliary(const EquationDofs &state, real time)
        {
            auxiliaryState.emplace(state.NumericAlias());
            auxiliaryGhostVersions.clear();
            for (index iField = 0; iField < state.PhysicalFieldNumber(); ++iField)
                auxiliaryGhostVersions.push_back(state.PhysicalField(iField).Ghost().Version());
            auxiliaryTime = time;
        }
        bool AuxiliaryCurrent(const EquationDofs &state, real time) const
        {
            if (!auxiliaryState || auxiliaryTime != time ||
                !discrete.AuxiliaryBoundaryCurrent(auxiliary, *workspace))
                return false;
            for (index iField = 0; iField < state.PhysicalFieldNumber(); ++iField)
                if (auxiliaryState->versions[iField] != state.PhysicalField(iField).Owned().Version() ||
                    auxiliaryGhostVersions[iField] != state.PhysicalField(iField).Ghost().Version())
                    return false;
            return true;
        }
        void ValidateMeans(const EquationDofs &state) const
        {
            auto engine = stream.LockEngine();
            operators.ValidateMeans(engine, stream, state);
        }
        AlphaStatistics PreparePseudoTime(const EquationDofs &state, real cfl)
        {
            auto engine = stream.LockEngine();
            AlphaStatistics statistics;
            Stage([&]
                  { statistics = operators.PreparePseudoTime(engine, stream, state, defect,
                                                             auxiliary.cellSpectralSum->Owned(), inversePseudoTime,
                                                             cellRHSAlpha ? OptionalRef<R::Array<real>>(*cellRHSAlpha) : OptionalRef<R::Array<real>>{},
                                                             {cfl, settings.positivity.rhsFPPScale, settings.positivity.rhsFPPRelax,
                                                              settings.positivity.compressionPower, positivity && settings.positivity.rhsFPPMode != "none",
                                                              settings.positivity.rhsFPPMode == "rhs"},
                                                             positivity ? OptionalRef<IterationChecks>{} : QueuedChecks()); });
            if (positivity && settings.positivity.rhsFPPMode != "none")
            {
                DNDS_check_throw_info(statistics.limited >= 0 && std::isfinite(statistics.minimum) &&
                                          statistics.minimum >= 0 && statistics.minimum <= 1 &&
                                          (statistics.limited ? statistics.minimum < 1 : statistics.minimum == 1),
                                      "invalid global RHS positivity statistics");
                if (cellRHSAlpha && statistics.minimum < 1)
                    Stage([&]
                          {
                        operators.SubmitAgreedRHSAlpha(engine, stream, *cellRHSAlpha, inversePseudoTime, defect,
                            statistics.minimum, rhsFPPReduction, settings.positivity.rhsFPPMode == "rhs");
                        // The following CPU Jacobian preparation is still a
                        // synchronous operator. Publish this agreed-alpha
                        // prefix for every backend before entering it.
                        engine.Synchronize(); });
            }
            if (checks && state.Device() == R::Device::Host())
                stream.Record().WaitHost();
            return statistics;
        }
        std::vector<real> LinearScales(const EquationDofs &state)
        {
            if (settings.linear.method != "gmres" || settings.linear.componentScaling == "none")
                return {};
            auto engine = stream.LockEngine();
            return NonlinearDetail::NormalizeMeanStateScales(operators.MeasureMeanState(engine, stream, state, NormSlot(5, state.ComponentNumber() + 1)),
                                                             state.ComponentNumber(), flowFirst);
        }

        static std::shared_ptr<Data> Create(
            const FiniteVolume &discrete, EquationDofs &state,
            std::shared_ptr<FiniteVolume::ReconstructionState> reconstruction,
            std::shared_ptr<FiniteVolume::Workspace> workspace, Runtime::EagerEngine &engine, Runtime::ExecutionStream stream,
            const DomainSettings &settings, const Algebra::ComponentSelection &residualSelection,
            std::optional<Physics::Chemistry::ChemicalWorkerPool> workers,
            std::shared_ptr<const real> pressureGauge)
        {
            const MPIInfo mpi(discrete.Metrics().Communicator());
            ImplicitSettings implicit = settings.implicit;
            std::string serialized;
            MPI::LocalStage(mpi, [&]
                            {
                implicit.residualComponents.clear();
                index ordinal = 0;
                for (const auto &block : state.Schema().blocks)
                    for (const auto &component : block.components)
                    {
                        if (!residualSelection.All() && residualSelection.Includes(ordinal))
                            implicit.residualComponents.push_back(block.name + "." + component.name);
                        ++ordinal;
                    }
                DNDS_check_throw_info(residualSelection.All() || residualSelection.Indices().back() < state.ComponentNumber(), "equation residual selection exceeds its dimension");
                implicit.ValidateComponents(state.ComponentNumber());
                settings.numerics.ValidatePositivity();
                DNDS_check_throw_info(reconstruction && workspace && (!implicit.roeDissipation || discrete.HasRoeJacobianKernel(*workspace)),
                                      "equation nonlinear Roe profile is not connected yet");
                DNDS_check_throw_info(!implicit.requireConvergedReconstruction || settings.numerics.reconstruction != "variational" || settings.numerics.reconstructionTolerance > 0,
                                      "strict implicit VR acceptance requires a positive reconstructionTolerance");
                DNDS_check_throw_info(reconstruction && workspace && stream.Context().device == state.Device() && discrete.Device() == state.Device(),
                                      "equation implicit stage needs matching reconstruction, workspace and stream placement");
                stream.Record().WaitHost();
                state.RequireSchema(discrete.Equation().Schema());
                discrete.ValidateWorkspace(state, *workspace);
                DNDS_check_throw_info(state.Space().Same(discrete.Metrics().Space()) && discrete.Equation().HasMixture() == bool(workers), "equation nonlinear space/worker backend differs");
                serialized = Json{{"implicit", implicit}, {"numerics", settings.numerics}, {"execution", settings.execution}}.dump();
                DNDS_check_throw_info(serialized.size() <= size_t(INT_MAX), "equation implicit controls exceed MPI string range"); });
            AgreeEquationBinding(state, mpi.comm);
            NonlinearDetail::AgreeControls(mpi, serialized);
            std::shared_ptr<Data> data;
            MPI::LocalStage(mpi, [&]
                            { data = std::make_shared<Data>(discrete, state, std::move(reconstruction), std::move(workspace), engine, std::move(stream), settings, std::move(implicit), std::move(workers)); });
            MPI::LocalStage(mpi, [&]
                            { data->ValidateMeans(state); });
            if (discrete.Equation().IsACM() && !settings.connectedPressure && !discrete.HasPressureBoundary() && !discrete.HasInterfaces())
            {
                if (!pressureGauge)
                {
                    const auto requested = settings.equation.acmPressureMean;
                    pressureGauge = std::make_shared<real>(requested ? *requested : data->operators.PressureMean(engine, data->stream, state));
                    if (requested)
                        data->operators.ProjectPressureMean(engine, data->stream, state, *requested);
                }
                data->pressureGauge = std::move(pressureGauge);
            }
            return data;
        }
    };

    NonlinearSolver::NonlinearSolver(const FiniteVolume &discrete, EquationDofs &state,
                                     std::shared_ptr<FiniteVolume::ReconstructionState> reconstruction,
                                     std::shared_ptr<FiniteVolume::Workspace> workspace, Runtime::EagerEngine &engine, Runtime::ExecutionStream stream,
                                     const DomainSettings &settings, const Algebra::ComponentSelection &residualSelection,
                                     std::optional<Physics::Chemistry::ChemicalWorkerPool> workers,
                                     std::shared_ptr<const real> pressureGauge)
        : _data(Data::Create(discrete, state, std::move(reconstruction), std::move(workspace),
                             engine, std::move(stream), settings, residualSelection,
                             std::move(workers), std::move(pressureGauge)))
    {
        DNDS_check_throw_info(!settings.rankLocalLinear, "rank-local corrections require Simulation ownership");
        _data->PrepareLinear(state, settings.execution.overlap);
    }

    NonlinearSolver::NonlinearSolver(
        const FiniteVolume &discrete, EquationDofs &state,
        std::shared_ptr<FiniteVolume::ReconstructionState> reconstruction,
        std::shared_ptr<FiniteVolume::Workspace> workspace,
        DomainExecutionContext context, const DomainSettings &settings,
        const Algebra::ComponentSelection &residualSelection,
        std::shared_ptr<const real> pressureGauge)
        : _data(Data::Create(discrete, state, std::move(reconstruction), std::move(workspace),
                             context.Engine(), context.ComputeStream(), settings, residualSelection,
                             context.ChemicalWorkers(), std::move(pressureGauge)))
    {
        if (!settings.rankLocalLinear && !settings.implicit.immediateNumericalChecks && settings.implicit.linear.method == "jacobi" &&
            settings.implicit.linear.stopping == "fixedCount" && !settings.implicit.multigrid.levels && !_data->positivity)
            _data->checks = context.NonlinearChecks();
        _data->executionOwner.emplace(std::move(context));
        if (settings.execution.nonlinearReduction == "nccl")
            _data->NormSlot(0, state.ComponentNumber() + 1 + discrete.Equation().IsACM());
        if (!settings.rankLocalLinear)
            _data->PrepareLinear(state, settings.execution.overlap);
    }

    void NonlinearSolver::ObservePendingChecks() const
    {
        if (_data->checks)
            _data->checks->Observe();
    }
    std::shared_ptr<const real> NonlinearSolver::PressureGauge() const
    {
        return _data->pressureGauge;
    }

    NonlinearIterationReport NonlinearSolver::Solve(EquationDofs &state, const EquationDofs &source,
                                                    real mass, real rhsScale, real time, int stage, NonlinearSolveControl control)
    {
        auto session = PrepareSolve(state, source, mass, rhsScale, time, stage, std::move(control));
        return SolveNonlinear(session);
    }
    NonlinearSession NonlinearSolver::PrepareSolve(EquationDofs &state, const EquationDofs &source,
                                                   real mass, real rhsScale, real time, int stage, NonlinearSolveControl control)
    {
        DNDS_check_throw_info(_data, "nonlinear session was moved");
        return PrepareSolve(*_data->setup, state, source, mass, rhsScale, time, stage, std::move(control));
    }
    NonlinearSession NonlinearSolver::PrepareSolve(
        const NonlinearSolveSetup &setup, EquationDofs &state,
        const EquationDofs &source, real mass, real rhsScale, real time,
        int stage, NonlinearSolveControl control)
    {
        return Start(state, source, mass, rhsScale, time, stage,
                     std::move(control), setup);
    }
    std::optional<R::Array<real>> NonlinearSolver::BuildSourceDerivative(const EquationDofs &state) const
    {
        return _data->discrete.BuildSourceDerivative(state);
    }
    void NonlinearSolver::StoreSpatialRate(const EquationDofs &residual, EquationDofs &rate) const
    {
        auto engine = _data->stream.LockEngine();
        _data->operators.SubmitScaleRate(engine, _data->stream, residual, rate, false);
        _data->stream.Record().WaitHost();
    }
    void NonlinearSolver::EvaluateRate(EquationDofs &state, EquationDofs &rate, real time, OptionalRef<R::Array<real>> derivative)
    {
        SubmitRate(state, rate, time, derivative)();
    }
    std::function<void()> NonlinearSolver::SubmitRate(EquationDofs &state, EquationDofs &rate, real time, OptionalRef<R::Array<real>> derivative)
    {
        return SubmitCoupledRate(state, rate, time, derivative, -1, 0);
    }
    std::function<void()> NonlinearSolver::SubmitCoupledRate(EquationDofs &state, EquationDofs &rate, real time, OptionalRef<R::Array<real>> derivative, int stage, index iteration)
    {
        DNDS_check_throw_info(_data, "nonlinear session was moved");
        struct RateSubmission
        {
            std::shared_ptr<Data> data;
            R::SessionAccess::Lease session;
            EquationDofs means;
            SpatialPublication publication;
            RateSubmission(std::shared_ptr<Data> owner, R::SessionAccess::Lease access, EquationDofs state)
                : data(std::move(owner)), session(std::move(access)), means(std::move(state)) {}
        };
        auto held = std::make_shared<RateSubmission>(_data, _data->session.Acquire(_nestedSession.lock()), state.NumericAlias());
        if (stage >= 0 && _data->checks)
        {
            held->publication.checks = _data->checks;
            _data->checks->Begin(iteration, stage);
        }
        auto &data = *held->data;
        auto engine = data.stream.LockEngine();
        data.Stage([&]
                   {
            data.binding.Check(state);
            state.RequireCompatible(rate);
            for (const auto *input : {&state, &data.spatial})
                EquationDofOperations::RequireDistinct(*input, rate); });
        data.EvaluateSpatial(held->means, time, engine, derivative, held->publication, [&]
                             { data.operators.SubmitScaleRate(engine, data.stream, data.spatial, rate, false); });
        if (data.settings.immediateNumericalChecks)
            held->publication.Observe();
        return [held, time]
        {
            held->publication.Observe();
            held->data->PublishAuxiliary(held->means, time);
        };
    }
    std::vector<real> NonlinearSolver::MeasureRateNorm(const EquationDofs &rate, int normOrder,
                                                       OptionalRef<const EquationDofs> reference, OptionalRef<const EquationDofs> rawACMRate) const
    {
        DNDS_check_throw_info(_data, "nonlinear session was moved");
        auto session = _data->session.Acquire(_nestedSession.lock());
        auto engine = _data->stream.LockEngine();
        return _data->operators.MeasureRateNorm(engine, _data->stream, rate, normOrder, reference, rawACMRate);
    }

    std::function<std::vector<real>()> NonlinearSolver::SubmitGlobalRateNorm(const EquationDofs &rate, int normOrder, int slot,
                                                                             OptionalRef<const EquationDofs> reference, OptionalRef<const EquationDofs> rawACMRate) const
    {
        auto engine = _data->stream.LockEngine();
        auto global = _data->NormSlot(slot, rate.ComponentNumber() + 1 + bool(rawACMRate));
        return _data->operators.SubmitRateNorm(engine, _data->stream, rate, normOrder, reference, rawACMRate, std::move(global));
    }

    NonlinearSession NonlinearSolver::Start(
        EquationDofs &state, const EquationDofs &source, real mass,
        real rhsScale, real time, int stage, NonlinearSolveControl control,
        const NonlinearSolveSetup &setup)
    {
        DNDS_check_throw_info(_data, "nonlinear session was moved");
        auto access = _data->session.Acquire(_nestedSession.lock());
        auto &data = *_data;
        if (control.profile)
            *control.profile = {};
        // Entry validation belongs to the solve's elapsed total too. Retain
        // this timer on the stack until admission succeeds, then transfer it
        // into the phased session. An admission exception therefore still
        // records total time without fabricating a numerical solve record.
        auto total = std::make_unique<NonlinearDetail::PhaseTimer>(
            control.profile, NonlinearProfile::Total);
        Algebra::ComponentSelection selection(data.binding.snapshot.ComponentNumber());
        {
            const NonlinearDetail::PhaseTimer entry(
                control.profile, NonlinearProfile::Entry);
            std::string serialized;
            data.Stage([&]
                       {
                data.binding.Check(state);
                data.ValidateMeans(state);
                state.RequireCompatible(source);
                EquationDofOperations::RequireDistinct(state, source);
                selection = Algebra::ComponentSelection(
                    state.ComponentNumber(), control.updateComponents);
                DNDS_check_throw_info(
                    std::isfinite(mass) && mass >= 0 &&
                        std::isfinite(rhsScale) && rhsScale > 0 &&
                        std::isfinite(time) &&
                        control.correctionLimit >= -1 &&
                        control.correctionLimit <= data.settings.iterations &&
                        (control.initialPseudoCFL == 0 ||
                         (std::isfinite(control.initialPseudoCFL) &&
                          control.initialPseudoCFL >= data.settings.pseudoCFL &&
                          control.initialPseudoCFL <= data.settings.maxPseudoCFL)),
                    "invalid equation implicit stage coefficients");
                if (data.settings.collectiveChecks)
                {
                    serialized = Json{{"mass", mass},
                                      {"rhsScale", rhsScale},
                                      {"time", time},
                                      {"limit", control.correctionLimit},
                                      {"CFL", control.initialPseudoCFL},
                                      {"selection", selection.Indices()},
                                      {"singleCorrection", false},
                                      {"cachedRate", false}}
                                     .dump();
                    DNDS_check_throw_info(
                        serialized.size() <= size_t(INT_MAX),
                        "equation solve controls exceed MPI string range");
                } });
            if (data.settings.collectiveChecks)
                NonlinearDetail::AgreeControls(data.mpi, serialized);
        }
        const index nv = state.ComponentNumber();
        auto activeComponents = R::MetadataBuffer<uint8_t>::Generate(
            nv, [&](index j)
            { return uint8_t(selection.Includes(j)); });
        NonlinearIterationReport initial;
        initial.residual.resize(size_t(nv));
        BindControllerState(control);
        auto active = std::make_shared<Data::ActiveSolve>(
            _data, std::move(access), state, source, mass, rhsScale, time,
            stage, std::move(selection), std::move(activeComponents),
            OptionalRef<const EquationDofs>{}, control.profile,
            std::move(total));

        active->spatialPublication.checks = data.checks;
        if (data.checks)
            data.checks->Begin(control.resume && control.state ? control.state->iteration : 0, stage);
        const auto evaluate = [active]
        {
            auto &data = *active->owner;
            auto engine = data.stream.LockEngine();
            auto global = data.NormSlot(0, active->state.ComponentNumber() + 1 + data.discrete.Equation().IsACM());
            data.EvaluateSpatial(active->state, active->time, engine, data.CorrectionDerivative(), active->spatialPublication, [&]
                                 { active->observeNorms = data.operators.SubmitDefect(engine, data.stream, active->state, data.spatial,
                                                                                      active->source, data.defect, active->mass, active->rhsScale, active->activeComponents.HostView(),
                                                                                      data.settings.normOrder, true, std::move(global)); });
            if (data.settings.immediateNumericalChecks)
                active->spatialPublication.Observe();
        };
        const auto measure = [active](auto &norms)
        {
            auto &data = *active->owner;
            const index nv = active->state.ComponentNumber();
            data.Stage([&]
                       { if (data.checks) data.checks->Observe(); active->spatialPublication.Observe(); });
            data.PublishAuxiliary(active->state, active->time);
            auto local = std::exchange(active->observeNorms, {})();

            RequireStageVolume(local[size_t(nv)], active->stage);
            if (local.size() == size_t(nv + 2))
                active->continuityRMS = std::sqrt(local.back() / local[size_t(nv)]);
            for (index j = 0; j < nv; ++j)
                norms[size_t(j)] = StageResidualNorm(local[size_t(j)], data.settings.normOrder, j, active->stage, active->state.Schema());
        };
        const auto reconstruction = [active]
        {
            const auto &data = *active->owner;
            return std::make_pair(
                data.discrete.LastReconstructionIterations(*data.workspace),
                data.discrete.LastReconstructionUpdate(*data.workspace));
        };
        const auto prepare = [active](auto &report, LinearProblemContext &matrix, JacobianAssemblyMap mapping)
        {
            auto &data = *active->owner;
            if (data.checks)
                data.checks->Begin(report.iterations + 1, active->stage);
            {
                const NonlinearDetail::PhaseTimer timer(active->profile, NonlinearProfile::PseudoTimePP);
                const auto statistics = data.PreparePseudoTime(active->state, report.pseudoCFL);
                if (data.positivity)
                {
                    report.rhsLimited += statistics.limited;
                    report.minimumRHSAlpha = std::min(report.minimumRHSAlpha, statistics.minimum);
                }
            }
            const NonlinearDetail::PhaseTimer timer(active->profile, NonlinearProfile::Jacobian);
            data.Stage([&]
                       { data.discrete.PrepareJacobian(
                             active->state, data.auxiliary, data.inversePseudoTime, matrix,
                             {active->mass, active->rhsScale, data.settings.roeDissipation,
                              active->selection.Indices(), data.settings.boundaryJacobian != "eulerScalar", mapping},
                             active->time, data.workers, data.JacobianInput(data.CorrectionDerivative())); });
        };
        const auto apply = [active](auto &report, const EquationDofs &increment, const Linear::LinearIterationReport &linear)
        {
            auto &data = *active->owner;
            report.lastLinear = linear;
            report.linearIterations += linear.iterations;
            DNDS_check_throw_info(linear.usable, "equation implicit linear correction is unusable");
            const NonlinearDetail::PhaseTimer timer(active->profile, NonlinearProfile::Correction);
            const auto result = NonlinearSolver(active->owner).ApplyCorrectionImpl(active->state, increment, data.settings.relaxation, active->selection.Indices(), active->time, bool(data.executionOwner));
            if (data.positivity)
            {
                report.incrementLimited += result.first;
                report.minimumIncrementAlpha = std::min(report.minimumIncrementAlpha, result.second);
            }
        };
        const auto advance = [active, prepare, apply](auto &report)
        {
            auto &data = *active->owner;
            DNDS_check_throw_info(data.linear, "rank-local correction requires a simulation solve group");
            prepare(report, *data.problem, {});
            const auto linear = [&]
            {
                const NonlinearDetail::PhaseTimer timer(active->profile, NonlinearProfile::LinearSolve);
                return data.linear->Solve(data.defect, {}, data.LinearScales(active->state), data.QueuedChecks());
            }();
            apply(report, data.linear->Solution(), linear);
        };
        const auto contribute = [active, prepare, apply](NonlinearIterationReport &report, bool correcting)
        {
            auto &data = *active->owner;
            DNDS_check_throw_info(active->selection.All(), "rank-local linearization requires all equation components");
            DomainLinearRows rows{data.discrete, active->state, data.defect, data.auxiliary, data.settings, active->rhsScale, {}, {}, data.workers};
            if (correcting)
            {
                rows.assemble = [prepare, &report](auto &matrix, JacobianAssemblyMap mapping)
                { prepare(report, matrix, mapping); };
                rows.apply = [apply, &report](const auto &increment, const auto &linear)
                { apply(report, increment, linear); };
            }
            return rows;
        };
        return NonlinearSession::Prepare(
            setup, stage,
            {std::move(control), std::move(initial), data.reconstructionTolerance, std::move(evaluate), std::move(measure), std::move(reconstruction), [advance](int coupledStage, auto &report, bool applyCorrection)
             {
                 DNDS_check_throw_info(
                     coupledStage == 0,
                     "single-stage nonlinear policy requested another stage");
                 if (applyCorrection)
                     advance(report); },
             {},
             [active]
             { return std::array<real, 2>{active->continuityRMS, 0}; },
             contribute});
    }

    AuxiliaryValues NonlinearSolver::PreparedAuxValues() const
    {
        DNDS_check_throw_info(_data->auxiliaryState, "equation auxiliary values have not been prepared");
        return _data->auxiliary;
    }
    NonlinearIterationReport NonlinearSolver::CorrectOnce(EquationDofs &state, const EquationDofs &source,
                                                          real mass, real rhsScale, real time, int stage,
                                                          NonlinearSolveControl control, OptionalRef<const EquationDofs> cachedRate,
                                                          OptionalRef<const R::Array<real>> cachedDerivative)
    {
        DNDS_check_throw_info(_data, "nonlinear session was moved");
        DNDS_check_throw_info(_data->linear, "CorrectOnce needs a domain-local solver");
        if (control.profile)
            *control.profile = {};
        const auto profile = control.profile;
        const NonlinearDetail::PhaseTimer total(profile, NonlinearProfile::Total);
        NonlinearIterationReport report;
        const auto rows = PrepareCorrectionRows(state, source, mass, rhsScale, time, stage, std::move(control),
                                                cachedRate, cachedDerivative, report);
        auto &data = *_data;
        rows.assemble(*data.problem, {});
        const auto linear = [&]
        {
            const NonlinearDetail::PhaseTimer timer(profile, NonlinearProfile::LinearSolve);
            return data.linear->Solve(data.defect, {}, data.LinearScales(state), data.QueuedChecks());
        }();
        rows.apply(data.linear->Solution(), linear);
        return report;
    }

    DomainLinearRows NonlinearSolver::PrepareRankCorrection(
        EquationDofs &state, const EquationDofs &source, real mass, real rhsScale, real time, int stage,
        NonlinearSolveControl control, const EquationDofs &rate, OptionalRef<const R::Array<real>> derivative,
        NonlinearIterationReport &total, bool correcting)
    {
        DNDS_check_throw_info(_data && !_data->linear && control.updateComponents.empty(),
                              "rank correction requires a simulation-owned full system");
        if (!correcting)
            return {_data->discrete, state, _data->defect, _data->auxiliary, _data->settings, rhsScale, {}, {}, _data->workers};
        auto work = std::make_shared<NonlinearIterationReport>();
        auto rows = PrepareCorrectionRows(state, source, mass, rhsScale, time, stage, std::move(control),
                                          std::cref(rate), derivative, *work);
        rows.apply = [apply = std::move(rows.apply), work, &total](const auto &increment, const auto &linear)
        {
            apply(increment, linear);
            NonlinearDetail::AccumulateWork(total, *work);
        };
        return rows;
    }

    DomainLinearRows NonlinearSolver::PrepareCorrectionRows(
        EquationDofs &state, const EquationDofs &source, real mass, real rhsScale, real time, int stage,
        NonlinearSolveControl control, OptionalRef<const EquationDofs> cachedRate,
        OptionalRef<const R::Array<real>> cachedDerivative, NonlinearIterationReport &report)
    {
        control.correctionLimit = 1;
        auto session = _data->session.Acquire(_nestedSession.lock());
        if (_data->checks)
            _data->checks->Begin(control.iterationOrdinal, stage);
        auto &data = *_data;
        auto engine = data.stream.LockEngine();
        const auto profile = control.profile;
        const index nv = data.binding.snapshot.ComponentNumber();
        Algebra::ComponentSelection selection(nv);
        {
            const NonlinearDetail::PhaseTimer entry(profile, NonlinearProfile::Entry);
            std::string serialized;
            data.Stage([&]
                       {
                data.binding.Check(state);
                if (cachedRate)
                {
                    state.RequireCompatible(*cachedRate);
                    EquationDofOperations::RequireDistinct(data.spatial, *cachedRate);
                }
                if (data.checks) data.operators.SubmitMeanCheck(engine, data.stream, state, *data.checks);
                else data.ValidateMeans(state);
                state.RequireCompatible(source);
                EquationDofOperations::RequireDistinct(state, source);
                selection = Algebra::ComponentSelection(nv, control.updateComponents);
                DNDS_check_throw_info(std::isfinite(mass) && mass >= 0 && std::isfinite(rhsScale) && rhsScale > 0 && std::isfinite(time) &&
                    control.correctionLimit >= -1 && control.correctionLimit <= data.settings.iterations &&
                    !control.resume &&
                    (control.initialPseudoCFL == 0 || (std::isfinite(control.initialPseudoCFL) && control.initialPseudoCFL >= data.settings.pseudoCFL && control.initialPseudoCFL <= data.settings.maxPseudoCFL)),
                    "invalid equation implicit stage coefficients");
                if (data.settings.collectiveChecks)
                {
                serialized = Json{{"mass", mass}, {"rhsScale", rhsScale}, {"time", time}, {"limit", control.correctionLimit},
                    {"CFL", control.initialPseudoCFL}, {"selection", selection.Indices()},
                    {"singleCorrection", true}, {"cachedRate", bool(cachedRate)}}.dump();
                DNDS_check_throw_info(serialized.size() <= size_t(INT_MAX), "equation solve controls exceed MPI string range");
                } });
            if (data.settings.collectiveChecks)
                NonlinearDetail::AgreeControls(data.mpi, serialized);
        }
        const auto activeComponents = R::MetadataBuffer<uint8_t>::Generate(nv, [&](index j)
                                                                           { return uint8_t(selection.Includes(j)); });
        report.residual.resize(size_t(nv));
        BindControllerState(control);
        const auto evaluate = [&]
        {
            if (!cachedRate)
            {
                SpatialPublication publication;
                data.EvaluateSpatial(state, time, engine, data.CorrectionDerivative(), publication);
                publication.Observe();
                data.PublishAuxiliary(state, time);
                return;
            }
            // A method/pMG operator may have evaluated this same state through
            // EvaluateEquation/EvaluateRate. Retain its pre-RHS auxiliary
            // publication; preparing it again would erase refined RHS signals.
            // Collective callers must make this cache choice consistently.
            const auto dependency = data.executionOwner
                                        ? data.executionOwner->AcquireEvaluationDependency()
                                        : std::optional<QueuedEvaluationDependency>{};
            const bool pending = dependency && dependency->publicationPending;
            if (pending || !data.AuxiliaryCurrent(state, time))
            {
                if (data.executionOwner)
                    data.discrete.PrepareCorrectionAux(
                        state, *data.reconstruction, *data.workspace,
                        data.auxiliary, engine,
                        data.executionOwner->ComputeStream(),
                        data.executionOwner->CommunicationStream(), time,
                        pending ? OptionalRef<const QueuedEvaluationDependency>(*dependency)
                                : OptionalRef<const QueuedEvaluationDependency>{});
                else
                    data.discrete.PrepareCorrectionAux(
                        state, *data.reconstruction, *data.workspace,
                        data.auxiliary, engine, data.stream, time);
                data.PublishAuxiliary(state, time);
            }
            else
                data.discrete.EnsureCenterSourceGradient(state, *data.reconstruction, *data.workspace, engine,
                                                         data.executionOwner ? data.executionOwner->ComputeStream() : data.stream,
                                                         data.executionOwner ? data.executionOwner->CommunicationStream() : data.stream, time);
            DNDS_check_throw_info(!data.sourceDerivative || cachedDerivative,
                                  "cached correction rate requires its integrated quadrature source derivative");
            data.Stage([&]
                       { data.operators.SubmitScaleRate(engine, data.stream, *cachedRate, data.spatial, true); });
        };
        report.pseudoCFL = control.initialPseudoCFL == 0 ? data.settings.pseudoCFL : control.initialPseudoCFL;
        {
            const NonlinearDetail::PhaseTimer timer(profile, NonlinearProfile::Residual);
            evaluate();
            if (control.profile)
                ++control.profile->residualEvaluations;
        }
        // A prescribed correction needs the defect but never makes a stopping decision.
        data.Stage([&]
                   { data.operators.SubmitDefect(engine, data.stream, state, data.spatial, source, data.defect,
                                                 mass, rhsScale, activeComponents.HostView(), data.settings.normOrder, false, {}, data.QueuedChecks())(); });
        std::tie(report.reconstructionIterations, report.reconstructionRelativeUpdate) = ReconstructionStats();
        report.reconstructionUpdateMeasured = std::isfinite(report.reconstructionRelativeUpdate);
        if (!report.reconstructionUpdateMeasured)
            report.reconstructionRelativeUpdate = 0;
        // Retain the exclusion ticket through scatter. Both correction scopes
        // consume the same cached rate, auxiliary values and method derivative.
        const auto derivative = cachedRate ? cachedDerivative : OptionalRef<const R::Array<real>>(data.CorrectionDerivative());
        const auto assemble = [owner = _data, session, &state, &report, profile, time, mass, rhsScale, selection, derivative](
                                  LinearProblemContext &matrix, JacobianAssemblyMap mapping)
        {
            auto &data = *owner;
            {
                const NonlinearDetail::PhaseTimer timer(profile, NonlinearProfile::PseudoTimePP);
                const auto statistics = data.PreparePseudoTime(state, report.pseudoCFL);
                if (data.positivity)
                {
                    report.rhsLimited += statistics.limited;
                    report.minimumRHSAlpha = std::min(report.minimumRHSAlpha, statistics.minimum);
                }
            }
            const NonlinearDetail::PhaseTimer timer(profile, NonlinearProfile::Jacobian);
            data.Stage([&]
                       { data.discrete.PrepareJacobian(state, data.auxiliary, data.inversePseudoTime, matrix,
                                                       {mass, rhsScale, data.settings.roeDissipation, selection.Indices(),
                                                        data.settings.boundaryJacobian != "eulerScalar", mapping},
                                                       time, data.workers, data.JacobianInput(derivative)); });
        };
        const auto apply = [owner = _data, session, &state, &report, profile, time, stage, selection,
                            queued = control.queuedPublication, ordinal = control.iterationOrdinal](
                               const EquationDofs &increment, const Linear::LinearIterationReport &linear)
        {
            auto &data = *owner;
            report.lastLinear = linear;
            report.linearIterations += linear.iterations;
            DNDS_check_throw_info(linear.usable, "equation implicit linear correction is unusable");
            {
                const NonlinearDetail::PhaseTimer timer(profile, NonlinearProfile::Correction);
                const auto result = NonlinearSolver(owner).ApplyCorrectionImpl(state, increment, data.settings.relaxation,
                                                                               selection.Indices(), time, queued || bool(data.checks));
                if (data.positivity)
                {
                    report.incrementLimited += result.first;
                    report.minimumIncrementAlpha = std::min(report.minimumIncrementAlpha, result.second);
                }
            }
            if (data.checks && !(queued && ordinal > 0))
                data.checks->Observe();
            report.iterations = 1;
            auto &stateSnapshot = *data.nonlinearState;
            stateSnapshot.stage = stage;
            stateSnapshot.coupledStage = -1;
            stateSnapshot.iteration = 1;
            stateSnapshot.converged = false;
            stateSnapshot.terminal = true;
            stateSnapshot.capped = false;
            stateSnapshot.rejected = false;
            stateSnapshot.residual = report.residual;
            stateSnapshot.initialResidual = report.initialResidual;
            stateSnapshot.referenceResidual = report.referenceResidual;
            stateSnapshot.algebraicRateRMS = report.algebraicRateRMS;
            stateSnapshot.algebraicRateMaxima = report.algebraicRateMaxima;
            stateSnapshot.residualTargetRatio = report.residualTargetRatio;
            stateSnapshot.pseudoCFL = report.pseudoCFL;
            stateSnapshot.linearIterations = report.linearIterations;
            stateSnapshot.multigridCycles = report.multigridCycles;
            stateSnapshot.levelCorrections = report.levelCorrections;
            stateSnapshot.rhsLimited = report.rhsLimited;
            stateSnapshot.incrementLimited = report.incrementLimited;
            stateSnapshot.minimumRHSAlpha = report.minimumRHSAlpha;
            stateSnapshot.minimumIncrementAlpha = report.minimumIncrementAlpha;
            stateSnapshot.reconstructionIterations = report.reconstructionIterations;
            stateSnapshot.reconstructionRelativeUpdate = report.reconstructionRelativeUpdate;
            stateSnapshot.reconstructionUpdateMeasured = report.reconstructionUpdateMeasured;
        };
        return {data.discrete, state, data.defect, data.auxiliary, data.settings, rhsScale, assemble, apply, data.workers};
    }
    std::pair<int, real> NonlinearSolver::ReconstructionStats() const
    {
        return {_data->discrete.LastReconstructionIterations(*_data->workspace), _data->discrete.LastReconstructionUpdate(*_data->workspace)};
    }
    LinearWork NonlinearSolver::Work() const
    {
        return _data->linear ? _data->linear->Work() : LinearWork{};
    }

    const NonlinearSolveState &NonlinearSolver::State() const
    {
        DNDS_check_throw_info(_data, "nonlinear session was moved");
        return *_data->nonlinearState;
    }
    void NonlinearSolver::RestoreState(const NonlinearSolveState &state)
    {
        DNDS_check_throw_info(_data, "nonlinear session was moved");
        const auto validated = NonlinearSolveState::FromJson(state.ToJson());
        DNDS_check_throw_info(validated.convergenceComponents == _data->settings.residualComponents,
                              "restored nonlinear convergence components differ from current solver");
        *_data->nonlinearState = validated;
    }
    void NonlinearSolver::BindControllerState(NonlinearSolveControl &control)
    {
        DNDS_check_throw_info(_data, "nonlinear session was moved");
        if (!control.resume)
        {
            ++_data->nonlinearState->attempt;
            _data->nonlinearState->convergenceComponents = _data->settings.residualComponents;
        }
        else
            DNDS_check_throw_info(_data->nonlinearState->convergenceComponents == _data->settings.residualComponents,
                                  "restored nonlinear convergence components differ from current controls");
        control.state = _data->nonlinearState;
    }
    bool NonlinearSolver::ReconstructionConverged() const
    {
        return _data->reconstructionTolerance <= 0 || ReconstructionStats().second <= _data->reconstructionTolerance;
    }
    real NonlinearSolver::ReconstructionTolerance() const
    {
        return _data->reconstructionTolerance;
    }
    std::pair<index, real> NonlinearSolver::ApplyCorrectionImpl(EquationDofs &state, const EquationDofs &increment, real scale,
                                                                const std::vector<index> &updateComponents, real time, bool queuedPublication)
    {
        DNDS_check_throw_info(_data, "nonlinear session was moved");
        auto &data = *_data;
        auto engine = data.stream.LockEngine();
        index limited = 0;
        real minimum = 1;
        bool frozen = true;
        uint8_t wallColumns = 0;
        data.Stage([&]
                   {
            data.binding.Check(state);
            state.RequireCompatible(increment);
            EquationDofOperations::RequireDistinct(state, increment);
            DNDS_check_throw_info(std::isfinite(scale) && scale > 0 && scale <= 1, "invalid equation correction scale");
            const Algebra::ComponentSelection selection(state.ComponentNumber(), updateComponents);
            if (data.ransFirst >= 0)
                wallColumns = uint8_t(selection.Includes(data.ransFirst)) |
                              (uint8_t(selection.Includes(data.ransFirst + 1)) << 1);
            std::vector<uint8_t> active;
            if (!selection.All())
            {
                active.resize(size_t(state.ComponentNumber()));
                for (index j = 0; j < state.ComponentNumber(); ++j) active[j] = selection.Includes(j);
            }
            const auto result = data.operators.ApplyCorrection(engine, data.stream, state, increment, data.candidate,
                {active.data(), index(active.size())}, {scale, data.settings.positivity.incrementRelax,
                    data.settings.positivity.compressionPower, data.positivity, data.settings.ransRelaxation}, data.positivity || !queuedPublication ? OptionalRef<IterationChecks>{} : data.QueuedChecks());
            limited = result.alpha.limited; minimum = result.alpha.minimum; frozen = result.frozen; });
        if (data.resolvedCellOmega && (wallColumns & 2))
            data.discrete.ApplyResolvedCellOmega(engine, data.stream, data.candidate);
        data.discrete.ApplyRANSWallFunction(engine, data.stream, data.candidate, time, wallColumns);
        // A free gauge is projected to the domain's fixed mean when this
        // correction is allowed to change pressure.
        if (data.pressureGauge && (updateComponents.empty() ||
                                   std::find(updateComponents.begin(), updateComponents.end(), 3) != updateComponents.end()))
            data.operators.ProjectPressureMean(engine, data.stream, data.candidate, *data.pressureGauge,
                                               queuedPublication && data.checks ? data.NormSlot(4, 2) : nullptr);
        if (queuedPublication && data.checks && !data.positivity)
        {
            data.operators.SubmitMeanCheck(engine, data.stream, data.candidate, *data.checks);
            for (index f = 0; f < state.PhysicalFieldNumber(); ++f)
                data.checks->CopyIfValid(data.candidate.PhysicalField(f).Owned(), state.PhysicalField(f).Owned());
            return {0, 1};
        }
        // Scalar repair may not unfreeze a masked component, even when density changed.
        const auto validateCandidate = [&]
        {
            DNDS_check_throw_info(frozen, "equation scalar repair would change a frozen component");
            data.ValidateMeans(data.candidate);
        };
        data.discrete.Reductions().LocalStage(validateCandidate, "equation correction candidate rejected on another rank");
        data.Stage([&]
                   {
            EquationDofOperations::Copy(engine, data.stream, state, data.candidate);
            if (!queuedPublication) engine.Synchronize(); });
        return {limited, minimum};
    }
    void NonlinearSolver::EvaluateEquation(EquationDofs &state, EquationDofs &value, real mass, real rhsScale, real time,
                                           OptionalRef<EquationDofs> rate, OptionalRef<R::Array<real>> derivative)
    {
        DNDS_check_throw_info(_data, "nonlinear session was moved");
        auto session = _data->session.Acquire(_nestedSession.lock());
        auto &data = *_data;
        auto engine = data.stream.LockEngine();
        data.Stage([&]
                   {
            data.binding.Check(state);
            state.RequireCompatible(value);
            EquationDofOperations::RequireDistinct(state, value);
            DNDS_check_throw_info(std::isfinite(mass) && mass >= 0 && std::isfinite(rhsScale) && rhsScale > 0 && std::isfinite(time), "invalid equation coefficients");
            if (rate)
            {
                state.RequireCompatible(*rate);
                for (const auto *input : {&state, &value, &data.spatial})
                    EquationDofOperations::RequireDistinct(*input, *rate);
            } });
        SpatialPublication publication;
        data.EvaluateSpatial(state, time, engine, derivative, publication);
        publication.Observe();
        data.PublishAuxiliary(state, time);
        data.Stage([&]
                   {
            data.operators.SubmitEquation(engine, data.stream, state, data.spatial, value, rate, mass, rhsScale);
            engine.Synchronize(); });
    }
    R::SessionAccess::Lease NonlinearSolver::ReserveForMultigrid()
    {
        DNDS_check_throw_info(_data, "nonlinear session was moved");
        auto lease = _data->session.Acquire();
        _nestedSession = lease;
        return lease;
    }
    std::pair<index, real> NonlinearSolver::ApplyCorrection(EquationDofs &state, const EquationDofs &increment,
                                                            real scale, const std::vector<index> &components, real time)
    {
        DNDS_check_throw_info(_data, "nonlinear session was moved");
        auto lease = _data->session.Acquire(_nestedSession.lock());
        return ApplyCorrectionImpl(state, increment, scale, components, time);
    }

    void NonlinearSolver::UpdateImplicitSettings(const ImplicitSettings &settings)
    {
        DNDS_check_throw_info(_data, "nonlinear solver was moved");
        _data->settings.iterations = settings.iterations;
        _data->settings.minIterations = settings.minIterations;
        _data->settings.pseudoCFL = settings.pseudoCFL;
        _data->settings.maxPseudoCFL = settings.maxPseudoCFL;
        _data->settings.pseudoGrowth = settings.pseudoGrowth;
        _data->settings.pseudoGrowthStart = settings.pseudoGrowthStart;
        _data->settings.relaxation = settings.relaxation;
        _data->settings.ransRelaxation = settings.ransRelaxation;
        _data->settings.relativeTolerance = settings.relativeTolerance;
        _data->settings.absoluteTolerance = settings.absoluteTolerance;
        _data->settings.linear.iterations = settings.linear.iterations;
        _data->settings.linear.relativeTolerance = settings.linear.relativeTolerance;
        _data->settings.linear.absoluteTolerance = settings.linear.absoluteTolerance;
        if (_data->setup)
            _data->setup->settings = _data->settings;
        if (_data->linear)
            _data->linear->UpdateTolerances(settings.linear.iterations,
                                            settings.linear.relativeTolerance,
                                            settings.linear.absoluteTolerance);
    }

}
