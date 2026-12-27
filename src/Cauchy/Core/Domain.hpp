#pragma once

#include "DNDS/Core/OptionalRef.hpp"

#include "Cauchy/Core/StepResult.hpp"
#include "Cauchy/Core/TimeStageValues.hpp"
#include "Cauchy/Core/DomainComponents.hpp"
#include "Cauchy/Core/DomainStateSnapshot.hpp"
#include "Cauchy/Physics/PhysicsResources.hpp"
#include "Cauchy/State/RANSState.hpp"
#include "Cauchy/IO/CheckpointLoadMode.hpp"
#include "Cauchy/IO/CheckpointTransaction.hpp"
#include "Cauchy/IO/PreparedCheckpoint.hpp"

namespace DNDS::Cauchy
{
    struct ImmersedExecution;
    class PreparedImmersedWall;
    struct SpatialInput;
    struct HistorySample;
    /// One participating domain. Placement/context ownership belongs to the
    /// simulation; this object owns only local mesh, equation, fields and
    /// numerical workspace. Simulation coordinates its accepted clock;
    /// standalone Domain stepping is the coarse Python/debugging frontend.
    /// Public mutation/stepping is serialized by the caller. Future physical
    /// motion and coupled stage/implicit drivers use the same accepted/trial
    /// state separation and explicit domain-local residual boundary.
    class Domain
    {
        friend class DomainStateSnapshot;
        friend class Simulation;
        friend class DomainInitialization;
        friend class StageCoordinator;
        friend class HistoryBatch;
        friend class PhysicalStepCoordinator;
        std::shared_ptr<TemporalStatistics> _statistics;
        /// Record locally after the controller has refreshed any required boundary traces.
        void RecordStatistics(real previousTime);
        void InheritAcceptedControls(const Domain &source);
        friend class AsyncOutput;
        friend class CheckpointBatch;
        friend class OutputCoordinator;
        friend class ConnectedPressureGauge;
        PreparedCheckpoint CaptureCheckpoint(std::shared_ptr<Runtime::CommunicationContext>, CheckpointPreparation,
                                             OutputStaging &staging, bool latestIterate = false) const;
        PreparedCheckpoint CaptureInternalCheckpoint(std::shared_ptr<Runtime::CommunicationContext>,
                                                     const NonlinearSolveState &, bool detach, bool exact, OutputStaging &staging) const;
        PreparedVisualization CaptureInternalVisualization(int hdfDeflateLevel, OutputStaging &);
        DomainProblem _problem;
        DomainState _state;
        DomainExecution _execution;
        // Stepping, checkpoint staging and idle recomputation reuse one trial.
        Runtime::SessionAccess _trialSlot;
        Runtime::SessionAccess::Lease _stepClaim;
        std::optional<BoundaryFluxOrigin> _acceptedFlux;
        std::vector<uint64_t> _fluxMeanEpochs;
        /// A warm-only restart can lack finalized coefficients. The isolated
        /// endpoint trace remains reusable while this warm publication holds.
        std::vector<uint64_t> _observedWarmEpochs;
        void InvalidateAcceptedObservation();
        void PublishFluxOrigin(bool fromTrial);
        bool EndpointTraceCurrent() const;
        /// Rank-local reporting. The optional profile requests the density
        /// oracle on the same state as the thermodynamic extrema.
        void SampleHistory(HistorySample &, bool bounds, OptionalRef<const DomainSettings> profile);
        std::vector<real> LocalStateBounds(bool trial);
        std::vector<BoundaryFluxIntegral> LocalBoundaryFluxes(const std::vector<int> &zones);
        void PublishEndpointFlux();
        void EnsureEndpointFlux(bool forceOnly = false);
        TimeSettings _timeSettings;
        std::vector<NonlinearIterationReport> _lastImplicit;
        std::function<void(const NonlinearProgress &)> _progressObserver;
        index _stateBoundsHistoryInterval = 0;
        index _boundaryFluxHistoryInterval = 0;
        std::vector<int> _boundaryFluxZones;
        bool _reportReconstructionPositivity = false;
        std::function<void(const NonlinearSolveState &)> _quiescentObserver;
        index _lastCoupledIterations = 0;
        real _lastCoupledTargetRatio = 0;
        std::vector<index> _ditrComponents;
        ImplicitSettings _implicitControls;
        void PublishImplicitSettings(const ImplicitSettings &settings);
        real _coupledReconstructionTolerance = 0;
        /// Logical component of the algebraic constraint, or -1 when the
        /// time method needs no independent multistage constraint check.
        index _algebraicRateComponent = -1;
        std::array<real, 2> _coupledAlgebraicRateRMS{};
        real AlgebraicRateRatio(real rms, int stage) const;
        StepResult CheckRateRMS(real rms, const char *point, int stage) const;
        bool AcceptsCappedRate() const;
        std::shared_ptr<ImmersedExecution> _immersed;
        NonlinearSolver &StageSolver(int stage) const;
        std::optional<DomainCoupledStageOperator> _coupledMiddle;
        PhysicalTimePositivitySettings _timePP;
        int _timeCompressionPower = 1;
        index _lastFallbacks = 0;
        bool _positivity = false, _steady = false, _rejectUnconvergedStages = false;
        bool _sourceStrang = false;
        Physics::Chemistry::ReactorStepSettings _reactorControls;
        real _lastAlpha = 1, _lastBeta = 1;
        index _lastAlphaCells = 0, _lastBetaCells = 0;
        index _lastCharacteristicFallbacks = 0;
        ExplicitStageStatistics MeasureExplicit(const ExplicitStageCoefficients &);
        StepResult ApplyExplicit(const ExplicitStageCoefficients &, real time, const ExplicitStageStatistics &);
        bool LocalAdmissible(const EquationDofs &) const;
        int StepAdmission(real dt) const;
        OptionalRef<EquationDofs> BeginTrialState(real dt);
        StepResult FinishStageState();
        void ChemicalHalfStep(const EquationDofs &input, EquationDofs &output, real dt);
        [[nodiscard]] StepResult FinishChemicalStep();
        void PrepareImplicit(const DomainSettings &settings, const TimeSettings &time, int groupRank);
        DomainStageGroup DescribeStage();
        void SeedStage(const DomainStageGroup &);
        void SeedMiddle(bool resume);
        NonlinearSession CreateCoupledNonlinearSession(
            bool resume);
        NonlinearSolveControl ProgressControl();
        void SetTimeStage(int stage);
        void PreserveReconstructionGuess();
        void CopyImmersedInitialRate(EquationDofs &rate, real time);
        bool RecordImplicitStage(NonlinearIterationReport report);
        Json UpdatePolicyMetadata() const;
        // Only the assembly controller can hold a domain before its
        // pressure reference, initial-state admission and implicit bindings.
        struct PendingSetup;
        Domain(PendingSetup, const TimeSettings &time,
               Diagnostics::SetupProgress progress, std::shared_ptr<RankExecution> rank);
        void BeginTrial(real dt);
        struct MigrationTag
        {
        };
        Domain(MigrationTag, const Domain &, FiniteVolume, Diagnostics::SetupProgress);

    public:
        /// The public step boundary methods are one-domain adapters for
        /// Python and checkpoint clients. Simulation calls StageCoordinator
        /// directly and never enters the standalone communication path.
        [[nodiscard]] StepResult BeginStep(real dt);
        DomainStageGroup PrepareGroup();
        std::optional<NonlinearSession> PrepareGroupSolve();
        StepResult FinishGroupSolve(NonlinearSession &session);
        StepResult ApplyExplicitGroup();
        StepResult CompleteGroup();
        bool HasNextGroup() const { return !_state.trialReady; }
        int GroupNumber() const;
        /// Interface operands of the prepared group, or the accepted/trial
        /// endpoint when no group is active. Slot zero is the ordinary stage.
        /// Select borrowed donor operands and the previous packet for this
        /// stage. The simulation schedules all exchanges after gathering them.
        SpatialInput InterfaceInput(int coupledStage, bool reconstructed, real time);
        InterfaceDonorPublication PublishInterfaceDonor(
            int coupledStage, bool prepared) const;
        void BindInterfaceInputs(const BoundaryInputs &input, int coupledStage = -1);
        /// Retain a DITR packet before the next interface round recycles the
        /// staging buffers. Controller only, after packet completion. Ordinary
        /// stages can share the published rows for the current round.
        BoundaryInputs RetainInterfaceInput(const BoundaryInputs &input, int coupledStage) const;
        /// Local receiver binding for a retained publication. Captures only
        /// plan/workspace/packet owners, never a Domain pointer. The callback
        /// runs in compute order and must not enqueue and wait on its own lane.
        std::function<void(const BoundaryInputs &)> PrepareInterfaceReceiver(int coupledStage);

    private:
        InterfaceDonorPublication PublishCoupledInterfaceDonor(
            int coupledStage, bool reconstructed) const;
        void ActivateCoupledInterface(int coupledStage);
        void CommitReserved(EquationDofs::WriteScope &destination, EquationDofs::ReadScope &source);
        std::unique_ptr<IO::DomainCheckpointRead> PrepareCheckpointRead(const std::string &path, const Json &resolved, CheckpointLoadMode mode);
        void ReserveCheckpointRead(IO::DomainCheckpointRead &checkpoint, bool collectiveChecks = true);
        void CommitCheckpointRead(IO::DomainCheckpointRead &checkpoint);
        std::unique_ptr<IO::DomainInternalCheckpointRead> PrepareInternalCheckpointRead(const std::string &path, const Json &resolved);
        void CommitInternalCheckpointRead(IO::DomainInternalCheckpointRead &checkpoint);

    public:
        /// Move-only accepted-state reservation. Its leases pin the destination
        /// and trial until publication; dropping it cancels an untouched write.
        class CandidateReservation
        {
            struct Data;
            std::unique_ptr<Data> _data;
            explicit CandidateReservation(std::unique_ptr<Data> data);
            friend class Domain;

        public:
            CandidateReservation(CandidateReservation &&) noexcept;
            CandidateReservation &operator=(CandidateReservation &&) noexcept;
            CandidateReservation(const CandidateReservation &) = delete;
            CandidateReservation &operator=(const CandidateReservation &) = delete;
            ~CandidateReservation();
        };
        /// Persistent-ID candidate holding the exclusive trial slot until
        /// CommitCheckpoint or destruction. Reservations may be retried.
        class CheckpointCandidate
        {
            struct Data;
            std::unique_ptr<Data> _data;
            explicit CheckpointCandidate(std::unique_ptr<Data> data);
            friend class CheckpointBatch;
            friend class ConnectedPressureGauge;
            Runtime::Array<index> &PressureComponents();
            friend class Domain;

        public:
            CheckpointCandidate(CheckpointCandidate &&) noexcept;
            CheckpointCandidate &operator=(CheckpointCandidate &&) noexcept;
            CheckpointCandidate(const CheckpointCandidate &) = delete;
            CheckpointCandidate &operator=(const CheckpointCandidate &) = delete;
            ~CheckpointCandidate();
            real Time() const;
            StateEpoch Epoch() const;
        };
        /// Exact nonlinear/method cursor restored after the accepted candidate.
        class InternalCheckpointCandidate
        {
            struct Data;
            std::unique_ptr<Data> _data;
            explicit InternalCheckpointCandidate(std::unique_ptr<Data> data);
            friend class Domain;

        public:
            InternalCheckpointCandidate(InternalCheckpointCandidate &&) noexcept;
            InternalCheckpointCandidate &operator=(InternalCheckpointCandidate &&) noexcept;
            InternalCheckpointCandidate(const InternalCheckpointCandidate &) = delete;
            InternalCheckpointCandidate &operator=(const InternalCheckpointCandidate &) = delete;
            ~InternalCheckpointCandidate();
            StateEpoch TrialEpoch() const;
            real TrialDt() const;
        };
        /// Existing domain communicator; no duplication or ownership transfer.
        MPI_Comm Communicator() const;
        /// Collective setup on the domain controller. Retain and reuse this context for all
        /// streamed MPI reductions on one matched lane. Host solver collectives use Communicator().
        std::shared_ptr<Runtime::CommunicationContext> PrepareReductionContext();
        void RequireAcceptedClock(real time, uint64_t acceptedStep) const;
        uint64_t TrialIdentifier() const;
        void SetEvaluationDependency(QueuedEvaluationDependency dependency);
        void DrainEvaluationDependency();
        CandidateReservation ReserveCandidate();
        void CommitCandidate(CandidateReservation &reservation);
        void SnapAcceptedTime(real time);
        CheckpointCandidate PrepareCheckpoint(const std::string &path,
                                              const Json &resolved, CheckpointLoadMode mode = CheckpointLoadMode::Resume);
        InternalCheckpointCandidate PrepareInternalCheckpoint(
            const std::string &path, const Json &resolved);

    private:
        /// Borrow the unpublished restore state for controller-led halo and
        /// reconstruction preparation while the trial claim is held.
        IO::DomainCheckpointRead &CheckpointInput(CheckpointCandidate &candidate);

    public:
        void ReserveCheckpoint(CheckpointCandidate &candidate, bool collectiveChecks = true);
        void CommitCheckpoint(CheckpointCandidate &candidate);
        void CommitInternalCheckpoint(InternalCheckpointCandidate &candidate);

        Domain(std::string name, ssp<Geom::UnstructuredMesh> mesh, const DomainSettings &settings, const TimeSettings &time = {},
               Diagnostics::SetupProgress progress = {});
        /// Geometry ownership adapter. Cartesian time/state/implicit consumers
        /// remain a separate acceptance gate from public FiniteVolume Execute;
        /// unsupported profiles reject before allocating numerical state.
        Domain(std::string name, PreparedDomainGeometry geometry, const DomainSettings &settings, const TimeSettings &time = {},
               Diagnostics::SetupProgress progress = {}, std::shared_ptr<RankExecution> rank = {});
        /// Compare resource identity without exposing the controller or a mutable stream.
        bool SharesExecutionWith(const Domain &other) const
        {
            return _execution.Context().Rank() == other._execution.Context().Rank();
        }
        /// Pin one accepted generation for synchronous or asynchronous output.
        /// The returned zero-copy snapshot blocks accepted-state publication
        /// until all copies are released.
        DomainStateSnapshot CaptureStateSnapshot(
            bool includeReconstruction = false) const;
        const std::string &Name() const { return _problem.name; }
        const EquationSystem &Equation() const { return _problem.equation; }
        const FiniteVolume &Discretization() const { return _problem.finiteVolume; }
        /// Shared worker capacity for standalone native operators. A copy
        /// retains the pool, never an acquired worker. Serialize operator and
        /// Domain use or provide sufficient capacity; no implicit pool exists.
        std::optional<Physics::Chemistry::ChemicalWorkerPool> ChemicalWorkers() const
        {
            return _execution.ChemicalWorkers();
        }
        EquationDofs &Dofs() { return _state.accepted; }
        const EquationDofs &Dofs() const { return _state.accepted; }
        /// Domain-wide (min,max) pairs for all owned cell-mean components.
        /// A trial observation uses the active endpoint for coupled DITR.
        std::vector<real> MeasureStateBounds(bool trial);
        /// Domain-wide integrated conservative flux, tangential force and area
        /// for requested zones. Refresh accepted fluxes on demand. An active
        /// trial continues to report its last completed spatial evaluation.
        std::vector<BoundaryFluxIntegral> MeasureBoundaryFluxes(const std::vector<int> &zones);
        /// Synchronous local point refresh using this domain's explicit worker
        /// capacity. No halo exchange; caller ensures ready ghosts when used.
        bool RefreshDerived(DerivedFields &fields, bool onlyIfStale = false) const;
        real Time() const { return _state.time; }
        real InternalObservationTime() const { return _state.progressTime; }
        /// Actual last committed physical step, including retry halving. Zero
        /// for steady/fresh state or an older restart without this information.
        real PreviousTimeStep() const { return _state.lastAcceptedDt; }
        bool Steady() const { return _steady; }
        /// Actual domain policy: inert domains remain unsplit even when the
        /// simulation selects Strang for its chemical domains.
        bool UsesStrangSource() const { return _sourceStrang; }
        const StateEpoch &Epoch() const { return _state.epoch; }
        LinearWork LocalLinearWork() const { return _execution.implicit ? _execution.implicit->Work() : LinearWork{}; }
        const std::vector<NonlinearIterationReport> &LastImplicitStages() const { return _lastImplicit; }
        /// Synchronous sink-neutral nonlinear progress callback. The callback
        /// may buffer/report locally but must not enter unrelated collectives.
        void PrepareStateBounds();
        void SetProgressObserver(std::function<void(const NonlinearProgress &)> observer, index stateBoundsHistoryInterval = 0,
                                 bool reportReconstructionPositivity = false,
                                 std::vector<int> boundaryFluxZones = {},
                                 index boundaryFluxHistoryInterval = 0)
        {
            _progressObserver = std::move(observer);
            _stateBoundsHistoryInterval = stateBoundsHistoryInterval;
            if (_stateBoundsHistoryInterval > 0)
                PrepareStateBounds();
            _reportReconstructionPositivity = reportReconstructionPositivity;
            _boundaryFluxZones = std::move(boundaryFluxZones);
            _boundaryFluxHistoryInterval = boundaryFluxHistoryInterval;
        }
        void UpdateProgressCadence(index stateBoundsHistoryInterval,
                                   index boundaryFluxHistoryInterval,
                                   bool reportReconstructionPositivity)
        {
            _stateBoundsHistoryInterval = stateBoundsHistoryInterval;
            if (_stateBoundsHistoryInterval > 0)
                PrepareStateBounds();
            _boundaryFluxHistoryInterval = boundaryFluxHistoryInterval;
            _reportReconstructionPositivity = reportReconstructionPositivity;
        }
        void SetQuiescentObserver(std::function<void(const NonlinearSolveState &)> observer)
        {
            _quiescentObserver = std::move(observer);
        }
        /// Local nonlinear controls only when managed by Simulation. Route
        /// linear limits through the simulation so all levels stay consistent.
        void UpdateImplicitSettings(const ImplicitSettings &settings);
        index LastCoupledIterations() const { return _lastCoupledIterations; }
        /// Maximum of the selected I+H component ratios and the ACM stage
        /// continuity ratios. Identical to the single solve report's ratio;
        /// <=1 passes the residual check. Zero for other time methods.
        real LastCoupledTargetRatio() const { return _lastCoupledTargetRatio; }
        index LastFaceFallbacks() const { return _lastFallbacks; }
        std::array<real, 5> LastPositivity() const { return {real(_lastBetaCells), _lastBeta, real(_lastAlphaCells), _lastAlpha, real(_lastCharacteristicFallbacks)}; }
        real StableStep(real cfl) const;
        /// Collective physical-step selection before PrepareStep/Advance.
        /// Uses separate zero-reconstruction scratch, then Euler's growth cap.
        /// Does not mutate means, accepted VR guess, clock or time history.
        /// All ranks supply the same finite positive requested step and release
        /// conflicting views first. Caller advances with the returned dt;
        /// Advance never silently changes its dt. Steady mode bypasses PP.
        PhysicalStepLimit LimitPhysicalStep(real requestedDt);
        /// Build the configured time-method candidate at this accepted time. Domain ranks enter
        /// together. Inadmissible stages fail collectively without changing the
        /// accepted field/clock. dt may be rejected by the caller and retried.
        /// Explicit SSPRK never compresses a per-cell flow5/species increment.
        /// Separate RANS exponential repair/mean bounds remain permitted. The
        /// flow5 path may use one conservative global flux blend; otherwise
        /// inadmissible stages reject for whole-step smaller-dt retry. Discard
        /// a failed candidate before retry; stages restart at accepted time.
        /// time.steady instead uses BDF1's infinite-dt limit: finite dt is ignored,
        /// and physical time is frozen. By default an iteration cap advances
        /// the final admissible iterate like Euler; LastImplicitStages retains
        /// its actual convergence result. implicit.rejectUnconvergedStages
        /// enables rejection on inner/FAS/coupled-stage caps for steady or transient.
        /// Physical Strang applies constant-volume species half-steps around
        /// the same transport driver, retaining VR and resetting method history
        /// across source jumps. LastImplicitStages reports transport solves.
        /// A rejected StepResult certifies an agreed numerical retry. Unexpected
        /// backend/access/allocation exceptions must reach a fail-fast MPI
        /// boundary; catching and continuing to MPI/finalization is unsafe.
        [[nodiscard]] StepResult PrepareStep(real dt);
        /// Detached snapshot of the most recent completed accepted step.
        std::optional<StatisticsFrame> ReadStatistics() const;
        void ResetStatistics();
        void CommitStep();
        void DiscardStep() noexcept
        {
            if (!_stepClaim)
                return;
            _problem.finiteVolume.InvalidateSpatialObservation(*_execution.workspace);
            _state.trialReady = false;
            _state.internalResume = false;
            _state.coordinatedPrepared = false;
            _state.stageGroup.reset();
            if (_state.timeStepper)
                _state.timeStepper->Discard();
            _stepClaim.reset();
        }
        [[nodiscard]] StepResult Advance(real dt)
        {
            auto result = PrepareStep(dt);
            if (result)
                CommitStep();
            else
                DiscardStep();
            return result;
        }
        /// Recompute an integrated residual on an idle domain. May advance VR
        /// warm work and returns overwriteable scratch. Commit or discard an
        /// active step first. Use Diagnostics for passive observation.
        const EquationDofs &Residual();
        /// Collective diagnostics of accepted means and the last solver residual.
        /// Requested step-end forces can refresh the flux without a time or
        /// reconstruction update. Returns mass, energy, rho/p minima, residual L2,
        /// force xyz, VR sweeps/update, density L1/L2/Linf analytic errors, Tmin.
        std::array<real, 14> Diagnostics(const DomainSettings &settings, const std::vector<int> &forceZones);
        /// Local provenance for the same snapshot used by both output paths.
        std::optional<BoundaryFluxOrigin> VisualizationFluxOrigin(bool internal) const;
        /// Prepare a requested endpoint before the snapshot manifest is frozen.
        /// No exchange or numerical work without a facial flux consumer.
        void PrepareEndpointOutput();
        void WriteVisualization(const std::string &prefix, int hdfDeflateLevel = 0);
        /// Freeze a physical wall observation at an accepted state or at
        /// the current nonlinear iterate. DITR selects the endpoint.
        PreparedImmersedWall CaptureImmersedWall(bool internal, index sequence);
        /// Observe the current nonlinear trial at a synchronous progress
        /// boundary. This uses the stage's already-finalized reconstruction and
        /// packs primary fields and available finest RHS fluxes on the compute lane.
        void WriteInternalVisualization(const std::string &prefix, int hdfDeflateLevel = 0);
        /// Native parallel restart with persistent cell IDs and per-cell mesh
        /// validation. Default omits reconstruction; opt in for compatible
        /// fixed-sweep continuation. BDF history is stored when applicable.
        /// Reads may change rank distribution/order or polynomial degree. Means
        /// and compatible history are remapped by exact canonical cell IDs;
        /// missing/incompatible polynomial guesses cold-start at zero. Active
        /// LVR stores its retained shock/contact history with an opted-in warm
        /// guess; both restore together or cold-start together.
        /// Extended equation archives retain all physical fields and their
        /// logical block map, including species history. Native layouts are
        /// preserved on write and converted on read. Derived fields are omitted.
        void WriteCheckpoint(const std::string &path, const Json &resolved, bool includeReconstruction = false,
                             const Json &outputController = Json()) const;
        /// Controller-side archive capture. Shares the supplied context rather
        /// than duplicating per snapshot. A background service supplies a
        /// congruent independent I/O communicator and requests detached=true.
        PreparedCheckpoint PrepareCheckpoint(std::shared_ptr<Runtime::CommunicationContext>,
                                             CheckpointPreparation options = {}) const;
        /// Detached output values from the canonical observation pipeline.
        PreparedVisualization PrepareVisualization(int hdfDeflateLevel);
        /// Nonlinear-iteration snapshot using output.implicit.exactCheckpoint. Call only at
        /// the quiescent callback published by the nonlinear controller.
        void WriteInternalCheckpoint(const std::string &path, const Json &resolved,
                                     const NonlinearSolveState &state,
                                     const Json &outputController = Json()) const;
        /// Restore the archived means at the accepted clock. MeansOnly selects
        /// the current trial for an internal steady solve and starts fresh
        /// reconstruction and time integration under the supplied settings.
        void ReadCheckpoint(const std::string &path, const Json &resolved,
                            CheckpointLoadMode mode = CheckpointLoadMode::Resume);
    };
}
