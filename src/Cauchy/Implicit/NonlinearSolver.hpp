#pragma once

#include "Cauchy/Discretization/BoundaryFluxIntegral.hpp"
#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Cauchy/Implicit/LinearSolver.hpp"
#include "DNDS/Runtime/Execution/SessionAccess.hpp"
#include <array>

namespace DNDS::Cauchy
{
    class DomainExecutionContext;
    struct NonlinearSolveSetup;
    class NonlinearSession;
    class LocalNorm;
    struct SpatialResidual;
    struct SpatialLease;
    struct DomainLinearRows;
    /// Live nonlinear setup state. This object contains only small,
    /// JSON-serializable values; field payloads and runtime resources belong to
    /// the checkpoint bundle and execution context respectively.
    struct NonlinearSolveState
    {
        int schemaVersion = 1;
        index attempt = 0, iteration = 0;
        index consecutiveReady = 0;
        int stage = 0, coupledStage = -1;
        bool converged = false, terminal = false, capped = false, rejected = false;
        std::vector<real> residual, initialResidual, referenceResidual;
        /// DITR uses both slots. A single-stage solve uses slot zero.
        std::array<real, 2> algebraicRateRMS{}, algebraicRateMaxima{};
        std::vector<std::string> convergenceComponents;
        real residualTargetRatio = 0, pseudoCFL = 0;
        index linearIterations = 0, multigridCycles = 0, rhsLimited = 0, incrementLimited = 0;
        std::vector<index> levelCorrections;
        real minimumRHSAlpha = 1, minimumIncrementAlpha = 1;
        int reconstructionIterations = 0;
        real reconstructionRelativeUpdate = 0;
        bool reconstructionUpdateMeasured = false;

        Json ToJson() const;
        static NonlinearSolveState FromJson(const Json &value);
    };
    void to_json(Json &value, const NonlinearSolveState &state);
    void from_json(const Json &value, NonlinearSolveState &state);

    /// Sink-neutral nonlinear progress snapshot. Numerical solvers publish the
    /// same values to history/console observers; no file or MPI policy lives in
    /// this type. Vectors follow the equation schema's logical component order.
    struct NonlinearProgress
    {
        int stage = 0, coupledStage = -1;
        index iteration = 0;
        bool converged = false, terminal = false;
        std::vector<real> residual, initialResidual, referenceResidual;
        real residualTargetRatio = 0, pseudoCFL = 0;
        index linearIterations = 0, rhsLimited = 0, incrementLimited = 0;
        real minimumRHSAlpha = 1, minimumIncrementAlpha = 1;
        int reconstructionIterations = 0;
        real reconstructionRelativeUpdate = 0;
        bool reconstructionUpdateMeasured = false;
        /// Local wall duration of the completed nonlinear iteration. This is
        /// sink-only telemetry, not restart state or a collective maximum.
        real iterationWallSeconds = 0;
        /// Worst selected component's norm divided by its own reference.
        real relativeConverged = 0;
        /// State index of the measured residual, used by the history writer.
        index observedIteration = -1;
        std::vector<real> stateBounds;
        /// Global number of cells limited by reconstruction PP and minimum beta.
        std::pair<index, real> reconstructionPositivity{0, 1};
        /// Per-boundary integrated flux and tangential force at history cadence.
        std::vector<BoundaryFluxIntegral> boundaryFluxes;
        std::array<real, 2> algebraicRateRMS{}, algebraicRateMaxima{};
    };
    /// Optional CPU profile. Values are local wall seconds, not
    /// reduced across ranks. Total encloses the disjoint named sections;
    /// its remainder includes setup work and timer overhead. The caller
    /// shares this output with the solve/session, including unwinding, and
    /// serializes external reads with solve progression.
    struct NonlinearProfile
    {
        enum Phase
        {
            Entry,
            Residual,
            Convergence,
            PseudoTimePP,
            Jacobian,
            LinearSolve,
            Correction,
            Total,
            PhaseNumber
        };
        std::array<real, PhaseNumber> seconds{};
        index residualEvaluations = 0;
    };
    struct NonlinearSolveControl
    {
        index correctionLimit = -1; // -1 uses the configured stage cap
        real initialPseudoCFL = 0;  // 0 starts at the configured stage CFL
        /// Null means no clock queries or extra communication. A provided
        /// output resets per call and retains partial timings on exceptions.
        std::shared_ptr<NonlinearProfile> profile;
        /// Empty updates all components. A subset solves the principal
        /// linear system with all other means frozen, including through PP.
        /// This never changes the separately configured convergence selection.
        std::vector<index> updateComponents;
        /// Called synchronously after a completed nonlinear correction is
        /// measured. It must not enter unrelated MPI collectives. The observer
        /// receives copied scalar/vector data and may buffer it for a safe
        /// frontend flush boundary.
        std::function<void(const NonlinearProgress &)> progress;
        /// A native spatial group requests local (-minimum, maximum)
        /// pairs. The controller publishes ordinary (minimum, maximum)
        /// pairs after all local sessions have sampled their state.
        /// All ranks of the domain must install the same cadence.
        std::function<std::vector<real>(index, bool)> measureStateBounds;
        /// Return local integrals in the prepared zone order. The group sums them.
        std::function<std::vector<BoundaryFluxIntegral>(index, bool)> measureBoundaryFluxes;
        /// Optional live setup publication. Iterate updates it before the
        /// progress observer, so checkpoint/console/CSV see one state source.
        /// Shared ownership also covers externally phased prepared sessions;
        /// dropping the caller's control object must not invalidate publication.
        std::shared_ptr<NonlinearSolveState> state;
        /// Called at a restart-safe boundary after the current correction (or
        /// at a terminal observation) and after the next pseudo-CFL is
        /// published. It may synchronously serialize the supplied small state.
        std::function<void(const NonlinearSolveState &)> quiescent;
        /// Continue from the live/restored `state` rather than initializing a
        /// new residual reference and iteration cursor.
        bool resume = false;
        /// Internal correction followed by an RHS consumer on the same bound stream.
        bool queuedPublication = false;
        index iterationOrdinal = 0;
        /// Optional diagnostic of the reconstruction used by the observed residual.
        std::function<std::pair<index, real>()> measureReconstructionPositivity;
        /// Component-wise maxima observed in earlier stages of this step attempt.
        std::vector<real> precedingStageResidualMax;
    };
    template <class Norms>
    struct BasicNonlinearIterationReport
    {
        bool converged = false;
        index iterations = 0, linearIterations = 0, rhsLimited = 0, incrementLimited = 0;
        index multigridCycles = 0;
        std::vector<index> levelCorrections;
        /// All component norms remain visible even for a selected-component
        /// stop. Reference may be a running maximum; initial never changes.
        Norms initialResidual{}, referenceResidual{}, residual{};
        real residualTargetRatio = 0;
        real minimumRHSAlpha = 1, minimumIncrementAlpha = 1, pseudoCFL = 0;
        /// Final equation evaluation's reconstruction, not an observation
        /// workspace or a sum/max over every inner reconstruction evaluation.
        int reconstructionIterations = 0;
        real reconstructionRelativeUpdate = 0;
        bool reconstructionUpdateMeasured = false;
        Linear::LinearIterationReport lastLinear;
        std::vector<real> stateBounds;
        std::vector<BoundaryFluxIntegral> boundaryFluxes;
        std::array<real, 2> algebraicRateRMS{}, algebraicRateMaxima{};
    };
    using NonlinearIterationReport = BasicNonlinearIterationReport<std::vector<real>>;
    /// CPU whole-equation stage adapter over the shared nonlinear iteration
    /// policy, equation FV and coupled linear driver. The explicit residual
    /// selection is resolved by the equation frontend; it cannot silently use
    /// the historical flow5 defaults for a larger system. Every component's
    /// norm is reported. Storage grouping/layout may differ between operands.
    ///
    /// The equation profile matches Workspace: no Roe fallback.
    /// Polynomial FAS uses CorrectOnce as its bounded smoother. A capped finite solve
    /// remains unconverged and leaves acceptance to the time orchestrator.
    /// Callers serialize bound state/workspace/engine access, coordinate all
    /// domain ranks and keep owners on the setup through worker joins.
    /// Move-only session; explicit pMG aliases share exclusion tickets.
    /// Each execution call locks the bound stream's actual runtime and rejects
    /// closed/expired execution. No EagerEngine object address is retained.
    /// Optional local-phase failures follow the flow5 adapter's same policy:
    /// off mode aborts; candidate acceptance and solve-entry remain coordinated.
    class NonlinearSolver
    {
        friend class NonlinearPreparation;
        struct Data;
        std::shared_ptr<Data> _data;
        std::weak_ptr<const Runtime::SessionAccess::Ticket> _nestedSession;
        explicit NonlinearSolver(std::shared_ptr<Data> data) : _data(std::move(data)) {}
        DomainLinearRows PrepareCorrectionRows(EquationDofs &state, const EquationDofs &source,
                                               real mass, real rhsScale, real time, int stage,
                                               NonlinearSolveControl control, OptionalRef<const EquationDofs> cachedRate,
                                               OptionalRef<const Runtime::Array<real>> sourceDerivative,
                                               NonlinearIterationReport &work, bool grouped = false);
        std::pair<index, real> ApplyCorrectionImpl(EquationDofs &state, const EquationDofs &increment, real scale, const std::vector<index> &components, real time, bool queuedPublication = false);
        NonlinearSession Start(EquationDofs &state, const EquationDofs &source,
                               real mass, real rhsScale, real time, int stage,
                               NonlinearSolveControl control,
                               const NonlinearSolveSetup &setup);

    public:
        NonlinearSolver(const NonlinearSolver &) = delete;
        NonlinearSolver &operator=(const NonlinearSolver &) = delete;
        NonlinearSolver(NonlinearSolver &&) noexcept = default;
        NonlinearSolver &operator=(NonlinearSolver &&) noexcept = default;
        /// Explicit internal hierarchy alias; ordinary session copies are forbidden.
        NonlinearSolver RetainForMultigrid() const { return NonlinearSolver(_data); }
        Runtime::SessionAccess::Lease ReserveForMultigrid();
        NonlinearSolver(const FiniteVolume &discrete, EquationDofs &state,
                        std::shared_ptr<FiniteVolume::ReconstructionState> reconstruction,
                        std::shared_ptr<FiniteVolume::Workspace> workspace,
                        Runtime::EagerEngine &engine, Runtime::ExecutionStream stream, const DomainSettings &settings,
                        const Algebra::ComponentSelection &residualSelection,
                        std::optional<Physics::Chemistry::ChemicalWorkerPool> workers = std::nullopt,
                        std::shared_ptr<const real> pressureGauge = {});
        /// Solver-orchestration constructor. Retains the complete domain
        /// execution owner so stream/runtime/worker resources outlive every
        /// operation record and any hierarchy alias.
        NonlinearSolver(const FiniteVolume &discrete, EquationDofs &state,
                        std::shared_ptr<FiniteVolume::ReconstructionState> reconstruction,
                        std::shared_ptr<FiniteVolume::Workspace> workspace,
                        DomainExecutionContext context, const DomainSettings &settings,
                        const Algebra::ComponentSelection &residualSelection,
                        std::shared_ptr<const real> pressureGauge = {});
        /// Finest domain's fixed pressure target, reusable on same-volume pMG levels.
        /// Controller stop boundary for pending fixed-work stage updates.
        void ObservePendingChecks() const;
        std::shared_ptr<const real> PressureGauge() const;
        NonlinearIterationReport Solve(EquationDofs &state, const EquationDofs &source, real mass, real rhsScale, real time,
                                       int stage = 0, NonlinearSolveControl control = {});
        /// Prepare one externally phased finest nonlinear solve. The returned
        /// session retains this solver's exclusion ticket and all borrowed
        /// numerical owners until coordinated completion.
        /// Prepare this solver's configured single-stage session. The caller can
        /// drive its iterations and observe the residual at the same point as Solve.
        NonlinearSession PrepareSolve(EquationDofs &state, const EquationDofs &source,
                                      real mass, real rhsScale, real time, int stage,
                                      NonlinearSolveControl control);
        NonlinearSession PrepareSolve(
            const NonlinearSolveSetup &setup, EquationDofs &state,
            const EquationDofs &source, real mass, real rhsScale, real time,
            int stage = 0, NonlinearSolveControl control = {});
        /// One bounded correction retaining split allocation/layout and
        /// EOS/source/PP dispatch. No nested solve.
        NonlinearIterationReport CorrectOnce(EquationDofs &state, const EquationDofs &source, real mass, real rhsScale, real time,
                                             int stage = 0, NonlinearSolveControl control = {},
                                             OptionalRef<const EquationDofs> cachedRate = {},
                                             OptionalRef<const Runtime::Array<real>> sourceDerivative = {});
        /// The group controller supplies a method rate or has already
        /// evaluated this smoother's raw spatial residual on the current state.
        /// Held rows still provide physical means for interface donors.
        DomainLinearRows PrepareGroupCorrection(EquationDofs &state, const EquationDofs &source,
                                                real mass, real rhsScale, real time, int stage,
                                                NonlinearSolveControl control, OptionalRef<const EquationDofs> rate,
                                                OptionalRef<const Runtime::Array<real>> sourceDerivative,
                                                NonlinearIterationReport &total, bool correcting);
        DomainLinearRows HeldRows(EquationDofs &, real rhsScale);
        DomainLinearRows ProlongationRows(EquationDofs &, real damping, const std::vector<index> &components,
                                          real time, NonlinearIterationReport &);
        /// Raw level operators share the ordinary spatial batch. Preserve the
        /// unscaled residual for a smoother that has no cached physical rate.
        SpatialResidual LevelRows(SpatialLease &, EquationDofs &, real time, bool smoother,
                                  OptionalRef<Runtime::Array<real>> derivative);
        void FinishLevel(SpatialLease &, EquationDofs &, real time, OptionalRef<EquationDofs> value,
                         OptionalRef<EquationDofs> rate, real mass, real rhsScale);
        /// Evaluate dU/dt with aux preparation before reconstruction/RHS and
        /// retain that publication for a subsequent cached CorrectOnce.
        /// Pointwise volume normalization writes owned values only. State/rate
        /// must be distinct; caller coordinates state/time/cache usage on ranks.
        /// Normalize an already evaluated integrated residual into a method-owned stage rate.
        void StoreSpatialRate(const EquationDofs &residual, EquationDofs &rate) const;
        /// Submit the spatial rate and retain its workspace until the controller observes it.
        std::function<void()> SubmitRate(EquationDofs &state, EquationDofs &rate, real time, OptionalRef<Runtime::Array<real>> derivative = {});
        /// DITR supplies its stage and update ordinal. The callback retires shared
        /// scratch. The domain calls ObservePendingChecks at the group stop.
        std::function<void()> SubmitCoupledRate(EquationDofs &state, EquationDofs &rate, real time, OptionalRef<Runtime::Array<real>> derivative, int stage, index iteration);
        void EvaluateRate(EquationDofs &state, EquationDofs &rate, real time, OptionalRef<Runtime::Array<real>> derivative = {});
        /// Allocate a caller-owned integrated quadrature source derivative for one retained rate.
        std::optional<Runtime::Array<real>> BuildSourceDerivative(const EquationDofs &state) const;
        /// Observe rank-local volume-weighted L1/L2-squared contributions and
        /// final volume for a method's stopping residual. Optional reference
        /// subtracts a same-space rate for FAS. Uses the solver's managed
        /// backend operator; domain MPI reduction remains with the controller.
        std::vector<real> MeasureRateNorm(const EquationDofs &rate, int normOrder,
                                          OptionalRef<const EquationDofs> reference = {}, OptionalRef<const EquationDofs> rawACMRate = {}) const;
        /// Borrow solver-owned spatial rows for a controller-driven stage.
        /// Finish after shared halo and spatial submission. With a value
        /// output, form a FAS equation and preserve the measured rate.
        SpatialResidual SpatialRows(SpatialLease &, EquationDofs &, real time, OptionalRef<Runtime::Array<real>>,
                                    int stage = -1, index iteration = 0);
        void FinishSpatialRows(SpatialLease &, EquationDofs &, real time, EquationDofs &rate,
                               OptionalRef<EquationDofs> value = {}, real mass = 0, real rhsScale = 1);
        /// Fill local rate statistics. The returned reader only checks
        /// kernel status and consumes the value published by the coordinator.
        std::function<std::vector<real>()> ProduceRateNorm(const EquationDofs &, int normOrder,
                                                           std::shared_ptr<LocalNorm> &output, int slot = 0,
                                                           OptionalRef<const EquationDofs> reference = {},
                                                           OptionalRef<const EquationDofs> rawACMRate = {}) const;
        /// Queue the domain sum along with its local producer. Distinct slots
        /// allow DITR to submit both stage constraints before host observation.
        std::function<std::vector<real>()> SubmitGlobalRateNorm(const EquationDofs &, int normOrder, int slot = 0,
                                                                OptionalRef<const EquationDofs> reference = {}, OptionalRef<const EquationDofs> rawACMRate = {}) const;
        /// Frozen auxiliary publication from the last rate/operator evaluation.
        /// A subsequent cached correction preserves it; after a mean update it
        /// describes the previous linearization, not the updated state. Read-only
        /// diagnostics may inspect its buffers/generations after joining work.
        AuxiliaryValues PreparedAuxValues() const;
        /// Same normalized stage operator as the field adapter, without
        /// changing owned means. Polynomial FAS uses this same operator.
        /// Optional rate follows the field adapter's distinct-output contract.
        void EvaluateEquation(EquationDofs &state, EquationDofs &value, real mass, real rhsScale, real time,
                              OptionalRef<EquationDofs> rate = {}, OptionalRef<Runtime::Array<real>> derivative = {});
        /// Caller agrees scale/selection and releases conflicting views before
        /// entry. Candidate EOS/raw-species checks precede any state mutation.
        /// With PP enabled, use Euler relaxed/common increment compression,
        /// final energy repair and transported mean-species repair. A repair
        /// which would alter a frozen component rejects instead of unfreezing.
        /// RANS always applies its Euler exponential scalar update and final
        /// model bounds after the optional common compression. Old RANS means
        /// must be admissible, and nonfinite corrections are never repaired.
        std::pair<index, real> ApplyCorrection(EquationDofs &state, const EquationDofs &correction, real scale = 1,
                                               const std::vector<index> &updateComponents = {}, real time = 0);
        std::pair<int, real> ReconstructionStats() const;
        void UpdateImplicitSettings(const ImplicitSettings &settings);
        LinearWork Work() const;
        const NonlinearSolveState &State() const;
        /// Check the solver's normalized component selection without changing
        /// the live cursor. Exact restarts call this before publishing means.
        void ValidateRestoreState(const NonlinearSolveState &state) const;
        void RestoreState(const NonlinearSolveState &state);
        /// Bind the shared live setup to an outer nonlinear policy such as
        /// pMG, applying the same new-attempt versus resume semantics as Solve.
        void BindControllerState(NonlinearSolveControl &control);
        Json StateJson() const { return State().ToJson(); }
        bool ReconstructionConverged() const;
        real ReconstructionTolerance() const;
    };
}
