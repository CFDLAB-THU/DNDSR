#pragma once

#include "Cauchy/Implicit/NonlinearSolver.hpp"

namespace DNDS::Multigrid
{
    enum class FASOperation;
}

namespace DNDS::Cauchy
{
    struct NonlinearSolveSetup;
    class SpatialBatch;
    class CorrectionBatch;
    /// One common traversal. A nonmember has no level storage for that slot.
    class PolynomialBatch final
    {
        std::vector<index> down, up;
        bool _checked;

    public:
        explicit PolynomialBatch(const SimulationConfig &);
        index Depth() const { return index(down.size()) - 1; }
        using Smoother = std::function<void(const std::vector<DomainLinearRows> &, index)>;
        void Execute(const std::vector<DomainLinearRows> &, const std::vector<index> &, SpatialBatch &, CorrectionBatch &,
                     const Smoother &) const;
    };
    class DomainExecutionContext;
    /// Same-cell FAS hierarchy: high-order VR -> direct-gradient O2 -> first
    /// order convection. All levels retain viscous gradients/physical BCs.
    /// Normalized state, residual and correction maps are identity on means.
    /// Different meshes/coarsening belong to a different transfer adapter.
    /// Logical equation states support full or selected-component principal-
    /// system cycles through the same hierarchy and FAS recursion.
    /// Unselected means remain frozen; all finest residuals stay observable.
    /// Static Cartesian holes retain their state/reference bytes at every
    /// level. Their residuals and prolonged corrections are neutral and never
    /// participate in arithmetic or frozen-component checks.
    /// Fine state/workspace remain bound. The hierarchy retains a copy of the
    /// finest solver's shared implementation; its original facade may move or
    /// expire. Each cycle reserves that session explicitly; original solver
    /// calls reject while the hierarchy uses it. The hierarchy is move-only.
    /// Its solvers lock the weak runtime at operation entry. Caller owns physical
    /// trial rollback and still coordinates rank schedules.
    class PolynomialMultigrid
    {
        struct Data;
        std::shared_ptr<Data> _data;
        friend class NonlinearPreparation;
        explicit PolynomialMultigrid(std::shared_ptr<Data> data) : _data(std::move(data)) {}

    public:
        PolynomialMultigrid(const PolynomialMultigrid &) = delete;
        PolynomialMultigrid &operator=(const PolynomialMultigrid &) = delete;
        PolynomialMultigrid(PolynomialMultigrid &&) noexcept = default;
        PolynomialMultigrid &operator=(PolynomialMultigrid &&) noexcept = default;
        /// Zero-based coarse-level controls, also usable to reproduce a level
        /// operator independently. Level 0 uses direct-gradient O2 convection;
        /// subsequent levels use mean convection with the same gradients for
        /// diffusion and sources. No mesh/state ownership is changed.
        static DomainSettings CoarseSettings(const DomainSettings &fine, index level);
        /// Use the fine plan's retained geometry and exact solid publication
        /// at every polynomial level. No separate mesh owner can drift from it.
        PolynomialMultigrid(const FiniteVolume &fine, EquationDofs &state,
                            NonlinearSolver &fineSolver, Runtime::EagerEngine &engine, Runtime::ExecutionStream stream,
                            const DomainSettings &settings, std::optional<Physics::Chemistry::ChemicalWorkerPool> workers = std::nullopt);
        PolynomialMultigrid(const FiniteVolume &fine, EquationDofs &state, NonlinearSolver &fineSolver,
                            DomainExecutionContext context, const DomainSettings &settings);
        /// Preserve each physical allocation's layout and every block's
        /// component map on all levels; no packing. Coarse operators retain
        /// the same immutable equation and worker pool.
        PolynomialMultigrid(ssp<Geom::UnstructuredMesh> mesh, const FiniteVolume &fine, EquationDofs &state,
                            NonlinearSolver &fineSolver, Runtime::EagerEngine &engine, Runtime::ExecutionStream stream,
                            const DomainSettings &settings, std::optional<Physics::Chemistry::ChemicalWorkerPool> workers = std::nullopt);
        /// Orchestration constructor retaining the domain execution owner.
        PolynomialMultigrid(ssp<Geom::UnstructuredMesh> mesh, const FiniteVolume &fine,
                            EquationDofs &state, NonlinearSolver &fineSolver,
                            DomainExecutionContext context,
                            const DomainSettings &settings);
        /// Accept only the original finest uncompressed equation, never the
        /// coarse FAS forcing. Caps return unconverged. Coarse levels have no
        /// mutable VR warm guesses; they are reset by restriction every cycle.
        NonlinearIterationReport Solve(const EquationDofs &source, real mass, real rhsScale, real time, int stage = 0,
                                       NonlinearSolveControl control = {});
        /// Prepared finest nonlinear session for simulation-level domain
        /// coordination. Coarse cycles remain bounded corrections inside each
        /// named update and never own the outer iteration cursor.
        NonlinearSession PrepareSolve(
            const NonlinearSolveSetup &setup, const EquationDofs &source,
            real mass, real rhsScale, real time, int stage = 0,
            NonlinearSolveControl control = {});
        /// One finest update, with bounded CorrectOnce smoothing at each level.
        /// No convergence loop/reference reset; pseudoCFL comes from the caller.
        /// Other-stage inputs in source must remain frozen throughout the cycle.
        /// Optional rate is the caller's already evaluated finest dU/dt, as in
        /// CorrectOnce. Caller guarantees current owned means/time/stage and
        /// reconstruction provenance. It is consumed only by the first finest
        /// smoother; further corrections evaluate their updated states normally.
        DomainLinearRows PrepareVisit(const EquationDofs &source, real mass, real scale, real time, int stage,
                                      const EquationDofs &rate, OptionalRef<const Runtime::Array<real>> derivative,
                                      NonlinearIterationReport &total, bool correcting);
        NonlinearIterationReport ApplyCycle(const EquationDofs &source, real mass, real rhsScale, real time,
                                            int stage = 0, real pseudoCFL = 0,
                                            OptionalRef<const EquationDofs> rate = {}, OptionalRef<const Runtime::Array<real>> derivative = {});
        /// Number of edges below the finest level, fixed at hierarchy setup.
        index CoarseLevelCount() const;
        /// Refresh inherited linear limits without replacing the level matrices.
        void UpdateLinearLimits(const ImplicitSettings &fine);
        /// Apply one caller-ordered traversal with the configured per-level smoothers.
        /// All domain ranks supply the same steps and frozen stage source.
        NonlinearIterationReport ApplySchedule(const std::vector<Multigrid::FASOperation> &steps,
                                               const EquationDofs &source, real mass, real rhsScale,
                                               real time, int stage = 0, real pseudoCFL = 0);
        /// Frozen stage trace shared with coarse levels after checking their
        /// canonical boundary quadrature order. Local alias binding only; no MPI.
        void SetBoundaryInputs(const BoundaryInputs &input);
        /// Retain an ordered internal packet-binding operation for a prepared
        /// domain solve. Invoked only before the next finest evaluation, while
        /// no coarse cycle executes. This changes packet handles, not payloads;
        /// ordinary external callers use the guarded SetBoundaryInputs method.
        std::function<void(const BoundaryInputs &)> PrepareBoundaryInputBinding() const;
        /// Reserved DoF payload bytes and peak simultaneous borrowed slots.
        /// Excludes persistent state/source/reference and reconstruction storage.
        std::pair<size_t, index> ScratchPoolStatistics() const;
    };
}
