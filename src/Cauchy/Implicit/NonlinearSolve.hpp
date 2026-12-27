#pragma once

#include "DNDS/Core/OptionalRef.hpp"

#include "Cauchy/Implicit/UpdatePolicy.hpp"
#include "DNDS/Runtime/Communication/CommunicationContext.hpp"

namespace DNDS::Cauchy
{
    class RankLinearSystem;
    class IndependentLinearSystems;
    class SpatialBatch;
    class NumericalReductions;
    /// Immutable setup values shared by prepared domain solve records. This is
    /// configuration, not a controller: no iteration or operator is executed.
    struct NonlinearSolveSetup
    {
        ImplicitSettings settings;
        EquationSchema schema;
        int rank = 0;
        std::shared_ptr<const UpdatePolicy> policy;

        NonlinearSolveSetup(const ImplicitSettings &settings,
                            EquationSchema schema, int rank,
                            const std::string &policy,
                            const UpdatePolicyRequirements &requirements);
    };

    /// Move-only domain solve record. Numerical owners are pinned through the
    /// callbacks; this record maintains convergence/CFL/report semantics but
    /// never drives an iteration loop. A concrete UpdatePolicy orders calls.
    class NonlinearSession
    {
        friend struct NonlinearSolveGroup;
        friend class Simulation;
        friend class OutputCoordinator;
        /// Borrow the cursor only during the enclosing publication callback.
        const NonlinearSolveState &PublishedState() const;
        /// Prepare writes only the detached controller record. Publish is
        /// used exclusively after all replacements pass common admission.
        void PrepareRebind(NonlinearSession &replacement) const;
        void PublishRebind(NonlinearSession &&replacement) noexcept;
        struct Data;
        std::shared_ptr<Data> _data;
        explicit NonlinearSession(std::shared_ptr<Data> data)
            : _data(std::move(data)) {}

    public:
        NonlinearSession() = default;
        NonlinearSession(const NonlinearSession &) = delete;
        NonlinearSession &operator=(const NonlinearSession &) = delete;
        NonlinearSession(NonlinearSession &&) noexcept = default;
        NonlinearSession &operator=(NonlinearSession &&) noexcept = default;
        static NonlinearSession Prepare(const NonlinearSolveSetup &setup,
                                        int stage, NonlinearProblem problem);
        /// Start one coordinated nonlinear round.
        void BeginIteration();
        /// Execute one policy-named correction. Calls are ordered from zero.
        void AdvanceStage(int coupledStage);
        DomainLinearRows PrepareLinearRows();
        DomainLinearRows PrepareCoupledRows(int coupledStage);
        /// Standalone evaluation. A grouped native solve must instead call
        /// NonlinearSolveGroup::ObserveAll for the packed residual.
        void SubmitObservation();
        void Observe();
        /// Publish this round. `coordinatedTerminal` is agreed by the
        /// simulation over all participating domain sessions.
        void FinishIteration(bool coordinatedTerminal);
        /// Apply runtime-steered implicit controls to an active session at a
        /// collective iteration boundary.
        void UpdateSettings(const ImplicitSettings &settings, bool updatePseudoCFL = false);
        /// Replace numerical callbacks with a newly prepared destination
        /// session, retaining this live controller's cursor, residual bases,
        /// next CFL, report and locally held/converged state. Only legal after
        /// every member of the finest group published the previous iteration.
        void RebindNumerics(NonlinearSession replacement);
        void ValidateRebind(const NonlinearSession &replacement) const;
        [[nodiscard]] bool ObservationBeforeUpdate() const;
        [[nodiscard]] int CoupledStageNumber() const;
        [[nodiscard]] index Iteration() const;
        [[nodiscard]] index NextIteration() const;
        [[nodiscard]] bool LocalTerminal() const;
        [[nodiscard]] bool Complete() const;
        const UpdatePolicy &Policy() const;
        const NonlinearIterationReport &Report() const;
    };

    /**
     * @brief Synchronous borrowed operands for one policy-owned group solve.
     * @details The caller retains sessions until SolveNonlinearGroup returns.
     * Communication retains the existing control communicator without Dup.
     * Interface callbacks post a retained dependency and finish its publication;
     * they are empty for standalone/single-domain solves. Fields and method
     * history stay in their domain owners. None of these helpers loops until
     * convergence: that sequence belongs exclusively to UpdatePolicy::Solve.
     */
    struct NonlinearSolveGroup
    {
        std::vector<std::reference_wrapper<NonlinearSession>> domains;
        OptionalRef<RankLinearSystem> rankLinear;
        OptionalRef<IndependentLinearSystems> independentLinear;
        OptionalRef<SpatialBatch> spatial;
        std::shared_ptr<Runtime::CommunicationContext> communication;
        /// Common prepared policy, also present on ranks with no local domain.
        /// Standalone callers may resolve it from their one local session.
        std::shared_ptr<const UpdatePolicy> policy;
        /// Simulation-wide diagnostic choice, resolved from all configured
        /// domains, never rank-local membership (which could deadlock checks).
        OptionalRef<const NumericalReductions> reductions;
        bool collectiveChecks = false;
        std::function<void(int coupledStage, index iteration)> refreshInterfaces;
        std::function<void()> finishInterfaces;
        /// Apply a shared pressure datum only after every domain has consumed
        /// the residual and finished its correction. Packet import alone must
        /// never mutate the means frozen by a pending spatial evaluation.
        std::function<void()> projectPressure;
        /// Optional collective poll after a correction, before observers
        /// publish its restart cursor. It does not change convergence state.
        std::function<bool()> stopAfterCorrection;
        /// Group-wide quiescent publication, after FinishIteration on every
        /// domain (including locally held ones), before any next BeginIteration.
        /// No stage-rate/halo operation may remain in flight here.
        std::function<void(index iteration, bool terminal)> afterPublication;

        /// Begin one round and validate local cursors. Optional cross-rank
        /// diagnostics obey the Cauchy collective-check master switch.
        index BeginIteration();
        /// Queue each local domain before observing the first.
        void ObserveAll();
        void Correct();
        /// Exchange at this slot's time, correct and publish rates on every
        /// domain, then retire the packet. Round zero only evaluates rates.
        void AdvanceCoupledStage(int coupledStage);
        /// Agree termination, then publish every domain's iteration state.
        bool AgreeTerminal() const;
        bool PublishIteration(bool terminal);
        bool FinishIteration();
        /// Count refreshed, globally converged rounds inside the live cap.
        index ditrConfirmations = 0;
        bool FinishDITRIteration();
        index Iteration() const { return _iteration; }
        bool Interrupted() const { return _interrupted; }
        void RefreshInterfaces(int coupledStage, index iteration) const;
        void FinishInterfaces() const;

    private:
        index _iteration = 0;
        bool _interrupted = false;
        bool _measureHistory = false;
        bool CanObserve() const;
        bool CanCorrect() const;
        bool HasLocalHistory() const;
        void CombineHistory();
        void ApplyLinear(std::optional<int> coupledStage);
        friend void SolveNonlinearGroup(NonlinearSolveGroup &group);
    };

    /// Validate the prepared policy match and dispatch exactly once. This entry
    /// contains no shared nonlinear or coupled-stage iteration loop.
    void SolveNonlinearGroup(NonlinearSolveGroup &group);
    /// Standalone convenience using exactly the same policy with one domain.
    NonlinearIterationReport SolveNonlinear(NonlinearSession &session, OptionalRef<SpatialBatch> observations = {});
    NonlinearIterationReport SolveNonlinear(const NonlinearSolveSetup &setup,
                                            int stage, NonlinearProblem problem);
}
