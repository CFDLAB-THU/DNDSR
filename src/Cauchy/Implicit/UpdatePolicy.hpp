#pragma once

#include "Cauchy/Implicit/NonlinearSolver.hpp"
#include "Cauchy/Implicit/NonlinearIteration.hpp"

namespace DNDS::Cauchy
{
    struct NonlinearSolveGroup;
    struct DomainLinearRows;
    struct SpatialResidual;
    struct CoupledStageRate;
    class LocalNorm;
    using LocalNormSlots = std::array<std::shared_ptr<LocalNorm>, 4>;
    /// Method-declared contract checked before an update policy is used. A
    /// policy cannot silently change the number/order of coupled unknowns or
    /// observe a residual at another point in the nonlinear iteration.
    struct UpdatePolicyRequirements
    {
        int coupledStages = 1;
        NonlinearDetail::ResidualObservation observation =
            NonlinearDetail::ResidualObservation::BeforeUpdate;
        bool methodStoppingResidual = false;
    };

    struct UpdatePolicyDescriptor
    {
        std::string name;
        int coupledStages = 1;
        NonlinearDetail::ResidualObservation observation =
            NonlinearDetail::ResidualObservation::BeforeUpdate;
        bool methodStoppingResidual = false;
        int schemaVersion = 1;
        /// Custom policies must use the group's correction helpers to opt in.
        bool supportsRankLinear = false;

        void Validate(const UpdatePolicyRequirements &requirements) const;
        Json Metadata() const;
    };

    /// Arithmetic and leases for one solve. The simulation controller
    /// collects residual operands, orders spatial phases and combines local
    /// statistics. Only standalone policies use the single-session evaluate
    /// adapter. A local producer must never submit or wait on network work.
    struct NonlinearProblem
    {
        NonlinearSolveControl control;
        NonlinearIterationReport initial;
        real reconstructionTolerance = 0;
        std::function<void()> evaluate;
        std::function<void(std::vector<real> &)> measure;
        std::function<std::pair<int, real>()> reconstruction;
        /// Perform exactly one named coupled-stage correction and its
        /// method-owned completion. The policy determines invocation order.
        /// If applyCorrection is false, retain the mean but still complete
        /// method-required rate refreshes. A locally converged/capped domain
        /// must participate in later interface rounds until global termination.
        std::function<void(int, NonlinearIterationReport &, bool applyCorrection)> advanceStage;
        /// Optional opaque owner for solver/session exclusion tickets and
        /// method scratch borrowed by callbacks above.
        std::shared_ptr<void> lifetime;
        /// Already reduced stage continuity RMS values, updated by measure.
        /// Single-stage operators leave the second slot zero.
        std::function<std::array<real, 2>()> algebraicRateRMS;
        std::function<DomainLinearRows(NonlinearIterationReport &, bool)> prepareLinear;
        /// DITR prepares one equation on each domain, solves all local rows,
        /// then evaluates the new rates before moving to the other stage.
        std::function<DomainLinearRows(int, NonlinearIterationReport &, bool)> prepareCoupledLinear;
        std::function<void(int, NonlinearIterationReport &, bool)> finishCoupledLinear;
        std::function<SpatialResidual()> spatialInput;
        std::function<void(LocalNormSlots &)> produceNorms;
        /// DITR separates completion of the local correction from rate
        /// evaluation. The controller batches all inputs for one stage
        /// before the method is allowed to consume any refreshed rate.
        std::function<SpatialResidual(int)> rateInput;
        std::function<CoupledStageRate(int)> stageRate;
        /// Custom policies without a spatial operator can supply reports
        /// already available locally. Only these evaluators may run inside
        /// a group without a spatial batch. Never set on an adapter that
        /// computes a global norm, even for a one-rank domain.
        bool localEvaluation = false;
        void Validate(const UpdatePolicyDescriptor &descriptor) const;
    };

    class UpdatePolicy
    {
    public:
        virtual ~UpdatePolicy() = default;
        virtual const UpdatePolicyDescriptor &Descriptor() const = 0;
        /**
         * @brief Execute this policy's complete coordinated nonlinear solve.
         * @details Each concrete policy owns its iteration loop and the order
         * of interface refreshes and domain sweeps. The group supplies shared
         * state/publication helpers, never another loop. One local domain is
         * the same protocol with interface callbacks absent. DITR performs all
         * midpoint updates before refreshing and updating any endpoint.
         */
        virtual void Solve(NonlinearSolveGroup &group) const = 0;
    };

    /// Process-local setup registry. Registration is serialized and intended
    /// for startup/tests, never from a numerical loop. Resolution validates the
    /// method contract before returning a prepared stateless policy.
    class UpdatePolicyRegistry
    {
    public:
        using Factory = std::function<std::unique_ptr<UpdatePolicy>()>;
        static void Register(UpdatePolicyDescriptor descriptor, Factory factory);
        static std::unique_ptr<UpdatePolicy> Resolve(
            const std::string &name,
            const UpdatePolicyRequirements &requirements);
        static std::vector<std::string> Names();
        static bool SupportsRankLinear(const std::string &name, bool ditr);
    };
}
