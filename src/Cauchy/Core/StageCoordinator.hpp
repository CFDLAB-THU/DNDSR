#pragma once

#include "DNDS/Core/OptionalRef.hpp"

#include "Cauchy/Core/Domain.hpp"
#include "Cauchy/Discretization/SpatialBatch.hpp"

namespace DNDS::Cauchy
{
    class UpdatePolicy;
    struct UpdatePolicyDescriptor;
    /// Own the physical stage cursor and the agreements between stages.
    /// Slots follow simulation order even on a control-only rank. Always
    /// reload the domain from its slot after a solve that may redistribute.
    /// The standalone API enters the same controller with a single slot.
    class StageCoordinator
    {
        using Slots = std::vector<std::unique_ptr<Domain>>;
        OptionalRef<const Slots> _domains;
        OptionalRef<Domain> _single;
        std::optional<SpatialBatch> _standalone;
        // Borrow the slot, so a replaced plan is visible on the next stage.
        OptionalRef<const std::unique_ptr<SpatialBatch>> _batch;
        const NumericalReductions &_control;
        MPI_Comm _comm;
        int _root = 0;
        bool _ssprk = false;

        size_t Size() const { return _domains ? _domains->size() : 1; }
        OptionalRef<Domain> At(size_t i) const
        {
            if (!_domains)
                return _single;
            const auto &slot = (*_domains)[i];
            return slot ? OptionalRef<Domain>(*slot) : nullptr;
        }
        SpatialBatch &Spatial() { return _batch ? **_batch : *_standalone; }
        template <class F>
        void Visit(F &&f) const
        {
            for (size_t i = 0; i < Size(); ++i)
                if (auto domain = At(i))
                    f(i, *domain);
        }
        StepResult Agree(StepResult local, const char *phase) const;
        bool Pending() const;
        /// A method-owned rate exists only on participating slots requiring
        /// evaluation. Its storage remains pinned by the current trial.
        using Rates = std::vector<OptionalRef<EquationDofs>>;
        void EvaluateRates(const Rates &rates, bool initial);
        enum class RatePoint
        {
            Initial,
            Completed,
            BeforeTransfer
        };
        StepResult CheckRates(const Rates &rates, RatePoint point);

    public:
        /// Local admission before creating a standalone schedule or reserving
        /// a commit. Simulation owns every grouped implicit correction.
        static void RequireStandaloneStep(const Domain &);
        explicit StageCoordinator(Domain &);
        StageCoordinator(const Slots &, const std::unique_ptr<SpatialBatch> &,
                         const NumericalReductions &, MPI_Comm, int root, const TimeSettings &);
        /// Standalone convenience. Reserve the same leases as Simulation,
        /// then publish only once readiness has been agreed.
        static void CommitStandalone(Domain &);
        /// Idle-domain recomputation for the public debug API. The stage
        /// loop evaluates multiple domains through SpatialBatch instead.
        static const EquationDofs &ResidualSingle(Domain &);
        /// Check on the accepted support before moving IBM remaps the rate.
        /// The mapped rate must not be checked a second time on new volumes.
        StepResult CheckBeforeTransfer(EquationDofs &rate);
        StepResult Begin(real dt);
        /// Describe the stage, bind any changed support and admit the seeds
        /// for all participating slots before numerical work starts.
        DomainStageGroup PrepareGroup();
        StepResult Explicit();
        StepResult Complete(bool implicit);

        /// Both hooks belong to the outer simulation. They receive the
        /// entire ready group. No domain can invoke a network operation
        /// by returning an operand or registering an implicit callback.
        template <class PrimeInterfaces, class SolveGroup>
        StepResult Run(real dt, uint64_t &trial, PrimeInterfaces prime, SolveGroup solve)
        {
            if (auto result = Begin(dt); !result)
                return result;
            if (auto first = At(0))
                trial = first->TrialIdentifier();
            if (!_single)
                MPI_Bcast(&trial, 1, MPI_UINT64_T, _root, _comm);
            while (Pending())
            {
                const auto description = PrepareGroup();
                prime(description);
                if (description.implicit)
                {
                    std::vector<std::optional<NonlinearSession>> sessions(Size());
                    Visit([&](size_t i, Domain &domain)
                          {
                        sessions[i] = domain.PrepareGroupSolve();
                        DNDS_check_throw_info(sessions[i], "implicit group has no solve record"); });
                    if (solve(sessions, description))
                        return StepResult::Interrupted();
                    StepResult local;
                    Visit([&](size_t i, Domain &domain)
                          {
                        if (auto state = domain.FinishGroupSolve(*sessions[i]); !state)
                            local = std::move(state); });
                    if (auto outcome = Agree(std::move(local), "nonlinear group completion"); !outcome)
                        return outcome;
                }
                else if (auto result = Explicit(); !result)
                    return result;
                if (auto result = Complete(description.implicit); !result)
                    return result;
            }
            return {};
        }

        /// A language frontend may supply a different implementation of
        /// the configured policy. Native group admission still verifies its
        /// descriptor, and all rate, retry and publication phases stay shared.
        using PolicyAdapter = std::function<std::shared_ptr<const UpdatePolicy>(const UpdatePolicyDescriptor &)>;
        StepResult PrepareStandalone(real dt, const PolicyAdapter &adapt = {});
    };
}
