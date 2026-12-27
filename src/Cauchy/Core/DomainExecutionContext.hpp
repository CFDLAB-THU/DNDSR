#pragma once

#include "Cauchy/Core/RankExecution.hpp"
#include "Cauchy/Physics/PhysicsResources.hpp"

#include <memory>
#include <functional>
#include <optional>

namespace DNDS::Runtime
{
    class CommunicationContext;
    class NCCLTransferProvider;
}

namespace DNDS::Cauchy
{
    struct BoundaryInputs;
    /// One externally posted interface publication acquired by spatial FV
    /// evaluations. `publish` runs on the compute lane after `completion` and
    /// installs the newly ready boundary packet. The callback must be rank-local
    /// and retain all operand owners; it must not enter MPI or capture a facade
    /// whose lifetime is only implied by the surrounding controller stack.
    struct QueuedEvaluationDependency
    {
        Runtime::StreamEvent completion;
        std::function<void()> publish;
        std::shared_ptr<void> owner;
        /// Controller-side snapshot when acquired, not a completion query.
        /// False permits reuse of caches already tied to this publication;
        /// true requires the consumer to import the event before binding it.
        bool publicationPending = true;
        /// Optional stable receiver payload handles for this round, available
        /// at controller submission. They retain a one-round publication slot;
        /// import completion and run publish before using its provenance.
        /// Unlike the legacy deferred binding callback, this permits array
        /// access reservations before transfer/mapping actually completes.
        std::shared_ptr<const BoundaryInputs> incoming;
    };
    struct ExecutionSettings;
    class IterationChecks;

    /// Domain-specific publication, checks and chemistry capacity. Domains in
    /// one simulation share the rank execution resources. Standalone callers
    /// get an isolated owner. Release the last handle on the controller thread.
    /// Dependency callbacks must not retain the context they are attached to.
    class DomainExecutionContext
    {
        struct Data;
        std::shared_ptr<Data> _data;

    public:
        DomainExecutionContext() = default;
        DomainExecutionContext(const ExecutionSettings &settings,
                               std::optional<Physics::Chemistry::ChemicalWorkerPool> workers = {},
                               std::shared_ptr<RankExecution> rank = {});
        const std::shared_ptr<RankExecution> &Rank() const;

        /// @brief Whether this handle retains a resolved execution context.
        [[nodiscard]] explicit operator bool() const { return bool(_data); }
        /// @brief Owning eager engine. Callers submit only on retained streams.
        Runtime::EagerEngine &Engine() const;
        /// @brief Domain compute stream, retained by this context.
        const Runtime::ExecutionStream &ComputeStream() const;
        /// @brief Communication/progress lane. A backend may map its native
        /// transport here; CPU MPI uses it for checked access ordering while
        /// controller progress remains explicit.
        const Runtime::ExecutionStream &CommunicationStream() const;
        /// Collective setup shared by every stage and pMG level of this domain.
        std::shared_ptr<Runtime::CommunicationContext> ReductionContext(const std::shared_ptr<Runtime::CommunicationContext> &parent) const;
        const Runtime::ExecutionStream &ReductionStream() const;
        std::shared_ptr<IterationChecks> NonlinearChecks() const;
        std::shared_ptr<Runtime::NCCLTransferProvider> ReductionProvider() const;
        /// @brief Optional shared chemistry worker capacity.
        const std::optional<Physics::Chemistry::ChemicalWorkerPool> &ChemicalWorkers() const;
        /// Explicit controller boundary for all lanes on this simulation rank.
        void Synchronize() const;
        /// Install the latest interface publication for spatial evaluations.
        /// Reconstruction-only donor preparation deliberately does not consume
        /// this slot. Registration imports controller-side progress as well as
        /// the event, so a worker waiting on a different runtime cannot starve
        /// that runtime's FUNNELED MPI progress. Call on the controller thread.
        void SetEvaluationDependency(QueuedEvaluationDependency dependency) const;
        /// Retain the latest publication for each evaluation, including nested
        /// finest pMG and corrected DITR rate evaluations. Publication is
        /// idempotent; the policy alone decides when donors are republished.
        std::optional<QueuedEvaluationDependency> AcquireEvaluationDependency() const;
        /// Explicit controller barrier for a publication not reached by a
        /// no-op/capped operator path. Already-published records are unchanged;
        /// the record remains available to subsequent spatial evaluations.
        void DrainEvaluationDependency() const;
        /// Stage/step boundary: retire the current publication and remove its
        /// time/slot association before preparing a different mathematical group.
        void ClearEvaluationDependency() const;
    };
}
