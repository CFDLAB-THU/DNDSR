#pragma once

#include "DNDS/Core/OptionalRef.hpp"

#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Cauchy/Core/PackedSums.hpp"
#include "Cauchy/Discretization/SpatialPublication.hpp"
#include "DNDS/Runtime/Execution/SessionAccess.hpp"

namespace DNDS::Cauchy
{
    /// Borrowed numerical operands for a single stage slot. The caller pins the
    /// domain, state and scratch through publication. No operation is launched
    /// by constructing a request. An absent domain contributes no request.
    struct SpatialInput
    {
        const FiniteVolume &plan;
        EquationDofs &state;
        FiniteVolume::ReconstructionState &reconstruction;
        FiniteVolume::Workspace &work;
        real time;
    };

    /// A quiescent observation borrows the idle step-start RHS scratch.
    /// The controller resolves finalized mode availability across each slot.
    struct EndpointInput
    {
        SpatialInput input;
        EquationDofs &scratch;
        bool finalized;
        size_t slot = 0;
    };

    /// A prescribed correction reuses the method rate. Only a changed
    /// packet or field invalidates the matching auxiliary publication.
    struct CorrectionInput
    {
        SpatialInput input;
        AuxiliaryValues &values;
        bool stale;
        std::shared_ptr<const QueuedEvaluationDependency> dependency;
        std::function<void()> publish;
    };

    /// Accepted means for a CFL query. Each state alias pins the accepted
    /// rows. A gradient-dependent slot supplies its own raw gradient route.
    struct SpectralInput
    {
        const FiniteVolume &plan;
        EquationDofs state;
        AuxiliaryValues &values;
        OptionalRef<const std::vector<Runtime::TransferBinding>> means;
        OptionalRef<MeanGradients> gradients;
        std::optional<Physics::Chemistry::ChemicalWorkerPool> workers;
        AuxiliaryInputs inputs;
        real time;
        OptionalRef<FiniteVolume::ReconstructionState> reconstruction;
        OptionalRef<const QueuedEvaluationDependency> dependency;
    };
    struct MeanResidual
    {
        const FiniteVolume &plan;
        EquationDofs &state;
        EquationDofs &residual;
        FiniteVolume::MeanWorkspace &workspace;
        real time;
    };

    struct ExplicitResidual
    {
        SpatialInput input;
        EquationDofs &residual;
        DomainExecutionContext &context;
    };

    class LocalNorm;
    using LocalNormSlots = std::array<std::shared_ptr<LocalNorm>, 4>;
    /// Keep the solver session until all queued consumers have left the
    /// workspace. Publication retires first if the step unwinds.
    struct SpatialLease
    {
        Runtime::SessionAccess::Lease session;
        SpatialPublication publication;
    };
    /// Local outputs and retained inputs for one nonlinear RHS. The controller
    /// imports the interface dependency and retains it through submission.
    struct SpatialResidual
    {
        SpatialInput input;
        EquationDofs &residual;
        AuxiliaryValues &auxiliary;
        OptionalRef<Runtime::Array<real>> sourceDerivative;
        SpatialPublication &publication;
        DomainExecutionContext &context;
    };
    /// Controller for one independent spatial phase. The maximum sweep count
    /// and limiter order come from the common configuration, including domains
    /// absent from this rank. Only a domain's own criteria advance its rows.
    /// Standalone FV calls enter with one request and the same scheduler.
    class SpatialBatch
    {
        friend class FiniteVolume;
        std::shared_ptr<Runtime::CommunicationContext> _control;
        std::shared_ptr<Runtime::CommunicationContext> _transfers;
        RankExecution &_rank;
        std::vector<index> _domains;
        size_t _slotCount = 1;
        int _sweeps = 0, _orders = 0;
        int _limiterLayers = -1;
        static int LimiterLayers(const NumericsSettings &);
        bool _lateStations = false;
        static bool LateStations(const DomainSettings &);
        std::vector<bool> _measureSweeps;
        std::unique_ptr<PackedSums> _sweepSums, _residualSums, _rateSums;
        void Combine(PackedSums *, const std::vector<LocalNormSlots> &, size_t width, bool required, std::exception_ptr failure = {});
        bool _ditr;
        bool _hasAlgebraicRates = false;

        struct Request
        {
            SpatialInput input;
            OptionalRef<EquationDofs> residual{};
            OptionalRef<AuxiliaryValues> auxiliary{};
            OptionalRef<const QueuedEvaluationDependency> dependency{};
            OptionalRef<Runtime::Array<real>> sourceDerivative{};
            std::function<void()> submitResidualConsumer{};
            OptionalRef<SpatialPublication> publication{};
            bool seedSweep = false;
            FiniteVolume::SpatialPurpose purpose = FiniteVolume::SpatialPurpose::Solver;
        };
        /// Normal execution can tune the two checks separately. Restore uses
        /// the checked placement context for both, even on idle ranks.
        struct Admission
        {
            const Runtime::CommunicationContext &local;
            const Runtime::CommunicationContext &transfers = local;
        };
        std::vector<Request> DonorRequests(const std::vector<SpatialInput> &) const;
        static void Run(Admission checks, Runtime::EagerEngine &engine,
                        const Runtime::ExecutionStream &compute, const Runtime::ExecutionStream &communication,
                        const std::vector<Request> &requests, int sweepCount, int limiterOrder, bool samplingOnly,
                        OptionalRef<SpatialBatch> batch = {}, bool asynchronous = false, OptionalRef<const std::vector<index>> explicitSlots = {});

    public:
        /// Sampling refreshes the means and finalized coefficients without
        /// changing the stored reconstruction. Reconstruction uses the previous
        /// packet and publishes new coefficients before interface sampling.
        void PrepareDonors(const std::vector<SpatialInput> &, bool reconstruct);
        /// Archive predictors use the stored warm coefficients directly.
        /// Exchange every slot's restored fields before sampling the predictor.
        void ExchangeRestoredFields(const Runtime::CommunicationContext &checked,
                                    const std::vector<std::vector<Runtime::TransferBinding>> &bindings);
        /// Subsequent traces reconstruct into private state. Reject a failed
        /// restore collectively without changing the live stepping policy.
        void PrepareRestoredDonors(const Runtime::CommunicationContext &checked, const std::vector<SpatialInput> &);
        /// Resolve table layout once, in simulation order including nonmembers.
        SpatialBatch(std::shared_ptr<Runtime::CommunicationContext>, RankExecution &, const DomainPlacement &,
                     const SimulationConfig &, std::vector<index> components);
        /// Single-slot queries need the lanes and admission policy only.
        SpatialBatch(RankExecution &, const FiniteVolume &);
        /// One-domain driver for the public standalone stepping API.
        SpatialBatch(RankExecution &, const FiniteVolume &, index components, const TimeSettings &);
        size_t SlotCount() const { return _slotCount; }
        const std::vector<index> &LocalSlots() const { return _domains; }
        MPI_Comm ControlCommunicator() const { return _control->Communicator(); }
        /// A policy-selected phase boundary for the entire simulation.
        /// Include ranks without a slot. The body may only prepare local
        /// operands and must not submit work to any distributed provider.
        template <class F>
        void AdmitLocal(F &&prepare, const char *message) const
        {
            _control->LocalStage(std::forward<F>(prepare), message);
        }
        /// All ranks enter, including those with no stale local traces.
        /// The caller agrees whether any requested slot needs a private
        /// reconstruction, using the same flags that select stale traces.
        /// No reconstruction sweep is requested at this observation point.
        void ObserveBoundaries(const std::vector<EndpointInput> &, bool prepareWarm);
        bool HasAlgebraicRates() const { return _hasAlgebraicRates; }
        bool DITR() const { return _ditr; }
        /// Publish the accepted spectral sums without touching VR state.
        void PrepareSpectral(std::vector<SpectralInput> &);
        /// Collect all stale correction means before consuming any of
        /// their ghosts. Standalone entry points pass a single request.
        static void PrepareCorrections(const Runtime::CommunicationContext &, Runtime::EagerEngine &,
                                       const Runtime::ExecutionStream &, const Runtime::ExecutionStream &, const std::vector<CorrectionInput> &);

    private:
        static void RunSpectral(const Runtime::CommunicationContext &, Runtime::EagerEngine &,
                                const Runtime::ExecutionStream &, const Runtime::ExecutionStream &, std::vector<SpectralInput> &);

    public:
        /// Low-order positivity probes do not need modal sweeps.
        void EvaluateMeans(const std::vector<MeanResidual> &);
        /// Exactly one frozen-neighbor step on each modal slot in the subset.
        void Seed(const std::vector<std::pair<index, SpatialInput>> &);
        /// Synchronous SSPRK publication across all participating domains.
        void EvaluateExplicit(const std::vector<ExplicitResidual> &);
        void EvaluateResiduals(const std::vector<SpatialResidual> &);
        /// A polynomial level may have no rows on this rank. Explicit
        /// simulation slots keep sparse sweep observations in the right order.
        void EvaluateLevel(const std::vector<SpatialResidual> &, const std::vector<index> &slots, index level);
        /// Optional slots for startup, explicit DIRK and capped stage checks.
        void CombineRateChecks(const std::vector<LocalNormSlots> &);
        void CombineResiduals(const std::vector<LocalNormSlots> &, std::exception_ptr failure = {});
    };
}
