#pragma once

#include "DNDS/Core/OptionalRef.hpp"

#include "Cauchy/Core/Domain.hpp"
#include "Cauchy/Discretization/ImmersedDiagnostics.hpp"
#include "Cauchy/Interface/InterfaceDiagnostics.hpp"
#include "CFV/Transition/DerivedDataTransfer.hpp"
#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"
#include "Cauchy/Geometry/StaticTreeOverset.hpp"
#include "Cauchy/Geometry/GeometryRedistribution.hpp"

namespace DNDS::Cauchy
{
    class RunControl;
    struct DomainMeshInput;
    class SpatialBatch;
    class IndependentLinearSystems;
    class InterfaceCoupling;
    class RankLinearSystem;
    class ConnectedPressureGauge;
    /// Controller-local elapsed times, measured without added rank/device sync.
    struct DomainSetupTimings
    {
        real meshIngress = 0, meshPreparation = 0, domainSetup = 0;
    };
    /// Coordinated CPU frontend. Only local domains have runtime objects.
    /// Local domain phases run serially on shared ranks and concurrently on
    /// disjoint communicators. Physical stages share one clock and consume a
    /// frozen interface round. Caller serializes stepping and external mutation.
    /// Unexpected exceptions must escape to a fail-fast MPI application boundary;
    /// catching locally and entering MPI/finalization can strand other ranks.
    /// A rejected StepResult certifies a collectively agreed numerical retry.
    class Simulation
    {
    public:
        /// A factory may perform collective mesh preparation and is responsible
        /// for coordinating failures within that work. The shared setup loop
        /// collectively validates its returned source before domain setup;
        /// it does not wrap an MPI-containing callback in a local-only stage.
        using MeshFactory = std::function<ssp<Geom::UnstructuredMesh>(index, const DomainConfig &, const MPIInfo &)>;
        using GeometryFactory = std::function<PreparedDomainGeometry(index, const DomainConfig &, const MPIInfo &)>;

    private:
        /// Tagged ingress to distinguish archive-prepared geometry from
        /// an arbitrary user factory, which must still use identity transforms.
        struct CheckpointGeometry
        {
            GeometryFactory material;
            std::vector<std::string> paths;
            std::optional<TreeOversetSettings> group;
            std::shared_ptr<OversetResume> resume;
            real time = 0;

            /// File shards and external material factories are explicit provider
            /// boundaries. Submit built-in mesh readers and archive reconstruction
            /// in aligned batches before accepting any domain geometry.
            std::vector<std::optional<PreparedDomainGeometry>> Restore(
                const std::shared_ptr<Runtime::CommunicationContext> &control,
                const std::vector<std::optional<DomainMeshInput>> &inputs) const;
            PreparedDomainGeometry operator()(index id, const DomainConfig &domain, const MPIInfo &mpi) const;
        };
        struct GeometryFactoryTag
        {
        };
        Simulation(SimulationConfig config, MPI_Comm comm, const GeometryFactory &factory, GeometryFactoryTag);
        friend class OutputCoordinator;
        friend int RunSimulation(const SimulationConfig &, const MPIInfo &, real, const std::string &, bool,
                                 const std::function<void(RunControl &)> &);
        /// Commit numerical state only. The canonical driver immediately
        /// observes the accepted interval with all due output consumers.
        /// The standalone Advance API completes its observation before return.
        [[nodiscard]] StepResult AdvanceState(real dt, std::optional<real> acceptedTime);
        /// The output controller passes the agreed configuration at this
        /// snapshot. Standalone callers use the construction configuration.
        void WriteResolvedCheckpoint(const std::string &path, bool includeReconstruction,
                                     const Json &outputController, const Json &resolved) const;
        friend class HistoryBatch;
        SimulationConfig _config;
        DomainPlacement _placement;
        std::shared_ptr<RankExecution> _rank;
        OversetDiagnostics _overset;
        std::unique_ptr<TreeOversetRuntime> _tree;
        bool _awaitingOversetRestart = false, _awaitingImmersedRestart = false;
        ImmersedUpdate _immersedUpdate;
        /// A crossing or AMR update owns a provisional tree, fields and
        /// stage bindings. Keep the accepted domain intact through rejection.
        class ImmersedTrial
        {
            Simulation &_simulation;
            std::unique_ptr<Domain> _previous;
            ImmersedUpdate _update;

        public:
            StepResult admission;
            ImmersedTrial(Simulation &simulation, real dt, real end);
            ~ImmersedTrial();
            void Commit();
        };
        std::unique_ptr<Domain> BeginImmersedTrial(real dt, real end, ImmersedUpdate &update, StepResult &admission);
        NumericalReductions _controlReductions{_placement.Control()};
        std::vector<std::unique_ptr<Domain>> _domains;
        std::vector<DomainSetupTimings> _setupTimings;
        std::unique_ptr<InterfaceCoupling> _interfaces;
        std::unique_ptr<RankLinearSystem> _rankLinear;
        std::unique_ptr<IndependentLinearSystems> _independentLinear;
        index _liveIterationLimit = _config.Domains().front().settings.implicit.iterations;
        ImplicitLinearSettings _liveLinear = _config.Domains().front().settings.implicit.linear;
        void PublishImplicitSettings(index domain, const ImplicitSettings &controls, bool updatePseudoCFL);
        std::unique_ptr<ConnectedPressureGauge> _pressureGauge;
        std::shared_ptr<const UpdatePolicy> _updatePolicy;
        bool _nonlinearCollectiveChecks = false;
        real _time = 0;
        uint64_t _step = 0;
        std::optional<Json> _restoredOutputController;
        /// Duration of an in-flight transient checkpoint, even on ranks
        /// outside its domain. Consumed by the first completed attempt.
        std::optional<real> _resumedTrialDt;
        std::function<bool(index stage, index completedIteration)> _stopAfterCorrection;
        /// Control-wide output boundary, including ranks with no local session.
        /// Called after every local cursor is published, before any rebind.
        std::function<void(index stage, index completedIteration, bool terminal, bool redistributing)> _observePublication;
        using Sessions = std::vector<std::optional<NonlinearSession>>;
        OptionalRef<Sessions> _activeSessions;
        struct PendingRedistribution
        {
            std::vector<DomainRedistributionInput> domains;
            index afterIteration = 1;
            int ghostLayers = 1;
        };
        std::optional<PendingRedistribution> _pendingRedistribution;
        std::vector<std::vector<CFV::DerivedTransferRecord>> _redistributionRecords;
        void ApplyPendingRedistribution(std::vector<std::optional<NonlinearSession>> &sessions);
        std::unique_ptr<SpatialBatch> _spatialBatch;
        /// Coordinate one donor phase over either the live domains or the
        /// unpublished replacement group. All simulation ranks participate.
        void PrepareDonors(std::vector<std::unique_ptr<Domain>> &domains, int slot, bool reconstruct, real time);
        int InitialTraceSweeps() const;
        int AcceptedTraceSweeps() const;
        void RestoreCheckpointDonors(std::vector<std::optional<Domain::CheckpointCandidate>> &checkpoints, real time, uint64_t step);
        std::vector<real> EvaluateOversetContinuity(const std::vector<std::unique_ptr<Domain>> &,
                                                    const std::vector<EquationDofs *> &, real time);
        StepResult CheckOversetEndpoint(real time);
        void BindCoupling(std::vector<std::unique_ptr<Domain>> &domains, std::vector<VolumeConnection> volume,
                          std::unique_ptr<InterfaceCoupling> &interfaces, std::unique_ptr<ConnectedPressureGauge> &gauge,
                          std::unique_ptr<RankLinearSystem> &linear, OversetDiagnostics &diagnostics,
                          const OversetUpdateRequest *update = nullptr);
        void CheckOversetInitialRate(std::vector<std::unique_ptr<Domain>> &domains, ConnectedPressureGauge &gauge,
                                     const std::function<void(bool)> &refresh, OversetInitialRateReport &report);

    public:
        /// Queue a collective same-geometry redistribution of the complete
        /// finest domain group. Call on every simulation rank, serialized with
        /// stepping; inputs are in configuration order (unused on nonmembers).
        /// It is consumed after the specified nonlinear round is published,
        /// including pressure projection and completed interface exchanges.
        /// No communication or allocations are added when no request is queued.
        void QueueRedistribution(std::vector<Geom::ReorderInput> domains, index afterIteration = 1, int ghostLayers = 1);
        /// Typed geometry selection through the same quiescent transaction.
        /// Tree weights are per owned leaf; explicit cuts must be leaf edges.
        void QueueRedistribution(GeometryRedistributionRequest request, index afterIteration = 1, int ghostLayers = 1);
        const auto &RedistributionRecords() const { return _redistributionRecords; }
        /// Supply the same controls on every simulation rank, in configuration
        /// order, before method overrides. The caller owns rank agreement.
        /// Linear limits must change together, even with independent matrices.
        void ApplyLiveImplicitSettings(const std::vector<ImplicitSettings> &settings,
                                       const std::vector<bool> &updatePseudoCFL = {});
        /// Single-domain convenience and domain-specific nonlinear steering.
        /// A multidomain linear change requires the group overload.
        void ApplyLiveImplicitSettings(index domain, const ImplicitSettings &settings, bool updatePseudoCFL = false);
        const DomainSetupTimings &SetupTimings(index iDomain) const { return _setupTimings.at(size_t(iDomain)); }
        Simulation(SimulationConfig config, MPI_Comm comm, const MeshFactory &factory = {});
        /// The constrained overload keeps legacy return-UnstructuredMesh
        /// lambdas and an explicit empty third argument unambiguous. Both
        /// factories feed the same setup and evolution schedule.
        template <class Factory, std::enable_if_t<std::is_same_v<
                                                      std::decay_t<std::invoke_result_t<Factory, index, const DomainConfig &, const MPIInfo &>>, PreparedDomainGeometry>,
                                                  int> = 0>
        Simulation(SimulationConfig config, MPI_Comm comm, const Factory &factory)
            : Simulation(std::move(config), comm, GeometryFactory(factory), GeometryFactoryTag{}) {}
        /// Read only checkpoint metadata and select controls before setup.
        /// Collective on comm; supports direct archives and simulation manifests.
        static SimulationConfig ResolveRestartConfiguration(const SimulationConfig &config,
                                                            const std::string &path, MPI_Comm comm);
        /// Optional authoritative Cartesian geometry ingress for a restart.
        /// A complete embedded tree/solid snapshot is read before Domain setup;
        /// otherwise ordinary configured ingress remains in force. Empty path
        /// or unstructured-only input returns the ordinary empty factory.
        static GeometryFactory RestartGeometryFactory(const SimulationConfig &config,
                                                      const std::string &path, MPI_Comm comm,
                                                      GeometryFactory material = {});
        /// Capture small immutable assembly metadata on the solver thread.
        /// The distributed masks and ages live in the domain checkpoints.
        Json OversetCheckpoint() const;
        ~Simulation();
        const SimulationConfig &Config() const { return _config; }
        const OversetDiagnostics &GetOversetDiagnostics() const { return _overset; }
        /// Collective at an accepted boundary. Success replaces all domain
        /// objects. Reacquire GetDomain references after a mesh update.
        void UpdateTreeOverset(const OversetUpdateRequest &request);
        /// Starts the next assembly if due. Return the maximum physical
        /// step to the next reassembly, or infinity on fixed grids.
        real PreparePhysicalInterval();
        /// Start the next accepted interval if due. Apply the live CFL and
        /// low-order positivity limits across the entire placement before
        /// any output-time snapping. Reports follow global domain order.
        /// An exact transient resume reuses the saved trial duration and
        /// reports no new limiter work until that attempt finishes.
        real SelectPhysicalStep(const TimeSettings &, std::vector<PhysicalStepLimit> &reports);
        const DomainPlacement &Placement() const { return _placement; }
        bool Local(index domain) const;
        const ImmersedUpdate &LastImmersedUpdate() const { return _immersedUpdate; }
        /// Collective at an idle accepted state. Integrated on the physical
        /// wall, independent of the full-box boundary flux diagnostics.
        ImmersedLoads MeasureImmersedLoads(std::optional<index> body = {});
        /// Reacquire after a fitted reassembly or an immersed step that replaces the domain.
        Domain &GetDomain(index domain);
        const Domain &GetDomain(index domain) const;
        real Time() const { return _time; }
        uint64_t Step() const { return _step; }
        /// Collective coupling counters and projection gap; no state refresh.
        InterfaceDiagnostics GetInterfaceDiagnostics() const;
        /// Quiescent snapshots on this rank. Independent solvers expose
        /// their work through Domain::LocalLinearWork().
        LinearWork RankLinearWork() const;
        std::vector<InterfaceDonorRow> LocalInterfaceDonors() const;
        /// Prepare all stage inputs, refresh frozen traces, then solve local
        /// domains. All accepted destinations are reserved before any domain
        /// publishes. Process failure recovery is unsupported. DITR prepares
        /// distinct frozen midpoint/endpoint interface packets, then runs its
        /// registered sequential two-stage nonlinear policy.
        /// If acceptedTime is present, it is the exact controller target for
        /// this step (normally an output time or tEnd). The numerical solve
        /// still uses dt; successful publication snaps every accepted clock to
        /// the supplied target without accumulating an extra floating add.
        [[nodiscard]] StepResult Advance(real dt, std::optional<real> acceptedTime = {});
        /// Parallel persistent-ID checkpoint on each domain communicator.
        /// A multi-domain HDF5 manifest references immutable child files and
        /// is published only after every domain write succeeds. Existing
        /// single-domain archives retain their format and filename.
        void WriteCheckpoint(const std::string &path, bool includeReconstruction = false,
                             Json outputController = Json()) const;
        /// Restore the coordinated clock, all means and compatible method/
        /// reconstruction history. Every domain validates and reserves before
        /// any accepted state changes. Placement may differ; names/order and
        /// physical metadata must match. Interface traces are refreshed at the
        /// stored time from restored polynomials. MeansOnly takes the active
        /// steady means or the accepted means and starts fresh history and
        /// output control. Caller joins work and releases conflicting views.
        void ReadCheckpoint(const std::string &path, CheckpointLoadMode mode = CheckpointLoadMode::Resume);
        const std::optional<Json> &RestoredOutputController() const { return _restoredOutputController; }
        /// One native parallel output per domain, named prefix_domainN for
        /// several domains. The single-domain output name is unchanged.
        void WriteVisualization(const std::string &prefix, int hdfDeflateLevel = 0);
    };
}
