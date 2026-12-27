#include "Cauchy/Config/ImplicitSchedule.hpp"
#include "Cauchy/Core/DomainInitialization.hpp"
#include "Geom/Setup/PreparationBatch.hpp"
#include "Cauchy/Discretization/SpatialBatch.hpp"
#include "Cauchy/Implicit/CorrectionBatch.hpp"
#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Geometry/TreeOversetRuntime.hpp"
#include "Cauchy/Geometry/BackgroundConstruction.hpp"
#include "Cauchy/Core/ConnectedPressureGauge.hpp"
#include "Cauchy/Interface/InterfaceCoupling.hpp"
#include "Cauchy/Implicit/RankLinearSystem.hpp"
#include "Cauchy/IO/ProgressOutput.hpp"
#include "Cauchy/Core/DomainMesh.hpp"
#include "Cauchy/Discretization/ImmersedWall.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/Runtime/Communication/CollectiveValidation.hpp"

#include <fmt/format.h>

namespace DNDS::Cauchy
{

    Simulation::Simulation(SimulationConfig config, MPI_Comm comm,
                           const MeshFactory &factory)
        : Simulation(std::move(config), comm, factory ? GeometryFactory([factory](index id, const DomainConfig &domain, const MPIInfo &mpi)
                                                                        { return PreparedDomainGeometry(factory(id, domain, mpi)); })
                                                      : GeometryFactory{},
                     GeometryFactoryTag{}) {}

    Simulation::Simulation(SimulationConfig config, MPI_Comm comm,
                           const GeometryFactory &factory, GeometryFactoryTag)
        : _config(std::move(config)),
          _placement(comm, _config.RankGroups()),
          _domains(size_t(_placement.DomainNumber())), _setupTimings(_domains.size())
    {
        const auto *checkpoint = factory.target<CheckpointGeometry>();
        _awaitingOversetRestart = checkpoint && bool(checkpoint->resume);
        _awaitingImmersedRestart = checkpoint && _config.Domains().front().settings.immersedWall.enabled;
        if (_awaitingOversetRestart || _awaitingImmersedRestart)
            _time = checkpoint->time;
        // Start tracking before mesh/field setup. Do not disable diagnostics belonging
        // to another live simulation in this process.
        if (_config.Output().diagnostics.allocations)
            Runtime::AllocationDiagnostics::Enable();
        if (_config.Time().steady || _config.Time().method != "ssprk3")
        {
            const bool ditr = !_config.Time().steady && _config.Time().method == "ditr";
            const UpdatePolicyRequirements requirements{
                ditr ? 2 : 1,
                ditr ? NonlinearDetail::ResidualObservation::AfterUpdate
                     : NonlinearDetail::ResidualObservation::BeforeUpdate,
                ditr};
            // Resolve over every configured domain on every control rank,
            // including ranks with no local mesh. Membership must not decide
            // whether an optional control-communicator agreement is executed.
            for (const auto &domain : _config.Domains())
            {
                const auto controls = ditr
                                          ? _config.Time().ditr.ResolveControls(domain.settings.implicit)
                                          : domain.settings.implicit;
                auto policy = UpdatePolicyRegistry::Resolve(controls.updatePolicy, requirements);
                if (_updatePolicy)
                    DNDS_check_throw_info(
                        policy->Descriptor().Metadata() == _updatePolicy->Descriptor().Metadata(),
                        "coordinated domains require the same nonlinear update policy");
                else
                    _updatePolicy = std::move(policy);
                _nonlinearCollectiveChecks |= controls.collectiveChecks;
            }
        }
        _placement.ControlContext()->LocalStage([&]
                                                { _rank = RankExecution::Create(_config, _placement); }, "simulation rank execution setup failed");
        const auto spatialControl = _placement.ControlContext()->WithPreflight(_config.CheckLocalBatches());
        bool domainProgressWriter = false;
        for (auto local : _placement.LocalDomains())
            domainProgressWriter |= _placement.DomainRank(local) == 0;
        auto setupLogger = std::make_shared<OperationalLogger>(
            _config.Output(), MPIWorldRank(), domainProgressWriter);
        const int requestedWorkers = OMP::DistributedThreads();
        const int observedWorkers = Diagnostics::SetupProgress::ObservedWorkers(requestedWorkers);
        const int ingressWorkers = OMP::IngressThreads();
        const int observedIngress = Diagnostics::SetupProgress::ObservedWorkers(ingressWorkers);
        std::vector<std::optional<PreparedDomainGeometry>> sources(_domains.size());
        std::vector<std::optional<Diagnostics::SetupProgress>> progressByDomain(_domains.size());
        const auto members = _placement.LocalDomains();
        const MPIInfo control(_placement.Control());
        std::vector<std::optional<DomainMeshInput>> inputs(_domains.size());
        std::vector<std::optional<Diagnostics::SetupProgress::Scope>> complete(_domains.size());
        std::vector<index> providers;
        std::optional<DomainConfig> posed;
        MPI::LocalStage(control, [&]
                        {
            for(auto iDomain:members)
            {
                const auto &domain=_config.Domains()[iDomain];
                DNDS_check_throw_info(!factory || checkpoint ||
                    (domain.settings.mesh.scale==1 && domain.settings.mesh.rotationZDegrees==0),
                    "factory-injected meshes require identity mesh preprocessing");
            const std::string domainPrefix = _domains.size() > 1
                                                 ? "D[" + domain.placement.name + "]/"
                                                 : "";
            Diagnostics::SetupProgress progress(
                [setupLogger, requestedWorkers, observedWorkers,
                 ingressWorkers, observedIngress](const Diagnostics::SetupProgressEvent &event)
                {
                    const char *state = event.state == Diagnostics::SetupProgressState::Starting
                                            ? "starting"
                                        : event.state == Diagnostics::SetupProgressState::Done ? "done"
                                                                                               : "failed";
                    std::string suffix;
                    if (event.state == Diagnostics::SetupProgressState::Starting)
                    {
                        const bool ingress = event.phase.find("mesh/read") != std::string::npos ||
                                             event.phase.find("mesh/periodic") != std::string::npos ||
                                             event.phase.find("mesh/partition") != std::string::npos;
                        suffix = ingress
                                     ? fmt::format("workers reader {}/{}{}{}", ingressWorkers, observedIngress,
                                                   event.detail.empty() ? "" : "  ", event.detail)
                                     : fmt::format("workers rank {}/{}{}{}", requestedWorkers, observedWorkers,
                                                   event.detail.empty() ? "" : "  ", event.detail);
                    }
                    else
                        suffix = fmt::format("{:10.3f} s", event.seconds);
                    const auto line = fmt::format("=== Setup [{:<24}] {:<9} {}", event.phase, state, suffix);
                    setupLogger->Progress(line, line);
                });
            progress = progress.WithPrefix(domainPrefix);
            complete[iDomain].emplace(progress.Stage("complete"));
            progressByDomain[iDomain].emplace(progress);
            if (factory && !checkpoint)
                providers.push_back(iDomain);
            else
            {
                const bool background = !checkpoint && _config.TreeOverset() && domain.placement.name == _config.TreeOverset()->background;
                if (background)
                    posed.emplace(domain).settings.mesh.cartesian = InitialBackgroundSizing(_config, iDomain, _time);
                inputs[iDomain].emplace(DomainMeshInput{background ? *posed : domain, _placement.Context(iDomain),
                                                        _setupTimings[iDomain], progress});
            }
            } });
        // A tagged checkpoint exposes its file and geometry phases. Only
        // external factories retain the per-membership provider contract.
        if (checkpoint)
            sources = checkpoint->Restore(_placement.ControlContext(), inputs);
        else if (factory)
            Geom::Setup::PrepareGroups(control, providers, [&](index id)
                                       {
                const MPIInfo mpi(_placement.Context(id)->Communicator());
                const real started=MPI_Wtime();
                OMP::set_full_parallel_OMP();
                sources[id].emplace(factory(id,_config.Domains()[id],mpi));
                _setupTimings[id].meshIngress=MPI_Wtime()-started; }, "another rank rejected the domain factory");
        else
            sources = ReadDomainGeometries(_placement.ControlContext(), inputs);

        // A factory can supply the passive sizing publication or leave
        // it for the tree builder. All owners must enter the same provider
        // before the first mesh collective, including on restart.
        const bool immersed = _domains.size() == 1 && _config.Domains().front().settings.immersedWall.enabled;
        if (_domains.size() == 1)
        {
            const bool supplied = immersed && sources.size() == 1 && sources.front() && sources.front()->PassiveSizing();
            const int route = int(immersed) + int(supplied);
            std::array<int, 2> routes{route, -route};
            MPI::AllreduceInPlace<MPI::Reduction::Min>(routes, control.comm);
            DNDS_check_throw_info(routes.front() == -routes.back(), "inconsistent immersed wall or passive sizing providers");
        }
        std::optional<Diagnostics::SetupProgress::Scope> immersedProgress;
        // One admission boundary across all returned local results. Do not
        // let a failed geometry enter another provider on just some ranks.
        MPI::LocalStage(control, [&]
                        {
            DNDS_check_throw_info(sources.size() == _domains.size(), "invalid domain geometry slot count");
            for(auto id:members)
            {
                auto &geometry=sources[id].value();
                geometry.Validate();
                int relation=MPI_UNEQUAL;
                DNDS_check_throw_info(geometry.Communicator()!=MPI_COMM_NULL &&
                    MPI_Comm_compare(_placement.Context(id)->Communicator(),geometry.Communicator(),&relation)==MPI_SUCCESS &&
                    (relation==MPI_IDENT || relation==MPI_CONGRUENT),
                    "factory geometry communicator differs from its assigned domain");
            }
            if (immersed)
            {
                const auto &settings = _config.Domains().front().settings;
                DNDS_check_throw_info(settings.immersedWall.enabled && members.size() == 1 && progressByDomain.front(),
                                      "immersed wall requires one domain on the full control group");
                const auto &geometry = sources.front().value();
                DNDS_check_throw_info(geometry.IsCartesian() && !geometry.Activity() && geometry.Dimension() == settings.mesh.dimension,
                                      "immersed wall requires bare Cartesian geometry of the configured dimension");
                immersedProgress.emplace(progressByDomain.front()->Stage(settings.immersedWall.Reconstructed() ? "IBM/reconstruction" : "IBM/projected"));
            } }, "invalid domain factory geometry on another rank");
        if (immersed)
        {
            Geom::Setup::PreparationFailures failure;
            try
            {
                const auto &settings = _config.Domains().front().settings;
                auto &geometry = sources.front().value();
                geometry = ImmersedWall::Initialize(geometry, settings, _time, _immersedUpdate,
                                                    !checkpoint || settings.mesh.repartition);
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("immersed wall initialization failed");
                failure.Record();
            }
            failure.Agree(control, "another rank rejected immersed wall initialization");
            immersedProgress.reset();
        }
        complete.clear();
        auto volume = PrepareStaticTreeOverset(_config, _placement, sources, _overset, _tree, checkpoint ? checkpoint->resume.get() : nullptr);
        _domains = DomainInitialization::Build(_config, _placement, _rank, std::move(sources), progressByDomain, std::ref(_setupTimings));
        if (_awaitingOversetRestart || _awaitingImmersedRestart)
            for (auto id : members)
                _domains[id]->_state.time = _domains[id]->_state.trialTime = _time;
        if (_domains.size() == 1 && _placement.Group(0).ranks.size() == size_t(_placement.Size()))
            _controlReductions = _domains[0]->Discretization().Reductions();
        std::vector<index> components(_domains.size());
        for (const auto i : _placement.LocalDomains())
            components[i] = _domains[i]->Dofs().ComponentNumber();
        if (_config.Domains().front().settings.coordinatedLinear)
            _independentLinear = std::make_unique<IndependentLinearSystems>(_config, _placement, _rank, components);
        _spatialBatch = std::make_unique<SpatialBatch>(spatialControl, *_rank, _placement, _config, std::move(components));
        BindCoupling(_domains, std::move(volume), _interfaces, _pressureGauge, _rankLinear, _overset);
    }

    void Simulation::PrepareDonors(std::vector<std::unique_ptr<Domain>> &domains, int slot, bool reconstruct, real time)
    {
        std::vector<SpatialInput> inputs;
        inputs.reserve(_placement.LocalDomains().size());
        for (auto &domain : domains)
            if (domain)
                inputs.push_back(domain->InterfaceInput(slot, reconstruct, time));
        _spatialBatch->PrepareDonors(inputs, reconstruct);
    }

    int Simulation::InitialTraceSweeps() const
    {
        return _tree && _config.Domains().front().settings.equation.system == "incompressibleACM"
                   ? _config.TreeOverset()->initialRate.traceSweeps
                   : 1;
    }

    int Simulation::AcceptedTraceSweeps() const
    {
        // DITR evaluates the initial rate before the first stage exchange.
        // Fitted motion also needs a reconstructed endpoint for handoff.
        return _config.Time().method == "ditr" || (_tree && _config.TreeOverset()->motionInterval > 0)
                   ? InitialTraceSweeps()
                   : 0;
    }

    void Simulation::BindCoupling(std::vector<std::unique_ptr<Domain>> &domains, std::vector<VolumeConnection> volume,
                                  std::unique_ptr<InterfaceCoupling> &interfaces, std::unique_ptr<ConnectedPressureGauge> &gauge,
                                  std::unique_ptr<RankLinearSystem> &linear, OversetDiagnostics &diagnostics,
                                  const OversetUpdateRequest *update)
    {
        if (!_config.Interfaces().empty() || _config.TreeOverset())
        {
            std::vector<std::optional<FiniteVolume>> local(domains.size());
            std::vector<std::optional<Physics::Chemistry::ChemicalWorkerPool>>
                workers(domains.size());
            for (index iDomain = 0; iDomain < index(domains.size()); ++iDomain)
                if (domains[iDomain])
                {
                    local[iDomain] = domains[iDomain]->Discretization();
                    workers[iDomain] = domains[iDomain]->ChemicalWorkers();
                }
            interfaces = std::make_unique<InterfaceCoupling>(
                _config, _placement.ControlContext(), local, workers, std::move(volume), _time, _rank);

            // Establish accepted-time traces before CFL/diagnostics or the
            // first trial. Domain trial fields initially equal accepted means.
            // Separate packet allocations preserve these traces on rejection.
            const auto initialize = [&](bool prepared)
            {
                PrepareDonors(domains, 0, prepared, _time);
                std::vector<InterfaceDomainInput> ports(domains.size());
                for (index iDomain = 0; iDomain < index(domains.size());
                     ++iDomain)
                    if (auto &domain = domains[iDomain])
                        ports[iDomain] = {
                            domain->PublishInterfaceDonor(0, prepared)};
                interfaces->Refresh(ports, _time, {});
                for (index iDomain = 0; iDomain < index(domains.size());
                     ++iDomain)
                    if (domains[iDomain])
                        if (const auto input = interfaces->Inputs(iDomain))
                            domains[iDomain]->BindInterfaceInputs(
                                *input);
            };
            initialize(false);
            gauge = std::make_unique<ConnectedPressureGauge>(_config, _placement, domains, interfaces->DonorRows(),
                                                             _pressureGauge ? OptionalRef<const ConnectedPressureGauge>(*_pressureGauge) : nullptr);
            // The pressure graph uses actual matched samples. Refresh the donor
            // means in the admitted gauge before reconstructing the first trace.
            if (gauge->Enabled())
                initialize(false);
            // A topology change invalidates the whole warm publication,
            // including neighbors across a rank boundary. Use the regular
            // frozen-neighbor sweep before the ordinary reconstruction solve.
            if (update && update->localRowSeed && !diagnostics.retainedWarmStart)
            {
                std::vector<std::pair<index, SpatialInput>> seeds;
                for (auto i : _placement.LocalDomains())
                {
                    auto &d = *domains[i];
                    if (d.Discretization().PolynomialReconstruction())
                        seeds.emplace_back(i, SpatialInput{d.Discretization(), d._state.trial, *d._state.reconstruction,
                                                           *d._execution.workspace, _time});
                }
                _spatialBatch->Seed(seeds);
                for (const auto &entry : seeds)
                {
                    const auto &input = entry.second;
                    diagnostics.seededRows += input.plan.PreparedGeometry().Activity()->NumActiveOwned();
                    diagnostics.seedRelativeUpdate = std::max(diagnostics.seedRelativeUpdate, input.plan.LastReconstructionUpdate(input.work));
                }
            }
            if (update && update->refreshReconstruction)
            {
                initialize(true);
                // A requested extra limiter pass may warm the reconstruction.
                // Start a consistency probe with the same predictor as its
                // subsequent residual evaluations.
                if (gauge->Enabled())
                    initialize(false);
            }
            for (int sweep = 0; sweep < InitialTraceSweeps(); ++sweep)
                initialize(true);
            if (update)
            {
                for (auto &d : domains)
                    if (d && d->Discretization().PolynomialReconstruction())
                    {
                        const auto &fv = d->Discretization();
                        const auto &work = *d->_execution.workspace;
                        diagnostics.reconstructionSweeps = std::max(diagnostics.reconstructionSweeps,
                                                                    fv.LastReconstructionIterations(work));
                        diagnostics.reconstructionRelativeUpdate = std::max(diagnostics.reconstructionRelativeUpdate,
                                                                            fv.LastReconstructionUpdate(work));
                    }
                // The control group includes ranks with no local positivity
                // workspace. Count each owned row once across the whole assembly.
                if (std::any_of(_config.Domains().begin(), _config.Domains().end(),
                                [](const auto &domain)
                                { return domain.settings.numerics.positivity; }))
                {
                    index limited = 0;
                    real minimum = 1;
                    _controlReductions.LocalStage([&]
                                                  {
                        for (auto id : _placement.LocalDomains())
                        {
                            const auto &d = *domains[id];
                            const auto &fv = d.Discretization();
                            if (!fv.Settings().numerics.positivity)
                                continue;
                            const auto [count, theta] = fv.LocalPositivityStats(*d._execution.workspace);
                            limited += count;
                            minimum = std::min(minimum, theta);
                        } }, "overset positivity observation failed on a peer");
                    diagnostics.limitedRows = _controlReductions.Value<Runtime::Reduction::Sum>(limited);
                    diagnostics.minimumTheta = _controlReductions.Value<Runtime::Reduction::Min>(minimum);
                }
            }
            const auto &time = _config.Time();
            const bool explicitStart = !time.steady && (time.method == "ditr" || time.method == "trapz" ||
                                                        time.method.rfind("esdirk", 0) == 0);
            if (_tree && !_awaitingOversetRestart && gauge->Enabled() &&
                ((explicitStart && (update || _config.TreeOverset()->motionInterval > 0)) ||
                 (update && update->verifyInitialRate)))
                CheckOversetInitialRate(domains, *gauge, initialize, diagnostics.initialRate);
            interfaces->Commit();
        }
        if (_config.RankLocalLinear())
        {
            auto donors = interfaces ? interfaces->DonorRows() : std::vector<InterfaceDonorRow>{};
            linear = _rankLinear ? _rankLinear->WithDonors(_config, std::move(donors), _time)
                                 : std::make_unique<RankLinearSystem>(_config, _placement, std::move(donors), _time, _rank);
            for (auto id : _placement.LocalDomains())
                if (auto &geometry = domains[id]->_problem.linearGeometry)
                    linear->SetGeometry(id, geometry);
        }
    }

    Simulation::~Simulation() = default;

    LinearWork Simulation::RankLinearWork() const
    {
        return _rankLinear ? _rankLinear->Work() : LinearWork{};
    }

    std::vector<InterfaceDonorRow> Simulation::LocalInterfaceDonors() const
    {
        return _interfaces ? _interfaces->DonorRows() : std::vector<InterfaceDonorRow>{};
    }

    InterfaceDiagnostics Simulation::GetInterfaceDiagnostics() const
    {
        return _interfaces ? _interfaces->Diagnostics()
                           : InterfaceDiagnostics{};
    }

    bool Simulation::Local(index iDomain) const
    {
        DNDS_check_throw_info(iDomain >= 0 &&
                                  iDomain < index(_domains.size()),
                              "invalid Cauchy domain index");
        return bool(_domains[iDomain]);
    }

    Domain &Simulation::GetDomain(index iDomain)
    {
        DNDS_check_throw_info(Local(iDomain),
                              "Cauchy domain is remote on this rank");
        return *_domains[iDomain];
    }

    const Domain &Simulation::GetDomain(index iDomain) const
    {
        DNDS_check_throw_info(Local(iDomain),
                              "Cauchy domain is remote on this rank");
        return *_domains[iDomain];
    }

    void Simulation::ApplyLiveImplicitSettings(const std::vector<ImplicitSettings> &settings, const std::vector<bool> &updatePseudoCFL)
    {
        DNDS_check_throw_info(settings.size() == _domains.size() && (updatePseudoCFL.empty() || updatePseudoCFL.size() == settings.size()),
                              "supply one implicit control entry per domain");
        const auto &time = _config.Time();
        if (!time.steady && time.method == "ssprk3")
            return;
        std::vector<ImplicitSettings> resolved;
        resolved.reserve(settings.size());
        for (size_t i = 0; i < settings.size(); ++i)
        {
            const auto &requested = settings[i];
            // Keep the prepared method and level overrides. Fine linear
            // changes can expose a formerly equal explicit coarse override.
            auto admitted = _config.Domains()[i].settings.implicit;
            CopyLiveImplicitControls(admitted, requested);
            admitted.ValidateLiveControls();
            requested.ValidateLiveControls();
            const auto structural = ImplicitScheduleMismatch(admitted, requested);
            DNDS_check_throw_info(structural.empty(), "cannot steer structural implicit controls at /implicit" + structural);
            if (i)
            {
                const auto mismatch = ImplicitScheduleMismatch(settings.front(), requested);
                DNDS_check_throw_info(mismatch.empty(), "live changes require a common implicit schedule at /implicit" + mismatch);
                DNDS_check_throw_info(!_rankLinear || requested.iterations == settings.front().iterations,
                                      "rankLocal nonlinear iteration limits must change together");
            }
            resolved.push_back(time.method == "ditr" ? time.ditr.ResolveControls(admitted) : std::move(admitted));
        }
        const auto &linear = resolved.front().linear;
        if (_independentLinear)
            _independentLinear->SetLimits(resolved.front());
        if (_rankLinear)
            _rankLinear->UpdateTolerances(linear);
        _liveIterationLimit = settings.front().iterations;
        _liveLinear = linear;
        for (index i : _placement.LocalDomains())
            PublishImplicitSettings(i, resolved[i], !updatePseudoCFL.empty() && updatePseudoCFL[i]);
    }

    void Simulation::ApplyLiveImplicitSettings(index iDomain, const ImplicitSettings &settings, bool updatePseudoCFL)
    {
        DNDS_check_throw_info(iDomain >= 0 && iDomain < index(_domains.size()), "invalid Cauchy domain index");
        if (_domains.size() == 1)
            return ApplyLiveImplicitSettings(std::vector<ImplicitSettings>{settings}, {updatePseudoCFL});
        const auto &time = _config.Time();
        if (!time.steady && time.method == "ssprk3")
            return;
        auto controls = _config.Domains()[iDomain].settings.implicit;
        DNDS_check_throw_info(SameLinearLimits(_liveLinear, settings.linear) &&
                                  ((!_rankLinear && !controls.multigrid.levels) || _liveIterationLimit == settings.iterations),
                              "change shared limits on every domain with the simulation batch");
        CopyLiveImplicitControls(controls, settings);
        controls.ValidateLiveControls();
        if (time.method == "ditr")
            controls = time.ditr.ResolveControls(controls);
        PublishImplicitSettings(iDomain, controls, updatePseudoCFL);
    }

    void Simulation::PublishImplicitSettings(index iDomain, const ImplicitSettings &controls, bool updatePseudoCFL)
    {
        if (!Local(iDomain))
            return;
        _domains[size_t(iDomain)]->PublishImplicitSettings(controls);
        if (_activeSessions && size_t(iDomain) < _activeSessions->size() && (*_activeSessions)[size_t(iDomain)])
            (*_activeSessions)[size_t(iDomain)]->UpdateSettings(controls, updatePseudoCFL);
    }

}
