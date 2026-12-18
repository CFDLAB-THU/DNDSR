#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Geometry/TreeOversetRuntime.hpp"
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
                                                                        {
            auto mesh = factory(id, domain, mpi);
            return PrepareUnstructuredDomainGeometry(std::move(mesh), mpi.comm, domain.settings.implicit.collectiveChecks); })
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
        for (auto iDomain : _placement.LocalDomains())
        {
            const auto &domain = _config.Domains()[iDomain];
            const MPIInfo mpi(_placement.Context(iDomain)->Communicator());
            // An injected/archived mesh already owns its geometry. Reject a
            // second preprocessing request rather than scaling it twice.
            DNDS_check_throw_info(!factory || checkpoint || (domain.settings.mesh.scale == 1 && domain.settings.mesh.rotationZDegrees == 0),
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
            auto completeStage = progress.Stage("complete");
            const real started = MPI_Wtime();
            if (factory)
                OMP::set_full_parallel_OMP();
            std::optional<DomainConfig> posed;
            if (!factory && _config.TreeOverset() && domain.placement.name == _config.TreeOverset()->background)
                _placement.Context(iDomain)->LocalStage([&]
                                                        {
                    if (auto cart = PosedBackgroundSizing(_config, _time))
                        posed.emplace(domain).settings.mesh.cartesian = std::move(*cart); });
            auto geometry = factory ? factory(iDomain, domain, mpi)
                                    : ReadDomainGeometry(posed ? *posed : domain, mpi,
                                                         _placement.Context(iDomain), _setupTimings[iDomain], progress);
            // Factories own any collectives they perform. Only their returned
            // local source is admitted here, before entering Domain setup.
            Runtime::CommunicationDetail::AgreePolicy(mpi.comm, domain.settings.implicit.collectiveChecks);
            Runtime::CommunicationDetail::LocalStage(mpi.comm, domain.settings.implicit.collectiveChecks, [&]
                                                     {
                geometry.Validate();
                int relation = MPI_UNEQUAL;
                DNDS_check_throw_info(geometry.Communicator() != MPI_COMM_NULL &&
                    MPI_Comm_compare(mpi.comm, geometry.Communicator(), &relation) == MPI_SUCCESS &&
                    (relation == MPI_IDENT || relation == MPI_CONGRUENT),
                    "factory geometry communicator differs from its assigned domain"); }, "invalid domain factory geometry on another rank");
            if (factory)
                _setupTimings[iDomain].meshIngress = MPI_Wtime() - started;
            if (domain.settings.immersedWall.enabled)
                geometry = ImmersedWall::Initialize(geometry, domain.settings, _time, _immersedUpdate);
            sources[iDomain].emplace(std::move(geometry));
            progressByDomain[iDomain].emplace(std::move(progress));
        }
        auto volume = PrepareStaticTreeOverset(_config, _placement, sources, _overset, _tree, checkpoint ? checkpoint->resume.get() : nullptr);
        for (auto iDomain : _placement.LocalDomains())
        {
            const auto &domain = _config.Domains()[iDomain];
            auto &geometry = *sources[iDomain];
            auto &progress = *progressByDomain[iDomain];
            const real domainStarted = MPI_Wtime();
            _domains[iDomain] = std::make_unique<Domain>(
                domain.placement.name, std::move(geometry), domain.settings,
                _config.Time(), progress);
            if (_awaitingOversetRestart || _awaitingImmersedRestart)
                _domains[iDomain]->_state.time = _domains[iDomain]->_state.trialTime = _time;
            _setupTimings[iDomain].domainSetup = MPI_Wtime() - domainStarted;
        }
        if (_domains.size() == 1 && _placement.Group(0).ranks.size() == size_t(_placement.Size()))
            _controlReductions = _domains[0]->Discretization().Reductions();
        BindCoupling(_domains, std::move(volume), _interfaces, _pressureGauge, _rankLinear, _overset);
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
                _config, _placement.ControlContext(), local, workers, std::move(volume), _time);

            // Establish accepted-time traces before CFL/diagnostics or the
            // first trial. Domain trial fields initially equal accepted means.
            // Separate packet allocations preserve these traces on rejection.
            const auto initialize = [&](bool prepared)
            {
                for (auto &domain : domains)
                    if (domain)
                    {
                        auto &control = *domain;
                        control.PrepareInterface(0, prepared, _time);
                    }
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
            gauge = std::make_unique<ConnectedPressureGauge>(_config, _placement, domains, interfaces->DonorRows(), _pressureGauge.get());
            // The pressure graph uses actual matched samples. Refresh the donor
            // means in the admitted gauge before reconstructing the first trace.
            if (gauge->Enabled())
                initialize(false);
            // A topology change invalidates the whole warm publication,
            // including neighbors across a rank boundary. Use the regular
            // frozen-neighbor sweep before the ordinary reconstruction solve.
            if (update && update->localRowSeed && !diagnostics.retainedWarmStart)
                for (auto &d : domains)
                    if (d && d->Discretization().PolynomialReconstruction())
                    {
                        auto &execution = d->_execution;
                        auto eval = FiniteVolumeEvaluation::Reconstruction(_time);
                        eval.seedSweep = true;
                        const auto &fv = d->Discretization();
                        fv.Execute(d->_state.trial, *d->_state.reconstruction, *execution.workspace, execution.Context(), eval);
                        execution.Synchronize();
                        diagnostics.seededRows += fv.PreparedGeometry().Activity()->NumActiveOwned();
                        diagnostics.seedRelativeUpdate = std::max(diagnostics.seedRelativeUpdate,
                                                                  fv.LastReconstructionUpdate(*execution.workspace));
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
                for (auto &d : domains)
                    if (d)
                    {
                        const auto &fv = d->Discretization();
                        const auto &work = *d->_execution.workspace;
                        if (fv.PolynomialReconstruction())
                        {
                            diagnostics.reconstructionSweeps = std::max(diagnostics.reconstructionSweeps,
                                                                        fv.LastReconstructionIterations(work));
                            diagnostics.reconstructionRelativeUpdate = std::max(diagnostics.reconstructionRelativeUpdate,
                                                                                fv.LastReconstructionUpdate(work));
                        }
                        if (fv.Settings().numerics.positivity)
                        {
                            const auto [n, theta] = fv.PositivityReconstructionStats(work);
                            diagnostics.limitedRows += n;
                            diagnostics.minimumTheta = std::min(diagnostics.minimumTheta, theta);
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
                                 : std::make_unique<RankLinearSystem>(_config, _placement, std::move(donors), _time);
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

    void Simulation::ApplyLiveImplicitSettings(index iDomain, const ImplicitSettings &settings, bool updatePseudoCFL)
    {
        DNDS_check_throw_info(iDomain >= 0 && iDomain < index(_domains.size()),
                              "invalid Cauchy domain index");
        const auto controls = _config.Time().method == "ditr" ? _config.Time().ditr.ResolveControls(settings) : settings;
        if (_rankLinear && iDomain == 0)
            _rankLinear->UpdateTolerances(controls.linear);
        if (!Local(iDomain))
            return;
        _domains[size_t(iDomain)]->UpdateImplicitSettings(controls);
        if (_activeSessions && size_t(iDomain) < _activeSessions->size() && (*_activeSessions)[size_t(iDomain)])
            (*_activeSessions)[size_t(iDomain)]->UpdateSettings(controls, updatePseudoCFL);
    }

}
