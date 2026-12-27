#include "Cauchy/Core/DomainInitialization.hpp"
#include "Cauchy/Core/DomainMesh.hpp"
#include "Cauchy/Input/StateInput.hpp"
#include "Cauchy/Geometry/DomainGeometryAdmission.hpp"
#include "Cauchy/Discretization/WallDistanceSamples.hpp"
#include "Cauchy/Discretization/FiniteVolumePreparation.hpp"
#include "Cauchy/Discretization/SpatialPreparation.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "DNDS/Core/OMP.hpp"
#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Core/PackedSums.hpp"
#include "Cauchy/Implicit/ACMPressureGauge.hpp"
#include "Cauchy/Implicit/NonlinearNormSum.hpp"
#include "Cauchy/Implicit/NonlinearOperators.hpp"
#include "Geom/Setup/PreparationBatch.hpp"

namespace DNDS::Cauchy
{
    namespace
    {
        bool MayNeedDatum(const DomainSettings &settings)
        {
            return !settings.connectedPressure && settings.equation.system == "incompressibleACM";
        }
    }
    void DomainInitialization::Standalone(Domain &domain, const Diagnostics::SetupProgress &progress)
    {
        const auto &fv = domain.Discretization();
        const auto &settings = fv.Settings();
        Complete(fv.Metrics().Communication()->WithPreflight(true), *domain._execution.Context().Rank(),
                 {{0, domain, progress, nullptr}}, {MPIInfo(fv.Metrics().Communicator()).size},
                 MayNeedDatum(settings), settings.execution.nonlinearReduction == "nccl");
    }

    /// Own the thermochemical team through state conversion. No distributed
    /// setup may start during this phase. Thread capabilities are rank local.
    struct Domain::PendingSetup
    {
        PhysicsResources resources;
        ResolvedPhysicalInputs inputs;
        std::optional<DomainProblem> problem{};
        std::optional<DomainState> state{};

        /// Resolve every host field before any device placement begins.
        /// The caller coordinates exceptions once across all participants.
        void Initialize(std::string name, FiniteVolume spatial, const Diagnostics::SetupProgress &progress)
        {
            problem.emplace(std::move(name), std::move(resources.equation), std::move(spatial));
            state.emplace(*problem, inputs.settings, resources.workers, inputs.initialConservative, progress);
            problem->admissibility.emplace(problem->finiteVolume.PrepareAdmissibility(resources.workers));
        }

        DNDS_LOCAL_OPERATOR static PendingSetup Resolve(const std::string &name, const DomainSettings &settings,
                                                        int threadSupport)
        {
            ResolvedExecutionPlan::Resolve({{name, {0}}, settings});
            auto resources = PhysicsResources::Resolve(settings.equation, OMP::DistributedThreads());
            const auto &schema = resources.equation.Schema();
            index width = 0;
            for (const auto &block : schema.blocks)
                width += index(block.components.size());
            settings.implicit.ValidateComponents(width);
            schema.ResolveComponents(settings.implicit.ResolveResidualComponents(resources.equation.IsACM()));
            for (const auto &term : settings.implicit.convergenceConditions)
                schema.ResolveComponents(term.components);
            settings.execution.ValidateMPIThreadSupport(threadSupport);
            auto inputs = ResolvePhysicalStateInputs(settings, resources.equation, resources.workers);
            return {std::move(resources), std::move(inputs)};
        }

        FiniteVolumePreparation::Input SpatialInput(PreparedDomainGeometry geometry, const TimeSettings &time,
                                                    Diagnostics::SetupProgress progress, const std::shared_ptr<RankExecution> &rank) const
        {
            return {std::move(geometry), DomainProblem::SpatialSettings(inputs.settings, time), resources.equation, std::move(progress),
                    rank ? rank->PayloadWorker(inputs.settings.execution) : nullptr};
        }

        static PendingSetup Single(const std::string &name, const DomainSettings &settings, PreparedDomainGeometry geometry,
                                   const TimeSettings &time, const Diagnostics::SetupProgress &progress, const std::shared_ptr<RankExecution> &rank)
        {
            std::optional<PendingSetup> result;
            MPI::LocalStage(MPIInfo(geometry.Communicator()), [&]
                            {
                geometry.Validate();
                result.emplace(Resolve(name, settings, MPI::GetMPIThreadLevel()));
                // A standalone Domain can receive resolved Simulation settings.
                // Keep its own solver checks when no rank controller is bound.
                if (!rank)
                    result->inputs.settings.coordinatedLinear = false; });
            if (AdmitDomainActivity(MPIInfo(geometry.Communicator()), {{std::cref(geometry), result->resources.equation.HasRANS(),
                                                                        result->inputs.settings.implicit.collectiveChecks}}))
                EnsureDomainWallDistance(geometry.UnstructuredOwner(), result->inputs.settings, progress);
            const MPIInfo control(geometry.Communicator());
            std::vector<std::optional<FiniteVolumePreparation::Input>> pending;
            MPI::LocalStage(control, [&]
                            { pending.emplace_back(result->SpatialInput(std::move(geometry), time, progress, rank)); });
            auto plans = FiniteVolumePreparation::Build(control, std::move(pending));
            ValidateIndependentGeometry(plans.front().value(), result->resources.equation);
            MPI::LocalStage(control, [&]
                            { result->Initialize(name, std::move(plans.front().value()), progress); });
            return std::move(result.value());
        }
    };

    Domain::Domain(std::string name, PreparedDomainGeometry geometry, const DomainSettings &settings, const TimeSettings &time,
                   Diagnostics::SetupProgress progress, std::shared_ptr<RankExecution> rank)
        : Domain(PendingSetup::Single(name, settings, std::move(geometry), time, progress, rank), time, progress, rank)
    {
        DomainInitialization::Standalone(*this, progress);
    }

    Domain::Domain(PendingSetup setup, const TimeSettings &time,
                   Diagnostics::SetupProgress progress, std::shared_ptr<RankExecution> rank)
        : _problem(std::move(setup.problem.value())), _state(std::move(setup.state.value())),
          _execution(_problem, _state, setup.inputs.settings.execution,
                     std::move(setup.resources.workers), progress, false, std::move(rank)),
          _timeSettings(time)
    {
        const auto &settings = _problem.finiteVolume.Settings();
        _sourceStrang = time.sourceSplitting == "strang" && setup.inputs.settings.equation.source == "chemical";
        _state.exactReconstructionRollback = time.exactReconstructionRollback;
        _reactorControls = time.reactor;
        _positivity = settings.numerics.positivity;
        _state.accepted.RequireSchema(_problem.equation.Schema());
        _fluxMeanEpochs.resize(_state.accepted.PhysicalFieldNumber());
        DNDS_check_throw_info(_problem.finiteVolume.Metrics().Dimension() == settings.mesh.dimension, "Cauchy config/mesh dimension differs");
    }

    std::vector<std::unique_ptr<Domain>> DomainInitialization::Build(
        const SimulationConfig &config, const DomainPlacement &placement, const std::shared_ptr<RankExecution> &rank,
        std::vector<std::optional<PreparedDomainGeometry>> sources,
        const std::vector<std::optional<Diagnostics::SetupProgress>> &progress,
        OptionalRef<std::vector<DomainSetupTimings>> timings)
    {
        const auto control = placement.ControlContext();
        const auto members = placement.LocalDomains();
        std::vector<std::unique_ptr<Domain>> domains;
        std::vector<std::optional<Domain::PendingSetup>> prepared;
        std::vector<DomainActivityInput> activity;
        std::vector<Input> local;
        std::vector<index> membership;
        bool gauges = false;
        auto observer = [&](index id)
        { return progress.empty() ? Diagnostics::SetupProgress{} : progress.at(id).value(); };
        MPI::LocalStage(MPIInfo(control->Communicator()), [&]
                        {
            const auto n=config.Domains().size();
            DNDS_check_throw_info(rank && n==sources.size() && (!timings || timings->size()==n) &&
                                  (progress.empty() || progress.size()==n),"invalid domain construction slots");
            domains.resize(n);
            prepared.resize(n);
            activity.resize(n);
            local.reserve(members.size());
            const int threadSupport = MPI::GetMPIThreadLevel();
            for (const auto &definition:config.Domains())
            {
                membership.push_back(index(definition.placement.ranks.size()));
                gauges|=MayNeedDatum(definition.settings);
            }
            for(auto id:members)
            {
                const auto started=MPI_Wtime();
                const auto &domain=config.Domains()[id];
                if(!progress.empty()) DNDS_check_throw_info(progress[id],"missing domain setup observer");
                sources[id].value().Validate();
                prepared[id].emplace(Domain::PendingSetup::Resolve(domain.placement.name, domain.settings, threadSupport));
                activity[id]={std::cref(sources[id].value()),prepared[id]->resources.equation.HasRANS(),
                              prepared[id]->inputs.settings.implicit.collectiveChecks};
                if(timings) timings->at(id).domainSetup=MPI_Wtime()-started;
            } }, "another rank rejected domain physics or initial data");
        const MPIInfo group(control->Communicator());
        if (AdmitDomainActivity(group, activity))
        {
            std::vector<std::optional<DomainWallInput>> walls;
            MPI::LocalStage(group, [&]
                            {
                walls.resize(activity.size());
                for(const auto id:members)
                {
                    const auto &a=activity[id];
                    if(a.rans && !a.source->IsCartesian() && !a.source->Activity())
                        walls[id].emplace(DomainWallInput{*a.source->UnstructuredOwner(),prepared[id]->inputs.settings,observer(id)});
                } });
            EnsureDomainWallDistances(group, walls, control);
        }
        // Retain the physical resources for all slots until the spatial
        // controller has admitted the complete boundary inventory.
        std::vector<std::optional<FiniteVolumePreparation::Input>> pending;
        MPI::LocalStage(group, [&]
                        {
            pending.resize(sources.size());
            for (auto id : members)
            {
                auto &input = pending[id].emplace(prepared[id]->SpatialInput(std::move(sources[id].value()), config.Time(), observer(id), rank));
                if (timings) input.seconds = std::ref(timings->at(id).domainSetup);
            } });
        auto plans = FiniteVolumePreparation::Build(*control, *rank, std::move(pending));
        // Independent Cartesian ACM masks share the component rounds across
        // all participating domain groups. Charge shared setup once per rank.
        const auto startedAdmission = MPI_Wtime();
        std::vector<std::optional<IndependentGeometryInput>> admission;
        MPI::LocalStage(group, [&]
                        {
            admission.resize(plans.size());
            for (auto id : members)
                admission[id].emplace(IndependentGeometryInput{plans[id].value(), prepared[id]->resources.equation}); });
        ValidateIndependentGeometries(control, admission);
        const real admissionShare = members.empty() ? 0 : (MPI_Wtime() - startedAdmission) / members.size();
        MPI::LocalStage(group, [&]
                        {
            for(auto id:members)
            {
                const auto started=MPI_Wtime();
                prepared[id]->Initialize(config.Domains()[id].placement.name,std::move(plans[id].value()),observer(id));
                if(timings) timings->at(id).domainSetup+=admissionShare+MPI_Wtime()-started;
            } }, "a domain failed to initialize its fields");
        Geom::Setup::PrepareGroups(control, members, [&](index id)
                                   {
            const auto started=MPI_Wtime();
            domains[id].reset(new Domain(std::move(prepared[id].value()),config.Time(),observer(id),rank));
            if(timings) timings->at(id).domainSetup+=MPI_Wtime()-started; }, "domain placement failed on another rank");
        prepared.clear();
        MPI::LocalStage(MPIInfo(control->Communicator()), [&]
                        {
            for(auto id:members)
                local.push_back({size_t(id),*domains[id],observer(id),timings ? OptionalRef<real>(timings->at(id).domainSetup) : nullptr}); });
        Complete(control, *rank, local, membership, gauges, config.Domains().front().settings.execution.nonlinearReduction == "nccl");
        return domains;
    }

    void DomainInitialization::BindSpatial(const MPIInfo &control, const std::vector<Input> &local, size_t count)
    {
        const auto start = MPI_Wtime();
        std::vector<std::optional<SpatialPreparation::Input>> slots;
        std::vector<Diagnostics::SetupProgress::Scope> stages;
        MPI::LocalStage(control, [&]
                        {
            slots.resize(count);
            for (const auto &input : local)
            {
                auto &d = input.domain;
                auto &slot=slots.at(input.slot);
                DNDS_check_throw_info(!slot, "duplicate domain in spatial setup");
                stages.emplace_back(input.progress.Stage("state/workspace", "reconstruction and workspace halos"));
                const auto &fv=d.Discretization();
                slot.emplace(SpatialPreparation::Input{fv, d._state.trial, d.ChemicalWorkers(),
                                                       DomainExecution::WorkspaceSettings(fv.Settings()), std::cref(d._state.accepted)});
            } }, "invalid domain spatial setup on another rank");
        auto ready = SpatialPreparation::Build(control, slots);
        // Shared setup time is charged once per rank. A domain's
        // contribution is its share of this batch, never a separate wait.
        const real share = local.empty() ? 0 : (MPI_Wtime() - start) / local.size();
        for (const auto &input : local)
        {
            auto &result = ready[input.slot];
            input.domain._state.reconstruction = std::move(result.reconstruction);
            input.domain._execution.workspace = std::move(result.workspace);
            if (input.seconds)
                *input.seconds += share;
        }
    }

    void DomainInitialization::Complete(const std::shared_ptr<Runtime::CommunicationContext> &control, RankExecution &rank,
                                        const std::vector<Input> &local, const std::vector<index> &membership, bool gauges, bool nccl)
    {
        BindSpatial(MPIInfo(control->Communicator()), local, membership.size());
        struct Datum
        {
            const Input &input;
            NonlinearOperators arithmetic;
            std::shared_ptr<LocalNorm> integral;
            std::function<std::vector<real>()> read;
        };
        auto &engine = rank.Engine();
        const auto &lane = rank.Compute();
        // A standalone caller may supply rank-dependent policy values.
        // Pack each domain into a separate minimum/negative-minimum slot.
        constexpr index policyWidth = 16;
        constexpr index width = policyWidth + 2;
        std::vector<real> bounds(membership.size() * width, std::numeric_limits<real>::infinity());
        control->LocalStage([&]
                            {
            for(auto &input:local)
            {
                auto &d=input.domain;
                const auto &time=d._timeSettings;
                const auto &settings=d.Discretization().Settings();
                const auto &policy=time.positivity;
                policy.Validate();
                d._timePP=policy;
                d._timeCompressionPower=settings.implicit.positivity.compressionPower;
                auto *dst=bounds.data()+width*input.slot;
                const std::array<real,policyWidth/2> controls{real(policy.enabled),policy.relax,policy.scale,policy.increaseLimit,
                              real(d._timeCompressionPower),real(time.steady),real(MayNeedDatum(settings)),real(nccl)};
                for(real x : controls)
                {
                    *dst++=x;
                    *dst++=-x;
                }
                if(d.Discretization().Equation().HasRANS())
                {
                    const auto &distances=d.Discretization().Metrics().WallDistance().value();
                    dst[0]=distances.LocalMinimumCellCenterDistance();
                    dst[1]=distances.LocalMinimumFirstLayerDistance();
                }
            } }, "local time setup failed on another rank");
        NumericalReductions(control).Reduce<Runtime::Reduction::Min>(SpanView<real>{bounds.data(), index(bounds.size())});
        for (size_t slot = 0; slot < membership.size(); ++slot)
            for (size_t j = slot * width; j < slot * width + policyWidth; j += 2)
                DNDS_check_throw_info(bounds[j] == -bounds[j + 1], "physical timestep policy differs between domain ranks");

        // These diagnostics share the policy reduction. No collective is
        // conditional on a logger or on local ownership of wall cells.
        for (const auto &input : local)
        {
            const auto &fv = input.domain.Discretization();
            if (!input.progress || !fv.Equation().HasRANS())
                continue;
            const auto &settings = fv.Settings();
            const auto *minimum = bounds.data() + input.slot * width + policyWidth;
            auto setupStage = input.progress.Stage("FV/RANS-geometry");
            auto wallDistanceReport = input.progress.Stage("FV/wall-center-distance", fmt::format(
                                                                                          "global min {:.9e}, quadrature samples use {}", minimum[0],
                                                                                          settings.numerics.cellCenterWallDistanceForQuadrature ? "cell center" : "quadrature policy"));
            if (std::isfinite(minimum[1]))
            {
                auto report = input.progress.Stage("FV/first-layer-distance", fmt::format("{} global min {:.9e}",
                                                                                          settings.numerics.firstLayerWallDistanceMethod, minimum[1]));
            }
        }

        std::vector<Datum> data;
        std::optional<PackedSums> sums;
        if (gauges)
        {
            NumericalParticipants participants(control, local.empty() ? std::nullopt : std::optional(rank.Device()), nccl);
            if (participants.Participates())
            {
                std::vector<PackedSums::Slot> slots;
                for (auto count : membership)
                    slots.push_back({2, count});
                sums.emplace(participants, rank.Device(), std::move(slots));
            }
            std::vector<PackedSums::Contribution> contributions;
            control->LocalStage([&]
                                {
                for(const auto &input:local)
                {
                    auto &d=input.domain;
                    const auto &fv=d.Discretization();
                    // Connected components receive their own datum after
                    // receiver connectivity has been established.
                    if(!MayNeedDatum(fv.Settings()) || fv.HasPressureBoundary() || fv.HasInterfaces()) continue;
                    data.push_back({input,NonlinearOperators(fv.Metrics(),*d._problem.admissibility,lane.Context()),
                                    std::make_shared<LocalNorm>(2,rank.Device()),{}});
                    auto &record=data.back();
                    record.read=record.arithmetic.SubmitLocalPressure({engine,lane},d.Dofs(),record.integral);
                    contributions.push_back({input.slot,record.integral->Local()});
                } }, "initial pressure observation failed");
            // Control-only CUDA ranks must learn of any rejected numerical
            // membership before entering the following setup providers.
            Geom::Setup::PreparationFailures failure;
            try
            {
                if (sums)
                    sums->Combine(rank, contributions);
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("initial pressure batch failed");
                failure.Record();
            }
            failure.Agree(control, "initial pressure batch failed on another rank");
        }
        control->LocalStage([&]
                            {
            for(auto &record:data)
            {
                auto &d=record.input.domain;
                record.integral->Publish(sums->Read(record.input.slot));
                const auto value=record.read();
                DNDS_check_throw_info(value[1]>0 && std::isfinite(value[0]/value[1]),"invalid initial pressure gauge integral");
                const auto mean=value[0]/value[1];
                const auto &fv=d.Discretization();
                const auto target=fv.Settings().equation.acmPressureMean;
                d._state.pressureGauge=std::make_shared<real>(target.value_or(mean));
                if(target)
                {
                    NonlinearOperatorDetail::SubmitPressureOffset(engine,lane,d.Dofs(),*target-mean,fv.Metrics());
                    EquationDofOperations::Copy(engine,lane,d._state.trial,d.Dofs());
                }
            }
            for(auto &input:local)
            {
                auto &d=input.domain;
                const auto &fv=d.Discretization();
                if(fv.HasRANSWallFunctionTargets()) fv.ApplyRANSWallFunction(engine,lane,d.Dofs(),d._state.time);
                DNDS_check_throw_info(d.LocalAdmissible(d.Dofs()),"Cauchy initial means violate density or minimum-temperature internal-energy bounds");
                d.PrepareImplicit(fv.Settings(),d._timeSettings,MPIInfo(d.Communicator()).rank);
            } }, "a domain rejected its initial state");
        BindImplicit(control, rank, local, membership.size());
        BindStatistics(MPIInfo(control->Communicator()), local);
    }
}
