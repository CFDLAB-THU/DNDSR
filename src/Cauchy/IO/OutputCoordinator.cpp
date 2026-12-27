#include "Cauchy/IO/OutputCoordinator.hpp"
#include "Cauchy/IO/OutputStaging.hpp"
#include "Cauchy/Core/HistoryBatch.hpp"

#include "Cauchy/IO/AsyncOutput.hpp"
#include "Cauchy/IO/PreparedImmersedWall.hpp"
#include "Cauchy/IO/BoundaryName.hpp"
#include "Cauchy/IO/ProgressOutput.hpp"
#include "DNDS/Algebra/AmgXDiagnostics.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "Geom/Setup/PreparationBatch.hpp"
#include <fmt/format.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <filesystem>
#include <fstream>
#include <limits>

namespace DNDS::Cauchy
{
    namespace
    {
        Json ImmersedArtifact(const std::string &prefix, index domain, index sequence)
        {
            return {{"kind", "immersedWall"}, {"domain", domain}, {"path", prefix + "_ibm.vtkhdf"}, {"schema", "dndsr.cauchy.immersed-wall.v1"}, {"sequence", sequence}};
        }

        constexpr auto missingFluxTime = std::numeric_limits<real>::lowest();

        real LocalFluxTime(const Domain &domain, bool internal)
        {
            const auto origin = domain.VisualizationFluxOrigin(internal);
            return origin ? origin->evaluationTime : missingFluxTime;
        }

        Json BoundaryArtifact(const std::string &prefix, real observationTime)
        {
            const bool facialFluxes = observationTime != missingFluxTime;
            Json artifact{{"kind", "boundary"}, {"path", prefix + "_bnd.vtkhdf"}, {"schema", "dndsr.cauchy.boundary.v1"}, {"facialFluxes", {{"available", facialFluxes}}}};
            if (facialFluxes)
                artifact["facialFluxes"].update({{"observationTime", observationTime},
                                                 {"sign", "negative_outward_rhs_flux"},
                                                 {"normalization", "rhs_quadrature_area_average"}});
            return artifact;
        }

        Json CsvRowToJson(const CsvRow &row)
        {
            Json values = Json::object();
            const auto &columns = row.Columns();
            const auto &cells = row.Cells();
            for (size_t i = 0; i < cells.size(); ++i)
                std::visit([&](const auto &value)
                           {
                    using T = std::decay_t<decltype(value)>;
                    if constexpr (!std::is_same_v<T, std::monostate>)
                        values[columns[i].name] = value; }, cells[i]);
            return values;
        }

        Json GatherJsonArrays(const MPIInfo &mpi, const Json &local)
        {
            const auto encoded = local.dump();
            DNDS_check_throw_info(encoded.size() <= size_t(INT_MAX),
                                  "Cauchy manifest contribution is too large");
            const int count = int(encoded.size());
            std::vector<int> counts(mpi.rank == 0 ? size_t(mpi.size) : 0);
            MPI_Gather(&count, 1, MPI_INT, counts.data(), 1, MPI_INT, 0,
                       mpi.comm);
            std::vector<int> offsets;
            std::vector<char> bytes;
            if (mpi.rank == 0)
            {
                offsets.resize(size_t(mpi.size));
                int total = 0;
                for (int rank = 0; rank < mpi.size; ++rank)
                {
                    offsets[rank] = total;
                    DNDS_check_throw_info(
                        counts[rank] <= INT_MAX - total,
                        "Cauchy manifest gather is too large");
                    total += counts[rank];
                }
                bytes.resize(size_t(total));
            }
            MPI_Gatherv(encoded.data(), count, MPI_CHAR, bytes.data(),
                        counts.data(), offsets.data(), MPI_CHAR, 0, mpi.comm);
            Json result = Json::array();
            if (mpi.rank == 0)
                for (int rank = 0; rank < mpi.size; ++rank)
                {
                    const auto contribution = Json::parse(
                        bytes.data() + offsets[rank],
                        bytes.data() + offsets[rank] + counts[rank]);
                    for (const auto &entry : contribution)
                        result.push_back(entry);
                }
            return result;
        }

        Json BroadcastJson(const MPIInfo &mpi, const Json &rootPayload)
        {
            std::string encoded;
            int length = 0;
            if (mpi.rank == 0)
            {
                encoded = rootPayload.dump();
                DNDS_check_throw_info(encoded.size() <= size_t(INT_MAX),
                                      "Cauchy control broadcast payload is too large");
                length = int(encoded.size());
            }
            MPI_Bcast(&length, 1, MPI_INT, 0, mpi.comm);
            if (mpi.rank != 0)
                encoded.resize(size_t(length));
            if (length > 0)
                MPI_Bcast(encoded.data(), length, MPI_CHAR, 0, mpi.comm);
            return length > 0 ? Json::parse(encoded) : Json();
        }
    }

    struct OutputCoordinator::Data
    {
        Simulation &simulation;
        // The CLI counts time.steps from launch, while Step() includes the restored checkpoint.
        const uint64_t launchStep = simulation.Step();
        const SimulationConfig &config;
        MPIInfo mpi;
        real started;
        RunControl *control;
        std::function<void()> pollInput;
        const std::chrono::steady_clock::time_point progressStart = std::chrono::steady_clock::now();
        const real progressOffset = MPI_Wtime() - started;
        std::optional<real> stepStarted;
        real stepWallSeconds = 0;
        OutputSettings output;
        TimeSettings time;
        Json currentConfigJson;
        index domains;
        OutputPlan plan;
        OutputControllerState state;
        std::shared_ptr<OperationalLogger> logger;
        std::vector<std::unique_ptr<ProgressOutputController>> progress;
        std::vector<index> allocationWarmup;
        std::vector<std::vector<BoundaryIntegrationSpec>> boundarySpecs;
        std::vector<std::vector<int>> boundaryZones;
        std::vector<real> baselines;
        uint64_t nextCheckpointTime = 0, nextVisualizationTime = 0;
        index internalCheckpointInterval = 0,
              internalVisualizationInterval = 0;
        bool continueOutput = false, finalized = false, allocationReportWritten = false;
        bool iterationStop = false;
        bool warnedMultiDomainIterationStop = false;
        index wallSequence = 0;
        std::optional<LiveSnapshotRequest> pendingInternalSnapshot;
        index lastObservedStage = -1, lastObservedIteration = -1;
        std::string stopCheckpoint;
        std::unique_ptr<AsyncOutput> asynchronous;

        Data(Simulation &simulationIn, const SimulationConfig &configIn,
             MPIInfo mpiIn, real startedIn, RunControl *controlIn,
             std::function<void()> pollInputIn)
            : simulation(simulationIn), config(configIn), mpi(mpiIn),
              started(startedIn), control(controlIn), pollInput(std::move(pollInputIn)),
              output(config.Output()), time(config.Time()),
              currentConfigJson(config.Root()),
              domains(index(config.Domains().size())), plan(output, domains),
              progress(size_t(domains)), allocationWarmup(size_t(domains), output.diagnostics.allocationWarmupSteps),
              boundarySpecs(size_t(domains)),
              boundaryZones(size_t(domains)), baselines(size_t(domains), 0),
              internalCheckpointInterval(output.implicit.checkpointInterval),
              internalVisualizationInterval(
                  output.implicit.visualizationInterval < 0
                      ? output.implicit.checkpointInterval
                      : output.implicit.visualizationInterval)
        {
            for (index iDomain = 0; iDomain < domains; ++iDomain)
            {
                boundarySpecs[size_t(iDomain)] =
                    ResolveBoundaryIntegrationSpecs(config.Domains()[size_t(iDomain)].settings);
                for (const auto &spec : boundarySpecs[size_t(iDomain)])
                    boundaryZones[size_t(iDomain)].push_back(spec.zone);
            }
            // A dislocated domain root need not be world rank zero. Let each
            // actual history writer print its own domain's progress without
            // gathering residuals or adding collectives to the output path.
            bool domainProgressWriter = false;
            for (index iDomain = 0; iDomain < domains; ++iDomain)
                domainProgressWriter |= simulation.Local(iDomain) &&
                                        simulation.Placement().DomainRank(iDomain) == 0;
            logger = std::make_shared<OperationalLogger>(output, mpi.rank, domainProgressWriter);
            const auto &restored = simulation.RestoredOutputController();
            continueOutput = restored && restored->is_object() &&
                             restored->value("prefix", std::string{}) ==
                                 output.prefix;
            state = restored ? plan.RestoreState(*restored, simulation.Time())
                             : plan.InitialState(simulation.Time());
            if (state.boundaryHistory.size() < size_t(domains))
                state.boundaryHistory.resize(size_t(domains));
            nextCheckpointTime = state.nextCheckpointTime;
            nextVisualizationTime = state.nextVisualizationTime;
            InitializeFiles();
            if (output.asynchronous)
                asynchronous = std::make_unique<AsyncOutput>(simulation);
            if (!continueOutput)
                Record(0, 0, {}, false, false, true);
            if (output.diagnostics.allocationWarmupSteps >= 0)
                MaybeReportAllocations();
            // Publish callbacks only after fallible output/resource setup.
            // A failed constructor has no Data destructor to withdraw them.
            InstallObservers();
            // Only a stationary steady IBM keeps its wall publication fixed
            // while the iteration control hook is active.
            if (control && config.Domains().front().settings.immersedWall.SupportsIterationBoundary(time.steady))
                simulation._stopAfterCorrection = [this](index stage, index completedIteration)
                {
                    iterationStop = PollControl(ControlBoundary::Iteration, false, stage, completedIteration) == RunStop::Requested;
                    return iterationStop;
                };
            PublishStatus("running");
        }

        ~Data() noexcept
        {
            simulation._stopAfterCorrection = {};
            simulation._observePublication = {};
            if (asynchronous)
            {
                if (std::uncaught_exceptions())
                    MPI::AbortIfSolverFailure("solver unwinding with asynchronous output");
                try
                {
                    asynchronous->Drain();
                }
                catch (...)
                {
                    MPI::AbortIfSolverFailure("asynchronous output drain failed during teardown");
                }
            }
            // Domain callbacks capture this owner. Withdraw them before logger,
            // CSV and scheduling state can disappear.
            try
            {
                Visit([&](index, Domain &domain)
                      { domain.SetProgressObserver({}); });
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("output observer cleanup failed during teardown");
            }
        }

        void PublishStatus(const std::string &runState, const Json &extra = Json::object()) const
        {
            if (!control || mpi.rank != 0)
                return;
            Json status{
                {"state", runState},
                {"step", simulation.Step()},
                {"launchStep", launchStep},
                {"stage", lastObservedStage},
                {"iteration", lastObservedIteration},
                {"time", simulation.Time()},
                {"wallSeconds", MPI_Wtime() - started},
                {"steady", time.steady},
                {"targetSteps", time.steps},
                {"physicalTimeTarget", time.tEnd},
                {"wallLimitSeconds", time.wallSeconds},
                {"domains", domains},
                {"prefix", output.prefix},
                {"runManifest", plan.RunManifestPath()}};
            if (extra.is_object())
                status.update(extra);
            control->UpdateStatus(status);
        }

        void ApplyLiveConfigRequests(const std::vector<LiveConfigRequest> &requests,
                                     ControlBoundary boundary, index stage, index completedIteration)
        {
            const uint64_t curStep = boundary == ControlBoundary::Iteration
                                         ? simulation.Step() + 1
                                         : simulation.Step();

            for (const auto &req : requests)
            {
                LiveConfigCategory category = LiveConfigCategory::Output;
                Json normalized = Json::object();
                const auto [ok, error] = RunControl::ValidatePatch(currentConfigJson, req.patch, category, normalized);
                if (!ok)
                {
                    if (control && mpi.rank == 0)
                    {
                        control->RecordRejectedConfig(req.revision, error, curStep, stage, completedIteration);
                        logger->Warn(fmt::format("Rejected live config revision {}: {}", req.revision, error));
                    }
                    continue;
                }

                const real prevCkptTime = output.checkpointTimeInterval;
                const real prevVisTime = plan.VisualizationTimeInterval();
                bool outputChanged = false;
                bool implicitChanged = false;
                std::vector<bool> domainPseudoCFLChanged(size_t(domains), false);

                for (const auto &[pointer, value] : normalized.items())
                {
                    (void)value;
                    if (pointer.rfind("/output/", 0) == 0)
                        outputChanged = true;
                    else if (pointer.rfind("/domains/", 0) == 0)
                    {
                        const auto rest = pointer.substr(std::string("/domains/").size());
                        const auto slash = rest.find('/');
                        if (slash != std::string::npos)
                        {
                            const auto d = index(std::stoll(rest.substr(0, slash)));
                            if (d >= 0 && d < domains)
                            {
                                implicitChanged = true;
                                if (pointer == "/domains/" + std::to_string(d) + "/settings/implicit/pseudoCFL")
                                    domainPseudoCFLChanged[size_t(d)] = true;
                            }
                        }
                    }
                }

                currentConfigJson = RunControl::ApplyNormalizedPatchToJson(currentConfigJson, normalized);
                time = currentConfigJson.at("time").get<TimeSettings>();
                output = currentConfigJson.at("output").get<OutputSettings>();

                if (outputChanged)
                {
                    plan = OutputPlan(output, domains);
                    internalCheckpointInterval = output.implicit.checkpointInterval;
                    internalVisualizationInterval =
                        output.implicit.visualizationInterval < 0
                            ? output.implicit.checkpointInterval
                            : output.implicit.visualizationInterval;
                    if (output.checkpointTimeInterval != prevCkptTime)
                        nextCheckpointTime = OutputPlan::NextTimeOrdinal(simulation.Time(), output.checkpointTimeInterval);
                    if (plan.VisualizationTimeInterval() != prevVisTime)
                        nextVisualizationTime = OutputPlan::NextTimeOrdinal(simulation.Time(), plan.VisualizationTimeInterval());
                    Visit([&](index iDomain, Domain &domain)
                          {
                              progress[size_t(iDomain)]->UpdateSettings(output);
                              domain.UpdateProgressCadence(
                                  output.historyStateBounds ? output.implicit.historyInterval : 0,
                                  boundaryZones[size_t(iDomain)].empty() ? 0 : output.implicit.historyInterval,
                                  output.implicit.consoleInterval > 0); });
                }

                if (implicitChanged)
                {
                    std::vector<ImplicitSettings> settings;
                    for (const auto &domain : currentConfigJson.at("domains"))
                        settings.push_back(domain.at("settings").at("implicit").get<ImplicitSettings>());
                    simulation.ApplyLiveImplicitSettings(settings, domainPseudoCFLChanged);
                }

                if (control && mpi.rank == 0)
                {
                    control->RecordAppliedConfig(req.revision, currentConfigJson, curStep, stage, completedIteration);
                    logger->Info(fmt::format("Applied live {} config revision {} at {} boundary: {}",
                                             ToString(category), req.revision, ToString(boundary), normalized.dump()));
                }
            }
            PublishStatus("running");
        }

        RunStop PollControl(ControlBoundary boundary, bool wallLimitReached, index stage = -1, index completedIteration = -1)
        {
            if (pollInput)
                pollInput();
            const bool allowIterationStop =
                domains == 1 &&
                simulation.Placement().Group(0).ranks.size() == size_t(mpi.size);
            bool localRequestedStop = false;
            if (control)
            {
                if (boundary == ControlBoundary::Step)
                    localRequestedStop = control->StopRequested(ControlBoundary::Step, time.steady);
                else if (allowIterationStop)
                    localRequestedStop = control->StopRequested(ControlBoundary::Iteration, time.steady);
                else if (control->StopRequested(ControlBoundary::Iteration, time.steady) &&
                         mpi.rank == 0 && !warnedMultiDomainIterationStop)
                {
                    warnedMultiDomainIterationStop = true;
                    logger->Warn("Iteration-boundary stop requires a single full-rank domain; deferring stop to step boundary");
                }
            }
            const int localStop = localRequestedStop ? int(RunStop::Requested)
                                  : wallLimitReached ? int(RunStop::WallLimit)
                                                     : int(RunStop::None);

            std::vector<LiveConfigRequest> localPatches;
            std::optional<LiveSnapshotRequest> localSnapshot;
            if (control && mpi.rank == 0)
            {
                localPatches = control->TakePendingConfigPatches(boundary);
                localSnapshot = control->TakePendingSnapshot(boundary);
            }

            int flags[3]{localStop, int(!localPatches.empty()), int(localSnapshot.has_value())};
            simulation._controlReductions.Reduce<Runtime::Reduction::Max>(SpanView<int>{flags, 3});

            if (flags[1] != 0)
            {
                Json encoded = Json::array();
                if (mpi.rank == 0)
                    for (const auto &req : localPatches)
                        encoded.push_back({{"revision", req.revision},
                                           {"applyAt", ToString(req.applyAt)},
                                           {"category", ToString(req.category)},
                                           {"patch", req.patch}});
                const Json broadcast = BroadcastJson(mpi, encoded);
                std::vector<LiveConfigRequest> agreed;
                agreed.reserve(broadcast.size());
                for (const auto &item : broadcast)
                {
                    LiveConfigRequest req;
                    req.revision = item.at("revision").get<uint64_t>();
                    req.applyAt = ParseControlBoundary(item.at("applyAt").get<std::string>()).value_or(boundary);
                    req.category = item.at("category").get<std::string>() == "steering"
                                       ? LiveConfigCategory::Steering
                                       : LiveConfigCategory::Output;
                    req.patch = item.at("patch");
                    agreed.push_back(std::move(req));
                }
                ApplyLiveConfigRequests(agreed, boundary, stage, completedIteration);
            }

            if (flags[2] != 0)
            {
                int64_t snapEncoded[4]{};
                if (mpi.rank == 0 && localSnapshot)
                {
                    snapEncoded[0] = int64_t(localSnapshot->id);
                    snapEncoded[1] = int64_t(localSnapshot->checkpoint);
                    snapEncoded[2] = int64_t(localSnapshot->visualization);
                    snapEncoded[3] = int64_t(localSnapshot->memory);
                }
                MPI_Bcast(snapEncoded, 4, MPI_INT64_T, 0, mpi.comm);
                LiveSnapshotRequest agreedSnap{uint64_t(snapEncoded[0]), boundary,
                                               snapEncoded[1] != 0, snapEncoded[2] != 0, snapEncoded[3] != 0};
                const bool atStep = boundary == ControlBoundary::Step;
                const auto step = simulation.Step() + (atStep ? 0 : 1);
                const auto token = (atStep ? OutputPlan::StepToken(step) : OutputPlan::InternalToken(step, stage, completedIteration)) +
                                   "-live" + std::to_string(agreedSnap.id);
                if (agreedSnap.memory)
                    MPI::LocalStage(mpi, [&]
                                    { ReportAllocations(token); });
                if (atStep)
                {
                    if (agreedSnap.checkpoint || agreedSnap.visualization)
                        WriteSnapshot(token, agreedSnap.checkpoint, agreedSnap.visualization);
                    if (control && mpi.rank == 0)
                        control->RecordAppliedSnapshot(agreedSnap.id, simulation.Step(), -1, -1);
                }
                else
                {
                    if (agreedSnap.checkpoint && domains > 1)
                    {
                        if (mpi.rank == 0)
                            logger->Warn("Skipping requested internal checkpoint because it requires a single domain");
                        agreedSnap.checkpoint = false;
                    }
                    if (agreedSnap.checkpoint || agreedSnap.visualization)
                        pendingInternalSnapshot = agreedSnap;
                    else if (agreedSnap.memory && control && mpi.rank == 0)
                        control->RecordAppliedSnapshot(agreedSnap.id, step, stage, completedIteration);
                }
            }

            const auto stop = RunStop(flags[0]);
            if (stop == RunStop::Requested && control && mpi.rank == 0)
                control->RecordStopApplied(
                    boundary == ControlBoundary::Iteration ? simulation.Step() + 1 : simulation.Step(),
                    stage, completedIteration,
                    ToString(boundary));
            return stop;
        }

        RunStop PollStop(bool wallLimitReached)
        {
            return PollControl(ControlBoundary::Step, wallLimitReached);
        }

        template <class Action>
        void Visit(Action &&action)
        {
            for (index iDomain = 0; iDomain < domains; ++iDomain)
                if (simulation.Local(iDomain))
                    action(iDomain, simulation.GetDomain(iDomain));
        }

        void ReportAllocations(const std::string &token)
        {
            // Explicit host output boundary. Rank-local files require no new
            // agreement/gather and do not interrupt a queued numerical region.
            const std::filesystem::path prefix(output.prefix);
            const auto name = (prefix.parent_path() / "memory" /
                               (prefix.filename().string() + "-memory-R" + std::to_string(mpi.rank) + token + ".txt"))
                                  .string();
            std::ofstream file(name);
            DNDS_check_throw_info(bool(file), "cannot open allocation report: " + name);
            Runtime::AllocationDiagnostics::Snapshot().Dump(file);
            if (const auto amgx = Algebra::AmgXPreconditioner::ProcessMemorySnapshot())
                file << "AmgX memory accounting: " << Algebra::AmgXMemoryReport(*amgx) << '\n';
            file << "Other provider and driver allocations are outside Runtime accounting (unknown bytes)\n";
            file.flush();
            DNDS_check_throw_info(bool(file), "failed to write allocation report: " + name);
        }
        void MaybeReportAllocations()
        {
            const index warmup = output.diagnostics.allocationWarmupSteps;
            if (output.diagnostics.allocations && !allocationReportWritten &&
                (warmup < 0 ? (!time.steady && time.method == "ssprk3")
                            : simulation.Step() >= uint64_t(warmup)))
            {
                ReportAllocations(OutputPlan::StepToken(simulation.Step()));
                allocationReportWritten = true;
            }
        }

        void InitializeFiles()
        {
            MPI::LocalStage(mpi, [&]
                            {
                if (mpi.rank == 0)
                {
                    const auto parent =
                        std::filesystem::path(output.prefix).parent_path();
                    if (!parent.empty())
                        std::filesystem::create_directories(parent);
                    if (output.diagnostics.allocations)
                        std::filesystem::create_directories(parent / "memory");
                    std::ofstream resolved(plan.ResolvedPath());
                    resolved << currentConfigJson.dump(2) << '\n';
                    DNDS_check_throw_info(
                        bool(resolved),
                        "cannot write resolved Cauchy configuration");
                } });
            // Only the domain writer opens its history. Admit all local
            // writers before the common manifest gather, even on idle ranks.
            Json localDomains;
            MPI::LocalStage(mpi, [&]
                            {
                localDomains = Json::array();
                Visit([&](index iDomain, Domain &domain)
                      {
                    std::function<void(const CsvRow &)> retain;
                    if (control)
                        retain = [this, iDomain](const CsvRow &row)
                        { control->RetainHistory(iDomain, row); };
                    std::vector<BoundaryFluxSinkConfig> bndSinks;
                    bndSinks.reserve(boundarySpecs[size_t(iDomain)].size());
                    for (const auto &spec : boundarySpecs[size_t(iDomain)])
                    {
                        std::optional<CsvLogPosition> bndResume;
                        if (continueOutput && size_t(iDomain) < state.boundaryHistory.size())
                        {
                            const auto it = state.boundaryHistory[size_t(iDomain)].find(spec.canonicalName);
                            if (it != state.boundaryHistory[size_t(iDomain)].end())
                                bndResume = it->second;
                        }
                        std::function<void(int, const CsvRow &)> bndRetain;
                        if (control)
                            bndRetain = [this, iDomain](int zone, const CsvRow &row)
                            { control->UpdateBoundaryLatest(iDomain, zone, CsvRowToJson(row)); };
                        bndSinks.push_back({spec,
                                            plan.BoundaryIntegrationBare(iDomain, spec.canonicalName),
                                            bndResume,
                                            std::move(bndRetain)});
                    }
                    progress[size_t(iDomain)] =
                        std::make_unique<ProgressOutputController>(
                            domain.Equation().Schema(), output,
                            domains == 1 ? std::string{} : domain.Name(), plan.HistoryBare(iDomain),
                            simulation.Placement().DomainRank(iDomain) == 0,
                            logger,
                            continueOutput
                                ? std::optional(state.history.at(
                                      size_t(iDomain)))
                                : std::nullopt,
                            std::move(retain),
                            std::move(bndSinks));
                      });
                for (index iDomain = 0; iDomain < domains; ++iDomain)
                    if (simulation.Local(iDomain) &&
                        simulation.Placement().DomainRank(iDomain) == 0)
                    {
                        const auto &domain = simulation.GetDomain(iDomain);
                        Json bndList = Json::array();
                        for (const auto &spec : boundarySpecs[size_t(iDomain)])
                            bndList.push_back({{"zone", spec.zone},
                                               {"rawName", spec.rawName},
                                               {"canonicalName", spec.canonicalName},
                                               {"csv", plan.BoundaryIntegrationBare(iDomain, spec.canonicalName) + ".csv"},
                                               {"sign", "negative_outward_rhs_flux"}});
                        localDomains.push_back(
                            {{"index", iDomain},
                             {"name", domain.Name()},
                             {"history", plan.HistoryBare(iDomain) + ".csv"},
                             {"eventLog", output.eventLog ? Json(output.prefix + "-events-rank" + std::to_string(mpi.rank) + ".log") : Json()},
                             {"components", EquationComponentNames(
                                                domain.Equation().Schema())},
                             {"boundaryIntegrations", std::move(bndList)}});
                    } });
            const auto manifestDomains = GatherJsonArrays(mpi, localDomains);
            MPI::LocalStage(mpi, [&]
                            {
                if (mpi.rank == 0)
                {
                    if (control)
                        for (const auto &dom : manifestDomains)
                            control->SetBoundaryMetadata(dom.at("index").get<index>(),
                                                         dom.value("boundaryIntegrations", Json::array()));
                    const Json manifest{
                        {"schema", "dndsr.cauchy.run-output.v1"},
                        {"resolvedConfig", plan.ResolvedPath()},
                        {"preflight", {{"localBatchAgreement", config.CheckLocalBatches()},
                                       {"transferBatchAgreement", config.CheckTransferBatches()}}},
                        {"historySchema", output.historyStateBounds ? "dndsr.cauchy.detailed-history.v3" : "dndsr.cauchy.detailed-history.v2"},
                        {"progressStatus",
                         {{"nonlinearIteration", 0},
                          {"implicitStageEnd", 1},
                          {"acceptedStepEnd", 2}}},
                        {"domains", manifestDomains}};
                    std::ofstream file(plan.RunManifestPath());
                    file << manifest.dump(2) << '\n';
                    DNDS_check_throw_info(bool(file),
                                          "cannot write Cauchy run manifest");
                } });
        }

        Json CaptureState()
        {
            std::vector<int64_t> positions;
            std::vector<int> roots;
            Json localBndPositions;
            // A writer can fail on flush. Agree that every local cursor
            // is available before anyone enters the position reductions.
            MPI::LocalStage(mpi, [&]
                            {
                positions.assign(size_t(2 * domains), 0);
                roots.assign(size_t(domains), 0);
                localBndPositions = Json::array();
                Visit([&](index iDomain, Domain &)
                  {
                      progress[size_t(iDomain)]->Flush();
                      if (simulation.Placement().DomainRank(iDomain) == 0)
                      {
                          const auto cursor = progress[size_t(iDomain)]->HistoryPosition();
                          positions[size_t(2 * iDomain)] = cursor.block;
                          positions[size_t(2 * iDomain + 1)] = cursor.line;
                          roots[size_t(iDomain)] = 1;
                          const auto bndPos = progress[size_t(iDomain)]->BoundaryHistoryPositions();
                          if (!bndPos.empty())
                          {
                              Json obj = Json::object();
                              for (const auto &[name, pos] : bndPos)
                                  obj[name] = {{"block", pos.block}, {"rows", pos.line}};
                              localBndPositions.push_back({{"domain", iDomain}, {"positions", std::move(obj)}});
                          }
                      } }); });
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(
                MPI::ContiguousView<int64_t>{positions.data(), positions.size()},
                mpi.comm);
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(
                MPI::ContiguousView<int>{roots.data(), roots.size()}, mpi.comm);
            const auto gatheredBnd = GatherJsonArrays(mpi, localBndPositions);
            const auto allBnd = BroadcastJson(mpi, gatheredBnd);
            state.checkpointInterval = output.checkpointInterval;
            state.visualizationInterval = plan.VisualizationInterval();
            state.checkpointTimeInterval = output.checkpointTimeInterval;
            state.visualizationTimeInterval = plan.VisualizationTimeInterval();
            state.nextCheckpointTime = nextCheckpointTime;
            state.nextVisualizationTime = nextVisualizationTime;
            state.boundaryHistory.assign(size_t(domains), {});
            for (const auto &entry : allBnd)
            {
                const auto d = entry.at("domain").get<index>();
                for (const auto &[name, cur] : entry.at("positions").items())
                    state.boundaryHistory[size_t(d)][name] = {cur.at("block").get<int>(), cur.at("rows").get<int64_t>()};
            }
            for (index iDomain = 0; iDomain < domains; ++iDomain)
            {
                DNDS_check_throw_info(
                    roots[size_t(iDomain)] == 1 &&
                        positions[size_t(2 * iDomain)] >= 0 &&
                        positions[size_t(2 * iDomain + 1)] >= 0,
                    "Cauchy output history cursor has no unique domain root");
                state.history[size_t(iDomain)] = {int(positions[size_t(2 * iDomain)]), positions[size_t(2 * iDomain + 1)]};
            }
            return state.ToJson();
        }

        void InstallObservers()
        {
            Visit([&](index iDomain, Domain &domain)
                  { domain.SetProgressObserver(
                        [this, iDomain](const NonlinearProgress &entry)
                        {
                            progress[size_t(iDomain)]->CaptureIteration(entry, progressOffset + std::chrono::duration<real>(std::chrono::steady_clock::now() - progressStart).count());
                        },
                        output.historyStateBounds ? output.implicit.historyInterval : 0,
                        output.implicit.consoleInterval > 0,
                        boundaryZones[size_t(iDomain)],
                        boundaryZones[size_t(iDomain)].empty() ? 0 : output.implicit.historyInterval); });
            simulation._observePublication = [this](index stage, index completed, bool terminal, bool redistributing)
            {
                // The control root may own no domain. Publish the common
                // cursor once, after all participating slots have advanced.
                lastObservedStage = stage;
                lastObservedIteration = completed;
                PublishStatus("running");
                // A nonterminal DITR round zero initializes the rates. It
                // publishes no correction, but a requested stop still needs
                // its exact cursor before the solver returns.
                if (completed > 0 || terminal || iterationStop)
                    InternalSnapshot(stage, completed, terminal);
                if (redistributing && asynchronous)
                    asynchronous->Drain();
            };
        }

        const NonlinearSolveState &Cursor(index id) const
        {
            DNDS_check_throw_info(simulation._activeSessions && simulation._activeSessions->at(id),
                                  "missing published internal output cursor");
            return simulation._activeSessions->at(id)->PublishedState();
        }

        void InternalSnapshot(index stage, index completedIteration, bool terminal)
        {
            const bool ditr = time.method == "ditr";
            const auto step = simulation.Step() + 1;
            const auto selected = plan.SelectedSnapshots(step, stage, completedIteration);
            const auto intervalDue = [completedIteration](index interval)
            { return completedIteration > 0 && interval > 0 && completedIteration % interval == 0; };
            const bool liveSnap = pendingInternalSnapshot.has_value();
            const bool liveCkpt = liveSnap && pendingInternalSnapshot->checkpoint;
            const bool liveVis = liveSnap && pendingInternalSnapshot->visualization;
            const uint64_t liveId = liveSnap ? pendingInternalSnapshot->id : 0;
            const bool checkpoint = iterationStop || liveCkpt || selected.checkpoint || intervalDue(internalCheckpointInterval);
            const bool visualization = !iterationStop && (liveVis || selected.visualization || intervalDue(internalVisualizationInterval));
            const bool wall = !iterationStop && intervalDue(output.implicit.immersedWallInterval);
            const bool due = checkpoint || visualization || wall;
            const auto flush = [&]
            {
                Visit([&](index id, Domain &)
                      {
                    progress[id]->FlushIterations(due);
                    if (output.diagnostics.allocations && !allocationReportWritten &&
                        output.diagnostics.allocationWarmupSteps < 0 && completedIteration > 0 &&
                        (ditr || !terminal) && ++allocationWarmup[id] == 0)
                    {
                        ReportAllocations(OutputPlan::InternalToken(step, stage, completedIteration));
                        allocationReportWritten = true;
                    } });
            };
            // Ordinary progress must not add an agreement to every update.
            if (!due)
            {
                flush();
                return;
            }

            const index sequence = wall ? ++wallSequence : 0;
            std::string token;
            std::vector<index> writers;
            std::vector<real> observed;
            std::vector<std::string> prefixes;
            std::vector<Json> manifests;
            MPI::LocalStage(mpi, [&]
                            {
                flush();
                DNDS_check_throw_info(domains == 1 || (!checkpoint && !wall),
                                      "internal checkpoints and wall output require one domain");
                writers = simulation.Placement().LocalDomains();
                token = OutputPlan::InternalToken(step, stage, completedIteration) +
                        (iterationStop ? "-stop" : (liveSnap ? "-live" + std::to_string(liveId) : ""));
                if (wall)
                    token += fmt::format("-T{}-A{}-W{}", simulation.GetDomain(0).TrialIdentifier(), Cursor(0).attempt, sequence);
                if (iterationStop)
                    stopCheckpoint = plan.InternalCheckpointPath(0, token);
                if (visualization)
                    observed.assign(size_t(domains), std::numeric_limits<real>::max());
                for (auto id : writers)
                {
                    const auto &state = Cursor(id);
                    DNDS_check_throw_info(state.stage == stage && state.terminal == terminal, "inconsistent internal output cursor");
                    if (visualization)
                        observed[id] = LocalFluxTime(simulation.GetDomain(id), true);
                } });
            // The same slot convention as accepted snapshots. An idle rank
            // contributes neutral timestamps and still enters both rounds.
            if (visualization)
                MPI::AllreduceInPlace<MPI::Reduction::Min>(
                    MPI::ContiguousView<real>{observed.data(), observed.size()}, mpi.comm);
            MPI::LocalStage(mpi, [&]
                            {
                manifests.resize(size_t(domains));
                prefixes.resize(size_t(domains));
                for (auto id : writers)
                {
                    prefixes[id] = plan.VisualizationPrefix(id, token);
                    if (simulation.Placement().DomainRank(id) != 0)
                        continue;
                    logger->Info(fmt::format("Writing {} D{}{}",
                                             wall                          ? "physical immersed wall"
                                             : checkpoint && visualization ? "checkpoint and visualization"
                                             : checkpoint                  ? "checkpoint"
                                                                           : "visualization",
                                             id, token));
                    const auto &prefix = prefixes[id];
                    Json artifacts = Json::array();
                    if (checkpoint)
                        artifacts.push_back({{"kind", "checkpoint"},
                                             {"path", plan.InternalCheckpointPath(id, token)},
                                             {"schema", output.implicit.exactCheckpoint ? "dndsr.cauchy.checkpoint.internal.v1" : "dndsr.cauchy.checkpoint.v6"}});
                    if (visualization)
                    {
                        artifacts.push_back({{"kind", "volume"}, {"path", prefix + ".vtkhdf"}, {"schema", "dndsr.cauchy.visualization.v1"}});
                        artifacts.push_back(BoundaryArtifact(prefix, observed[id]));
                    }
                    if (wall)
                        artifacts.push_back(ImmersedArtifact(prefix, id, sequence));
                    const auto &domain = simulation.GetDomain(id);
                    const auto &cursor = Cursor(id);
                    manifests[id] = {{"schema", "dndsr.cauchy.internal-snapshot.v1"},
                                     {"restartScope", checkpoint ? (output.implicit.exactCheckpoint ? "exact_internal" : "latest_iterate") : "visualization_only"},
                                     {"domain", id}, {"step", step}, {"stage", stage},
                                     {"coupledStage", wall && ditr ? 1 : cursor.coupledStage},
                                     {"iteration", completedIteration}, {"time", domain.InternalObservationTime()},
                                     {"artifacts", std::move(artifacts)}};
                    if (wall)
                    {
                        manifests[id]["trial"] = domain.TrialIdentifier();
                        manifests[id]["attempt"] = cursor.attempt;
                    }
                } });

            auto controller = checkpoint && output.implicit.exactCheckpoint ? CaptureState() : Json();
            if (!asynchronous && visualization)
            {
                OutputStaging staging;
                auto snapshots = HistoryBatch::CaptureVisualization(simulation, output.hdfDeflateLevel, staging, true);
                PreparedVisualization::WriteBatch(simulation.Placement(), snapshots, prefixes);
            }
            if (checkpoint || wall)
            {
                // Already admitted as one domain. A checkpoint-only group
                // can omit ranks. They still join the final control vote.
                Geom::Setup::PreparationFailures failure;
                try
                {
                    if (!writers.empty() && asynchronous)
                        asynchronous->SubmitInternalPrepared(simulation, currentConfigJson, plan, 0, token, Cursor(0),
                                                             checkpoint, visualization, std::move(controller), std::move(manifests.front()), sequence);
                    else if (!writers.empty())
                    {
                        auto &domain = simulation.GetDomain(0);
                        if (wall)
                            HistoryBatch::CaptureImmersedWall(domain, true, sequence).Write(prefixes.front(), domain.Discretization().Metrics().Communication(), ImmersedOutputSettings(output));
                        if (checkpoint)
                            domain.WriteInternalCheckpoint(plan.InternalCheckpointPath(0, token), currentConfigJson, Cursor(0), controller);
                    }
                }
                catch (...)
                {
                    MPI::AbortIfSolverFailure("internal output failed");
                    failure.Record();
                }
                failure.Agree(mpi, "another rank could not prepare its internal output");
            }
            else if (asynchronous)
                asynchronous->SubmitPrepared(simulation, currentConfigJson, plan, token, false, true, {}, {}, {}, std::move(manifests));
            if (!asynchronous)
            {
                MPI::LocalStage(mpi, [&]
                                {
                    for (auto id : writers)
                        if (simulation.Placement().DomainRank(id) == 0)
                        {
                            std::ofstream file(plan.InternalSnapshotManifestPath(id, token));
                            file << manifests[id].dump(2) << '\n';
                            file.close();
                            DNDS_check_throw_info(bool(file), "cannot write Cauchy internal snapshot manifest");
                        } });
            }
            if (liveSnap)
            {
                pendingInternalSnapshot.reset();
                if (control && mpi.rank == 0)
                    control->RecordAppliedSnapshot(liveId, step, stage, completedIteration);
            }
        }

        void FlushPending()
        {
            MPI::LocalStage(mpi, [&]
                            { Visit([&](index id, Domain &)
                                    { progress[size_t(id)]->FlushIterations(); }); });
        }

        bool Record(real dt, index retries,
                    const std::vector<PhysicalStepLimit> &limits,
                    bool useLimits, bool printConsole, bool forceHistory, OptionalRef<AcceptedObservation> observation = {})
        {
            int allReached = 1;
            std::optional<MovingStepProgress> motion;
            const bool record = forceHistory || (output.historyInterval > 0 && simulation.Step() % uint64_t(output.historyInterval) == 0);
            if (record && config.TreeOverset())
            {
                const auto &d = simulation.GetOversetDiagnostics();
                std::array<index, 6> counts{d.owned, d.active, index(d.foregroundGains + d.backgroundGains),
                                            index(d.foregroundLosses + d.backgroundLossPieces), index(d.prolongations), index(d.restrictions)};
                MPI::AllreduceInPlace<MPI::Reduction::Sum>(counts, mpi.comm);
                motion = MovingStepProgress{counts[0], counts[1], counts[2], counts[3], counts[4], counts[5], d.epoch,
                                            d.initialRate.before, d.endpointContinuityRMS, d.initialRate.iterations,
                                            d.repartitioned, d.migratedForegroundCells};
                auto &sizing = motion->sizing;
                sizing = d.sizing;
                sizing.sum.back() = d.rejectedSamples;
                sizing.peak.back() = d.constantFallback;
                sizing.high.back() = d.seconds;
                MPI::AllreduceInPlace<MPI::Reduction::Sum>(sizing.sum, mpi.comm);
                MPI::AllreduceInPlace<MPI::Reduction::Max>(sizing.peak, mpi.comm);
                MPI::AllreduceInPlace<MPI::Reduction::Max>(sizing.high, mpi.comm);
            }
            else if (record && config.Domains().front().settings.immersedWall.enabled)
            {
                const auto &d = simulation.LastImmersedUpdate();
                motion = MovingStepProgress{d.fluid + d.solid, d.fluid, d.fresh, d.retired, d.refined, d.coarsened, {}};
            }
            auto samples = HistoryBatch::Accepted(simulation, output.forceZones, boundaryZones, record, output.historyStateBounds, observation);
            MPI::LocalStage(mpi, [&]
                            { Visit([&](index iDomain, Domain &domain)
                                    {
                      auto &sample = samples[size_t(iDomain)];
                      const auto &values = sample.diagnostics;
                      auto &baseline = baselines[size_t(iDomain)];
                      if (baseline == 0 && std::isfinite(values[4]))
                          baseline = std::max(values[4], real(1e-300));
                      const auto limit = useLimits
                                             ? limits.at(size_t(iDomain))
                                             : PhysicalStepLimit{};
                      index nonlinearIterations = 0, linearIterations = 0;
                      for (const auto &report : domain.LastImplicitStages())
                      {
                          nonlinearIterations += report.iterations;
                          linearIterations += report.linearIterations;
                      }
                      {
                              const ProgressLocation location{
                                  domain.Epoch().acceptedStep, -1, -1, -1,
                                  retries, domain.Time(), dt,
                                  MPI_Wtime() - started, time.steady};
                              for (index iStage = 0;
                                   iStage < index(domain.LastImplicitStages().size());
                                   ++iStage)
                              {
                                  auto stage = location;
                                  stage.stage = iStage;
                                  progress[size_t(iDomain)]->StageEnd(
                                      stage,
                                      domain.LastImplicitStages()[size_t(iStage)]);
                              }
                              AcceptedStepProgress accepted;
                              accepted.motion = motion;
                              if (config.RankLocalLinear())
                                  accepted.rankSolves = simulation.RankLinearWork().solves;
                              accepted.diagnostics = values;
                              accepted.stateBounds = std::move(sample.bounds);
                              accepted.boundaryFluxes = std::move(sample.fluxes);
                              accepted.faceFallbacks = domain.LastFaceFallbacks();
                              accepted.retries = retries;
                              accepted.implicitStages =
                                  index(domain.LastImplicitStages().size());
                              accepted.cappedStages = index(std::count_if(
                                  domain.LastImplicitStages().begin(), domain.LastImplicitStages().end(),
                                  [](const auto &report) { return !report.converged; }));
                              accepted.nonlinearIterations = nonlinearIterations;
                              accepted.linearIterations = linearIterations;
                              accepted.stepWallSeconds = stepWallSeconds;
                              accepted.coupledIterations =
                                  domain.LastCoupledIterations();
                              accepted.coupledResidualTargetRatio =
                                  domain.LastCoupledTargetRatio();
                              if (!domain.LastImplicitStages().empty())
                              {
                                  accepted.residual = domain.LastImplicitStages().back().residual;
                                  accepted.pseudoCFL = domain.LastImplicitStages().back().pseudoCFL;
                              }
                              accepted.positivity = domain.LastPositivity();
                              accepted.timePPLimitedCells = limit.limitedCells;
                              accepted.timePPMinimumAlpha = limit.minimumAlpha;
                              accepted.timeGrowthLimited = limit.growthLimited;
                              progress[size_t(iDomain)]->StepEnd(
                                  location, accepted, forceHistory, printConsole);
                          }
                      const bool outerTarget =
                          time.steadyTolerance <= 0 ||
                          values[4] / baseline <= time.steadyTolerance;
                      if (time.steady)
                          allReached &=
                              !domain.LastImplicitStages().empty() &&
                              std::all_of(
                                  domain.LastImplicitStages().begin(),
                                  domain.LastImplicitStages().end(),
                                  [](const auto &stage)
                                  { return stage.converged; }) &&
                              outerTarget;
                      else
                          allReached &=
                              time.steadyTolerance > 0 &&
                              domain.Epoch().acceptedStep >=
                                  uint64_t(time.steadyMinSteps) &&
                              outerTarget; }); });
            allReached = MPI::AllreduceValue<MPI::Reduction::Min>(allReached,
                                                                  mpi.comm);
            lastObservedStage = -1;
            lastObservedIteration = -1;
            PublishStatus("running");
            return bool(allReached);
        }

        std::shared_ptr<const PreparedImmersedWall> CaptureWall()
        {
            // IBM has one domain spanning the controller. Stage physical
            // samples first so step history can reuse the same reductions.
            auto &domain = simulation.GetDomain(0);
            domain.PrepareEndpointOutput();
            return std::make_shared<PreparedImmersedWall>(HistoryBatch::CaptureImmersedWall(domain, false, ++wallSequence));
        }

        void WriteSnapshot(const std::string &token, bool checkpoint, bool visualization,
                           OptionalRef<AcceptedObservation> observation = {})
        {
            // Live and final snapshots are independent observation events.
            // Scheduled snapshots consume the endpoint prepared with history.
            auto wall = observation ? std::move(observation->wall) : nullptr;
            if (visualization && !observation)
            {
                if (output.immersedWall)
                    wall = CaptureWall();
                else
                    HistoryBatch::PrepareVisualization(simulation);
            }
            // Capture timestamps while the requested endpoint is current.
            // A capture failure rejects the whole observation before any
            // domain enters its file provider or reduces the time slots.
            std::vector<real> observed;
            std::vector<index> writers;
            std::vector<std::string> prefixes;
            if (visualization)
                MPI::LocalStage(mpi, [&]
                                {
                    observed.assign(size_t(domains), std::numeric_limits<real>::max());
                    writers = simulation.Placement().LocalDomains();
                    if (!asynchronous)
                        prefixes.resize(size_t(domains));
                    for (auto id : writers)
                    {
                        observed[id] = LocalFluxTime(simulation.GetDomain(id), false);
                        if (!asynchronous)
                            prefixes[id] = plan.VisualizationPrefix(id, token);
                    } });
            if (!asynchronous)
            {
                if (checkpoint)
                    simulation.WriteResolvedCheckpoint(plan.CheckpointPath(token), output.checkpointReconstruction,
                                                       CaptureState(), currentConfigJson);
                if (visualization)
                {
                    OutputStaging staging;
                    auto snapshots = HistoryBatch::CaptureVisualization(simulation, output.hdfDeflateLevel, staging);
                    PreparedVisualization::WriteBatch(simulation.Placement(), snapshots, prefixes);
                    if (wall)
                        wall->Write(prefixes[0], simulation.Placement().Context(0), ImmersedOutputSettings(output));
                }
            }
            // A missing observation vetoes only its own slot. Nonmembers are
            // neutral. For synchronous output this round also ensures that
            // every file has closed before a nonmember root can publish.
            if (visualization)
                MPI::AllreduceInPlace<MPI::Reduction::Min>(
                    MPI::ContiguousView<real>{observed.data(), observed.size()}, mpi.comm);
            if (asynchronous)
            {
                // The worker owns the file-completion barrier in this mode.
                Json manifest;
                MPI::LocalStage(mpi, [&]
                                { manifest = SnapshotManifest(token, checkpoint, observed); });
                asynchronous->SubmitPrepared(simulation, currentConfigJson, plan, token, checkpoint, visualization,
                                             checkpoint ? CaptureState() : Json(), std::move(manifest), std::move(wall));
                return;
            }
            MPI::LocalStage(mpi, [&]
                            {
                if (mpi.rank != 0)
                    return;
                const auto manifest = SnapshotManifest(token, checkpoint, observed);
                std::ofstream file(plan.SnapshotManifestPath(token));
                file << manifest.dump(2) << '\n';
                file.close();
                DNDS_check_throw_info(bool(file),
                                      "cannot write Cauchy snapshot manifest"); });
        }

        Json SnapshotManifest(const std::string &token, bool checkpoint, const std::vector<real> &observed) const
        {
            Json artifacts = Json::array();
            if (checkpoint)
                artifacts.push_back(
                    {{"kind", "checkpoint"},
                     {"path", plan.CheckpointPath(token)},
                     {"schema", "dndsr.cauchy.checkpoint.v6"}});
            if (!observed.empty())
            {
                for (index iDomain = 0; iDomain < domains; ++iDomain)
                {
                    const auto prefix =
                        plan.VisualizationPrefix(iDomain, token);
                    artifacts.push_back(
                        {{"kind", "volume"},
                         {"domain", iDomain},
                         {"path", prefix + ".vtkhdf"},
                         {"schema", "dndsr.cauchy.visualization.v1"}});
                    auto boundary = BoundaryArtifact(prefix, observed[iDomain]);
                    boundary["domain"] = iDomain;
                    artifacts.push_back(std::move(boundary));
                    if (output.immersedWall)
                        artifacts.push_back(ImmersedArtifact(prefix, iDomain, wallSequence));
                }
            }
            return Json{{"schema", "dndsr.cauchy.snapshot.v1"},
                        {"step", simulation.Step()},
                        {"time", simulation.Time()},
                        {"token", token},
                        {"artifacts", std::move(artifacts)}};
        }

        bool CompleteAcceptedStep(
            real dt, index retries,
            const std::vector<PhysicalStepLimit> &limits, bool useLimits,
            bool printConsole, std::optional<real> unobservedSince)
        {
            // Read the existing host boundary only; no new device fence or
            // timing collective. Include retries, exclude following file I/O.
            stepWallSeconds = stepStarted ? MPI_Wtime() - *stepStarted : 0;
            stepStarted.reset();
            bool checkpointTimeDue = false, visualizationTimeDue = false;
            if (!time.steady && output.checkpointTimeInterval > 0)
                while (OutputPlan::TimeAt(nextCheckpointTime,
                                          output.checkpointTimeInterval) <=
                       simulation.Time())
                {
                    checkpointTimeDue = true;
                    ++nextCheckpointTime;
                }
            if (!time.steady && plan.VisualizationTimeInterval() > 0)
                while (OutputPlan::TimeAt(nextVisualizationTime,
                                          plan.VisualizationTimeInterval()) <=
                       simulation.Time())
                {
                    visualizationTimeDue = true;
                    ++nextVisualizationTime;
                }
            const bool checkpointStepDue = output.checkpointInterval > 0 &&
                                           simulation.Step() %
                                                   uint64_t(output.checkpointInterval) ==
                                               0;
            const bool visualizationStepDue =
                plan.VisualizationInterval() > 0 &&
                simulation.Step() % uint64_t(plan.VisualizationInterval()) == 0;
            const auto selected = plan.SelectedSnapshots(simulation.Step());
            const bool checkpoint = checkpointTimeDue || checkpointStepDue || selected.checkpoint;
            const bool visualization =
                visualizationTimeDue || visualizationStepDue || selected.visualization;
            AcceptedObservation observation;
            observation.visualization = visualization;
            if (config.Output().statistics.enabled)
                observation.statisticsSince = unobservedSince;
            if (visualization && output.immersedWall)
                observation.wallSequence = ++wallSequence;
            const bool reached =
                Record(dt, retries, limits, useLimits,
                       printConsole || (output.consoleInterval > 0 && (checkpoint || visualization)),
                       false, std::ref(observation));
            MaybeReportAllocations();
            if (checkpoint || visualization)
            {
                const auto token = checkpointTimeDue || visualizationTimeDue
                                       ? OutputPlan::TimeToken(simulation.Time())
                                       : OutputPlan::StepToken(simulation.Step());
                WriteSnapshot(token, checkpoint, visualization, std::ref(observation));
            }
            return reached;
        }

        int Finalize(RunStop stop, bool reached)
        {
            DNDS_check_throw_info(!finalized,
                                  "Cauchy output coordinator finalized twice");
            finalized = true;
            if (stop == RunStop::Requested)
            {
                if (!iterationStop)
                {
                    const auto token = OutputPlan::StepToken(simulation.Step()) + "-stop";
                    stopCheckpoint = plan.CheckpointPath(token);
                    WriteSnapshot(token, true, false);
                }
                DNDS_check_throw_info(!stopCheckpoint.empty(), "Cauchy stop did not publish a checkpoint");
            }
            else if (output.finalSnapshot)
                WriteSnapshot("-final", true, true);
            if (asynchronous)
                asynchronous->Drain();
            if (output.diagnostics.allocations)
                ReportAllocations("-final");
            Visit([&](index iDomain, Domain &)
                  { progress[size_t(iDomain)]->Flush(); });
            logger->Flush();
            const bool timeReached =
                time.tEnd <= 0 || EquationTimeStepper::ReachedTimeTarget(
                                      simulation.Time(), time.tEnd);
            const bool wallStop = stop == RunStop::WallLimit;
            const bool stepStop =
                stop == RunStop::None &&
                ((!timeReached && time.tEnd > 0) ||
                 ((time.steady || time.steadyTolerance > 0) && !reached));
            const std::string statusText =
                stop == RunStop::Requested ? "graceful-stop"
                : wallStop                 ? "wall-capped"
                : stepStop                 ? "step-capped"
                : reached                  ? "steady-converged"
                                           : "target-reached";
            PublishStatus("finished", {{"finalStatus", statusText},
                                       {"checkpoint", stopCheckpoint}});
            MPI::LocalStage(mpi, [&]
                            {
                if (mpi.rank == 0)
                {
                    Json result{
                        {"time", simulation.Time()},
                        {"steps", simulation.Step()},
                        {"wallSeconds", MPI_Wtime() - started},
                        {"status", statusText},
                        {"steadyTargetMet", reached},
                        {"steadyMode", time.steady},
                        {"physicalTimeTarget", time.tEnd},
                        {"steadyTolerance", time.steadyTolerance}};
                    if (stop == RunStop::Requested)
                    {
                        result["stopBoundary"] = iterationStop ? "iteration" : "step";
                        result["checkpoint"] = stopCheckpoint;
                        logger->Info("Graceful stop checkpoint complete: " + stopCheckpoint);
                    }
                    std::ofstream summary(plan.SummaryPath());
                    summary << result.dump(2) << '\n';
                    DNDS_check_throw_info(bool(summary),
                                          "cannot write Cauchy summary");
                } });
            return wallStop || stepStop ? 2 : 0;
        }
    };

    OutputCoordinator::OutputCoordinator(Simulation &simulation,
                                         const SimulationConfig &config,
                                         MPIInfo mpi, real started, RunControl *control,
                                         std::function<void()> pollInput)
        : _data(std::make_unique<Data>(simulation, config, mpi, started, control, std::move(pollInput))) {}
    OutputCoordinator::~OutputCoordinator() = default;

    const TimeSettings &OutputCoordinator::LiveTime() const { return _data->time; }
    const OutputSettings &OutputCoordinator::LiveOutput() const { return _data->output; }
    std::string OutputCoordinator::RunManifestPath() const { return _data->plan.RunManifestPath(); }
    std::shared_ptr<OperationalLogger> OutputCoordinator::Logger() const { return _data->logger; }

    OutputPlan::StepTarget OutputCoordinator::SnapStep(real proposedDt) const
    {
        return _data->plan.SnapStep(
            _data->simulation.Time(), proposedDt, _data->time.tEnd,
            _data->nextCheckpointTime, _data->nextVisualizationTime);
    }
    void OutputCoordinator::BeginAttempt(real dt, index retries,
                                         real targetTime)
    {
        if (!_data->stepStarted)
            _data->stepStarted = MPI_Wtime();
        _data->Visit([&](index iDomain, Domain &)
                     { _data->progress[size_t(iDomain)]->BeginAttempt(
                           {_data->simulation.Step() + 1, -1, -1, -1, retries, targetTime,
                            dt, MPI_Wtime() - _data->started, _data->time.steady}); });
    }
    void OutputCoordinator::FlushPending() { _data->FlushPending(); }
    void OutputCoordinator::WarnRetry(const std::string &reason)
    {
        _data->logger->Warn("Retry candidate with half dt: " + reason);
    }
    bool OutputCoordinator::CompleteAcceptedStep(
        real dt, index retries, const std::vector<PhysicalStepLimit> &limits,
        bool useLimits, bool printConsole, std::optional<real> unobservedSince)
    {
        return _data->CompleteAcceptedStep(dt, retries, limits, useLimits,
                                           printConsole, unobservedSince);
    }
    RunStop OutputCoordinator::PollStop(bool wallLimitReached)
    {
        return _data->PollStop(wallLimitReached);
    }
    int OutputCoordinator::Finalize(RunStop stop, bool reached)
    {
        return _data->Finalize(stop, reached);
    }
}
