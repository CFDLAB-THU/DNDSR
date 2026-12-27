#include "Cauchy/Core/HistoryBatch.hpp"
#include "Cauchy/IO/AsyncOutput.hpp"
#include "Cauchy/IO/CheckpointBatch.hpp"
#include "Cauchy/IO/OutputQueue.hpp"
#include "Cauchy/IO/OutputStaging.hpp"
#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/IO/PreparedImmersedWall.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "DNDS/Runtime/Communication/PreparedContextBatch.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>

namespace DNDS::Cauchy
{
    namespace
    {
        struct DomainFiles
        {
            std::shared_ptr<Runtime::CommunicationContext> communication;
            std::optional<PreparedCheckpoint> checkpoint;
            std::shared_ptr<const PreparedImmersedWall> wall;
            Geom::VTKHDFSettings wallSettings;
            std::string checkpointPath, visualizationPrefix;
        };
        struct OutputBatch
        {
            std::shared_ptr<Runtime::CommunicationContext> control;
            std::vector<DomainFiles> domains;
            // Keep global slots for the worker transfer phase. A control-only
            // writer has no files but still participates in this batch.
            PreparedVisualization::Images snapshots;
            PreparedVisualization::Contexts writers;
            std::vector<std::string> prefixes;
            Json resolved, outputController, domainPaths, snapshotManifest, overset;
            std::string checkpointPath, temporaryManifest, snapshotPath;
            std::vector<std::pair<std::string, Json>> internalManifests;
            real time = 0;
            index step = 0;
            bool checkpoint = false, direct = false;
            void Write() const
            {
                const OutputMeasurement writing("write_batch");
                MPI::SolverFailureScope failureScope(control->Communicator());
                if (!snapshots.empty())
                    PreparedVisualization::WriteBatch(control, snapshots, prefixes, writers);
                for (const auto &domain : domains)
                {
                    if (domain.checkpoint)
                        domain.checkpoint->Write(domain.checkpointPath, resolved, direct ? outputController : Json());
                    if (domain.wall)
                        domain.wall->Write(domain.visualizationPrefix, domain.communication, domain.wallSettings);
                }
                const MPIInfo mpi(control->Communicator());
                // All local file handles are closed before global publication.
                // On exception the worker aborts; never agree to recover while
                // another domain may still be inside collective file I/O.
                MPI_Barrier(mpi.comm);
                if (checkpoint && !direct)
                {
                    Serializer::SerializerH5 serializer(mpi);
                    serializer.OpenFile(temporaryManifest, false);
                    serializer.WriteInt("cauchy_simulation_format", 1);
                    serializer.WriteString("domains_json", domainPaths.dump());
                    if (!overset.is_null())
                        serializer.WriteString("tree_overset_json", overset.dump());
                    serializer.WriteReal("accepted_time", time);
                    serializer.WriteIndex("accepted_step", step);
                    if (!outputController.is_null())
                        serializer.WriteString("output_controller_json", outputController.dump());
                    serializer.CloseFile();
                    MPI::LocalStage(mpi, [&]
                                    {
                        if (mpi.rank == 0) std::filesystem::rename(temporaryManifest, checkpointPath); });
                }
                MPI::LocalStage(mpi, [&]
                                {
                    const auto publish = [](const std::string &path, const Json &manifest)
                    {
                        std::ofstream file(path);
                        file << manifest.dump(2) << '\n';
                        file.close();
                        DNDS_check_throw_info(bool(file), "cannot publish asynchronous snapshot manifest");
                    };
                    for (const auto &entry : internalManifests)
                        publish(entry.first, entry.second);
                    if (mpi.rank == 0 && !snapshotPath.empty())
                        publish(snapshotPath, snapshotManifest); });
            }
        };
    }
    struct AsyncOutput::Data
    {
        std::shared_ptr<Runtime::CommunicationContext> control;
        std::vector<std::shared_ptr<Runtime::CommunicationContext>> domains;
        OutputStaging staging;
        // Destroy/join worker before releasing its MPI ordering contexts.
        std::unique_ptr<OutputQueue> queue;
        explicit Data(Simulation &simulation)
        {
            const auto &placement = simulation.Placement();
            const MPIInfo mpi(placement.Control());
            Runtime::PreparedContextBatch copies(mpi.comm);
            std::vector<MPI_Comm> groups;
            MPI::LocalStage(mpi, [&]
                            {
                int provided = MPI_THREAD_SINGLE;
                DNDS_check_throw_info(MPI_Query_thread(&provided) == MPI_SUCCESS && provided == MPI_THREAD_MULTIPLE,
                                      "asynchronous parallel HDF5 output requires MPI_THREAD_MULTIPLE; use synchronous output otherwise");
                domains.resize(size_t(placement.DomainNumber()));
                groups.resize(domains.size(), MPI_COMM_NULL);
                copies.Prepare(domains.size() + 1);
                for (index id = 0; id < placement.DomainNumber(); ++id)
                {
                    if (placement.DomainRank(id) >= 0)
                        groups[id] = placement.Context(id)->Communicator();
                    const auto actual = simulation.Local(id) ? simulation.GetDomain(id).Discretization().Metrics().Communicator() : MPI_COMM_NULL;
                    Runtime::PreparedContextBatch::CheckMember(groups[id], actual);
                } });
            // The worker needs independent control and file namespaces.
            // Duplicate only the groups agreed by DomainPlacement.
            for (size_t i = 0; i < domains.size(); ++i)
                copies.Post(i, groups[i]);
            copies.Post(domains.size(), mpi.comm);
            copies.Wait();
            MPI::LocalStage(mpi, [&]
                            {
                control = copies.Take(domains.size());
                for (size_t i = 0; i < domains.size(); ++i)
                    if (groups[i] != MPI_COMM_NULL)
                        domains[i] = copies.Take(i);
                queue = std::make_unique<OutputQueue>([owner = control](std::exception_ptr error)
                                                      {
                    // Abort locally before attempting any further agreement.
                    try { std::rethrow_exception(error); }
                    catch (...) { MPI::AbortCaught(owner->Communicator(), "asynchronous Cauchy output failed"); } }, 1); });
        }
    };
    AsyncOutput::AsyncOutput(Simulation &simulation) : _data(std::make_unique<Data>(simulation)) {}
    AsyncOutput::~AsyncOutput() = default;
    void AsyncOutput::Drain() { _data->queue->Drain(); }
    void AsyncOutput::SubmitInternal(Simulation &simulation, const SimulationConfig &config, const OutputPlan &plan,
                                     index iDomain, const std::string &token, const NonlinearSolveState &state,
                                     bool checkpoint, bool visualization, Json outputController, Json snapshotManifest, index wallSequence)
    {
        SubmitInternalPrepared(simulation, config.Root(), plan, iDomain, token, state, checkpoint, visualization,
                               std::move(outputController), std::move(snapshotManifest), wallSequence);
    }
    void AsyncOutput::SubmitInternalPrepared(Simulation &simulation, const Json &resolved, const OutputPlan &plan,
                                             index iDomain, const std::string &token, const NonlinearSolveState &state,
                                             bool checkpoint, bool visualization, Json outputController, Json snapshotManifest, index wallSequence)
    {
        _data->queue->Enqueue([&]() -> OutputQueue::Action
                              {
            // Capacity one retires the preceding write before these slots are reused.
            _data->staging.Rewind();
            auto batch = std::make_shared<OutputBatch>();
            // A dislocated domain may emit independently. Its completion barrier
            // and manifest publication must never enter the simulation control communicator.
            batch->control = _data->domains.at(iDomain);
            batch->direct = true;
            batch->checkpoint = checkpoint;
            if (checkpoint)
                batch->resolved = resolved;
            batch->snapshotManifest = std::move(snapshotManifest);
            batch->outputController = std::move(outputController);
            batch->snapshotPath = plan.InternalSnapshotManifestPath(iDomain, token);
            DomainFiles files;
            files.communication = batch->control;
            auto &domain = simulation.GetDomain(iDomain);
            if (wallSequence)
            {
                files.visualizationPrefix = plan.VisualizationPrefix(iDomain, token);
                files.wall = std::make_shared<PreparedImmersedWall>(HistoryBatch::CaptureImmersedWall(domain, true, wallSequence));
                files.wallSettings = ImmersedOutputSettings(plan.Settings());
            }
            if (visualization)
            {
                batch->prefixes.push_back(plan.VisualizationPrefix(iDomain, token));
                batch->writers.push_back(batch->control);
                batch->snapshots.emplace_back(domain.CaptureInternalVisualization(plan.Settings().hdfDeflateLevel, _data->staging));
            }
            if (checkpoint)
            {
                files.checkpointPath = plan.InternalCheckpointPath(iDomain, token);
                files.checkpoint.emplace(domain.CaptureInternalCheckpoint(files.communication, state, true, plan.Settings().implicit.exactCheckpoint, _data->staging));
            }
            batch->domains.push_back(std::move(files));
            return [batch] { batch->Write(); }; });
    }
    void AsyncOutput::Submit(Simulation &simulation, const SimulationConfig &config, const OutputPlan &plan,
                             const std::string &token, bool checkpoint, bool visualization, Json outputController, Json snapshotManifest,
                             std::shared_ptr<const PreparedImmersedWall> wall)
    {
        if (visualization && !wall)
            HistoryBatch::PrepareVisualization(simulation);
        SubmitPrepared(simulation, config.Root(), plan, token, checkpoint, visualization, std::move(outputController), std::move(snapshotManifest), std::move(wall));
    }
    void AsyncOutput::SubmitPrepared(Simulation &simulation, const Json &resolved, const OutputPlan &plan,
                                     const std::string &token, bool checkpoint, bool visualization, Json outputController, Json snapshotManifest,
                                     std::shared_ptr<const PreparedImmersedWall> wall,
                                     std::vector<Json> internalManifests)
    {
        _data->queue->Enqueue([&, controller = std::move(outputController), manifest = std::move(snapshotManifest)]() mutable -> OutputQueue::Action
                              {
            // Capacity one retires the preceding write before these slots are reused.
            _data->staging.Rewind();
            auto batch = std::make_shared<OutputBatch>();
            batch->control = _data->control;
            if (checkpoint)
                batch->resolved = resolved;
            batch->outputController = std::move(controller);
            batch->snapshotManifest = std::move(manifest);
            const bool internal = !internalManifests.empty();
            if (!internal)
                batch->snapshotPath = plan.SnapshotManifestPath(token);
            batch->checkpointPath = plan.CheckpointPath(token);
            batch->checkpoint = checkpoint;
            if (checkpoint) batch->overset=simulation.OversetCheckpoint();
            batch->time = simulation.Time();
            batch->step = index(simulation.Step());
            const auto &placement = simulation.Placement();
            batch->direct = placement.DomainNumber() == 1 && placement.Group(0).ranks.size() == size_t(placement.Size());
            const MPIInfo control(placement.Control());
            MPI::LocalStage(control, [&]
            {
                DNDS_check_throw_info(!internal || (visualization && !checkpoint && !wall &&
                    internalManifests.size() == size_t(placement.DomainNumber())), "invalid internal visualization batch");
                for (auto id : placement.LocalDomains())
                    if (!internal)
                        simulation.GetDomain(id).RequireAcceptedClock(batch->time, simulation.Step());
                    else if (placement.DomainRank(id) == 0)
                        batch->internalManifests.emplace_back(plan.InternalSnapshotManifestPath(id, token), std::move(internalManifests[id]));
            });
            CheckpointBatch::Images checkpoints;
            if (checkpoint)
                checkpoints = CheckpointBatch::Capture(simulation, {plan.Settings().checkpointReconstruction, true}, _data->staging, _data->domains);
            std::filesystem::path generation;
            const std::filesystem::path archive(batch->checkpointPath);
            if (checkpoint && !batch->direct)
            {
                uint64_t identifier = control.rank == 0 ? uint64_t(std::chrono::high_resolution_clock::now().time_since_epoch().count()) : 0;
                MPI_Bcast(&identifier, 1, MPI_UINT64_T, 0, control.comm);
                generation = archive.filename().string() + ".parts/" + std::to_string(identifier);
                MPI::LocalStage(control, [&]
                {
                    if (control.rank != 0) return;
                    DNDS_check_throw_info(!std::filesystem::exists(archive.parent_path() / generation), "checkpoint generation already exists");
                    std::filesystem::create_directories(archive.parent_path() / generation);
                });
                batch->temporaryManifest = (archive.parent_path() / generation / "manifest.h5").string();
                batch->domainPaths = Json::array();
                for (index iDomain = 0; iDomain < placement.DomainNumber(); ++iDomain)
                    batch->domainPaths.push_back({{"name", placement.Group(iDomain).name},
                        {"file", (generation / ("domain" + std::to_string(iDomain) + ".h5")).generic_string()}});
            }
            if (visualization)
            {
                batch->snapshots = HistoryBatch::CaptureVisualization(simulation, plan.Settings().hdfDeflateLevel, _data->staging, internal);
                batch->writers = _data->domains;
                batch->prefixes.resize(batch->snapshots.size());
            }
            for (index iDomain = 0; iDomain < placement.DomainNumber(); ++iDomain)
            {
                if (!simulation.Local(iDomain)) continue;
                DomainFiles files;
                files.communication = _data->domains[iDomain];
                if (wall)
                {
                    files.visualizationPrefix = plan.VisualizationPrefix(iDomain, token);
                    files.wall = std::move(wall);
                    files.wallSettings = ImmersedOutputSettings(plan.Settings());
                }
                if (checkpoint)
                {
                    files.checkpoint = std::move(checkpoints[iDomain]);
                    files.checkpointPath = batch->direct ? batch->checkpointPath
                        : (archive.parent_path() / batch->domainPaths[iDomain]["file"].get<std::string>()).string();
                }
                if (visualization)
                    batch->prefixes[iDomain] = plan.VisualizationPrefix(iDomain, token);
                if (files.checkpoint || files.wall)
                    batch->domains.push_back(std::move(files));
            }
            // Only the immutable batch escapes. No reference to the Simulation,
            // Domain, OutputPlan, or this service is captured by the writer.
            return [batch] { batch->Write(); }; });
    }
}
