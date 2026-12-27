#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Core/HistoryBatch.hpp"
#include "Cauchy/IO/PreparedVisualization.hpp"
#include "Cauchy/Geometry/TreeOversetRuntime.hpp"
#include "Cauchy/Core/ConnectedPressureGauge.hpp"
#include "Cauchy/Core/RankExecution.hpp"
#include "Cauchy/Discretization/SpatialBatch.hpp"
#include "Cauchy/Discretization/SpatialPreparation.hpp"
#include "Cauchy/IO/CheckpointMetadata.hpp"
#include "Cauchy/IO/CheckpointBatch.hpp"
#include "Cauchy/IO/OutputStaging.hpp"
#include "Geom/Setup/PreparationBatch.hpp"
#include "Cauchy/IO/OutputMeasurement.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "Cauchy/Interface/InterfaceCoupling.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include <filesystem>
#include <chrono>
#include <climits>

namespace DNDS::Cauchy
{
    namespace
    {
        // A local visit has no agreement semantics. A provider that can
        // return a coordinated child failure needs a separate group boundary.
        template <class Action>
        void LocalDomains(const DomainPlacement &placement, Action &&action)
        {
            for (index iDomain = 0; iDomain < placement.DomainNumber(); ++iDomain)
                if (placement.DomainRank(iDomain) >= 0)
                    action(iDomain);
        }
        void AgreeJson(const MPIInfo &mpi, const Json &value)
        {
            const auto encoded = value.dump();
            int length = 0;
            MPI::LocalStage(mpi, [&]
                            {
                DNDS_check_throw_info(encoded.size() <= size_t(INT_MAX), "Cauchy checkpoint controller metadata is too large");
                if (mpi.rank == 0) length = int(encoded.size()); });
            MPI_Bcast(&length, 1, MPI_INT, 0, mpi.comm);
            std::string reference;
            MPI::LocalStage(mpi, [&]
                            { reference = mpi.rank == 0 ? encoded : std::string(size_t(length), '\0'); });
            MPI_Bcast(reference.data(), length, MPI_CHAR, 0, mpi.comm);
            MPI::LocalStage(mpi, [&]
                            { DNDS_check_throw_info(reference == encoded, "Cauchy checkpoint controller metadata differs between ranks"); });
        }
        bool DirectArchive(const DomainPlacement &placement)
        {
            return placement.DomainNumber() == 1 && placement.Group(0).ranks.size() == size_t(placement.Size());
        }
    }
    Json Simulation::OversetCheckpoint() const
    {
        DNDS_check_throw_info(!_awaitingOversetRestart && !_awaitingImmersedRestart, "cannot checkpoint empty restart geometry");
        if (!_tree)
            return {};
        Json state;
        const MPIInfo control(_placement.Control());
        MPI::LocalStage(control, [&]
                        { state = _tree->Checkpoint(_config, _time); });
        AgreeJson(control, state);
        return state;
    }

    void Simulation::WriteCheckpoint(const std::string &path, bool includeReconstruction,
                                     Json outputController) const
    {
        WriteResolvedCheckpoint(path, includeReconstruction, outputController, _config.Root());
    }

    void Simulation::WriteResolvedCheckpoint(const std::string &path, bool includeReconstruction,
                                             const Json &outputController, const Json &resolved) const
    {
        const MPIInfo control(_placement.Control());
        CheckpointMetadata::AgreePath(control, path);
        AgreeJson(control, outputController);
        const auto history = OversetCheckpoint();
        int flags[]{int(includeReconstruction), -int(includeReconstruction)};
        MPI::AllreduceInPlace<MPI::Reduction::Min>(
            MPI::ContiguousView<int>{flags, 2}, control.comm);
        DNDS_check_throw_info(flags[0] == -flags[1], "simulation checkpoint reconstruction selection differs between ranks");
        MPI::LocalStage(control, [&]
                        {
            for (const auto &domain : _domains)
                if (domain) DNDS_check_throw_info(domain->Time() == _time && domain->Epoch().acceptedStep == _step,
                                                  "domain was advanced outside its Simulation before checkpoint"); });
        if (DirectArchive(_placement))
        {
            GetDomain(0).WriteCheckpoint(path, resolved, includeReconstruction, outputController);
            return;
        }
        // Admit and retain every image before opening any child or creating
        // its generation. Live CPU leases span the whole provider round.
        OutputStaging staging;
        const auto images = CheckpointBatch::Capture(*this, {includeReconstruction, false}, staging);
        // Never overwrite children referenced by a previously published
        // manifest. Retain older generations; cleanup is an explicit user task.
        const std::filesystem::path manifest(path);
        std::filesystem::path generation;
        uint64_t identifier = control.rank == 0 ? uint64_t(std::chrono::high_resolution_clock::now().time_since_epoch().count()) : 0;
        MPI_Bcast(&identifier, 1, MPI_UINT64_T, 0, control.comm);
        MPI::LocalStage(control, [&]
                        {
            generation = manifest.filename().string() + ".parts/" + std::to_string(identifier);
            if (control.rank == 0)
            {
                DNDS_check_throw_info(!std::filesystem::exists(manifest.parent_path() / generation), "checkpoint generation already exists");
                std::filesystem::create_directories(manifest.parent_path() / generation);
            } });
        Json domains = Json::array();
        std::vector<std::string> children;
        MPI::LocalStage(control, [&]
                        {
            for (index iDomain = 0; iDomain < _placement.DomainNumber(); ++iDomain)
            {
                const auto child=generation / ("domain" + std::to_string(iDomain) + ".h5");
                domains.push_back({{"name", _placement.Group(iDomain).name}, {"file", child.generic_string()}});
                children.emplace_back((manifest.parent_path()/child).string());
            } });
        // Each child provider owns its collective I/O. Only publish the
        // manifest after every group has reported success, including groups
        // which have no ranks in common with the manifest writer.
        Geom::Setup::PrepareGroups(control, _spatialBatch->LocalSlots(), [&](index id)
                                   { images[id]->Write(children[id], resolved); }, "another domain failed to write a checkpoint");
        const auto temporary = manifest.parent_path() / generation / "manifest.h5";
        Serializer::SerializerH5 serializer(control);
        serializer.OpenFile(temporary.string(), false);
        serializer.WriteInt("cauchy_simulation_format", 1);
        serializer.WriteString("domains_json", domains.dump());
        if (!history.is_null())
            serializer.WriteString("tree_overset_json", history.dump());
        serializer.WriteReal("accepted_time", _time);
        serializer.WriteIndex("accepted_step", index(_step));
        if (!outputController.is_null())
            serializer.WriteString("output_controller_json", outputController.dump());
        serializer.CloseFile();
        MPI::LocalStage(control, [&]
                        { if (control.rank == 0) std::filesystem::rename(temporary, manifest); });
    }
    SimulationConfig Simulation::ResolveRestartConfiguration(const SimulationConfig &config, const std::string &path, MPI_Comm comm)
    {
        const MPIInfo mpi(comm);
        CheckpointMetadata::AgreePath(mpi, path);
        std::string file = path, text;
        for (int depth = 0; depth < 2; ++depth)
        {
            MPI::LocalStage(mpi, [&]
                            { DNDS_check_throw_info(std::filesystem::is_regular_file(file), "checkpoint does not exist: " + file); });
            Serializer::SerializerH5 serializer(mpi);
            serializer.OpenFile(file, true);
            const auto keys = serializer.ListCurrentPath();
            if (keys.count("resolved_config"))
            {
                serializer.ReadString("resolved_config", text);
                serializer.CloseFile();
                break;
            }
            std::string children;
            MPI::LocalStage(mpi, [&]
                            { DNDS_check_throw_info(depth == 0 && keys.count("domains_json"), "checkpoint has no resolved configuration"); });
            serializer.ReadString("domains_json", children);
            serializer.CloseFile();
            MPI::LocalStage(mpi, [&]
                            { file = (std::filesystem::path(path).parent_path() / Json::parse(children).at(0).at("file").get<std::string>()).string(); });
        }
        std::optional<SimulationConfig> result;
        MPI::LocalStage(mpi, [&]
                        { result.emplace(config.WithCheckpointConfiguration(Json::parse(text), mpi.size)); });
        AgreeJson(mpi, result->Root());
        return std::move(*result);
    }
    void Simulation::RestoreCheckpointDonors(std::vector<std::optional<Domain::CheckpointCandidate>> &checkpoints,
                                             real time, uint64_t step)
    {
        const auto checked = _placement.ControlContext();
        const MPIInfo control(checked->Communicator());
        const auto &members = _spatialBatch->LocalSlots();
        const int sweeps = AcceptedTraceSweeps();
        std::vector<InterfaceDomainInput> ports;
        std::vector<std::vector<SpatialPreparation::Halo>> halos;
        std::vector<std::optional<SpatialPreparation::Reconstruction>> traceRequests;
        MPI::LocalStage(control, [&]
                        {
            ports.resize(_domains.size());
            halos.resize(_domains.size());
            if (sweeps)
                traceRequests.resize(_domains.size());
            for (auto id : members)
            {
                auto &domain = GetDomain(id);
                auto &trial = domain._state.trial;
                auto &guess = domain.CheckpointInput(*checkpoints[id]).equationGuess;
                const auto &fv = domain.Discretization();
                DNDS_check_throw_info(bool(guess) == bool(fv.PolynomialReconstruction()) &&
                                          (!guess || guess->PhysicalFieldNumber() == trial.PhysicalFieldNumber()),
                                      "incompatible variational checkpoint donor fields");
                for (index field = 0; field < trial.PhysicalFieldNumber(); ++field)
                {
                    halos[id].push_back({fv, trial.PhysicalField(field)});
                    if (guess)
                        halos[id].push_back({fv, guess->PhysicalField(field)});
                }
                if (sweeps)
                    traceRequests[id].emplace(SpatialPreparation::Reconstruction{fv, trial});
            } });
        _spatialBatch->ExchangeRestoredFields(*checked, SpatialPreparation::BindHalos(control, halos));

        // The predictor samples the archived warm polynomial, or just the
        // means on direct P1. It never samples the previous accepted state.
        StateEpoch epoch;
        epoch.acceptedStep = step;
        const auto refresh = [&]
        {
            _interfaces->Refresh(ports, time, epoch);
            MPI::LocalStage(control, [&]
                            {
                for (auto id : members)
                    if (const auto input = _interfaces->Inputs(id))
                        GetDomain(id).BindInterfaceInputs(*input); });
        };
        MPI::LocalStage(control, [&]
                        {
            for (auto id : members)
            {
                auto &domain = GetDomain(id);
                auto &trial = domain._state.trial;
                const auto &guess = domain.CheckpointInput(*checkpoints[id]).equationGuess;
                const auto &fv = domain.Discretization();
                ports[id].values = guess ? fv.PublishVariationalInterfaceDonor(trial, *guess)
                                         : fv.PublishInterfaceDonor(trial, *domain._state.reconstruction, *domain._execution.workspace, false);
            } });
        refresh();
        if (!sweeps)
            return;

        // DITR and moving fitted handoff need accepted-time traces. The
        // detached state survives all sweeps, leaving both the checkpoint
        // candidate and the live warm start untouched if reservation fails.
        const auto traces = SpatialPreparation::Reconstruct(control, traceRequests);
        std::vector<SpatialInput> inputs;
        MPI::LocalStage(control, [&]
                        {
            inputs.reserve(members.size());
            for (auto id : members)
            {
                auto &domain = GetDomain(id);
                const auto &candidate = domain.CheckpointInput(*checkpoints[id]);
                const auto &fv = domain.Discretization();
                if (candidate.equationGuess)
                {
                    const auto &history = candidate.limitedVRHistory;
                    auto restore = fv.ReserveReconstructionRestore(
                        traces[id], *candidate.equationGuess,
                        history ? OptionalRef<const Runtime::Array<real>>(*history) : OptionalRef<const Runtime::Array<real>>{},
                        false, _rank->Compute());
                    restore.Commit();
                }
                inputs.push_back({fv, domain._state.trial, *traces[id], *domain._execution.workspace, time});
            } });
        for (int sweep = 0; sweep < sweeps; ++sweep)
        {
            ++epoch.couplingIteration;
            _spatialBatch->PrepareRestoredDonors(*checked, inputs);
            MPI::LocalStage(control, [&]
                            {
                for (size_t row = 0; row < inputs.size(); ++row)
                {
                    const auto &in = inputs[row];
                    ports[members[row]].values = in.plan.PublishInterfaceDonor(in.state, in.reconstruction, in.work, true);
                } });
            refresh();
        }
    }

    void Simulation::ReadCheckpoint(const std::string &path, CheckpointLoadMode mode)
    {
        const OutputMeasurement reading("checkpoint_read");
        const MPIInfo control(_placement.Control());
        CheckpointMetadata::AgreePath(control, path);
        CheckpointMetadata::AgreeLoadMode(control, mode);
        const bool resume = mode == CheckpointLoadMode::Resume;
        const std::filesystem::path manifest(path);
        // Fail missing files collectively before entering the HDF5 backend,
        // whose low-level open failure is an assertion rather than an exception.
        MPI::LocalStage(control, [&]
                        { DNDS_check_throw_info(std::filesystem::is_regular_file(manifest), "Cauchy checkpoint does not exist: " + path); });
        std::vector<std::string> paths;
        std::optional<Json> outputController;
        std::optional<real> resumedTrialDt;
        real time = 0;
        index step = 0;
        bool direct = false;
        Serializer::SerializerH5 serializer(control);
        serializer.OpenFile(path, true);
        const auto keys = serializer.ListCurrentPath();
        direct = keys.count("cauchy_format");
        const bool internal = keys.count("cauchy_internal_format");
        MPI::LocalStage(control, [&]
                        { DNDS_check_throw_info(keys.count("accepted_time") && keys.count("accepted_step") &&
                                                    (direct || (keys.count("cauchy_simulation_format") && keys.count("domains_json"))),
                                                "incomplete Cauchy simulation archive metadata"); });
        if (direct)
        {
            // Internal snapshots are direct domain files even if some
            // control ranks own no domain. DirectArchive chooses the write
            // layout for accepted snapshots, not the reader's membership.
            DNDS_check_throw_info(_placement.DomainNumber() == 1, "a single-domain checkpoint cannot restore a multi-domain simulation");
            serializer.ReadReal("accepted_time", time);
            serializer.ReadIndex("accepted_step", step);
            if (resume && keys.count("output_controller_json"))
            {
                std::string text;
                serializer.ReadString("output_controller_json", text);
                MPI::LocalStage(control, [&]
                                { outputController = Json::parse(text); });
            }
            paths.push_back(path);
        }
        else
        {
            DNDS_check_throw_info(!internal, "exact internal checkpoints require a direct domain archive");
            int version = 0;
            std::string text;
            serializer.ReadInt("cauchy_simulation_format", version);
            serializer.ReadString("domains_json", text);
            serializer.ReadReal("accepted_time", time);
            serializer.ReadIndex("accepted_step", step);
            if (resume && keys.count("output_controller_json"))
            {
                std::string controllerText;
                serializer.ReadString("output_controller_json", controllerText);
                MPI::LocalStage(control, [&]
                                { outputController = Json::parse(controllerText); });
            }
            MPI::LocalStage(control, [&]
                            {
                const auto entries = Json::parse(text);
                DNDS_check_throw_info(version == 1 && entries.is_array() && entries.size() == _domains.size(), "Cauchy simulation archive domain schema differs");
                for (index iDomain = 0; iDomain < index(_domains.size()); ++iDomain)
                {
                    DNDS_check_throw_info(entries[iDomain].at("name").get<std::string>() == _placement.Group(iDomain).name,
                                          "Cauchy simulation archive domain names/order differ");
                    const std::filesystem::path child(entries[iDomain].at("file").get<std::string>());
                    DNDS_check_throw_info(!child.empty() && child.is_relative(), "invalid Cauchy simulation child path");
                    paths.push_back((manifest.parent_path() / child).string());
                } });
        }
        std::string history;
        if (keys.count("tree_overset_json"))
            serializer.ReadString("tree_overset_json", history);
        serializer.CloseFile();
        MPI::LocalStage(control, [&]
                        {
            const auto &immersed = _config.Domains().front().settings.immersedWall;
            if (immersed.enabled)
                DNDS_check_throw_info(_awaitingImmersedRestart && (resume || immersed.Stationary()) && _time == time,
                                      "prepare the immersed checkpoint geometry at the accepted time before resuming");
            DNDS_check_throw_info(!_awaitingOversetRestart || !history.empty(),"missing overset restart history");
            if (!history.empty())
            {
                DNDS_check_throw_info(_tree && (!_config.TreeOverset()->motionInterval || _time==time) &&
                                      ((!resume && !_config.TreeOverset()->motionInterval) || _tree->Checkpoint(_config,time)==Json::parse(history)),
                                      "prepare the matching overset checkpoint geometry before reading fields");
            }
            else DNDS_check_throw_info(!_tree || !_config.TreeOverset()->motionInterval,
                                        "moving restart lacks the admitted assembly"); });
        std::vector<Domain *> domains;
        std::optional<Domain::InternalCheckpointCandidate> internalCheckpoint;
        MPI::LocalStage(control, [&]
                        {
            DNDS_check_throw_info(std::isfinite(time) && time >= 0 && step >= 0, "invalid Cauchy simulation archive clock");
            domains.resize(_domains.size());
            for (auto id : _spatialBatch->LocalSlots())
            {
                DNDS_check_throw_info(std::filesystem::is_regular_file(paths[id]), "missing Cauchy domain checkpoint: " + paths[id]);
                domains[id] = &GetDomain(id);
            } });

        auto checkpoints = CheckpointBatch::Prepare(_placement.ControlContext(), *_rank, domains, paths, _config.Root(), mode);
        MPI::LocalStage(control, [&]
                        {
            for (auto id : _spatialBatch->LocalSlots())
                DNDS_check_throw_info(checkpoints[id]->Time() == time && checkpoints[id]->Epoch().acceptedStep == uint64_t(step),
                                      "domain checkpoint clock differs from its simulation manifest"); });
        if (internal && resume)
        {
            // Only members read the trial on their file communicator.
            // Admit the cursor on control, including ranks without a trial,
            // before reserving any accepted-state writer.
            Geom::Setup::PrepareGroups(control, _spatialBatch->LocalSlots(), [&](index id)
                                       {
                internalCheckpoint.emplace(domains[id]->PrepareInternalCheckpoint(path, _config.Root()));
                DNDS_check_throw_info(internalCheckpoint->TrialEpoch().acceptedStep == uint64_t(step),
                                      "internal checkpoint trial belongs to another accepted step"); }, "another rank rejected the internal checkpoint");
            if (!_config.Time().steady)
            {
                // A saved step can be shorter than the configured step after
                // a retry. Ranks outside the file group still drive the clock.
                const real absent = std::numeric_limits<real>::infinity();
                std::array<real, 2> limits{absent, absent};
                if (internalCheckpoint)
                    limits = {internalCheckpoint->TrialDt(), -internalCheckpoint->TrialDt()};
                MPI::AllreduceInPlace<MPI::Reduction::Min>(limits, control.comm);
                DNDS_check_throw_info(limits[0] == -limits[1] && limits[0] > 0 &&
                                          std::isfinite(time + limits[0]) && time + limits[0] > time,
                                      "invalid or inconsistent internal trial duration");
                resumedTrialDt = limits[0];
            }
        }
        std::unique_ptr<ConnectedPressureGauge> restoredGauge;
        if (_interfaces)
            restoredGauge = _pressureGauge->PrepareRestart(checkpoints, resume);
        try
        {
            if (_interfaces)
                RestoreCheckpointDonors(checkpoints, time, uint64_t(step));
            // All reservation work is local, including reconstruction writers.
            // This one control preflight prevents any domain from publishing if
            // another domain cannot reserve, without catching collective I/O.
            MPI::LocalStage(control, [&]
                            { LocalDomains(_placement, [&](index iDomain)
                                           { GetDomain(iDomain).ReserveCheckpoint(*checkpoints[iDomain], false); }); });
        }
        catch (...)
        {
            MPI::AbortIfSolverFailure("Cauchy checkpoint donor preparation or reservation failed");
            // Reserved writers cancel without changing their generations.
            checkpoints.clear();
            if (_interfaces)
            {
                _interfaces->Discard();
                // Already validated accepted-packet aliases. Binding is local
                // and does not perform I/O, search, transfer or MPI agreement.
                LocalDomains(_placement, [&](index iDomain)
                             { if (const auto input = _interfaces->Inputs(iDomain)) GetDomain(iDomain).BindInterfaceInputs(*input); });
            }
            throw;
        }
        for (index iDomain = 0; iDomain < index(_domains.size()); ++iDomain)
            if (_domains[iDomain])
                _domains[iDomain]->CommitCheckpoint(*checkpoints[iDomain]);
        if (internal && resume)
            Geom::Setup::PrepareGroups(control, _spatialBatch->LocalSlots(), [&](index id)
                                       { domains[id]->CommitInternalCheckpoint(*internalCheckpoint); }, "another rank could not restore the internal checkpoint");
        if (_interfaces)
        {
            _interfaces->Commit();
            _pressureGauge.swap(restoredGauge);
        }
        _time = time;
        _step = uint64_t(step);
        _awaitingOversetRestart = _awaitingImmersedRestart = false;
        _restoredOutputController = std::move(outputController);
        _resumedTrialDt = resumedTrialDt;
    }
    void Simulation::WriteVisualization(const std::string &prefix, int hdfDeflateLevel)
    {
        const MPIInfo control(_placement.Control());
        CheckpointMetadata::AgreePath(control, prefix);
        const int level = hdfDeflateLevel >= 0 && hdfDeflateLevel <= 9 ? hdfDeflateLevel : -1;
        std::array<int, 2> levels{level, -level};
        MPI::AllreduceInPlace<MPI::Reduction::Min>(levels, control.comm);
        DNDS_check_throw_info(levels[0] >= 0 && levels[0] == -levels[1],
                              "visualization needs the same compression level in [0,9] on every control rank");
        const auto &members = _spatialBatch->LocalSlots();
        std::vector<std::string> prefixes;
        MPI::LocalStage(control, [&]
                        {
            prefixes.resize(_domains.size());
            for (auto id : members)
                prefixes[id] = prefix + (_domains.size() == 1 ? "" : "_domain" + std::to_string(id)); });

        // Match scheduled output. Prepare all accepted endpoints before any
        // file provider can block a later overlapping membership.
        HistoryBatch::PrepareVisualization(*this);
        OutputStaging staging;
        auto images = HistoryBatch::CaptureVisualization(*this, hdfDeflateLevel, staging);
        PreparedVisualization::WriteBatch(_placement, images, prefixes);
    }
}
