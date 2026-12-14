#include "Cauchy/Core/DomainMesh.hpp"
#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Core/StepResult.hpp"
#include "Cauchy/IO/ControlServer.hpp"
#include "Cauchy/IO/OutputCoordinator.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "DNDS/Core/OMP.hpp"
#include "argparse.hpp"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <optional>
#include <vector>

#ifndef _WIN32
#    include <pthread.h>
#    include <signal.h>
#endif

namespace
{
    // Block before MPI or the solver can start threads. Check for the pending
    // process-directed signal synchronously on the solver thread.
    class UserStopSignal
    {
#ifndef _WIN32
        sigset_t _signals{};
#endif

    public:
        bool Block()
        {
#ifndef _WIN32
            return sigemptyset(&_signals) == 0 && sigaddset(&_signals, SIGUSR1) == 0 &&
                   pthread_sigmask(SIG_BLOCK, &_signals, nullptr) == 0;
#else
            return true;
#endif
        }
        void Poll(DNDS::Cauchy::RunControl &control) const
        {
#ifndef _WIN32
            sigset_t pending;
            DNDS_check_throw_info(sigpending(&pending) == 0, "cannot read pending Cauchy stop signal");
            if (sigismember(&pending, SIGUSR1) == 1)
            {
                int signal = 0;
                DNDS_check_throw_info(sigwait(&_signals, &signal) == 0 && signal == SIGUSR1,
                                      "cannot consume pending Cauchy stop signal");
                control.EnqueueStop();
            }
#else
            (void)control;
#endif
        }
    };
}

/// Keep every MPI-owning solver object inside this scope, before DNDS Finalize.
static int Run(int argc, char **argv, double started, const UserStopSignal &signals)
{
    // The designated reader and serial partitioner may use a node-wide team.
    // Simulation switches to the per-rank team only after distribution.
    DNDS::OMP::set_serial_ingress_OMP();
    int status = 0;
    {
        const DNDS::MPIInfo mpi(MPI_COMM_WORLD);
        const DNDS::MPI::SolverFailureScope solverFailures(mpi.comm);
        try
        {
            // Own help handling so argparse never exits before MPI finalization.
            argparse::ArgumentParser arguments(
                "cauchy.exe", "1.0", argparse::default_arguments::none);
            arguments.add_argument("config")
                .default_value(std::string{})
                .help("Cauchy JSON input; paths are relative to the working directory");
            arguments.add_argument("-h", "--help").flag();
            arguments.add_argument("--check-config")
                .flag()
                .help("Print resolved configuration without constructing a mesh");
            arguments.add_argument("--partition-mesh-only").flag().help("Write each domain's partitioned H5 mesh and exit before FV setup");
            arguments.add_argument("--emit-schema")
                .flag()
                .help("Print the canonical raw-input JSON schema without reading a case");
            arguments.add_argument("--restart")
                .default_value(std::string{})
                .help("Restart from a Cauchy checkpoint");
            arguments.add_argument("--restart-mode")
                .default_value(std::string{"resume"})
                .choices("resume", "meansOnly")
                .help("meansOnly starts fresh numerical history from saved cell means; requires --restart");
            arguments.add_argument("--color")
                .default_value(std::string{})
                .help("Terminal color: auto, always or never; overrides output.consoleColor");
            arguments.add_argument("--bold")
                .default_value(std::string{})
                .help("Terminal emphasis: auto, always or never; overrides output.consoleBold");
            arguments.add_argument("--no-control")
                .flag()
                .help("Disable the embedded rank-0 HTTP query and live steering server");
            arguments.add_argument("--control-host")
                .default_value(std::string{})
                .help("Bind address for embedded HTTP control server; overrides output.control.host");
            arguments.add_argument("--control-port")
                .default_value(std::string{})
                .help("Starting port for embedded HTTP control server; overrides output.control.port");
            arguments.add_argument("-k", "--overwrite_key")
                .append()
                .default_value<std::vector<std::string>>({})
                .help("Resolved-config JSON pointer to override; pair with -v, may repeat");
            arguments.add_argument("-v", "--overwrite_value")
                .append()
                .default_value<std::vector<std::string>>({})
                .help("JSON value for the corresponding -k (quote JSON strings)");
            DNDS::MPI::LocalStage(mpi, [&]
                                  { arguments.parse_args(argc, argv); });
            if (arguments.get<bool>("--help"))
            {
                if (mpi.rank == 0)
                    std::cout << arguments;
                return 0;
            }
            if (arguments.get<bool>("--emit-schema"))
            {
                if (mpi.rank == 0)
                    std::cout << DNDS::Cauchy::SimulationConfig::InputSchema().dump(2)
                              << '\n';
                return 0;
            }

            const auto configPath = arguments.get<std::string>("config");
            const auto restartPath = arguments.get<std::string>("--restart");
            const bool meansOnly = arguments.get<std::string>("--restart-mode") == "meansOnly";
            const bool checkConfig = arguments.get<bool>("--check-config");
            DNDS::Cauchy::Json input;
            std::vector<DNDS::Cauchy::ConfigOverride> overrides;
            DNDS::MPI::LocalStage(mpi, [&]
                                  {
                DNDS_check_throw_info(!configPath.empty(), "provide a Cauchy config file or --help");
                DNDS_check_throw_info(!meansOnly || !restartPath.empty(), "--restart-mode meansOnly requires --restart");
                std::ifstream stream(configPath);
                DNDS_check_throw_info(bool(stream), "cannot open Cauchy config");
                stream >> input;
                const auto keys = arguments.get<std::vector<std::string>>("--overwrite_key");
                const auto values = arguments.get<std::vector<std::string>>("--overwrite_value");
                DNDS_check_throw_info(keys.size() == values.size(), "overwrite keys and values must be paired");
                for (DNDS::index i = 0; i < DNDS::index(keys.size()); ++i)
                {
                    DNDS_check_throw_info(!keys[i].empty() && keys[i][0] == '/', "overwrite keys must be nonempty JSON pointers");
                    overrides.push_back({keys[i], DNDS::Cauchy::Json::parse(values[i])});
                }
                for (const auto &[flag, key] : std::vector<std::pair<std::string, std::string>>{
                         {"--color", "/output/consoleColor"},
                         {"--bold", "/output/consoleBold"},
                         {"--control-host", "/output/control/host"}})
                    if (const auto value = arguments.get<std::string>(flag); !value.empty())
                        overrides.push_back({key, value});
                if (arguments.get<bool>("--no-control"))
                    overrides.push_back({"/output/control/enabled", false});
                if (const auto portText = arguments.get<std::string>("--control-port"); !portText.empty())
                    overrides.push_back({"/output/control/port", std::stoi(portText)}); });
            auto config = DNDS::Cauchy::SimulationConfig::ResolveCollective(
                input, mpi.comm, overrides);
            if (!restartPath.empty())
                config = DNDS::Cauchy::Simulation::ResolveRestartConfiguration(config, restartPath, mpi.comm);
            if (checkConfig)
            {
                if (mpi.rank == 0)
                    std::cout << config.Root().dump(2) << '\n';
                return 0;
            }

            if (arguments.get<bool>("--partition-mesh-only") || config.Time().partitionMeshOnly)
            {
                DNDS_check_throw_info(restartPath.empty(), "partition-only mesh output cannot load a solution checkpoint");
                DNDS::Cauchy::WritePartitionedMeshes(config, mpi.comm);
                return 0;
            }
            DNDS::Cauchy::Simulation simulation(config, mpi.comm,
                                                DNDS::Cauchy::Simulation::RestartGeometryFactory(config, restartPath, mpi.comm));
            if (!restartPath.empty())
                simulation.ReadCheckpoint(restartPath, meansOnly ? DNDS::Cauchy::CheckpointLoadMode::MeansOnly
                                                                 : DNDS::Cauchy::CheckpointLoadMode::Resume);
            DNDS::Cauchy::RunControl control(config, mpi.rank);
            DNDS::Cauchy::OutputCoordinator outputs(simulation, config, mpi,
                                                    started, &control,
                                                    [&]
                                                    { signals.Poll(control); });
            DNDS::Cauchy::ControlServer controlServer(
                control, config.Output().control, config.Output().prefix,
                outputs.RunManifestPath(), mpi.rank, outputs.Logger());
            controlServer.Start();
            const auto domainCount = DNDS::index(config.Domains().size());
            std::vector<DNDS::Cauchy::PhysicalStepLimit> limits(
                static_cast<size_t>(domainCount));
            const auto visitDomains = [&](const auto &action)
            {
                for (DNDS::index iDomain = 0; iDomain < domainCount; ++iDomain)
                    if (simulation.Local(iDomain))
                        action(iDomain, simulation.GetDomain(iDomain));
            };

            using DNDS::Cauchy::RunStop;
            auto stop = RunStop::None;
            bool reached = false;
            for (DNDS::index step = 0;; ++step)
            {
                {
                    const auto &liveTime = outputs.LiveTime();
                    const bool done = liveTime.tEnd > 0
                                          ? DNDS::Cauchy::EquationTimeStepper::ReachedTimeTarget(
                                                simulation.Time(), liveTime.tEnd)
                                          : step >= liveTime.steps;
                    if (done)
                        break;
                }
                stop = outputs.PollStop(outputs.LiveTime().wallSeconds > 0 &&
                                        MPI_Wtime() - started >= outputs.LiveTime().wallSeconds);
                if (stop != RunStop::None)
                    break;
                const auto &time = outputs.LiveTime();
                if (time.tEnd > 0
                        ? DNDS::Cauchy::EquationTimeStepper::ReachedTimeTarget(
                              simulation.Time(), time.tEnd)
                        : step >= time.steps)
                    break;

                DNDS::real dt = std::min(time.dt, simulation.PreparePhysicalInterval());
                if (time.cfl > 0)
                    visitDomains([&](DNDS::index, auto &domain)
                                 { dt = std::min(dt, domain.StableStep(time.cfl)); });
                dt = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Min>(
                    dt, mpi.comm);
                if (time.positivity.enabled)
                {
                    visitDomains([&](DNDS::index iDomain, auto &domain)
                                 { limits[size_t(iDomain)] = domain.LimitPhysicalStep(dt); });
                    for (DNDS::index iDomain = 0; iDomain < domainCount;
                         ++iDomain)
                        if (simulation.Local(iDomain))
                            dt = std::min(dt, limits[size_t(iDomain)].dt);
                    dt = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Min>(
                        dt, mpi.comm);
                }

                std::optional<DNDS::real> exactTarget;
                if (!time.steady)
                {
                    const auto adjusted = outputs.SnapStep(dt);
                    dt = adjusted.dt;
                    exactTarget = adjusted.exactTime;
                }
                int retries = 0;
                for (;;)
                {
                    outputs.BeginAttempt(
                        dt, retries,
                        time.steady
                            ? simulation.Time()
                            : exactTarget.value_or(simulation.Time() + dt));
                    const auto result = simulation.Advance(dt, exactTarget);
                    outputs.FlushPending();
                    if (result.interrupted)
                    {
                        stop = RunStop::Requested;
                        break;
                    }
                    if (result)
                        break;
                    stop = outputs.PollStop();
                    if (stop == RunStop::Requested)
                        break;
                    if (retries++ >= time.maxRetries)
                        DNDS::MPI::Abort(
                            mpi.comm,
                            "Cauchy timestep retries exhausted: " +
                                result.reason);
                    outputs.WarnRetry(result.reason);
                    dt *= .5;
                    exactTarget.reset();
                }
                if (stop != RunStop::None)
                    break;

                const auto &output = outputs.LiveOutput();
                const bool printStep =
                    output.consoleInterval > 0 &&
                    simulation.Step() % uint64_t(output.consoleInterval) == 0;
                reached = outputs.CompleteAcceptedStep(
                              time.steady ? 0 : dt, retries, limits,
                              time.positivity.enabled, printStep) ||
                          reached;
                if (reached)
                    break;
            }
            if (stop == RunStop::None)
                stop = outputs.PollStop();
            status = outputs.Finalize(stop, reached);
            controlServer.Stop();
        }
        catch (const std::exception &exception)
        {
            // Throws are allowed; coordinated tests may catch and recover.
            // This production try includes collectively ordered MPI work,
            // including point-to-point exchanges. A catch can report locally
            // and abort only: no retry, drain, error agreement or finalization.
            DNDS::MPI::Abort(mpi.comm, "Cauchy solver failed", exception.what());
        }
        catch (...)
        {
            DNDS::MPI::Abort(mpi.comm, "Cauchy: unknown fatal exception");
        }
        status = DNDS::MPI::AllreduceValue<DNDS::MPI::Reduction::Max>(
            status, mpi.comm);
    }
    return status;
}

int main(int argc, char **argv)
{
    UserStopSignal signals;
    if (!signals.Block())
    {
        std::cerr << "Cauchy: cannot block SIGUSR1 before starting worker threads\n";
        return 1;
    }
    if (DNDS::MPI::Init_thread(&argc, &argv) != MPI_SUCCESS)
    {
        // Initialization failed: no MPI clock, solver construction or finalize.
        std::cerr << "Cauchy: MPI initialization failed\n";
        return 1;
    }
    // Include import/partition/setup in the external wall-time budget.
    const int status = Run(argc, argv, MPI_Wtime(), signals);
    DNDS::MPI::Finalize();
    return status;
}
