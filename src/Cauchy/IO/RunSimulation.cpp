#include "RunSimulation.hpp"
#include "ControlServer.hpp"
#include "OutputCoordinator.hpp"
#include "DNDS/MPI/Failure.hpp"

namespace DNDS::Cauchy
{
    int RunSimulation(const SimulationConfig &config, const MPIInfo &mpi, real started,
                      const std::string &restartPath, bool meansOnly, const std::function<void(RunControl &)> &poll)
    {
        Simulation simulation(config, mpi.comm,
                              Simulation::RestartGeometryFactory(config, restartPath, mpi.comm));
        if (!restartPath.empty())
            simulation.ReadCheckpoint(restartPath, meansOnly ? CheckpointLoadMode::MeansOnly
                                                             : CheckpointLoadMode::Resume);
        RunControl control(config, mpi.rank);
        OutputCoordinator outputs(simulation, config, mpi,
                                  started, &control,
                                  [&]
                                  { if (poll) poll(control); });
        ControlServer controlServer(
            control, config.Output().control, config.Output().prefix,
            outputs.RunManifestPath(), mpi.rank, outputs.Logger());
        controlServer.Start();
        std::vector<PhysicalStepLimit> limits;
        auto stop = RunStop::None;
        bool reached = false;
        for (index step = 0;; ++step)
        {
            {
                const auto &liveTime = outputs.LiveTime();
                const bool done = liveTime.tEnd > 0
                                      ? EquationTimeStepper::ReachedTimeTarget(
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
                    ? EquationTimeStepper::ReachedTimeTarget(
                          simulation.Time(), time.tEnd)
                    : step >= time.steps)
                break;

            real dt = simulation.SelectPhysicalStep(time, limits);
            std::optional<real> exactTarget;
            if (!time.steady && !simulation._resumedTrialDt)
            {
                const auto adjusted = outputs.SnapStep(dt);
                dt = adjusted.dt;
                exactTarget = adjusted.exactTime;
            }
            const real previousTime = simulation.Time();
            int retries = 0;
            for (;;)
            {
                outputs.BeginAttempt(
                    dt, retries,
                    time.steady
                        ? simulation.Time()
                        : exactTarget.value_or(simulation.Time() + dt));
                const auto result = simulation.AdvanceState(dt, exactTarget);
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
                          time.positivity.enabled, printStep, previousTime) ||
                      reached;
            if (reached)
                break;
        }
        if (stop == RunStop::None)
            stop = outputs.PollStop();
        const int status = outputs.Finalize(stop, reached);
        controlServer.Stop();
        return status;
    }
}
