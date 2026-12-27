#pragma once

#include "Cauchy/Config/SimulationConfig.hpp"
#include "DNDS/MPI/MPI.hpp"
#include <functional>

namespace DNDS::Cauchy
{
    class RunControl;

    /// Drive one resolved simulation on the supplied control communicator.
    /// This owns the physical-step, retry, steering and output lifecycle for
    /// both frontends. The caller owns MPI and any process signal handlers.
    /// Resolve checkpoint configuration before entry. Unexpected exceptions
    /// must escape directly to the caller's fatal solver boundary.
    int RunSimulation(const SimulationConfig &config, const MPIInfo &mpi, real started,
                      const std::string &restartPath, bool meansOnly,
                      const std::function<void(RunControl &)> &poll = {});
}
