#pragma once

#include "Cauchy/IO/OutputPlan.hpp"
#include <memory>

namespace DNDS::Cauchy
{
    class Simulation;
    class PreparedImmersedWall;
    struct NonlinearSolveState;
    /** @brief Optional accepted-step and nonlinear parallel-HDF5 writer service.
     * @details Construction collectively validates MPI_THREAD_MULTIPLE and
     * duplicates each participating domain/control communicator once for an
     * independent I/O ordering namespace. Subsequent requests share them.
     * The controller stages each batch on its compute stream into pinned host
     * slots and completes D2H before returning. Both submission methods permit
     * immediate source reuse. File writes run concurrently with subsequent
     * solver updates. The next capture waits for the preceding write and
     * manifest publication before reusing the slots. HDF5 is
     * process-serialized by SerializerH5/Geom. Drain before synchronous
     * external HDF5/CGNS use, mesh mutation or shutdown. Group snapshot files
     * use domain I/O communicators and publish after a control I/O barrier.
     * A standalone SubmitInternal request retains its domain-only scope.
     * The service may not outlive MPI. Worker exceptions abort immediately.
     */
    class AsyncOutput
    {
        friend class OutputCoordinator;
        /// The controller supplies the live configuration. Capture its value
        /// before returning so a later steering event cannot alter the file.
        void SubmitInternalPrepared(Simulation &, const Json &resolved, const OutputPlan &, index domain, const std::string &token,
                                    const NonlinearSolveState &, bool checkpoint, bool visualization, Json outputController,
                                    Json snapshotManifest, index wallSequence);
        /// Accepted endpoints have already agreed on trace freshness. A
        /// nonempty internal manifest table instead requests a passive
        /// group visualization, with one manifest per domain root.
        void SubmitPrepared(Simulation &, const Json &resolved, const OutputPlan &, const std::string &token,
                            bool checkpoint, bool visualization, Json outputController, Json snapshotManifest,
                            std::shared_ptr<const PreparedImmersedWall> wall,
                            std::vector<Json> internalManifests = {});
        struct Data;
        std::unique_ptr<Data> _data;

    public:
        explicit AsyncOutput(Simulation &);
        ~AsyncOutput();
        AsyncOutput(const AsyncOutput &) = delete;
        AsyncOutput &operator=(const AsyncOutput &) = delete;
        void Submit(Simulation &, const SimulationConfig &, const OutputPlan &, const std::string &token,
                    bool checkpoint, bool visualization, Json outputController, Json snapshotManifest,
                    std::shared_ptr<const PreparedImmersedWall> wall = {});
        void SubmitInternal(Simulation &, const SimulationConfig &, const OutputPlan &, index domain, const std::string &token,
                            const NonlinearSolveState &, bool checkpoint, bool visualization, Json outputController, Json snapshotManifest, index wallSequence = 0);
        void Drain();
    };
}
