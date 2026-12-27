#pragma once

#include "Cauchy/Core/Domain.hpp"
#include <optional>
#include <vector>

namespace DNDS::Cauchy
{
    class Simulation;

    /// Foreground controller for accepted checkpoints. The returned slots
    /// follow simulation order on every rank. Nonmembers have no image.
    /// Supplying I/O contexts preserves the asynchronous writer's namespaces.
    class CheckpointBatch final
    {
        friend class Domain;
        struct Preparation;
        struct Reader;
        using Records = std::vector<std::unique_ptr<IO::DomainCheckpointRead>>;
        static Records Read(const std::shared_ptr<Runtime::CommunicationContext> &control, RankExecution &rank,
                            const std::vector<Domain *> &domains, const std::vector<std::string> &paths,
                            const Json &resolved, CheckpointLoadMode mode);
        static Domain::CheckpointCandidate Wrap(Domain &, std::unique_ptr<IO::DomainCheckpointRead>);

    public:
        using Images = std::vector<std::optional<PreparedCheckpoint>>;
        using Contexts = std::vector<std::shared_ptr<Runtime::CommunicationContext>>;

        /// All control ranks enter, including nonmembers. Hold trial leases
        /// through admission of all fields. No accepted data are published.
        static std::vector<std::optional<Domain::CheckpointCandidate>> Prepare(
            const std::shared_ptr<Runtime::CommunicationContext> &control, RankExecution &rank,
            const std::vector<Domain *> &domains, const std::vector<std::string> &paths,
            const Json &resolved, CheckpointLoadMode mode);

        static Images Capture(const Simulation &, CheckpointPreparation, OutputStaging &,
                              const Contexts &io = {});
    };
}
