#pragma once

#include "Geom/Setup/RecordBatch.hpp"
#include <cmath>
#include <limits>
#include <optional>

namespace DNDS::Geom::TreeOverset
{
    struct PartitionWeights
    {
        /// Base work pays for storage and maintenance even in a hole. The
        /// active increment models repeated numerical sweeps between updates.
        /// One active FG cell costs 1024 units and a BG leaf costs 3/4 as much.
        real backgroundBase = 48, backgroundActive = 720;
        real foregroundBase = 64, foregroundActive = 960;
        real solidBase = 32, foregroundIncidence = 1, solidIncidence = 1;
        void Validate() const;
    };

    struct PlacementMetrics
    {
        std::vector<real> rankWork;
        real imbalance = 0, rho = 0, rhoAnchor = 0;
        uint64_t foregroundIncidences = 0, remoteForegroundIncidences = 0, anchorRemoteForegroundIncidences = 0;
        uint64_t solidIncidences = 0, remoteSolidIncidences = 0;
    };

    struct MigrationEstimate
    {
        uint64_t foreground = 0, background = 0, solid = 0;
        uint64_t Total() const;
    };

    enum class PartitionAction : uint8_t
    {
        Retain,
        Repartition,
        Reject
    };

    enum class PartitionReason : uint8_t
    {
        WithinTargets,
        Requested,
        DeferredSoftTarget,
        CandidateMissesHardTarget,
        UnattainableHardTarget = CandidateMissesHardTarget, // historical spelling
        MigrationBudget,
        InsufficientBenefit
    };

    struct PartitionDecision
    {
        PartitionAction action = PartitionAction::Retain;
        PartitionReason reason = PartitionReason::WithinTargets;
        bool loadTriggered = false, localityTriggered = false, forced = false;
        bool degraded = false;
    };

    /// Pure CPU policy, independent of geometry validity. Mandatory hard
    /// targets are inspected on EVERY update; cadence/cooldown defer soft
    /// requests only. One candidate is evaluated, never an unbounded retry.
    struct PartitionPolicy
    {
        bool loadEnabled = true, localityEnabled = true;
        bool hardLoad = true, hardLocality = true;
        real loadTolerance = .1, localityTolerance = .2;
        /// Optional earlier soft trigger; acceptance still uses the tolerance.
        real triggerFraction = 1;
        real minimumRelativeBenefit = 0;
        uint64_t cadence = 1, cooldown = 0;
        uint64_t maximumMovedEntities = std::numeric_limits<uint64_t>::max();

        void Validate() const;
        /// Requested means a proposal is needed. Only Decide authorizes migration.
        PartitionDecision AssessCurrent(const PlacementMetrics &current, uint64_t epoch,
                                        std::optional<uint64_t> lastMigration = {}, bool force = false) const;
        PartitionDecision Decide(const PlacementMetrics &current, const PlacementMetrics &candidate,
                                 const MigrationEstimate &migration, uint64_t epoch,
                                 std::optional<uint64_t> lastMigration = {}, bool force = false) const;
        void Agree(const std::shared_ptr<Runtime::CommunicationContext> &context) const;
    };

    /// Validate a small O(P) vector and calculate its relative max/mean excess.
    real WorkImbalance(const std::vector<real> &rankWork);
}
