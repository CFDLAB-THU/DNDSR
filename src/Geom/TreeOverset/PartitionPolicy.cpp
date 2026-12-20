#include "PartitionPolicy.hpp"
#include <cstring>

namespace DNDS::Geom::TreeOverset
{
    namespace
    {
        uint64_t Bits(real value)
        {
            uint64_t result;
            static_assert(sizeof(result) == sizeof(value));
            std::memcpy(&result, &value, sizeof(result));
            return result;
        }
        void ValidateMetrics(const PlacementMetrics &metrics)
        {
            DNDS_check_throw_info(std::isfinite(metrics.imbalance) && metrics.imbalance >= 0 &&
                                      std::isfinite(metrics.rho) && metrics.rho >= 0 && metrics.rho <= 1 &&
                                      std::isfinite(metrics.rhoAnchor) && metrics.rhoAnchor >= 0 && metrics.rhoAnchor <= 1,
                                  "invalid placement metrics");
        }
    }
    void PartitionWeights::Validate() const
    {
        DNDS_check_throw_info(backgroundBase > 0 && foregroundBase > 0 && solidBase > 0,
                              "indivisible mesh bundles require positive maintenance weights");
        for (real value : {backgroundBase, backgroundActive, foregroundBase, foregroundActive, solidBase, foregroundIncidence, solidIncidence})
            DNDS_check_throw_info(std::isfinite(value) && value >= 0, "invalid mesh work weight");
    }
    uint64_t MigrationEstimate::Total() const
    {
        const auto limit = std::numeric_limits<uint64_t>::max();
        DNDS_check_throw_info(foreground <= limit - background && foreground + background <= limit - solid,
                              "migration entity count overflow");
        return foreground + background + solid;
    }
    real WorkImbalance(const std::vector<real> &rankWork)
    {
        DNDS_check_throw_info(!rankWork.empty(), "empty rank work vector");
        real total = 0, maximum = 0;
        for (real value : rankWork)
        {
            DNDS_check_throw_info(std::isfinite(value) && value >= 0, "invalid rank work");
            total += value;
            maximum = std::max(maximum, value);
        }
        DNDS_check_throw_info(std::isfinite(total) && total > 0, "invalid global work total");
        return std::max(real(0), maximum / (total / rankWork.size()) - 1);
    }
    void PartitionPolicy::Validate() const
    {
        DNDS_check_throw_info(std::isfinite(loadTolerance) && loadTolerance >= 0 &&
                                  std::isfinite(localityTolerance) && localityTolerance >= 0 && localityTolerance <= 1 &&
                                  std::isfinite(triggerFraction) && triggerFraction > 0 && triggerFraction <= 1 &&
                                  std::isfinite(minimumRelativeBenefit) && minimumRelativeBenefit >= 0 && minimumRelativeBenefit < 1 && cadence > 0,
                              "invalid partition policy");
    }
    PartitionDecision PartitionPolicy::AssessCurrent(const PlacementMetrics &current, uint64_t epoch,
                                                     std::optional<uint64_t> lastMigration, bool force) const
    {
        Validate();
        ValidateMetrics(current);
        DNDS_check_throw_info(!lastMigration || *lastMigration <= epoch, "partition history is from a future epoch");
        PartitionDecision result;
        result.loadTriggered = loadEnabled && current.imbalance > loadTolerance * triggerFraction;
        result.localityTriggered = localityEnabled && current.rho > localityTolerance * triggerFraction;
        result.forced = force;
        const bool hardViolation = (loadEnabled && hardLoad && current.imbalance > loadTolerance) ||
                                   (localityEnabled && hardLocality && current.rho > localityTolerance);
        const bool unmet = (loadEnabled && current.imbalance > loadTolerance) || (localityEnabled && current.rho > localityTolerance);
        if (!force && !result.loadTriggered && !result.localityTriggered)
            return result;
        const bool scheduled = epoch % cadence == 0 && (!lastMigration || epoch - *lastMigration >= cooldown);
        if (!force && !hardViolation && !scheduled)
        {
            result.reason = PartitionReason::DeferredSoftTarget;
            result.degraded = unmet;
            return result;
        }
        result.reason = PartitionReason::Requested;
        result.degraded = unmet;
        return result;
    }
    PartitionDecision PartitionPolicy::Decide(const PlacementMetrics &current, const PlacementMetrics &candidate,
                                              const MigrationEstimate &migration, uint64_t epoch,
                                              std::optional<uint64_t> lastMigration, bool force) const
    {
        auto result = AssessCurrent(current, epoch, lastMigration, force);
        ValidateMetrics(candidate);
        if (result.reason != PartitionReason::Requested)
            return result;
        const bool hardViolation = (loadEnabled && hardLoad && current.imbalance > loadTolerance) ||
                                   (localityEnabled && hardLocality && current.rho > localityTolerance);
        if ((loadEnabled && hardLoad && candidate.imbalance > loadTolerance) ||
            (localityEnabled && hardLocality && candidate.rho > localityTolerance))
        {
            result.action = hardViolation || force ? PartitionAction::Reject : PartitionAction::Retain;
            result.reason = PartitionReason::CandidateMissesHardTarget;
            return result;
        }
        if (migration.Total() > maximumMovedEntities)
        {
            result.action = hardViolation || force ? PartitionAction::Reject : PartitionAction::Retain;
            result.reason = PartitionReason::MigrationBudget;
            return result;
        }
        const auto merit = [&](const PlacementMetrics &metrics)
        {
            // Positive denominators also cover an exact-zero configured limit.
            return std::max(loadEnabled ? metrics.imbalance / std::max(loadTolerance, real(1e-12)) : 0,
                            localityEnabled ? metrics.rho / std::max(localityTolerance, real(1e-12)) : 0);
        };
        if (!force && merit(candidate) >= merit(current) * (1 - minimumRelativeBenefit))
        {
            result.action = hardViolation ? PartitionAction::Reject : PartitionAction::Retain;
            result.reason = PartitionReason::InsufficientBenefit;
            return result;
        }
        result.action = PartitionAction::Repartition;
        result.reason = PartitionReason::Requested;
        result.degraded = (loadEnabled && candidate.imbalance > loadTolerance) || (localityEnabled && candidate.rho > localityTolerance);
        return result;
    }
    void PartitionPolicy::Agree(const std::shared_ptr<Runtime::CommunicationContext> &context) const
    {
        context->LocalStage([&]
                            { Validate(); });
        Setup::AgreeControl(context, std::array<uint64_t, 11>{loadEnabled, localityEnabled, hardLoad, hardLocality,
                                                              Bits(loadTolerance), Bits(localityTolerance), Bits(triggerFraction), Bits(minimumRelativeBenefit), cadence, cooldown, maximumMovedEntities});
    }
}
