#pragma once

#include "DNDS/Core/OptionalRef.hpp"

#include "Cauchy/Discretization/BoundaryFluxIntegral.hpp"
#include <optional>
#include <memory>

namespace DNDS::Cauchy
{
    class PreparedImmersedWall;
    class OutputStaging;
    class PreparedVisualization;
    class Domain;
    class Simulation;
    class SpatialBatch;
    class NumericalReductions;
    struct DomainSettings;
    struct ImmersedLoads;
    struct ImmersedSiteObservation;

    /// Compact reporting payload indexed by simulation domain, even for
    /// disjoint placements. Absent slots never allocate a mesh or FV field.
    struct HistorySample
    {
        bool member = false;
        bool residualAvailable = false;
        real volume = 0;
        std::vector<real> bounds; ///< local (-min,max), published (min,max)
        std::vector<BoundaryFluxIntegral> fluxes;
        std::pair<index, real> positivity{0, 1};
        std::array<real, 14> diagnostics{};
    };

    /// One accepted endpoint shared by the requested consumers. A supplied
    /// interval starts at the preceding accepted time, never a rejected trial.
    struct AcceptedObservation
    {
        bool visualization = false;
        std::optional<real> statisticsSince;
        index wallSequence = 0;
        std::shared_ptr<const PreparedImmersedWall> wall;
    };

    /// Reporting boundary for accepted states and nonlinear observations.
    /// Communication is explicit here. Only compact local results cross
    /// ranks. A rank outside every numerical group still enters each round.
    class HistoryBatch
    {
        struct Slot;
        static bool NeedsFlux(const Domain &, real previous);
        static std::vector<std::optional<PreparedVisualization>> Capture(const std::vector<Domain *> &, const NumericalReductions &, int, OutputStaging &, bool internal);
        static void Prepare(std::vector<Slot> &, const NumericalReductions &, SpatialBatch &);
        static std::vector<HistorySample> Measure(std::vector<Slot> &, const NumericalReductions &, SpatialBatch &, bool bounds, OptionalRef<AcceptedObservation> observation = {});

    public:
        /// Called after all requested local measurements. The shape round
        /// distinguishes an absent owner from an unavailable face product.
        static void Combine(std::vector<HistorySample> &, const NumericalReductions &, bool accepted);
        /// One admitted IBM observation for all requested body IDs. The
        /// endpoint cache contains reduced loads only, never site payloads.
        static std::vector<ImmersedLoads> ObserveImmersed(Domain &, const std::vector<std::optional<index>> &bodies,
                                                          OptionalRef<std::vector<ImmersedSiteObservation>> rows = {});
        static PreparedImmersedWall CaptureImmersedWall(Domain &, bool internal, index sequence);
        static std::vector<HistorySample> Accepted(Simulation &, const std::vector<int> &forceZones,
                                                   const std::vector<std::vector<int>> &fluxZones,
                                                   bool record, bool bounds, OptionalRef<AcceptedObservation> observation = {});
        static void PrepareVisualization(Simulation &);
        /// Observation is a controller phase. Only endpoint freshness and
        /// trace provenance require agreement. Running moments are local.
        static void RecordStatistics(Simulation &, real previous);
        static void RecordStatistics(Domain &, real previous);
        /// Capture all slots before invoking any file writer. Internal
        /// snapshots read the current implicit trial and omit accepted averages.
        static std::vector<std::optional<PreparedVisualization>> CaptureVisualization(Simulation &, int, OutputStaging &, bool internal = false);
        static PreparedVisualization CaptureSingle(Domain &, int, OutputStaging &, bool internal);
        /// Standalone one-domain entry points use the same schedule.
        static void PrepareSingle(Domain &);
        static std::vector<real> BoundsSingle(Domain &, bool trial);
        static std::vector<BoundaryFluxIntegral> FluxesSingle(Domain &, const std::vector<int> &zones);
        static std::array<real, 14> Single(Domain &, const DomainSettings &, const std::vector<int> &);
    };
}
