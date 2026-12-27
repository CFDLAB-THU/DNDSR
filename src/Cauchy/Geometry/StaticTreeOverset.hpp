#pragma once

#include "PreparedDomainGeometry.hpp"
#include "OversetSizingProgress.hpp"
#include "Geom/Interface/DistributedDonorPointRoute.hpp"

namespace DNDS::Cauchy
{
    class SimulationConfig;
    class DomainPlacement;
    class TreeOversetRuntime;
    struct OversetUpdateRequest;
    struct OversetResume;

    struct VolumeReceiver
    {
        index cell, face, quadrature;
    };

    /// Numerically directed connection. Donor ranks use simulation numbering.
    struct VolumeConnection
    {
        index donor, receiver;
        std::vector<VolumeReceiver> samples;
        Geom::DistributedDonorPointRoute route;
    };

    struct OversetInitialRateReport
    {
        real before = 0, after = 0, velocityChange = 0, pressureChange = 0, momentumRateChange = 0;
        int evaluations = 0, iterations = 0;
        bool pressureAttempted = false, coupledAttempted = false;
    };

    struct OversetDeferral
    {
        index domain, materialId;
        bool repeated;
    };

    struct OversetDiagnostics
    {
        OversetSizingProgress sizing;
        real seconds = 0, imbalanceBefore = 0, imbalance = 0, rhoBefore = 0, rho = 0;
        real rhoAnchorBefore = 0, rhoAnchor = 0;
        uint64_t migrated = 0, assemblies = 0;
        /// Global count of FG cells that actually changed rank in this epoch.
        uint64_t migratedForegroundCells = 0;
        /// Rank-local logical sends in measured Geom phases, excluding
        /// collectives, headers outside these phases and native mesh rebuilds.
        uint64_t overlayBytes = 0, partitionBytes = 0, solidAndBackgroundBytes = 0;
        index owned = 0, active = 0, receivers = 0, solidSamples = 0;
        bool repartitioned = false;
        uint64_t epoch = 0, copies = 0, restrictions = 0, prolongations = 0;
        uint64_t foregroundGains = 0, backgroundGains = 0, backgroundGainPieces = 0;
        uint64_t remoteSamples = 0, samples = 0, deferredForeground = 0;
        /// Local rows of the accepted publication. Domain indices use the
        /// simulation order. Material IDs survive changes of owner.
        std::vector<OversetDeferral> deferrals;
        uint64_t foregroundLosses = 0, backgroundLossPieces = 0, mixedParents = 0, overlapSlots = 0;
        uint64_t heldActive = 0, atRisk = 0, suppressed = 0, unsupportedSites = 0, rejectedSamples = 0;
        real coordinateError = 0, closureError = 0, materialVolumeError = 0;
        /// Rank-local phases. Stage totals accumulate inside this interval,
        /// including attempted work when a step is rejected.
        real assemblySeconds = 0, projectionSeconds = 0, transferPlanSeconds = 0;
        real domainSeconds = 0, transferSeconds = 0, couplingSeconds = 0;
        real stageRoutesSeconds = 0, stageGraphSeconds = 0;
        uint64_t stageRoutes = 0, stageGraphs = 0;
        bool constantFallback = false;
        bool retainedWarmStart = false;
        OversetInitialRateReport initialRate;
        /// Most recent attempted step and count within the current epoch.
        uint64_t endpointChecks = 0;
        real endpointContinuityRatio = 0;
        real endpointContinuityRMS = 0;
        index seededRows = 0, limitedRows = 0;
        int reconstructionSweeps = 0;
        real seedRelativeUpdate = 0, reconstructionRelativeUpdate = 0, minimumTheta = 1;
    };

    std::vector<VolumeConnection> PrepareStaticTreeOverset(
        const SimulationConfig &config, const DomainPlacement &placement,
        std::vector<std::optional<PreparedDomainGeometry>> &sources, OversetDiagnostics &diagnostics,
        std::unique_ptr<TreeOversetRuntime> &runtime, const OversetResume *resume = nullptr);
}
