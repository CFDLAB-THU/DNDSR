#pragma once

#include "PreparedDomainGeometry.hpp"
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

    struct OversetDiagnostics
    {
        real seconds = 0, imbalanceBefore = 0, imbalance = 0, rhoBefore = 0, rho = 0;
        real rhoAnchorBefore = 0, rhoAnchor = 0;
        uint64_t migrated = 0, assemblies = 0;
        /// Rank-local logical sends in measured Geom phases, excluding
        /// collectives, headers outside these phases and native mesh rebuilds.
        uint64_t overlayBytes = 0, partitionBytes = 0, solidAndBackgroundBytes = 0;
        index owned = 0, active = 0, receivers = 0, solidSamples = 0;
        bool repartitioned = false;
        uint64_t epoch = 0, copies = 0, restrictions = 0, prolongations = 0;
        uint64_t foregroundGains = 0, backgroundGains = 0, backgroundGainPieces = 0;
        uint64_t remoteSamples = 0, samples = 0, deferredForeground = 0;
        real coordinateError = 0;
        bool constantFallback = false;
        bool retainedWarmStart = false;
        OversetInitialRateReport initialRate;
        index seededRows = 0, limitedRows = 0;
        int reconstructionSweeps = 0;
        real seedRelativeUpdate = 0, reconstructionRelativeUpdate = 0, minimumTheta = 1;
    };

    std::vector<VolumeConnection> PrepareStaticTreeOverset(
        const SimulationConfig &config, const DomainPlacement &placement,
        std::vector<std::optional<PreparedDomainGeometry>> &sources, OversetDiagnostics &diagnostics,
        std::unique_ptr<TreeOversetRuntime> &runtime, const OversetResume *resume = nullptr);
}
