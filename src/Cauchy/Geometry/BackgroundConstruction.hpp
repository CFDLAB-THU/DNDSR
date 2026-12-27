#pragma once
#include "PreparedDomainGeometry.hpp"
#include "Cauchy/Config/CartesianMeshSettings.hpp"

namespace DNDS::Cauchy
{
    class DomainPlacement;
    class SimulationConfig;
    /// Phase A settings shared by partition-only and regular ingress.
    CartesianMeshSettings InitialBackgroundSizing(const SimulationConfig &, index background, real time);
    struct BackgroundOrdering
    {
        std::vector<int> ranks;
        ssp<Runtime::CommunicationContext> context;
        BackgroundOrdering(const DomainPlacement &, index background);
    };
    Geom::Cartesian::SourceMotion ForegroundSourceMotion(const SimulationConfig &, real begin, real end);
    /// Phase B only. No wall distance, holes, joint cuts or numerical setup.
    std::optional<PreparedDomainGeometry> BuildSizedBackground(const SimulationConfig &, const DomainPlacement &, index background);
}
