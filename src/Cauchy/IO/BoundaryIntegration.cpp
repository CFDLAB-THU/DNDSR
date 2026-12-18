#include "Cauchy/IO/BoundaryName.hpp"
#include "Cauchy/Config/SimulationConfig.hpp"

#include <algorithm>

namespace DNDS::Cauchy
{
    bool HasIntegratedBoundaries(const DomainSettings &settings)
    {
        for (const auto &[zone, condition] : settings.boundaries)
        {
            (void)zone;
            if (condition.integrateFlux)
                return true;
        }
        return false;
    }

    std::vector<BoundaryIntegrationSpec> ResolveBoundaryIntegrationSpecs(const DomainSettings &settings)
    {
        std::vector<int> zones;
        for (const auto &[zoneKey, condition] : settings.boundaries)
            if (condition.integrateFlux)
                zones.push_back(std::stoi(zoneKey));
        std::sort(zones.begin(), zones.end());
        zones.erase(std::unique(zones.begin(), zones.end()), zones.end());

        std::vector<BoundaryIntegrationSpec> specs;
        specs.reserve(zones.size());
        for (const int zone : zones)
        {
            std::string raw;
            for (const auto &[name, id] : settings.mesh.boundaryIds)
                if (id == zone && (raw.empty() || name < raw))
                    raw = name;
            specs.push_back({zone, raw, CanonicalizeBoundaryName(raw, zone)});
        }
        BoundaryOutputDetail::DisambiguateBoundaryNames(specs);
        return specs;
    }
}
