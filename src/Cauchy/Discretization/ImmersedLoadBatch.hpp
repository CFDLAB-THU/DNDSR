#pragma once

#include "DNDS/Core/OptionalRef.hpp"

#include "ImmersedObservations.hpp"
#include "DNDS/Runtime/Communication/CommunicationContext.hpp"

namespace DNDS::Cauchy
{
    struct ImmersedWall;
    class PreparedDomainGeometry;

    /// Observation controller for one IBM mesh. Agree the ordered request
    /// before testing cached values, even when all entries could be hits.
    /// Each null body requests a single integral over the entire surface.
    class ImmersedLoadBatch
    {
        std::shared_ptr<Runtime::CommunicationContext> _context;
        std::vector<std::optional<index>> _bodies;
        OptionalRef<std::vector<ImmersedSiteObservation>> _rows;
        void Combine(std::vector<ImmersedLoads> &loads) const;

    public:
        ImmersedLoadBatch(const std::shared_ptr<Runtime::CommunicationContext> &context,
                          const std::vector<std::optional<index>> &bodies, OptionalRef<std::vector<ImmersedSiteObservation>> rows);
        std::vector<ImmersedLoads> Reconstructed(const ImmersedObservations &, const FiniteVolume &, const CFV::DonorInputs &,
                                                 OptionalRef<const ImmersedColumnFields>, Runtime::ExecutionContext) const;
        std::vector<ImmersedLoads> Projected(const ImmersedWall &, const PreparedDomainGeometry &,
                                             const Runtime::Array<real> &state, real time) const;
    };
}
