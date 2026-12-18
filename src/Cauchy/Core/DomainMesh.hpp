#pragma once
#include "Cauchy/Config/SimulationConfig.hpp"
#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"

namespace DNDS::Cauchy
{
    struct DomainSetupTimings;
    /// Default geometry ingress; dispatch stays below the one domain setup loop.
    PreparedDomainGeometry ReadDomainGeometry(const DomainConfig &, const MPIInfo &,
                                              const std::shared_ptr<Runtime::CommunicationContext> &, DomainSetupTimings &, Diagnostics::SetupProgress);
    /// Load the domain-owned mesh and apply its solver-frame geometry transform once.
    ssp<Geom::UnstructuredMesh> ReadDomainMesh(const DomainConfig &, const MPIInfo &,
                                               const std::shared_ptr<Runtime::CommunicationContext> &, DomainSetupTimings &, Diagnostics::SetupProgress);
    /// Reuse archived nodal vectors or compute them using this domain's no-slip zones.
    ssp<Geom::UnstructuredMesh> EnsureDomainWallDistance(ssp<Geom::UnstructuredMesh>, const DomainSettings &, Diagnostics::SetupProgress);
    /// Collective mesh-only frontend. Each domain writes one H5 archive before solver-frame transforms.
    void WritePartitionedMeshes(const SimulationConfig &, MPI_Comm);
}
