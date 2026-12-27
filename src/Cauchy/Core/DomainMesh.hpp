#pragma once
#include "Cauchy/Config/SimulationConfig.hpp"
#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"
#include "Geom/Cartesian/CartesianArchiveBatch.hpp"

namespace DNDS::Cauchy
{
    struct DomainSetupTimings;
    struct DomainMeshInput
    {
        const DomainConfig &domain;
        std::shared_ptr<Runtime::CommunicationContext> context;
        DomainSetupTimings &timings;
        Diagnostics::SetupProgress progress;
        bool solverFrame = true;
    };

    /// Admit one slot per logical domain on the control group. An absent
    /// slot denotes a nonmember or a separate external provider. Detached
    /// checkpoint rows override tree construction for their own slot only.
    /// Tree ghost requests stay posted across native ingress. No result is
    /// exposed until both kinds have completed and all ranks agree.
    std::vector<std::optional<PreparedDomainGeometry>> ReadDomainGeometries(
        const std::shared_ptr<Runtime::CommunicationContext> &control,
        const std::vector<std::optional<DomainMeshInput>> &inputs,
        std::vector<Geom::Cartesian::CartesianArchiveBatch::Slot> embedded = {});

    /// Stable unstructured slots on the common control group. File providers
    /// return owned data. Permutation, faces, final closure and admission run
    /// once across all meshes. Archive writers request the original file frame.
    std::vector<ssp<Geom::UnstructuredMesh>> ReadDomainMeshes(
        const std::shared_ptr<Runtime::CommunicationContext> &control,
        const std::vector<std::optional<DomainMeshInput>> &inputs);
    /// Default geometry ingress; dispatch stays below the one domain setup loop.
    PreparedDomainGeometry ReadDomainGeometry(const DomainConfig &, const MPIInfo &,
                                              const std::shared_ptr<Runtime::CommunicationContext> &, DomainSetupTimings &, Diagnostics::SetupProgress);
    /// Prepare all tree policies and pose inputs together, call the
    /// Cartesian construction providers and validate their results before
    /// returning any geometry. Empty slots exclude this control rank.
    std::vector<std::optional<PreparedDomainGeometry>> ReadCartesianDomains(
        const std::shared_ptr<Runtime::CommunicationContext> &control,
        const std::vector<std::optional<DomainMeshInput>> &inputs);
    /// Load the domain-owned mesh and apply its solver-frame geometry transform once.
    ssp<Geom::UnstructuredMesh> ReadDomainMesh(const DomainConfig &, const MPIInfo &,
                                               const std::shared_ptr<Runtime::CommunicationContext> &, DomainSetupTimings &, Diagnostics::SetupProgress);
    struct DomainWallInput
    {
        Geom::UnstructuredMesh &mesh;
        const DomainSettings &settings;
        Diagnostics::SetupProgress progress;
    };
    /// Admit all independent unstructured RANS sources before entering any
    /// wall builder. Empty slots denote nonmembers or other geometry types.
    /// Existing vectors require no subgroup operation. Only a missing field
    /// or an explicit request to include slip walls starts a geometry search.
    /// Pass the existing control context when available to share its tag space.
    void EnsureDomainWallDistances(const MPIInfo &control, const std::vector<std::optional<DomainWallInput>> &inputs,
                                   std::shared_ptr<Runtime::CommunicationContext> context = {});
    /// Standalone one-slot entry using the same reuse and selection rules.
    ssp<Geom::UnstructuredMesh> EnsureDomainWallDistance(ssp<Geom::UnstructuredMesh>, const DomainSettings &, Diagnostics::SetupProgress);
    /// Collective mesh-only frontend. Each domain writes one H5 archive before solver-frame transforms.
    void WritePartitionedMeshes(const SimulationConfig &, MPI_Comm);
}
