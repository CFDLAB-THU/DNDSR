#pragma once

#include "DNDS/MPI/Failure.hpp"
#include "Geom/Connectivity/MeshRelationTypes.hpp"
#include "DNDS/MPI/MPI.hpp"
#include <limits>
#include <map>
#include <optional>
#include <vector>

namespace DNDS::Geom
{
    /// Durable identity is independent of process-local EntitySpace tokens.
    /// IDs are scoped by this UUID and entity kind. nextIds is a non-reuse
    /// high-water mark and must survive deletion, reorder and restart.
    struct MeshIdentity
    {
        std::string meshNamespace;
        std::map<EntityKind, index> nextIds;
    };

    /// Local metadata for a distributed identity. Members of one slot
    /// agree on the requested namespace and the set of entity families.
    struct MeshIdentityInput
    {
        MPIInfo mpi;
        MeshIdentity requested;
        std::map<EntityKind, index> maxima;
    };

    /// Only group leaders generate missing UUIDs. Exchange one bounded
    /// metadata packet for all groups, independent of the number of IDs.
    std::vector<MeshIdentity> PrepareMeshIdentities(
        const MPIInfo &control, std::vector<std::optional<MeshIdentityInput>> inputs);

    /// Synchronous one-mesh wrapper. Empty namespaces use a random UUID.
    MeshIdentity PrepareMeshIdentity(const MPIInfo &mpi, MeshIdentity requested,
                                     const std::map<EntityKind, index> &localOwnedMaxima);
}
