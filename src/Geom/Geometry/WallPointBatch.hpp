#pragma once

#include "Geom/Geometry/WallSearch.hpp"
#include "DNDS/MPI/MPI.hpp"
#include <optional>

namespace DNDS::Geom::WallSearchDetail
{
    struct PointSource
    {
        MPIInfo mpi;
        const WallSelection &wall;
        const std::vector<tPoint> &points;
        int concurrency;
    };

    /// The legacy backend posts the counts for all selections first,
    /// then posts all ID and vertex fields before the first payload wait.
    std::vector<NodalWallResult> ReplicatedBatch(const Context &control,
                                                 const std::vector<std::optional<PointSource>> &sources);

    struct DistributedSource
    {
        MPIInfo mpi;
        const WallSelection &wall;
        const std::vector<tPoint> &points;
        const WallSearchOptions &options;
        int concurrency;
        index pointBatchSize = 0;
    };

    /// Exact equality of the rank-local representation, excluding the role
    /// name. Reuse requires agreement across every member of that mesh.
    bool SamePatches(const WallSelection &a, const WallSelection &b);

    /// One BVH slot per represented wall set. Positions and outputs follow
    /// caller order, including empty slots. The controller borrows the inputs
    /// through completion. Query coordinates remain on their original rank.
    /// Per-slot results own their search and payload counters. The joint
    /// counters hold shared control bytes and communication rounds.
    std::vector<NodalWallResult> DistributedBatch(const Context &control,
                                                  const std::vector<std::optional<DistributedSource>> &sources,
                                                  WallSearchCounters &joint);

    /// All selections use the same physical dimension. A slot names both
    /// the query set and its only eligible surface. Distinct selections
    /// can share a mesh and can have identical persistent primitive IDs.
    /// Counters describe the joint exchange, including work on nonowners.
    std::vector<NodalWallResult> PointQueryBatch(const Context &control, int dimension,
                                                 const std::vector<std::optional<PointSource>> &sources,
                                                 WallSearchCounters &counters);
}
