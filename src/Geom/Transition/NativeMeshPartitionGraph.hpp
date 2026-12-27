#pragma once

#include "Geom/IO/Metis.hpp"
#include "Geom/Connectivity/MeshRelationTypes.hpp"
#include "DNDS/MPI/MPI.hpp"
#include <algorithm>
#include <utility>
#include <memory>
#include <optional>
#include <vector>

namespace DNDS::Runtime
{
    class CommunicationContext;
}

namespace DNDS::Geom
{
    class UnstructuredMeshState;
    class EntitySpace;
    struct NativeCellClosure;
    struct NativeOwnedMeshData;
    struct NativePartitionOptions;
    struct OwnedPartitionInput;

    /// Private setup descriptor for exact face-neighbor cell rows. Partition
    /// construction computes these rows for METIS; retaining them across the
    /// owned transition avoids rebuilding the same closure for local reorder.
    inline AdjacencyDescriptor NativeSetupFacialCellNeighborsKey()
    {
        auto key = Adj::Cell2Cell;
        key.path = {EntityKind::Cell, EntityKind::Cell};
        key.selection = RelationSelection::Exact;
        key.order = RelationOrder::SortedUnique;
        key.periodic = RelationPeriodicPolicy::EntityIdentity;
        key.semanticName = "geom.setup.exact-facial-neighbors";
        key.semanticVersion = 1;
        return key;
    }

    namespace detail
    {
        using NativeNeighborWeight = std::pair<index, real>;

        /// Small adjacency rows are sorted in place. Callers build with
        /// push_back, then compact once instead of paying tree allocation per
        /// neighbor.
        inline void CompactAdjacencyRow(std::vector<index> &row)
        {
            std::sort(row.begin(), row.end());
            row.erase(std::unique(row.begin(), row.end()), row.end());
        }

        /// Merge duplicate face incidences to one row entry and retain the
        /// largest diameter, matching the historical map update policy.
        inline void CompactAdjacencyRow(std::vector<NativeNeighborWeight> &row)
        {
            std::sort(row.begin(), row.end(), [](const auto &lhs, const auto &rhs)
                      { return lhs.first < rhs.first; });
            size_t output = 0;
            for (size_t input = 0; input < row.size(); ++input)
            {
                if (output && row[output - 1].first == row[input].first)
                    row[output - 1].second = std::max(row[output - 1].second, row[input].second);
                else
                    row[output++] = row[input];
            }
            row.resize(output);
        }

        /// Setup scratch passed directly to METIS/ParMETIS: owned CSR rows,
        /// current global cell targets, and optional parallel integer weights.
        /// Duplicate faces for one neighbor use the maximum physical diameter.
        struct NativePartitionGraph
        {
            std::vector<idx_t> offsets, adjacency, weights;
        };
        NativePartitionGraph BuildNativePartitionGraph(const UnstructuredMeshState &source, const MPIInfo &mpi, int edgeWeightMethod = 0);
        void ApplyPartitionWeights(const std::vector<real> &diameters, index directedEdges, real maximum, NativePartitionGraph &graph);

        struct PartitionSupport
        {
            NativePartitionGraph graph;
            std::vector<index> counts;
        };
        std::vector<std::optional<PartitionSupport>> BuildPartitionSupports(
            const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
            const std::vector<std::optional<OwnedPartitionInput>> &inputs, bool allowPrimary);

        /// Primary cell graph already published by owned construction. It uses
        /// the legacy vertex-sharing cell neighborhood and is the fast partition
        /// input when a primary Cell2Cell relation is available.
        NativePartitionGraph BuildOwnedPrimaryCellGraph(const NativeOwnedMeshData &source, const MPIInfo &mpi);
        /// Local unit-weight graph on a complete, caller-prepared cell closure.
        NativePartitionGraph LocalFacialGraph(const NativeOwnedMeshData &source, const NativeCellClosure &closure);
        /// Temporary exact facial incidence from owned cell cones. Remote
        /// inputs are sparse closure scratch, with no Face family/publication.
        NativePartitionGraph BuildOwnedPartitionGraph(const NativeOwnedMeshData &source, const MPIInfo &mpi, int edgeWeightMethod = 0);
        void ScaleNativePartitionWeights(const MPIInfo &mpi, const std::vector<real> &diameters, NativePartitionGraph &graph,
                                         std::shared_ptr<Runtime::CommunicationContext> communication = {});
        std::vector<MPI_int> PartitionNativeGraph(const EntitySpace &cells, const MPIInfo &mpi,
                                                  NativePartitionGraph graph, const NativePartitionOptions &options);
    }
}
