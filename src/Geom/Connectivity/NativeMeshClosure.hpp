#pragma once

#include "Geom/Unstructured/OwnedMeshData.hpp"
#include "Geom/Access/RelationAccess.hpp"

namespace DNDS::Geom
{
    /// Complete parent/node setup star derived from authoritative owned cones.
    /// Source numbering is retained; appended rows are fetched sparsely through
    /// node support even when the source CellCells graph is incomplete.
    struct NativeCellClosure
    {
        MeshAdjacency cellNodes;
        Runtime::ArrayPair<ElemInfo> cellInfo;
        std::optional<Runtime::ArrayPair<NodePeriodicBits>> cellNodesPbi;
        /// Optional elevation inputs reuse the resolved node route.
        std::optional<Runtime::ArrayPair<real>> coordinates;
        std::optional<Runtime::ArrayPair<index>> nodeIds;
    };

    struct CellClosureInput
    {
        const NativeOwnedMeshData &source;
        MPIInfo mpi;
        bool includeNodeData = false;
    };

    /// Build independent temporary node stars on the supplied control group.
    /// Each slot can use complete cell neighborhoods, supplied node support,
    /// or an inverse of its owned cones. Nonmembers leave their slot empty.
    std::vector<std::optional<NativeCellClosure>> BuildNativeCellClosures(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<std::optional<CellClosureInput>> &inputs);

    /// Temporary construction inputs from owned authoritative global cones.
    /// Does not assemble/publish a mesh or depend on existing compute ghosts.
    /// Compiles/evaluates a GhostSpec through AdjacencyRegistry, using complete
    /// CellCells when available or the node-star path otherwise; only CellNodes
    /// payloads and companions are materialized in the shared batch.
    NativeCellClosure BuildNativeCellClosure(const NativeOwnedMeshData &source, const MPIInfo &mpi);
    /// Adapter for a construction operation starting from an existing mesh.
    /// Captures owned inputs only, then uses the same temporary closure path.
    NativeCellClosure BuildNativeCellClosure(const UnstructuredMeshState &source, const MPIInfo &mpi);
}
