#pragma once

#include "Geom/Unstructured/UnstructuredMesh.hpp"

namespace DNDS::Geom
{
    /// Collective staging over native authority. No writable mesh pointer
    /// escapes: getters return values, setters change an independent candidate.
    /// Explicit Commit publishes native backing; Abort/destruction discards it.
    /// Initial topology support is CellCells neighbor-order permutation only.
    /// Legacy callers explicitly publish/import before Begin; no whole legacy
    /// candidate workspace is allocated or used by an edit.
    /// Begin/Commit inherit the source's agreed communication policy. Disabled
    /// safety preflight retains local validation and aborts on failure; it does
    /// not provide rank-asymmetric rollback. All ranks call Commit in order.
    /// Changes are unioned globally before required halo refresh/publication.
    class MeshEdit
    {
        std::shared_ptr<UnstructuredMesh> _source;
        std::optional<NativeMeshData> _nativeCandidate;
        std::unique_ptr<MeshReadAccess> _sourceRead;
        Runtime::VersionStamp _stamp;
        MeshReadRequirements _requirements;
        std::vector<Elem::ElemType> _cellTypes;
        std::vector<std::vector<index>> _neighbors;
        unsigned _changes = 0;
        bool _closed = false;

        // Detached coordinate and wall-vector publications share the same
        // epoch validation and local commit. Their controllers perform the
        // collective admission before committing any destination.
        friend struct UnstructuredMesh;
        friend struct WallDistanceBatch;
        friend struct CoordinateEditBatch;
        static std::shared_ptr<UnstructuredMeshState> PrepareGeometry(
            const UnstructuredMesh &mesh, const std::shared_ptr<const UnstructuredMeshState> &prepared,
            const Runtime::VersionStamp &stamp);
        static void CommitGeometry(UnstructuredMesh &mesh, std::shared_ptr<UnstructuredMeshState> next, Runtime::Change changes);

        MeshEdit() = default;
        void Check() const;
        static void CheckRow(index row, index count);

    public:
        static MeshEdit Begin(std::shared_ptr<UnstructuredMesh> source, int ghostLayers = 1);
        MeshEdit(const MeshEdit &) = delete;
        MeshEdit &operator=(const MeshEdit &) = delete;
        MeshEdit(MeshEdit &&) noexcept = default;
        MeshEdit &operator=(MeshEdit &&) = delete;
        bool Closed() const { return _closed || !_source; }
        index NumNode() const;
        index NumCell() const;
        tPoint Coord(index row) const;
        void SetCoord(index row, const tPoint &value);
        ElemInfo CellInfo(index row) const;
        void SetCellInfo(index row, const ElemInfo &value);
        std::vector<index> CellNeighbors(index row) const;
        void SetCellNeighbor(index row, rowsize slot, index value);
        void Commit();
        void Abort();
    };
}
