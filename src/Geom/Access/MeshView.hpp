#pragma once

#include "Geom/Unstructured/MeshTypes.hpp"
#include "Geom/Elements/Elements.hpp"
#include "Geom/Periodic/PeriodicTypes.hpp"
#include "DNDS/Runtime/Array/Array.hpp"
#include <type_traits>

namespace DNDS::Geom
{
    class MeshReadAccess;

    /// Variable logical width with inline storage for every supported element.
    /// Unlike tSmallCoords, resizing this output never allocates device memory.
    using MeshQueryCoords = Eigen::Matrix<real, 3, Eigen::Dynamic, Eigen::ColMajor, 3, Elem::CellNumNodeMax>;

    /// Ordered incidences. Entries retain their original slot and sentinel meanings.
    enum class MeshRelation
    {
        CellNodes,
        BoundaryNodes,
        BoundaryCells,
        CellCells,
        NodeCells,
        NodeBoundaries,
        CellFaces,
        FaceNodes,
        FaceCells,
        FaceBoundaries,
        BoundaryFaces,
        CellEdges,
        EdgeNodes,
        EdgeCells,
        CellFaceCells,
        Count
    };

    template <class T>
    using MeshRowSpan = Runtime::RowSpan<const T>;

    /// Assembly data for the access owner. All pointed-to values and row metadata
    /// must remain retained by that owner. Coordinates are rows of three reals;
    /// ElemInfo rows contain one value. Absent optional relations remain empty.
    /// Presence/state and local closure are validated before publishing a view.
    struct MeshViewStorage
    {
        Runtime::PairReadView<index> relations[static_cast<size_t>(MeshRelation::Count)]{};
        MeshAdjState relationStates[static_cast<size_t>(MeshRelation::Count)]{};
        bool relationPresent[static_cast<size_t>(MeshRelation::Count)]{};
        Runtime::PairReadView<real> coords{}, nodeWallDist{};
        Runtime::PairReadView<ElemInfo> cellElemInfo{}, bndElemInfo{}, faceElemInfo{}, edgeElemInfo{};
        Runtime::PairReadView<NodePeriodicBits> cell2nodePbi{}, bnd2nodePbi{};
        Runtime::PairReadView<NodePeriodicBits> cell2facePbi{}, face2nodePbi{};
        Runtime::PairReadView<NodePeriodicBits> cell2edgePbi{}, edge2nodePbi{};
        int dim = -1;
        bool isPeriodic = false;
        bool hasNodeWallDist = false;
        Periodicity periodicInfo{};
    };

    /// Resolve a canonical side directly from either mesh's native parent
    /// row. Only repeated periodic parents need the original incidence bit.
    template <class Parents, class SlotBits>
    DNDS_HD_INLINE unsigned IncidenceParentSlot(const Parents &parents, index cell, rowsize slot,
                                                bool periodic, const SlotBits &bits)
    {
        DNDS_HD_assert(parents[0] == cell || parents[1] == cell);
        if (parents[0] == cell && parents[1] == cell)
        {
            DNDS_HD_assert(periodic && slot >= 0);
            return bool(bits(cell, slot)) ? 1u : 0u;
        }
        return parents[0] == cell ? 0u : 1u;
    }

    /** @brief Minimal borrowed cell/face incidence data for numerical kernels.
     * @details MeshReadAccess retains every allocation. This projection neither
     * copies topology nor adds a solver-private mapping. Preserve the actual
     * cell-face slot: self-periodic faces contain two distinct incidences even
     * when both parent cell numbers are equal. Residency is checked once by the
     * host launcher, never while traversing an individual incidence.
     */
    struct CellFaceIncidenceView
    {
        Runtime::PairReadView<index> cellFaces{}, faceCells{};
        Runtime::PairReadView<NodePeriodicBits> cellFaceBits{};
        Runtime::PairReadView<ElemInfo> faceInfo{};
        bool periodic = false;
        Runtime::PairReadView<index> cellFaceNeighbors{};

        void ValidateDevice(Runtime::Device device) const
        {
            Runtime::ValidateViewDevices(device, cellFaces, faceCells);
            faceInfo.ValidateDevice(device);
            if (periodic)
                cellFaceBits.ValidateDevice(device);
            if (cellFaceNeighbors.owned.RowCount())
                cellFaceNeighbors.ValidateDevice(device);
        }
        DNDS_HD_INLINE auto CellFaces(index iCell) const { return cellFaces[iCell]; }
        DNDS_HD_INLINE Runtime::RowSpan<const index, Runtime::AccessBoundsChecks, 2, 2> FaceCells(index iFace) const
        {
            // Publication proves logical width two. Keep physical component
            // stride (including a future non-AoS mesh) without a dynamic row
            // size in repeated parent indexing inside numerical kernels.
            const auto row = faceCells[iFace];
            return {row.data(), 2, row.ElementStride()};
        }
        DNDS_HD_INLINE int GetFaceZone(index iFace) const { return faceInfo(iFace, 0).zone; }
        DNDS_HD_INLINE bool CellIsFaceBack(index iCell, index iFace, rowsize slot) const
        {
            return IncidenceParentSlot(FaceCells(iFace), iCell, slot, periodic, cellFaceBits) == 0;
        }
        DNDS_HD_INLINE index CellFaceOther(index iCell, index iFace, rowsize slot) const
        {
            if (iCell < cellFaceNeighbors.owned.RowCount())
                return cellFaceNeighbors(iCell, slot);
            return FaceCells(iFace)[CellIsFaceBack(iCell, iFace, slot) ? 1 : 0];
        }
    };
    static_assert(std::is_trivially_copyable_v<CellFaceIncidenceView>);

    /// A storage-independent kernel query view. It owns no leases or allocations.
    /// Host/device placement and dependency ordering belong to MeshReadAccess.
    /// Copying a view or row span does not extend its owner's lifetime.
    class UnstructuredMeshView
    {
        MeshViewStorage _storage{};
        friend class MeshReadAccess;
        friend class UnstructuredMeshLegacyView;

        DNDS_HD_INLINE explicit UnstructuredMeshView(const MeshViewStorage &storage) : _storage(storage) {}

        DNDS_HD_INLINE const Runtime::PairReadView<index> &RelationData(MeshRelation relation) const
        {
            return _storage.relations[static_cast<size_t>(relation)];
        }

        template <class T>
        DNDS_HD_INLINE static MeshRowSpan<T> Row(const Runtime::PairReadView<T> &data, index row)
        {
            return {data.Row(row), data.RowSize(row)};
        }

        template <size_t Width>
        DNDS_HD_INLINE Runtime::RowSpan<const index, false, Width> CellPairRow(MeshRelation relation, index row) const
        {
            const auto &pair = RelationData(relation);
            const bool owned = row < index(pair.owned.RowCount());
            const auto &segment = owned ? pair.owned : pair.ghost;
            const auto local = owned ? row : row - index(pair.owned.RowCount());
            // Publication validates the fixed table shape. Kernel access uses
            // its stride directly, with no CSR/padded metadata dispatch.
            const Runtime::ArrayView<const index, false, Runtime::FixedRows<Width>> view{
                segment.data, nullptr, segment.rows, Width, segment.stride, nullptr, Runtime::RowLayoutKind::Table, segment.device};
            return view[size_t(local)];
        }

        DNDS_DEVICE_CALLABLE tPoint TransformWallVector(const tPoint &value, NodePeriodicBits bits) const
        {
            tPoint result = value;
            // Match Periodicity::GetVectorByBits: third, second, first transform.
            for (int i = 3; i >= 1; --i)
                if (uint8_t(bits) & (uint8_t(1) << (i - 1)))
                    result = (_storage.periodicInfo.rotation[i].map() * result).eval();
            return result;
        }

        DNDS_DEVICE_CALLABLE tPoint TransformCoordinate(const tPoint &value, NodePeriodicBits bits) const
        {
            tPoint result = value;
            // Decode the portable byte directly. The legacy getP1/getP2/getP3
            // accessors are host-only; this query path must work on the device.
            for (int i = 3; i >= 1; --i)
                if (uint8_t(bits) & (uint8_t(1) << (i - 1)))
                    result = _storage.periodicInfo.TransCoord(result, -i);
            return result;
        }

        template <class TResult, class TCoords, std::enable_if_t<TResult::MaxColsAtCompileTime != Eigen::Dynamic, int> = 0>
        DNDS_DEVICE_CALLABLE void LoadCoords(MeshRowSpan<index> nodes, MeshRowSpan<NodePeriodicBits> bits,
                                             TResult &result, const TCoords &coords) const
        {
            static_assert(TResult::RowsAtCompileTime == 3, "coordinate output requires three rows");
            DNDS_HD_assert(nodes.size() <= size_t(TResult::MaxColsAtCompileTime));
            result.resize(Eigen::NoChange, nodes.size());
            for (size_t i = 0; i < nodes.size(); ++i)
                if (_storage.isPeriodic)
                    result.col(i) = TransformCoordinate(coords[nodes[i]], bits[i]);
                else
                    result.col(i) = coords[nodes[i]];
        }

        template <class TCoords>
        DNDS_HOST void LoadCoords(MeshRowSpan<index> nodes, MeshRowSpan<NodePeriodicBits> bits,
                                  tSmallCoords &result, const TCoords &coords) const
        {
            result.resize(Eigen::NoChange, nodes.size());
            for (size_t i = 0; i < nodes.size(); ++i)
                if (_storage.isPeriodic)
                    result.col(i) = TransformCoordinate(coords[nodes[i]], bits[i]);
                else
                    result.col(i) = coords[nodes[i]];
        }

    public:
        DNDS_DEVICE_TRIVIAL_COPY_DEFINE(UnstructuredMeshView, UnstructuredMeshView)

        using tAdjacencyRow = MeshRowSpan<index>;
        using tCellPairRow = Runtime::RowSpan<const index, false, 2>;
        using tPeriodicRow = MeshRowSpan<NodePeriodicBits>;

        DNDS_HD_INLINE int Dimension() const { return _storage.dim; }
        DNDS_HD_INLINE bool IsPeriodic() const { return _storage.isPeriodic; }
        DNDS_HD_INLINE const Periodicity &Periodic() const { return _storage.periodicInfo; }
        /// Borrow only cell/face topology for a compact numerical launch.
        DNDS_HD_INLINE CellFaceIncidenceView CellFaceIncidences() const
        {
            return {RelationData(MeshRelation::CellFaces), RelationData(MeshRelation::FaceCells),
                    _storage.cell2facePbi, _storage.faceElemInfo, _storage.isPeriodic};
        }
        DNDS_HD_INLINE bool HasNodeWallDist() const { return _storage.hasNodeWallDist; }
        DNDS_HD_INLINE bool HasRelation(MeshRelation relation) const
        {
            return _storage.relationPresent[static_cast<size_t>(relation)];
        }
        DNDS_HD_INLINE MeshAdjState RelationState(MeshRelation relation) const
        {
            return _storage.relationStates[static_cast<size_t>(relation)];
        }
        DNDS_HD_INLINE tAdjacencyRow Relation(MeshRelation relation, index row) const
        {
            return Row(RelationData(relation), row);
        }

        DNDS_HD_INLINE tAdjacencyRow CellNodes(index row) const { return Relation(MeshRelation::CellNodes, row); }
        DNDS_HD_INLINE tAdjacencyRow BoundaryNodes(index row) const { return Relation(MeshRelation::BoundaryNodes, row); }
        DNDS_HD_INLINE tCellPairRow BoundaryCells(index row) const { return CellPairRow<2>(MeshRelation::BoundaryCells, row); }
        DNDS_HD_INLINE tAdjacencyRow CellCells(index row) const { return Relation(MeshRelation::CellCells, row); }
        DNDS_HD_INLINE tAdjacencyRow NodeCells(index row) const { return Relation(MeshRelation::NodeCells, row); }
        DNDS_HD_INLINE tAdjacencyRow NodeBoundaries(index row) const { return Relation(MeshRelation::NodeBoundaries, row); }
        DNDS_HD_INLINE tAdjacencyRow CellFaces(index row) const { return Relation(MeshRelation::CellFaces, row); }
        DNDS_HD_INLINE tAdjacencyRow FaceNodes(index row) const { return Relation(MeshRelation::FaceNodes, row); }
        DNDS_HD_INLINE tCellPairRow FaceCells(index row) const { return CellPairRow<2>(MeshRelation::FaceCells, row); }
        DNDS_HD_INLINE tAdjacencyRow FaceBoundaries(index row) const { return Relation(MeshRelation::FaceBoundaries, row); }
        DNDS_HD_INLINE tAdjacencyRow BoundaryFaces(index row) const { return Relation(MeshRelation::BoundaryFaces, row); }
        DNDS_HD_INLINE tAdjacencyRow CellEdges(index row) const { return Relation(MeshRelation::CellEdges, row); }
        DNDS_HD_INLINE tAdjacencyRow EdgeNodes(index row) const { return Relation(MeshRelation::EdgeNodes, row); }
        DNDS_HD_INLINE tAdjacencyRow EdgeCells(index row) const { return Relation(MeshRelation::EdgeCells, row); }
        DNDS_HD_INLINE tAdjacencyRow CellFaceCells(index row) const { return Relation(MeshRelation::CellFaceCells, row); }

        DNDS_HD_INLINE tPeriodicRow CellNodePeriodicBits(index row) const { return Row(_storage.cell2nodePbi, row); }
        DNDS_HD_INLINE tPeriodicRow BoundaryNodePeriodicBits(index row) const { return Row(_storage.bnd2nodePbi, row); }
        DNDS_HD_INLINE tPeriodicRow CellFacePeriodicBits(index row) const { return Row(_storage.cell2facePbi, row); }
        DNDS_HD_INLINE tPeriodicRow FaceNodePeriodicBits(index row) const { return Row(_storage.face2nodePbi, row); }
        DNDS_HD_INLINE tPeriodicRow CellEdgePeriodicBits(index row) const { return Row(_storage.cell2edgePbi, row); }
        DNDS_HD_INLINE tPeriodicRow EdgeNodePeriodicBits(index row) const { return Row(_storage.edge2nodePbi, row); }

        DNDS_HD_INLINE index NumNode() const { return _storage.coords.owned.RowCount(); }
        DNDS_HD_INLINE index NumNodeGhost() const { return _storage.coords.ghost.RowCount(); }
        DNDS_HD_INLINE index NumNodeProc() const { return NumNode() + NumNodeGhost(); }
        DNDS_HD_INLINE index NumCell() const { return RelationData(MeshRelation::CellNodes).owned.RowCount(); }
        DNDS_HD_INLINE index NumCellGhost() const { return RelationData(MeshRelation::CellNodes).ghost.RowCount(); }
        DNDS_HD_INLINE index NumCellProc() const { return NumCell() + NumCellGhost(); }
        DNDS_HD_INLINE index NumFace() const { return RelationData(MeshRelation::FaceNodes).owned.RowCount(); }
        DNDS_HD_INLINE index NumFaceGhost() const { return RelationData(MeshRelation::FaceNodes).ghost.RowCount(); }
        DNDS_HD_INLINE index NumFaceProc() const { return NumFace() + NumFaceGhost(); }
        DNDS_HD_INLINE index NumBnd() const { return RelationData(MeshRelation::BoundaryNodes).owned.RowCount(); }
        DNDS_HD_INLINE index NumBndGhost() const { return RelationData(MeshRelation::BoundaryNodes).ghost.RowCount(); }
        DNDS_HD_INLINE index NumBndProc() const { return NumBnd() + NumBndGhost(); }
        DNDS_HD_INLINE index NumEdge() const { return RelationData(MeshRelation::EdgeNodes).owned.RowCount(); }
        DNDS_HD_INLINE index NumEdgeGhost() const { return RelationData(MeshRelation::EdgeNodes).ghost.RowCount(); }
        DNDS_HD_INLINE index NumEdgeProc() const { return NumEdge() + NumEdgeGhost(); }

        DNDS_HD_INLINE Eigen::Map<const tPoint> Coord(index node) const { return Eigen::Map<const tPoint>(_storage.coords.Row(node)); }
        DNDS_HD_INLINE Eigen::Map<const tPoint> operator[](index node) const { return Coord(node); }
        DNDS_HD_INLINE Eigen::Map<const tPoint> NodeWallDist(index node) const
        {
            DNDS_HD_assert(HasNodeWallDist());
            return Eigen::Map<const tPoint>(_storage.nodeWallDist.Row(node));
        }

        DNDS_HD_INLINE const ElemInfo &GetCellInfo(index row) const { return _storage.cellElemInfo(row, 0); }
        DNDS_HD_INLINE const ElemInfo &GetFaceInfo(index row) const { return _storage.faceElemInfo(row, 0); }
        DNDS_HD_INLINE const ElemInfo &GetBndInfo(index row) const { return _storage.bndElemInfo(row, 0); }
        DNDS_HD_INLINE const ElemInfo &GetEdgeInfo(index row) const { return _storage.edgeElemInfo(row, 0); }
        DNDS_HD_INLINE Elem::Element GetCellElement(index row) const { return Elem::Element{GetCellInfo(row).getElemType()}; }
        DNDS_HD_INLINE Elem::Element GetFaceElement(index row) const { return Elem::Element{GetFaceInfo(row).getElemType()}; }
        DNDS_HD_INLINE Elem::Element GetBndElement(index row) const { return Elem::Element{GetBndInfo(row).getElemType()}; }
        DNDS_HD_INLINE Elem::Element GetEdgeElement(index row) const { return Elem::Element{GetEdgeInfo(row).getElemType()}; }
        DNDS_HD_INLINE t_index GetCellZone(index row) const { return GetCellInfo(row).zone; }
        DNDS_HD_INLINE t_index GetFaceZone(index row) const { return GetFaceInfo(row).zone; }
        DNDS_HD_INLINE t_index GetBndZone(index row) const { return GetBndInfo(row).zone; }
        DNDS_HD_INLINE t_index GetEdgeZone(index row) const { return GetEdgeInfo(row).zone; }

        DNDS_HOST void GetCoordsOnCell(index cell, tSmallCoords &result) const
        {
            GetCoordsOnCell(cell, result, *this);
        }
        template <class TCoords>
        DNDS_HOST void GetCoordsOnCell(index cell, tSmallCoords &result, const TCoords &coords) const
        {
            DNDS_HD_assert(RelationState(MeshRelation::CellNodes) == Adj_PointToLocal);
            LoadCoords(CellNodes(cell), IsPeriodic() ? CellNodePeriodicBits(cell) : tPeriodicRow{}, result, coords);
        }
        template <class TResult, std::enable_if_t<TResult::MaxColsAtCompileTime != Eigen::Dynamic, int> = 0>
        DNDS_HD_INLINE void GetCoordsOnCell(index cell, TResult &result) const
        {
            GetCoordsOnCell(cell, result, *this);
        }
        template <class TResult, class TCoords, std::enable_if_t<TResult::MaxColsAtCompileTime != Eigen::Dynamic, int> = 0>
        DNDS_HD_INLINE void GetCoordsOnCell(index cell, TResult &result, const TCoords &coords) const
        {
            DNDS_HD_assert(RelationState(MeshRelation::CellNodes) == Adj_PointToLocal);
            LoadCoords(CellNodes(cell), IsPeriodic() ? CellNodePeriodicBits(cell) : tPeriodicRow{}, result, coords);
        }
        DNDS_HOST void GetCoordsOnFace(index face, tSmallCoords &result) const
        {
            GetCoordsOnFace(face, result, *this);
        }
        template <class TCoords>
        DNDS_HOST void GetCoordsOnFace(index face, tSmallCoords &result, const TCoords &coords) const
        {
            DNDS_HD_assert(RelationState(MeshRelation::FaceNodes) == Adj_PointToLocal);
            LoadCoords(FaceNodes(face), IsPeriodic() ? FaceNodePeriodicBits(face) : tPeriodicRow{}, result, coords);
        }
        template <class TResult, std::enable_if_t<TResult::MaxColsAtCompileTime != Eigen::Dynamic, int> = 0>
        DNDS_HD_INLINE void GetCoordsOnFace(index face, TResult &result) const
        {
            GetCoordsOnFace(face, result, *this);
        }
        template <class TResult, class TCoords, std::enable_if_t<TResult::MaxColsAtCompileTime != Eigen::Dynamic, int> = 0>
        DNDS_HD_INLINE void GetCoordsOnFace(index face, TResult &result, const TCoords &coords) const
        {
            DNDS_HD_assert(RelationState(MeshRelation::FaceNodes) == Adj_PointToLocal);
            LoadCoords(FaceNodes(face), IsPeriodic() ? FaceNodePeriodicBits(face) : tPeriodicRow{}, result, coords);
        }
        DNDS_HD_INLINE tPoint GetCoordNodeOnCell(index cell, rowsize slot) const
        {
            DNDS_HD_assert(RelationState(MeshRelation::CellNodes) == Adj_PointToLocal);
            tPoint value = Coord(CellNodes(cell)[slot]);
            return IsPeriodic() ? TransformCoordinate(value, CellNodePeriodicBits(cell)[slot]) : value;
        }
        DNDS_HD_INLINE tPoint GetCoordNodeOnFace(index face, rowsize slot) const
        {
            DNDS_HD_assert(RelationState(MeshRelation::FaceNodes) == Adj_PointToLocal);
            tPoint value = Coord(FaceNodes(face)[slot]);
            return IsPeriodic() ? TransformCoordinate(value, FaceNodePeriodicBits(face)[slot]) : value;
        }
        DNDS_HD_INLINE tPoint GetCoordWallDistOnCell(index cell, rowsize slot) const
        {
            DNDS_HD_assert(RelationState(MeshRelation::CellNodes) == Adj_PointToLocal);
            tPoint value = NodeWallDist(CellNodes(cell)[slot]);
            return IsPeriodic() ? TransformWallVector(value, CellNodePeriodicBits(cell)[slot]) : value;
        }
        DNDS_HD_INLINE tPoint GetCoordWallDistOnFace(index face, rowsize slot) const
        {
            DNDS_HD_assert(RelationState(MeshRelation::FaceNodes) == Adj_PointToLocal);
            tPoint value = NodeWallDist(FaceNodes(face)[slot]);
            return IsPeriodic() ? TransformWallVector(value, FaceNodePeriodicBits(face)[slot]) : value;
        }

        DNDS_HD_INLINE bool CellIsFaceBack(index cell, index face, rowsize cellFaceSlot) const
        {
            auto cells = FaceCells(face);
            DNDS_HD_assert(cells[0] == cell || cells[1] == cell);
            if (cells[0] == cell && cells[1] == cell)
            {
                DNDS_HD_assert(cellFaceSlot >= 0 && IsPeriodic());
                return !bool(CellFacePeriodicBits(cell)[cellFaceSlot]);
            }
            return cells[0] == cell;
        }
        DNDS_HD_INLINE index CellFaceOther(index cell, index face, rowsize cellFaceSlot) const
        {
            return FaceCells(face)[CellIsFaceBack(cell, face, cellFaceSlot) ? 1 : 0];
        }

        template <class FA, class FB, class F0>
        DNDS_DEVICE_CALLABLE auto CellOtherCellPeriodicHandle(index face, rowsize faceCellSlot, FA &&donor, FB &&main, F0 &&otherwise) const
        {
            if (!IsPeriodic())
                return otherwise();
            auto zone = GetFaceZone(face);
            if (!FaceIDIsPeriodic(zone))
                return otherwise();
            if ((faceCellSlot == 1 && FaceIDIsPeriodicMain(zone)) ||
                (faceCellSlot == 0 && FaceIDIsPeriodicDonor(zone)))
                return donor();
            if ((faceCellSlot == 1 && FaceIDIsPeriodicDonor(zone)) ||
                (faceCellSlot == 0 && FaceIDIsPeriodicMain(zone)))
                return main();
            DNDS_HD_assert(false);
            return otherwise();
        }
    };

    static_assert(std::is_trivially_copyable_v<MeshRowSpan<index>>);
    static_assert(std::is_trivially_copyable_v<MeshViewStorage>);
    static_assert(std::is_trivially_copyable_v<UnstructuredMeshView>);
    static_assert(std::is_standard_layout_v<UnstructuredMeshView>);
}
