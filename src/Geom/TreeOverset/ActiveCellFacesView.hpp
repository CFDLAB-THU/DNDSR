#pragma once

#include "Geom/Access/GeometryRows.hpp"

namespace DNDS::Geom::TreeOverset
{
    enum class ActiveFaceKind : uint8_t
    {
        Neighbor,
        PhysicalBoundary,
        OversetFar,
        OversetHole,
        PhysicalSolid
    };

    /// One incidence on an active, owned cell. neighbor exists only for
    /// Neighbor. slot and back retain the material incidence, including
    /// self-periodic occurrences. Historical back=true denotes parent zero.
    struct ActiveFaceIncidence
    {
        index face = UnInitIndex, neighbor = UnInitIndex;
        rowsize slot = 0;
        int32_t zone = 0;
        ActiveFaceKind kind = ActiveFaceKind::PhysicalBoundary;
        bool back = false;
        DNDS_HD_INLINE bool IsOverset() const { return kind == ActiveFaceKind::OversetFar || kind == ActiveFaceKind::OversetHole; }
    };

    struct ActiveFaceReceiver
    {
        index cell = UnInitIndex;
        ActiveFaceIncidence incidence;
    };

    /// Borrowed CPU/device projection. Material numbering is unchanged.
    /// Active owned rows retain every original face slot in original order;
    /// inactive owned rows have no incidences. The active CELL's rank owns
    /// the compact active list and receivers. Retain the owner read scope.
    struct ActiveCellFacesView
    {
        GeometryRows<uint8_t, 1> active;
        GeometryRows<index, 1> owned;
        IncidenceRows<ActiveFaceIncidence> faces;
        GeometryRows<ActiveFaceReceiver, 1> receivers;
        index ownedCells = 0, localCells = 0;
        const void *publicationIdentity = nullptr;
        /// Exact for a complete publication, including ghosts. Narrow views
        /// can conservatively leave this false. Geometry-only rows are outside
        /// localCells even when every numerical row is active.
        bool allLocalActive = false;
        DNDS_HD_INLINE bool IsActive(index localCell) const
        {
            return localCell >= 0 && localCell < localCells && (allLocalActive || active(localCell, 0) != 0);
        }
        DNDS_HD_INLINE auto CellFaces(index ownedCell) const { return faces[ownedCell]; }
        void ValidateDevice(Runtime::Device device) const
        {
            Runtime::ValidateViewDevices(device, active, owned, faces, receivers);
            DNDS_check_throw_info(publicationIdentity && ownedCells >= 0 && localCells >= ownedCells &&
                                      active.RowCount() == localCells && faces.RowCount() == ownedCells &&
                                      active.Width() == 1 && owned.Width() == 1 && receivers.Width() == 1,
                                  "invalid active-cell face read view");
        }
    };
}
