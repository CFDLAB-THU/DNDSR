#pragma once

#include "Geom/Cartesian/CartesianMeshView.hpp"
#include "Geom/TreeOverset/ActiveCellFacesView.hpp"

namespace DNDS::CFV
{
    /// Borrowed numerical projection of the unchanged material tree topology.
    /// A solid neighbor remains available through mesh/RawOther for geometry,
    /// while Other returns only a numerical fluid neighbor. The enclosing read
    /// retains both publications through execution. No cell metric is stored.
    template <int dim>
    struct CartesianNumericalTopologyView
    {
        Geom::Cartesian::CartesianMeshKernelView<dim> mesh;
        Geom::TreeOverset::ActiveCellFacesView activeFaces;
        /// Compatibility for standalone geometric bank construction only.
        /// FiniteVolumePlan always supplies an explicit activity publication.
        bool implicitAllActive = false;

        DNDS_DEVICE_CALLABLE static CartesianNumericalTopologyView AllActiveGeometry(
            Geom::Cartesian::CartesianMeshKernelView<dim> geometry)
        {
            return {geometry, {}, true};
        }
        void ValidateDevice(Runtime::Device device) const
        {
            mesh.ValidateDevice(device);
            if (!implicitAllActive)
            {
                activeFaces.ValidateDevice(device);
                DNDS_check_throw_info(activeFaces.ownedCells == mesh.ownedCells && activeFaces.localCells == mesh.localCells,
                                      "Cartesian numerical topology needs matching active cell extents");
            }
        }
        DNDS_DEVICE_CALLABLE bool IsActive(index cell) const
        {
            DNDS_HD_assert(cell >= 0 && cell < mesh.localCells);
            return implicitAllActive || activeFaces.IsActive(cell);
        }
        DNDS_DEVICE_CALLABLE index FaceCount(index cell) const
        {
            DNDS_HD_assert(cell >= 0 && cell < mesh.ownedCells);
            return IsActive(cell) ? index(mesh.CellFaces(cell).size()) : 0;
        }
        DNDS_DEVICE_CALLABLE Geom::TreeOverset::ActiveFaceIncidence FaceInfo(index cell, index slot) const
        {
            DNDS_HD_assert(slot >= 0 && slot < FaceCount(cell));
            if (!implicitAllActive)
            {
                // ActiveCellFaces publishes every original slot, in order,
                // for an active owned cell, including repeated periodic faces.
                const auto incidence = activeFaces.CellFaces(cell)[slot];
                DNDS_HD_assert(incidence.slot == slot && incidence.face == mesh.CellFaces(cell)[slot]);
                return incidence;
            }
            const auto raw = mesh.Incidence();
            const auto face = mesh.CellFaces(cell)[slot];
            const auto other = raw.CellFaceOther(cell, face, rowsize(slot));
            return {face, other, rowsize(slot), raw.GetFaceZone(face),
                    other == UnInitIndex ? Geom::TreeOverset::ActiveFaceKind::PhysicalBoundary : Geom::TreeOverset::ActiveFaceKind::Neighbor,
                    raw.CellIsFaceBack(cell, face, rowsize(slot))};
        }
        DNDS_DEVICE_CALLABLE Geom::TreeOverset::ActiveFaceIncidence Incidence(index cell, index face, index slot) const
        {
            const auto result = FaceInfo(cell, slot);
            DNDS_HD_assert(result.face == face);
            return result;
        }
        DNDS_DEVICE_CALLABLE index Other(index cell, index face, index slot) const { return Incidence(cell, face, slot).neighbor; }
        DNDS_DEVICE_CALLABLE index RawOther(index cell, index face, index slot) const
        {
            if (implicitAllActive)
                return mesh.OtherCell(cell, face);
            // Historical CellIsFaceBack is true for canonical parent zero.
            return mesh.FaceCells(face)[Back(cell, face, slot) ? 1 : 0];
        }
        DNDS_DEVICE_CALLABLE bool Back(index cell, index face, index slot) const { return Incidence(cell, face, slot).back; }
        DNDS_DEVICE_CALLABLE int32_t Zone(index cell, index face, index slot) const { return Incidence(cell, face, slot).zone; }
        DNDS_DEVICE_CALLABLE Geom::TreeOverset::ActiveFaceKind Role(index cell, index face, index slot) const
        {
            return Incidence(cell, face, slot).kind;
        }
        /// First active parent in canonical order; -1 if both are holes.
        /// Physical-boundary consumers additionally require one active parent.
        DNDS_DEVICE_CALLABLE int ActiveParentSlot(index face) const
        {
            const auto parents = mesh.FaceCells(face);
            for (int parent = 0; parent < 2; ++parent)
                if (parents[parent] != UnInitIndex && IsActive(parents[parent]))
                    return parent;
            return -1;
        }
        /// IDs and slots are unchanged by the activity projection. This span
        /// borrows the retained geometry directly, never this transient view.
        DNDS_DEVICE_CALLABLE Runtime::RowSpan<const index> Faces(index cell) const
        {
            const auto row = mesh.CellFaces(cell);
            return {row.data(), FaceCount(cell), row.ElementStride()};
        }
    };
}
