#pragma once

#include "Geom/Cartesian/CartesianMeshView.hpp"
#include "Geom/TreeOverset/ActiveCellFacesView.hpp"

namespace DNDS::CFV
{
    /// Borrowed numerical projection of the unchanged material tree topology.
    /// A solid neighbor remains available through mesh/RawOther for geometry,
    /// while Other returns only a numerical fluid neighbor. The enclosing read
    /// retains both publications through execution. No cell metric is stored.
    /// Persistent descriptors own their view metadata. A kernel can instead
    /// bind references to the fields of an existing immutable descriptor.
    template <int dim, bool Borrowed = false>
    struct CartesianNumericalTopologyView
    {
        using Mesh = Geom::Cartesian::CartesianMeshKernelView<dim>;
        using Activity = Geom::TreeOverset::ActiveCellFacesView;
        std::conditional_t<Borrowed, const Mesh &, Mesh> mesh;
        std::conditional_t<Borrowed, const Activity &, Activity> activeFaces;
        /// Compatibility for standalone geometric bank construction only.
        /// FiniteVolumePlan always supplies an explicit activity publication.
        bool implicitAllActive = false;

        DNDS_HD_INLINE static CartesianNumericalTopologyView AllActiveGeometry(
            Geom::Cartesian::CartesianMeshKernelView<dim> geometry)
        {
            static_assert(!Borrowed, "standalone geometric topology must retain its descriptors");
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
        /// Check once when publishing a new host ordering or activity mask.
        /// The immutable device projection then needs only the slot bounds.
        void ValidateHostIncidences(bool allowOversetHoles = false) const;
        DNDS_HD_INLINE bool IsActive(index cell) const
        {
            DNDS_HD_assert(cell >= 0 && cell < mesh.cellKeys.RowCount());
            if (cell >= mesh.localCells)
                return false; // A retained geometric parent outside the numerical support.
            return implicitAllActive || activeFaces.IsActive(cell);
        }
        /// Numerical sweeps consume the complete ordered CSR row, including
        /// repeated self-periodic slots. Only standalone bank setup has no row.
        DNDS_HD_INLINE auto ActiveIncidences(index cell) const
        {
            DNDS_HD_assert(!implicitAllActive && cell >= 0 && cell < mesh.ownedCells);
            return activeFaces.CellFaces(cell);
        }
        DNDS_HD_INLINE index FaceCount(index cell) const
        {
            DNDS_HD_assert(cell >= 0 && cell < mesh.ownedCells);
            return implicitAllActive ? index(mesh.CellFaces(cell).size()) : index(activeFaces.CellFaces(cell).size());
        }
        DNDS_HD_INLINE Geom::TreeOverset::ActiveFaceIncidence FaceInfo(index cell, index slot) const
        {
            if (!implicitAllActive)
            {
                const auto row = ActiveIncidences(cell);
                DNDS_HD_assert(slot >= 0 && slot < row.size());
                return row[slot];
            }
            DNDS_HD_assert(slot >= 0 && slot < FaceCount(cell));
            const auto face = mesh.CellFaces(cell)[slot];
            const auto parent = mesh.FaceParentSlot(cell, slot);
            const auto other = mesh.FaceCells(face)[1 - parent];
            return {face, other, rowsize(slot), mesh.GetFaceZone(face),
                    other == UnInitIndex ? Geom::TreeOverset::ActiveFaceKind::PhysicalBoundary : Geom::TreeOverset::ActiveFaceKind::Neighbor,
                    parent == 0};
        }
        DNDS_HD_INLINE Geom::TreeOverset::ActiveFaceIncidence Incidence(index cell, index face, index slot) const
        {
            const auto result = FaceInfo(cell, slot);
            DNDS_HD_assert(result.face == face);
            return result;
        }
        DNDS_HD_INLINE index Other(index cell, index face, index slot) const { return Incidence(cell, face, slot).neighbor; }
        DNDS_HD_INLINE index RawOther(index cell, index face, index slot) const
        {
            if (implicitAllActive)
                return mesh.OtherCell(cell, face);
            // Historical CellIsFaceBack is true for canonical parent zero.
            return mesh.FaceCells(face)[Back(cell, face, slot) ? 1 : 0];
        }
        DNDS_HD_INLINE bool Back(index cell, index face, index slot) const { return Incidence(cell, face, slot).back; }
        DNDS_HD_INLINE int32_t Zone(index cell, index face, index slot) const { return Incidence(cell, face, slot).zone; }
        DNDS_HD_INLINE Geom::TreeOverset::ActiveFaceKind Role(index cell, index face, index slot) const
        {
            return Incidence(cell, face, slot).kind;
        }
        /// Numerical parents retain their canonical side. Projected meshes
        /// can keep geometry-only keys beyond the active/ghost prefix.
        DNDS_HD_INLINE std::array<index, 2> FaceCells(index face) const
        {
            const auto raw = mesh.FaceCells(face);
            if ((implicitAllActive || activeFaces.allLocalActive) && mesh.cellKeys.RowCount() == mesh.localCells)
                return {raw[0], raw[1]};
            return {raw[0] != UnInitIndex && IsActive(raw[0]) ? raw[0] : UnInitIndex,
                    raw[1] != UnInitIndex && IsActive(raw[1]) ? raw[1] : UnInitIndex};
        }
        /// First active parent in canonical order; -1 if both are holes.
        /// Physical-boundary consumers additionally require one active parent.
        DNDS_HD_INLINE int ActiveParentSlot(index face) const
        {
            const auto parents = FaceCells(face);
            return parents[0] != UnInitIndex ? 0 : parents[1] != UnInitIndex ? 1
                                                                             : -1;
        }
        /// IDs and slots are unchanged by the activity projection. This span
        /// borrows the retained geometry directly, never this transient view.
        DNDS_HD_INLINE Runtime::RowSpan<const index> Faces(index cell) const
        {
            const auto row = mesh.CellFaces(cell);
            return {row.data(), IsActive(cell) ? row.size() : 0, row.ElementStride()};
        }
    };

    namespace Detail
    {
        /// Common geometric part of the gradient and VR lookup keys. The
        /// operators append their own BC policy and self-coupling bits.
        struct CartesianPatchSignature
        {
            uint32_t bits;
            bool exterior;
        };

        template <int dim>
        DNDS_HD_INLINE CartesianPatchSignature PatchSignature(
            const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh, index cell,
            const Geom::TreeOverset::ActiveFaceIncidence &link)
        {
            const auto key = mesh.CellKey(cell);
            const auto patch = mesh.IntegrationFaceKey(link.face);
            const auto parent = mesh.FaceInParent(link.face, link.back ? 0 : 1);
            const auto other = link.neighbor == UnInitIndex ? mesh.FaceCells(link.face)[link.back ? 1 : 0] : link.neighbor;
            const bool exterior = other == UnInitIndex;
            const auto neighbor = exterior ? key : mesh.CellKey(other);
            const int difference = int(neighbor.level) - int(key.level);
            const uint32_t relation = exterior ? 3u : uint32_t(difference + 1);
            uint32_t mask = 0;
            int tangent = 0;
            for (int axis = 0; axis < dim; ++axis)
                if (axis != patch.axis)
                {
                    bool positive = difference == 1 && patch.anchor[axis] > key.anchor[axis];
                    if (difference == -1)
                    {
                        const int64_t a = 2 * int64_t(key.anchor[axis]) + (int64_t(1) << (mesh.height - key.level));
                        const int64_t b = 2 * int64_t(neighbor.anchor[axis]) + (int64_t(1) << (mesh.height - neighbor.level));
                        positive = b > a;
                    }
                    if (positive)
                        mask |= 1u << tangent;
                    ++tangent;
                }
            return {uint32_t(patch.axis) | (uint32_t(parent.boxSide % 2) << 2) | (relation << 3) | (mask << 5), exterior};
        }
    }

    template <int dim>
    using CartesianNumericalTopologyRef = CartesianNumericalTopologyView<dim, true>;
}
