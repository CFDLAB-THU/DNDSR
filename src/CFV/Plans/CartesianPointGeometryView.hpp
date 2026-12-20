#pragma once

#include "Geom/Cartesian/CartesianMeshView.hpp"
#include <type_traits>

namespace DNDS::CFV
{
    /// Borrowed geometry needed by point and cached face bases. The retained
    /// basis read owns these buffers; no metrics or metadata are copied here.
    /// Explicit parent sides select cached face maps, including self-periodic
    /// occurrences, without carrying the complete mesh incidence descriptor.
    template <int dim>
    struct CartesianPointGeometryView
    {
        Runtime::ArrayView<const uint32_t> cellKeys;
        Runtime::ArrayView<const index> faceCells;
        Runtime::ArrayView<const uint8_t> parentMaps;
        Geom::Cartesian::CartesianRoot<dim> root;
        unsigned height = 0;
        index ownedCells = 0, localCells = 0, ownedFaces = 0, localFaces = 0;
        const void *publicationIdentity = nullptr;

        static CartesianPointGeometryView From(const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh)
        {
            return {mesh.cellKeys, mesh.faceCells, mesh.parentMaps, mesh.root, mesh.height,
                    mesh.ownedCells, mesh.localCells, mesh.ownedFaces, mesh.localFaces, mesh.publicationIdentity};
        }
        void ValidateDevice(Runtime::Device device) const
        {
            Runtime::ValidateViewDevices(device, cellKeys, faceCells, parentMaps);
            DNDS_check_throw_info(publicationIdentity && ownedCells >= 0 && localCells >= ownedCells &&
                                      ownedFaces >= 0 && localFaces >= ownedFaces &&
                                      cellKeys.RowCount() == localCells && cellKeys.Width() == dim + 1 &&
                                      faceCells.RowCount() == localFaces && faceCells.Width() == 2 &&
                                      parentMaps.RowCount() == localFaces && parentMaps.Width() == 4,
                                  "invalid Cartesian point geometry projection");
        }
        /// Only the operations below and cell point sampling may use this
        /// partial descriptor. Geom remains the single definition of their
        /// key/root and parent-map arithmetic; unrelated mesh views stay empty.
        DNDS_DEVICE_CALLABLE Geom::Cartesian::CartesianMeshKernelView<dim> Geometry() const
        {
            Geom::Cartesian::CartesianMeshKernelView<dim> result;
            result.cellKeys = cellKeys;
            result.faceCells = faceCells;
            result.parentMaps = parentMaps;
            result.root = root;
            result.height = height;
            result.ownedCells = ownedCells;
            result.localCells = localCells;
            result.ownedFaces = ownedFaces;
            result.localFaces = localFaces;
            result.publicationIdentity = publicationIdentity;
            return result;
        }
        DNDS_DEVICE_CALLABLE Geom::Cartesian::Point<dim> CellCenter(index cell) const { return Geometry().CellCenter(cell); }
        DNDS_DEVICE_CALLABLE real CellSide(index cell) const { return Geometry().CellSide(cell); }
        DNDS_DEVICE_CALLABLE auto FaceCells(index face) const { return Geometry().FaceCells(face); }
        DNDS_DEVICE_CALLABLE Geom::Cartesian::FaceParentMap FaceInParent(index face, unsigned parent) const
        {
            return Geometry().FaceInParent(face, parent);
        }
    };
    static_assert(std::is_trivially_copyable_v<CartesianPointGeometryView<2>>);
    static_assert(std::is_trivially_copyable_v<CartesianPointGeometryView<3>>);
}
