#pragma once

#include "Geom/Cartesian/CartesianMeshView.hpp"
#include "CFV/Plans/CartesianRadialGeometry.hpp"

namespace DNDS::CFV
{
    /// Cell-only projection for volume kernels. The retained FV read owns the
    /// topology; no face arrays or duplicate cell geometry cross the launch.
    template <int dim>
    struct CartesianCellGeometryView
    {
        Geom::GeometryRows<uint32_t, dim + 1> keys;
        Geom::Cartesian::CartesianRoot<dim> root;
        unsigned height = 0;
        index ownedCells = 0, localCells = 0;
        const void *publicationIdentity = nullptr;
        bool axisymmetric = false;

        static CartesianCellGeometryView From(const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh, bool radial = false)
        {
            return {mesh.NumericalKeys(), mesh.root, mesh.height, mesh.ownedCells, mesh.localCells, mesh.publicationIdentity, radial};
        }
        void ValidateDevice(Runtime::Device device) const
        {
            Runtime::ValidateViewDevices(device, keys);
            DNDS_check_throw_info(publicationIdentity && ownedCells >= 0 && localCells >= ownedCells &&
                                      keys.RowCount() == localCells && keys.Width() == dim + 1,
                                  "invalid Cartesian cell geometry projection");
        }
        /// Explicit descriptor snapshot for consumers that need a mesh view.
        DNDS_HD_INLINE Geom::Cartesian::CartesianMeshKernelView<dim> Geometry() const
        {
            Geom::Cartesian::CartesianMeshKernelView<dim> result;
            result.cellKeys = keys;
            result.root = root;
            result.height = height;
            result.ownedCells = ownedCells;
            result.localCells = localCells;
            return result;
        }
        DNDS_HD_INLINE Geom::Cartesian::CartesianCellMap<dim> CellMap() const & { return {keys, root, height}; }
        Geom::Cartesian::CartesianCellMap<dim> CellMap() const && = delete;
        DNDS_HD_INLINE real CellSide(index cell) const { return CellMap().CellSide(cell); }
        DNDS_HD_INLINE real CellVolume(index cell) const
        {
            const real volume = CellMap().CellVolume(cell);
            return axisymmetric ? volume * CellCenter(cell)[1] : volume;
        }
        DNDS_HD_INLINE Geom::Cartesian::Point<dim> CellCenter(index cell) const { return CellMap().CellCenter(cell); }
        DNDS_HD_INLINE Geom::tPoint CellBarycenter(index cell) const { return CartesianCellBarycenter<dim>(*this, cell, axisymmetric); }
        DNDS_HD_INLINE real CellJacobian(index cell) const { return CellMap().CellJacobian(cell); }
        DNDS_HD_INLINE Geom::Cartesian::Point<dim> CellPoint(index cell, const Geom::Cartesian::Point<dim> &reference) const
        {
            return CellMap().CellPoint(cell, reference);
        }
    };
}
