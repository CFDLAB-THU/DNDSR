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
        Runtime::ArrayView<const uint32_t> keys;
        Geom::Cartesian::CartesianRoot<dim> root;
        unsigned height = 0;
        index ownedCells = 0, localCells = 0;
        const void *publicationIdentity = nullptr;
        bool axisymmetric = false;

        static CartesianCellGeometryView From(const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh, bool radial = false)
        {
            return {mesh.cellKeys, mesh.root, mesh.height, mesh.ownedCells, mesh.localCells, mesh.publicationIdentity, radial};
        }
        void ValidateDevice(Runtime::Device device) const
        {
            Runtime::ValidateViewDevices(device, keys);
            DNDS_check_throw_info(publicationIdentity && ownedCells >= 0 && localCells >= ownedCells &&
                                      keys.RowCount() == localCells && keys.Width() == dim + 1,
                                  "invalid Cartesian cell geometry projection");
        }
        /// Delegate to Geom's canonical arithmetic, keeping one definition of
        /// key/root mapping. Inlined workers eliminate unused descriptor fields.
        DNDS_DEVICE_CALLABLE Geom::Cartesian::CartesianMeshKernelView<dim> Geometry() const
        {
            Geom::Cartesian::CartesianMeshKernelView<dim> result;
            result.cellKeys = keys;
            result.root = root;
            result.height = height;
            result.ownedCells = ownedCells;
            result.localCells = localCells;
            return result;
        }
        DNDS_DEVICE_CALLABLE real CellSide(index cell) const { return Geometry().CellSide(cell); }
        DNDS_DEVICE_CALLABLE real CellVolume(index cell) const
        {
            const real volume = Geometry().CellVolume(cell);
            return axisymmetric ? volume * CellCenter(cell)[1] : volume;
        }
        DNDS_DEVICE_CALLABLE Geom::Cartesian::Point<dim> CellCenter(index cell) const { return Geometry().CellCenter(cell); }
        DNDS_DEVICE_CALLABLE Geom::tPoint CellBarycenter(index cell) const { return CartesianCellBarycenter<dim>(*this, cell, axisymmetric); }
        DNDS_DEVICE_CALLABLE real CellJacobian(index cell) const { return Geometry().CellJacobian(cell); }
        DNDS_DEVICE_CALLABLE Geom::Cartesian::Point<dim> CellPoint(index cell, const Geom::Cartesian::Point<dim> &reference) const
        {
            return Geometry().CellPoint(cell, reference);
        }
    };
}
