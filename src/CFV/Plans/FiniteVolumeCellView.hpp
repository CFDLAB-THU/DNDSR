#pragma once

#include "CFV/Plans/CartesianCellGeometryView.hpp"
#include <type_traits>

namespace DNDS::CFV
{
    /// Borrowed cell-only metrics for scalar, state and time operators. The
    /// enclosing FiniteVolumeRead retains the publication and its leases.
    /// A null eligibility pointer is the ordinary all-active mesh.
    struct StoredFiniteVolumeCellView
    {
        Runtime::ArrayView<const real, false, Runtime::FixedRows<1>> volume;
        index ownedCells = 0;
        const uint8_t *active = nullptr;

        void ValidateDevice(Runtime::Device device) const
        {
            volume.ValidateDevice(device);
            DNDS_check_throw_info(ownedCells >= 0 && ownedCells <= volume.RowCount(),
                                  "invalid stored FV cell projection");
        }
        DNDS_DEVICE_CALLABLE index NumCell() const { return ownedCells; }
        DNDS_DEVICE_CALLABLE index NumCellProc() const { return volume.RowCount(); }
        DNDS_DEVICE_CALLABLE bool IsActive(index cell) const
        {
            DNDS_HD_assert(cell >= 0 && cell < NumCellProc());
            return !active || active[cell] != 0;
        }
        DNDS_DEVICE_CALLABLE real GetCellVol(index cell) const { return volume(cell, 0); }
    };

    /// Arithmetic Cartesian cell measure and the existing solid activity.
    /// No face descriptors or materialized metric arrays enter this projection.
    /// Cell volume stays positive in a hole; eligibility is a separate query.
    template <int dim>
    struct CartesianFiniteVolumeCellView
    {
        CartesianCellGeometryView<dim> geometry;
        Runtime::ArrayView<const uint8_t> active;

        void ValidateDevice(Runtime::Device device) const
        {
            geometry.ValidateDevice(device);
            active.ValidateDevice(device);
            DNDS_check_throw_info(active.RowCount() == geometry.localCells && active.Width() == 1,
                                  "Cartesian FV cell activity differs from geometry");
        }
        DNDS_DEVICE_CALLABLE index NumCell() const { return geometry.ownedCells; }
        DNDS_DEVICE_CALLABLE index NumCellProc() const { return geometry.localCells; }
        DNDS_DEVICE_CALLABLE bool IsActive(index cell) const
        {
            DNDS_HD_assert(cell >= 0 && cell < NumCellProc());
            return active(cell, 0) != 0;
        }
        DNDS_DEVICE_CALLABLE real GetCellVol(index cell) const { return geometry.CellVolume(cell); }
    };

    static_assert(std::is_trivially_copyable_v<StoredFiniteVolumeCellView> &&
                  std::is_standard_layout_v<StoredFiniteVolumeCellView>);
    static_assert(std::is_trivially_copyable_v<CartesianFiniteVolumeCellView<2>> &&
                  std::is_standard_layout_v<CartesianFiniteVolumeCellView<2>>);
    static_assert(std::is_trivially_copyable_v<CartesianFiniteVolumeCellView<3>> &&
                  std::is_standard_layout_v<CartesianFiniteVolumeCellView<3>>);
}
