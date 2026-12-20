#pragma once

#include "CFV/Plans/FiniteVolumeCellView.hpp"

namespace DNDS::Cauchy::CellKernelDetail
{
    /// Retains compatibility with explicit row selections outside mesh spaces.
    /// Empty flags select every row; the caller supplies the admitted row count.
    struct SelectedRows
    {
        Runtime::ArrayView<const uint8_t, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> flags;
        index rows = 0;
        DNDS_DEVICE_CALLABLE index NumCell() const { return rows; }
        DNDS_DEVICE_CALLABLE bool IsActive(index row) const { return !flags.RowCount() || flags(row, 0); }
        void ValidateDevice(Runtime::Device device) const
        {
            DNDS_check_throw_info(rows >= 0 && (!flags.RowCount() || flags.RowCount() == rows), "selected row mask differs");
            if (flags.RowCount())
                flags.ValidateDevice(device);
        }
    };
    /// Setup-only alias check for the borrowed inputs of cell-only launches.
    inline bool Aliases(const SelectedRows &cells, const void *output) { return output && output == cells.flags.data; }
    inline bool Aliases(const CFV::StoredFiniteVolumeCellView &cells, const void *output) { return output && output == cells.volume.data; }
    template <int dim>
    bool Aliases(const CFV::CartesianFiniteVolumeCellView<dim> &cells, const void *output)
    {
        return output && (output == cells.geometry.keys.data || output == cells.active.data);
    }
}
