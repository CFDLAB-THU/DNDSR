#pragma once

#include "Geom/Cartesian/CartesianSolidTypes.hpp"
#include "Geom/Access/GeometryRows.hpp"
#include <cmath>

namespace DNDS::Cauchy
{
    /// Borrowed source stiffness for the auxiliary cell reduction only. The
    /// stencil's retained FV read owns these existing solid records. Call Rate
    /// only after numerical activity has been checked; no hole record is read.
    struct CellSourceRateView
    {
        Geom::GeometryRows<Geom::Cartesian::SolidCellRecord, 1> solid;
        real relaxationRate = 0;

        DNDS_DEVICE_CALLABLE real Rate(index cell) const
        {
            return relaxationRate > 0 ? relaxationRate * solid(cell, 0).Chi() : 0;
        }
        void ValidateDevice(Runtime::Device device, index requiredRows) const
        {
            solid.ValidateDevice(device);
            DNDS_check_throw_info(requiredRows >= 0 && std::isfinite(relaxationRate) && relaxationRate >= 0 &&
                                      (relaxationRate == 0 || (solid.RowCount() >= requiredRows &&
                                                               (!solid.RowCount() || solid.Width() == 1))),
                                  "invalid auxiliary source rate or solid record extent");
        }
    };
}
