#pragma once

#include "CFV/Plans/CellPolynomialSampling.hpp"

namespace DNDS::Cauchy::Detail
{
    /// Counts specific to positivity. Geometry and polynomial samples are
    /// borrowed from their FV/CFV owners, without named array aliases.
    struct ModalPositivityQuadrature
    {
        index rows = 0, maximumCellPoints = 0;
        index Size() const { return rows; }
    };
    struct FiniteVolumeQuadrature
    {
        std::optional<ModalPositivityQuadrature> positivity;
        bool source = false;
        /// RANS/chemistry require quadrature; body forcing uses the cell mean.
        bool constitutive = false;
        std::optional<CFV::CellPolynomialSampling> volumeSampling;
    };
}
