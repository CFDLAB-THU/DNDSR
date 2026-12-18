#pragma once
#include "Cauchy/Riemann/RiemannFlux.hpp"
#include "Cauchy/Discretization/CellCenterViscosityView.hpp"
namespace DNDS::Cauchy::FiniteVolumeDetail
{
    struct FluxKernelPolicy
    {
        Riemann::Requirements required;
        Riemann::FluxSettings settings;
        bool rusanov = false;
        bool transverseSignal = false;
        bool pressureStencil = false;
        bool noRsOnWall = false;
        bool noGRPOnWall = false;
        bool isothermalWallInviscidMirror = false;
        Riemann::PressureBlendFlux pressureBlendFlux = Riemann::PressureBlendFlux::None;
        real pressureRatioStart = 1.05, pressureRatioFull = 2;
        real dissipationCoefficient = 1;
        Riemann::DissipationMode dissipationMode = Riemann::DissipationMode::FullUpwind;
        DNDS_DEVICE_CALLABLE bool UsesDESDissipation() const noexcept { return dissipationMode == Riemann::DissipationMode::DES; }
        DNDS_DEVICE_CALLABLE real DissipationAtFace(const CellCenterViscosityView &values, index cell, index other, real donorShield = -1) const
        {
            if (!UsesDESDissipation())
                return dissipationCoefficient;
            real shield = values.ShieldAtFace(cell, other);
            if (other == UnInitIndex && donorShield >= 0)
                shield = .5 * (shield + donorShield);
            return dissipationCoefficient + (1 - dissipationCoefficient) * shield;
        }
        DNDS_DEVICE_CALLABLE bool NeedsPressureBounds(bool useStencil) const noexcept
        {
            return (useStencil && pressureStencil) || pressureBlendFlux != Riemann::PressureBlendFlux::None || dissipationCoefficient < 1;
        }
    };
}
