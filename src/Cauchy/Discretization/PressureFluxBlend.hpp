#pragma once
#include "Cauchy/Discretization/FiniteVolumeKernelPolicy.hpp"
#include "Cauchy/Physics/RiemannPreparation.hpp"
#include "Cauchy/Riemann/RiemannFluxMath.hpp"

namespace DNDS::Cauchy::FiniteVolumeDetail
{
    DNDS_DEVICE_CALLABLE inline real PressureRatioWeight(real minimum, real maximum, real start, real full) noexcept
    {
        const real ratio = maximum / minimum;
        if (ratio <= start)
            return 0;
        if (ratio >= full)
            return 1;
        const real x = (ratio - start) / (full - start);
        return x * x * (3 - 2 * x);
    }

    /// Combine packed [min,max] rows on the two sides of a face. The cap on
    /// the AUSMPW+ minimum does not change the physical extrema for blending.
    template <class PressureRows>
    DNDS_DEVICE_CALLABLE inline real ApplyFacePressureStencil(
        const FluxKernelPolicy &policy, bool useStencil, const PressureRows &bounds,
        index own, index other, Riemann::FluxSettings &settings) noexcept
    {
        real minimum = bounds(own, 0);
        if (other != UnInitIndex)
            minimum = DNDS::Math::ScalarMin(minimum, bounds(other, 0));
        if (useStencil && policy.pressureStencil)
            settings.pressureStencilMin = DNDS::Math::ScalarMin(settings.pressureStencilMin, minimum);
        const bool blend = policy.pressureBlendFlux != Riemann::PressureBlendFlux::None;
        if (!blend && settings.dissipationScale == 1)
            return 0;
        real maximum = bounds(own, 1);
        if (other != UnInitIndex)
            maximum = DNDS::Math::ScalarMax(maximum, bounds(other, 1));
        const real weight = PressureRatioWeight(minimum, maximum, policy.pressureRatioStart, policy.pressureRatioFull);
        settings.dissipationScale += weight * (1 - settings.dissipationScale);
        return blend ? weight : 0;
    }

    DNDS_DEVICE_CALLABLE inline real BlendFluxValue(real flux, real shockFlux, real weight) noexcept
    {
        return weight == 1 ? shockFlux : (1 - weight) * flux + weight * shockFlux;
    }

    /// Blend after directional recombination, using the original face normal
    /// and the same admissible face states. The separate PP flux stays intact.
    DNDS_DEVICE_CALLABLE inline void BlendFlowToShockFlux(
        FlowState &flux, Riemann::PressureBlendFlux kind, real weight,
        const Riemann::AcousticState &left, const Riemann::AcousticState &right,
        const Vector3 &normal, const Vector3 &grid, real gamma) noexcept
    {
        if (weight == 0)
            return;
        FlowState shockFlux;
        switch (kind)
        {
        case Riemann::PressureBlendFlux::HLL:
        {
            const auto uL = Riemann::Math::Dot(Riemann::Math::Relative(Riemann::Math::Velocity(left), grid), normal);
            const auto uR = Riemann::Math::Dot(Riemann::Math::Relative(Riemann::Math::Velocity(right), grid), normal);
            shockFlux = Riemann::Math::TwoWaveFlux(left, right, Riemann::PhysicalFlux(left.flow, normal, grid),
                                                   Riemann::PhysicalFlux(right.flow, normal, grid),
                                                   Riemann::Math::HLLBounds(uL, uR, left.soundSpeed, right.soundSpeed));
            break;
        }
        case Riemann::PressureBlendFlux::HLLE:
            shockFlux = Riemann::Math::TwoWaveFlux(left, right,
                                                   Riemann::PhysicalFlux(left.flow, normal, grid),
                                                   Riemann::PhysicalFlux(right.flow, normal, grid),
                                                   PerfectGasHLLEBounds(gamma, left, right, normal, grid));
            break;
        case Riemann::PressureBlendFlux::LLF:
            shockFlux = Riemann::Rusanov(left, right, normal, grid);
            break;
        default:
            return;
        }
        for (int j = 0; j < 5; ++j)
            flux[j] = BlendFluxValue(flux[j], shockFlux[j], weight);
    }

}
