#pragma once

namespace DNDS::Cauchy
{
    /// First-cell equilibrium law on a smooth no-slip wall zone.
    enum class WallFunctionKind
    {
        Resolved,
        NicholsNelson,
        AllmarasKnopp
    };
    /// Physical boundary family, resolved from configuration before execution.
    enum class BoundaryKind
    {
        Interior,
        Extrapolate,
        Farfield,
        TotalConditionInlet,
        SlipWall,
        NoSlipWall,
        Analytic,
        DoubleMachBottom,
        Interface,
        VelocityInlet,
        PressureOutlet
    };
}
