#pragma once
#include "Cauchy/Core/TimeStageValues.hpp"
#include "DNDS/Core/NumericalStatus.hpp"
#include "Cauchy/Discretization/FiniteVolumeViews.hpp"
#include "Cauchy/State/RANSState.hpp"
#include "Cauchy/Physics/Positivity.hpp"
#include "CFV/Plans/FiniteVolumePlan.hpp"
namespace DNDS::Cauchy::CPU
{
    /// One SSPRK block update. Only RANS may use scalar exponential repair;
    /// flow and species preserve the raw conservative stage increment.
    /// state is explicitly in-out; flow is read-only and used only for RANS.
    /// The controller updates flow first, then passes that updated stage
    /// density to the RANS block under the same enclosing write reservation.
    template <class Cells>
    NumericalStatus UpdateExplicitBlock(EquationBlockArrayView<const real> base, EquationBlockArrayView<const real> rhs,
                                        EquationBlockArrayView<real> state, EquationBlockArrayView<const real> flow,
                                        Cells metric, RANSStateView ransState, bool rans,
                                        real dt, real historyWeight, real stageWeight) noexcept;
    template <class Cells>
    NumericalResult<ExplicitBlendStatistics> MeasureExplicitBlend(RHSScalarView initial, RHSScalarView state, RHSScalarView high,
                                                                  RHSScalarView low, Cells metrics, ThermalBounds bounds,
                                                                  real dt, real historyWeight, real stageWeight) noexcept;
    template <class Cells>
    void UpdateExplicitFlow(RHSScalarView initial, RHSScalarView rhs, RHSScalarView low, RHSOutputView stage,
                            Cells metrics, real dt, real historyWeight, real stageWeight, real alpha);
}
