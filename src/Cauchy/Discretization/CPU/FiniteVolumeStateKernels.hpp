#pragma once
#include "DNDS/Core/NumericalStatus.hpp"
#include "Cauchy/State/EquationDofs.hpp"
#include "Cauchy/Physics/ThermalAdmissibility.hpp"
#include "Cauchy/Input/FlowProfile.hpp"
#include "Cauchy/Motion/RigidMotion.hpp"
#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "CFV/Plans/CellQuadratureRead.hpp"
#include "CFV/Plans/FiniteVolumeCellView.hpp"
#include "Geom/Access/MeshView.hpp"
namespace DNDS::Cauchy::CPU
{
    struct FlowErrorStatistics
    {
        std::array<FlowState, 3> errors{};
        real volume = 0;
    };
    NumericalStatus InitializeFlowProfile(Geom::UnstructuredMeshView mesh, EquationBlockArrayView<real> flow,
                                          const FlowProfileSettings &profile, const FlowState &primitive, const PerfectGas &gas, const RigidFrame &frame) noexcept;
    /// Seed all owned rows with the supplied constant state; only active rows
    /// evaluate the spatial profile. Quadrature is borrowed from a retained FV read.
    template <class Quadrature>
    NumericalStatus InitializeFlowProfile(Quadrature, EquationBlockArrayView<real> flow,
                                          const FlowProfileSettings &, const FlowState &, const PerfectGas &, const RigidFrame &) noexcept;
    /// Optional worker slots are caller-owned point-sized reduction scratch.
    /// Each slot accumulates a contiguous row range; merge follows slot order.
    /// An empty span preserves the serial oracle without scratch allocation.
    NumericalResult<FlowErrorStatistics> MeasureFlowError(Geom::UnstructuredMeshView mesh, CFV::FiniteVolumeHostView metric,
                                                          EquationBlockArrayView<const real> flow, const FlowProfileSettings &profile,
                                                          const FlowState &primitive, const PerfectGas &gas, real time, const RigidFrame &frame,
                                                          SpanView<NumericalResult<FlowErrorStatistics>> workers = {}) noexcept;
    bool AdmissibleMeans(Algebra::DofComponentView<const real> values, AdmissibilityView bounds);
    NumericalResult<real> MinimumStableStep(Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows> sums,
                                            CFV::FiniteVolumeHostView metric, real cfl) noexcept;
    template <class Cells>
    NumericalResult<real> MinimumStableStep(Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>, Cells, real cfl) noexcept;
    template <class Quadrature, class Cells>
    NumericalResult<FlowErrorStatistics> MeasureFlowError(Quadrature, Cells, EquationBlockArrayView<const real>,
                                                          const FlowProfileSettings &, const FlowState &, const PerfectGas &, real, const RigidFrame &,
                                                          SpanView<NumericalResult<FlowErrorStatistics>> workers = {}) noexcept;
}
