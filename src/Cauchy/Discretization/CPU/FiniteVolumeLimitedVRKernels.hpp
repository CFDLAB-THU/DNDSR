#pragma once
#include "Cauchy/Config/LocalRows.hpp"
#include "DNDS/Core/NumericalStatus.hpp"
#include "Cauchy/Discretization/LimitedVREvaluation.hpp"
#include "Cauchy/Discretization/FiniteVolumeViews.hpp"
#include "Cauchy/Physics/ReconstructionPositivity.hpp"
#include "CFV/Plans/LimitedVRPlan.hpp"
#include "CFV/Plans/FiniteVolumeCellView.hpp"
namespace DNDS::Cauchy::CPU
{
    /// Scalar preparation is independent of basis conversion. firstCell maps
    /// a ghost-only field view into the retained numerical activity domain.
    template <class Cells>
    void PrepareLVRScalars(Cells, RHSScalarView means, RHSOutputView scalars,
                           const PerfectGas &, index flowFirst, index firstCell);
    void PrepareLVRScalarsAndTarget(CFV::Detail::GradientCellGeometry, RHSScalarView means,
                                    RHSScalarView gradients, RHSOutputView scalars, RHSOutputView target,
                                    const PerfectGas &, int dimension, index modes, index flowFirst);
    NumericalStatus BuildLVRFaceSensors(FiniteVolumeStencilView stencil, RHSFieldView means,
                                        RHSFieldView gradients, RHSFieldView raw, int dimension, index flowFirst,
                                        const PerfectGas &, const ThermalBounds &, const CFV::LimitedVRKernelParameters &,
                                        RHSOutputView sensors, LocalRowSelection) noexcept;
    template <class Stencil>
    NumericalStatus BuildLVRFaceSensors(Stencil, RHSFieldView, RHSFieldView, RHSFieldView, int, index,
                                        const PerfectGas &, const ThermalBounds &, const CFV::LimitedVRKernelParameters &,
                                        RHSOutputView, LocalRowSelection) noexcept;
    /// Deterministic cell gather through canonical cell-face incidences.
    /// Repeated self-periodic incidences retain their semantic multiplicity.
    void GatherLVRBranches(FiniteVolumeStencilView stencil, RHSScalarView sensors, RHSOutputView branches,
                           Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::FixedRows<2>> base);
    template <class Stencil>
    void GatherLVRBranches(Stencil, RHSScalarView, RHSOutputView,
                           Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::FixedRows<2>>);
    void MergeLVRBase(Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::FixedRows<2>> base,
                      RHSOutputView seeds, int column);
    template <class Cells>
    void MergeLVRBase(Cells, Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::FixedRows<2>>,
                      RHSOutputView, int column);
    void PublishLVRPenalty(RHSScalarView branches,
                           Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows> history,
                           Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> penalty, CFV::LimitedVRTemporalUpdate update = {});
    template <class Cells>
    void PublishLVRPenalty(Cells, RHSScalarView,
                           Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>,
                           Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>, CFV::LimitedVRTemporalUpdate = {});
}
