#pragma once

#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels.hpp"

namespace DNDS::Cauchy::CUDA::Detail
{
    void GatherCartesianFluxCells(Runtime::ExecutionContext, const RHSGeometryPublication &,
                                  RHSInput, RHSInput, Runtime::ArrayView<const NumericalStatus, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>,
                                  RHSOutput, RHSOutput, RHSStatus, RHSIndices, bool);
}
