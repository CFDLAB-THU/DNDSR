#pragma once
#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels.hpp"

namespace DNDS::Cauchy::CUDA
{
    using InactiveRows = Runtime::ArrayView<const LocalIndex, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    /// Active selections do not touch these rows. Clear them once even
    /// when the active selection is empty or split into two batches.
    void ClearHoleResiduals(Runtime::ExecutionContext, InactiveRows, RHSOutput high, RHSOutput low, bool produceLow);
}
