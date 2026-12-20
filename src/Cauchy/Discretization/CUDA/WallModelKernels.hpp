#pragma once

#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels.hpp"
#include "Cauchy/Boundary/WallModelExchange.hpp"
#include <cstdint>

namespace DNDS::Cauchy::CUDA
{
    using WMReadRows = Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>;
    using WMWriteRows = Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>;

    void EvaluateWallDonors(Runtime::ExecutionContext, WallModel::MixedControls, WallModel::Records<WallModel::DonorRow>,
                            WallModel::Records<WallModel::PointRow>, WallModel::Records<RHSKernelParameters>,
                            WMReadRows means, WMReadRows gradient, WMWriteRows output);
    void ApplyWallModel(Runtime::ExecutionContext, const RHSGeometryPublication &, WallModel::MixedControls,
                        WallModel::Records<RHSKernelParameters>, WallModel::WallRows, WMReadRows means,
                        WMReadRows gradient, WMReadRows received, RHSFaceOutputs, bool produceLow);
}
