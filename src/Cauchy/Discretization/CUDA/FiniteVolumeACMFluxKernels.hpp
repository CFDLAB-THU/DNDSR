#pragma once
#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels_Shapes.hpp"

namespace DNDS::Cauchy::CUDA::Detail
{
    /// Integrate the constant-density ALE flux over each face, in its anchor frame.
    /// Externally owned geometry, input and result views live through completion.
    template <int Components>
    void LaunchACMFaces(const RHSFaceLaunch &launch);

    /// Qualified 3D SST P2 CTA route at 128 threads. The separate translation
    /// unit allows a higher register limit without invalidating larger CTAs
    /// in the ordinary catalog. Uses the same numerical implementation.
    void LaunchACMSSTP2RegisterRich(const RHSFaceLaunch &launch);
}
