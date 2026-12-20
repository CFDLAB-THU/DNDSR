#pragma once

#include "CFV/Math/ReconstructionFunctional.hpp"

namespace DNDS::CFV::Detail
{
    /// Shared recipe only. Continuous radius/h remains worker-local geometry,
    /// never a bank key, stored metric, matrix or cell template identifier.
    struct CartesianRadialReconstructionParameters
    {
        ReconstructionFunctionalSettings functional;
        real bcWeight = 1, relativeCutoff = 0, absoluteCutoff = 0;
        bool raw = false, rawBFP32 = false, inverseFP32 = false, inverseTriangle = false;
    };
    static_assert(std::is_trivially_copyable_v<CartesianRadialReconstructionParameters>);
}
