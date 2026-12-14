#pragma once

#include <string_view>

namespace DNDS::Cauchy
{
    enum class CUDAKernelDeviceProfile
    {
        Other,
        A100
    };
    /// Select a shared launch preset by product name. Device arithmetic has separate capability checks.
    CUDAKernelDeviceProfile ClassifyCUDAKernelDevice(std::string_view name);
}
