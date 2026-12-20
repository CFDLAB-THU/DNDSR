#include "Cauchy/Config/CUDAKernelProfile.hpp"

namespace DNDS::Cauchy
{
    CUDAKernelDeviceProfile ClassifyCUDAKernelDevice(std::string_view name)
    {
        constexpr std::string_view separators = " \t-_()";
        bool afterRTX = false;
        for (auto start = name.find_first_not_of(separators); start != std::string_view::npos;
             start = name.find_first_not_of(separators))
        {
            name.remove_prefix(start);
            const auto product = name.substr(0, name.find_first_of(separators));
            if (product == "A100" || product == "A800" || product == "H100" || product == "H200" ||
                product == "H20" || product == "B200" || product == "B300")
                return CUDAKernelDeviceProfile::A100;
            // The x000 names belong to workstation lines, distinct from GeForce xx50–xx90 models.
            if (afterRTX && product.size() == 4 && product[0] >= '3' && product[0] <= '5' &&
                product[1] == '0' && product.substr(2) != "00" &&
                product.find_first_not_of("0123456789") == std::string_view::npos)
                return CUDAKernelDeviceProfile::A100;
            afterRTX = product == "RTX";
            name.remove_prefix(product.size());
        }
        return CUDAKernelDeviceProfile::Other;
    }
}
