#pragma once

#include "DNDS/Support/PCH/EigenPCH.hpp"
#include <iomanip>
#include <sstream>
#include <string>

namespace DNDS
{
    /// Render a live dense expression synchronously. Its operands must remain
    /// valid through insertion. Only the resulting string leaves this call.
    template <class Dir>
    std::string to_string(const Eigen::DenseBase<Dir> &v,
                          int precision = 5,
                          bool scientific = false)
    {
        std::stringstream ss;
        if (precision > 0)
            ss << std::setprecision(precision);
        if (scientific)
            ss << std::scientific;
#ifdef __SAFE_CXX__
        __unsafe
#endif
        {
            ss << v;
        }
        return ss.str();
    }
}
