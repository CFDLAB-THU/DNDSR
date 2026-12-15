#include "DNDS/Core/FormatSpec.hpp"
#include <fmt/format.h>

namespace DNDS::Format
{
    std::string FloatSpec::ToFormatString(bool includeAlignSign) const
    {
        if (!includeAlignSign)
        {
            if (width < 0)
                return fmt::format(FMT_STRING("{{:.{}{}}}"), precision, type);
            return fmt::format(FMT_STRING("{{:{}.{}{}}}"), width, precision, type);
        }
        if (width < 0)
            return fmt::format(FMT_STRING("{{:{0}{1}.{2}{3}}}"), align, sign, precision, type);
        return fmt::format(FMT_STRING("{{:{0}{1}{2}.{3}{4}}}"), align, sign, width, precision, type);
    }
}
