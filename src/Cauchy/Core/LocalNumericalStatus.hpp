#pragma once

#include "DNDS/Core/Errors.hpp"
#include "DNDS/Core/NumericalStatus.hpp"
#include <fmt/format.h>
#include <string_view>

namespace DNDS::Cauchy
{
    /// Consume a completed producer's status on the host. Local operators
    /// preserve the failing row and point. Only the controller may invoke
    /// the simulation's distributed failure policy.
    inline void CheckLocalNumericalStatus(NumericalStatus status, std::string_view operation)
    {
        DNDS_check_throw_info(status, fmt::format("Cauchy {} failed, code={} detail={} row={} point={}",
                                                  operation, int(status.code), status.detail, status.row, status.point));
    }
}
