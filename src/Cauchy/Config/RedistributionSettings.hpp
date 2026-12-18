#pragma once
#include "CFV/Transition/DerivedDataPolicy.hpp"

namespace DNDS::Cauchy
{
    using RedistributionSetup = CFV::DerivedDataPolicy;
    inline nlohmann::ordered_json RedistributionSetupSchema()
    {
        return {{"type", "string"}, {"enum", {"rebuild", "rebuildOperators", "migrate"}}};
    }
}
