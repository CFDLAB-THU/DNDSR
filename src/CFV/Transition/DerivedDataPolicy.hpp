#pragma once
#include <nlohmann/json.hpp>

namespace DNDS::CFV
{
    enum class DerivedDataPolicy
    {
        Unknown,
        Rebuild,
        RebuildOperators,
        Migrate
    };
    NLOHMANN_JSON_SERIALIZE_ENUM(DerivedDataPolicy,
                                 {{DerivedDataPolicy::Unknown, nullptr}, {DerivedDataPolicy::Rebuild, "rebuild"}, {DerivedDataPolicy::RebuildOperators, "rebuildOperators"}, {DerivedDataPolicy::Migrate, "migrate"}})
}
