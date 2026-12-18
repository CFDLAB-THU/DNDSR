#pragma once

#include <map>
#include <optional>
#include <set>
#include <string>

namespace DNDS::Cauchy
{
    enum class RestartConfigPolicy
    {
        Unknown,
        FromConfig,
        FromCheckpoint,
        CheckConsistency
    };

    /// Return no policy for a protected subtree. All matching rules count as
    /// used, including ancestors superseded by a more specific rule.
    std::optional<RestartConfigPolicy> ResolveRestartPolicy(
        const std::string &path, RestartConfigPolicy fallback,
        const std::map<std::string, RestartConfigPolicy> &rules, std::set<std::string> &used);
}
