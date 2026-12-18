#pragma once

#include "Cauchy/Config/RestartPolicy.hpp"
#include "DNDS/Config/ConfigParam.hpp"
#include <map>

namespace DNDS::Cauchy
{
    NLOHMANN_JSON_SERIALIZE_ENUM(RestartConfigPolicy,
                                 {{RestartConfigPolicy::Unknown, nullptr},
                                  {RestartConfigPolicy::FromConfig, "fromConfig"},
                                  {RestartConfigPolicy::FromCheckpoint, "fromCheckpoint"},
                                  {RestartConfigPolicy::CheckConsistency, "checkConsistency"}})

    struct RestartSettings
    {
        RestartConfigPolicy defaultPolicy = RestartConfigPolicy::FromConfig;
        std::map<std::string, RestartConfigPolicy> policies;
        static nlohmann::ordered_json PolicySchema()
        {
            return {{"type", "string"}, {"enum", {"fromConfig", "fromCheckpoint", "checkConsistency"}}};
        }
        DNDS_DECLARE_CONFIG(RestartSettings)
        {
            config.field_schema(&T::defaultPolicy, "defaultPolicy",
                                "Restart control selection before setup; defaults are resolved before comparison. Mesh identity, field meanings and exact internal-state compatibility remain mandatory.", PolicySchema);
            config.field_schema(&T::policies, "policies",
                                "Optional resolved JSON-pointer policies, inherited by descendants (longest matching prefix wins). Applies to time/output and domain settings except mesh/execution. Output prefix and control-server connection always come from the new config.",
                                []() -> nlohmann::ordered_json
                                { return {{"type", "object"}, {"additionalProperties", PolicySchema()}}; });
        }
    };
    /// Fill declared defaults and canonicalize historical aliases. Does not
    /// construct a mesh or silently accept malformed current user input.
    nlohmann::ordered_json NormalizeRestartConfiguration(nlohmann::ordered_json root);
    /// Resolve saved controls using historical meanings for absent legacy fields,
    /// before filling other defaults. New input retains today's defaults.
    nlohmann::ordered_json NormalizeCheckpointConfiguration(nlohmann::ordered_json root);
    /// Apply policies to controls only. Placement, mesh input, output prefix
    /// and endpoint connection remain supplied by the current configuration.
    nlohmann::ordered_json SelectRestartConfiguration(const nlohmann::ordered_json &current,
                                                      const nlohmann::ordered_json &saved);
}
