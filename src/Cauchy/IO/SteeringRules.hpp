#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace DNDS::Cauchy
{
    enum class LiveConfigCategory : int
    {
        Output = 0,
        Steering = 1
    };

    namespace Steering
    {
        struct FieldRule
        {
            std::string pointer;
            LiveConfigCategory category = LiveConfigCategory::Output;
            std::string type; // "integer" or "number"
            bool hasMin = false;
            bool exclusiveMin = false;
            double minValue = 0;
            bool hasMax = false;
            double maxValue = 0;
            std::string defaultApplyAt;
            std::string description;
        };

        /// Preserve declaration order for the control schema.
        std::vector<FieldRule> BuildRules(std::int64_t domainCount);

        /// Positions in the same ordered rule list, with no pointers into its storage.
        using RuleIndex = std::map<std::string, std::size_t>;
        RuleIndex IndexRules(const std::vector<FieldRule> &rules);
        std::optional<std::size_t> FindRule(const RuleIndex &rules, const std::string &pointer, std::int64_t domainCount);
    }
}
