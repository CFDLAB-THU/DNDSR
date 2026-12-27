#include "Cauchy/IO/SteeringRules.hpp"

namespace DNDS::Cauchy::Steering
{
    std::vector<FieldRule> BuildRules(std::int64_t domainCount)
    {
        std::vector<FieldRule> rules{
            // Output-only controls (non-intrusive to numerics/solution path)
            {"/output/consoleInterval", LiveConfigCategory::Output, "integer", true, false, 0, false, 0, "step",
             "Accepted-step console output interval (0 disables)"},
            {"/output/historyInterval", LiveConfigCategory::Output, "integer", true, false, 1, false, 0, "step",
             "Accepted-step CSV history interval (>= 1)"},
            {"/output/checkpointInterval", LiveConfigCategory::Output, "integer", true, false, 0, false, 0, "step",
             "Accepted-step periodic checkpoint interval (0 disables)"},
            {"/output/visualizationInterval", LiveConfigCategory::Output, "integer", true, false, -1, false, 0, "step",
             "Accepted-step periodic visualization interval (-1 inherits checkpointInterval, 0 disables)"},
            {"/output/checkpointTimeInterval", LiveConfigCategory::Output, "number", true, false, 0, false, 0, "step",
             "Physical-time checkpoint cadence (0 disables)"},
            {"/output/visualizationTimeInterval", LiveConfigCategory::Output, "number", true, false, -1, false, 0, "step",
             "Physical-time visualization cadence (-1 inherits checkpointTimeInterval, 0 disables)"},
            {"/output/implicit/consoleInterval", LiveConfigCategory::Output, "integer", true, false, 0, false, 0, "iteration",
             "Nonlinear iteration console cadence (0 suppresses ordinary lines)"},
            {"/output/implicit/historyInterval", LiveConfigCategory::Output, "integer", true, false, 1, false, 0, "iteration",
             "Nonlinear iteration CSV & per-boundary flux cadence (>= 1)"},
            {"/output/implicit/checkpointInterval", LiveConfigCategory::Output, "integer", true, false, 0, false, 0, "iteration",
             "Restartable nonlinear-iteration checkpoint cadence (0 disables; single-domain implicit only)"},
            {"/output/implicit/visualizationInterval", LiveConfigCategory::Output, "integer", true, false, -1, false, 0, "iteration",
             "Nonlinear-iteration visualization cadence (-1 inherits checkpointInterval, 0 disables)"},

            // Simulation steering controls (affects numerical trajectory/stopping)
            {"/time/steps", LiveConfigCategory::Steering, "integer", true, false, 0, false, 0, "step",
             "Accepted steps in this launch, including steps already completed since startup (used when tEnd is zero)"},
            {"/time/tEnd", LiveConfigCategory::Steering, "number", true, false, 0, false, 0, "step",
             "Physical-time target (0 uses step target)"},
            {"/time/wallSeconds", LiveConfigCategory::Steering, "number", true, false, 0, false, 0, "step",
             "Graceful wall-clock budget in seconds (0 disables)"},
            {"/time/cfl", LiveConfigCategory::Steering, "number", true, false, 0, false, 0, "step",
             "Physical CFL number (0 uses fixed dt)"},
            {"/time/dt", LiveConfigCategory::Steering, "number", true, true, 0, false, 0, "step",
             "Physical timestep / maximum dt cap (> 0)"},
            {"/time/steadyTolerance", LiveConfigCategory::Steering, "number", true, false, 0, false, 0, "step",
             "Relative steady residual convergence target (0 disables)"}};

        for (std::int64_t d = 0; d < domainCount; ++d)
        {
            const std::string base = "/domains/" + std::to_string(d) + "/settings/implicit/";
            rules.push_back({base + "iterations", LiveConfigCategory::Steering, "integer", true, false, 1, false, 0, "iteration",
                             "Maximum nonlinear corrections per physical stage (>= 1)"});
            rules.push_back({base + "minIterations", LiveConfigCategory::Steering, "integer", true, false, 0, false, 0, "iteration",
                             "Minimum nonlinear corrections before accepting a stage (>= 0)"});
            rules.push_back({base + "pseudoCFL", LiveConfigCategory::Steering, "number", true, true, 0, false, 0, "iteration",
                             "Current/initial pseudo-time CFL (> 0)"});
            rules.push_back({base + "maxPseudoCFL", LiveConfigCategory::Steering, "number", true, true, 0, false, 0, "iteration",
                             "Maximum pseudo-time CFL cap (> 0)"});
            rules.push_back({base + "pseudoGrowth", LiveConfigCategory::Steering, "number", true, false, 1, false, 0, "iteration",
                             "Pseudo-time CFL multiplicative growth factor (>= 1)"});
            rules.push_back({base + "pseudoGrowthStart", LiveConfigCategory::Steering, "integer", true, false, 0, false, 0, "iteration",
                             "Nonlinear iteration index at which pseudo-CFL growth starts (>= 0)"});
            rules.push_back({base + "relaxation", LiveConfigCategory::Steering, "number", true, true, 0, true, 1, "iteration",
                             "Flow correction relaxation factor in (0, 1]"});
            rules.push_back({base + "ransRelaxation", LiveConfigCategory::Steering, "number", true, true, 0, true, 1, "iteration",
                             "RANS correction relaxation factor in (0, 1]"});
            rules.push_back({base + "relativeTolerance", LiveConfigCategory::Steering, "number", true, false, 0, false, 0, "iteration",
                             "Relative nonlinear residual convergence tolerance (>= 0)"});
            rules.push_back({base + "absoluteTolerance", LiveConfigCategory::Steering, "number", true, false, 0, false, 0, "iteration",
                             "Absolute nonlinear residual convergence tolerance (>= 0)"});
            rules.push_back({base + "linear/iterations", LiveConfigCategory::Steering, "integer", true, false, 1, false, 0, "iteration",
                             "Maximum linear iterations per nonlinear correction (>= 1)"});
            rules.push_back({base + "linear/relativeTolerance", LiveConfigCategory::Steering, "number", true, false, 0, false, 0, "iteration",
                             "Linear solver relative residual tolerance (>= 0)"});
            rules.push_back({base + "linear/absoluteTolerance", LiveConfigCategory::Steering, "number", true, false, 0, false, 0, "iteration",
                             "Linear solver absolute residual tolerance (>= 0)"});
        }
        return rules;
    }

    static std::string ResolvePointerAlias(const std::string &pointer, std::int64_t domainCount)
    {
        if (pointer == "/time/maxWallSeconds")
            return "/time/wallSeconds";
        if (pointer == "/time/maxDt")
            return "/time/dt";
        if (domainCount == 1 && pointer.rfind("/implicit/", 0) == 0)
            return "/domains/0/settings" + pointer;
        return pointer;
    }

    RuleIndex IndexRules(const std::vector<FieldRule> &rules)
    {
        RuleIndex lookup;
        for (std::size_t i = 0; i < rules.size(); ++i)
            lookup.emplace(rules[i].pointer, i);
        return lookup;
    }

    std::optional<std::size_t> FindRule(const RuleIndex &rules, const std::string &pointer, std::int64_t domainCount)
    {
        const auto canonical = ResolvePointerAlias(pointer, domainCount);
        if (rules.count(canonical) == 0)
            return std::nullopt;
        return rules.at(canonical);
    }
}
