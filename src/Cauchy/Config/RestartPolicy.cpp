#include "Cauchy/Config/RestartPolicy.hpp"
#include "DNDS/Config/JsonPointer.hpp"

namespace DNDS::Cauchy
{
    std::optional<RestartConfigPolicy> ResolveRestartPolicy(
        const std::string &path, RestartConfigPolicy fallback,
        const std::map<std::string, RestartConfigPolicy> &rules, std::set<std::string> &used)
    {
        if (Config::JsonPointer::Under(path, "/output/prefix") || Config::JsonPointer::Under(path, "/output/control"))
            return std::nullopt;
        size_t longest = 0;
        for (const auto &[parent, choice] : rules)
            if (Config::JsonPointer::Under(path, parent))
            {
                used.insert(parent);
                if (parent.size() > longest)
                {
                    longest = parent.size();
                    fallback = choice;
                }
            }
        return fallback;
    }
}
