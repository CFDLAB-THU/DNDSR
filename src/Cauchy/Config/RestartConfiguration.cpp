#include "Cauchy/Config/SimulationConfig.hpp"
#include "DNDS/Serializer/HDF5Compression.hpp"
#include <functional>
#include <set>

namespace DNDS::Cauchy
{
    namespace
    {
        void Defaults(Json &value, const Json &defaults)
        {
            if (!value.is_object() || !defaults.is_object())
                return;
            for (const auto &[key, child] : defaults.items())
                if (!value.contains(key))
                    value[key] = child;
                else
                    Defaults(value[key], child);
        }
        bool Under(const std::string &path, const std::string &parent)
        {
            return path == parent || path.compare(0, parent.size() + 1, parent + "/") == 0;
        }
        std::string Escape(const std::string &key)
        {
            std::string out;
            for (const auto c : key)
                out += c == '~' ? "~0" : c == '/' ? "~1"
                                                  : std::string(1, c);
            return out;
        }
    }
    Json NormalizeRestartConfiguration(Json root)
    {
        if (!root.is_object() || !root.contains("domains"))
            return root;
        const auto restoreChunk = [](Json &settings, const std::string &stem)
        {
            if (!settings.contains(stem + "ChunkSize") &&
                (settings.value(stem + "DeflateLevel", 0) > 0 || settings.value(stem + "BitshuffleLZ4", false) ||
                 settings.value(stem + "Compression", "none") != "none"))
                settings[stem + "ChunkSize"] = Serializer::HDF5Compression::defaultChunkSize;
        };
        if (root.contains("output"))
        {
            restoreChunk(root["output"], "hdf");
            restoreChunk(root["output"], "checkpointHdf");
        }
        Defaults(root, Json{{"time", TimeSettings{}}, {"output", OutputSettings{}}, {"restart", RestartSettings{}}});
        for (auto &domain : root["domains"])
        {
            auto &s = domain.at("settings");
            if (s.contains("mesh"))
                restoreChunk(s["mesh"], "hdf");
            if (s.contains("numerics") && s["numerics"].contains("riemann"))
                RiemannSettings::NormalizePressureAliases(s["numerics"]["riemann"]);
            Defaults(s, Json(DomainSettings{}));
            for (auto &bc : s["boundaries"])
                Defaults(bc, Json(BoundarySettings{}));
            // Historical numbered selectors and current named enums agree.
            s["equation"]["rans"]["desMode"] = s["equation"]["rans"]["desMode"].get<Physics::RANS::SAHybridMode>();
            s["numerics"]["riemann"]["dissipationMode"] = s["numerics"]["riemann"]["dissipationMode"].get<Riemann::DissipationMode>();
        }
        return root;
    }
    Json NormalizeCheckpointConfiguration(Json root)
    {
        if (root.is_object() && root.contains("domains") && root["domains"].is_array())
            for (auto &domain : root["domains"])
            {
                auto &settings = domain.at("settings");
                // These two defaults changed after the earliest archives. Do
                // this before generic defaults erase the missing-field evidence.
                // Explicit saved values always win, even when PP is inactive.
                if (!settings.contains("numerics"))
                    settings["numerics"] = Json::object();
                auto &numerics = settings["numerics"];
                Defaults(numerics, Json{{"positivityReconstruction", "Segment"}, {"riemann", {{"useStencil", false}}}});
            }
        return NormalizeRestartConfiguration(std::move(root));
    }
    Json SelectRestartConfiguration(const Json &current, const Json &saved)
    {
        auto result = NormalizeRestartConfiguration(current);
        const auto old = NormalizeCheckpointConfiguration(saved);
        DNDS_check_throw_info(result.contains("domains") && old.contains("domains") && result["domains"].size() == old["domains"].size(),
                              "restart domain count differs");
        const auto selection = result.at("restart").get<RestartSettings>();
        DNDS_check_throw_info(selection.defaultPolicy != RestartConfigPolicy::Unknown, "unknown restart default policy");
        for (const auto &[path, policy] : selection.policies)
            DNDS_check_throw_info(!path.empty() && path[0] == '/' && policy != RestartConfigPolicy::Unknown,
                                  "invalid restart policy pointer or value: " + path);
        std::set<std::string> used;
        std::function<void(Json &, const Json &, const std::string &)> apply;
        apply = [&](Json &now, const Json &previous, const std::string &path)
        {
            if (Under(path, "/output/prefix") || Under(path, "/output/control"))
                return;
            auto policy = selection.defaultPolicy;
            size_t longest = 0;
            for (const auto &[parent, choice] : selection.policies)
                if (Under(path, parent))
                {
                    used.insert(parent);
                    if (parent.size() > longest)
                    {
                        longest = parent.size();
                        policy = choice;
                    }
                }
            if (now.is_object() && previous.is_object())
            {
                std::set<std::string> keys;
                for (const auto &[key, value] : now.items())
                    keys.insert(key);
                for (const auto &[key, value] : previous.items())
                    keys.insert(key);
                for (const auto &key : keys)
                {
                    // Dynamic maps (e.g. boundary IDs) may have different keys.
                    // A missing entry is distinct from an explicitly null value.
                    const Json absent(Json::value_t::discarded);
                    Json child = now.contains(key) ? now.at(key) : absent;
                    apply(child, previous.contains(key) ? previous.at(key) : absent, path + "/" + Escape(key));
                    if (child.is_discarded())
                        now.erase(key);
                    else
                        now[key] = std::move(child);
                }
            }
            else if (policy == RestartConfigPolicy::FromCheckpoint)
                now = previous;
            else if (policy == RestartConfigPolicy::CheckConsistency)
                DNDS_check_throw_info(nlohmann::json(now) == nlohmann::json(previous), "restart config mismatch at " + path);
        };
        for (const auto *section : {"time", "output"})
            apply(result[section], old.at(section), std::string("/") + section);
        for (size_t d = 0; d < result["domains"].size(); ++d)
        {
            auto &domain = result["domains"][d];
            const auto &before = old["domains"][d];
            DNDS_check_throw_info(domain.at("name") == before.at("name"), "restart domain names/order differ");
            auto &settings = domain["settings"];
            for (auto &[key, value] : settings.items())
                if (key != "mesh" && key != "execution")
                    apply(value, before.at("settings").at(key), "/domains/" + std::to_string(d) + "/settings/" + Escape(key));
        }
        for (const auto &[path, policy] : selection.policies)
            DNDS_check_throw_info(used.count(path), "restart policy does not select a configurable field: " + path);
        return result;
    }
    SimulationConfig SimulationConfig::WithCheckpointConfiguration(const Json &saved, int simulationSize) const
    {
        const auto selected = SelectRestartConfiguration(Root(), saved);
        if (nlohmann::json(selected) == nlohmann::json(Root()))
            return *this;
        Json input{{"time", selected.at("time")}, {"output", selected.at("output")}, {"restart", selected.at("restart")}, {"domains", Json::array()}};
        for (const auto *section : {"interfaces", "treeOverset", "linearCoupling"})
            if (selected.contains(section))
                input[section] = selected.at(section);
        for (const auto &domain : selected.at("domains"))
            input["domains"].push_back({{"name", domain.at("name")}, {"ranks", domain.at("ranks")}, {"overrides", domain.at("settings")}});
        auto selectedConfig = Resolve(input, simulationSize);
        for (const auto &domain : Domains())
            if (const auto &trajectory = domain.settings.motion.trajectory; trajectory && domain.settings.motion.exprtk.exprs.empty())
                selectedConfig = selectedConfig.WithTrajectory(domain.placement.name, trajectory);
        if (const auto &trajectory = Domains().front().settings.immersedWall.motion.trajectory;
            trajectory && Domains().front().settings.immersedWall.motion.exprtk.exprs.empty())
            selectedConfig = selectedConfig.WithImmersedTrajectory(trajectory);
        for (const auto &entry : Domains().front().settings.immersedWall.bodies)
            if (entry.motion.trajectory && entry.motion.exprtk.exprs.empty())
                selectedConfig = selectedConfig.WithImmersedTrajectory(entry.body, entry.motion.trajectory);
        return selectedConfig;
    }
}
