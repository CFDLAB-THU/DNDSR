#include "Cauchy/Config/ImplicitSchedule.hpp"
#include "Cauchy/IO/RunControl.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

namespace DNDS::Cauchy
{
    namespace
    {
        void FlattenPatch(const Json &node, const std::string &prefix, std::vector<std::pair<std::string, Json>> &out)
        {
            if (node.is_object())
            {
                for (const auto &[key, value] : node.items())
                {
                    if (!key.empty() && key[0] == '/' && prefix.empty())
                        out.emplace_back(key, value);
                    else
                        FlattenPatch(value, prefix + "/" + key, out);
                }
            }
            else if (!prefix.empty())
                out.emplace_back(prefix, node);
        }

        bool IsValidIntegerJson(const Json &value, int64_t &out)
        {
            if (value.is_number_integer())
            {
                out = value.get<int64_t>();
                return true;
            }
            if (value.is_number_unsigned())
            {
                const auto u = value.get<uint64_t>();
                if (u > uint64_t(std::numeric_limits<int64_t>::max()))
                    return false;
                out = int64_t(u);
                return true;
            }
            return false;
        }
    }

    const char *ToString(ControlBoundary boundary) noexcept
    {
        switch (boundary)
        {
        case ControlBoundary::Auto:
            return "auto";
        case ControlBoundary::Step:
            return "step";
        case ControlBoundary::Iteration:
            return "iteration";
        }
        return "auto";
    }

    const char *ToString(LiveConfigCategory category) noexcept
    {
        switch (category)
        {
        case LiveConfigCategory::Output:
            return "output";
        case LiveConfigCategory::Steering:
            return "steering";
        }
        return "output";
    }

    std::optional<ControlBoundary> ParseControlBoundary(std::string_view text) noexcept
    {
        if (text == "auto")
            return ControlBoundary::Auto;
        if (text == "step")
            return ControlBoundary::Step;
        if (text == "iteration")
            return ControlBoundary::Iteration;
        return std::nullopt;
    }

    Json ControlUpdateRecord::ToJson() const
    {
        Json out{
            {"revision", revision},
            {"kind", kind},
            {"category", category},
            {"applyAt", applyAt},
            {"state", state},
            {"message", message}};
        if (!patch.is_null() && !patch.empty())
            out["patch"] = patch;
        if (state == "applied" || state == "rejected")
        {
            out["appliedStep"] = appliedStep;
            out["appliedStage"] = appliedStage;
            out["appliedIteration"] = appliedIteration;
        }
        return out;
    }

    RunControl::RunControl(const SimulationConfig &configuration, int rank)
        : _configuration(configuration.Root()),
          _rank(rank),
          _domainCount(index(configuration.Domains().size())),
          _supportsIterationBoundary(configuration.Domains().front().settings.immersedWall.SupportsIterationBoundary(configuration.Time().steady))
    {
        _status = {
            {"state", "initializing"},
            {"rank", _rank},
            {"domains", _domainCount},
            {"step", uint64_t(0)},
            {"stage", -1},
            {"iteration", -1},
            {"time", 0.0},
            {"wallSeconds", 0.0},
            {"steady", configuration.Time().steady},
            {"stopRequested", false},
            {"appliedConfigRevision", uint64_t(0)}};
    }

    Json RunControl::MutableConfigSchema(index domainCount)
    {
        const auto rules = Steering::BuildRules(domainCount);
        Json outputFields = Json::array();
        Json steeringFields = Json::array();
        for (const auto &rule : rules)
        {
            Json item{
                {"pointer", rule.pointer},
                {"category", ToString(rule.category)},
                {"type", rule.type},
                {"defaultApplyAt", rule.defaultApplyAt},
                {"description", rule.description}};
            if (rule.hasMin)
            {
                if (rule.exclusiveMin)
                    item["exclusiveMinimum"] = rule.minValue;
                else
                    item["minimum"] = rule.minValue;
            }
            if (rule.hasMax)
                item["maximum"] = rule.maxValue;
            if (rule.category == LiveConfigCategory::Output)
                outputFields.push_back(std::move(item));
            else
                steeringFields.push_back(std::move(item));
        }
        return {
            {"categories", {{"output", outputFields}, {"steering", steeringFields}}},
            {"snapshotOutputs", {"checkpoint", "visualization", "memory"}},
            {"boundaries", Json::array({"iteration", "step"})}};
    }

    std::pair<bool, std::string> RunControl::ValidatePatch(const Json &currentConfig,
                                                           const Json &patch,
                                                           LiveConfigCategory &outCategory,
                                                           Json &outNormalizedPatch)
    {
        if (!patch.is_object() || patch.empty())
            return {false, "live config patch must be a non-empty JSON object"};
        if (!currentConfig.contains("domains") || !currentConfig["domains"].is_array())
            return {false, "current configuration lacks domains array"};
        const index domainCount = index(currentConfig["domains"].size());
        const auto rules = Steering::BuildRules(domainCount);
        const auto ruleMap = Steering::IndexRules(rules);

        std::vector<std::pair<std::string, Json>> flattened;
        FlattenPatch(patch, "", flattened);
        if (flattened.empty())
            return {false, "live config patch contains no leaf parameters"};

        outCategory = LiveConfigCategory::Output;
        outNormalizedPatch = Json::object();

        for (const auto &[rawPointer, rawValue] : flattened)
        {
            const auto position = Steering::FindRule(ruleMap, rawPointer, domainCount);
            if (!position)
                return {false, "parameter is not live-mutable: " + rawPointer};
            const auto &rule = rules.at(*position);
            const auto &pointer = rule.pointer;
            if (rule.category == LiveConfigCategory::Steering)
                outCategory = LiveConfigCategory::Steering;

            if (rule.type == "integer")
            {
                int64_t v = 0;
                if (!IsValidIntegerJson(rawValue, v))
                    return {false, "parameter requires an integer value: " + pointer};
                if (rule.hasMin && (rule.exclusiveMin ? !(double(v) > rule.minValue) : double(v) < rule.minValue))
                    return {false, "parameter below minimum: " + pointer};
                if (rule.hasMax && double(v) > rule.maxValue)
                    return {false, "parameter above maximum: " + pointer};
                outNormalizedPatch[pointer] = v;
            }
            else
            {
                if (!rawValue.is_number())
                    return {false, "parameter requires a numeric value: " + pointer};
                const double v = rawValue.get<double>();
                if (!std::isfinite(v))
                    return {false, "parameter must be finite: " + pointer};
                if (rule.hasMin && (rule.exclusiveMin ? !(v > rule.minValue) : v < rule.minValue))
                    return {false, "parameter below minimum: " + pointer};
                if (rule.hasMax && v > rule.maxValue)
                    return {false, "parameter above maximum: " + pointer};
                outNormalizedPatch[pointer] = v;
            }
        }

        const Json candidate = ApplyNormalizedPatchToJson(currentConfig, outNormalizedPatch);
        const auto &timeJson = candidate.at("time");
        const bool steady = timeJson.value("steady", false);
        const std::string method = timeJson.value("method", std::string{"bdf1"});
        if (steady)
        {
            if (outNormalizedPatch.contains("/time/tEnd") && timeJson.at("tEnd").get<double>() > 0)
                return {false, "time.tEnd cannot be positive in steady mode"};
            if (outNormalizedPatch.contains("/time/cfl") && timeJson.at("cfl").get<double>() > 0)
                return {false, "time.cfl cannot be positive in steady mode"};
        }

        const auto &outputJson = candidate.at("output");
        const auto &impOut = outputJson.at("implicit");
        const int64_t impCkpt = impOut.at("checkpointInterval").get<int64_t>();
        const int64_t impVisRaw = impOut.at("visualizationInterval").get<int64_t>();
        const int64_t impVis = impVisRaw < 0 ? impCkpt : impVisRaw;
        if (impCkpt > 0 && domainCount > 1)
            return {false, "output.implicit.checkpointInterval requires a single domain"};
        if ((impCkpt > 0 || impVis > 0) && !steady && method == "ssprk3")
            return {false, "internal-iteration output requires an implicit time method"};

        for (index d = 0; d < domainCount; ++d)
        {
            const auto &settings = candidate["domains"][size_t(d)]["settings"];
            if ((impCkpt > 0 || impVis > 0) && !settings.at("immersedWall").get<ImmersedWallSettings>().SupportsIterationBoundary(steady))
                return {false, "immersed iteration output requires stationary walls in a steady solve"};
            const auto &imp = settings["implicit"];
            const int64_t iters = imp.at("iterations").get<int64_t>();
            const int64_t minIters = imp.at("minIterations").get<int64_t>();
            if (minIters > iters)
                return {false, "implicit.minIterations cannot exceed implicit.iterations on domain " + std::to_string(d)};
            if (method == "ditr")
            {
                // A patch to one control must not invalidate or silently
                // override another control supplied by the time method.
                const auto &ditr = timeJson.at("ditr");
                const auto base = "/domains/" + std::to_string(d) + "/settings/implicit/";
                for (const auto *key : {"iterations", "minIterations", "relativeTolerance", "absoluteTolerance"})
                    if (!ditr.at(key).is_null() && outNormalizedPatch.contains(base + key))
                        return {false, std::string("time.ditr.") + key + " overrides " + base + key};
                const auto controls = ditr.get<DITRTimeSettings>();
                if (controls.minIterations.value_or(minIters) > controls.iterations.value_or(iters))
                    return {false, "DITR minimum exceeds the effective iteration limit on domain " + std::to_string(d)};
            }
            const double pCfl = imp.at("pseudoCFL").get<double>();
            const double maxPCfl = imp.at("maxPseudoCFL").get<double>();
            if (maxPCfl < pCfl)
                return {false, "implicit.maxPseudoCFL cannot be smaller than implicit.pseudoCFL on domain " + std::to_string(d)};
        }

        if (steady || method != "ssprk3")
        {
            try
            {
                const auto &entries = candidate.at("domains");
                const auto first = entries.at(0).at("settings").at("implicit").get<ImplicitSettings>();
                first.ValidateLiveControls();
                for (index d = 1; d < domainCount; ++d)
                {
                    const auto other = entries.at(d).at("settings").at("implicit").get<ImplicitSettings>();
                    other.ValidateLiveControls();
                    const auto mismatch = ImplicitScheduleMismatch(first, other);
                    if (!mismatch.empty())
                        return {false, "live changes require a common implicit schedule on every domain at /implicit" + mismatch};
                    if (candidate.value("linearCoupling", "perDomain") == "rankLocal" && other.iterations != first.iterations)
                        return {false, "rankLocal nonlinear iteration limits must change together on every domain"};
                }
            }
            catch (const std::exception &e)
            {
                return {false, e.what()};
            }
        }
        return {true, ""};
    }

    Json RunControl::ApplyNormalizedPatchToJson(const Json &currentConfig,
                                                const Json &normalizedPatch)
    {
        Json updated = currentConfig;
        for (const auto &[pointer, value] : normalizedPatch.items())
            updated[Json::json_pointer(pointer)] = value;
        return updated;
    }

    void RunControl::RecordUpdateLocked(ControlUpdateRecord record)
    {
        _updates.push_back(std::move(record));
        if (_updates.size() > UpdateHistoryCapacity)
            _updates.pop_front();
    }

    void RunControl::TransitionUpdateLocked(uint64_t revision, const std::string &kind,
                                            const std::string &state, const std::string &message,
                                            uint64_t step, index stage, index iteration)
    {
        for (auto it = _updates.rbegin(); it != _updates.rend(); ++it)
            if (it->revision == revision && it->kind == kind)
            {
                it->state = state;
                it->message = message;
                it->appliedStep = step;
                it->appliedStage = stage;
                it->appliedIteration = iteration;
                return;
            }
        ControlUpdateRecord rec;
        rec.revision = revision;
        rec.kind = kind;
        rec.state = state;
        rec.message = message;
        rec.appliedStep = step;
        rec.appliedStage = stage;
        rec.appliedIteration = iteration;
        RecordUpdateLocked(std::move(rec));
    }

    void RunControl::EnqueueStop(ControlBoundary boundary)
    {
        if (!_supportsIterationBoundary)
            boundary = ControlBoundary::Step;
        // Escalate boundary urgency if a stop is already queued:
        // Iteration > Auto > Step when a user asks for a faster stop.
        const int current = _stopBoundary.load(std::memory_order_relaxed);
        const bool escalate = !_stop.load(std::memory_order_relaxed) ||
                              boundary == ControlBoundary::Iteration ||
                              (boundary == ControlBoundary::Auto && current == int(ControlBoundary::Step));
        if (escalate)
            _stopBoundary.store(int(boundary), std::memory_order_relaxed);
        _stop.store(true, std::memory_order_release);

        std::lock_guard<std::mutex> lock(_mutex);
        _status["stopRequested"] = true;
        _status["stopBoundary"] = ToString(ControlBoundary(_stopBoundary.load(std::memory_order_relaxed)));
        ControlUpdateRecord rec;
        rec.revision = _nextRevision++;
        rec.kind = "stop";
        rec.category = ToString(LiveConfigCategory::Steering);
        rec.applyAt = ToString(boundary);
        rec.state = "pending";
        rec.message = "graceful stop requested";
        RecordUpdateLocked(std::move(rec));
    }

    bool RunControl::StopRequested(ControlBoundary boundary, bool steady) const noexcept
    {
        if (!_stop.load(std::memory_order_acquire))
            return false;
        const auto requested = ControlBoundary(_stopBoundary.load(std::memory_order_relaxed));
        if (boundary == ControlBoundary::Step)
            return true;
        if (boundary == ControlBoundary::Iteration)
            return requested == ControlBoundary::Iteration ||
                   (requested == ControlBoundary::Auto && steady);
        return true;
    }

    std::pair<bool, ControlUpdateRecord> RunControl::EnqueueConfigPatch(
        const Json &patch, ControlBoundary applyAt)
    {
        const bool deferred = applyAt == ControlBoundary::Iteration && !_supportsIterationBoundary;
        if (applyAt == ControlBoundary::Auto || deferred)
            applyAt = ControlBoundary::Step;

        std::lock_guard<std::mutex> lock(_mutex);
        // Validate against effective config including already-queued patches
        // so sequential updates compose cleanly.
        Json effective = _configuration;
        for (const auto &pending : _pendingConfigs)
            effective = ApplyNormalizedPatchToJson(effective, pending.patch);

        LiveConfigCategory category = LiveConfigCategory::Output;
        Json normalized = Json::object();
        const auto [ok, error] = ValidatePatch(effective, patch, category, normalized);

        ControlUpdateRecord record;
        record.revision = _nextRevision++;
        record.kind = "config";
        record.category = ToString(category);
        record.applyAt = ToString(applyAt);
        record.patch = normalized.empty() ? patch : normalized;
        if (!ok)
        {
            record.state = "rejected";
            record.message = error;
            RecordUpdateLocked(record);
            return {false, record};
        }
        record.state = "pending";
        record.message = deferred ? "this immersed solve applies live updates at accepted steps"
                                  : "queued for collective application at next " + record.applyAt + " boundary";
        _pendingConfigs.push_back({record.revision, applyAt, category, normalized});
        RecordUpdateLocked(record);
        return {true, record};
    }

    ControlUpdateRecord RunControl::EnqueueSnapshot(bool checkpoint, bool visualization,
                                                    ControlBoundary applyAt, bool memory)
    {
        const bool deferred = applyAt == ControlBoundary::Iteration && !_supportsIterationBoundary;
        if (applyAt == ControlBoundary::Auto || deferred)
            applyAt = ControlBoundary::Step;
        std::lock_guard<std::mutex> lock(_mutex);
        ControlUpdateRecord record;
        record.revision = _nextRevision++;
        record.kind = "snapshot";
        record.category = ToString(LiveConfigCategory::Output);
        record.applyAt = ToString(applyAt);
        record.patch = {{"checkpoint", checkpoint}, {"visualization", visualization}, {"memory", memory}};
        if ((!checkpoint && !visualization && !memory) ||
            (memory && !_configuration.at("output").at("diagnostics").at("allocations").get<bool>()))
        {
            record.state = "rejected";
            record.message = memory ? "memory snapshots require output.diagnostics.allocations at startup"
                                    : "snapshot request must enable checkpoint, visualization, or memory";
            RecordUpdateLocked(record);
            return record;
        }
        record.state = "pending";
        record.message = deferred ? "this immersed solve writes live snapshots at accepted steps" : "queued snapshot";
        _pendingSnapshots.push_back({record.revision, applyAt, checkpoint, visualization, memory});
        RecordUpdateLocked(record);
        return record;
    }

    std::vector<LiveConfigRequest> RunControl::TakePendingConfigPatches(ControlBoundary boundary)
    {
        std::lock_guard<std::mutex> lock(_mutex);
        std::vector<LiveConfigRequest> taken;
        if (boundary == ControlBoundary::Step)
        {
            taken.assign(std::make_move_iterator(_pendingConfigs.begin()),
                         std::make_move_iterator(_pendingConfigs.end()));
            _pendingConfigs.clear();
            return taken;
        }
        std::deque<LiveConfigRequest> remaining;
        for (auto &req : _pendingConfigs)
        {
            if (req.applyAt == ControlBoundary::Iteration)
                taken.push_back(std::move(req));
            else
                remaining.push_back(std::move(req));
        }
        _pendingConfigs = std::move(remaining);
        return taken;
    }

    std::optional<LiveSnapshotRequest> RunControl::TakePendingSnapshot(ControlBoundary boundary)
    {
        std::lock_guard<std::mutex> lock(_mutex);
        std::optional<LiveSnapshotRequest> merged;
        std::deque<LiveSnapshotRequest> remaining;
        for (const auto &req : _pendingSnapshots)
        {
            const bool due = boundary == ControlBoundary::Step || req.applyAt == ControlBoundary::Iteration;
            if (due)
            {
                if (!merged)
                    merged = req;
                else
                {
                    TransitionUpdateLocked(merged->id, "snapshot", "coalesced", "included in snapshot " + std::to_string(req.id), 0, -1, -1);
                    merged->id = req.id;
                    merged->checkpoint = merged->checkpoint || req.checkpoint;
                    merged->visualization = merged->visualization || req.visualization;
                    merged->memory = merged->memory || req.memory;
                }
            }
            else
                remaining.push_back(req);
        }
        _pendingSnapshots = std::move(remaining);
        return merged;
    }

    void RunControl::RecordAppliedConfig(uint64_t revision, const Json &newConfiguration,
                                         uint64_t step, index stage, index iteration)
    {
        std::lock_guard<std::mutex> lock(_mutex);
        _configuration = newConfiguration;
        _appliedConfigRevision = std::max(_appliedConfigRevision, revision);
        _status["appliedConfigRevision"] = _appliedConfigRevision;
        TransitionUpdateLocked(revision, "config", "applied", "applied collectively", step, stage, iteration);
    }

    void RunControl::RecordRejectedConfig(uint64_t revision, const std::string &reason,
                                          uint64_t step, index stage, index iteration)
    {
        std::lock_guard<std::mutex> lock(_mutex);
        TransitionUpdateLocked(revision, "config", "rejected", reason, step, stage, iteration);
    }

    void RunControl::RecordAppliedSnapshot(uint64_t id, uint64_t step, index stage, index iteration)
    {
        std::lock_guard<std::mutex> lock(_mutex);
        TransitionUpdateLocked(id, "snapshot", "applied", "snapshot written", step, stage, iteration);
    }

    void RunControl::RecordStopApplied(uint64_t step, index stage, index iteration,
                                       const std::string &boundaryName)
    {
        std::lock_guard<std::mutex> lock(_mutex);
        _status["state"] = "stopping";
        for (auto it = _updates.rbegin(); it != _updates.rend(); ++it)
            if (it->kind == "stop" && it->state == "pending")
            {
                it->state = "applied";
                it->message = "graceful stop triggered at " + boundaryName + " boundary";
                it->appliedStep = step;
                it->appliedStage = stage;
                it->appliedIteration = iteration;
            }
    }

    void RunControl::UpdateStatus(const Json &status)
    {
        std::lock_guard<std::mutex> lock(_mutex);
        if (status.is_object())
            _status.update(status);
        _status["stopRequested"] = _stop.load(std::memory_order_relaxed);
        _status["pendingConfigCount"] = _pendingConfigs.size();
        _status["pendingSnapshotCount"] = _pendingSnapshots.size();
        _status["appliedConfigRevision"] = _appliedConfigRevision;
    }

    void RunControl::SetBoundaryMetadata(index domain, const Json &specs)
    {
        std::lock_guard<std::mutex> lock(_mutex);
        _boundarySpecs[std::to_string(domain)] = specs;
    }

    void RunControl::UpdateBoundaryLatest(index domain, int zone, const Json &row)
    {
        std::lock_guard<std::mutex> lock(_mutex);
        _boundaryLatest[std::to_string(domain)][std::to_string(zone)] = row;
    }

    Json RunControl::CurrentConfiguration() const
    {
        std::lock_guard<std::mutex> lock(_mutex);
        return _configuration;
    }

    Json RunControl::CurrentStatus() const
    {
        std::lock_guard<std::mutex> lock(_mutex);
        Json copy = _status;
        copy["pendingConfigCount"] = _pendingConfigs.size();
        copy["pendingSnapshotCount"] = _pendingSnapshots.size();
        copy["stopRequested"] = _stop.load(std::memory_order_relaxed);
        copy["stopBoundary"] = ToString(ControlBoundary(_stopBoundary.load(std::memory_order_relaxed)));
        copy["appliedConfigRevision"] = _appliedConfigRevision;
        return copy;
    }

    Json RunControl::CurrentBoundaries() const
    {
        std::lock_guard<std::mutex> lock(_mutex);
        return {{"domains", _boundarySpecs}, {"latest", _boundaryLatest}};
    }

    Json RunControl::RecentUpdates() const
    {
        std::lock_guard<std::mutex> lock(_mutex);
        Json arr = Json::array();
        for (const auto &rec : _updates)
            arr.push_back(rec.ToJson());
        return arr;
    }

    void RunControl::RetainHistory(index domain, const CsvRow &row)
    {
        std::lock_guard<std::mutex> lock(_historyMutex);
        HistoryEntry entry{_nextHistorySeq++, domain, row};
        _history.push_back(std::move(entry));
        if (_history.size() > HistoryCapacity)
            _history.pop_front();
    }

    Json RunControl::CurrentHistory(size_t limit) const
    {
        return CurrentHistory(limit, 0, std::nullopt);
    }

    Json RunControl::CurrentHistory(size_t limit, uint64_t afterSeq,
                                    std::optional<index> domainFilter) const
    {
        size_t retained = 0;
        uint64_t latestSeq = 0;
        std::vector<HistoryEntry> snapshot;
        {
            std::lock_guard<std::mutex> lock(_historyMutex);
            retained = _history.size();
            latestSeq = _history.empty() ? 0 : _history.back().seq;
            if (limit > 0)
            {
                for (const auto &entry : _history)
                {
                    if (entry.seq <= afterSeq)
                        continue;
                    if (domainFilter && entry.domain != *domainFilter)
                        continue;
                    snapshot.push_back(entry);
                }
                if (snapshot.size() > limit)
                    snapshot.erase(snapshot.begin(), snapshot.end() - std::ptrdiff_t(limit));
            }
        }
        Json records = Json::array();
        for (const auto &entry : snapshot)
        {
            Json values = Json::object();
            const auto &columns = entry.row.Columns();
            const auto &cells = entry.row.Cells();
            for (size_t i = 0; i < cells.size(); ++i)
                std::visit([&](const auto &value)
                           {
                    using T = std::decay_t<decltype(value)>;
                    if constexpr (!std::is_same_v<T, std::monostate>)
                        values[columns[i].name] = value; }, cells[i]);
            records.push_back({{"seq", entry.seq}, {"domain", entry.domain}, {"values", std::move(values)}});
        }
        return {
            {"rank", _rank},
            {"capacity", HistoryCapacity},
            {"retained", retained},
            {"latestSeq", latestSeq},
            {"records", std::move(records)}};
    }
}
