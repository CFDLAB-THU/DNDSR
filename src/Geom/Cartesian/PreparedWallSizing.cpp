#include "PreparedWallSizing.hpp"
#include "BoundaryTreeContacts.hpp"
#include "DNDS/Core/OMP.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <set>

namespace DNDS::Geom::Cartesian
{
    namespace Q = ElementsGeometry;
    namespace R = Runtime;
    namespace
    {
        uint64_t Bits(real value)
        {
            if (value == 0)
                value = 0;
            uint64_t bits;
            static_assert(sizeof(bits) == sizeof(value));
            std::memcpy(&bits, &value, sizeof(bits));
            return bits;
        }
        template <int dim>
        std::array<uint64_t, 2 * dim> BoxIdentity(const Box<dim> &box)
        {
            std::array<uint64_t, 2 * dim> result{};
            for (int axis = 0; axis < dim; ++axis)
            {
                DNDS_check_throw_info(std::isfinite(box.lower[axis]) && std::isfinite(box.upper[axis]) &&
                                          box.lower[axis] <= box.upper[axis],
                                      "invalid prepared wall-size query box");
                result[size_t(axis)] = Bits(box.lower[axis]);
                result[size_t(dim + axis)] = Bits(box.upper[axis]);
            }
            return result;
        }
        template <int dim>
        Box<dim> BoxValue(const Q::QueryBox &query)
        {
            Box<dim> result;
            std::copy_n(query.lower.data(), dim, result.lower.begin());
            std::copy_n(query.upper.data(), dim, result.upper.begin());
            return result;
        }
    }

    template <int dim>
    struct PreparedWallSizing<dim>::Data
    {
        BoundaryGeometry source;
        std::map<index, WallSizeRule> rules;
        WallSizingSettings settings;
        std::vector<std::optional<Q::PreparedSimplex>> facets;
        Data(BoundaryGeometry geometry, WallSizingSettings options) : source(std::move(geometry)), settings(options) {}
    };

    template <int dim>
    PreparedWallSizing<dim> PreparedWallSizing<dim>::Prepare(
        BoundaryGeometry source, std::shared_ptr<R::CommunicationContext> context,
        std::vector<WallSizeRule> rules, WallSizingSettings settings)
    {
        DNDS_check_throw_info(context, "wall sizing needs an explicit common context");
        context->LocalStage([&]
                            {
            source.ValidateDistributedFor(*context);
            DNDS_check_throw_info(source.PhysicalDimension() == dim && settings.maximumFacetsPerRound > 0 &&
                settings.maximumFacetsPerRound <= size_t(INT64_MAX), "invalid wall sizing dimension or budget");
            DNDS_check_throw_info(std::isfinite(settings.clearSize) && settings.clearSize >= 0, "invalid wall seed background");
            std::sort(rules.begin(), rules.end(), [](const auto &a, const auto &b) { return a.body < b.body; });
            for (size_t rule = 0; rule < rules.size(); ++rule)
            {
                const auto &value = rules[rule];
                DNDS_check_throw_info(value.body >= 0 && std::isfinite(value.cap) && value.cap > 0 &&
                    std::isfinite(value.band) && value.band >= 0 && (rule == 0 || rules[rule - 1].body != value.body),
                    "invalid wall sizing body/cap/band");
                DNDS_check_throw_info(std::any_of(source.Bodies().begin(), source.Bodies().end(),
                    [&](const auto &body) { return body.id == value.body; }), "wall sizing rule names an unselected body");
            } });
        Setup::AgreeControl(context, std::array<uint64_t, 6>{dim, uint64_t(source.GlobalPrimitiveCount()),
                                                             settings.maximumFacetsPerRound, settings.revision, rules.size(), Bits(settings.clearSize)});
        for (const auto &rule : rules)
            Setup::AgreeControl(context, std::array<uint64_t, 3>{uint64_t(rule.body), Bits(rule.cap), Bits(rule.band)});
        std::shared_ptr<Data> data;
        context->LocalStage([&]
                            {
            data = std::make_shared<Data>(std::move(source), settings);
            for (const auto &rule : rules) data->rules.emplace(rule.body, rule);
            data->facets.resize(size_t(data->source.Size()));
            OMP::ForSetupRows(0, data->source.Size(), [&](index row)
                              {
                if (data->rules.count(data->source.Primitive(row).bodyId))
                {
                    const auto face = data->source.PredicateGeometry(row);
                    data->facets[size_t(row)].emplace(Q::PreparedSimplex::Prepare(
                        Q::P1GeometryView(face.Type(), face.Coordinates().data(), face.Coordinates().cols())));
                    DNDS_check_throw_info(data->facets[size_t(row)]->ValidateGeometry() == Q::QueryStatus::Inside,
                                          "invalid represented wall sizing facet");
                } }); });
        return PreparedWallSizing(std::move(data));
    }

    template <int dim>
    SizeField<dim> PreparedWallSizing<dim>::Evaluate(
        const DyadicTree::DistributedDyadicTree<dim> &tree, const CartesianRoot<dim> &root,
        SizeEvaluationPhase phase, const std::vector<DyadicTree::DyadicNodeKey<dim>> &keys,
        const SizeField<dim> &base, uint64_t providerVersion, WallSizingCounters *counters) const
    {
        DNDS_check_throw_info(_data, "wall sizing source was moved");
        const auto context = tree.Context();
        context->LocalStage([&]
                            {
            _data->source.ValidateDistributedFor(*context);
            DNDS_check_throw_info(base && (phase == SizeEvaluationPhase::Leaves || phase == SizeEvaluationPhase::CandidateParents ||
                phase == SizeEvaluationPhase::FinalLeaves), "invalid wall sizing phase or base field"); });
        AgreeRoot(context, root);
        Setup::AgreeControl(context, std::array<uint64_t, 4>{tree.Generation(), uint64_t(phase), providerVersion, _data->settings.revision});
        using Node = DyadicTree::DyadicNodeKey<dim>;
        using Identity = std::array<uint64_t, 2 * dim>;
        struct Support
        {
            std::shared_ptr<const Data> source;
            DyadicTree::DistributedDyadicTree<dim> tree;
            CartesianRoot<dim> root;
            uint64_t version;
            std::map<Identity, SizeEnvelope> values;
            Support(std::shared_ptr<const Data> geometry, DyadicTree::DistributedDyadicTree<dim> topology,
                    CartesianRoot<dim> placement, uint64_t revision)
                : source(std::move(geometry)), tree(std::move(topology)), root(placement), version(revision) {}
        };
        std::shared_ptr<Support> support;
        std::map<Node, Identity> requested;
        std::vector<real> initialLower;
        WallSizingCounters measured;
        const RootQueryGeometry<dim> geometry(root, tree.Topology().Height());
        context->LocalStage([&]
                            {
            std::set<Node> admitted;
            for (index row = 0; row < tree.OwnedCount(); ++row)
            {
                ++measured.localLeavesScanned;
                const auto leaf = tree.OwnedNode(row);
                if (phase == SizeEvaluationPhase::CandidateParents)
                {
                    if (const auto parent = tree.Topology().Parent(leaf)) admitted.insert(*parent);
                }
                else admitted.insert(leaf);
            }
            DNDS_check_throw_info(phase != SizeEvaluationPhase::FinalLeaves || keys.size() == size_t(tree.OwnedCount()),
                                  "final wall sizing support must cover every owned leaf");
            support = std::make_shared<Support>(_data, tree, root, providerVersion);
            for (const auto &key : keys)
            {
                DNDS_check_throw_info(admitted.count(key), "wall sizing key is not an owned leaf/current candidate parent");
                const auto box = BoxValue<dim>(geometry.CellBounds(key));
                const auto identity = BoxIdentity(box);
                DNDS_check_throw_info(requested.emplace(key, identity).second, "wall sizing query keys must be deduplicated");
                const auto value = base(box);
                DNDS_check_throw_info(value.version == providerVersion && std::isfinite(value.lower) && std::isfinite(value.upper) &&
                    value.lower > 0 && value.upper >= value.lower, "wall sizing base envelope/version is invalid");
                initialLower.push_back(value.lower);
                const auto inserted = support->values.emplace(identity, value);
                DNDS_check_throw_info(inserted.second || (inserted.first->second.lower == value.lower && inserted.first->second.upper == value.upper),
                                      "base field gives inconsistent identical-box envelopes");
            }
            measured.requestedKeys = keys.size(); });
        std::set<Identity> touched;
        const auto contacts = WallDetail::VisitBoundaryTreeContacts(tree, root, _data->source, _data->facets, phase == SizeEvaluationPhase::CandidateParents, _data->settings.maximumFacetsPerRound, keys.size(), false, [&](index body, real error) -> std::optional<real>
                                                                    {
                const auto found = _data->rules.find(body);
                return found == _data->rules.end() ? std::nullopt :
                    std::optional<real>(Q::NonnegativeSumUpper(found->second.band, error)); }, [&](index, const Node &key, index body, bool, real)
                                                                    {
                const auto found = requested.find(key);
                if (found != requested.end())
                {
                    if (_data->settings.clearSize > 0)
                        touched.insert(found->second);
                    auto &value = support->values.at(found->second);
                    value.lower = std::min(value.lower, _data->rules.at(body).cap);
                } });
        SizeField<dim> result;
        context->LocalStage([&]
                            {
            if (_data->settings.clearSize > 0)
                for (auto &[id, value] : support->values)
                    if (!touched.count(id))
                        value = {_data->settings.clearSize, _data->settings.clearSize, providerVersion};
            measured.routedFacets = contacts.routedFacets;
            measured.servedFacets = contacts.servedFacets;
            measured.rounds = contacts.rounds;
            measured.peakPendingFacets = contacts.peakPending;
            measured.peakReceivedFacets = contacts.peakReceived;
            measured.exactContactTests = contacts.exactTests;
            measured.rankRequestMetadataBytes = contacts.rankRequestMetadataBytes;
            measured.tree = contacts.tree;
            measured.credits = contacts.credits;
            measured.facets = contacts.facets;
            for (size_t query = 0; query < keys.size(); ++query)
                measured.cappedKeys += support->values.at(requested.at(keys[query])).lower < initialLower[query];
            std::shared_ptr<const Support> retained = std::move(support);
            result = [retained](const Box<dim> &box)
            {
                const auto found = retained->values.find(BoxIdentity(box));
                DNDS_check_throw_info(found != retained->values.end(), "wall sizing field has no prepared support for this box");
                return found->second;
            }; });
        if (counters)
            *counters = measured;
        return result;
    }

    template <int dim>
    SizePreparation<dim> PreparedWallSizing<dim>::Preparation() const
    {
        DNDS_check_throw_info(_data, "wall sizing source was moved");
        const auto retained = *this;
        return [retained](const auto &tree, const auto &root, auto phase, const auto &keys, const auto &base, uint64_t version)
        { return retained.Evaluate(tree, root, phase, keys, base, version); };
    }
    template <int dim>
    const BoundaryGeometry &PreparedWallSizing<dim>::Source() const
    {
        DNDS_check_throw_info(_data, "wall sizing source was moved");
        return _data->source;
    }
    template <int dim>
    void PreparedWallSizing<dim>::ValidateFor(const BoundaryGeometry &source) const
    {
        DNDS_check_throw_info(Source().Publication() == source.Publication(), "wall sizing belongs to another boundary publication");
    }
    template class PreparedWallSizing<2>;
    template class PreparedWallSizing<3>;
}
