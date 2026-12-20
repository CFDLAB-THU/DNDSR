#pragma once

#include "SharedDistanceField.hpp"
#include "SpatialOverlay.hpp"
#include <chrono>
#include <map>
#include <set>
#include <vector>

namespace DNDS::Geom::TreeOverset
{
    enum class ForegroundPolicy : uint8_t
    {
        Staircase,
        SharedQ1Nodes,
        SharedQ1Boundary
    };

    inline real NodeGuardRadius(real displacement, real clearance)
    {
        const real half = clearance == 0 ? 0 : Q1Arithmetic::Up(clearance / 2);
        return ElementsGeometry::NonnegativeSumUpper(displacement, half);
    }

    enum class LeafDecision : uint8_t
    {
        Staircase,
        AllNodes,
        FiniteGap,
        Categorical
    };

    inline real ForegroundGuardRadius(ForegroundPolicy policy, real displacement, real clearance)
    {
        return policy == ForegroundPolicy::Staircase ? displacement : NodeGuardRadius(displacement, clearance);
    }

    struct NodePolicyCounters
    {
        uint64_t guardIncidences = 0, fetchedLeaves = 0, nodeEvaluations = 0, finiteComparisons = 0;
        uint64_t soleCandidate = 0, acceptedMargin = 0, foreignWall = 0, nonfiniteGuard = 0, failedMargin = 0;
        uint64_t boundaryPermission = 0, finiteBoxReject = 0, finitePieceTests = 0;
        uint64_t uniformGapComparisons = 0;
        uint64_t sentBytes = 0, receivedBytes = 0;
        /// Maximum knot-to-target error on compared patches. Arbitrary query
        /// bounds include an additional variation term in PiecewiseQ1.
        real maximumSourceError = 0, maximumGapLipschitz = 0;
        real localSelectionSeconds = 0;
        TraceExchangeCounters exchange;
        SharedFieldCounters field;
        DyadicTree::TreeQueryCounters queries;
    };

    namespace detail
    {
        /// Owned FG rows, normalized guard boxes and their unique BG trace halo.
        template <int dim>
        struct SharedGuardBatch
        {
            std::vector<size_t> materialRows;
            std::vector<ElementsGeometry::QueryBox> guards;
            std::vector<typename SharedDistanceField<dim>::Key> keys;
            std::vector<std::vector<size_t>> hits;
            std::vector<typename SharedDistanceField<dim>::Row> halo;
            std::vector<int64_t> owners;
        };

        template <int dim>
        SharedGuardBatch<dim> RouteSharedGuards(const SpatialOverlay<dim> &overlay, const SharedDistanceField<dim> &field,
                                                const std::vector<real> &displacement, real clearance,
                                                NodePolicyCounters &counters, ForegroundPolicy policy)
        {
            using Field = SharedDistanceField<dim>;
            const auto &tree = overlay.Tree();
            const auto context = tree.Context();
            const RootGeometry<dim> world(overlay.Root(), tree.Topology().Height());
            SharedGuardBatch<dim> batch;
            auto &materialRows = batch.materialRows;
            auto &guards = batch.guards;
            auto &keys = batch.keys;
            auto &hits = batch.hits;
            std::vector<DyadicTree::LatticeBox<dim>> boxes;
            std::vector<real> guardRadii;
            bool reuseHits = true;
            context->LocalStage([&]
                                {
            field.ValidateFor(tree, overlay.Root(), overlay.Revision());
            DNDS_check_throw_info(policy == ForegroundPolicy::SharedQ1Nodes || policy == ForegroundPolicy::SharedQ1Boundary,
                                  "shared selection requires a Q1 foreground policy");
            DNDS_check_throw_info(displacement.size() == overlay.Padding().size() && std::isfinite(clearance) && clearance >= 0,
                                  "invalid shared guard margins");
            for (size_t body = 0; body < overlay.Padding().size(); ++body)
            {
                guardRadii.push_back(ForegroundGuardRadius(policy, displacement.at(body), clearance));
                reuseHits &= guardRadii.back() <= overlay.Padding()[body];
            }
            for(size_t row=0;row<overlay.Owned().size();++row)
            {
                const auto &cell = overlay.Owned()[row];
                if (cell.role != MaterialRole::Foreground)
                    continue;
                materialRows.push_back(row);
                const auto &bounds=overlay.OwnedBounds()[row];
                const auto guard=world.Expand(bounds,guardRadii[cell.body]);
                if (!reuseHits) boxes.push_back(*world.LatticeEnclosure(guard,true));
                guards.push_back(world.NormalizedBounds(guard));
            } });
            Setup::AgreeControl(context, std::array<uint64_t, 3>{reuseHits, uint64_t(policy), field.EagerExchange()});
            std::optional<DyadicTree::LeafQueryResult<dim>> found;
            if (!reuseHits)
            {
                found = tree.IntersectBoxes(boxes);
                counters.queries = found->counters;
            }
            std::vector<Runtime::RowRequest> requests;

            context->LocalStage([&]
                                {
            hits.resize(materialRows.size());
            std::map<typename Field::Key, size_t> unique;
            const auto read=found ? found->leaves.Read() : overlay.ReadOwnedHits();
            for(size_t row=0;row<materialRows.size();++row)
            {
                for(const auto &hit:read.View()[found ? row : materialRows[row]])
                {
                    // Lattice outward rounding can add a layer. Pruning in
                    // normalized coordinates retains all closed guard contacts.
                    if(!world.Intersects(guards[row],world.NormalizedCellBounds(hit.key))) continue;
                    auto [it,inserted]=unique.emplace(hit.key,keys.size());
                    if (inserted)
                    {
                        keys.push_back(hit.key);
                        requests.push_back({hit.owner, hit.local, index(it->second)});
                    }
                    hits[row].push_back(it->second);
                }
                DNDS_check_throw_info(!hits[row].empty(),"FG guard has no BG trace support");
                counters.guardIncidences+=hits[row].size();
            } });
            const Runtime::RowTransferPlan route(context, tree.OwnedCount(), index(requests.size()), requests);
            counters.fetchedLeaves = keys.size();
            if (policy == ForegroundPolicy::SharedQ1Boundary)
                batch.halo = field.FetchBoundary(route, field.Owners(), counters.sentBytes, counters.receivedBytes, counters.exchange, batch.owners);
            else
                batch.halo = field.FetchRows(route, counters.sentBytes, counters.receivedBytes, &counters.exchange);
            return batch;
        }

        using GapSigns = std::vector<std::map<std::pair<uint32_t, uint32_t>, int>>;

        /// Each finite Q1 subpatch is a convex combination of knot values.
        /// Mixed signs require evaluation restricted to the actual guard.
        template <int dim>
        int UniformGapSign(const PiecewiseQ1<dim> &own, const PiecewiseQ1<dim> &other, NodePolicyCounters &counters)
        {
            bool positive = true;
            bool nonpositive = true;
            for (size_t i = 0; i < own.values.size(); ++i)
            {
                const auto gap = Q1Arithmetic::Sub(other.values[i].represented, own.values[i].represented);
                positive &= Q1Arithmetic::Finite(gap) && gap.lower > 0;
                nonpositive &= Q1Arithmetic::Finite(gap) && gap.upper <= 0;
                counters.maximumSourceError = std::max({counters.maximumSourceError, own.values[i].sourceError,
                                                        other.values[i].sourceError});
            }
            return positive ? 1 : nonpositive ? -1
                                              : 0;
        }

        template <int dim>
        bool WinsBoundaryGuard(const SharedGuardBatch<dim> &batch, size_t row, uint32_t body,
                               const std::vector<uint8_t> &categorical, unsigned height, GapSigns &signs,
                               NodePolicyCounters &counters)
        {
            bool rejected = false;
            for (auto hit : batch.hits[row])
            {
                const auto own = batch.halo[hit].find(body);
                DNDS_check_throw_info(own != batch.halo[hit].end() && own->second.available,
                                      "complete boundary-policy candidate incidence missed its own FG guard");
                rejected |= categorical[hit] && batch.owners[hit] != int64_t(body);
            }
            if (rejected)
            {
                ++counters.boundaryPermission;
                return false;
            }
            bool selected = true;
            for (auto hit : batch.hits[row])
            {
                if (categorical[hit])
                    continue;
                const auto &own = batch.halo[hit].at(body).patch;
                for (const auto &[other, data] : batch.halo[hit])
                {
                    if (other == body || !data.available)
                        continue;
                    ++counters.finiteComparisons;
                    auto [it, inserted] = signs[hit].try_emplace(std::make_pair(body, other), 0);
                    if (inserted)
                        it->second = UniformGapSign(own, data.patch, counters);
                    if (it->second)
                    {
                        ++counters.uniformGapComparisons;
                        selected &= it->second > 0;
                    }
                    else
                        selected &= own.GapLowerOnBox(data.patch, batch.keys[hit], batch.guards[row], height,
                                                      counters.finitePieceTests) > 0;
                }
            }
            counters.finiteBoxReject += !selected;
            return selected;
        }

        template <int dim>
        Runtime::Array<uint8_t> EvaluateSharedGuards(const SpatialOverlay<dim> &overlay, const SharedGuardBatch<dim> &batch,
                                                     ForegroundPolicy policy, NodePolicyCounters &counters)
        {
            using Field = SharedDistanceField<dim>;
            const auto &tree = overlay.Tree();
            const RootGeometry<dim> world(overlay.Root(), tree.Topology().Height());
            const auto &[materialRows, guards, keys, hits, halo, owners] = batch;
            const bool boundary = policy == ForegroundPolicy::SharedQ1Boundary;
            std::vector<uint8_t> categorical;
            if (boundary)
            {
                categorical.reserve(halo.size());
                for (const auto &row : halo)
                    categorical.push_back(Field::Categorical(row));
            }
            auto active = Runtime::BuildArrayRows<uint8_t>(overlay.Owned().size(), [](size_t)
                                                           { return size_t(1); }, [](size_t, auto out)
                                                           { out[0] = 0; }, 1);
            auto write = active.Write();
            // Sign of the complete Q1 gap for a queried ordered pair on one
            // finite leaf. Mixed signs retain the guard-restricted piece test.
            GapSigns gapSigns(boundary ? keys.size() : 0);
            for (size_t row = 0; row < materialRows.size(); ++row)
            {
                const auto &cell = overlay.Owned()[materialRows[row]];
                std::set<uint32_t> competitors;
                bool wall = false, hasCompetitor = false;
                for (auto hit : hits[row])
                    for (const auto &[body, data] : halo[hit])
                    {
                        if (body == cell.body)
                            continue;
                        hasCompetitor |= data.available;
                        if (!boundary && data.available)
                            competitors.insert(body);
                        wall |= data.reserved;
                    }
                if (wall)
                {
                    ++counters.foreignWall;
                    continue;
                }
                if (boundary)
                {
                    if (WinsBoundaryGuard(batch, row, cell.body, categorical, tree.Topology().Height(), gapSigns, counters))
                    {
                        write.View()(materialRows[row], 0) = 1;
                        if (hasCompetitor)
                            ++counters.acceptedMargin;
                        else
                            ++counters.soleCandidate;
                    }
                    continue;
                }
                if (competitors.empty())
                {
                    write.View()(materialRows[row], 0) = 1;
                    ++counters.soleCandidate;
                    continue;
                }
                // A convex P1 image is within its nodal AABB. Every material
                // point is within max(side) in normalized L-infinity distance
                // of any node; adding the largest one-sided guard padding
                // bounds its full moving/clearance guard. This simple bound
                // is intentionally looser than a simplex Voronoi fill radius.
                const auto bounds = world.NormalizedBounds(overlay.OwnedBounds()[materialRows[row]]);
                real radius = 0;
                for (int axis = 0; axis < dim; ++axis)
                {
                    const real width = Q1Arithmetic::Up(bounds.upper[axis] - bounds.lower[axis]);
                    const real padding = std::max(Q1Arithmetic::Up(bounds.lower[axis] - guards[row].lower[axis]),
                                                  Q1Arithmetic::Up(guards[row].upper[axis] - bounds.upper[axis]));
                    radius = std::max(radius, Q1Arithmetic::Up(width + padding));
                }
                std::vector<ElementsGeometry::QueryBox> nodes;
                const auto geometry = cell.Geometry();
                for (index node = 0; node < geometry.Coordinates().cols(); ++node)
                    nodes.push_back(world.NormalizedPoint(overlay.Poses().at(cell.body).Apply(
                                                              ElementsGeometry::GeometryPoint::FromCoordinates(geometry.Coordinates().col(node))))
                                        .Bounds());
                bool finite = true, selected = true;
                for (auto competitor : competitors)
                {
                    real lipschitz = 0;
                    for (auto hit : hits[row])
                    {
                        const auto own = halo[hit].find(cell.body), other = halo[hit].find(competitor);
                        if (own == halo[hit].end() || other == halo[hit].end() || !own->second.patch.Finite() || !other->second.patch.Finite())
                        {
                            finite = false;
                            break;
                        }
                        lipschitz = std::max(lipschitz, own->second.patch.GapLipschitz(other->second.patch, keys[hit].level));
                        for (const auto &value : own->second.patch.values)
                            counters.maximumSourceError = std::max(counters.maximumSourceError, value.sourceError);
                        for (const auto &value : other->second.patch.values)
                            counters.maximumSourceError = std::max(counters.maximumSourceError, value.sourceError);
                    }
                    if (!finite)
                        break;
                    ++counters.finiteComparisons;
                    counters.maximumGapLipschitz = std::max(counters.maximumGapLipschitz, lipschitz);
                    const real threshold = Q1Arithmetic::Up(lipschitz * radius);
                    for (const auto &node : nodes)
                    {
                        real lower = std::numeric_limits<real>::infinity();
                        bool touched = false;
                        for (auto hit : hits[row])
                        {
                            if (!world.Intersects(node, world.NormalizedCellBounds(keys[hit])))
                                continue;
                            const auto own = halo[hit].at(cell.body).patch.Evaluate(keys[hit], node, tree.Topology().Height());
                            const auto other = halo[hit].at(competitor).patch.Evaluate(keys[hit], node, tree.Topology().Height());
                            DNDS_check_throw_info(own.finite && other.finite, "finite guard returned an unresolved node enclosure");
                            lower = std::min(lower, Q1Arithmetic::Sub(other.represented, own.represented).lower);
                            touched = true;
                            ++counters.nodeEvaluations;
                        }
                        DNDS_check_throw_info(touched, "complete FG node query missed every guard leaf");
                        selected = selected && lower > threshold;
                    }
                }
                if (!finite)
                    ++counters.nonfiniteGuard;
                else if (!selected)
                    ++counters.failedMargin;
                else
                {
                    write.View()(materialRows[row], 0) = 1;
                    ++counters.acceptedMargin;
                }
            }
            return active;
        }
    }

    /// Both policies certify the complete padded FG guard. Repaired B uses
    /// one owner on tagged leaves and a restricted gap on finite leaves.
    /// The all-node control requires finite traces for every competitor.
    template <int dim>
    Runtime::Array<uint8_t> SelectSharedNodes(const SpatialOverlay<dim> &overlay,
                                              const SharedDistanceField<dim> &field, const std::vector<real> &displacement,
                                              real clearance, NodePolicyCounters &counters,
                                              ForegroundPolicy policy = ForegroundPolicy::SharedQ1Nodes)
    {
        const auto batch = detail::RouteSharedGuards(overlay, field, displacement, clearance, counters, policy);
        Runtime::Array<uint8_t> active;
        overlay.Tree().Context()->LocalStage([&]
                                             {
            using Clock = std::chrono::steady_clock;
            const auto start = Clock::now();
            active = detail::EvaluateSharedGuards(overlay, batch, policy, counters);
            counters.localSelectionSeconds += std::chrono::duration<real>(Clock::now() - start).count(); });
        return active;
    }
}
