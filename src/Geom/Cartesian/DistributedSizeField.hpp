#pragma once

#include "RootQueryGeometry.hpp"
#include "AdaptationRequests.hpp"
#include "Geom/Setup/QueryRound.hpp"
#include "SizeField.hpp"
#include "Geom/Access/EntityField.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include <cstring>
#include <map>

namespace DNDS::Geom::Cartesian
{
    /// Desired size is the minimum background/box cap. Complete box support
    /// defines a lower envelope, never a sampled pointwise size estimate.
    struct SizeContribution
    {
        ElementsGeometry::QueryBox support;
        real cap = 0;
        bool requireContained = false;
        index persistentCell = -1;
        int source = -1;
    };

    /// One stationary material source. The pose maps the original vertices
    /// to the interval start. Padding includes the full displacement budget.
    struct MeshSizeSource
    {
        ElementsGeometry::RigidPose pose;
        real multiplier = 1, padding = 0;
        const EntityField<real> *cellSize = nullptr;
    };

    SizeContribution P1SizeContribution(const ElementsGeometry::P1GeometryView &geometry,
                                        const MeshSizeSource &source, std::optional<real> size = {});

    /// Append each domain's owned cells to the same local batch. Nonmembers
    /// skip this domain call but participate in the coupled reduction.
    void AppendNativeSizeContributions(std::vector<SizeContribution> &owned, UnstructuredMesh &mesh,
                                       const MeshSizeSource &source = {});

    /// Collective on the native mesh domain; nonmembers omit this call. Owned
    /// results can be submitted on a different coupling communicator. Uses
    /// native P1 nodal bounds, exact field association and positive finite caps.
    std::vector<SizeContribution> NativeSizeContributions(UnstructuredMesh &mesh,
                                                          const EntityField<real> &ownedCellSize,
                                                          real supportPadding = 0);

    struct DistributedSizeCounters
    {
        /// Received records are reduced leaf minima (source route) or boxes
        /// (BG owner route). Candidate counts precede the geometric predicate.
        uint64_t evaluations = 0, ownedContributions = 0, receivedCandidates = 0, boxTests = 0;
        uint64_t routedCandidates = 0, issuedMinima = 0;
        uint64_t routedSupports = 0, localOnly = 0, accepted = 0, acceptedLocal = 0;
        uint64_t peakCandidates = 0, peakRemoteTargets = 0;
        DyadicTree::TreeQueryCounters queries;
        Setup::ExchangeCounters exchange, requests, replies, controls;
        uint64_t rounds = 0, peakQueuedBytes = 0, peakServedRows = 0, remoteIncidences = 0;
    };

    namespace SizeDetail
    {
        inline uint64_t Bits(real value)
        {
            static_assert(sizeof(real) == sizeof(uint64_t));
            uint64_t result;
            std::memcpy(&result, &value, sizeof(result));
            return result;
        }
        inline real Value(uint64_t bits)
        {
            real result;
            std::memcpy(&result, &bits, sizeof(result));
            return result;
        }
    }

    /// One cursor for both transports. A sends closed lattice spans and
    /// reduces the returned leaves at source. B sends the physical support
    /// once and the BG owner performs the same predicate and minimum.
    template <int dim>
    std::vector<real> EvaluateDistributedSize(
        const DyadicTree::DistributedDyadicTree<dim> &tree, const CartesianRoot<dim> &root,
        const std::vector<SizeContribution> &owned, real backgroundCap, uint64_t version,
        DistributedSizeCounters *counters = nullptr, bool requireContained = false,
        SizingRoute route = SizingRoute::BackgroundOwner, size_t byteBudget = 8u << 20)
    {
        using Key = DyadicTree::DyadicNodeKey<dim>;
        using Lattice = DyadicTree::LatticeBox<dim>;
        using Box = ElementsGeometry::QueryBox;
        const auto context = tree.Context();
        const int rank = tree.Rank();
        Setup::AgreeControl(context, std::array<uint64_t, 7>{dim, version, tree.Generation(), SizeDetail::Bits(backgroundCap),
                                                             requireContained, uint64_t(route), byteBudget});
        AgreeRoot(context, root);
        context->Preflight((route == SizingRoute::Source || route == SizingRoute::BackgroundOwner) &&
                               std::isfinite(backgroundCap) && backgroundCap > 0 && byteBudget >= 128,
                           "invalid distributed size route, budget or background cap");
        const RootQueryGeometry<dim> geometry(root, tree.Topology().Height());
        std::vector<real> result;
        context->LocalStage([&]
                            { result.assign(tree.OwnedCount(), backgroundCap); });
        DistributedSizeCounters measured;
        DyadicTree::TreePredicateQueryCounters visits;
        measured.evaluations = 1;
        measured.ownedContributions = owned.size();
        auto accept = [&](const Key &key, const Box &normalized, const Box &world)
        {
            ++measured.routedCandidates;
            ++measured.boxTests;
            if (!geometry.Intersects(normalized, geometry.NormalizedCellBounds(key)) ||
                (!geometry.IsUnitFrame() && !geometry.Intersects(world, geometry.CellBounds(key))))
                return false;
            ++measured.accepted;
            return true;
        };
        auto all = [](const Key &)
        { return true; };
        auto reduce = [&](const Lattice &lattice, const Box &normalized, const Box &world, real cap, bool local)
        {
            tree.VisitOwnedLeaves(lattice, all, [&](index row)
                                  {
                if(accept(tree.OwnedNode(row),normalized,world))
                {
                    measured.acceptedLocal+=local;
                    result[row]=std::min(result[row],cap);
                } }, &visits);
        };
        size_t cursor = 0, peer = 0;
        std::vector<int> peers;
        Lattice current;
        auto nextOwner = [&]() -> int
        {
            while (peer == peers.size())
            {
                if (cursor == owned.size())
                    return -1;
                peers.clear();
                peer = 0;
                const auto &source = owned[cursor++];
                DNDS_check_throw_info(std::isfinite(source.cap) && source.cap > 0, "invalid distributed size cap");
                source.support.Validate();
                const auto bounds = geometry.NormalizedBounds(source.support);
                const auto enclosure = geometry.NormalizedLatticeEnclosure(bounds, requireContained || source.requireContained);
                if (!enclosure || source.cap >= backgroundCap)
                    continue;
                current = *enclosure;
                ++measured.routedSupports;
                tree.VisitIntersectingRanks(current, all, [&](int target)
                                            {
                    if(target==rank)reduce(current,bounds,source.support,source.cap,true);
                    else peers.push_back(target); }, &visits);
                measured.localOnly += peers.empty();
                measured.remoteIncidences += peers.size();
            }
            return peers[peer++];
        };
        Setup::RoundCounters traffic, delivery;
        if (route == SizingRoute::BackgroundOwner)
        {
            constexpr size_t width = 2 * dim + 1;
            using Packet = std::pair<int, std::array<uint64_t, width>>;
            Setup::SendRows<width>(context, byteBudget, [&]() -> std::optional<Packet>
                                   {
                const int dest=nextOwner();
                if(dest<0)return {};
                const auto &source=owned[cursor-1];
                Packet p{dest,{}};
                for(int d=0;d<dim;++d)
                {
                    p.second[d]=SizeDetail::Bits(source.support.lower[d]);
                    p.second[dim+d]=SizeDetail::Bits(source.support.upper[d]);
                }
                p.second[2*dim]=SizeDetail::Bits(source.cap);
                return p; }, [&](const uint64_t *p)
                                   {
                Box box;
                for(int d=0;d<dim;++d)
                {
                    box.lower[d]=SizeDetail::Value(p[d]);
                    box.upper[d]=SizeDetail::Value(p[dim+d]);
                }
                const auto bounds=geometry.NormalizedBounds(box);
                const auto lattice=geometry.NormalizedLatticeEnclosure(bounds);
                DNDS_check_throw_info(lattice,"routed sizing support outside root");
                reduce(*lattice,bounds,box,SizeDetail::Value(p[2*dim]),false); }, traffic);
            measured.receivedCandidates = traffic.requests.receivedRows;
        }
        else
        {
            constexpr size_t width = 2 * dim + 2, hitWords = dim + 2;
            const size_t batch = std::min<size_t>(32, (byteBudget / 8 - 1) / hitWords);
            using Packet = std::pair<int, std::array<uint64_t, width>>;
            std::vector<Packet> continuations;
            std::map<std::pair<int, index>, real> targets;
            Setup::PullRows<width>(context, byteBudget, byteBudget, 1 + batch * hitWords, [&]() -> std::optional<Packet>
                                   {
                if(!continuations.empty())
                {
                    const auto packet=continuations.back();continuations.pop_back();return packet;
                }
                const int dest=nextOwner();
                if(dest<0)return {};
                Packet p{dest,{}};
                std::copy_n(current.lower.begin(),dim,p.second.begin());
                std::copy_n(current.upper.begin(),dim,p.second.begin()+dim);
                p.second[2*dim]=cursor-1;
                return p; }, [&](const uint64_t *p, std::vector<uint64_t> &reply)
                                   {
                Lattice lattice;
                std::copy_n(p,dim,lattice.lower.begin());
                std::copy_n(p+dim,dim,lattice.upper.begin());
                const auto start=p[2*dim+1];
                reply.push_back(0);
                tree.VisitOwnedLeaves(lattice,[&](const auto &key){
                    return !reply[0] && (!start || tree.Codec().Interval(key).end>start);
                },[&](index row){
                    const auto key=tree.OwnedNode(row);
                    if(reply.size()==1+batch*hitWords)
                    {
                        reply[0]=tree.Codec().Interval(key).begin;
                        return;
                    }
                    reply.push_back(uint64_t(row));
                    reply.push_back(key.level);
                    reply.insert(reply.end(),key.anchor.begin(),key.anchor.end());
                },&visits); }, [&](int dest, const auto &request, auto row)
                                   {
                DNDS_check_throw_info(row.size() && (row.size()-1)%hitWords==0,"malformed sizing hit list");
                const auto &source=owned.at(request[2*dim]);
                const auto bounds=geometry.NormalizedBounds(source.support);
                for(size_t j=1;j<row.size();j+=hitWords)
                {
                    Key key;
                    key.level=uint8_t(row[j+1]);
                    std::copy_n(row.data()+j+2,dim,key.anchor.begin());
                    if(!accept(key,bounds,source.support))continue;
                    auto &cap=targets.try_emplace(std::make_pair(dest,index(row[j])),source.cap).first->second;
                    cap=std::min(cap,source.cap);
                }
                if(row[0])
                {
                    DNDS_check_throw_info(row[0]>request.back(),"nonadvancing sizing reply");
                    continuations.push_back({dest,request});
                    continuations.back().second.back()=row[0];
                } }, traffic);
            measured.peakRemoteTargets = targets.size();
            auto it = targets.begin();
            using Minimum = std::pair<int, std::array<uint64_t, 2>>;
            Setup::SendRows<2>(context, byteBudget, [&]() -> std::optional<Minimum>
                               {
                if(it==targets.end())return {};
                const auto &[key,value]=*it++;
                return Minimum{key.first,{uint64_t(key.second),SizeDetail::Bits(value)}}; }, [&](const uint64_t *p)
                               {
                DNDS_check_throw_info(p[0]<result.size(),"invalid remote cap destination");
                result[p[0]]=std::min(result[p[0]],SizeDetail::Value(p[1])); }, delivery);
            measured.issuedMinima = targets.size();
            measured.receivedCandidates = delivery.requests.receivedRows;
        }
        measured.requests = traffic.requests;
        measured.replies = traffic.replies;
        measured.exchange = delivery.requests;
        measured.controls = traffic.controls;
        measured.controls += delivery.controls;
        measured.queries = visits.tree;
        measured.queries.exchange += traffic.requests;
        measured.queries.exchange += traffic.replies;
        measured.rounds = traffic.rounds + delivery.rounds;
        measured.peakCandidates = measured.routedCandidates;
        measured.peakQueuedBytes = std::max({traffic.peakQueuedBytes, traffic.peakReplyBytes, delivery.peakQueuedBytes});
        measured.peakServedRows = std::max(traffic.peakServed, delivery.peakServed);
        if (counters)
        {
            auto &out = *counters;
            out.evaluations += 1;
            out.ownedContributions += measured.ownedContributions;
            out.receivedCandidates += measured.receivedCandidates;
            out.boxTests += measured.boxTests;
            out.routedCandidates += measured.routedCandidates;
            out.issuedMinima += measured.issuedMinima;
            out.routedSupports += measured.routedSupports;
            out.localOnly += measured.localOnly;
            out.accepted += measured.accepted;
            out.acceptedLocal += measured.acceptedLocal;
            out.remoteIncidences += measured.remoteIncidences;
            out.rounds += measured.rounds;
            out.peakCandidates = std::max(out.peakCandidates, measured.peakCandidates);
            out.peakRemoteTargets = std::max(out.peakRemoteTargets, measured.peakRemoteTargets);
            out.peakQueuedBytes = std::max(out.peakQueuedBytes, measured.peakQueuedBytes);
            out.peakServedRows = std::max(out.peakServedRows, measured.peakServedRows);
            SizeDetail::Accumulate(out.queries, measured.queries);
            out.requests += measured.requests;
            out.replies += measured.replies;
            out.exchange += measured.exchange;
            out.controls += measured.controls;
        }
        return result;
    }

    struct DistributedSizeUpdateCounters
    {
        SizeUpdateCounters tree;
        DistributedSizeCounters field;
        uint64_t requestedVetoes = 0;
        uint64_t tighterCaps = 0, extraRefineVotes = 0, finalSizedLeaves = 0;
        double maxSideOverCap = 0, elapsedSeconds = 0;
        Setup::ExchangeCounters requestExchange;
    };

    /// Full distributed field refresh with incremental leaf transitions.
    /// Coarsening uses every sibling's whole-leaf size vote and external
    /// neighbor-level admission. The old tree survives coherent rejection.
    /// Local leaves/contributions are scanned each round; this is not claimed
    /// to be a changed-region-only cost. No final solver fields are moved here.
    template <int dim>
    DyadicTree::DistributedDyadicTree<dim> PrepareDistributedSizeUpdate(
        DyadicTree::DistributedDyadicTree<dim> tree, const CartesianRoot<dim> &root,
        const std::vector<SizeContribution> &owned, real backgroundCap, uint64_t version,
        const SizeUpdateSettings &settings, DistributedSizeUpdateCounters *counters = nullptr,
        const std::function<bool(const DyadicTree::DyadicNodeKey<dim> &)> &coarseningAllowed = {},
        const AdaptationRequests *requests = nullptr, const std::shared_ptr<const void> &sourceEpoch = {},
        const PeriodicAxes<dim> &periodic = {}, const SizeField<dim> &analytic = {}, bool requireContained = false,
        const std::function<bool(const ElementsGeometry::QueryBox &)> &excludeVolume = {})
    {
        const auto start = std::chrono::steady_clock::now();
        const auto context = tree.Context();
        Setup::AgreeControl(context, std::array<uint64_t, 14>{dim, version, tree.Generation(), settings.maximumLevel, bool(requests), bool(analytic), requireContained,
                                                              settings.allowCoarsening, settings.balanceRoundLimit, settings.redistributeRefinement, SizeDetail::Bits(settings.minimumSide), uint64_t(settings.balanceMode), periodic.Mask(), bool(excludeVolume)});
        settings.construction.Validate(tree);
        context->LocalStage([&]
                            {
            SizeDetail::ValidateLimits(tree, root, settings);
            SizeDetail::ValidateLeafLevels(tree, settings.maximumLevel);
            DNDS_check_throw_info(settings.fullScan, "distributed size updates currently require full local field refresh");
            DNDS_check_throw_info(std::isfinite(backgroundCap) && backgroundCap >= settings.minimumSide, "background size cap is below the BG floor");
            for (size_t i = 0; i < owned.size(); ++i)
                DNDS_check_throw_info(std::isfinite(owned[i].cap) && owned[i].cap >= settings.minimumSide,
                                      "size cap below BG floor on source " + std::to_string(owned[i].source) +
                                      " persistent cell "+std::to_string(owned[i].persistentCell)+
                                      " required depth "+std::to_string(std::ceil(std::log2(root.side/owned[i].cap)))); });
        DistributedSizeUpdateCounters measured;
        const RootQueryGeometry<dim> geometry(root, tree.Topology().Height());
        const auto analyticCap = [&](const auto &key)
        {
            if (!analytic)
                return backgroundCap;
            const auto world = geometry.CellBounds(key);
            ++measured.tree.localWorldBoxes;
            Box<dim> box;
            std::copy_n(world.lower.data(), dim, box.lower.begin());
            std::copy_n(world.upper.data(), dim, box.upper.begin());
            ++measured.tree.localProviderCalls;
            const auto bound = analytic(box);
            DNDS_check_throw_info(bound.version == version && bound.lower >= settings.minimumSide &&
                                      bound.lower <= bound.upper && std::isfinite(bound.upper),
                                  "invalid analytic sizing bounds or version");
            return std::min(backgroundCap, bound.lower);
        };
        std::optional<AdaptationRequests::Binding<dim>> binding;
        if (requests)
        {
            binding.emplace(requests->Bind(tree, root, version, settings.maximumLevel, sourceEpoch));
            for (const auto &request : requests->Rows())
                measured.requestedVetoes += request.coarsening == CoarseningVote::Veto;
        }
        auto evaluate = [&]
        {
            auto caps = EvaluateDistributedSize(tree, root, owned, backgroundCap, version, &measured.field, requireContained || periodic.Mask(), settings.sizingRoute);
            context->LocalStage([&]
                                {
                for (index row = 0; row < tree.OwnedCount(); ++row)
                {
                    const auto key = tree.OwnedNode(row);
                    const auto limit = analyticCap(key);
                    auto &cap = caps[size_t(row)];
                    if(excludeVolume && excludeVolume(geometry.CellBounds(key)))cap=backgroundCap;
                    const auto side = std::ldexp(root.side, -int(key.level));
                    measured.tighterCaps += cap < limit;
                    measured.extraRefineVotes += cap < side && side <= limit;
                    if (key.level == settings.maximumLevel && side > std::min(cap, limit))
                        DNDS_check_throw_info(false, std::string(cap < limit ? "FG" : "analytical/base") +
                            " size cannot satisfy admitted BG depth at owned row " + std::to_string(row));
                    cap = std::min(cap, limit);
                } });
            if (binding)
                measured.requestExchange += binding->Apply(tree, caps);
            return caps;
        };
        measured.tree.peakLocalLeaves = tree.OwnedCount();
        std::optional<std::vector<real>> finalCoarseningCaps;
        if (settings.allowCoarsening)
            for (unsigned round = 0; round <= tree.Topology().Height(); ++round)
            {
                auto caps = evaluate();
                std::vector<uint8_t> eligible;
                context->LocalStage([&]
                                    {
                    eligible.assign(size_t(tree.OwnedCount()), 0);
                    std::map<DyadicTree::DyadicNodeKey<dim>, real> parentLimits;
                    for (index row = 0; row < tree.OwnedCount(); ++row)
                    {
                        ++measured.tree.localScannedLeaves;
                        const auto parent = tree.Topology().Parent(tree.OwnedNode(row));
                        if (!parent || (coarseningAllowed && !coarseningAllowed(*parent))) continue;
                        const auto side = std::ldexp(root.side, -int(parent->level));
                        if (side > caps[size_t(row)]) continue;
                        if (analytic)
                        {
                            const auto [it, inserted] = parentLimits.try_emplace(*parent);
                            if (inserted) it->second = analyticCap(*parent);
                            if (side > it->second) continue;
                        }
                        eligible[size_t(row)] = 1;
                    } });
                auto next = SizeDetail::Coarsen(tree, eligible, settings, measured.tree, periodic);
                if (next.Generation() == tree.Generation())
                {
                    // The refinement scan starts on this identical partition
                    // with the same provider, geometry and field version.
                    finalCoarseningCaps = std::move(caps);
                    break;
                }
                ++measured.tree.coarseningRounds;
                tree = std::move(next);
            }
        bool balanced = false;
        for (unsigned round = 0; round <= 2 * tree.Topology().Height() + 1; ++round)
        {
            const auto caps = finalCoarseningCaps ? std::move(*finalCoarseningCaps) : evaluate();
            finalCoarseningCaps.reset();
            std::vector<uint8_t> refine;
            context->LocalStage([&]
                                {
                refine.assign(size_t(tree.OwnedCount()), 0);
                for (index row = 0; row < tree.OwnedCount(); ++row)
                {
                    ++measured.tree.localScannedLeaves;
                    const auto key = tree.OwnedNode(row);
                    if (std::ldexp(root.side, -int(key.level)) > caps[size_t(row)])
                    {
                        DNDS_check_throw_info(key.level < settings.maximumLevel, "request cannot satisfy admitted BG depth");
                        refine[size_t(row)] = 1;
                    }
                } });
            auto next = SizeDetail::Split(tree, refine, settings, measured.tree);
            if (next.Generation() == tree.Generation())
            {
                const auto generation = tree.Generation();
                SizeDetail::FinishBalance(tree, settings, measured.tree, periodic);
                // The completed scan certifies the final leaves only when
                // balance preserved their keys and ownership.
                if (tree.Generation() != generation)
                    continue;
                measured.finalSizedLeaves = tree.OwnedCount();
                for (index row = 0; row < tree.OwnedCount(); ++row)
                    measured.maxSideOverCap = std::max(measured.maxSideOverCap,
                                                       std::ldexp(root.side, -int(tree.OwnedNode(row).level)) / caps[size_t(row)]);
                balanced = true;
                break;
            }
            ++measured.tree.refinementRounds;
            tree = std::move(next);
        }
        context->Preflight(balanced, "composed size refinement did not stabilize");
        measured.elapsedSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (counters)
            *counters = std::move(measured);
        return tree;
    }
}
