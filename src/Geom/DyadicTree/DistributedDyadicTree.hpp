#pragma once
#include "Geom/Setup/QueryRound.hpp"
#include "Geom/Access/GeometryRows.hpp"

#include "Sfc.hpp"
#include "ConstructionPolicy.hpp"
#include "DNDS/Core/OMP.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <cmath>
#include <map>

namespace DNDS::Geom::Cartesian
{
    class CartesianSpaceBatch;
}

namespace DNDS::Geom::DyadicTree
{
    enum class CutRule : uint8_t
    {
        FirstCrossing,
        NearestPrefix
    };

    /// Rank-local leaf weights in existing SFC order. Both standalone
    /// and multi-tree coordinators gather only the final rank totals.
    class WeightedPrefix
    {
        template <int>
        friend class DistributedDyadicTree;
        std::vector<double> _prefix;
        CutRule _rule;

    public:
        WeightedPrefix(index rows, const std::vector<double> &weights, CutRule rule) : _rule(rule)
        {
            DNDS_check_throw_info(rule == CutRule::FirstCrossing || rule == CutRule::NearestPrefix, "unknown weighted cut rule");
            DNDS_check_throw_info(weights.size() == size_t(rows), "weight extent differs from owned tree");
            _prefix.assign(weights.size() + 1, 0);
            for (size_t row = 0; row < weights.size(); ++row)
            {
                DNDS_check_throw_info(weights[row] > 0 && std::isfinite(weights[row]), "tree weights must be finite and positive");
                _prefix[row + 1] = _prefix[row] + weights[row];
                DNDS_check_throw_info(std::isfinite(_prefix[row + 1]) && _prefix[row + 1] > _prefix[row],
                                      "tree weight sum overflow or lost positive increment");
            }
        }
        double Total() const { return _prefix.back(); }
    };

    /// Maximum contact codimension constrained to one level of difference.
    /// In 2D FaceEdge and Full both include vertices; Face remains face-only.
    enum class BalanceMode : uint8_t
    {
        Face = 1,
        FaceEdge = 2,
        Full = 3
    };

    template <int dim>
    struct LatticeBox
    {
        std::array<uint64_t, dim> lower{}, upper{};
        bool Intersects(const LatticeBox &other) const
        {
            for (int axis = 0; axis < dim; ++axis)
                if (upper[axis] < other.lower[axis] || other.upper[axis] < lower[axis])
                    return false;
            return true;
        }
    };

    template <int dim>
    struct LeafLocation
    {
        DyadicNodeKey<dim> key;
        int owner = -1;
        index local = -1;
    };

    struct TreeQueryCounters
    {
        uint64_t routeNodeVisits = 0, localNodeVisits = 0, servedQueries = 0;
        Setup::ExchangeCounters exchange;
        uint64_t probes = 0, remoteProbes = 0, peakPending = 0, peakReceived = 0;
        double contactSeconds = 0;
    };

    struct TreePredicateQueryCounters
    {
        TreeQueryCounters tree;
        uint64_t rankPredicateTests = 0, localPredicateTests = 0;
        uint64_t emittedRanks = 0, emittedLeaves = 0;
    };

    template <int dim>
    struct LeafQueryResult
    {
        Runtime::Array<LeafLocation<dim>> leaves;
        std::shared_ptr<const void> sourcePublication;
        uint64_t generation = 0;
        TreeQueryCounters counters;
        /// Separate directory fanout from the variable-size answer payload.
        Setup::ExchangeCounters requests, replies, controls;
        uint64_t rounds = 0, peakQueuedBytes = 0;
        uint64_t localOnly = 0;
    };

    /// Sources for each destination row: one for retained/refined cells,
    /// all immediate children for a coarsened cell. This describes geometry;
    /// it does not prescribe numerical prolongation or restriction.
    template <int dim>
    struct TreeCellProvenance
    {
        Runtime::Array<LeafLocation<dim>> sources;
        std::shared_ptr<const void> sourcePublication;
        uint64_t sourceGeneration = 0;
    };

    template <int dim>
    struct FaceNeighborQuery
    {
        DyadicNodeKey<dim> node;
        unsigned axis = 0;
        bool upper = false;
    };

    struct BalanceCounters
    {
        BalanceMode mode = BalanceMode::Face;
        unsigned rounds = 0;
        uint64_t localRefinements = 0;
        uint64_t peakLocalLeaves = 0;
        TreeQueryCounters queries;
        Setup::ExchangeCounters migration;
        std::vector<ConstructionRound> constructionRounds;
    };

    template <int dim>
    class DistributedDyadicTree;

    /// Transient face incidence from a completed balance pass. Row identity
    /// includes the oriented side, so opposite periodic images stay distinct.
    template <int dim>
    class LeafFaceContacts
    {
        friend class DistributedDyadicTree<dim>;
        friend class LeafContacts;
        friend class Cartesian::CartesianSpaceBatch;
        struct Side
        {
            std::array<LeafLocation<dim>, 1u << (dim - 1)> neighbors;
            unsigned count = 0;
        };
        std::vector<Side> _sides;
        std::shared_ptr<const void> _publication;
        unsigned _periodicMask = 0;

    public:
        // All balance modes include the same positive-measure face relation.
        bool Matches(const DistributedDyadicTree<dim> &tree, unsigned periodicMask) const
        {
            return _publication.get() == tree.PublicationIdentity() && _periodicMask == periodicMask;
        }
        size_t SideCount() const { return _sides.size(); }
        const auto &operator[](size_t side) const { return _sides.at(side); }
    };

    /// Immutable owned-leaf publication. Each rank owns one contiguous curve
    /// interval (possibly empty). Only rank cut/count metadata is replicated.
    /// All preparation and batch methods are matching setup collectives on the
    /// supplied context; raw local reads and node algebra are noncollective.
    template <int dim>
    class DistributedDyadicTree
    {
        friend class LeafRepartition;
        friend class LeafContacts;
        friend class ConstructionBatch;
        friend class Cartesian::CartesianSpaceBatch;
        using Key = DyadicNodeKey<dim>;
        struct State
        {
            std::shared_ptr<Runtime::CommunicationContext> context;
            MPIInfo mpi;
            SfcCodec<dim> codec;
            uint64_t generation;
            Runtime::Array<uint32_t> leaves;
            Runtime::Array<uint32_t>::ReadLease pin;
            // Pin the immutable table for this publication. Rebuilding the
            // view per node would serialize workers on the buffer lock.
            GeometryRows<uint32_t, dim + 1> keys;
            // The host tree importer also accepts caller-owned pitched tables.
            // They keep the caller's pin and never become a numerical mesh view.
            Runtime::ArrayView<const uint32_t, Runtime::AccessBoundsChecks, Runtime::FixedRows<dim + 1>> imported;
            index Count() const { return keys.RowCount() + imported.RowCount(); }
            std::vector<uint64_t> starts;
            std::vector<std::array<uint64_t, 3>> rankExtents;
            std::optional<SfcPartition> directory;

            State(std::shared_ptr<Runtime::CommunicationContext> ctx, SfcCodec<dim> curve,
                  uint64_t epoch, Runtime::Array<uint32_t> owned)
                : context(std::move(ctx)), mpi(context->Communicator()), codec(curve),
                  generation(epoch), leaves(std::move(owned)), pin(leaves.Read())
            {
                if (leaves.Name().empty())
                    leaves.SetName("Geom/DyadicTree/ownedLeafKeys", DNDS_ALLOCATION_SITE());
                if (pin.Layout().Stride() == dim + 1)
                    keys = ReadGeometryRows<dim + 1>(pin);
                else
                    imported = pin.View<Runtime::FixedRows<dim + 1>>();
            }
        };
        std::shared_ptr<const State> _state;
        explicit DistributedDyadicTree(std::shared_ptr<const State> state) : _state(std::move(state)) {}

        static Key KeyAt(const State &state, index row)
        {
            const auto *values = state.keys.data ? state.keys.Row(row) : state.imported.Row(row);
            Key key;
            for (int axis = 0; axis < dim; ++axis)
                key.anchor[axis] = values[axis];
            DNDS_check_throw_info(values[dim] <= state.codec.Topology().Height(), "invalid stored dyadic level");
            key.level = uint8_t(values[dim]);
            return key;
        }
        static bool Intersects(const LatticeBox<dim> &a, const LatticeBox<dim> &b)
        {
            return a.Intersects(b);
        }
        static bool Contains(const LatticeBox<dim> &outer, const LatticeBox<dim> &inner)
        {
            for (int axis = 0; axis < dim; ++axis)
                if (outer.lower[axis] > inner.lower[axis] || inner.upper[axis] > outer.upper[axis])
                    return false;
            return true;
        }
        void ValidateBox(const LatticeBox<dim> &box) const
        {
            for (int axis = 0; axis < dim; ++axis)
                DNDS_check_throw_info(box.lower[axis] <= box.upper[axis] &&
                                          box.upper[axis] <= Topology().LatticeSize(),
                                      "invalid closed lattice query box");
        }
        template <class MayIntersect, class Emit>
        void RouteFilteredBox(const Key &node, const LatticeBox<dim> &box, MayIntersect &mayIntersect,
                              Emit &emit, int &previousRank, TreeQueryCounters &counters) const
        {
            ++counters.routeNodeVisits;
            if (!Intersects(Bounds(node), box) || !mayIntersect(node))
                return;
            const auto interval = Codec().Interval(node);
            const int first = Directory().Owner(interval.begin), last = Directory().Owner(interval.end - 1);
            if (first == last)
            {
                if (previousRank != first)
                {
                    previousRank = first;
                    emit(first);
                }
                return;
            }
            // Curve order keeps owner ranks monotone, so deduplication needs
            // only the previous rank, without an O(P) bitmap per query.
            for (unsigned ordinal = 0; ordinal < Topology().ChildCount; ++ordinal)
                RouteFilteredBox(Topology().Child(node, Codec().GeometricChild(node, ordinal)), box, mayIntersect, emit, previousRank, counters);
        }
        void RouteBox(const Key &node, const LatticeBox<dim> &box, std::vector<int> &peers,
                      TreeQueryCounters &counters) const
        {
            auto accept = [](const Key &)
            { return true; };
            auto append = [&](int rank)
            { peers.push_back(rank); };
            int previousRank = peers.empty() ? -1 : peers.back();
            RouteFilteredBox(node, box, accept, append, previousRank, counters);
        }
        template <bool AcceptContainedSpan, class MayIntersect, class Emit>
        void SearchFilteredLocal(const Key &node, const LatticeBox<dim> &box, size_t first, size_t last,
                                 MayIntersect &mayIntersect, Emit &emit, TreeQueryCounters &counters) const
        {
            ++counters.localNodeVisits;
            if (first == last || !Intersects(Bounds(node), box) || !mayIntersect(node))
                return;
            if constexpr (AcceptContainedSpan)
                if (Contains(box, Bounds(node)))
                {
                    for (size_t row = first; row < last; ++row)
                        emit(index(row));
                    return;
                }
            // Small contiguous SFC ranges are cheaper to test directly than
            // decoding child orientations and binary-searching all siblings.
            if (last - first <= Topology().ChildCount * 2)
            {
                counters.localNodeVisits += last - first;
                for (size_t row = first; row < last; ++row)
                    if (Intersects(Bounds(OwnedNode(index(row))), box) && mayIntersect(OwnedNode(index(row))))
                        emit(index(row));
                return;
            }
            // Each occupied child is a contiguous span in either SFC. Its
            // first local descendant supplies the geometric anchor even if
            // another rank owns the beginning of the child interval.
            const unsigned bits = Topology().Height() - unsigned(node.level) - 1;
            const auto mask = ~uint32_t((uint64_t(1) << bits) - 1);
            const auto suffix = (uint64_t(1) << (dim * bits)) - 1;
            while (first < last)
            {
                auto child = OwnedNode(index(first));
                child.level = uint8_t(node.level + 1);
                for (auto &coordinate : child.anchor)
                    coordinate &= mask;
                const uint64_t end = (_state->starts[first] | suffix) + 1;
                const auto upper = std::lower_bound(_state->starts.begin() + first + 1, _state->starts.begin() + last, end);
                const auto next = size_t(upper - _state->starts.begin());
                SearchFilteredLocal<AcceptContainedSpan>(child, box, first, next, mayIntersect, emit, counters);
                first = next;
            }
        }
        template <class Emit>
        void SearchLocal(const Key &node, const LatticeBox<dim> &box, size_t first, size_t last,
                         Emit &emit, TreeQueryCounters &counters) const
        {
            auto accept = [](const Key &)
            { return true; };
            SearchFilteredLocal<true>(node, box, first, last, accept, emit, counters);
        }

        // FromOwnedArray proves that the sorted spans tile the rank interval.
        index LocateOwnedCode(uint64_t code) const
        {
            DNDS_check_throw_info(Directory().RankInterval(Rank()).Contains(code), "point routed outside owned interval");
            const auto found = std::upper_bound(_state->starts.begin(), _state->starts.end(), code);
            DNDS_check_throw_info(found != _state->starts.begin(), "point routed to an owner without its leaf");
            return index(found - _state->starts.begin() - 1);
        }

        std::vector<uint8_t> FindContacts(BalanceMode mode, unsigned periodicMask, size_t budget,
                                          TreeQueryCounters &counters, OptionalRef<LeafFaceContacts<dim>> faces) const;

        template <class Emit>
        void VisitQuery(const LatticeBox<dim> &box, bool points, Emit &emit, TreeQueryCounters &counters) const
        {
            ++counters.servedQueries;
            if (!points)
                return SearchLocal(Topology().Root(), box, 0, _state->starts.size(), emit, counters);
            std::array<uint32_t, dim> point{};
            for (int axis = 0; axis < dim; ++axis)
                point[axis] = uint32_t(box.lower[axis]);
            emit(LocateOwnedCode(Codec().Encode(point)));
        }

        LeafQueryResult<dim> Query(const std::vector<LatticeBox<dim>> &boxes, bool points,
                                   size_t requestBytes = 8u << 20, size_t replyBytes = 8u << 20) const
        {
            constexpr size_t width = 2 * dim + 2, hitWords = dim + 2;
            using Packet = std::pair<int, std::array<uint64_t, width>>;
            const auto &context = Context();
            Setup::AgreeControl(context, std::array<uint64_t, 5>{dim, Generation(), points, requestBytes, replyBytes});
            context->Preflight(replyBytes / 8 >= hitWords + 1, "tree reply cannot carry one leaf");
            const size_t chunk = points ? 1 : std::min<size_t>(32, (replyBytes / 8 - 1) / hitWords);
            LeafQueryResult<dim> result;
            result.sourcePublication = _state;
            result.generation = Generation();
            Setup::RoundCounters stats;
            std::vector<std::vector<LeafLocation<dim>>> rows;
            context->LocalStage([&]
                                { rows.resize(boxes.size()); });
            // Bound the peer queue even when every box touches the entire
            // communicator. Processing local hits never requires a packet.
            struct Batch
            {
                TreeQueryCounters counts;
                uint64_t localOnly = 0;
                std::vector<std::pair<int, size_t>> remote;
            };
            std::vector<Batch> batches;
            size_t first = 0, part = 0, offset = 0;
            std::vector<Packet> resume;
            const auto next = [&]() -> std::optional<Packet>
            {
                if (!resume.empty())
                {
                    auto packet = resume.back();
                    resume.pop_back();
                    return packet;
                }
                for (;;)
                {
                    while (part < batches.size())
                    {
                        auto &remote = batches[part].remote;
                        if (offset < remote.size())
                        {
                            const auto [peer, q] = remote[offset++];
                            Packet packet{peer, {}};
                            std::copy_n(boxes[q].lower.begin(), dim, packet.second.begin());
                            std::copy_n(boxes[q].upper.begin(), dim, packet.second.begin() + dim);
                            packet.second[2 * dim] = q;
                            return packet;
                        }
                        ++part;
                        offset = 0;
                    }
                    if (first == boxes.size())
                        return {};
                    const size_t count = std::min(boxes.size() - first, std::max<size_t>(1, requestBytes / sizeof(Packet) / Size()));
                    const int parts = int(std::min<size_t>(OMP::DistributedThreads(), 1 + count / 2048));
                    batches.clear();
                    batches.resize(parts);
                    OMP::ForSetupRowsWithThreads(0, parts, parts, [&](index worker)
                                                 {
                        auto &batch=batches[worker];
                        std::vector<int> peers;
                        for(size_t q=first+count*worker/parts;q<first+count*(worker+1)/parts;++q)
                        {
                            const auto &box=boxes[q];
                            ValidateBox(box);
                            peers.clear();
                            if(points)
                            {
                                std::array<uint32_t,dim> point{};
                                for(int d=0;d<dim;++d)
                                {
                                    DNDS_check_throw_info(box.lower[d]<Topology().LatticeSize(),"point outside half-open root");
                                    point[d]=uint32_t(box.lower[d]);
                                }
                                peers.push_back(Directory().Owner(Codec().Encode(point)));
                            }
                            else RouteBox(Topology().Root(),box,peers,batch.counts);
                            batch.localOnly+=peers.size()==1 && peers.front()==Rank();
                            for(int peer:peers)
                            {
                                if(peer!=Rank())batch.remote.emplace_back(peer,q);
                                else
                                {
                                    auto emit=[&](index row){rows[q].push_back({OwnedNode(row),peer,row});};
                                    VisitQuery(box,points,emit,batch.counts);
                                }
                            }
                        } });
                    for (const auto &batch : batches)
                    {
                        result.localOnly += batch.localOnly;
                        result.counters.localNodeVisits += batch.counts.localNodeVisits;
                        result.counters.routeNodeVisits += batch.counts.routeNodeVisits;
                        result.counters.servedQueries += batch.counts.servedQueries;
                    }
                    first += count;
                    part = 0;
                }
            };
            Setup::PullRows<width>(context, requestBytes, replyBytes, 1 + chunk * hitWords, next, [&](const uint64_t *p, std::vector<uint64_t> &reply)
                                   {
                    LatticeBox<dim> box;
                    std::copy_n(p,dim,box.lower.begin());
                    std::copy_n(p+dim,dim,box.upper.begin());
                    ValidateBox(box);
                    const auto firstRow=p[2*dim+1];
                    reply.push_back(0);
                    auto emit=[&](index row){
                        if(reply[0])return;
                        if(reply.size()==1+chunk*hitWords)
                        {
                            reply[0]=uint64_t(row);
                            return;
                        }
                        const auto key=OwnedNode(row);
                        reply.push_back(uint64_t(row));
                        reply.push_back(key.level);
                        reply.insert(reply.end(),key.anchor.begin(),key.anchor.end());
                    };
                    if(points)VisitQuery(box,true,emit,result.counters);
                    else
                    {
                        DNDS_check_throw_info(firstRow<=_state->starts.size(),"tree continuation outside owner range");
                        auto keep=[&](const Key &){return !reply[0];};
                        ++result.counters.servedQueries;
                        SearchFilteredLocal<false>(Topology().Root(),box,firstRow,_state->starts.size(),keep,emit,result.counters);
                    } }, [&](int peer, const auto &request, auto reply)
                                   {
                    DNDS_check_throw_info(reply.size() && (reply.size()-1)%hitWords==0 &&
                        (!points || (reply.size()==hitWords+1 && !reply[0])),"incomplete tree response");
                    auto &output=rows.at(request[2*dim]);
                    for(size_t j=1;j<reply.size();j+=hitWords)
                    {
                        DNDS_check_throw_info(reply[j]<_state->rankExtents[peer][2] && reply[j+1]<=Topology().Height(),"invalid tree owner row");
                        Key key;
                        key.level=uint8_t(reply[j+1]);
                        for(int axis=0;axis<dim;++axis)
                        {
                            DNDS_check_throw_info(reply[j+2+axis]<Topology().LatticeSize(),"invalid reply coordinate");
                            key.anchor[axis]=uint32_t(reply[j+2+axis]);
                        }
                        Topology().Validate(key);
                        output.push_back({key,peer,index(reply[j])});
                    }
                    if(reply[0])
                    {
                        DNDS_check_throw_info(reply[0]>request.back(),"tree continuation did not advance");
                        resume.push_back({peer,request});
                        resume.back().second.back()=reply[0];
                    } }, stats);
            result.requests = stats.requests;
            result.replies = stats.replies;
            result.controls = stats.controls;
            result.rounds = stats.rounds;
            result.peakQueuedBytes = std::max(stats.peakQueuedBytes, stats.peakReplyBytes);
            result.counters.exchange += stats.requests;
            result.counters.exchange += stats.replies;
            result.counters.exchange += stats.controls;
            context->LocalStage([&]
                                { result.leaves = Runtime::BuildArrayRows<LeafLocation<dim>>(rows.size(), [&](size_t i)
                                                                                             { return rows[i].size(); }, [&](size_t i, auto dst)
                                                                                             {
                        auto &hits=rows[i];
                        std::sort(hits.begin(),hits.end(),[](const auto &a,const auto &b){
                            return std::tie(a.owner,a.local)<std::tie(b.owner,b.local);
                        });
                        std::copy(hits.begin(),hits.end(),dst.begin()); }); });
            return result;
        }

        // Both initial import and a grouped recut validate the actual
        // received keys locally. Only the source of rank metadata differs.
        static std::shared_ptr<State> PrepareOwned(std::shared_ptr<Runtime::CommunicationContext> context,
                                                   SfcCodec<dim> codec, Runtime::Array<uint32_t> owned,
                                                   uint64_t generation)
        {
            DNDS_check_throw_info(owned.GetDevice() == Runtime::Device::Host() &&
                                      owned.Layout().Kind() == Runtime::RowLayoutKind::Table && owned.Layout().Width() == dim + 1,
                                  "tree keys require a host table with anchor/level columns");
            auto state = std::make_shared<State>(std::move(context), codec, generation, std::move(owned));
            state->starts.reserve(size_t(state->Count()));
            uint64_t previousEnd = 0;
            for (index row = 0; row < state->Count(); ++row)
            {
                const auto interval = codec.Interval(KeyAt(*state, row));
                DNDS_check_throw_info(!row || interval.begin == previousEnd, "owned leaves must be sorted and tile a contiguous curve interval");
                state->starts.push_back(interval.begin);
                previousEnd = interval.end;
            }
            return state;
        }

        static std::array<uint64_t, 3> OwnedExtent(const State &state)
        {
            const auto count = state.Count();
            const uint64_t first = count ? state.starts.front() : 0;
            const uint64_t end = count ? state.codec.Interval(KeyAt(state, count - 1)).end : 0;
            return {first, end, uint64_t(count)};
        }

        static void PrepareDirectory(State &state)
        {
            DNDS_check_throw_info(state.rankExtents.size() == size_t(state.mpi.size) &&
                                      state.rankExtents[size_t(state.mpi.rank)] == OwnedExtent(state),
                                  "owned keys differ from rank leaf interval");
            std::vector<uint64_t> cuts(size_t(state.mpi.size) + 1, 0);
            uint64_t next = 0;
            for (int rank = 0; rank < state.mpi.size; ++rank)
            {
                cuts[size_t(rank)] = next;
                const auto &extent = state.rankExtents[size_t(rank)];
                if (extent[2])
                {
                    DNDS_check_throw_info(extent[0] == next && extent[1] > next, "rank leaf intervals have a gap, overlap or wrong order");
                    next = extent[1];
                }
            }
            cuts.back() = next;
            state.directory.emplace(std::move(cuts), state.codec.Topology().RootEnd());
        }

        /// Expand marked parents in curve order. Each child retains its
        /// parent's owner and all rank intervals remain unchanged.
        template <class Emit>
        void VisitRefined(const std::vector<uint8_t> &selected, Emit emit) const
        {
            for (index row = 0; row < OwnedCount(); ++row)
            {
                const auto node = OwnedNode(row);
                if (selected[size_t(row)])
                    for (unsigned ordinal = 0; ordinal < Topology().ChildCount; ++ordinal)
                        emit(Topology().Child(node, Codec().GeometricChild(node, ordinal)), row);
                else
                    emit(node, row);
            }
        }

    public:
        static DistributedDyadicTree FromOwnedArray(std::shared_ptr<Runtime::CommunicationContext> context,
                                                    unsigned height, SfcOrdering ordering,
                                                    Runtime::Array<uint32_t> owned, uint64_t generation = 1)
        {
            DNDS_check_throw_info(context, "distributed tree requires a communication context");
            std::shared_ptr<State> state;
            context->LocalStage([&]
                                { state = PrepareOwned(context, SfcCodec<dim>(height, ordering), std::move(owned), generation); });
            Setup::AgreeControl(context, std::array<uint64_t, 4>{dim, height, uint64_t(ordering), generation});
            state->rankExtents = Setup::GatherRankMetadata(context, OwnedExtent(*state));
            context->LocalStage([&]
                                { PrepareDirectory(*state); });
            return DistributedDyadicTree(std::move(state));
        }

        static DistributedDyadicTree FromOwned(std::shared_ptr<Runtime::CommunicationContext> context,
                                               unsigned height, SfcOrdering ordering,
                                               const std::vector<Key> &owned, uint64_t generation = 1)
        {
            DNDS_check_throw_info(context, "distributed tree requires a communication context");
            Runtime::Array<uint32_t> values;
            context->LocalStage([&]
                                {
                const SfcCodec<dim> codec(height, ordering);
                values = Runtime::BuildArrayRows<uint32_t>(owned.size(), [](size_t) { return dim + 1; },
                    [&](size_t row, auto output)
                    {
                        codec.Topology().Validate(owned[row]);
                        std::copy(owned[row].anchor.begin(), owned[row].anchor.end(), output.begin());
                        output[dim] = owned[row].level;
                    }, dim + 1); });
            return FromOwnedArray(std::move(context), height, ordering, std::move(values), generation);
        }

        static DistributedDyadicTree Uniform(std::shared_ptr<Runtime::CommunicationContext> context,
                                             unsigned height, unsigned level, SfcOrdering ordering)
        {
            DNDS_check_throw_info(context, "distributed tree requires a context");
            const MPIInfo mpi(context->Communicator());
            std::vector<Key> owned;
            context->LocalStage([&]
                                {
                const SfcCodec<dim> codec(height, ordering);
                DNDS_check_throw_info(level <= height, "uniform tree level exceeds maximum depth");
                const uint64_t count = uint64_t(1) << (dim * level);
                const uint64_t quotient = count / uint64_t(mpi.size), remainder = count % uint64_t(mpi.size);
                const uint64_t local = quotient + (uint64_t(mpi.rank) < remainder);
                const uint64_t first = uint64_t(mpi.rank) * quotient + std::min(uint64_t(mpi.rank), remainder);
                DNDS_check_throw_info(local <= uint64_t(INT64_MAX), "uniform local leaf count exceeds index range");
                owned.reserve(size_t(local));
                for (uint64_t offset = 0; offset < local; ++offset)
                    owned.push_back(codec.NodeAt((first + offset) << (dim * (height - level)), level)); });
            return FromOwned(std::move(context), height, ordering, owned);
        }

        /// Refine selected owned leaves by one level. The caller subsequently
        /// prepares any required 2:1 closure; this operation never publishes a
        /// Cartesian/FV mesh. Source rows stay valid in the retained old tree.
        DistributedDyadicTree RefineOwned(const std::vector<uint8_t> &selected,
                                          TreeCellProvenance<dim> *provenance = nullptr) const
        {
            Setup::AgreeControl(Context(), std::array<uint64_t, 3>{dim, Generation(), 3});
            uint64_t localCount = 0;
            Context()->LocalStage([&]
                                  {
                DNDS_check_throw_info(selected.size() == size_t(OwnedCount()), "refinement mask differs from owned tree extent");
                for (index row = 0; row < OwnedCount(); ++row)
                {
                    DNDS_check_throw_info(selected[size_t(row)] <= 1, "refinement mask is not boolean");
                    if (selected[size_t(row)])
                    {
                        DNDS_check_throw_info(OwnedNode(row).level < Topology().Height(), "refinement exceeds tree depth");
                        ++localCount;
                    }
                }
                DNDS_check_throw_info(Generation() < UINT64_MAX, "tree generation overflow"); });
            const auto globalCount = MPI::AllreduceValue<MPI::Reduction::Sum>(localCount, Context()->Communicator());
            std::vector<Key> owned;
            TreeCellProvenance<dim> prepared;
            Context()->LocalStage([&]
                                  {
                const auto count = CheckedSize::Add(size_t(OwnedCount()),
                    CheckedSize::Multiply(size_t(localCount), size_t(Topology().ChildCount - 1)));
                std::vector<index> sources;
                if (globalCount) owned.reserve(count);
                if (provenance) sources.reserve(count);
                VisitRefined(selected, [&](const auto &node, index row)
                             {
                    if (globalCount) owned.push_back(node);
                    if (provenance) sources.push_back(row); });
                if (provenance)
                {
                    prepared.sources = Runtime::BuildArrayRows<LeafLocation<dim>>(sources.size(), [](size_t) { return 1; },
                        [&](size_t row, auto output) { output[0] = {OwnedNode(sources[row]), Rank(), sources[row]}; }, 1);
                    prepared.sourcePublication = _state;
                    prepared.sourceGeneration = Generation();
                } });
            auto next = globalCount ? FromOwned(Context(), Topology().Height(), Codec().Ordering(), owned, Generation() + 1) : *this;
            if (provenance)
                *provenance = std::move(prepared);
            return next;
        }

        /// Coarsen a family only if every immediate child is an eligible leaf.
        /// Siblings may be on different ranks; the owner of the parent's first
        /// curve code coordinates at most 2^dim records per candidate family.
        /// Numerical/size/BC eligibility is the caller's boolean certificate.
        DistributedDyadicTree CoarsenOwned(const std::vector<uint8_t> &eligible,
                                           TreeCellProvenance<dim> *provenance = nullptr,
                                           Setup::ExchangeCounters *exchange = nullptr) const
        {
            Setup::AgreeControl(Context(), std::array<uint64_t, 3>{dim, Generation(), 4});
            using Record = std::array<uint64_t, dim + 4>;
            struct Family
            {
                std::array<LeafLocation<dim>, 1u << dim> children{};
                unsigned count = 0;
            };
            std::vector<Record> records;
            std::vector<std::vector<index>> destinations;
            Context()->LocalStage([&]
                                  {
                DNDS_check_throw_info(eligible.size() == size_t(OwnedCount()), "coarsening mask differs from owned tree extent");
                DNDS_check_throw_info(Generation() < UINT64_MAX, "tree generation overflow");
                destinations.resize(size_t(Size()));
                for (index row = 0; row < OwnedCount(); ++row)
                {
                    DNDS_check_throw_info(eligible[size_t(row)] <= 1, "coarsening mask is not boolean");
                    if (!eligible[size_t(row)]) continue;
                    const auto node = OwnedNode(row);
                    const auto parent = Topology().Parent(node);
                    DNDS_check_throw_info(parent, "root cannot be coarsened");
                    Record record{};
                    record[0] = Generation(); record[1] = uint64_t(row); record[2] = parent->level;
                    for (int axis = 0; axis < dim; ++axis) record[3 + axis] = parent->anchor[axis];
                    record[3 + dim] = Topology().GeometricOctant(node);
                    destinations[size_t(Directory().Owner(Codec().Interval(*parent).begin))].push_back(index(records.size()));
                    records.push_back(record);
                } });
            const auto received = Setup::ExchangeRecords(Context(), records, destinations);
            std::map<Key, Family> families;
            std::vector<std::array<uint64_t, 3>> replies;
            std::vector<std::vector<index>> replyDestinations;
            uint64_t accepted = 0;
            Context()->LocalStage([&]
                                  {
                const auto read = received.rows.Read();
                const auto rows = ReadGeometryRows<dim + 4>(read);
                for (int origin = 0; origin < Size(); ++origin)
                    for (index row = received.sourceOffsets[size_t(origin)]; row < received.sourceOffsets[size_t(origin) + 1]; ++row)
                    {
                        const auto record = rows[row];
                        DNDS_check_throw_info(record[0] == Generation() && record[1] < _state->rankExtents[size_t(origin)][2] &&
                            record[2] < Topology().Height() && record[3 + dim] < Topology().ChildCount, "invalid coarsening request");
                        Key parent;
                        parent.level = uint8_t(record[2]);
                        for (int axis = 0; axis < dim; ++axis)
                        {
                            DNDS_check_throw_info(record[3 + axis] < Topology().LatticeSize(), "invalid coarsening anchor");
                            parent.anchor[axis] = uint32_t(record[3 + axis]);
                        }
                        Topology().Validate(parent);
                        DNDS_check_throw_info(Directory().Owner(Codec().Interval(parent).begin) == Rank(), "coarsening family routed to wrong rank");
                        auto &family = families[parent];
                        const auto octant = unsigned(record[3 + dim]);
                        DNDS_check_throw_info(family.children[octant].owner == -1, "duplicate coarsening child");
                        family.children[octant] = {Topology().Child(parent, octant), origin, index(record[1])};
                        ++family.count;
                    }
                replyDestinations.resize(size_t(Size()));
                for (const auto &entry : families)
                {
                    const bool complete = entry.second.count == Topology().ChildCount;
                    accepted += complete;
                    for (unsigned octant = 0; octant < Topology().ChildCount; ++octant)
                    {
                        const auto &child = entry.second.children[octant];
                        if (child.owner < 0) continue;
                        // Keep=1, replace first curve child by parent=2, remove=3.
                        const uint64_t decision = complete ? (Codec().CurveChild(entry.first, octant) == 0 ? 2 : 3) : 1;
                        replyDestinations[size_t(child.owner)].push_back(index(replies.size()));
                        replies.push_back({Generation(), uint64_t(child.local), decision});
                    }
                } });
            const auto decisions = Setup::ExchangeRecords(Context(), replies, replyDestinations);
            std::vector<uint8_t> action;
            Context()->LocalStage([&]
                                  {
                action.assign(size_t(OwnedCount()), 0);
                const auto read = decisions.rows.Read();
                const auto rows = ReadGeometryRows<3>(read);
                for (index row = 0; row < decisions.rows.RowCount(); ++row)
                {
                    const auto decision = rows[row];
                    DNDS_check_throw_info(decision[0] == Generation() && decision[1] < uint64_t(OwnedCount()) &&
                        eligible[size_t(decision[1])] && !action[size_t(decision[1])] && decision[2] >= 1 && decision[2] <= 3,
                        "unexpected coarsening decision");
                    action[size_t(decision[1])] = uint8_t(decision[2]);
                }
                for (index row = 0; row < OwnedCount(); ++row)
                    DNDS_check_throw_info(!eligible[size_t(row)] || action[size_t(row)], "missing coarsening decision"); });
            const auto global = MPI::AllreduceValue<MPI::Reduction::Sum>(accepted, Context()->Communicator());
            std::vector<Key> owned;
            TreeCellProvenance<dim> prepared;
            Context()->LocalStage([&]
                                  {
                if (global) owned.reserve(size_t(OwnedCount()));
                std::vector<size_t> lengths, offsets{0};
                std::vector<LeafLocation<dim>> sources;
                if (provenance) { lengths.reserve(size_t(OwnedCount())); sources.reserve(size_t(OwnedCount())); }
                for (index row = 0; row < OwnedCount(); ++row)
                {
                    if (action[size_t(row)] == 3) continue;
                    const auto node = OwnedNode(row);
                    if (action[size_t(row)] == 2)
                    {
                        const auto parent = *Topology().Parent(node);
                        owned.push_back(parent);
                        if (provenance)
                        {
                            const auto &family = families.at(parent);
                            lengths.push_back(Topology().ChildCount);
                            sources.insert(sources.end(), family.children.begin(), family.children.end());
                        }
                    }
                    else
                    {
                        if (global) owned.push_back(node);
                        if (provenance) { lengths.push_back(1); sources.push_back({node, Rank(), row}); }
                    }
                }
                if (provenance)
                {
                    for (auto length : lengths) offsets.push_back(offsets.back() + length);
                    prepared.sources = Runtime::BuildArrayRows<LeafLocation<dim>>(lengths.size(),
                        [&](size_t row) { return lengths[row]; },
                        [&](size_t row, auto output) { std::copy_n(sources.begin() + offsets[row], lengths[row], output.begin()); });
                    prepared.sourcePublication = _state;
                    prepared.sourceGeneration = Generation();
                } });
            auto next = global ? FromOwned(Context(), Topology().Height(), Codec().Ordering(), owned, Generation() + 1) : *this;
            if (provenance)
                *provenance = std::move(prepared);
            if (exchange)
            {
                *exchange += received.counters;
                *exchange += decisions.counters;
            }
            return next;
        }

        /// One candidate per cut on the rank straddling the target. Supply
        /// totals in this tree's rank order, including empty ranks. The
        /// coordinator takes the minimum of corresponding candidate edges.
        std::vector<uint64_t> LocalCutCandidates(const WeightedPrefix &weights, const std::vector<double> &rankWeights) const
        {
            const auto &prefix = weights._prefix;
            DNDS_check_throw_info(prefix.size() == size_t(OwnedCount()) + 1 && rankWeights.size() == size_t(Size()) &&
                                      rankWeights[size_t(Rank())] == weights.Total(),
                                  "tree weight prefix belongs to another partition");
            std::vector<double> rankPrefix(size_t(Size()) + 1, 0);
            for (int rank = 0; rank < Size(); ++rank)
            {
                rankPrefix[size_t(rank) + 1] = rankPrefix[size_t(rank)] + rankWeights[size_t(rank)];
                DNDS_check_throw_info(std::isfinite(rankPrefix[size_t(rank) + 1]) &&
                                          (!rankWeights[size_t(rank)] || rankPrefix[size_t(rank) + 1] > rankPrefix[size_t(rank)]),
                                      "invalid global tree weight sum");
            }
            DNDS_check_throw_info(rankPrefix.back() > 0, "tree partition has no positive work");
            std::vector<uint64_t> cuts(size_t(Size()) + 1, Topology().RootEnd());
            cuts.front() = 0;
            for (int cut = 1; cut < Size(); ++cut)
            {
                const long double target = static_cast<long double>(rankPrefix.back()) * cut / Size();
                if (target >= rankPrefix[size_t(Rank())] && target < rankPrefix[size_t(Rank()) + 1])
                {
                    // Midpoint ties go to the earlier prefix, including
                    // when a candidate lies on a rank boundary.
                    const auto local = target - rankPrefix[size_t(Rank())];
                    const auto found = std::lower_bound(prefix.begin(), prefix.end(), local);
                    auto row = std::min(prefix.size() - 1, size_t(found - prefix.begin()));
                    if (weights._rule == CutRule::NearestPrefix && row && local - prefix[row - 1] <= prefix[row] - local)
                        --row;
                    cuts[size_t(cut)] = row < _state->starts.size() ? _state->starts[row] : Directory().RankInterval(Rank()).end;
                }
            }
            return cuts;
        }

        /// Positive indivisible leaf weights. Every cut is an actual leaf edge;
        /// one heavy leaf can make a requested load target infeasible. The
        /// returned cuts do not claim that an arbitrary target was achieved.
        std::vector<uint64_t> WeightedCuts(const std::vector<double> &weights, CutRule rule = CutRule::FirstCrossing) const
        {
            Setup::AgreeControl(Context(), std::array<uint64_t, 4>{dim, Generation(), 5, uint64_t(rule)});
            std::optional<WeightedPrefix> prefix;
            std::vector<double> rankWeights;
            Context()->LocalStage([&]
                                  {
                prefix.emplace(OwnedCount(), weights, rule);
                rankWeights.resize(size_t(Size())); });
            const double weight = prefix->Total();
            DNDS_check_throw_info(MPI::Allgather(&weight, 1, MPI_DOUBLE, rankWeights.data(), 1, MPI_DOUBLE,
                                                 Context()->Communicator()) == MPI_SUCCESS,
                                  "tree rank weight exchange failed");
            std::vector<uint64_t> cuts;
            Context()->LocalStage([&]
                                  { cuts = LocalCutCandidates(*prefix, rankWeights); });
            MPI::AllreduceInPlace<MPI::Reduction::Min>(MPI::ContiguousView<uint64_t>{cuts.data(), cuts.size()}, Context()->Communicator());
            return cuts;
        }

        /// Prepare authoritative leaf migration through Runtime. On a changed
        /// partition the optional route maps old owned rows to the final rows,
        /// allowing companion Arrays to follow this exact distribution.
        DistributedDyadicTree Repartition(const std::vector<uint64_t> &cuts,
                                          std::optional<Runtime::RowTransferPlan> *migration = nullptr,
                                          Setup::ExchangeCounters *exchange = nullptr) const
        {
            Setup::AgreeControl(Context(), std::array<uint64_t, 3>{dim, Generation(), 6});
            std::optional<SfcPartition> partition;
            std::vector<uint64_t> lower, upper;
            Context()->LocalStage([&]
                                  {
                DNDS_check_throw_info(cuts.size() == size_t(Size()) + 1 && Generation() < UINT64_MAX, "invalid partition extent or generation");
                partition.emplace(cuts, Topology().RootEnd()); lower = cuts; upper = cuts; });
            MPI::AllreduceInPlace<MPI::Reduction::Min>(MPI::ContiguousView<uint64_t>{lower.data(), lower.size()}, Context()->Communicator());
            MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<uint64_t>{upper.data(), upper.size()}, Context()->Communicator());
            Context()->Preflight(lower == upper, "tree partition cuts differ between ranks");
            if (cuts == Directory().Cuts())
            {
                if (migration)
                    migration->reset();
                return *this;
            }
            std::vector<std::vector<index>> destinations;
            Setup::ExchangeCounters measured;
            Context()->LocalStage([&]
                                  {
                destinations.resize(size_t(Size()));
                for (index row = 0; row < OwnedCount(); ++row)
                {
                    const auto interval = Codec().Interval(OwnedNode(row));
                    const int owner = partition->Owner(interval.begin);
                    DNDS_check_throw_info(interval.end <= partition->RankInterval(owner).end, "SFC cut would split an indivisible leaf");
                    destinations[size_t(owner)].push_back(row);
                    measured.sentRows += owner != Rank();
                }
                measured.issuedRows = uint64_t(OwnedCount());
                measured.sentBytes = measured.sentRows * (dim + 1) * sizeof(uint32_t);
                measured.countMetadataBytes = 2 * uint64_t(Size()) * sizeof(index); });
            const auto route = Runtime::SparseBatchExchange::Build(Context(), OwnedCount(), std::move(destinations));
            auto destination = route.Exchange(OwnedKeys());
            measured.receivedRows = uint64_t(destination.RowCount() -
                                             (route.ReceiveOffsets()[size_t(Rank()) + 1] - route.ReceiveOffsets()[size_t(Rank())]));
            measured.receivedBytes = measured.receivedRows * (dim + 1) * sizeof(uint32_t);
            // Source-rank order is global curve order, and each sender retained
            // its local curve order. No extra destination permutation is needed.
            auto next = FromOwnedArray(Context(), Topology().Height(), Codec().Ordering(), std::move(destination), Generation() + 1);
            if (migration)
                *migration = route.Route();
            if (exchange)
                *exchange += measured;
            return next;
        }

        /// Positive-measure face neighbors, excluding self and edge/corner
        /// contacts. The source node may be virtual; the returned leaves are
        /// real members of this publication. Unbalanced input is permitted.
        LeafQueryResult<dim> FaceLeafNeighbors(const std::vector<FaceNeighborQuery<dim>> &queries) const
        {
            Setup::AgreeControl(Context(), std::array<uint64_t, 3>{dim, Generation(), 7});
            std::vector<LatticeBox<dim>> boxes;
            Context()->LocalStage([&]
                                  {
                boxes.reserve(queries.size());
                for (const auto &query : queries)
                {
                    DNDS_check_throw_info(query.axis < unsigned(dim), "invalid tree face axis");
                    auto box = Bounds(query.node);
                    const auto face = query.upper ? box.upper[query.axis] : box.lower[query.axis];
                    box.lower[query.axis] = box.upper[query.axis] = face;
                    boxes.push_back(box);
                } });
            auto candidates = IntersectBoxes(boxes);
            LeafQueryResult<dim> result;
            result.sourcePublication = _state;
            result.generation = Generation();
            result.counters = candidates.counters;
            Context()->LocalStage([&]
                                  {
                const auto read = candidates.leaves.Read();
                const auto candidateRows = ReadIncidenceRows(read);
                std::vector<size_t> counts(queries.size(), 0);
                auto accepted = [&](size_t row, const LeafLocation<dim> &neighbor)
                {
                    const auto &query = queries[row];
                    const auto box = Bounds(neighbor.key);
                    if ((query.upper ? box.lower[query.axis] : box.upper[query.axis]) != boxes[row].lower[query.axis]) return false;
                    for (unsigned axis = 0; axis < unsigned(dim); ++axis)
                        if (axis != query.axis && (box.lower[axis] >= boxes[row].upper[axis] || box.upper[axis] <= boxes[row].lower[axis])) return false;
                    return true;
                };
                for (size_t row = 0; row < queries.size(); ++row)
                    for (const auto &neighbor : candidateRows[index(row)]) counts[row] += accepted(row, neighbor);
                result.leaves = Runtime::BuildArrayRows<LeafLocation<dim>>(queries.size(),
                    [&](size_t row) { return counts[row]; },
                    [&](size_t row, auto output)
                    {
                        size_t slot = 0;
                        for (const auto &neighbor : candidateRows[index(row)])
                            if (accepted(row, neighbor)) output[slot++] = neighbor;
                    }); });
            return result;
        }

        /// Actual boundary neighbors by contact codimension. Source nodes may
        /// be virtual parents: contained descendants are excluded. Surface
        /// queries avoid traversing the entire interior of a virtual parent.
        LeafQueryResult<dim> BoundaryLeafNeighbors(const std::vector<Key> &nodes, BalanceMode mode) const
        {
            Setup::AgreeControl(Context(), std::array<uint64_t, 4>{dim, Generation(), 9, uint64_t(mode)});
            std::vector<LatticeBox<dim>> boxes;
            Context()->LocalStage([&]
                                  {
                DNDS_check_throw_info(unsigned(mode) >= 1 && unsigned(mode) <= 3, "invalid tree balance connectivity");
                boxes.reserve(CheckedSize::Multiply(nodes.size(), size_t(2 * dim)));
                for (const auto &node : nodes)
                    for (unsigned axis = 0; axis < unsigned(dim); ++axis)
                        for (bool upper : {false, true})
                        {
                            auto box = Bounds(node);
                            box.lower[axis] = box.upper[axis] = upper ? box.upper[axis] : box.lower[axis];
                            boxes.push_back(box);
                        } });
            auto candidates = IntersectBoxes(boxes);
            LeafQueryResult<dim> result;
            result.sourcePublication = _state;
            result.generation = Generation();
            result.counters = candidates.counters;
            Context()->LocalStage([&]
                                  {
                const auto read = candidates.leaves.Read();
                const auto candidateRows = ReadIncidenceRows(read);
                std::vector<std::map<Key, LeafLocation<dim>>> rows(nodes.size());
                for (size_t row = 0; row < nodes.size(); ++row)
                {
                    const auto source = Bounds(nodes[row]);
                    for (unsigned face = 0; face < 2u * dim; ++face)
                        for (const auto &neighbor : candidateRows[index(row * (2 * dim) + face)])
                        {
                            const auto target = Bounds(neighbor.key);
                            unsigned codimension = 0;
                            bool touching = true;
                            for (unsigned axis = 0; axis < unsigned(dim); ++axis)
                            {
                                const auto lower = std::max(source.lower[axis], target.lower[axis]);
                                const auto upper = std::min(source.upper[axis], target.upper[axis]);
                                touching = touching && lower <= upper;
                                codimension += lower == upper;
                            }
                            if (touching && codimension > 0 && codimension <= unsigned(mode))
                                rows[row].emplace(neighbor.key, neighbor);
                        }
                }
                result.leaves = Runtime::BuildArrayRows<LeafLocation<dim>>(rows.size(),
                    [&](size_t row) { return rows[row].size(); },
                    [&](size_t row, auto output)
                    {
                        size_t slot = 0;
                        for (const auto &[key, neighbor] : rows[row]) output[slot++] = neighbor;
                    }); });
            return result;
        }

        /// Collective validation over owned/requested boundary incidences.
        bool IsBalanced(BalanceMode mode, TreeQueryCounters *counters = nullptr, unsigned periodicMask = 0) const
        {
            TreeQueryCounters measured;
            const auto refine = FindContacts(mode, periodicMask, 65536, measured, nullptr);
            if (counters)
                *counters = measured;
            const bool valid = std::find(refine.begin(), refine.end(), uint8_t(1)) == refine.end();
            return MPI::AllreduceValue<MPI::Reduction::Min>(int(valid), Context()->Communicator()) != 0;
        }
        /// Complete 2:1 repair. Every round scans this rank's current
        /// leaves; the cost includes those full local scans. The round cap is
        /// an acceptance bound, never permission to publish a partial repair.
        DistributedDyadicTree Balance(unsigned maxRounds, BalanceCounters *counters = nullptr,
                                      bool redistributeRounds = false) const
        {
            return Balance(BalanceMode::Face, maxRounds, counters, redistributeRounds);
        }

        DistributedDyadicTree Balance(BalanceMode mode, unsigned maxRounds, BalanceCounters *counters = nullptr,
                                      bool redistributeRounds = false, unsigned periodicMask = 0,
                                      LeafFaceContacts<dim> *faces = nullptr, size_t probeBudget = 65536,
                                      const ConstructionPolicy &policy = {}) const
        {
            Setup::AgreeControl(Context(), std::array<uint64_t, 6>{dim, Generation(), 8, maxRounds, redistributeRounds, uint64_t(mode)});
            if (redistributeRounds)
                policy.Validate(*this);
            auto current = *this;
            BalanceCounters measured;
            measured.mode = mode;
            measured.peakLocalLeaves = uint64_t(current.OwnedCount());
            for (unsigned round = 0;; ++round)
            {
                LeafFaceContacts<dim> prepared;
                const auto refine = current.FindContacts(mode, periodicMask, probeBudget, measured.queries, faces ? OptionalRef(prepared) : OptionalRef<LeafFaceContacts<dim>>{});
                const auto changes = uint64_t(std::count(refine.begin(), refine.end(), uint8_t(1)));
                const auto globalChanges = MPI::AllreduceValue<MPI::Reduction::Sum>(changes, Context()->Communicator());
                if (!globalChanges)
                {
                    if (faces)
                        *faces = std::move(prepared);
                    if (counters)
                        *counters = measured;
                    return current;
                }
                Context()->Preflight(round < maxRounds, "tree balance did not converge within the declared round budget");
                measured.localRefinements += changes;
                ++measured.rounds;
                current = redistributeRounds ? ConstructionSplit(current, refine, policy, measured.migration, measured.constructionRounds) : current.RefineOwned(refine);
                measured.peakLocalLeaves = std::max(measured.peakLocalLeaves, uint64_t(current.OwnedCount()));
                if (redistributeRounds)
                    measured.peakLocalLeaves = std::max(measured.peakLocalLeaves, measured.constructionRounds.back().peak);
            }
        }

        const std::shared_ptr<Runtime::CommunicationContext> &Context() const { return _state->context; }
        const SfcCodec<dim> &Codec() const { return _state->codec; }
        const DyadicTopology<dim> &Topology() const { return Codec().Topology(); }
        const SfcPartition &Directory() const { return *_state->directory; }
        const Runtime::Array<uint32_t> &OwnedKeys() const { return _state->leaves; }
        index OwnedCount() const { return _state->Count(); }
        /// Published count in tree rank order, even for an empty interval.
        index RankLeafCount(int rank) const { return index(_state->rankExtents.at(size_t(rank))[2]); }
        int Rank() const { return _state->mpi.rank; }
        int Size() const { return _state->mpi.size; }
        uint64_t Generation() const { return _state->generation; }
        const void *PublicationIdentity() const { return _state.get(); }
        void ValidateFor(const LeafQueryResult<dim> &result) const
        {
            DNDS_check_throw_info(result.sourcePublication.get() == PublicationIdentity() && result.generation == Generation(),
                                  "tree query result belongs to a different publication");
        }
        Key OwnedNode(index row) const
        {
            DNDS_check_throw_info(row >= 0 && row < OwnedCount(), "tree local row outside owned range");
            return KeyAt(*_state, row);
        }
        LatticeBox<dim> Bounds(const Key &node) const
        {
            const auto side = Topology().Side(node);
            LatticeBox<dim> box;
            for (int axis = 0; axis < dim; ++axis)
            {
                box.lower[axis] = node.anchor[axis];
                box.upper[axis] = uint64_t(node.anchor[axis]) + side;
            }
            return box;
        }
        LeafQueryResult<dim> IntersectBoxes(const std::vector<LatticeBox<dim>> &boxes,
                                            size_t requestBytes = 8u << 20, size_t replyBytes = 8u << 20) const
        {
            return Query(boxes, false, requestBytes, replyBytes);
        }
        /// Raw noncollective query using the replicated SFC directory. The
        /// predicate must return false only when the represented closed node
        /// cannot meet the query; true means possible, not complete coverage.
        /// Emits each candidate rank once in increasing rank order. Callbacks
        /// are synchronous and must not enter communication. No leaf list or
        /// per-rank bitmap is allocated. Counters accumulate when supplied.
        template <class MayIntersect, class EmitRank>
        void VisitIntersectingRanks(const LatticeBox<dim> &box, MayIntersect &&mayIntersect, EmitRank &&emitRank,
                                    TreePredicateQueryCounters *counters = nullptr) const
        {
            DNDS_check_throw_info(_state, "tree predicate query requires a retained publication");
            const auto retained = *this;
            retained.ValidateBox(box);
            TreePredicateQueryCounters ignored;
            auto &measured = counters ? *counters : ignored;
            ++measured.tree.servedQueries;
            auto predicate = [&](const Key &node)
            {
                ++measured.rankPredicateTests;
                return bool(mayIntersect(node));
            };
            auto emit = [&](int rank)
            {
                ++measured.emittedRanks;
                emitRank(rank);
            };
            int previousRank = -1;
            retained.RouteFilteredBox(retained.Topology().Root(), box, predicate, emit, previousRank, measured.tree);
        }
        /// Raw noncollective query over actual owned SFC leaf spans. A box
        /// containing a subtree never bypasses the supplied predicate. Each
        /// emitted leaf satisfies the predicate itself; virtual ancestors may
        /// also be queried for conservative pruning. Small spans test actual
        /// leaves directly, so unused logical levels are never rasterized.
        /// Emits owned row indices once in SFC order and retains the source
        /// through callback execution. The predicate has the same conservative
        /// closed-node contract as VisitIntersectingRanks.
        template <class MayIntersect, class EmitLeaf>
        void VisitOwnedLeaves(const LatticeBox<dim> &box, MayIntersect &&mayIntersect, EmitLeaf &&emitLeaf,
                              TreePredicateQueryCounters *counters = nullptr) const
        {
            DNDS_check_throw_info(_state, "tree predicate query requires a retained publication");
            const auto retained = *this;
            retained.ValidateBox(box);
            TreePredicateQueryCounters ignored;
            auto &measured = counters ? *counters : ignored;
            ++measured.tree.servedQueries;
            auto predicate = [&](const Key &node)
            {
                ++measured.localPredicateTests;
                return bool(mayIntersect(node));
            };
            auto emit = [&](index row)
            {
                ++measured.emittedLeaves;
                emitLeaf(row);
            };
            retained.template SearchFilteredLocal<false>(retained.Topology().Root(), box, 0, retained._state->starts.size(),
                                                         predicate, emit, measured.tree);
        }
        LeafQueryResult<dim> LocateLeaves(const std::vector<std::array<uint32_t, dim>> &points) const
        {
            std::vector<LatticeBox<dim>> boxes;
            Context()->LocalStage([&]
                                  {
                boxes.resize(points.size());
                for (size_t row = 0; row < points.size(); ++row)
                    for (int axis = 0; axis < dim; ++axis)
                        boxes[row].lower[axis] = boxes[row].upper[axis] = points[row][axis]; });
            return Query(boxes, true);
        }
    };
}
