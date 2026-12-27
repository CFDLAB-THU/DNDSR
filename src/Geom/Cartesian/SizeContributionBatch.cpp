#include "SizeContributionBatch.hpp"
#include "Geom/Setup/MeshRecords.hpp"
#include "Geom/Setup/MeshCredits.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include <map>
#include <sstream>

namespace DNDS::Geom::Cartesian
{
    namespace
    {
        // Records are fixed-size so crediting queries also bounds replies.
        // One query yields at most 32 hits and one continuation.
        constexpr size_t words = 9, hits = 32, budget = 8u << 20;
        struct Record
        {
            int peer = -1;
            std::array<index, words> data{};
            static constexpr int width = words;
            void Pack(SpanView<index> dst) const { std::copy(data.begin(), data.end(), dst.begin()); }
            static Record Unpack(int peer, SpanView<const index> src)
            {
                Record r;
                r.peer = peer;
                std::copy(src.begin(), src.end(), r.data.begin());
                return r;
            }
        };
        enum : index
        {
            BoxQuery,
            LeafQuery,
            Hit,
            Continue,
            Minimum
        };
        inline index Encode(real x) { return index(SizeDetail::Bits(x)); }
        inline real Decode(index x) { return SizeDetail::Value(uint64_t(x)); }

        template <int dim>
        struct State
        {
            using Input = SizeContributionBatch::Input<dim>;
            using Key = DyadicTree::DyadicNodeKey<dim>;
            using Lattice = DyadicTree::LatticeBox<dim>;
            using Box = ElementsGeometry::QueryBox;
            const Input &in;
            RootQueryGeometry<dim> geometry;
            size_t cursor = 0, peer = 0;
            std::vector<int> peers;
            Lattice current;
            std::vector<Record> continuations;
            std::map<std::pair<int, index>, real> minima;
            typename std::map<std::pair<int, index>, real>::iterator minimum;
            explicit State(const Input &input) : in(input), geometry(input.root, input.tree.Topology().Height())
            {
                DNDS_check_throw_info(std::isfinite(in.backgroundCap) && in.backgroundCap > 0 &&
                                          (in.route == SizingRoute::Source || in.route == SizingRoute::BackgroundOwner),
                                      "invalid sizing input");
                in.caps.assign(size_t(in.tree.OwnedCount()), in.backgroundCap);
            }
            bool Accept(const Key &key, const Box &bounds, const Box &box) const
            {
                return geometry.Intersects(bounds, geometry.NormalizedCellBounds(key)) &&
                       (geometry.IsUnitFrame() || geometry.Intersects(box, geometry.CellBounds(key)));
            }
            void Reduce(const Lattice &lattice, const Box &bounds, const Box &box, real cap)
            {
                in.tree.VisitOwnedLeaves(lattice, [](const Key &)
                                         { return true; }, [&](index row)
                                         { if (Accept(in.tree.OwnedNode(row), bounds, box)) in.caps[size_t(row)] = std::min(in.caps[size_t(row)], cap); });
            }
            std::optional<Record> Next()
            {
                if (!continuations.empty())
                {
                    auto r = continuations.back();
                    continuations.pop_back();
                    return r;
                }
                while (peer == peers.size())
                {
                    if (cursor == in.owned.size())
                        return {};
                    peers.clear();
                    peer = 0;
                    const auto &s = in.owned[cursor++];
                    DNDS_check_throw_info(std::isfinite(s.cap) && s.cap > 0, "invalid distributed size cap");
                    s.support.Validate();
                    const auto bounds = geometry.NormalizedBounds(s.support);
                    const auto enclosure = geometry.NormalizedLatticeEnclosure(bounds, in.requireContained || s.requireContained);
                    if (!enclosure || s.cap >= in.backgroundCap)
                        continue;
                    current = *enclosure;
                    in.tree.VisitIntersectingRanks(current, [](const Key &)
                                                   { return true; }, [&](int target)
                                                   { if (target == in.tree.Rank()) Reduce(current, bounds, s.support, s.cap); else peers.push_back(target); });
                }
                Record r;
                r.peer = peers[peer++];
                const auto &s = in.owned[cursor - 1];
                if (in.route == SizingRoute::BackgroundOwner)
                {
                    r.data[0] = BoxQuery;
                    for (int d = 0; d < dim; ++d)
                    {
                        r.data[1 + d] = Encode(s.support.lower[d]);
                        r.data[1 + dim + d] = Encode(s.support.upper[d]);
                    }
                    r.data[1 + 2 * dim] = Encode(s.cap);
                }
                else
                {
                    r.data[0] = LeafQuery;
                    for (int d = 0; d < dim; ++d)
                    {
                        r.data[1 + d] = current.lower[d];
                        r.data[1 + dim + d] = current.upper[d];
                    }
                    r.data[1 + 2 * dim] = index(cursor - 1);
                }
                return r;
            }
            void Answer(const Record &r, std::vector<Record> &out)
            {
                if (r.data[0] == BoxQuery)
                {
                    Box box;
                    for (int d = 0; d < dim; ++d)
                    {
                        box.lower[d] = Decode(r.data[1 + d]);
                        box.upper[d] = Decode(r.data[1 + dim + d]);
                    }
                    const auto bounds = geometry.NormalizedBounds(box);
                    const auto lattice = geometry.NormalizedLatticeEnclosure(bounds);
                    DNDS_check_throw_info(lattice, "routed sizing support outside root");
                    Reduce(*lattice, bounds, box, Decode(r.data[1 + 2 * dim]));
                }
                else if (r.data[0] == LeafQuery)
                {
                    Lattice lattice;
                    for (int d = 0; d < dim; ++d)
                    {
                        lattice.lower[d] = r.data[1 + d];
                        lattice.upper[d] = r.data[1 + dim + d];
                    }
                    const auto start = uint64_t(r.data[2 + 2 * dim]);
                    size_t count = 0;
                    bool stopped = false;
                    in.tree.VisitOwnedLeaves(lattice, [&](const Key &key)
                                             { return !stopped && (!start || in.tree.Codec().Interval(key).end > start); }, [&](index row)
                                             {
                            const auto key = in.tree.OwnedNode(row);
                            Record reply; reply.peer = r.peer;
                            if (count == hits)
                            {
                                reply = r; reply.peer = r.peer; reply.data[0] = Continue;
                                const auto resume = in.tree.Codec().Interval(key).begin;
                                DNDS_check_throw_info(resume > start, "nonadvancing sizing reply");
                                reply.data[2+2*dim] = index(resume);
                                stopped = true;
                            }
                            else
                            {
                                reply.data[0] = Hit; reply.data[1] = r.data[1+2*dim]; reply.data[2] = row;
                                reply.data[3] = key.level;
                                for (int d = 0; d < dim; ++d) reply.data[4+d] = key.anchor[d];
                                ++count;
                            }
                            out.push_back(reply); });
                }
                else
                    DNDS_check_throw_info(false, "invalid sizing query");
            }
            void Consume(const Record &r)
            {
                if (r.data[0] == Continue)
                {
                    auto next = r;
                    next.data[0] = LeafQuery;
                    DNDS_check_throw_info(uint64_t(next.data[2 + 2 * dim]) > 0, "invalid sizing continuation");
                    continuations.push_back(next);
                }
                else if (r.data[0] == Hit)
                {
                    const auto &source = in.owned.at(size_t(r.data[1]));
                    Key key;
                    key.level = uint8_t(r.data[3]);
                    for (int d = 0; d < dim; ++d)
                        key.anchor[d] = r.data[4 + d];
                    if (Accept(key, geometry.NormalizedBounds(source.support), source.support))
                    {
                        auto &value = minima.try_emplace({r.peer, r.data[2]}, source.cap).first->second;
                        value = std::min(value, source.cap);
                    }
                }
                else
                    DNDS_check_throw_info(false, "invalid sizing response");
            }
            std::optional<Record> NextMinimum()
            {
                if (minimum == minima.end())
                    return {};
                Record r;
                r.peer = minimum->first.first;
                r.data[0] = Minimum;
                r.data[1] = minimum->first.second;
                r.data[2] = Encode(minimum->second);
                ++minimum;
                return r;
            }
            void Apply(const Record &r)
            {
                DNDS_check_throw_info(r.data[0] == Minimum && r.data[1] >= 0 && size_t(r.data[1]) < in.caps.size(), "invalid sizing minimum");
                auto &cap = in.caps[size_t(r.data[1])];
                cap = std::min(cap, Decode(r.data[2]));
            }
        };
        struct Lane : Setup::MeshMember
        {
            using Variant = std::variant<State<2>, State<3>>;
            Variant state;
            std::vector<Record> outgoing, received, pending;
            explicit Lane(const std::variant<SizeContributionBatch::Input<2>, SizeContributionBatch::Input<3>> &input)
                : MeshMember(std::visit([](const auto &s)
                                        { return MPIInfo(s.tree.Context()->Communicator()); }, input)),
                  state(std::visit([](const auto &s) -> Variant
                                   {
                      using T = std::decay_t<decltype(s)>;
                      if constexpr (std::is_same_v<T, SizeContributionBatch::Input<2>>)
                          return Variant(std::in_place_type<State<2>>, s);
                      else return Variant(std::in_place_type<State<3>>, s); }, input)) {}
            std::string Describe() const
            {
                return std::visit([](const auto &s)
                                  {
                    std::ostringstream o;
                    o.precision(std::numeric_limits<real>::max_digits10);
                    o << s.in.tree.Topology().Height() << '/' << s.in.tree.Generation() << '/'
                      << s.in.backgroundCap << '/' << s.in.requireContained << '/' << int(s.in.route)
                      << '/' << s.in.root.side;
                    for (auto x : s.in.root.origin) o << '/' << (x == 0 ? 0. : x);
                    for (const auto &row : s.in.root.axes) for (auto x : row) o << '/' << (x == 0 ? 0. : x);
                    o << '/' << s.in.root.origin.size();
                    return o.str(); }, state);
            }
            DNDS_LOCAL_OPERATOR std::optional<Record> Next(bool final)
            {
                return std::visit([&](auto &s)
                                  { return final ? s.NextMinimum() : s.Next(); }, state);
            }
            size_t Capacity(bool final) const
            {
                return std::visit([&](const auto &s)
                                  {
                    const size_t multiplier = !final && s.in.route == SizingRoute::Source ? hits + 1 : 1;
                    return budget / (sizeof(Record) * multiplier); }, state);
            }
            DNDS_LOCAL_OPERATOR void Answer()
            {
                for (const auto &r : received)
                    std::visit([&](auto &s)
                               { s.Answer(r, outgoing); }, state);
                received.clear();
            }
            DNDS_LOCAL_OPERATOR void Consume()
            {
                for (const auto &r : received)
                    std::visit([&](auto &s)
                               { s.Consume(r); }, state);
                received.clear();
            }
            DNDS_LOCAL_OPERATOR void Apply()
            {
                for (const auto &r : received)
                    std::visit([&](auto &s)
                               { s.Apply(r); }, state);
                received.clear();
            }
            DNDS_LOCAL_OPERATOR void StartMinima()
            {
                std::visit([](auto &s)
                           { s.minimum = s.minima.begin(); }, state);
            }
        };

        void Round(Setup::MeshGroup<Lane> &group, bool final)
        {
            uint64_t round = 0;
            while (Setup::ExchangeCredited(group, round++, final))
            {
                MPI::LocalStage(group.control, [&]
                                {
                    for (Lane &lane : group.members) { if (final) lane.Apply(); else lane.Answer(); } });
                if (!final)
                {
                    auto replies = Setup::MeshRecords<Lane, Record>::Submit(group);
                    replies.Wait();
                    MPI::LocalStage(group.control, [&]
                                    { for (Lane &lane : group.members) lane.Consume(); });
                }
            }
        }
    }

    void SizeContributionBatch::Run(const std::shared_ptr<Runtime::CommunicationContext> &control,
                                    const std::vector<Slot> &slots)
    {
        DNDS_check_throw_info(control, "missing sizing control context");
        const MPIInfo mpi(control->Communicator());
        Setup::MeshGroup<Lane> group(mpi, control, slots);
        Round(group, false);
        MPI::LocalStage(mpi, [&]
                        { for (Lane &lane : group.members) lane.StartMinima(); });
        Round(group, true);
    }
}
