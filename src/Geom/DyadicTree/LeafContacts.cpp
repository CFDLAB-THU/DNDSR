#include "LeafContacts.hpp"
#include "Geom/Setup/MeshRecords.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include <chrono>
#include <tuple>

namespace DNDS::Geom::DyadicTree
{
    namespace
    {
        template <int dim>
        struct Direction
        {
            std::array<int, dim> delta{};
            unsigned codimension = 0, side = 0;
        };

        template <int dim>
        std::vector<Direction<dim>> Directions(BalanceMode mode)
        {
            std::vector<Direction<dim>> result;
            for (unsigned ordinal = 0; ordinal < (dim == 2 ? 9u : 27u); ++ordinal)
            {
                Direction<dim> direction;
                unsigned code = ordinal;
                for (unsigned axis = 0; axis < dim; ++axis)
                {
                    const int delta = int(code % 3) - 1;
                    code /= 3;
                    direction.delta[axis] = delta;
                    if (delta)
                    {
                        if (!direction.codimension)
                            direction.side = axis * 2 + (delta > 0);
                        ++direction.codimension;
                    }
                }
                if (direction.codimension && direction.codimension <= unsigned(mode))
                    result.push_back(direction);
            }
            return result;
        }

        template <int dim>
        using Point = std::array<uint32_t, dim>;

        template <int dim>
        bool Probe(const LatticeBox<dim> &box, const Direction<dim> &direction,
                   unsigned periodicMask, uint64_t extent, Point<dim> &point)
        {
            for (unsigned axis = 0; axis < dim; ++axis)
            {
                const int delta = direction.delta[axis];
                int64_t x = delta > 0 ? int64_t(box.upper[axis]) : int64_t(box.lower[axis]) + delta;
                if (x < 0 || x == int64_t(extent))
                {
                    if (!(periodicMask & (1u << axis)))
                        return false;
                    x = x < 0 ? int64_t(extent) - 1 : 0;
                }
                point[axis] = uint32_t(x);
            }
            return true;
        }

        // A diagonal probe can land inside a coarse face. Require the first
        // integer site of the neighbor on every contacting axis. On each
        // tangent the shared site already proves positive overlap.
        template <int dim>
        bool Touches(const LatticeBox<dim> &target, const Direction<dim> &direction, const Point<dim> &point)
        {
            for (unsigned axis = 0; axis < dim; ++axis)
            {
                if (direction.delta[axis] > 0 && target.lower[axis] != point[axis])
                    return false;
                if (direction.delta[axis] < 0 && target.upper[axis] != uint64_t(point[axis]) + 1)
                    return false;
            }
            return true;
        }
    }

    struct LeafContacts::Member : Setup::MeshMember
    {
        struct Pending
        {
            int peer;
            index row;
            unsigned direction;
        };

        struct Credit
        {
            int peer;
            index count;
            static constexpr int width = 1;
            void Pack(SpanView<index> row) const { row[0] = count; }
            static Credit Unpack(int peer, SpanView<const index> row) { return {peer, row[0]}; }
        };

        using Packets = std::vector<std::vector<index>>;

        /// A candidate publication. Geometry and rank numbers here always
        /// belong to one tree, independently of the control communicator.
        template <int dim>
        struct Scan
        {
            using Key = DyadicNodeKey<dim>;
            const Input<dim> &input;
            const DistributedDyadicTree<dim> &tree;
            const uint64_t extent;
            std::vector<Direction<dim>> directions;
            std::vector<uint8_t> refine;
            LeafFaceContacts<dim> faces;
            index nextRow = 0;
            unsigned nextDirection = 0;

            explicit Scan(const Input<dim> &in)
                : input(in), tree(in.tree), extent(tree.Topology().LatticeSize())
            {
                DNDS_check_throw_info(unsigned(in.mode) >= 1 && unsigned(in.mode) <= 3 && in.periodicMask < (1u << dim),
                                      "invalid leaf contact mode or periodic axes");
                DNDS_check_throw_info(in.budget && in.budget <= size_t(INT64_MAX), "invalid leaf contact budget");
                directions = Directions<dim>(in.mode);
                refine.resize(size_t(tree.OwnedCount()));
                if (in.faces)
                {
                    faces._publication = tree._state;
                    faces._periodicMask = in.periodicMask;
                    faces._sides.resize(CheckedSize::Multiply(refine.size(), size_t(2 * dim)));
                }
            }

            void Append(index row, unsigned side, const LeafLocation<dim> &other)
            {
                auto &slot = faces._sides[size_t(row) * (2 * dim) + side];
                DNDS_check_throw_info(slot.count < slot.neighbors.size(), "excess Cartesian subfaces");
                // Match the historical SFC order inside the root and geometric
                // key order across a periodic seam. The side encodes the image.
                unsigned pos = slot.count++;
                if (pos)
                {
                    const auto box = tree.Bounds(tree.OwnedNode(row));
                    const unsigned axis = side / 2;
                    const bool seam = side % 2 ? box.upper[axis] == extent : box.lower[axis] == 0;
                    while (pos)
                    {
                        const auto &before = slot.neighbors[pos - 1];
                        const bool earlier = seam ? other.key < before.key : std::tie(other.owner, other.local) < std::tie(before.owner, before.local);
                        if (!earlier)
                            break;
                        slot.neighbors[pos] = before;
                        --pos;
                    }
                }
                slot.neighbors[pos] = other;
            }

            // Dyadic overlap implies containment of the finer tangential
            // spans. Discover a contact from its fine side, or from the
            // positive first contacting axis for a tie. Only balanced face
            // incidences need a reply. Mark a too-coarse target immediately.
            index Visit(const LeafLocation<dim> &source, const Direction<dim> &direction,
                        const Point<dim> &point, uint64_t code, TreeQueryCounters &counters)
            {
                ++counters.servedQueries;
                ++counters.localNodeVisits;
                const auto row = tree.LocateOwnedCode(code);
                const auto target = tree.OwnedNode(row);
                if (source.key.level < target.level ||
                    (source.key.level == target.level && !(direction.side % 2)) ||
                    !Touches<dim>(tree.Bounds(target), direction, point))
                    return -1;
                if (source.key.level > target.level + 1)
                {
                    refine[size_t(row)] = 1;
                    return -1;
                }
                if (!input.faces || direction.codimension != 1)
                    return -1;
                Append(row, direction.side ^ 1u, source);
                return row;
            }

            void Enumerate(std::vector<Pending> &pending, size_t capacity, TreeQueryCounters &counters)
            {
                while (nextRow < tree.OwnedCount() && pending.size() < capacity)
                {
                    const auto source = tree.OwnedNode(nextRow);
                    const auto box = tree.Bounds(source);
                    while (nextDirection < directions.size() && pending.size() < capacity)
                    {
                        const unsigned id = nextDirection++;
                        const auto &direction = directions[id];
                        Point<dim> point;
                        if (!Probe<dim>(box, direction, input.periodicMask, extent, point))
                            continue;
                        ++counters.probes;
                        ++counters.routeNodeVisits;
                        const auto code = tree.Codec().Encode(point);
                        const int owner = tree.Directory().Owner(code);
                        if (owner == tree.Rank())
                        {
                            const auto row = Visit({source, owner, nextRow}, direction, point, code, counters);
                            if (row >= 0)
                                Append(nextRow, direction.side, {tree.OwnedNode(row), owner, row});
                        }
                        else
                        {
                            pending.push_back({owner, nextRow, id});
                            ++counters.remoteProbes;
                        }
                    }
                    if (nextDirection == directions.size())
                    {
                        nextDirection = 0;
                        ++nextRow;
                    }
                }
                counters.peakPending = std::max(counters.peakPending, uint64_t(pending.size()));
            }

            static void Pack(std::vector<index> &packet, index row, unsigned tag, const Key &key)
            {
                packet.insert(packet.end(), {row, tag, key.level});
                packet.insert(packet.end(), key.anchor.begin(), key.anchor.end());
            }

            Key Unpack(SpanView<const index> record) const
            {
                Key key;
                DNDS_check_throw_info(uint64_t(record[2]) <= tree.Topology().Height(), "invalid contact level");
                key.level = uint8_t(record[2]);
                for (int axis = 0; axis < dim; ++axis)
                {
                    DNDS_check_throw_info(uint64_t(record[3 + axis]) < extent, "invalid contact anchor");
                    key.anchor[axis] = uint32_t(record[3 + axis]);
                }
                tree.Topology().Validate(key);
                return key;
            }

            void Answer(int peer, SpanView<const index> record, std::vector<index> &replies, TreeQueryCounters &counters)
            {
                DNDS_check_throw_info(record[0] >= 0 && record[0] < tree.RankLeafCount(peer) && uint64_t(record[1]) < directions.size(),
                                      "invalid contact source");
                const auto source = Unpack(record);
                const auto &direction = directions[record[1]];
                Point<dim> point;
                DNDS_check_throw_info(Probe<dim>(tree.Bounds(source), direction, input.periodicMask, extent, point),
                                      "remote contact outside root");
                const auto row = Visit({source, peer, record[0]}, direction, point, tree.Codec().Encode(point), counters);
                if (row >= 0)
                {
                    Pack(replies, record[0], direction.side, tree.OwnedNode(row));
                    replies.push_back(row);
                }
            }

            void Consume(int peer, SpanView<const index> reply)
            {
                const auto remote = reply[dim + 3];
                DNDS_check_throw_info(input.faces && reply[0] >= 0 && reply[0] < tree.OwnedCount() && uint64_t(reply[1]) < 2 * dim &&
                                          remote >= 0 && remote < tree.RankLeafCount(peer),
                                      "invalid reversed contact");
                Append(reply[0], unsigned(reply[1]), {Unpack(reply), peer, remote});
            }

            void Publish(const TreeQueryCounters &counters)
            {
                input.refine = std::move(refine);
                if (input.faces)
                    *input.faces = std::move(faces);
                input.counters = counters;
            }
        };

        using Local = std::variant<Scan<2>, Scan<3>>;
        Local scan;
        TreeQueryCounters counters;
        size_t capacity;
        std::vector<Pending> pending;
        std::vector<Credit> outgoing, received;
        std::vector<index> proposals, grants;
        Packets outbox, inbox;

        explicit Member(const Slot::value_type &request)
            : MeshMember(std::visit([](const auto &r)
                                    { return r.tree._state->mpi; }, request)),
              scan(std::visit([](const auto &r) -> Local
                              { return Scan<std::decay_t<decltype(r)>::dimension>(r); }, request)),
              counters(std::visit([](const auto &r)
                                  { return r.counters; }, request)),
              capacity(std::visit([](const auto &r)
                                  { return r.budget; }, request)) {}

        DNDS_LOCAL_OPERATOR std::string Describe() const
        {
            return std::visit([](const auto &s)
                              {
                const auto &r = s.input;
                return std::to_string(r.dimension) + "/" + std::to_string(r.tree.Generation()) + "/" +
                       std::to_string(r.tree.Topology().Height()) + "/" + std::to_string(unsigned(r.tree.Codec().Ordering())) + "/" +
                       std::to_string(unsigned(r.mode)) + "/" + std::to_string(r.periodicMask) + "/" +
                       std::to_string(r.budget) + "/" + std::to_string(bool(r.faces)); }, scan);
        }

        // Credit records include the mesh slot on the wire. The dense
        // count exchange belongs to the whole batch and is charged once.
        void SendCredits(const std::vector<index> &counts)
        {
            for (int peer = 0; peer < mpi.size; ++peer)
                if (counts[peer])
                    outgoing.push_back({peer, counts[peer]});
            counters.exchange.issuedRows += outgoing.size();
            counters.exchange.sentRows += outgoing.size();
            counters.exchange.sentBytes += 2 * sizeof(index) * outgoing.size();
        }

        void ReadCredits()
        {
            grants.assign(size_t(mpi.size), 0);
            for (const auto &entry : received)
            {
                DNDS_check_throw_info(entry.count > 0 && !grants.at(entry.peer), "invalid or duplicate contact credit");
                grants[entry.peer] = entry.count;
            }
            counters.exchange.receivedRows += received.size();
            counters.exchange.receivedBytes += 2 * sizeof(index) * received.size();
            received.clear();
        }

        DNDS_LOCAL_OPERATOR void Offer()
        {
            std::visit([&](auto &s)
                       { s.Enumerate(pending, capacity, counters); }, scan);
            proposals.assign(size_t(mpi.size), 0);
            for (const auto &item : pending)
                ++proposals[item.peer];
            SendCredits(proposals);
        }

        /// Rotate in tree rank order even if the control ranks are permuted.
        DNDS_LOCAL_OPERATOR void Grant(uint64_t round)
        {
            ReadCredits();
            index remaining = index(capacity);
            for (size_t i = 0; i < grants.size(); ++i)
            {
                auto &grant = grants[(round % grants.size() + i) % grants.size()];
                grant = std::min(grant, remaining);
                remaining -= grant;
            }
            SendCredits(grants);
        }

        // One ragged packet per nonempty peer. Keep probe rows distinct
        // in the statistics and include the slot envelope in payload bytes.
        void Sent(size_t width)
        {
            auto &traffic = counters.exchange;
            for (const auto &packet : outbox)
                if (!packet.empty())
                {
                    traffic.issuedRows += packet.size() / width;
                    traffic.sentRows += packet.size() / width;
                    traffic.sentBytes += (packet.size() + 1) * sizeof(index);
                    traffic.countMetadataBytes += sizeof(uint64_t); // Packet length.
                }
        }

        template <class Read>
        size_t Receive(size_t width, Read read)
        {
            size_t count = 0;
            auto &traffic = counters.exchange;
            for (int peer = 0; peer < mpi.size; ++peer)
            {
                const auto &packet = inbox[peer];
                if (packet.empty())
                    continue;
                DNDS_check_throw_info(packet.size() % width == 0 && packet.size() / width <= capacity - count,
                                      "invalid contact packet or credit overflow");
                count += packet.size() / width;
                traffic.receivedBytes += (packet.size() + 1) * sizeof(index);
                traffic.countMetadataBytes += sizeof(uint64_t);
                for (size_t offset = 0; offset < packet.size(); offset += width)
                    read(peer, SpanView<const index>{packet.data() + offset, index(width)});
            }
            traffic.receivedRows += count;
            inbox.clear();
            return count;
        }

        DNDS_LOCAL_OPERATOR void Request(uint64_t)
        {
            ReadCredits();
            for (int peer = 0; peer < mpi.size; ++peer)
                DNDS_check_throw_info(grants[peer] <= proposals[peer], "receiver granted unproposed contacts");
            outbox.assign(mpi.size, {});
            std::visit([&](const auto &s)
                       {
                size_t waiting = 0;
                for (const auto &item : pending)
                {
                    auto &remaining = grants[item.peer];
                    if (!remaining)
                        pending[waiting++] = item;
                    else
                    {
                        --remaining;
                        s.Pack(outbox[item.peer], item.row, item.direction, s.tree.OwnedNode(item.row));
                    }
                }
                pending.resize(waiting);
                Sent(s.input.dimension + 3); }, scan);
        }

        DNDS_LOCAL_OPERATOR void Answer(uint64_t)
        {
            outbox.assign(mpi.size, {});
            std::visit([&](auto &s)
                       {
                const size_t count = Receive(s.input.dimension + 3, [&](int peer, SpanView<const index> record)
                                             { s.Answer(peer, record, outbox[peer], counters); });
                counters.peakReceived = std::max(counters.peakReceived, uint64_t(count));
                Sent(s.input.dimension + 4); }, scan);
        }

        DNDS_LOCAL_OPERATOR void Consume(uint64_t)
        {
            std::visit([&](auto &s)
                       { Receive(s.input.dimension + 4, [&](int peer, SpanView<const index> reply)
                                 { s.Consume(peer, reply); }); }, scan);
        }

        DNDS_LOCAL_OPERATOR void Publish(double seconds)
        {
            counters.contactSeconds += seconds;
            std::visit([&](auto &s)
                       { s.Publish(counters); }, scan);
        }

        template <class Record>
        struct Exchange
        {
            static auto Submit(Setup::MeshGroup<Member> &batch)
            {
                auto round = Setup::MeshRecords<Member, Record>::Submit(batch);
                if (round.HasPayload() && !batch.members.empty())
                    batch.members.front().get().counters.exchange.countMetadataBytes += 2 * uint64_t(batch.control.size) * sizeof(index);
                return round;
            }
        };
    };

    void LeafContacts::Build(const std::shared_ptr<Runtime::CommunicationContext> &control,
                             const std::vector<Slot> &inputs)
    {
        const auto start = std::chrono::steady_clock::now();
        DNDS_check_throw_info(control, "leaf contact batch requires a control context");
        const MPIInfo mpi(control->Communicator());
        Setup::MeshGroup<Member> batch(mpi, control, inputs);
        if (inputs.empty())
            return;

        using Credits = Member::Exchange<Member::Credit>;
        using Messages = Member::Exchange<Setup::PeerMessage>;
        using Grants = Setup::MeshPhase<&Member::Grant, Credits>;
        using Requests = Setup::MeshPhase<&Member::Request, Messages>;
        using Replies = Setup::MeshPhase<&Member::Answer, Messages, &Member::Consume>;
        for (uint64_t round = 0;; ++round)
        {
            MPI::LocalStage(mpi, [&]
                            {
                for (Member &member : batch.members) member.Offer(); });
            auto offers = Credits::Submit(batch);
            if (!offers.HasPayload())
                break;
            offers.Wait();
            Setup::RunMeshPhases<Grants, Requests, Replies>(batch, round);
        }

        const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        for (Member &member : batch.members)
            member.Publish(seconds);
    }

    template <int dim>
    std::vector<uint8_t> DistributedDyadicTree<dim>::FindContacts(
        BalanceMode mode, unsigned periodicMask, size_t budget, TreeQueryCounters &counters,
        OptionalRef<LeafFaceContacts<dim>> faces) const
    {
        std::vector<uint8_t> refine;
        LeafContacts::Build(Context(), {LeafContacts::Input<dim>{*this, mode, periodicMask, budget, counters, refine, faces}});
        return refine;
    }

    template std::vector<uint8_t> DistributedDyadicTree<2>::FindContacts(BalanceMode, unsigned, size_t, TreeQueryCounters &, OptionalRef<LeafFaceContacts<2>>) const;
    template std::vector<uint8_t> DistributedDyadicTree<3>::FindContacts(BalanceMode, unsigned, size_t, TreeQueryCounters &, OptionalRef<LeafFaceContacts<3>>) const;
}
