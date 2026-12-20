#include "DistributedDyadicTree.hpp"
#include "Geom/Setup/ReceiverCredits.hpp"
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

    template <int dim>
    std::vector<uint8_t> DistributedDyadicTree<dim>::FindContacts(
        BalanceMode mode, unsigned periodicMask, size_t budget, TreeQueryCounters &counters,
        LeafFaceContacts<dim> *faces) const
    {
        const auto start = std::chrono::steady_clock::now();
        const auto &context = Context();
        Setup::AgreeControl(context, std::array<uint64_t, 6>{dim, Generation(), unsigned(mode), periodicMask, budget, bool(faces)});
        const auto extent = Topology().LatticeSize();
        std::vector<uint8_t> refine;
        std::vector<Direction<dim>> directions;
        context->LocalStage([&]
                            {
            DNDS_check_throw_info(unsigned(mode) >= 1 && unsigned(mode) <= 3 && periodicMask < (1u << dim),
                                  "invalid leaf contact mode or periodic axes");
            DNDS_check_throw_info(budget && budget <= size_t(INT64_MAX), "invalid leaf contact budget");
            directions = Directions<dim>(mode);
            refine.resize(size_t(OwnedCount()));
            if (faces)
            {
                faces->_publication = _state;
                faces->_periodicMask = periodicMask;
                faces->_sides.resize(CheckedSize::Multiply(size_t(OwnedCount()), size_t(2 * dim)));
            } });

        auto append = [&](index row, unsigned side, const LeafLocation<dim> &other)
        {
            auto &slot = faces->_sides[size_t(row) * (2 * dim) + side];
            DNDS_check_throw_info(slot.count < slot.neighbors.size(), "excess Cartesian subfaces");
            // Match the historical SFC order inside the root and geometric
            // key order across a periodic seam. The side encodes the image.
            unsigned pos = slot.count++;
            if (pos)
            {
                const auto box = Bounds(OwnedNode(row));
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
        };

        // Requests carry the source leaf and direction. The receiving owner
        // marks a coarse leaf immediately, even on an arbitrarily unbalanced
        // tree. Only 2:1 face incidences need a reply or retained storage.
        using Record = std::array<uint64_t, dim + 3>;
        auto pack = [](index row, unsigned tag, const Key &key)
        {
            Record record{uint64_t(row), tag, key.level};
            std::copy(key.anchor.begin(), key.anchor.end(), record.begin() + 3);
            return record;
        };
        auto unpack = [&](const auto &record)
        {
            Key key;
            DNDS_check_throw_info(record[2] <= Topology().Height(), "invalid contact level");
            key.level = uint8_t(record[2]);
            for (int axis = 0; axis < dim; ++axis)
            {
                DNDS_check_throw_info(record[3 + axis] < extent, "invalid contact anchor");
                key.anchor[axis] = uint32_t(record[3 + axis]);
            }
            Topology().Validate(key);
            return key;
        };

        // Dyadic overlap implies containment of the finer tangential spans.
        // Thus every contact is found from its fine side, or from the positive
        // first contacting axis for a tie. The opposite incidence is explicit.
        auto visit = [&](const LeafLocation<dim> &source, const Direction<dim> &direction,
                         const Point<dim> &point, uint64_t code) -> index
        {
            ++counters.servedQueries;
            ++counters.localNodeVisits;
            const auto row = LocateOwnedCode(code);
            const auto target = OwnedNode(row);
            if (source.key.level < target.level ||
                (source.key.level == target.level && !(direction.side % 2)) ||
                !Touches<dim>(Bounds(target), direction, point))
                return -1;
            if (source.key.level > target.level + 1)
            {
                refine[size_t(row)] = 1;
                return -1;
            }
            if (!faces || direction.codimension != 1)
                return -1;
            append(row, direction.side ^ 1u, source);
            return row;
        };

        struct Pending
        {
            int peer;
            index row;
            unsigned direction;
        };
        std::vector<Pending> pending;
        index nextRow = 0;
        unsigned nextDirection = 0;
        for (uint64_t round = 0;; ++round)
        {
            std::vector<size_t> proposals;
            context->LocalStage([&]
                                {
                while (nextRow < OwnedCount() && pending.size() < budget)
                {
                    const auto source = OwnedNode(nextRow);
                    const auto box = Bounds(source);
                    while (nextDirection < directions.size() && pending.size() < budget)
                    {
                        const unsigned id = nextDirection++;
                        const auto &direction = directions[id];
                        Point<dim> point;
                        if (!Probe<dim>(box, direction, periodicMask, extent, point))
                            continue;
                        ++counters.probes;
                        ++counters.routeNodeVisits;
                        const auto code = Codec().Encode(point);
                        const int owner = Directory().Owner(code);
                        if (owner == Rank())
                        {
                            const auto row = visit({source, Rank(), nextRow}, direction, point, code);
                            if (row >= 0)
                                append(nextRow, direction.side, {OwnedNode(row), Rank(), row});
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
                proposals.resize(size_t(Size()));
                for (const auto &item : pending)
                    ++proposals[size_t(item.peer)]; });
            if (!MPI::AllreduceValue<MPI::Reduction::Max>(int(!pending.empty()), context->Communicator()))
                break;
            auto grants = Setup::AllocateReceiverCredits(context, proposals, budget, round, counters.exchange);
            std::vector<Record> requests;
            std::vector<std::vector<index>> send;
            context->LocalStage([&]
                                {
                send.resize(size_t(Size()));
                size_t waiting = 0;
                for (const auto &item : pending)
                {
                    const auto peer = size_t(item.peer);
                    if (grants[peer])
                    {
                        --grants[peer];
                        send[peer].push_back(index(requests.size()));
                        requests.push_back(pack(item.row, item.direction, OwnedNode(item.row)));
                    }
                    else
                        pending[waiting++] = item;
                }
                pending.resize(waiting); });
            const auto incoming = Setup::ExchangeRecords(context, requests, send);
            counters.exchange += incoming.counters;
            std::vector<std::array<uint64_t, dim + 4>> replies;
            std::vector<std::vector<index>> destinations;
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(size_t(incoming.rows.RowCount()) <= budget, "leaf contact credit overflow");
                counters.peakReceived = std::max(counters.peakReceived, uint64_t(incoming.rows.RowCount()));
                destinations.resize(size_t(Size()));
                auto read = incoming.rows.Read();
                for (size_t peer = 0; peer < destinations.size(); ++peer)
                    for (index i = incoming.sourceOffsets[peer]; i < incoming.sourceOffsets[peer + 1]; ++i)
                    {
                        const auto record = read.BorrowRow(i);
                        DNDS_check_throw_info(record[0] < _state->rankExtents[peer][2] && record[1] < directions.size(),
                                              "invalid contact source");
                        const auto source = unpack(record);
                        const auto &direction = directions[record[1]];
                        Point<dim> point;
                        DNDS_check_throw_info(Probe<dim>(Bounds(source), direction, periodicMask, extent, point),
                                              "remote contact outside root");
                        const auto row = visit({source, int(peer), index(record[0])}, direction, point, Codec().Encode(point));
                        if (row < 0)
                            continue;
                        const auto reply = pack(index(record[0]), direction.side, OwnedNode(row));
                        destinations[peer].push_back(index(replies.size()));
                        auto &out = replies.emplace_back();
                        std::copy(reply.begin(), reply.end(), out.begin());
                        out.back() = uint64_t(row);
                    } });
            if (!faces)
                continue;
            const auto returned = Setup::ExchangeRecords(context, replies, destinations);
            counters.exchange += returned.counters;
            context->LocalStage([&]
                                {
                auto read = returned.rows.Read();
                for (size_t peer = 0; peer < destinations.size(); ++peer)
                    for (index i = returned.sourceOffsets[peer]; i < returned.sourceOffsets[peer + 1]; ++i)
                    {
                        const auto reply = read.BorrowRow(i);
                        DNDS_check_throw_info(reply[0] < uint64_t(OwnedCount()) && reply[1] < 2 * dim &&
                                              reply[dim + 3] < _state->rankExtents[peer][2], "invalid reversed contact");
                        append(index(reply[0]), unsigned(reply[1]), {unpack(reply), int(peer), index(reply[dim + 3])});
                    } });
        }
        counters.contactSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        return refine;
    }

    template std::vector<uint8_t> DistributedDyadicTree<2>::FindContacts(BalanceMode, unsigned, size_t, TreeQueryCounters &, LeafFaceContacts<2> *) const;
    template std::vector<uint8_t> DistributedDyadicTree<3>::FindContacts(BalanceMode, unsigned, size_t, TreeQueryCounters &, LeafFaceContacts<3> *) const;
}
