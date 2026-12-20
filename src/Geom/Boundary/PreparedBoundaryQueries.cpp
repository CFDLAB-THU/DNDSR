#include "PreparedBoundaryQueries.hpp"
#include "Geom/Setup/ReceiverCredits.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <tuple>

namespace DNDS::Geom
{
    namespace R = Runtime;
    namespace Q = ElementsGeometry;
    namespace
    {
        enum class QueryKind : uint64_t
        {
            Parity,
            Nearest
        };
        struct QueryRef
        {
            index body;
            const Q::GeometryPoint *point;
            unsigned axis;
            real radius;
        };
        struct Packet
        {
            index query;
            int peer;
            std::shared_ptr<const std::string> encoded;
        };
        struct RankBodyBounds
        {
            bool present = false;
            SpatialBox bounds;
        };
        uint64_t Bits(real value)
        {
            uint64_t result;
            static_assert(sizeof(result) == sizeof(value));
            std::memcpy(&result, &value, sizeof(result));
            return result;
        }
        real Value(uint64_t bits)
        {
            real result;
            std::memcpy(&result, &bits, sizeof(result));
            return result;
        }
        bool Intersects(const SpatialBox &a, const SpatialBox &b)
        {
            return (a.lower.array() <= b.upper.array()).all() && (b.lower.array() <= a.upper.array()).all();
        }
        auto Tie(const BoundaryPrimitive &primitive)
        {
            return std::make_tuple(primitive.boundaryLabel >= 0 ? primitive.boundaryLabel : primitive.sectionLabel,
                                   primitive.id, primitive.piece);
        }
        template <class T>
        R::Array<T> Transfer(const R::RowTransferPlan &route, const R::Array<T> &source)
        {
            const R::PayloadPlan payload(route, source.Layout(), R::ElementSchema::Arithmetic<T>());
            R::Array<T> result;
            route.Context()->LocalStage([&]
                                        { result = R::Array<T>(payload.DestinationLayout()); });
            R::TransferOptions options;
            options.mode = R::TransferMode::Transient;
            auto binding = payload.Bind(source, result, R::TransferTransport::Direct, options);
            binding.Begin().Wait();
            return result;
        }
    }

    struct PreparedBoundaryQueries::Data
    {
        BoundaryGeometry source;
        std::shared_ptr<R::CommunicationContext> context;
        BoundaryQuerySettings settings;
        MPIInfo mpi;
        std::map<index, size_t> bodySlots;
        std::vector<index> sourceCounts, ownedRows;
        std::vector<Q::PreparedBoundarySimplex> simplices;
        std::unique_ptr<const BoundingBoxTree> localIndex;
        std::vector<RankBodyBounds> rankBounds;

        Data(BoundaryGeometry geometry, std::shared_ptr<R::CommunicationContext> communication, BoundaryQuerySettings options)
            : source(std::move(geometry)), context(std::move(communication)), settings(options), mpi(context->Communicator()) {}
        size_t BodySlot(index body) const
        {
            const auto found = bodySlots.find(body);
            DNDS_check_throw_info(found != bodySlots.end(), "boundary query names an unselected body");
            return found->second;
        }
        SpatialBox QueryBounds(const QueryRef &query, QueryKind kind) const
        {
            auto box = query.point->Bounds();
            if (kind == QueryKind::Nearest)
                box = box.Expanded(query.radius);
            else
                box.upper[query.axis] = std::max(box.upper[query.axis], source.Bodies()[BodySlot(query.body)].upper[query.axis]);
            return {box.lower, box.upper};
        }
        std::vector<int> CandidatePeers(const QueryRef &query, QueryKind kind) const
        {
            const auto body = BodySlot(query.body);
            const auto point = query.point->Bounds();
            const auto &definition = source.Bodies()[body];
            if (kind == QueryKind::Parity &&
                ((point.upper.array() < definition.lower.array()).any() || (definition.upper.array() < point.lower.array()).any()))
                return {};
            const auto box = QueryBounds(query, kind);
            std::vector<int> peers;
            for (int rank = 0; rank < mpi.size; ++rank)
            {
                const auto &candidate = rankBounds[size_t(rank) * source.Bodies().size() + body];
                if (candidate.present && Intersects(box, candidate.bounds))
                    peers.push_back(rank);
            }
            return peers;
        }
        void Run(const std::vector<QueryRef> &queries, QueryKind kind,
                 std::vector<BoundaryPointRelation> &pointResults,
                 std::vector<std::optional<BoundaryNearestWitness>> &nearestResults,
                 BoundaryQueryCounters &measured) const;
    };

    PreparedBoundaryQueries PreparedBoundaryQueries::Prepare(BoundaryGeometry source,
                                                             std::shared_ptr<R::CommunicationContext> context,
                                                             BoundaryQuerySettings settings)
    {
        DNDS_check_throw_info(context, "boundary query preparation requires an explicit common context");
        context->LocalStage([&]
                            {
            source.ValidateDistributedFor(*context);
            DNDS_check_throw_info(settings.maximumRequestsPerRound > 0 && settings.maximumPointBytes > 0 &&
                settings.maximumRequestsPerRound <= size_t(INT64_MAX) && settings.maximumPointBytes <= size_t(INT64_MAX) &&
                settings.maximumRequestsPerRound <= size_t(INT64_MAX) / settings.maximumPointBytes &&
                (settings.localIndex == BoundingBoxBackend::Native || settings.localIndex == BoundingBoxBackend::CGAL),
                "invalid bounded boundary query settings"); });
        Setup::AgreeControl(context, std::array<uint64_t, 7>{uint64_t(source.PhysicalDimension()), uint64_t(source.GlobalPrimitiveCount()),
                                                             source.Bodies().size(), settings.maximumRequestsPerRound, settings.maximumPointBytes, uint64_t(settings.localIndex), uint64_t(source.SupportsClassification())});
        for (const auto &body : source.Bodies())
        {
            Setup::AgreeControl(context, std::array<uint64_t, 9>{uint64_t(body.id), uint64_t(body.primitives), uint64_t(body.components),
                                                                 Bits(body.lower[0]), Bits(body.lower[1]), Bits(body.lower[2]), Bits(body.upper[0]), Bits(body.upper[1]), Bits(body.upper[2])});
        }
        auto protocol = R::CommunicationContext::Duplicate(context->Communicator(), context->ChecksCollectivePreflight());
        std::shared_ptr<Data> data;
        std::vector<RankBodyBounds> localBounds;
        protocol->LocalStage([&]
                             {
            data = std::make_shared<Data>(std::move(source), protocol, settings);
            const auto &bodies = data->source.Bodies();
            localBounds.resize(bodies.size());
            DNDS_check_throw_info(bodies.size() <= std::numeric_limits<size_t>::max() / size_t(data->mpi.size), "boundary rank/body metadata overflow");
            data->rankBounds.resize(bodies.size() * size_t(data->mpi.size));
            for (size_t body = 0; body < bodies.size(); ++body)
                DNDS_check_throw_info(data->bodySlots.emplace(bodies[body].id, body).second, "duplicate boundary body identity");
            std::vector<SpatialBox> boxes;
            for (index row = 0; row < data->source.Size(); ++row)
            {
                const auto primitive = data->source.Primitive(row);
                if (primitive.bodyId < 0)
                    continue;
                const auto geometry = data->source.Geometry(row);
                auto exact = Q::PreparedBoundarySimplex::Prepare(Q::P1GeometryView(geometry.Type(), geometry.Coordinates().data(), geometry.Coordinates().cols()));
                const auto bounds = exact.Bounds();
                const SpatialBox box{bounds.lower, bounds.upper};
                auto &body = localBounds[data->BodySlot(primitive.bodyId)];
                body.present = true;
                body.bounds.Add(box);
                data->ownedRows.push_back(row);
                data->simplices.push_back(std::move(exact));
                boxes.push_back(box);
            }
            data->localIndex = std::make_unique<const BoundingBoxTree>(boxes, settings.localIndex); });
        const auto counts = Setup::GatherRankMetadata(protocol, std::array<uint64_t, 1>{uint64_t(data->source.Size())});
        protocol->LocalStage([&]
                             {
            uint64_t total = 0;
            for (const auto &count : counts)
            {
                DNDS_check_throw_info(count[0] <= uint64_t(INT64_MAX) - total, "boundary owned count overflow");
                total += count[0];
                data->sourceCounts.push_back(index(count[0]));
            }
            DNDS_check_throw_info(total == uint64_t(data->source.GlobalPrimitiveCount()), "boundary owned rows do not cover the source count"); });
        for (size_t body = 0; body < localBounds.size(); ++body)
        {
            std::array<uint64_t, 7> encoded{uint64_t(localBounds[body].present)};
            if (localBounds[body].present)
                for (int axis = 0; axis < 3; ++axis)
                {
                    encoded[size_t(1 + axis)] = Bits(localBounds[body].bounds.lower[axis]);
                    encoded[size_t(4 + axis)] = Bits(localBounds[body].bounds.upper[axis]);
                }
            const auto gathered = Setup::GatherRankMetadata(protocol, encoded);
            protocol->LocalStage([&]
                                 {
                for (size_t rank = 0; rank < gathered.size(); ++rank)
                {
                    auto &target = data->rankBounds[rank * localBounds.size() + body];
                    target.present = gathered[rank][0] != 0;
                    if (target.present)
                        for (int axis = 0; axis < 3; ++axis)
                        {
                            target.bounds.lower[axis] = Value(gathered[rank][size_t(1 + axis)]);
                            target.bounds.upper[axis] = Value(gathered[rank][size_t(4 + axis)]);
                        }
                } });
        }
        return PreparedBoundaryQueries(std::move(data));
    }

    void PreparedBoundaryQueries::Data::Run(const std::vector<QueryRef> &queries, QueryKind kind,
                                            std::vector<BoundaryPointRelation> &pointResults,
                                            std::vector<std::optional<BoundaryNearestWitness>> &nearestResults,
                                            BoundaryQueryCounters &measured) const
    {
        Setup::AgreeControl(context, std::array<uint64_t, 1>{uint64_t(kind)});
        const size_t budget = settings.maximumRequestsPerRound;
        std::vector<std::array<uint8_t, 2>> parity;
        auto validate = [&](const QueryRef &query)
        {
            BodySlot(query.body);
            const auto box = query.point->Bounds();
            box.Validate();
            DNDS_check_throw_info(source.PhysicalDimension() != 2 || (box.lower[2] == 0 && box.upper[2] == 0),
                                  "2D boundary query requires the XY plane");
            DNDS_check_throw_info(kind != QueryKind::Parity || query.axis < unsigned(source.PhysicalDimension()),
                                  "boundary parity axis outside dimension");
            DNDS_check_throw_info(kind != QueryKind::Nearest || (std::isfinite(query.radius) && query.radius >= 0),
                                  "boundary nearest radius must be finite and nonnegative");
            QueryBounds(query, kind);
        };
        context->LocalStage([&]
                            {
            DNDS_check_throw_info(queries.size() <= size_t(INT64_MAX), "boundary query count overflow");
            for (const auto &query : queries)
            {
                validate(query);
                DNDS_check_throw_info(query.point->CanonicalEncoding().size() <= settings.maximumPointBytes,
                                      "boundary exact point exceeds configured payload cap");
            }
            if (kind == QueryKind::Parity)
            {
                parity.resize(queries.size());
                pointResults.assign(queries.size(), BoundaryPointRelation::Outside);
            }
            else
                nearestResults.resize(queries.size());
            measured.localQueries = queries.size(); });
        std::vector<Packet> pending;
        size_t nextQuery = 0, nextPeer = 0;
        std::vector<int> peers;
        std::shared_ptr<const std::string> encoded;
        for (;;)
        {
            context->LocalStage([&]
                                {
                while (pending.size() < budget)
                {
                    if (nextPeer == peers.size())
                    {
                        if (nextQuery == queries.size())
                            break;
                        peers = CandidatePeers(queries[nextQuery], kind);
                        nextPeer = 0;
                        encoded = std::make_shared<const std::string>(queries[nextQuery].point->CanonicalEncoding());
                        ++nextQuery;
                    }
                    if (nextPeer < peers.size())
                    {
                        pending.push_back({index(nextQuery - 1), peers[nextPeer++], encoded});
                        ++measured.candidateRankRequests;
                    }
                }
                measured.peakPendingRequests = std::max(measured.peakPendingRequests, uint64_t(pending.size())); });
            if (!MPI::AllreduceValue<MPI::Reduction::Max>(uint64_t(!pending.empty()), mpi.comm))
                break;
            ++measured.rounds;
            std::vector<size_t> proposals;
            context->LocalStage([&]
                                {
                proposals.assign(size_t(mpi.size), 0);
                for (const auto &packet : pending)
                    ++proposals[size_t(packet.peer)]; });
            auto granted = Setup::AllocateReceiverCredits(context, proposals, budget, measured.rounds - 1, measured.controls);
            std::vector<Packet> outgoing;
            std::vector<std::vector<index>> destinations;
            R::Array<index> headers;
            R::Array<real> radii;
            R::Array<uint8_t> points;
            context->LocalStage([&]
                                {
                for (size_t peer = 0; peer < granted.size(); ++peer)
                    DNDS_check_throw_info(granted[peer] <= proposals[peer], "boundary receiver granted unproposed requests");
                std::vector<Packet> waiting;
                destinations.resize(size_t(mpi.size));
                for (auto &packet : pending)
                    if (granted[size_t(packet.peer)])
                    {
                        --granted[size_t(packet.peer)];
                        destinations[size_t(packet.peer)].push_back(index(outgoing.size()));
                        outgoing.push_back(std::move(packet));
                    }
                    else
                        waiting.push_back(std::move(packet));
                pending = std::move(waiting);
                headers = R::BuildArrayRows<index>(outgoing.size(), [](size_t) { return 3; }, [&](size_t row, auto out)
                {
                    const auto &packet = outgoing[row];
                    out[0] = packet.query;
                    out[1] = queries[size_t(packet.query)].body;
                    out[2] = index(queries[size_t(packet.query)].axis);
                }, 3);
                radii = R::BuildArrayRows<real>(outgoing.size(), [](size_t) { return 1; },
                    [&](size_t row, auto out) { out[0] = queries[size_t(outgoing[row].query)].radius; }, 1);
                uint64_t bytes = 0;
                points = R::BuildArrayRows<uint8_t>(outgoing.size(), [&](size_t row) { return outgoing[row].encoded->size(); },
                    [&](size_t row, auto out)
                    {
                        const auto &packet = outgoing[row];
                        std::copy(packet.encoded->begin(), packet.encoded->end(), out.begin());
                        bytes += packet.encoded->size();
                        if (packet.peer != mpi.rank)
                            measured.pointSentBytes += packet.encoded->size();
                    });
                measured.peakPointBytes = std::max(measured.peakPointBytes, bytes);
                measured.headers.issuedRows += outgoing.size();
                measured.headers.countMetadataBytes += 2 * uint64_t(mpi.size) * sizeof(index);
                for (const auto &packet : outgoing)
                    if (packet.peer != mpi.rank)
                    {
                        ++measured.headers.sentRows;
                        measured.headers.sentBytes += 3 * sizeof(index) + sizeof(real);
                    } });
            const auto route = R::SparseBatchExchange::Build(context, index(outgoing.size()), std::move(destinations));
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(route.Route().DestinationRows() >= 0 && uint64_t(route.Route().DestinationRows()) <= budget,
                                      "boundary receiver credit bound violated");
                measured.peakReceivedRequests = std::max(measured.peakReceivedRequests, uint64_t(route.Route().DestinationRows()));
                measured.servedRequests += uint64_t(route.Route().DestinationRows()); });
            const auto incomingHeaders = route.Exchange(headers);
            const auto incomingRadii = route.Exchange(radii);
            const auto incomingPoints = Transfer(route.Route(), points);
            R::Array<index> responses;
            context->LocalStage([&]
                                {
                const auto h = incomingHeaders.Read();
                const auto r = incomingRadii.Read();
                const auto p = incomingPoints.Read();
                uint64_t bytes = 0;
                const auto &offsets = route.ReceiveOffsets();
                for (int peer = 0; peer < mpi.size; ++peer)
                    for (index row = offsets[size_t(peer)]; row < offsets[size_t(peer) + 1]; ++row)
                    {
                        bytes += uint64_t(incomingPoints.RowSize(row));
                        if (peer != mpi.rank)
                        {
                            measured.pointReceivedBytes += uint64_t(incomingPoints.RowSize(row));
                            ++measured.headers.receivedRows;
                            measured.headers.receivedBytes += 3 * sizeof(index) + sizeof(real);
                        }
                    }
                measured.peakPointBytes = std::max(measured.peakPointBytes, bytes);
                responses = R::BuildArrayRows<index>(size_t(incomingHeaders.RowCount()), [](size_t) { return 4; },
                    [&](size_t ordinal, auto out)
                    {
                        const index row = index(ordinal);
                        const auto payload = p.BorrowRow(row);
                        DNDS_check_throw_info(payload.size() <= settings.maximumPointBytes, "received exact point exceeds cap");
                        const auto point = Q::GeometryPoint::FromCanonicalEncoding(std::string(payload.begin(), payload.end()), settings.maximumPointBytes);
                        DNDS_check_throw_info(h.View()(row, 0) >= 0 && h.View()(row, 2) >= 0 && h.View()(row, 2) <= UINT_MAX,
                                              "invalid boundary request identity/axis");
                        const QueryRef query{h.View()(row, 1), &point, unsigned(h.View()(row, 2)), r.View()(row, 0)};
                        validate(query);
                        out[0] = h.View()(row, 0);
                        out[1] = query.body;
                        out[2] = kind == QueryKind::Parity ? 0 : -1;
                        out[3] = kind == QueryKind::Parity ? 0 : -1;
                        std::optional<Q::BoundaryClosestWitness> closest;
                        std::optional<BoundaryPrimitive> winner;
                        localIndex->QueryBox(QueryBounds(query, kind), [&](index item)
                        {
                            ++measured.localCandidates;
                            const auto primitive = source.Primitive(ownedRows[size_t(item)]);
                            if (primitive.bodyId != query.body)
                                return;
                            ++measured.exactPrimitiveTests;
                            if (kind == QueryKind::Parity)
                            {
                                const auto ray = simplices[size_t(item)].RayParity(point, source.PhysicalDimension(), query.axis);
                                out[2] ^= index(ray.crosses);
                                out[3] |= index(ray.originOnSurface);
                            }
                            else
                            {
                                auto witness = simplices[size_t(item)].ClosestPoint(point);
                                if (!witness.WithinDistance(query.radius))
                                    return;
                                const int comparison = closest ? witness.CompareDistance(*closest) : -1;
                                if (comparison < 0 || (comparison == 0 && Tie(primitive) < Tie(*winner)))
                                {
                                    closest = std::move(witness);
                                    winner = primitive;
                                    out[2] = ownedRows[size_t(item)];
                                    out[3] = primitive.id;
                                }
                            }
                        });
                    }, 4); });
            const auto replies = Transfer(route.Route().Reverse(), responses);
            std::vector<R::RowRequest> requests;
            std::vector<index> replyToFetch;
            context->LocalStage([&]
                                {
                std::map<std::pair<int, index>, index> unique;
                replyToFetch.assign(outgoing.size(), -1);
                const auto read = replies.Read();
                for (size_t row = 0; row < outgoing.size(); ++row)
                {
                    const auto &packet = outgoing[row];
                    DNDS_check_throw_info(read.View()(index(row), 0) == packet.query &&
                        read.View()(index(row), 1) == queries[size_t(packet.query)].body, "boundary reply identity mismatch");
                    const index first = read.View()(index(row), 2), second = read.View()(index(row), 3);
                    if (packet.peer != mpi.rank)
                    {
                        ++measured.headers.receivedRows;
                        measured.headers.receivedBytes += 4 * sizeof(index);
                    }
                    if (kind == QueryKind::Parity)
                    {
                        DNDS_check_throw_info((first == 0 || first == 1) && (second == 0 || second == 1), "invalid boundary parity reply");
                        parity[size_t(packet.query)][0] ^= uint8_t(first);
                        parity[size_t(packet.query)][1] |= uint8_t(second);
                    }
                    else if (first >= 0)
                    {
                        DNDS_check_throw_info(first < sourceCounts[size_t(packet.peer)] && second >= 0, "invalid boundary winner reference");
                        ++measured.winnerReferences;
                        const auto inserted = unique.emplace(std::make_pair(packet.peer, first), index(unique.size()));
                        const index destination = inserted.first->second;
                        if (inserted.second)
                            requests.push_back({packet.peer, first, destination});
                        replyToFetch[row] = destination;
                    }
                    else
                        DNDS_check_throw_info(first == -1 && second == -1, "invalid boundary nearest miss reply");
                }
                const auto &offsets = route.ReceiveOffsets();
                for (int peer = 0; peer < mpi.size; ++peer)
                    if (peer != mpi.rank)
                    {
                        measured.headers.sentRows += uint64_t(offsets[size_t(peer) + 1] - offsets[size_t(peer)]);
                        measured.headers.sentBytes += uint64_t(offsets[size_t(peer) + 1] - offsets[size_t(peer)]) * 4 * sizeof(index);
                    } });
            if (kind == QueryKind::Nearest)
            {
                // Fetch before starting another credited request batch: a
                // source can serve at most one unique winner per request it
                // just accepted, hence no P*budget receive/fetch accumulation.
                const R::RowTransferPlan fetch(context, source.Size(), index(requests.size()), requests);
                context->LocalStage([&]
                                    {
                    uint64_t served = 0;
                    for (const auto &rows : fetch.SendRows())
                        served += rows.size();
                    DNDS_check_throw_info(served <= uint64_t(route.Route().DestinationRows()) && requests.size() <= budget,
                                          "boundary winner fetch escaped its credited batch");
                    measured.uniqueWinnerFetches += requests.size();
                    measured.peakWinnerFetchRows = std::max(measured.peakWinnerFetchRows, uint64_t(requests.size()));
                    measured.peakServedWinnerRows = std::max(measured.peakServedWinnerRows, served);
                    const uint64_t rowBytes = 7 * sizeof(index) + uint64_t(3 * source.PhysicalDimension() + 1) * sizeof(real);
                    for (int peer = 0; peer < mpi.size; ++peer)
                        if (peer != mpi.rank)
                        {
                            measured.winnerSentBytes += fetch.SendRows()[size_t(peer)].size() * rowBytes;
                            measured.winnerReceivedBytes += fetch.ReceiveRows()[size_t(peer)].size() * rowBytes;
                        } });
                const auto records = Transfer(fetch, source.Records());
                const auto coordinates = Transfer(fetch, source.Coordinates());
                const auto errors = Transfer(fetch, source.RepresentationErrors());
                context->LocalStage([&]
                                    {
                    const auto rec = records.Read();
                    const auto xyz = coordinates.Read();
                    const auto err = errors.Read();
                    const auto reply = replies.Read();
                    for (size_t row = 0; row < outgoing.size(); ++row)
                    {
                        const index fetched = replyToFetch[row];
                        if (fetched < 0)
                            continue;
                        const auto &packet = outgoing[row];
                        const auto &query = queries[size_t(packet.query)];
                        const auto values = rec.BorrowRow(fetched);
                        const BoundaryPrimitive primitive{values[0], values[1], values[2], values[3], values[4], Elem::ElemType(values[5]), values[6]};
                        DNDS_check_throw_info(primitive.bodyId == query.body && primitive.id == reply.View()(index(row), 3),
                                              "fetched boundary winner identity mismatch");
                        const int dimension = source.PhysicalDimension();
                        const auto simplex = Q::PreparedBoundarySimplex::Prepare(Q::P1GeometryView(dimension == 2 ? Elem::Line2 : Elem::Tri3,
                            xyz.View()[fetched].data(), dimension));
                        auto closest = simplex.ClosestPoint(*query.point);
                        DNDS_check_throw_info(closest.WithinDistance(query.radius), "fetched boundary winner exceeds requested radius");
                        auto &winner = nearestResults[size_t(packet.query)];
                        const int comparison = winner ? closest.CompareDistance(winner->closest) : -1;
                        if (comparison < 0 || (comparison == 0 && Tie(primitive) < Tie(winner->primitive)))
                            winner.emplace(BoundaryNearestWitness{primitive, packet.peer, requests[size_t(fetched)].sourceRow,
                                std::move(closest), err.View()(fetched, 0)});
                    } });
            }
        }
        context->LocalStage([&]
                            {
            if (kind == QueryKind::Parity)
                for (size_t row = 0; row < queries.size(); ++row)
                    pointResults[row] = parity[row][1] ? BoundaryPointRelation::Boundary : parity[row][0] ? BoundaryPointRelation::Inside : BoundaryPointRelation::Outside; });
    }

    const BoundaryGeometry &PreparedBoundaryQueries::Source() const
    {
        DNDS_check_throw_info(_data, "empty prepared boundary queries");
        return _data->source;
    }
    const BoundaryQuerySettings &PreparedBoundaryQueries::Settings() const
    {
        DNDS_check_throw_info(_data, "empty prepared boundary queries");
        return _data->settings;
    }
    void PreparedBoundaryQueries::ValidateFor(const BoundaryGeometry &source) const
    {
        DNDS_check_throw_info(Source().Publication() == source.Publication(), "prepared boundary source publication changed");
    }
    std::vector<BoundaryPointRelation> PreparedBoundaryQueries::ClassifyPoints(const std::vector<BoundaryPointQuery> &queries,
                                                                               BoundaryQueryCounters *counters) const
    {
        DNDS_check_throw_info(_data, "empty prepared boundary queries");
        std::vector<QueryRef> refs;
        _data->context->LocalStage([&]
                                   {
            DNDS_check_throw_info(_data->source.SupportsClassification(), "nearest-only boundary patch union has no inside/outside classification");
            refs.reserve(queries.size());
            for (const auto &query : queries)
                refs.push_back({query.body, &query.point, query.axis, 0}); });
        std::vector<BoundaryPointRelation> result;
        std::vector<std::optional<BoundaryNearestWitness>> unused;
        BoundaryQueryCounters measured;
        _data->Run(refs, QueryKind::Parity, result, unused, measured);
        if (counters)
            *counters = measured;
        return result;
    }
    std::vector<std::optional<BoundaryNearestWitness>> PreparedBoundaryQueries::NearestWithin(
        const std::vector<BoundaryNearestQuery> &queries, BoundaryQueryCounters *counters) const
    {
        DNDS_check_throw_info(_data, "empty prepared boundary queries");
        std::vector<QueryRef> refs;
        _data->context->LocalStage([&]
                                   {
            refs.reserve(queries.size());
            for (const auto &query : queries)
                refs.push_back({query.body, &query.point, 0, query.maximumDistance}); });
        std::vector<std::optional<BoundaryNearestWitness>> result;
        std::vector<BoundaryPointRelation> unused;
        BoundaryQueryCounters measured;
        _data->Run(refs, QueryKind::Nearest, unused, result, measured);
        if (counters)
            *counters = measured;
        return result;
    }
}
