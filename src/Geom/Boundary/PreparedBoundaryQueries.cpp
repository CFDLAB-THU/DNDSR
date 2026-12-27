#include "PreparedBoundaryQueries.hpp"
#include "NearestCandidates.hpp"
#include "DNDS/Core/OMP.hpp"
#include "Geom/Setup/MeshCredits.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "DNDS/Runtime/Communication/CommunicationPolicies.hpp"
#include "Geom/Setup/GatherRound.hpp"
#include <sstream>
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
            const Q::GeometryPoint &point;
            unsigned axis;
            real radius;
        };
        struct Packet
        {
            int peer;
            index query;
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
        auto Tie(const BoundaryPrimitive &primitive, bool catalog)
        {
            return std::make_tuple(primitive.boundaryLabel >= 0 ? primitive.boundaryLabel : primitive.sectionLabel,
                                   catalog ? primitive.id : primitive.sourceElement, primitive.piece);
        }

    }

    // Local predicates have no communication capability. Only the
    // protocol owner below keeps the standalone communication context.
    struct BoundarySearchIndex
    {
        BoundaryGeometry source;
        BoundaryQuerySettings settings;
        int peers;
        std::map<index, size_t> bodySlots;
        std::vector<index> sourceCounts, ownedRows;
        std::vector<Q::PreparedBoundarySimplex> simplices;
        std::vector<Q::PreparedBoundarySimplex> paritySimplices;
        std::unique_ptr<const BoundingBoxTree> localIndex;
        std::vector<RankBodyBounds> rankBounds;

        BoundarySearchIndex(BoundaryGeometry geometry, BoundaryQuerySettings options, int ranks)
            : source(std::move(geometry)), settings(options), peers(ranks) {}
        size_t BodySlot(index body) const
        {
            const auto found = bodySlots.find(body);
            DNDS_check_throw_info(found != bodySlots.end(), "boundary query names an unselected body");
            return found->second;
        }
        SpatialBox QueryBounds(const QueryRef &query, QueryKind kind) const
        {
            auto box = query.point.Bounds();
            if (kind == QueryKind::Nearest)
                box = box.Expanded(query.radius);
            else if (query.axis < unsigned(source.PhysicalDimension()))
                box.upper[query.axis] = std::max(box.upper[query.axis], source.Bodies()[BodySlot(query.body)].upper[query.axis]);
            else
            {
                const auto axis = query.axis - unsigned(source.PhysicalDimension());
                box.lower[axis] = std::min(box.lower[axis], source.Bodies()[BodySlot(query.body)].lower[axis]);
            }
            return {box.lower, box.upper};
        }
        std::vector<int> CandidatePeers(const QueryRef &query, QueryKind kind) const
        {
            const auto body = BodySlot(query.body);
            const auto point = query.point.Bounds();
            const auto &definition = source.Bodies()[body];
            if (kind == QueryKind::Parity)
                for (unsigned axis = 0; axis < unsigned(source.PhysicalDimension()); ++axis)
                    if (axis != query.axis % unsigned(source.PhysicalDimension()) &&
                        (point.upper[axis] < definition.lower[axis] || definition.upper[axis] < point.lower[axis]))
                        return {};
            const auto box = QueryBounds(query, kind);
            std::vector<int> peers;
            for (int rank = 0; rank < this->peers; ++rank)
            {
                const auto &candidate = rankBounds[size_t(rank) * source.Bodies().size() + body];
                if (candidate.present && Intersects(box, candidate.bounds))
                    peers.push_back(rank);
            }
            return peers;
        }
        void Validate(const QueryRef &query, QueryKind kind) const
        {
            BodySlot(query.body);
            const auto box = query.point.Bounds();
            box.Validate();
            DNDS_check_throw_info(source.PhysicalDimension() != 2 || (box.lower[2] == 0 && box.upper[2] == 0),
                                  "2D boundary query requires the XY plane");
            DNDS_check_throw_info(kind != QueryKind::Parity || query.axis < 2 * unsigned(source.PhysicalDimension()),
                                  "boundary parity axis outside dimension");
            DNDS_check_throw_info(kind != QueryKind::Nearest || (std::isfinite(query.radius) && query.radius >= 0),
                                  "boundary nearest radius must be finite and nonnegative");
            QueryBounds(query, kind);
        }

        struct Work
        {
            uint64_t candidates = 0, tests = 0;
        };
        using Answer = std::array<index, 4>;
        DNDS_LOCAL_OPERATOR Answer Evaluate(index id, const QueryRef &query, QueryKind kind, Work &stats) const
        {
            Validate(query, kind);
            const auto &point = query.point;
            Answer out{};
            out[0] = id;
            out[1] = query.body;
            out[2] = kind == QueryKind::Parity ? 0 : -1;
            out[3] = kind == QueryKind::Parity ? 0 : -1;
            std::optional<NearestCandidates> candidates;
            if (kind == QueryKind::Nearest)
                candidates.emplace(point, query.radius);
            localIndex->QueryBox(QueryBounds(query, kind), [&](index item)
                                 {
                            ++stats.candidates;
                            const auto primitive = source.Primitive(ownedRows[size_t(item)]);
                            if (primitive.bodyId != query.body)
                                return;
                            if (kind == QueryKind::Parity)
                            {
                                ++stats.tests;
                                const auto dimension = unsigned(source.PhysicalDimension());
                                const auto &parity = paritySimplices.empty() ? simplices : paritySimplices;
                                const auto ray = parity[size_t(item)].RayParity(point, int(dimension), query.axis % dimension,
                                                                                   query.axis < dimension ? 1 : -1);
                                out[2] ^= index(ray.crosses);
                                out[3] |= index(ray.originOnSurface);
                            }
                            else
                                candidates->Add(item, simplices[size_t(item)]); });
            if (candidates)
            {
                const auto ties = candidates->Closest([&](index i) -> const auto &
                                                      { return simplices[size_t(i)]; },
                                                      stats.tests);
                for (const auto &entry : ties)
                {
                    const index local = ownedRows[entry.first];
                    const auto primitive = source.Primitive(local);
                    if (out[2] < 0 || Tie(primitive, source.SupportsClassification()) < Tie(source.Primitive(out[2]), source.SupportsClassification()))
                    {
                        out[2] = local;
                        out[3] = primitive.id;
                    }
                }
            }
            return out;
        }
    };

    struct PreparedBoundaryQueries::Data : BoundarySearchIndex
    {
        std::shared_ptr<R::CommunicationContext> context;
        MPIInfo mpi;
        Data(BoundaryGeometry geometry, std::shared_ptr<R::CommunicationContext> communication, BoundaryQuerySettings options)
            : BoundarySearchIndex(std::move(geometry), options, MPIInfo(communication->Communicator()).size),
              context(std::move(communication)), mpi(context->Communicator()) {}
    };

    namespace
    {
        /// The directory contains one owned count followed by a present
        /// flag and an xyz box per body. Empty source ranks still publish.
        struct BoundaryDirectory
        {
            std::vector<uint64_t> rows;
            int width = 0;

            DNDS_LOCAL_OPERATOR static std::string Describe(const BoundaryGeometry &source, const BoundaryQuerySettings &settings)
            {
                DNDS_check_throw_info(settings.maximumRequestsPerRound > 0 && settings.maximumPointBytes > 0 &&
                                          settings.maximumRequestsPerRound <= size_t(INT64_MAX) / settings.maximumPointBytes &&
                                          (settings.localIndex == BoundingBoxBackend::Native || settings.localIndex == BoundingBoxBackend::CGAL),
                                      "invalid bounded boundary query settings");
                DNDS_check_throw_info(source.Bodies().size() <= size_t((INT_MAX - 1) / 7), "too many boundary groups");
                std::ostringstream out;
                out << source.PhysicalDimension() << '/' << source.GlobalPrimitiveCount() << '/' << source.Bodies().size()
                    << '/' << settings.maximumRequestsPerRound << '/' << settings.maximumPointBytes << '/'
                    << unsigned(settings.localIndex) << '/' << source.SupportsClassification();
                for (const auto &body : source.Bodies())
                {
                    out << '/' << body.id << '/' << body.primitives << '/' << body.components;
                    for (int axis = 0; axis < 3; ++axis)
                        out << '/' << Bits(body.lower[axis]) << '/' << Bits(body.upper[axis]);
                }
                return out.str();
            }

            DNDS_LOCAL_OPERATOR void Build(BoundarySearchIndex &data, int rank)
            {
                const auto &source = data.source;
                const auto &settings = data.settings;
                const int peers = data.peers;
                const auto &bodies = source.Bodies();
                std::vector<RankBodyBounds> localBounds(bodies.size());
                DNDS_check_throw_info(bodies.size() <= std::numeric_limits<size_t>::max() / size_t(peers), "boundary rank/body metadata overflow");
                data.rankBounds.resize(bodies.size() * size_t(peers));
                for (size_t body = 0; body < bodies.size(); ++body)
                    DNDS_check_throw_info(data.bodySlots.emplace(bodies[body].id, body).second, "duplicate boundary body identity");
                for (index row = 0; row < source.Size(); ++row)
                    if (source.Primitive(row).bodyId >= 0)
                        data.ownedRows.push_back(row);
                const size_t count = data.ownedRows.size();
                std::vector<SpatialBox> boxes(count);
                std::vector<std::optional<Q::PreparedBoundarySimplex>> prepared(count);
                const bool hasSymmetry = bool(source.Symmetry());
                std::vector<std::optional<Q::PreparedBoundarySimplex>> parityPrepared(hasSymmetry ? count : 0);
                OMP::ForSetupRows(0, index(count), [&](index item)
                                  {
                const auto geometry = source.Geometry(data.ownedRows[size_t(item)]);
                auto &exact = prepared[size_t(item)].emplace(Q::PreparedBoundarySimplex::Prepare(
                    Q::P1GeometryView(geometry.Type(), geometry.Coordinates().data(), geometry.Coordinates().cols())));
                const auto bounds = exact.Bounds();
                auto &box = boxes[size_t(item)];
                box = {bounds.lower, bounds.upper};
                if (hasSymmetry)
                {
                    const auto logical = source.PredicateGeometry(data.ownedRows[size_t(item)]);
                    const auto &parity = parityPrepared[size_t(item)].emplace(Q::PreparedBoundarySimplex::Prepare(
                        Q::P1GeometryView(logical.Type(), logical.Coordinates().data(), logical.Coordinates().cols())));
                    const auto logicalBounds = parity.Bounds();
                    box.Add(SpatialBox{logicalBounds.lower, logicalBounds.upper});
                } });
                data.simplices.reserve(count);
                if (hasSymmetry)
                    data.paritySimplices.reserve(count);
                for (size_t item = 0; item < count; ++item)
                {
                    const auto primitive = source.Primitive(data.ownedRows[item]);
                    auto &body = localBounds[data.BodySlot(primitive.bodyId)];
                    body.present = true;
                    body.bounds.Add(boxes[item]);
                    data.simplices.push_back(std::move(*prepared[item]));
                    if (hasSymmetry)
                        data.paritySimplices.push_back(std::move(*parityPrepared[item]));
                }
                data.localIndex = std::make_unique<const BoundingBoxTree>(boxes, settings.localIndex);
                width = int(1 + 7 * bodies.size());
                rows.resize(CheckedSize::Multiply(size_t(peers), size_t(width)));
                const size_t base = size_t(rank) * width;
                rows[base] = uint64_t(source.Size());
                for (size_t i = 0; i < bodies.size(); ++i)
                {
                    const auto &body = localBounds[i];
                    const size_t offset = base + 1 + 7 * i;
                    rows[offset] = uint64_t(body.present);
                    if (body.present)
                        for (int axis = 0; axis < 3; ++axis)
                        {
                            rows[offset + 1 + axis] = Bits(body.bounds.lower[axis]);
                            rows[offset + 4 + axis] = Bits(body.bounds.upper[axis]);
                        }
                }
            }

            DNDS_LOCAL_OPERATOR void Accept(BoundarySearchIndex &data) const
            {
                uint64_t total = 0;
                for (int rank = 0; rank < data.peers; ++rank)
                {
                    const size_t base = size_t(rank) * width;
                    const auto count = rows[base];
                    DNDS_check_throw_info(count <= uint64_t(INT64_MAX) - total, "boundary owned count overflow");
                    total += count;
                    data.sourceCounts.push_back(index(count));
                    const auto n = data.source.Bodies().size();
                    for (size_t i = 0; i < n; ++i)
                    {
                        auto &target = data.rankBounds[size_t(rank) * n + i];
                        const size_t offset = base + 1 + 7 * i;
                        target.present = rows[offset] != 0;
                        if (target.present)
                            for (int axis = 0; axis < 3; ++axis)
                            {
                                target.bounds.lower[axis] = Value(rows[offset + 1 + axis]);
                                target.bounds.upper[axis] = Value(rows[offset + 4 + axis]);
                            }
                    }
                }
                DNDS_check_throw_info(total == uint64_t(data.source.GlobalPrimitiveCount()), "boundary owned rows do not cover the source count");
            }
        };
    }

    std::vector<std::optional<PreparedBoundaryQueries>> PreparedBoundaryQueries::PrepareBatch(
        const std::shared_ptr<R::CommunicationContext> &control, const std::vector<std::optional<Input>> &inputs)
    {
        DNDS_check_throw_info(control, "boundary preparation requires an explicit control context");
        const MPIInfo mpi(control->Communicator());
        std::vector<R::CommunicationPolicies::Setting> settings;
        std::vector<std::optional<PreparedBoundaryQueries>> results;
        std::vector<std::shared_ptr<Data>> data;
        std::vector<BoundaryDirectory> directories;
        MPI::LocalStage(mpi, [&]
                        {
            settings.resize(inputs.size());
            results.resize(inputs.size());
            data.resize(inputs.size());
            directories.resize(inputs.size());
            for(size_t i=0;i<inputs.size();++i)
                if(const auto &in=inputs[i])
                {
                    DNDS_check_throw_info(in->context,"missing boundary query member context");
                    in->source.ValidateDistributedFor(*in->context);
                    settings[i]={nullptr,in->context->ChecksCollectivePreflight(),in->context->Communicator(),
                                 BoundaryDirectory::Describe(in->source,in->settings)};
                } });
        auto contexts = R::CommunicationPolicies::Prepare(mpi, settings);
        Setup::GatherRound gather(mpi, inputs.size(), 1);
        MPI::LocalStage(mpi, [&]
                        {
            for(size_t i=0;i<inputs.size();++i)
                if(const auto &in=inputs[i])
                {
                    data[i]=std::make_shared<Data>(in->source,contexts[i],in->settings);
                    directories[i].Build(*data[i],data[i]->mpi.rank);
                } });
        for (size_t i = 0; i < data.size(); ++i)
            if (data[i])
                gather.PostFixed(data[i]->mpi, directories[i].rows, directories[i].width, MPI_UINT64_T);
        gather.Wait();
        MPI::LocalStage(mpi, [&]
                        {
            for(size_t i=0;i<data.size();++i)
                if(data[i])
                {
                    directories[i].Accept(*data[i]);
                    results[i].emplace(PreparedBoundaryQueries(std::move(data[i])));
                } });
        return results;
    }

    PreparedBoundaryQueries PreparedBoundaryQueries::Prepare(BoundaryGeometry source,
                                                             std::shared_ptr<R::CommunicationContext> context,
                                                             BoundaryQuerySettings settings)
    {
        auto result = PrepareBatch(context, {Input{std::move(source), context, settings}});
        return std::move(*result.front());
    }

    /// One cursor per source and query kind. Exact point payloads are
    /// length-prefixed. All replies for a peer share one table of winning
    /// primitives, so repeated references cost one geometry row per round.
    struct BoundaryQueryBatch::Lane : Setup::MeshMember
    {
        using Data = BoundarySearchIndex;
        struct Request
        {
            const Input &input;
            QueryKind kind;
        };
        const Input &input;
        const Data &data;
        QueryKind kind;
        BoundaryQueryCounters measured;
        std::vector<QueryRef> queries;
        std::vector<BoundaryPointRelation> relations;
        std::vector<std::optional<BoundaryNearestWitness>> winners;
        std::vector<Packet> pending;
        std::vector<std::vector<index>> outbox, inbox;
        std::vector<std::vector<index>> sent;
        size_t nextQuery = 0, nextPeer = 0;
        std::vector<int> peers;
        std::shared_ptr<const std::string> encoded;

        explicit Lane(const Request &r)
            : MeshMember(r.input.boundary._data->mpi), input(r.input), data(*input.boundary._data), kind(r.kind)
        {
            if (kind == QueryKind::Parity)
            {
                DNDS_check_throw_info(input.points.empty() || data.source.SupportsClassification(),
                                      "nearest-only boundary patch union has no inside/outside classification");
                const auto dim = unsigned(data.source.PhysicalDimension());
                for (const auto &q : input.points)
                {
                    DNDS_check_throw_info(q.axis < dim && (q.direction == 1 || q.direction == -1), "invalid boundary parity direction");
                    queries.push_back({q.body, q.point, q.axis + (q.direction < 0 ? dim : 0), 0});
                }
                relations.resize(queries.size(), BoundaryPointRelation::Outside);
            }
            else
            {
                for (const auto &q : input.nearest)
                    queries.push_back({q.body, q.point, 0, q.maximumDistance});
                winners.resize(queries.size());
            }
            DNDS_check_throw_info(queries.size() <= size_t(INT64_MAX), "boundary query count overflow");
            for (const auto &q : queries)
            {
                data.Validate(q, kind);
                DNDS_check_throw_info(q.point.CanonicalEncoding().size() <= data.settings.maximumPointBytes,
                                      "boundary exact point exceeds configured payload cap");
            }
            measured.localQueries = queries.size();
        }
        std::string Describe() const
        {
            return std::to_string(unsigned(kind)) + "/" + std::to_string(Capacity()) + "/" +
                   std::to_string(data.settings.maximumPointBytes) + "/" + std::to_string(data.source.PhysicalDimension());
        }
        size_t Capacity() const { return data.settings.maximumRequestsPerRound; }

        DNDS_LOCAL_OPERATOR std::optional<Packet> Next()
        {
            while (nextPeer == peers.size())
            {
                if (nextQuery == queries.size())
                    return {};
                const auto &q = queries[nextQuery++];
                peers = data.CandidatePeers(q, kind);
                nextPeer = 0;
                encoded.reset();
            }
            if (!encoded)
                encoded = std::make_shared<const std::string>(queries[nextQuery - 1].point.CanonicalEncoding());
            ++measured.candidateRankRequests;
            return Packet{peers[nextPeer++], index(nextQuery - 1), encoded};
        }

        static size_t Words(size_t bytes) { return bytes / sizeof(index) + (bytes % sizeof(index) != 0); }

        DNDS_LOCAL_OPERATOR void Pack(Setup::MeshCredits<Lane> &credits)
        {
            outbox.assign(mpi.size, {});
            sent.clear();
            sent.resize(mpi.size);
            measured.peakPendingRequests = std::max(measured.peakPendingRequests, uint64_t(pending.size()));
            measured.controls += credits.Traffic(*this);
            measured.rounds += credits.Active(*this);
            uint64_t bytes = 0;
            credits.Pack(*this, [&](const Packet &p)
                         {
                const auto &q=queries.at(size_t(p.query));
                auto &dst=outbox.at(p.peer);
                const auto n=p.encoded->size();
                dst.insert(dst.end(),{p.query,q.body,index(q.axis),index(Bits(q.radius)),index(n)});
                const auto begin = dst.size();
                dst.resize(CheckedSize::Add(begin,Words(n)));
                std::memcpy(dst.data()+begin,p.encoded->data(),n);
                sent[p.peer].push_back(p.query);
                bytes+=n;
                ++measured.headers.issuedRows;
                if (p.peer!=mpi.rank)
                {
                    measured.pointSentBytes+=n;
                    ++measured.headers.sentRows;
                    measured.headers.sentBytes+=5*sizeof(index);
                } });
            measured.peakPointBytes = std::max(measured.peakPointBytes, bytes);
            // Do not keep an exact encoding per inactive slot when a
            // different query kind borrows the next round's allowance.
            encoded.reset();
        }

        /// A receiver only exports a primitive in response to a winning
        /// reference from the current grant. The request and reply lists
        /// use the same order within each mesh peer.
        DNDS_LOCAL_OPERATOR void Answer()
        {
            struct Item
            {
                int peer;
                index id, body;
                unsigned axis;
                real radius;
                std::string point;
            };
            std::vector<Item> items;
            uint64_t bytes = 0;
            for (int peer = 0; peer < mpi.size; ++peer)
            {
                const auto &src = inbox[peer];
                for (size_t i = 0; i < src.size();)
                {
                    DNDS_check_throw_info(src.size() - i >= 5 && src[i] >= 0 && src[i + 2] >= 0 && src[i + 2] <= UINT_MAX,
                                          "invalid boundary request header");
                    const size_t n = size_t(src[i + 4]);
                    DNDS_check_throw_info(n <= data.settings.maximumPointBytes && Words(n) <= src.size() - i - 5 &&
                                              items.size() < Capacity(),
                                          "invalid credited boundary point");
                    auto &item = items.emplace_back(Item{peer, src[i], src[i + 1], unsigned(src[i + 2]), Value(uint64_t(src[i + 3])), std::string(n, '\0')});
                    std::memcpy(item.point.data(), src.data() + i + 5, n);
                    i += 5 + Words(n);
                    bytes += n;
                    if (peer != mpi.rank)
                    {
                        measured.pointReceivedBytes += n;
                        ++measured.headers.receivedRows;
                        measured.headers.receivedBytes += 5 * sizeof(index);
                    }
                }
            }
            measured.peakPointBytes = std::max(measured.peakPointBytes, bytes);
            measured.peakReceivedRequests = std::max(measured.peakReceivedRequests, uint64_t(items.size()));
            measured.servedRequests += items.size();
            std::vector<Data::Work> work(items.size());
            std::vector<Data::Answer> answers(items.size());
            const int workers = int(std::min<index>(OMP::DistributedThreads(), 1 + index(items.size()) / 32));
            OMP::ForSetupRowsWithThreads(0, index(items.size()), workers, [&](index i)
                                         {
                const auto &item=items[i];
                const auto point=Q::GeometryPoint::FromCanonicalEncoding(item.point,data.settings.maximumPointBytes);
                answers[i]=data.Evaluate(item.id,{item.body,point,item.axis,item.radius},kind,work[i]); });
            outbox.assign(mpi.size, {});
            std::map<index, index> unique;
            uint64_t served = 0;
            for (size_t i = 0; i < items.size(); ++i)
            {
                const int peer = items[i].peer;
                if (!i || peer != items[i - 1].peer)
                    unique.clear();
                auto &dst = outbox[peer];
                const auto &answer = answers[i];
                measured.localCandidates += work[i].candidates;
                measured.exactPrimitiveTests += work[i].tests;
                dst.insert(dst.end(), answer.begin(), answer.end());
                if (peer != mpi.rank)
                {
                    ++measured.headers.sentRows;
                    measured.headers.sentBytes += 4 * sizeof(index);
                }
                const index row = answer[2];
                if (kind == QueryKind::Parity || row < 0 || !unique.emplace(row, answer[3]).second)
                    continue;
                ++served;
                const auto before = dst.size();
                const auto p = data.source.Primitive(row);
                dst.insert(dst.end(), {p.id, p.sourceElement, p.sectionLabel, p.boundaryLabel, p.bodyId, index(p.sourceType), p.piece});
                const auto geometry = data.source.Geometry(row);
                for (int j = 0; j < geometry.points.size(); ++j)
                    dst.push_back(index(Bits(geometry.points.data()[j])));
                dst.push_back(index(Bits(data.source.RepresentationError(row))));
                if (peer != mpi.rank)
                    measured.winnerSentBytes += (dst.size() - before) * sizeof(index);
            }
            measured.peakServedWinnerRows = std::max(measured.peakServedWinnerRows, served);
        }

        DNDS_LOCAL_OPERATOR void Consume()
        {
            const int dim = data.source.PhysicalDimension();
            struct Winner
            {
                BoundaryPrimitive primitive;
                Q::PreparedBoundarySimplex simplex;
                real error;
            };
            uint64_t fetched = 0;
            for (int peer = 0; peer < mpi.size; ++peer)
            {
                std::map<index, Winner> unique;
                const auto &src = inbox[peer];
                size_t i = 0;
                for (index id : sent[peer])
                {
                    const auto &q = queries.at(size_t(id));
                    DNDS_check_throw_info(src.size() - i >= 4 && src[i] == id && src[i + 1] == q.body, "missing or mismatched boundary answer");
                    const index row = src[i + 2], second = src[i + 3];
                    i += 4;
                    if (peer != mpi.rank)
                    {
                        ++measured.headers.receivedRows;
                        measured.headers.receivedBytes += 4 * sizeof(index);
                    }
                    if (kind == QueryKind::Parity)
                    {
                        DNDS_check_throw_info((row == 0 || row == 1) && (second == 0 || second == 1), "invalid parity flags");
                        auto &r = relations[id];
                        if (second)
                            r = BoundaryPointRelation::Boundary;
                        else if (row && r != BoundaryPointRelation::Boundary)
                            r = r == BoundaryPointRelation::Inside ? BoundaryPointRelation::Outside : BoundaryPointRelation::Inside;
                        continue;
                    }
                    if (row < 0)
                    {
                        DNDS_check_throw_info(row == -1 && second == -1, "invalid nearest miss");
                        continue;
                    }
                    DNDS_check_throw_info(row < data.sourceCounts[peer] && second >= 0, "invalid nearest reference");
                    ++measured.winnerReferences;
                    auto it = unique.find(row);
                    if (it == unique.end())
                    {
                        const size_t width = 8 + 3 * dim;
                        DNDS_check_throw_info(src.size() - i >= width && fetched < Capacity(), "incomplete boundary winner");
                        ++fetched;
                        BoundaryPrimitive p{src[i], src[i + 1], src[i + 2], src[i + 3], src[i + 4], Elem::ElemType(src[i + 5]), src[i + 6]};
                        std::array<real, 9> xyz{};
                        for (int j = 0; j < 3 * dim; ++j)
                            xyz[j] = Value(uint64_t(src[i + 7 + j]));
                        auto simplex = Q::PreparedBoundarySimplex::Prepare(Q::P1GeometryView(dim == 2 ? Elem::Line2 : Elem::Tri3, xyz.data(), dim));
                        it = unique.emplace(row, Winner{p, std::move(simplex), Value(uint64_t(src[i + width - 1]))}).first;
                        i += width;
                        if (peer != mpi.rank)
                            measured.winnerReceivedBytes += width * sizeof(index);
                    }
                    const auto &hit = it->second;
                    DNDS_check_throw_info(hit.primitive.id == second && hit.primitive.bodyId == q.body, "mismatched boundary winner");
                    auto closest = hit.simplex.ClosestPoint(q.point);
                    DNDS_check_throw_info(closest.WithinDistance(q.radius), "boundary winner exceeds radius");
                    auto &winner = winners[id];
                    const int cmp = winner ? closest.CompareDistance(winner->closest) : -1;
                    const bool catalog = data.source.SupportsClassification();
                    if (cmp < 0 || (cmp == 0 && Tie(hit.primitive, catalog) < Tie(winner->primitive, catalog)))
                        winner.emplace(BoundaryNearestWitness{hit.primitive, peer, row, std::move(closest), hit.error});
                }
                DNDS_check_throw_info(i == src.size(), "extra boundary reply data");
            }
            measured.uniqueWinnerFetches += fetched;
            measured.peakWinnerFetchRows = std::max(measured.peakWinnerFetchRows, fetched);
            sent.clear();
            inbox.clear();
        }
    };

    void BoundaryQueryBatch::Run(const std::shared_ptr<R::CommunicationContext> &control, const std::vector<Slot> &slots)
    {
        DNDS_check_throw_info(control, "boundary queries require an explicit control context");
        const MPIInfo mpi(control->Communicator());
        std::vector<std::optional<Lane::Request>> requests;
        MPI::LocalStage(mpi, [&]
                        {
            requests.resize(CheckedSize::Multiply(slots.size(),size_t(2)));
            for(size_t i=0;i<slots.size();++i)
                if(slots[i])
                {
                    DNDS_check_throw_info(slots[i]->boundary._data,"missing boundary data");
                    requests[2*i].emplace(Lane::Request{*slots[i],QueryKind::Parity});
                    requests[2*i+1].emplace(Lane::Request{*slots[i],QueryKind::Nearest});
                } });
        Setup::MeshGroup<Lane> batch(mpi, control, requests);
        using Exchange = Setup::MeshRecords<Lane, Setup::PeerMessage>;
        using Reply = Setup::MeshPhase<&Lane::Answer, Exchange, &Lane::Consume>;
        for (uint64_t round = 0;; ++round)
        {
            Setup::MeshCredits<Lane> credits;
            if (!credits.Prepare(batch, round))
                break;
            MPI::LocalStage(mpi, [&]
                            { for (Lane &lane:batch.members) lane.Pack(credits); });
            auto posted = Exchange::Submit(batch);
            posted.Wait();
            Setup::RunMeshPhases<Reply>(batch);
        }
        for (Lane &lane : batch.members)
            if (lane.kind == QueryKind::Parity)
            {
                lane.input.relations = std::move(lane.relations);
                lane.input.parityCounters = lane.measured;
            }
            else
            {
                lane.input.winners = std::move(lane.winners);
                lane.input.nearestCounters = lane.measured;
            }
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
        Setup::AgreeControl(_data->context, std::array<uint64_t, 1>{uint64_t(QueryKind::Parity)});
        _data->context->Preflight(_data->source.SupportsClassification(), "nearest-only boundary patch union has no inside/outside classification");
        std::vector<BoundaryPointRelation> result;
        std::vector<std::optional<BoundaryNearestWitness>> unused;
        BoundaryQueryCounters measured, other;
        const std::vector<BoundaryNearestQuery> empty;
        BoundaryQueryBatch::Run(_data->context, {BoundaryQueryBatch::Input{*this, queries, empty, result, unused, measured, other}});
        if (counters)
            *counters = measured;
        return result;
    }
    std::vector<std::optional<BoundaryNearestWitness>> PreparedBoundaryQueries::NearestWithin(
        const std::vector<BoundaryNearestQuery> &queries, BoundaryQueryCounters *counters) const
    {
        DNDS_check_throw_info(_data, "empty prepared boundary queries");
        Setup::AgreeControl(_data->context, std::array<uint64_t, 1>{uint64_t(QueryKind::Nearest)});
        std::vector<std::optional<BoundaryNearestWitness>> result;
        std::vector<BoundaryPointRelation> unused;
        BoundaryQueryCounters measured, other;
        const std::vector<BoundaryPointQuery> empty;
        BoundaryQueryBatch::Run(_data->context, {BoundaryQueryBatch::Input{*this, empty, queries, unused, result, other, measured}});
        if (counters)
            *counters = measured;
        return result;
    }
}
