#include "WallPointBatch.hpp"
#include "Geom/Setup/GatherRound.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "DNDS/Core/Span.hpp"
#include "Geom/Elements/Geometry/P1BoundaryQueries.hpp"
#include "Geom/Spatial/BoundingBoxTree.hpp"
#include "Geom/Setup/QueryRound.hpp"
#include "DNDS/Core/OMP.hpp"
#include <cfenv>
#include <cstring>
#include <numeric>
#include <tuple>

namespace DNDS::Geom
{
    void NodalWallHit::AddError(real extra)
    {
        DNDS_check_throw_info(std::isfinite(extra) && extra >= 0 &&
                                  (absoluteError == unavailable || (std::isfinite(absoluteError) && absoluteError >= 0)),
                              "invalid wall distance uncertainty");
        if (absoluteError != unavailable)
            absoluteError = ElementsGeometry::NonnegativeSumUpper(absoluteError, extra);
    }

    namespace WallSearchDetail
    {
        namespace
        {
            namespace Q = ElementsGeometry;
            constexpr size_t nodeWords = 13, patchWords = 11;
            constexpr real infinity = std::numeric_limits<real>::infinity();
            using Words = std::vector<uint64_t>;
            using WordView = SpanView<const uint64_t>;
            using Request = std::pair<int, std::array<uint64_t, 1>>;

            uint64_t Bits(real x)
            {
                uint64_t result;
                static_assert(sizeof(result) == sizeof(x));
                std::memcpy(&result, &x, sizeof(x));
                return result;
            }
            real Value(uint64_t x)
            {
                real result;
                std::memcpy(&result, &x, sizeof(x));
                return result;
            }
            real Down(real x) { return x > 0 ? std::nextafter(x, real(0)) : 0; }
            real Up(real x) { return std::nextafter(x, infinity); }

            // One directed step for each rounded operation. Never prune equality.
            real Lower(const SpatialBox &box, const tPoint &point)
            {
                real sum = 0;
                for (int i = 0; i < 3; ++i)
                {
                    const real d = Down(std::max(box.lower[i] - point[i], point[i] - box.upper[i]));
                    sum = Down(sum + Down(d * d));
                }
                return sum;
            }
            real Upper(const tPoint &a, const tPoint &b)
            {
                real sum = 0;
                for (int i = 0; i < 3; ++i)
                {
                    const auto d = Up(std::abs(a[i] - b[i]));
                    sum = Up(sum + Up(d * d));
                }
                return sum;
            }

            struct Node
            {
                SpatialBox box;
                tPoint witness;
                index first = -1, second = -1, item = -1;
                bool Leaf() const { return item >= 0; }
            };
            // Packed binary tree used for both the wall primitives and the
            // rank-local query groups. Node ordinals live only for this call.
            class Tree
            {
                std::vector<Node> _nodes;
                index Build(const std::vector<Node> &leaves, std::vector<index> &order, size_t begin, size_t end)
                {
                    const index id = index(_nodes.size());
                    auto &node = _nodes.emplace_back();
                    if (end - begin == 1)
                    {
                        node = leaves[order[begin]];
                        return id;
                    }
                    for (size_t i = begin; i < end; ++i)
                        node.box.Add(leaves[order[i]].box);
                    Eigen::Index axis = 0;
                    (node.box.upper - node.box.lower).maxCoeff(&axis);
                    const auto middle = begin + (end - begin) / 2;
                    std::nth_element(order.begin() + begin, order.begin() + middle, order.begin() + end, [&](index a, index b)
                                     {
                        const real x=leaves[a].witness[axis],y=leaves[b].witness[axis];
                        return x==y ? a<b : x<y; });
                    node.first = Build(leaves, order, begin, middle);
                    node.second = Build(leaves, order, middle, end);
                    node.witness = _nodes[node.first].witness;
                    return id;
                }

            public:
                Tree() = default;
                explicit Tree(const std::vector<Node> &leaves)
                {
                    if (leaves.empty())
                        return;
                    DNDS_check_throw_info(leaves.size() <= size_t(INT64_MAX / 2), "wall BVH index overflow");
                    _nodes.reserve(leaves.size() * 2 - 1);
                    std::vector<index> order(leaves.size());
                    std::iota(order.begin(), order.end(), index(0));
                    Build(leaves, order, 0, order.size());
                }
                size_t Size() const { return _nodes.size(); }
                const Node &operator[](index i) const { return _nodes.at(size_t(i)); }

                template <class Visit>
                void Nearest(index id, const tPoint &x, real &bound, Visit &visit) const
                {
                    const auto &node = _nodes[id];
                    if (Lower(node.box, x) > bound)
                        return;
                    if (node.Leaf())
                    {
                        visit(node.item, bound);
                        return;
                    }
                    auto a = node.first, b = node.second;
                    if (_nodes[a].box.SquaredDistance(x) > _nodes[b].box.SquaredDistance(x))
                        std::swap(a, b);
                    Nearest(a, x, bound, visit);
                    Nearest(b, x, bound, visit);
                }
                bool Intersects(const SpatialBox &box, index id = 0) const
                {
                    if (_nodes.empty())
                        return false;
                    const auto &node = _nodes[id];
                    return node.box.Intersects(box) && (node.Leaf() || Intersects(box, node.first) || Intersects(box, node.second));
                }
                // Size before allocating the in-place prefix. The depth cap
                // keeps the largest tree prefix below MPI's int count limit.
                size_t PrefixWords(index id, int remaining) const
                {
                    const auto &node = (*this)[id];
                    if (node.Leaf() || remaining == 0)
                        return nodeWords;
                    return nodeWords + PrefixWords(node.first, remaining - 1) + PrefixWords(node.second, remaining - 1);
                }
                void Emit(index id, int remaining, Words &out) const
                {
                    const auto &node = (*this)[id];
                    out.insert(out.end(), {uint64_t(id), uint64_t(node.first + 1), uint64_t(node.second + 1), uint64_t(node.item + 1)});
                    for (const tPoint *v : {&node.box.lower, &node.box.upper, &node.witness})
                        for (int i = 0; i < 3; ++i)
                            out.push_back(Bits((*v)[i]));
                    if (!node.Leaf() && remaining > 0)
                    {
                        Emit(node.first, remaining - 1, out);
                        Emit(node.second, remaining - 1, out);
                    }
                }
            };

            Node Decode(WordView p)
            {
                Node node;
                node.first = index(p[1]) - 1;
                node.second = index(p[2]) - 1;
                node.item = index(p[3]) - 1;
                for (int i = 0; i < 3; ++i)
                {
                    node.box.lower[i] = Value(p[4 + i]);
                    node.box.upper[i] = Value(p[7 + i]);
                    node.witness[i] = Value(p[10 + i]);
                }
                return node;
            }
            Tree PatchTree(const std::vector<WallPatch> &patches, int vertices)
            {
                std::vector<Node> leaves(patches.size());
                for (size_t i = 0; i < patches.size(); ++i)
                {
                    const auto &patch = patches[i];
                    DNDS_check_throw_info(patch.source >= 0 && patch.piece >= 0 && patch.xyz.allFinite(), "invalid wall patch identity or coordinate");
                    auto &leaf = leaves[i];
                    leaf.item = index(i);
                    leaf.witness = patch.xyz.col(0);
                    for (int j = 0; j < vertices; ++j)
                        leaf.box.Add(tPoint(patch.xyz.col(j)));
                }
                return Tree(leaves);
            }
            // Each prefix contains only boxes, one actual wall vertex per
            // record, and source-local handles. Never replicate the leaf geometry.
            struct Directory
            {
                Words words;
                std::vector<int> counts, starts;
            };
            Tree Witnesses(const Directory &prefix)
            {
                // A nearest available vertex suffices for an upper bound. A
                // BVH over the prefix witnesses avoids a points x ranks scan.
                std::vector<Node> samples;
                for (size_t i = 0; i < prefix.words.size(); i += nodeWords)
                {
                    const auto witness = Decode({prefix.words.data() + i, nodeWords}).witness;
                    auto &s = samples.emplace_back();
                    s.item = index(samples.size() - 1);
                    s.witness = witness;
                    s.box.Add(witness);
                }
                return Tree(samples);
            }

            Tree QuerySupport(const Directory &prefix, const Tree &witnesses, const std::vector<tPoint> &points)
            {
                std::vector<Node> boxes(points.size());
                OMP::ForSetupRows(0, index(points.size()), [&](index i)
                                  {
                    const auto &point = points[i];
                    real bound = infinity;
                    auto visit = [&](index id, real &b)
                    { b = std::min(b, Upper(Decode({prefix.words.data() + size_t(id) * nodeWords, nodeWords}).witness, point)); };
                    witnesses.Nearest(0, point, bound, visit);
                    const real radius = Up(std::sqrt(bound));
                    auto &box = boxes[i];
                    box.item = index(i);
                    box.witness = point;
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        box.box.lower[axis] = std::nextafter(point[axis] - radius, -infinity);
                        box.box.upper[axis] = Up(point[axis] + radius);
                    } });
                return Tree(boxes);
            }

            using Simplex = Q::PreparedBoundarySimplex;
            std::vector<Simplex> PreparePatches(const std::vector<WallPatch> &patches, int vertices)
            {
                std::vector<Simplex> result;
                result.reserve(patches.size());
                for (const auto &p : patches)
                    result.push_back(Simplex::Prepare(Q::P1GeometryView(vertices == 2 ? Elem::Line2 : Elem::Tri3,
                                                                        p.xyz.data(), vertices)));
                return result;
            }

            // Only the exact winner of each local query survives a remote
            // batch. Never break a tie with a rounded distance or arrival order.
            struct Minimum
            {
                std::optional<Q::BoundaryClosestWitness> winner;
                index source = -1, piece = -1;
                uint64_t tests = 0;

                void Add(const Tree &tree, const std::vector<WallPatch> &patches,
                         const std::vector<Simplex> &exact, const tPoint &x)
                {
                    if (!tree.Size())
                        return;
                    const auto query = Q::GeometryPoint::FromCoordinates(x);
                    real bound = winner ? winner->SquaredDistance().upper : infinity;
                    auto visit = [&](index id, real &limit)
                    {
                        ++tests;
                        auto candidate = exact[id].ClosestPoint(query);
                        limit = std::min(limit, candidate.SquaredDistance().upper);
                        const int cmp = winner ? candidate.CompareDistance(*winner) : -1;
                        const auto &p = patches[id];
                        if (cmp < 0 || (cmp == 0 && std::tie(p.source, p.piece) < std::tie(source, piece)))
                        {
                            source = p.source;
                            piece = p.piece;
                            winner = std::move(candidate);
                        }
                    };
                    tree.Nearest(0, x, bound, visit);
                }

                NodalWallHit Result(const tPoint &x) const
                {
                    DNDS_check_throw_info(winner, "no acquired geometry for wall search");
                    const auto interval = winner->Distance();
                    NodalWallHit hit;
                    hit.source = source;
                    hit.piece = piece;
                    hit.displacement = x - winner->Point().Approximate().value;
                    hit.distance = hit.displacement.norm();
                    DNDS_check_throw_info(std::isfinite(hit.distance) && std::isfinite(interval.upper),
                                          "unrepresentable certified wall minimum");
                    hit.absoluteError = Up(std::max({real(0), hit.distance - interval.lower, interval.upper - hit.distance}));
                    return hit;
                }
            };

            // A selection borrows one point set and its original mesh ordering.
            // The controller alone translates peers and posts communication.
            // Subtrees are disjoint, so no descendant or leaf is requested
            // twice within a point batch. Ties use persistent identity only.
            struct Selection : Setup::MeshMember
            {
                const DistributedSource &input;
                const WallSelection &source;
                const WallSearchOptions &options;
                Tree owned, witnesses, queries;
                Directory prefix;
                std::vector<Simplex> ownedPatches;
                std::vector<tPoint> partPoints;
                std::vector<Minimum> minima;
                std::vector<Request> seen, frontier, leaves, current;
                std::vector<WallPatch> acquired;
                NodalWallResult result;
                int depth, waves;
                size_t chunk = 0, begin = 0, capacity = 0, burst = 0;
                size_t cursor = 0, count = 0, maxWords = 0;
                uint64_t cached = 0, wireRound = 0, incoming = 0, outgoing = 0;
                enum Phase
                {
                    Done,
                    Patches,
                    Descend,
                    Flush
                };
                int phase = Done;

                explicit Selection(const DistributedSource &in)
                    : MeshMember(in.mpi), input(in), source(in.wall), options(in.options), depth(options.replyDepth),
                      waves(in.concurrency == 1 ? mpi.size : std::min(mpi.size, std::max(in.concurrency, 1))) {}

                DNDS_LOCAL_OPERATOR std::string Describe() const
                {
                    DNDS_check_throw_info((source.vertices == 2 || source.vertices == 3) &&
                                              input.concurrency >= 0 && input.pointBatchSize >= 0 &&
                                              options.prefixDepth >= 0 && options.prefixDepth <= 20 &&
                                              options.replyDepth > 0 && options.replyDepth <= 16 &&
                                              options.prefixBytes >= 0 && options.requestBytes >= 8 &&
                                              options.replyBytes >= index(2 * nodeWords * 8),
                                          "invalid distributed wall search controls");
                    return fmt::format("{}/{}/{}/{}/{}/{}/{}/{}/{}", source.vertices, options.prefixDepth, options.replyDepth,
                                       options.requestBytes, options.replyBytes, options.prefixBytes, input.concurrency,
                                       input.pointBatchSize, source.name);
                }

                DNDS_LOCAL_OPERATOR void PrepareOwner()
                {
                    DNDS_check_throw_info(std::fegetround() == FE_TONEAREST, "wall certification requires round-to-nearest");
                    for (const auto &x : input.points)
                        DNDS_check_throw_info(x.allFinite(), "nonfinite wall query");
                    owned = PatchTree(source.patches, source.vertices);
                    result.owned.resize(input.points.size());
                    result.name = source.name;
                    const size_t words = owned.Size() ? owned.PrefixWords(0, options.prefixDepth) : 0;
                    DNDS_check_throw_info(words <= size_t(INT_MAX) && words <= size_t(options.prefixBytes) / 8,
                                          "wall BVH local prefix exceeds budget");
                    prefix.counts.resize(mpi.size);
                    prefix.counts[mpi.rank] = int(words);
                }

                DNDS_LOCAL_OPERATOR void PreparePrefix()
                {
                    prefix.starts.resize(size_t(mpi.size) + 1);
                    for (int rank = 0; rank < mpi.size; ++rank)
                    {
                        const int words = prefix.counts[rank];
                        DNDS_check_throw_info(words >= 0 && words <= INT_MAX - prefix.starts[rank],
                                              "gathered wall prefix count overflow");
                        prefix.starts[rank + 1] = prefix.starts[rank] + words;
                    }
                    const size_t total = size_t(prefix.starts.back());
                    DNDS_check_throw_info(total <= size_t(options.prefixBytes) / 8, "gathered wall prefix exceeds budget");
                    prefix.words.reserve(total);
                    prefix.words.resize(prefix.starts[mpi.rank]);
                    if (owned.Size())
                        owned.Emit(0, options.prefixDepth, prefix.words);
                    DNDS_check_throw_info(prefix.words.size() == size_t(prefix.starts[mpi.rank + 1]), "wall prefix length mismatch");
                    prefix.words.resize(total);
                }

                size_t NodeReplyWords() const { return ((size_t(2) << depth) - 2) * nodeWords; }

                DNDS_LOCAL_OPERATOR size_t PrepareQueries()
                {
                    if (prefix.words.empty())
                        return 0;
                    witnesses = Witnesses(prefix);
                    ownedPatches = PreparePatches(source.patches, source.vertices);
                    result.counters.prefixBytes = prefix.words.size() * sizeof(uint64_t);
                    while (NodeReplyWords() > size_t(options.replyBytes) / sizeof(uint64_t))
                        --depth;
                    const auto bytes = size_t(options.replyBytes);
                    const bool streamed = input.pointBatchSize != 0;
                    capacity = streamed ? bytes / (patchWords * sizeof(uint64_t)) : std::numeric_limits<size_t>::max();
                    burst = std::max(size_t(1), capacity >> depth);
                    if (streamed)
                        seen.resize(std::min(size_t(65536), bytes / sizeof(Request)), Request{-1, {0}});
                    chunk = streamed ? size_t(input.pointBatchSize) : std::max(size_t(1), input.points.size());
                    const size_t chunks = input.points.size() / chunk + (input.points.size() % chunk != 0);
                    return CheckedSize::Multiply(chunks, size_t(waves));
                }

                void Prune(int peer, WordView words, index &position, int remaining)
                {
                    DNDS_check_throw_info(position >= 0 && words.size() - position >= index(nodeWords), "truncated wall BVH reply");
                    const auto id = words[position];
                    const auto node = Decode(words.Subspan(position, nodeWords));
                    position += nodeWords;
                    if (!node.Leaf() && remaining > 0)
                    {
                        Prune(peer, words, position, remaining - 1);
                        Prune(peer, words, position, remaining - 1);
                    }
                    else if (queries.Intersects(node.box))
                    {
                        if (node.Leaf())
                            leaves.push_back({peer, {uint64_t(node.item)}});
                        else
                            frontier.push_back({peer, {id}});
                    }
                }

                void Evaluate(const Tree &tree, const std::vector<WallPatch> &patches, const std::vector<Simplex> &exact)
                {
                    OMP::ForSetupRows(0, index(partPoints.size()), [&](index i)
                                      { minima[i].Add(tree, patches, exact, partPoints[i]); });
                }

                DNDS_LOCAL_OPERATOR void Start(size_t epoch)
                {
                    if (!chunk || mpi.rank % waves != int(epoch % waves))
                        return;
                    const size_t part = epoch / waves;
                    if (input.points.empty() || part > (input.points.size() - 1) / chunk)
                        return;
                    begin = part * chunk;
                    const size_t end = begin + std::min(chunk, input.points.size() - begin);
                    partPoints.assign(input.points.begin() + begin, input.points.begin() + end);
                    minima.resize(partPoints.size());
                    queries = QuerySupport(prefix, witnesses, partPoints);
                    Evaluate(owned, source.patches, ownedPatches);
                    for (int peer = 0; peer < mpi.size; ++peer)
                        if (peer != mpi.rank && prefix.counts[peer])
                        {
                            index position = 0;
                            Prune(peer, {prefix.words.data() + prefix.starts[peer], prefix.counts[peer]}, position, options.prefixDepth);
                            DNDS_check_throw_info(position == prefix.counts[peer], "malformed wall prefix");
                        }
                }

                DNDS_LOCAL_OPERATOR int Need()
                {
                    if (!chunk)
                        return Done;
                    cached = result.counters.prefixBytes + (queries.Size() + owned.Size() + witnesses.Size()) * sizeof(Node) +
                             (frontier.capacity() + leaves.capacity() + seen.capacity()) * sizeof(Request) +
                             ownedPatches.size() * sizeof(Simplex) + minima.size() * sizeof(Minimum);
                    result.counters.peakCachedBytes = std::max(result.counters.peakCachedBytes, cached);
                    if (leaves.size() >= capacity)
                        return Flush;
                    if (!frontier.empty())
                        return Descend;
                    return leaves.empty() ? Done : Patches;
                }

                DNDS_LOCAL_OPERATOR void BeginPull(int next, size_t allowance)
                {
                    phase = next;
                    cursor = count = 0;
                    if (phase == Done)
                        return;
                    if (phase == Descend)
                    {
                        // Detach pending work before any descendant can be
                        // appended by a partial response.
                        count = std::min(frontier.size(), burst);
                        const auto first = frontier.end() - count;
                        current.assign(first, frontier.end());
                        frontier.erase(first, frontier.end());
                        maxWords = NodeReplyWords();
                    }
                    else
                    {
                        count = std::min(allowance, leaves.size());
                        acquired.reserve(count);
                        maxWords = patchWords;
                    }
                    result.counters.requestedIds += count;
                }

                size_t Credits() const
                {
                    return std::min(size_t(options.requestBytes) / sizeof(uint64_t),
                                    size_t(options.replyBytes) / sizeof(uint64_t) / maxWords);
                }

                // Pack a checked (local handle, slot) pair in the same one
                // word request. Neither original facet nor piece IDs change.
                Request Next(uint64_t width)
                {
                    const auto &request = phase == Descend ? current.at(cursor) : leaves.at(leaves.size() - cursor - 1);
                    ++cursor;
                    const uint64_t code = CheckedSize::Add(CheckedSize::Multiply(request.second[0], width), uint64_t(slot));
                    return {controlRanks.at(request.first), {code}};
                }

                void Record(uint64_t round, size_t words, bool received)
                {
                    if (round != wireRound)
                    {
                        incoming = outgoing = 0;
                        wireRound = round;
                    }
                    const uint64_t bytes = words * sizeof(uint64_t);
                    auto &stats = result.counters;
                    if (received)
                    {
                        stats.requestBytes += sizeof(uint64_t);
                        stats.replyBytes += bytes;
                    }
                    auto &total = received ? incoming : outgoing;
                    total += bytes;
                    DNDS_check_throw_info(total <= uint64_t(options.replyBytes), "wall BVH reply budget exceeded");
                    stats.peakOwnerBytes = std::max(stats.peakOwnerBytes, total);
                }

                DNDS_LOCAL_OPERATOR void Execute(uint64_t row, Words &out, uint64_t round)
                {
                    DNDS_check_throw_info(phase != Done, "unexpected wall request");
                    if (phase == Descend)
                    {
                        const auto &node = owned[CheckedSize::Cast<index>(row)];
                        DNDS_check_throw_info(!node.Leaf(), "invalid BVH descent request");
                        owned.Emit(node.first, depth - 1, out);
                        owned.Emit(node.second, depth - 1, out);
                    }
                    else
                    {
                        const auto &piece = source.patches.at(size_t(row));
                        out.push_back(uint64_t(piece.source));
                        out.push_back(uint64_t(piece.piece));
                        for (int j = 0; j < 9; ++j)
                            out.push_back(Bits(piece.xyz.data()[j]));
                    }
                    DNDS_check_throw_info(out.size() <= maxWords, "oversize wall BVH reply");
                    Record(round, out.size(), false);
                }

                DNDS_LOCAL_OPERATOR void Consume(int rank, uint64_t handle, WordView row, uint64_t round)
                {
                    const int peer = memberRanks.at(rank);
                    DNDS_check_throw_info(peer >= 0 && phase != Done && size_t(row.size()) <= maxWords, "unexpected wall reply");
                    Record(round, row.size(), true);
                    auto &stats = result.counters;
                    if (phase == Descend)
                    {
                        index position = 0;
                        Prune(peer, row, position, depth - 1);
                        Prune(peer, row, position, depth - 1);
                        DNDS_check_throw_info(position == row.size(), "malformed BVH reply");
                        stats.acquiredNodes += row.size() / nodeWords;
                        return;
                    }
                    DNDS_check_throw_info(row.size() == patchWords, "malformed wall patch reply");
                    auto &patch = acquired.emplace_back();
                    patch.source = index(row[0]);
                    patch.piece = index(row[1]);
                    for (int j = 0; j < 9; ++j)
                        patch.xyz.data()[j] = Value(row[j + 2]);
                    if (!seen.empty())
                    {
                        auto &last = seen[(uint64_t(peer) * 2654435761u + handle) % seen.size()];
                        if (last.first == peer && last.second[0] == handle)
                            ++stats.refetchedFacets;
                        else if (last.first >= 0)
                            ++stats.refetchTrackingEvictions;
                        last = {peer, {handle}};
                    }
                    ++stats.acquiredFacets;
                }

                DNDS_LOCAL_OPERATOR void EndPull(bool shareCache)
                {
                    DNDS_check_throw_info(cursor == count, "incomplete wall request sequence");
                    if (phase == Done || phase == Descend)
                        return;
                    DNDS_check_throw_info(acquired.size() == count, "missing wall primitive replies");
                    leaves.resize(leaves.size() - count);
                    if (!count)
                        return;
                    const auto remote = PatchTree(acquired, source.vertices);
                    const auto exact = PreparePatches(acquired, source.vertices);
                    auto &stats = result.counters;
                    stats.peakRemoteFacets = std::max(stats.peakRemoteFacets, uint64_t(acquired.size()));
                    stats.peakCachedBytes = std::max(stats.peakCachedBytes, cached + remote.Size() * sizeof(Node) +
                                                                                acquired.size() * (sizeof(WallPatch) + sizeof(Simplex)));
                    Evaluate(remote, acquired, exact);
                    if (shareCache)
                        std::vector<WallPatch>().swap(acquired);
                    else
                        acquired.clear();
                }

                DNDS_LOCAL_OPERATOR void Finish()
                {
                    for (size_t i = 0; i < partPoints.size(); ++i)
                    {
                        result.owned[begin + i] = minima[i].Result(partPoints[i]);
                        result.counters.localTests += minima[i].tests;
                    }
                    partPoints.clear();
                    minima.clear();
                    queries = Tree{};
                }
            };

            using Batch = Setup::MeshGroup<Selection>;

            size_t Prepare(Batch &batch)
            {
                Setup::GatherRound gather(batch.control, batch.members.size(), 1);
                MPI::LocalStage(batch.control, [&]
                                { for (Selection &item : batch.members) item.PrepareOwner(); });
                for (Selection &item : batch.members)
                    gather.PostCounts(item.mpi, item.prefix.counts);
                gather.Wait();
                MPI::LocalStage(batch.control, [&]
                                { for (Selection &item : batch.members) item.PreparePrefix(); });
                for (Selection &item : batch.members)
                    gather.Post(item.mpi, item.prefix.words, MPI_UINT64_T, item.prefix.counts, item.prefix.starts);
                gather.Wait();
                size_t epochs = 0;
                MPI::LocalStage(batch.control, [&]
                                {
                    for (Selection &item : batch.members)
                        epochs = std::max(epochs, item.PrepareQueries()); });
                return MPI::AllreduceValue<MPI::Reduction::Max>(epochs, batch.control.comm);
            }

            // Streaming clients retain acquired patches until EndPull.
            // Divide one local patch window between ready selections. The
            // control decision still includes owners with no local queries.
            DNDS_LOCAL_OPERATOR std::vector<size_t> PatchWindows(const std::vector<std::reference_wrapper<Selection>> &members,
                                                                 const std::vector<int> &phases, size_t turn)
            {
                std::vector<size_t> limits(phases.size());
                std::vector<std::reference_wrapper<const Selection>> ready;
                size_t budget = 0;
                for (const Selection &item : members)
                {
                    const int phase = phases.at(item.slot);
                    if (phase != Selection::Flush && phase != Selection::Patches)
                        continue;
                    if (!item.input.pointBatchSize)
                        limits[item.slot] = item.capacity;
                    else if (!item.leaves.empty())
                    {
                        ready.emplace_back(item);
                        budget = std::max(budget, item.capacity);
                    }
                }
                for (size_t i = 0; i < ready.size(); ++i)
                {
                    const Selection &item = ready[(turn + i) % ready.size()];
                    const size_t slot = item.slot;
                    const size_t n = ready.size() - i;
                    limits[slot] = std::min({item.capacity, item.leaves.size(), budget / n + size_t(budget % n != 0)});
                    budget -= limits[slot];
                }
                return limits;
            }

            // Each membership chooses descent or primitive fetch independently.
            // Multiplex one common sparse route. Sender and receiver each see at
            // most the smallest active credit count, so even a round entirely
            // addressed to one slot fits its own byte budgets. Execute enforces
            // the tighter per-selection limit on an individual response.
            void Pull(Batch &batch, const std::vector<int> &phases, Setup::RoundCounters &traffic, size_t turn)
            {
                std::vector<std::reference_wrapper<Selection>> ready;
                std::array<index, 2> limits{0, -INT_MAX};
                MPI::LocalStage(batch.control, [&]
                                {
                    const auto windows = PatchWindows(batch.members, phases, turn);
                    for (Selection &item : batch.members)
                    {
                        item.BeginPull(phases.at(item.slot),windows[item.slot]);
                        if (item.phase == Selection::Done) continue;
                        const size_t credits = item.Credits();
                        DNDS_check_throw_info(credits && credits <= size_t(INT_MAX), "invalid wall query credit count");
                        limits[0] = std::max(limits[0], index(item.maxWords));
                        limits[1] = std::max(limits[1], -index(credits));
                        if (item.count) ready.push_back(item);
                    } });
                MPI::AllreduceInPlace<MPI::Reduction::Max>(limits, batch.control.comm);
                const size_t words = size_t(limits[0]), credits = size_t(-limits[1]);
                const auto bytes = CheckedSize::Multiply(credits, sizeof(uint64_t));
                const uint64_t width = batch.slots.size();
                auto decode = [&](uint64_t code) -> Selection &
                {
                    const auto &member = batch.slots.at(code % width);
                    DNDS_check_throw_info(member, "wall query outside mesh membership");
                    return *member;
                };
                size_t cursor = 0;
                Setup::PullRows<1>(batch.Context(), bytes, CheckedSize::Multiply(bytes, words), words, [&]() -> std::optional<Request>
                                   {
                    if (ready.empty()) return {};
                    auto &item = ready[cursor].get();
                    auto request = item.Next(width);
                    if (item.cursor == item.count)
                    {
                        ready[cursor] = ready.back();
                        ready.pop_back();
                    }
                    else ++cursor;
                    if (cursor == ready.size()) cursor = 0;
                    return request; }, [&](const auto &request, Words &out)
                                   { decode(request[0]).Execute(request[0] / width, out, traffic.rounds); }, [&](int peer, const auto &request, auto row)
                                   { decode(request[0]).Consume(peer, request[0] / width, {row.data(), row.size()}, traffic.rounds); }, traffic);
                MPI::LocalStage(batch.control, [&]
                                { for (Selection &item : batch.members) item.EndPull(batch.members.size() > 1); });
            }
        }

        std::vector<NodalWallResult> DistributedBatch(const Context &control,
                                                      const std::vector<std::optional<DistributedSource>> &sources,
                                                      WallSearchCounters &joint)
        {
            DNDS_check_throw_info(control, "distributed wall search requires a control context");
            const MPIInfo mpi(control->Communicator());
            Batch batch(mpi, control, sources);
            std::vector<NodalWallResult> results;
            MPI::LocalStage(mpi, [&]
                            { results.resize(sources.size()); });
            const auto epochs = Prepare(batch);
            Setup::RoundCounters traffic;
            size_t turn = 0;
            for (size_t epoch = 0; epoch < epochs; ++epoch)
            {
                MPI::LocalStage(mpi, [&]
                                { for (Selection &item : batch.members) item.Start(epoch); });
                for (;;)
                {
                    const auto phases = batch.Maxima([](Selection &item)
                                                     { return item.Need(); });
                    if (std::none_of(phases.begin(), phases.end(), [](int phase)
                                     { return phase != Selection::Done; }))
                        break;
                    Pull(batch, phases, traffic, turn++);
                }
                MPI::LocalStage(mpi, [&]
                                { for (Selection &item : batch.members) item.Finish(); });
            }
            joint.rounds += traffic.rounds;
            joint.requestBytes += traffic.requests.sentBytes;
            joint.replyBytes += traffic.replies.receivedBytes;
            joint.controlBytes += traffic.controls.sentBytes + traffic.controls.countMetadataBytes + traffic.requests.countMetadataBytes;
            joint.peakOwnerBytes = std::max(joint.peakOwnerBytes, traffic.peakReplyBytes);
            for (Selection &item : batch.members)
                results[item.slot] = std::move(item.result);
            return results;
        }

        NodalWallResult Distributed(const Context &context, const WallSelection &source,
                                    const std::vector<tPoint> &points, const WallSearchOptions &options, int concurrency,
                                    index pointBatchSize)
        {
            WallSearchCounters joint;
            std::vector<std::optional<DistributedSource>> sources;
            const MPIInfo mpi(context->Communicator());
            MPI::LocalStage(mpi, [&]
                            { sources.emplace_back(DistributedSource{mpi, source, points, options, concurrency, pointBatchSize}); });
            auto results = DistributedBatch(context, sources, joint);
            auto &stats = results.front().counters;
            stats.rounds = joint.rounds;
            stats.controlBytes = joint.controlBytes;
            return std::move(results.front());
        }
    }
}
