#include "Geom/Spatial/SurfacePointMap.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/Runtime/Communication/SparseBatchExchange.hpp"
#include "DNDS/Core/OMP.hpp"
#include "Geom/Setup/QueryRound.hpp"
#include <cstring>

namespace DNDS::Geom::Detail
{
    /// Dense baseline only. Keep the original element and owner in the
    /// record since local element numbers and persistent IDs can repeat
    /// across independently matched surfaces.
    struct SurfaceRecord
    {
        index slot, owner, element, id, type, nodes;
        real coordinates[12], rotation[9], translation[3];
        ElementGeometryView Shape() const { return {Elem::ElemType(type), coordinates, nodes}; }
        RigidPose Pose() const
        {
            RigidPose pose;
            for (int d = 0; d < 3; ++d)
            {
                pose.translation[d] = translation[d];
                for (int j = 0; j < 3; ++j)
                    pose.rotation(d, j) = rotation[3 * d + j];
            }
            return pose;
        }
    };
}

namespace DNDS::Runtime
{
    template <>
    struct ElementSchemaProvider<Geom::Detail::SurfaceRecord>
    {
        static ElementSchema Get()
        {
            using T = Geom::Detail::SurfaceRecord;
            using S = ElementScalar;
            return ElementSchema::Record("Geom.SurfaceRecord.v1", sizeof(T),
                                         {{"slot", offsetof(T, slot), S::I64},
                                          {"owner", offsetof(T, owner), S::I64},
                                          {"element", offsetof(T, element), S::I64},
                                          {"id", offsetof(T, id), S::I64},
                                          {"type", offsetof(T, type), S::I64},
                                          {"nodes", offsetof(T, nodes), S::I64},
                                          {"coordinates", offsetof(T, coordinates), S::F64, 12},
                                          {"rotation", offsetof(T, rotation), S::F64, 9},
                                          {"translation", offsetof(T, translation), S::F64, 3}},
                                         {}, alignof(T));
        }
    };
}

namespace DNDS::Geom
{
    namespace R = Runtime;
    namespace Detail
    {
        struct SurfacePatchData
        {
            std::vector<SurfaceElementRecord> elements;
            R::Array<real> coordinates;
            std::shared_ptr<const R::Array<real>::ReadLease> read;
            RigidPose pose;
            std::shared_ptr<const BoundingBoxTree> tree;
            real diameter = 0;
            ElementGeometryView Geometry(index iElement) const
            {
                DNDS_check_throw_info(iElement >= 0 && iElement < index(elements.size()), "surface element outside snapshot");
                const auto row = read->BorrowRow(iElement);
                return {elements[size_t(iElement)].type, row.data(), row.size() / 3};
            }
            void BuildIndex(BoundingBoxBackend backend)
            {
                std::vector<SpatialBox> boxes(elements.size());
                diameter = 0;
                OMP::ForSetupRows(0, index(elements.size()), [&](index iElement)
                                  { boxes[size_t(iElement)] = Geometry(iElement).Bounds(); });
                for (const auto &box : boxes)
                    diameter = std::max(diameter, (box.upper - box.lower).norm());
                tree = std::make_shared<BoundingBoxTree>(boxes, backend);
            }
        };
        struct SurfacePointMapData
        {
            SurfacePatch surface;
            std::vector<SurfacePointMatch> matches;
            explicit SurfacePointMapData(SurfacePatch s) : surface(std::move(s)) {}
        };
        struct DistributedSurfacePointMapData : SurfacePointMapData
        {
            MPIInfo mpi;
            std::shared_ptr<R::CommunicationContext> context;
            DistributedSurfacePointMapData(SurfacePatch s, MPIInfo m, std::shared_ptr<R::CommunicationContext> c)
                : SurfacePointMapData(std::move(s)), mpi(m), context(std::move(c)) {}
        };
    }
    namespace
    {
        void CheckQueries(const R::Array<real> &points, const R::Array<index> &ids)
        {
            DNDS_check_throw_info(points.GetDevice() == R::Device::Host() && ids.GetDevice() == R::Device::Host() &&
                                      points.Layout().Kind() == R::RowLayoutKind::Table && points.Layout().Width() == 3 &&
                                      ids.Layout().Kind() == R::RowLayoutKind::Table && ids.Layout().Width() == 1 &&
                                      points.RowCount() == ids.RowCount(),
                                  "surface queries require host points[N,3] and IDs[N,1]");
            auto p = points.Read();
            auto k = ids.Read();
            const auto coordinates = p.View<R::FixedRows<3>>();
            const auto queryKeys = k.View<R::FixedRows<1>>();
            std::vector<index> keys(size_t(ids.RowCount()));
            OMP::ForSetupRows(0, points.RowCount(), [&](index iQuery)
                              {
                DNDS_check_throw_info(tPoint(coordinates(iQuery, 0), coordinates(iQuery, 1), coordinates(iQuery, 2)).allFinite(), "nonfinite surface query");
                keys[size_t(iQuery)] = queryKeys(iQuery, 0); });
            std::sort(keys.begin(), keys.end());
            DNDS_check_throw_info(std::adjacent_find(keys.begin(), keys.end()) == keys.end(), "duplicate local surface query ID");
        }
    }
    void SurfaceSearchSettings::Validate() const
    {
        PointProjectionSettings::Validate();
        DNDS_check_throw_info(requestBytes >= 5 * sizeof(uint64_t) && replyBytes >= 17 * sizeof(uint64_t),
                              "surface search cannot fit one query or proposal");
        DNDS_check_throw_info(coarseBoxesPerRank >= 1 && coarseBoxesPerRank <= 10, "invalid surface coarse-box count");
    }
    SurfacePatch SurfacePatch::Create(std::vector<SurfaceElementRecord> elements, R::Array<real> coordinates, RigidPose pose, BoundingBoxBackend backend)
    {
        pose.Validate();
        DNDS_check_throw_info(coordinates.GetDevice() == R::Device::Host() && coordinates.RowCount() == index(elements.size()), "surface coordinate row count or placement differs");
        auto data = std::make_shared<Detail::SurfacePatchData>();
        data->elements = std::move(elements);
        data->coordinates = std::move(coordinates);
        data->pose = pose;
        data->read = std::make_shared<const R::Array<real>::ReadLease>(data->coordinates.Read());
        std::vector<index> keys(data->elements.size());
        OMP::ForSetupRows(0, index(data->elements.size()), [&](index iElement)
                          {
            const auto row = data->read->BorrowRow(iElement);
            DNDS_check_throw_info(row.size() % 3 == 0, "surface coordinate row is not a node triple sequence");
            data->Geometry(iElement).Validate();
            keys[size_t(iElement)] = data->elements[size_t(iElement)].id; });
        std::sort(keys.begin(), keys.end());
        DNDS_check_throw_info(std::adjacent_find(keys.begin(), keys.end()) == keys.end(), "duplicate local surface element ID");
        data->BuildIndex(backend);
        return SurfacePatch(std::move(data));
    }
    SurfacePatch SurfacePatch::WithPose(RigidPose pose) const
    {
        pose.Validate();
        auto data = std::make_shared<Detail::SurfacePatchData>(*_data);
        data->pose = pose;
        // Rigid placement preserves reference geometry and point distances.
        // Keep its immutable local BVH; transform queries instead of rebuilding.
        return SurfacePatch(std::move(data));
    }
    SurfacePatch SurfacePatch::WithBackend(BoundingBoxBackend backend) const
    {
        auto data = std::make_shared<Detail::SurfacePatchData>(*_data);
        data->BuildIndex(backend);
        return SurfacePatch(std::move(data));
    }
    BoundingBoxBackend SurfacePatch::Backend() const { return _data->tree->Backend(); }
    index SurfacePatch::Size() const { return index(_data->elements.size()); }
    SurfaceElementRecord SurfacePatch::Element(index iElement) const
    {
        DNDS_check_throw_info(iElement >= 0 && iElement < Size(), "surface element outside snapshot");
        return _data->elements[size_t(iElement)];
    }
    ElementGeometryView SurfacePatch::Geometry(index iElement) const { return _data->Geometry(iElement); }
    RigidPose SurfacePatch::Pose() const { return _data->pose; }

    std::optional<SurfacePointMatch> ResolveSurfaceMatches(const std::vector<SurfaceMatchProposal> &proposals, real distanceTolerance)
    {
        DNDS_check_throw_info(std::isfinite(distanceTolerance) && distanceTolerance >= 0, "invalid donor arbitration tolerance");
        real closest = std::numeric_limits<real>::infinity();
        for (const auto &proposal : proposals)
        {
            DNDS_check_throw_info(std::isfinite(proposal.match.distance) && proposal.match.distance >= 0, "invalid donor proposal distance");
            closest = std::min(closest, proposal.match.distance);
        }
        std::optional<SurfacePointMatch> best;
        index interiors = 0;
        for (const auto &[candidate, interior] : proposals)
        {
            if (candidate.distance > closest + distanceTolerance)
                continue;
            interiors += interior;
            DNDS_check_throw_info(interiors <= 1, "ambiguous surface element interiors");
            if (!best || candidate.elementId < best->elementId)
                best = candidate;
        }
        return best;
    }
    SurfacePointMap SurfacePointMap::Match(SurfacePatch surface, const R::Array<real> &points, const R::Array<index> &queryIds, SurfaceSearchSettings settings)
    {
        settings.Validate();
        CheckQueries(points, queryIds);
        auto pointRead = points.Read();
        auto idRead = queryIds.Read();
        const auto p = pointRead.View<R::FixedRows<3>>();
        const auto ids = idRead.View<R::FixedRows<1>>();
        auto data = std::make_shared<Detail::SurfacePointMapData>(surface);
        data->matches.resize(size_t(points.RowCount()));
        // The spatial index is eagerly built; each query owns its proposal
        // scratch and output row. No lazy BVH mutation or shared append occurs.
        OMP::ForSetupRows(0, points.RowCount(), [&](index iQuery)
                          {
            const tPoint world{p(iQuery, 0), p(iQuery, 1), p(iQuery, 2)};
            const tPoint referenceQuery = surface.Pose().Inverse(world);
            std::vector<SurfaceMatchProposal> proposals;
            surface._data->tree->Query(referenceQuery, settings.maxGap + ElementGeometryView::ReferencePadding(surface._data->diameter, settings.referenceTolerance), [&](index iElement)
                                       {
                const auto geometry = surface.Geometry(iElement);
                const auto projection = geometry.Project(referenceQuery,settings);
                if (!projection.Accepted())
                    return;
                proposals.push_back({{ids(iQuery,0),iElement,surface.Element(iElement).id,0,projection.reference,
                                      surface.Pose().Apply(projection.point),projection.point,surface.Pose().rotation * projection.normal,projection.distance},
                                     geometry.ContainsReference(projection.reference,-std::max(settings.referenceTolerance,32*std::numeric_limits<real>::epsilon()))}); });
            const auto match = ResolveSurfaceMatches(proposals, settings.projectionTolerance);
            DNDS_check_throw_info(match, "uncovered surface query " + std::to_string(ids(iQuery, 0)));
            data->matches[size_t(iQuery)] = *match; });
        return SurfacePointMap(std::move(data));
    }
    index SurfacePointMap::Size() const { return index(_data->matches.size()); }
    SurfacePointMatch SurfacePointMap::Get(index iQuery) const
    {
        DNDS_check_throw_info(iQuery >= 0 && iQuery < Size(), "surface query outside map");
        return _data->matches[size_t(iQuery)];
    }
    void SurfacePointMap::ValidateFor(const SurfacePatch &active) const { DNDS_check_throw_info(active.Same(_data->surface), "active surface snapshot or pose differs from map"); }

    namespace
    {
        uint64_t EncodeScalar(real x)
        {
            uint64_t bits;
            static_assert(sizeof(bits) == sizeof(x));
            std::memcpy(&bits, &x, sizeof(x));
            return bits;
        }
        real DecodeScalar(uint64_t bits)
        {
            real x;
            std::memcpy(&x, &bits, sizeof(x));
            return x;
        }

        using QueryPacket = std::pair<int, std::array<uint64_t, 5>>;
        struct SurfaceWork
        {
            const DistributedSurfacePointMap::Input &input;
            const Detail::SurfacePatchData &local;
            R::Array<real>::ReadLease points;
            R::Array<index>::ReadLease ids;
            std::vector<std::vector<SurfaceMatchProposal>> byQuery;
            size_t offset = 0;
            index query = 0;
            int peer = 0;
            real radius = 0;
            SurfaceWork(const DistributedSurfacePointMap::Input &request, const Detail::SurfacePatchData &patch)
                : input(request), local(patch), points(input.points.Read()), ids(input.queryIds.Read()),
                  byQuery(input.points.RowCount()) {}
            tPoint World(index row) const
            {
                const auto p = points.View<R::FixedRows<3>>();
                return {p(row, 0), p(row, 1), p(row, 2)};
            }
            index Id(index row) const { return ids.View<R::FixedRows<1>>()(row, 0); }

            std::optional<SurfaceMatchProposal> Project(const ElementGeometryView &shape, const RigidPose &pose,
                                                        index element, index id, int owner, const tPoint &reference) const
            {
                const auto &settings = input.settings;
                const auto p = shape.Project(reference, settings);
                if (!p.Accepted())
                    return {};
                return SurfaceMatchProposal{{0, element, id, owner, p.reference, pose.Apply(p.point), p.point, pose.rotation * p.normal, p.distance},
                                            shape.ContainsReference(p.reference, -std::max(settings.referenceTolerance, 32 * std::numeric_limits<real>::epsilon()))};
            }

            void AppendBoxes(std::vector<real> &boxes)
            {
                const auto &surface = input.surface;
                const auto &settings = input.settings;
                radius = settings.maxGap + ElementGeometryView::ReferencePadding(local.diameter, settings.referenceTolerance);
                std::vector<SpatialBox> bounds(size_t(surface.Size()));
                SpatialBox coarse;
                for (index i = 0; i < surface.Size(); ++i)
                {
                    bounds[i] = surface.Geometry(i).Bounds(local.pose, settings.referenceTolerance);
                    coarse.Add(bounds[i]);
                }
                std::vector<index> order(bounds.size());
                std::iota(order.begin(), order.end(), index(0));
                int axis = 0;
                if (!order.empty())
                    (coarse.upper - coarse.lower).maxCoeff(&axis);
                std::sort(order.begin(), order.end(), [&](index a, index b)
                          {
                    const real x = bounds[a].lower[axis] + bounds[a].upper[axis];
                    const real y = bounds[b].lower[axis] + bounds[b].upper[axis];
                    return x == y ? a < b : x < y; });
                offset = boxes.size();
                for (int i = 0; i < settings.coarseBoxesPerRank; ++i)
                {
                    SpatialBox box;
                    const auto [begin, end] = EvenSplitRange(i, settings.coarseBoxesPerRank, surface.Size());
                    for (index j = begin; j < end; ++j)
                        box.Add(bounds[order[j]]);
                    boxes.insert(boxes.end(), box.lower.data(), box.lower.data() + 3);
                    boxes.insert(boxes.end(), box.upper.data(), box.upper.data() + 3);
                }
            }

            std::optional<QueryPacket> Next(size_t slot, size_t slots, const std::vector<real> &boxes, size_t stride, int ranks)
            {
                while (query < input.points.RowCount())
                {
                    const auto point = World(query);
                    while (peer < ranks)
                    {
                        const int target = peer++;
                        const auto *first = boxes.data() + size_t(target) * stride + offset;
                        for (int i = 0; i < input.settings.coarseBoxesPerRank; ++i)
                        {
                            SpatialBox box;
                            std::copy_n(first + 6 * i, 3, box.lower.data());
                            std::copy_n(first + 6 * i + 3, 3, box.upper.data());
                            if ((box.lower.array() <= box.upper.array()).all() && box.SquaredDistance(point) <= sqr(input.settings.maxGap))
                                // Pack slot and origin-local row into the old
                                // ordinal word. Preserve the five-word minimum.
                                return QueryPacket{target, {uint64_t(query) * slots + slot, EncodeScalar(point[0]), EncodeScalar(point[1]), EncodeScalar(point[2]), 0}};
                        }
                    }
                    ++query;
                    peer = 0;
                }
                return {};
            }
        };

        void MatchSparse(const std::shared_ptr<R::CommunicationContext> &context, const MPIInfo &mpi,
                         std::vector<SurfaceWork> &work, const std::vector<real> &localBoxes,
                         const std::vector<real> &boxes, size_t requestBytes, size_t replyBytes)
        {
            constexpr size_t words = 16;
            const size_t chunk = std::min<size_t>(16, (replyBytes / sizeof(uint64_t) - 1) / words);
            const size_t limit = 1 + words * chunk;
            std::vector<QueryPacket> resume;
            std::vector<size_t> active;
            context->LocalStage([&]
                                {
                for (size_t i = 0; i < work.size(); ++i)
                    if (work[i].input.mode == SurfaceRoutingMode::CoarseBoxes && !work[i].byQuery.empty())
                    {
                        DNDS_check_throw_info(work[i].byQuery.size() - 1 <= (UINT64_MAX - i) / work.size(),
                                              "surface query batch ordinal overflow");
                        active.push_back(i);
                    } });
            // Rotate proposal slots so a large connection cannot fill every
            // round before a smaller one issues its first query.
            size_t cursor = 0;
            Setup::RoundCounters traffic;
            Setup::PullRows<5>(context, requestBytes, replyBytes, limit, [&]() -> std::optional<QueryPacket>
                               {
                if (!resume.empty())
                {
                    auto request = resume.back();
                    resume.pop_back();
                    return request;
                }
                while (!active.empty())
                {
                    if (cursor >= active.size())
                        cursor = 0;
                    const auto slot = active[cursor];
                    if (auto request = work[slot].Next(slot, work.size(), boxes, localBoxes.size(), mpi.size))
                    {
                        ++cursor;
                        return request;
                    }
                    active[cursor] = active.back();
                    active.pop_back();
                }
                return {}; }, [&](const uint64_t *request, std::vector<uint64_t> &reply)
                               {
                const auto &slot = work[request[0] % work.size()];
                const auto &patch = slot.local;
                const auto reference = patch.pose.Inverse({DecodeScalar(request[1]), DecodeScalar(request[2]), DecodeScalar(request[3])});
                uint64_t ordinal = 0;
                reply.push_back(0);
                patch.tree->Query(reference, slot.radius, [&](index element)
                {
                    if (reply[0] || ordinal++ < request[4])
                        return;
                    if (reply.size() == limit)
                    {
                        reply[0] = ordinal - 1;
                        return;
                    }
                    const auto proposal = slot.Project(patch.Geometry(element), patch.pose, element,
                                                       patch.elements[element].id, mpi.rank, reference);
                    if (!proposal)
                        return;
                    const auto &m = proposal->match;
                    reply.push_back(uint64_t(m.element));
                    reply.push_back(uint64_t(m.elementId));
                    reply.push_back(proposal->interior);
                    for (const auto &v : {m.reference, m.projectedPoint, m.surfacePoint, m.normal})
                        for (int d = 0; d < 3; ++d)
                            reply.push_back(EncodeScalar(v[d]));
                    reply.push_back(EncodeScalar(m.distance));
                }); }, [&](int owner, const auto &request, auto reply)
                               {
                DNDS_check_throw_info(reply.size() && (reply.size() - 1) % words == 0, "invalid surface proposal chunk");
                auto &slot = work[request[0] % work.size()];
                const index row = index(request[0] / work.size());
                for (size_t i = 1; i < reply.size(); i += words)
                {
                    const auto point = [&](size_t j)
                    { return tPoint{DecodeScalar(reply[i + j]), DecodeScalar(reply[i + j + 1]), DecodeScalar(reply[i + j + 2])}; };
                    slot.byQuery.at(row).push_back({{slot.Id(row), index(reply[i]), index(reply[i + 1]), owner,
                                                    point(3), point(6), point(9), point(12), DecodeScalar(reply[i + 15])},
                                                   bool(reply[i + 2])});
                }
                if (reply[0])
                {
                    DNDS_check_throw_info(reply[0] > request[4], "nonadvancing surface proposal cursor");
                    resume.push_back({owner, request});
                    resume.back().second[4] = reply[0];
                } }, traffic);
        }

        void MatchDense(const std::shared_ptr<R::CommunicationContext> &context, const MPIInfo &mpi,
                        std::vector<SurfaceWork> &work)
        {
            // Replicate only the selected baseline slots. One typed transfer
            // carries both the integer ownership keys and the placement.
            using Record = Detail::SurfaceRecord;
            R::Array<Record> rows;
            std::vector<std::vector<index>> peers;
            context->LocalStage([&]
                                {
                index count = 0;
                for (const auto &slot : work)
                    if (slot.input.mode == SurfaceRoutingMode::AllGatherSurface)
                    {
                        const auto n = slot.input.surface.Size();
                        DNDS_check_throw_info(n <= INT64_MAX - count, "dense surface batch is too large");
                        count += n;
                    }
                rows = R::Array<Record>(R::RowLayout::Dense(count, 1));
                auto write = rows.Write();
                const auto out = write.View<R::FixedRows<1>>();
                index next = 0;
                for (size_t i = 0; i < work.size(); ++i)
                {
                    if (work[i].input.mode != SurfaceRoutingMode::AllGatherSurface)
                        continue;
                    const auto &surface = work[i].input.surface;
                    const auto pose = surface.Pose();
                    for (index element = 0; element < surface.Size(); ++element)
                    {
                        const auto shape = surface.Geometry(element);
                        const auto coords = shape.Coordinates();
                        DNDS_check_throw_info(coords.cols() >= 2 && coords.cols() <= 4, "unsupported dense surface element");
                        Record row{index(i), mpi.rank, element, surface.Element(element).id, index(shape.Type()), coords.cols(), {}, {}, {}};
                        for (int j = 0; j < coords.cols(); ++j)
                            for (int d = 0; d < 3; ++d)
                                row.coordinates[3 * j + d] = coords(d, j);
                        for (int d = 0; d < 3; ++d)
                        {
                            row.translation[d] = pose.translation[d];
                            for (int j = 0; j < 3; ++j)
                                row.rotation[3 * d + j] = pose.rotation(d, j);
                        }
                        out(next++, 0) = row;
                    }
                }
                peers.resize(size_t(mpi.size));
                for (auto &peer : peers)
                {
                    peer.resize(size_t(count));
                    std::iota(peer.begin(), peer.end(), index(0));
                } });
            const auto route = R::SparseBatchExchange::Build(context, rows.RowCount(), std::move(peers));
            const auto received = route.Exchange(rows);
            context->LocalStage([&]
                                {
                const auto read = received.Read();
                const auto all = read.View<R::FixedRows<1>>();
                std::vector<std::vector<index>> elements(work.size());
                for (index row = 0; row < received.RowCount(); ++row)
                    elements.at(all(row, 0).slot).push_back(row);
                for (size_t i = 0; i < work.size(); ++i)
                {
                    auto &slot = work[i];
                    if (slot.input.mode != SurfaceRoutingMode::AllGatherSurface || slot.byQuery.empty())
                        continue;
                    const auto &settings = slot.input.settings;
                    const auto &local = elements[i];
                    std::vector<SpatialBox> bounds(local.size());
                    for (size_t j = 0; j < local.size(); ++j)
                    {
                        const auto &row = all(local[j], 0);
                        bounds[j] = row.Shape().Bounds(row.Pose(), settings.referenceTolerance);
                    }
                    const BoundingBoxTree tree(bounds, slot.input.surface.Backend());
                    for (index q = 0; q < slot.input.points.RowCount(); ++q)
                    {
                        const auto world = slot.World(q);
                        tree.Query(world, settings.maxGap, [&](index j)
                        {
                            const auto &row = all(local[j], 0);
                            const auto pose = row.Pose();
                            if (auto proposal = slot.Project(row.Shape(), pose, row.element, row.id, int(row.owner), pose.Inverse(world)))
                            {
                                proposal->match.queryId = slot.Id(q);
                                slot.byQuery[q].push_back(*proposal);
                            }
                        });
                    }
                } });
        }
    }

    DistributedSurfacePointMap DistributedSurfacePointMap::Match(MPIInfo mpi, SurfacePatch surface, const R::Array<real> &points,
                                                                 const R::Array<index> &queryIds, SurfaceRoutingMode mode, SurfaceSearchSettings settings,
                                                                 std::shared_ptr<R::CommunicationContext> communication)
    {
        std::vector<Input> inputs;
        const bool checks = !communication || communication->ChecksCollectivePreflight();
        R::CommunicationDetail::AgreePolicy(mpi.comm, checks);
        R::CommunicationDetail::LocalStage(mpi.comm, checks, [&]
                                           { inputs.push_back({std::move(surface), points, queryIds, mode, settings}); }, "surface input capture failed on another rank");
        auto maps = MatchBatch(mpi, std::move(inputs), std::move(communication));
        return std::move(maps.front());
    }

    std::vector<DistributedSurfacePointMap> DistributedSurfacePointMap::MatchBatch(
        MPIInfo mpi, std::vector<Input> inputs, std::shared_ptr<R::CommunicationContext> communication)
    {
        // Isolate search tags from all live bindings on the caller's context.
        const bool checks = !communication || communication->ChecksCollectivePreflight();
        auto context = std::make_shared<R::CommunicationContext>(mpi.comm, checks);
        std::vector<SurfaceWork> work;
        std::string description;
        std::vector<real> localBoxes, boxes;
        size_t requestBytes = SIZE_MAX, replyBytes = SIZE_MAX;
        bool dense = false;
        context->LocalStage([&]
                            {
            int relation = MPI_UNEQUAL;
            DNDS_check_throw_info(MPI_Comm_compare(mpi.comm, communication ? communication->Communicator() : context->Communicator(), &relation) == MPI_SUCCESS &&
                                      (relation == MPI_IDENT || relation == MPI_CONGRUENT),
                                  "surface communication context has different ranks/order");
            work.reserve(inputs.size());
            description = std::to_string(inputs.size()) + "/";
            for (const auto &input : inputs)
            {
                const auto &s = input.settings;
                s.Validate();
                DNDS_check_throw_info(input.surface._data && (input.mode == SurfaceRoutingMode::CoarseBoxes || input.mode == SurfaceRoutingMode::AllGatherSurface),
                                      "invalid surface or routing mode");
                CheckQueries(input.points, input.queryIds);
                // Geometry and backend can differ across ranks. Agree every
                // control that changes arbitration or the round schedule.
                for (uint64_t field : {uint64_t(input.mode), EncodeScalar(s.maxGap), EncodeScalar(s.referenceTolerance),
                                       EncodeScalar(s.projectionTolerance), uint64_t(s.maxIterations), uint64_t(s.coarseBoxesPerRank),
                                       uint64_t(s.requestBytes), uint64_t(s.replyBytes)})
                    description += std::to_string(field) + "/";
                auto &slot = work.emplace_back(input, *input.surface._data);
                if (input.mode == SurfaceRoutingMode::AllGatherSurface)
                    dense = true;
                else
                {
                    slot.AppendBoxes(localBoxes);
                    requestBytes = std::min(requestBytes, s.requestBytes);
                    replyBytes = std::min(replyBytes, s.replyBytes);
                }
            }
            DNDS_check_throw_info(localBoxes.size() <= size_t(INT_MAX) && localBoxes.size() <= SIZE_MAX / size_t(mpi.size),
                                  "surface box batch is too large");
            boxes.resize(localBoxes.size() * size_t(mpi.size)); });
        Setup::AgreeControl(context, description);
        if (!localBoxes.empty())
        {
            const int width = int(localBoxes.size());
            DNDS_check_throw_info(MPI_Allgather(localBoxes.data(), width, DNDS_MPI_REAL, boxes.data(), width,
                                                DNDS_MPI_REAL, context->Communicator()) == MPI_SUCCESS,
                                  "surface box exchange failed");
            MatchSparse(context, mpi, work, localBoxes, boxes, requestBytes, replyBytes);
        }
        if (dense)
            MatchDense(context, mpi, work);

        // Retain all proposals until owner arbitration, including different
        // interiors from one remote rank and seams across chunk boundaries.
        std::vector<DistributedSurfacePointMap> results;
        context->LocalStage([&]
                            {
            results.reserve(work.size());
            for (const auto &slot : work)
            {
                auto data = std::make_shared<Detail::DistributedSurfacePointMapData>(slot.input.surface, mpi, context);
                data->matches.resize(slot.byQuery.size());
                OMP::ForSetupRows(0, slot.input.points.RowCount(), [&](index q)
                {
                    const auto match = ResolveSurfaceMatches(slot.byQuery[q], slot.input.settings.projectionTolerance);
                    DNDS_check_throw_info(match, "uncovered distributed surface query " + std::to_string(slot.Id(q)));
                    data->matches[size_t(q)] = *match;
                });
                results.push_back(DistributedSurfacePointMap(std::move(data)));
            } });
        return results;
    }

    index DistributedSurfacePointMap::Size() const { return index(_data->matches.size()); }
    SurfacePointMatch DistributedSurfacePointMap::Get(index iQuery) const
    {
        DNDS_check_throw_info(iQuery >= 0 && iQuery < Size(), "distributed surface query outside map");
        return _data->matches[size_t(iQuery)];
    }
    void DistributedSurfacePointMap::ValidateFor(const SurfacePatch &active) const { DNDS_check_throw_info(active.Same(_data->surface), "active surface snapshot or pose differs from map"); }
    R::RowTransferPlan DistributedSurfacePointMap::BuildElementDataRoute() const
    {
        std::vector<R::RowRequest> requests;
        _data->context->LocalStage([&]
                                   {
            requests.reserve(size_t(Size()));
            for (index iQuery = 0; iQuery < Size(); ++iQuery)
            {
                const auto &match = _data->matches[size_t(iQuery)];
                requests.push_back({match.geometryRank,match.element,iQuery});
            } });
        return R::RowTransferPlan(_data->context, _data->surface.Size(), Size(), requests);
    }
}
