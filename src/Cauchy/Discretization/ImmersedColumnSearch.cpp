#include "ImmersedColumns.hpp"
#include "ImmersedFluxProjection.hpp"
#include "ImmersedWall.hpp"
#include "FiniteVolume.hpp"
#include "Cauchy/Boundary/WallStationSelection.hpp"
#include "Geom/Cartesian/SegmentQueries.hpp"
#include "CFV/Math/CartesianTaylorBasis.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/Runtime/Array/RowBuilder.hpp"
#include <utility>

namespace DNDS::Cauchy
{
    namespace
    {
        namespace C = Geom::Cartesian;
        namespace R = Runtime;
        using Geom::tPoint;
        using Geom::tPointConstMap;
        using Geom::Setup::ExchangeRecords;

        int Slot(index i)
        {
            DNDS_check_throw_info(i >= 0 && i <= INT32_MAX, "immersed station index exceeds int32");
            return int(i);
        }

        struct Station
        {
            int donor, cell, depth;
            bool active;
            real halfSide, height, begin, end;
            tPoint center;
        };

        struct Segment
        {
            tPoint from, to;
            index body, primitive;
        };

        // Workers collect variable-size records into reusable buffers for
        // contiguous ranges. Merge in input order before the rank exchange.
        template <class Record, class Produce, class Merge>
        void CollectSetupRecords(index count, index expectedPerRow, Produce produce, Merge merge)
        {
            const index workers = OMP::DistributedThreads();
            const index rowsPerBlock = std::clamp(count / workers + (count % workers != 0), index(1), index(2048));
            const auto blocksFor = [=](index rows)
            { return rows / rowsPerBlock + (rows % rowsPerBlock != 0); };
            const index capacity = std::min(workers, blocksFor(count));
            std::vector<std::vector<Record>> buffers(static_cast<size_t>(capacity));
            for (auto &buffer : buffers)
                buffer.reserve(size_t(rowsPerBlock * expectedPerRow));
            for (index first = 0; first < count;)
            {
                const index blocks = std::min(capacity, blocksFor(count - first));
                OMP::ForSetupRows(0, blocks, [&](index block)
                                  {
                    auto &records = buffers[size_t(block)];
                    records.clear();
                    const index begin = first + block * rowsPerBlock;
                    produce(begin, begin + std::min(rowsPerBlock, count - begin), records); });
                for (index block = 0; block < blocks; ++block)
                    for (const auto &record : buffers[size_t(block)])
                        merge(record);
                first += std::min(blocks * rowsPerBlock, count - first);
            }
        }

        // Both the normal prefix and the oblique path to a candidate's
        // center must be clear. The wall support retained by a single
        // receiver cannot certify a segment longer than its halo.
        template <int dim>
        std::vector<uint8_t> Visible(const CartesianDomainSource<dim> &source, const ImmersedWall &wall,
                                     const std::vector<Segment> &segments)
        {
            const auto &tree = source.space.Mesh().Topology();
            const auto context = tree.Context();
            const MPIInfo mpi(context->Communicator());
            const C::RootQueryGeometry<dim> root(source.space.Mesh().Root(), tree.Topology().Height());
            std::vector<uint8_t> clear(segments.size(), true);
            if (!wall.stationary)
            {
                const auto poses = wall.At(0, context);
                context->LocalStage([&]
                                    { OMP::ForSetupRows(0, index(segments.size()), [&](index i)
                                                        {
                        const auto &s = segments[size_t(i)];
                        const tPoint delta = s.to - s.from;
                        for (size_t j = 0; j < wall.bodies.size(); ++j)
                        {
                            const auto &surface = wall.bodies[j].surface;
                            if (surface.Body() == s.body) continue;
                            const auto [x, r] = surface.BoundingBall(poses[j].pose);
                            const real t = std::clamp((x - s.from).dot(delta) / delta.squaredNorm(), real(0), real(1));
                            if ((s.from + t * delta - x).squaredNorm() <= r * r) clear[size_t(i)] = false;
                        } }); });
                return clear;
            }
            std::vector<std::vector<index>> send(mpi.size), back(mpi.size);
            std::vector<std::array<real, 6>> lines;
            std::vector<std::array<index, 2>> ids;
            context->LocalStage([&]
                                {
                lines.resize(segments.size());
                ids.resize(segments.size());
                CollectSetupRecords<std::pair<int, index>>(index(segments.size()), std::min(mpi.size, 4), [&](index first, index last, auto &routes)
                                                            {
                    for (index i = first; i < last; ++i)
                    {
                        const auto &s = segments[size_t(i)];
                        const C::SegmentQuery<dim> ray(root, s.from, s.to);
                        const auto before = routes.size();
                        tree.VisitIntersectingRanks(ray.Box(), ray, [&](int peer) { routes.emplace_back(peer, i); });
                        DNDS_check_throw_info(routes.size() != before, "unroutable immersed visibility segment");
                        lines[size_t(i)] = {s.from.x(),s.from.y(),s.from.z(),s.to.x(),s.to.y(),s.to.z()};
                        ids[size_t(i)] = {i, s.primitive};
                    }
                }, [&](const auto &route) { send[route.first].push_back(route.second); }); });
            const auto keys = ExchangeRecords(context, ids, send);
            const auto received = ExchangeRecords(context, lines, send);
            std::vector<std::array<index, 1>> blocked;
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(received.sourceOffsets==keys.sourceOffsets,"mismatched visibility query IDs");
                const auto points=received.rows.Read();
                const auto key=keys.rows.Read();
                const auto pointRows = points.View();
                const auto keyRows = key.View();
                std::vector<uint8_t> hit(size_t(received.rows.RowCount()), 0);
                OMP::ForSetupRows(0, received.rows.RowCount(), [&](index i)
                                  {
                    const auto *v = pointRows.Row(i);
                    hit[size_t(i)] = !wall.stationary->ClearLocalSegment(tPointConstMap(v), tPointConstMap(v+3), keyRows(i,1));
                });
                for (int peer=0;peer<mpi.size;++peer)
                    for (index i=keys.sourceOffsets[peer];i<keys.sourceOffsets[peer+1];++i)
                        if (hit[size_t(i)])
                        {
                            back[peer].push_back(index(blocked.size()));
                            blocked.push_back({keyRows(i,0)});
                        } });
            const auto veto = ExchangeRecords(context, blocked, back);
            context->LocalStage([&]
                                {
                const auto read=veto.rows.Read();
                for (index i=0;i<index(veto.rows.RowCount());++i) clear.at(read.View()(i,0))=false; });
            return clear;
        }

        struct Ray
        {
            index site = -1;
            real low, high;
            index first = 0, end = 0;

            real OwnershipTolerance() const { return 128 * std::numeric_limits<real>::epsilon() * high; }
        };

        template <int dim>
        std::vector<Station> Trace(const CartesianDomainSource<dim> &source, const ImmersedWall &wall,
                                   const std::vector<ImmersedColumnSite> &sites, const WallRaySearchSettings &search,
                                   real length, std::vector<Ray> &rays)
        {
            const auto &tree = source.space.Mesh().Topology();
            const auto &context = tree.Context();
            const MPIInfo mpi(context->Communicator());
            const C::RootQueryGeometry<dim> root(source.space.Mesh().Root(), tree.Topology().Height());
            std::vector<std::array<real, 8>> lines;
            std::vector<std::vector<index>> send(mpi.size), back(mpi.size);
            context->LocalStage([&]
                                {
                lines.resize(rays.size());
                CollectSetupRecords<std::pair<int, index>>(index(rays.size()), std::min(mpi.size, 4), [&](index first, index last, auto &routes)
                                                            {
                    for (index i = first; i < last; ++i)
                    {
                        const auto &ray = rays[size_t(i)];
                        const auto &q = sites[ray.site];
                        const auto &a = q.point;
                        // Include the positive-side leaf if the last target is on a split.
                        const real reach = search.Fixed() ? ray.high + 1e-10 * ray.high : ray.high;
                        const tPoint b = a + reach * q.normal;
                        const C::SegmentQuery<dim> query(root, a, b);
                        lines[size_t(i)] = {real(Slot(i)),a.x(),a.y(),a.z(),b.x(),b.y(),b.z(),reach};
                        tree.VisitIntersectingRanks(query.Box(), query, [&](int peer) { routes.emplace_back(peer, i); });
                    }
                }, [&](const auto &route) { send[route.first].push_back(route.second); }); });
            const auto remote = ExchangeRecords(context, lines, send);
            std::vector<std::array<real, 8>> crossings;
            context->LocalStage([&]
                                {
                const auto &active = source.solid.Activity().Flags();
                const auto read = remote.rows.Read();
                const auto records = read.View();
                const auto &offsets = remote.sourceOffsets;
                struct Crossing
                {
                    size_t peer;
                    std::array<real, 8> row;
                };
                CollectSetupRecords<Crossing>(remote.rows.RowCount(), 12, [&](index first, index last, auto &results)
                                               {
                    size_t peer = size_t(std::upper_bound(offsets.begin(), offsets.end(), first) - offsets.begin() - 1);
                    for (index i = first; i < last; ++i)
                    {
                        while (i == offsets[peer + 1]) ++peer;
                        const auto *v = records.Row(i);
                        const C::SegmentQuery<dim> query(root, tPointConstMap(v + 1), tPointConstMap(v + 4));
                        tree.VisitOwnedLeaves(query.Box(), query, [&](index cell)
                                              {
                            const auto key = tree.OwnedNode(cell);
                            const auto hit = query.Intersection(key);
                            DNDS_check_throw_info(hit, "lost immersed ray interval");
                            const tPoint center = root.Sample(key, 1u << dim);
                            const auto numeric = source.numbering->LeafToCell(cell);
                            const bool fluid = active[cell];
                            DNDS_check_throw_info(!fluid || numeric != UnInitIndex, "active wall station has no numerical cell");
                            // Carry the donor's own scale in the activity slot. Zero still
                            // marks an inactive crossing, including on a remote partition.
                            const real halfSide = fluid ? std::ldexp(source.space.Mesh().Root().side, -int(key.level) - 1) : 0;
                            results.push_back({peer, {v[0], real(fluid ? Slot(numeric) : 0), hit->begin * v[7], hit->end * v[7],
                                                       center.x(), center.y(), center.z(), halfSide}});
                        });
                    }
                }, [&](const auto &crossing)
                   {
                    back[crossing.peer].push_back(index(crossings.size()));
                    crossings.push_back(crossing.row);
                }); });
            const auto leaves = ExchangeRecords(context, crossings, back);
            std::vector<Segment> segments;
            std::vector<Station> stations;
            std::vector<index> segmentOffsets(rays.size() + 1);
            context->LocalStage([&]
                                {
                const auto read=leaves.rows.Read();
                const auto rows = read.View();
                std::vector<index> cursor(rays.size(), 0);
                for (index i = 0; i < leaves.rows.RowCount(); ++i)
                    ++cursor.at(size_t(rows(i, 0)));
                const index total = OMP::ExclusivePrefixRows(index(rays.size()), [&](index row) { return cursor[size_t(row)]; },
                    [&](index row, index offset)
                    {
                        if (row < index(rays.size()))
                        {
                            auto &ray = rays[size_t(row)];
                            ray.first = offset;
                            ray.end = offset + cursor[size_t(row)];
                        }
                    }, "immersed ray interval offsets");
                stations.resize(size_t(total));
                OMP::ForRows(0, index(rays.size()), [&](index i)
                             { cursor[size_t(i)] = rays[size_t(i)].first; });
                // Received rows can share a ray. Keep their peer and input
                // ordering during this inexpensive scatter into fixed slots.
                for (int peer=0;peer<mpi.size;++peer)
                    for (index i=leaves.sourceOffsets[peer];i<leaves.sourceOffsets[peer+1];++i)
                    {
                        const auto *v = rows.Row(i);
                        stations[size_t(cursor[size_t(v[0])]++)] = {peer,int(v[1]),0,v[7]>0,v[7],0,v[2],v[3],tPointConstMap(v+4)};
                    }
                std::vector<index> segmentCounts(rays.size(), 0);
                OMP::ForSetupRows(0, index(rays.size()), [&](index i)
                                  {
                    const auto &r = rays[size_t(i)];
                    const auto &q=sites[r.site];
                    DNDS_check_throw_info(r.first < r.end, "missing immersed ray support");
                    std::sort(stations.begin() + r.first, stations.begin() + r.end,
                              [](const auto &a,const auto &b) { return a.begin < b.begin; });
                    real previous=0;
                    int depth=0;
                    const real tol = r.OwnershipTolerance();
                    auto &count = segmentCounts[size_t(i)];
                    for (index j = r.first; j < r.end; ++j)
                    {
                        auto &x = stations[size_t(j)];
                        DNDS_check_throw_info(std::abs(x.begin-previous)<=tol && x.end>x.begin,
                                              "gap or duplicate in immersed ray ownership");
                        previous=x.end;
                        x.depth=depth++;
                        const tPoint offset=x.center-q.point;
                        x.height=offset.dot(q.normal);
                        // A cell mean does not approach the wall trace as its center
                        // grazes the wall. Reject that 1/height amplification before
                        // choosing either modeled stations or the molecular fallback.
                        // Keep the crossing itself for interval and adjacency checks.
                        x.active=x.active && x.height>=x.halfSide && (!search.Fixed() || x.height<=r.high) && x.height>=x.begin && x.height<=x.end &&
                            (offset-x.height*q.normal).norm()<=search.maxCenterOffset*length;
                        count += 2 * int(x.active);
                    }
                });
                const index nSegments = OMP::ExclusivePrefixRows(index(rays.size()), [&](index i) { return segmentCounts[size_t(i)]; },
                    [&](index i, index offset) { segmentOffsets[size_t(i)] = offset; }, "immersed ray visibility offsets");
                segments.resize(size_t(nSegments));
                OMP::ForSetupRows(0, index(rays.size()), [&](index i)
                                  {
                    const auto &r = rays[size_t(i)];
                    const auto &q = sites[r.site];
                    auto target = segmentOffsets[size_t(i)];
                    for (index j = r.first; j < r.end; ++j)
                    {
                        const auto &x = stations[size_t(j)];
                        if (!x.active) continue;
                        segments[size_t(target++)] = {q.point, q.point + x.height * q.normal, q.body, q.primitive};
                        segments[size_t(target++)] = {q.point, x.center, q.body, q.primitive};
                    }
                }); });
            const auto visible = Visible(source, wall, segments);
            context->LocalStage([&]
                                { OMP::ForSetupRows(0, index(rays.size()), [&](index i)
                                                    {
                    const auto &ray = rays[size_t(i)];
                    index j = segmentOffsets[size_t(i)];
                    for (index row = ray.first; row < ray.end; ++row)
                    {
                        auto &x = stations[size_t(row)];
                        if (x.active)
                        {
                            x.active = visible.at(size_t(j)) && visible.at(size_t(j + 1));
                            j += 2;
                        }
                    } }); });
            return stations;
        }

        template <class T>
        R::Array<T> ArrayOf(const std::vector<T> &items)
        {
            return R::BuildArrayRows<T>(items.size(), [](size_t)
                                        { return 1; }, [&](size_t i, auto row)
                                        { row[0] = items[i]; }, 1);
        }

        // Reverse a setup permutation of point queries to return five flow
        // values per sample. Never exchange the donor's full modal field.
        template <int dim>
        R::RowTransferPlan PolynomialRoute(const CartesianDomainSource<dim> &source,
                                           const std::vector<std::array<real, 4>> &points,
                                           std::vector<std::vector<index>> send, ImmersedSampling &sampling)
        {
            const auto &context = source.space.Mesh().Topology().Context();
            R::Array<real> table;
            context->LocalStage([&]
                                { table = R::BuildArrayRows<real>(points.size(), [](size_t)
                                                                  { return 4; }, [&](size_t i, auto row)
                                                                  { std::copy_n(points[i].data(), 4, row.begin()); }, 4); });
            const auto batch = R::SparseBatchExchange::Build(context, table.RowCount(), std::move(send));
            const auto received = batch.Exchange(table);
            context->LocalStage([&]
                                {
                const auto access = source.space.Mesh().AcquireRead();
                const auto mesh = access.HostView();
                Geom::tGPoint axes = Geom::tGPoint::Identity();
                for (int i = 0; i < dim; ++i)
                    for (int j = 0; j < dim; ++j)
                        axes(i,j) = mesh.root.axes[i][j];
                const auto basis = CFV::Math::MakeCartesianTaylorBasis(dim, 2, axes);
                const auto read = received.Read();
                const auto rows = read.View();
                std::vector<ImmersedPolynomialPoint> queries(size_t(rows.RowCount()));
                OMP::ForSetupRows(0, rows.RowCount(), [&](index row)
                                  {
                    const auto *v = rows.Row(row);
                    auto &query = queries[size_t(row)];
                    const bool backup = v[0] < 0;
                    query.cell = Slot(index(backup ? -1 - v[0] : v[0]));
                    DNDS_check_throw_info(query.cell < source.numbering->Cells().NumOwned(), "invalid wall sample owner");
                    query.modes = backup ? 0 : basis.basis.size - 1;
                    if (backup) return;
                    // The request contains world displacement divided by half side.
                    const auto p = basis.Point<false>({v[1], v[2], v[3]}, {0,0,0}, 1.);
                    for (int m = 0; m < query.modes; ++m)
                        query.shape[m] = basis.ReconstructionDerivative<false>(0, m, p);
                });
                sampling.queries = R::MetadataBuffer<ImmersedPolynomialPoint>(queries);
                sampling.queries.SetDiagnosticName("Cauchy/WallModel/IBM/polynomialQueries", DNDS_ALLOCATION_SITE()); });
            return batch.Route().Reverse();
        }

        struct Target
        {
            index donor = -1, lower = -1, upper = -1, third = -1;
            real height = 0;
        };

        // The point itself needs an active leaf. Projected center eligibility
        // only controls the molecular backup and ray interpolation supports.
        void LocateTargets(const Ray &r, const WallRaySearchSettings &search, real length,
                           const std::vector<Station> &stations, SpanView<Target> targets, index &fallback)
        {
            index end = r.first;
            while (end < r.end && !stations[end].halfSide)
                ++end;
            while (end < r.end && stations[end].halfSide)
            {
                if (fallback < 0 && stations[end].active)
                    fallback = end;
                ++end;
            }
            index j = r.first;
            const real tol = r.OwnershipTolerance();
            for (size_t k = 0; k < search.heights.size(); ++k)
            {
                auto &t = targets[k];
                const real d = search.heights[k] * length;
                if (d < r.low || d > r.high)
                    continue;
                t.height = d;
                // Clipping uses a rounded endpoint before conversion back to
                // height. Apply the same ownership tolerance to both sides
                // of a split so a tie belongs to the next leaf along the ray.
                while (j < end && stations[j].end - d <= tol)
                    ++j;
                if (j == end || !stations[j].halfSide || stations[j].depth < search.skipLayers || stations[j].begin - d > tol)
                    continue;
                t.donor = j;
                if (search.sampling != "fixedRay")
                    continue;
                for (index p = r.first; p < end; ++p)
                {
                    const auto &s = stations[p];
                    if (!s.active || s.depth < search.skipLayers)
                        continue;
                    if (s.height <= d)
                        t.lower = p;
                    if (s.height >= d)
                    {
                        t.upper = p;
                        break;
                    }
                }
                if (t.upper < 0 || t.lower == t.upper)
                    continue;
                // -1 denotes the wall endpoint. When it is already the lower
                // bracket endpoint, it cannot be the third point as well.
                real best = t.lower < 0 ? std::numeric_limits<real>::infinity() : d;
                t.third = t.lower < 0 ? -2 : -1;
                const real lo = t.lower < 0 ? 0. : stations[t.lower].height;
                const real hi = stations[t.upper].height;
                for (index p = r.first; p < end; ++p)
                {
                    const auto &s = stations[p];
                    if (!s.active || s.depth < search.skipLayers || (s.height >= lo && s.height <= hi))
                        continue;
                    if (std::abs(s.height - d) < best)
                    {
                        t.third = p;
                        best = std::abs(s.height - d);
                    }
                }
                if (best > search.maxThirdDistance * length)
                    t.third = -2;
            }
        }

        template <int dim>
        ImmersedColumnPlan FixedPlan(const FiniteVolume &fv, const CartesianDomainSource<dim> &source,
                                     const std::vector<ImmersedColumnSite> &sites, const std::vector<Ray> &rays,
                                     const std::vector<Station> &traced)
        {
            const auto context = fv.Metrics().Communication();
            const MPIInfo mpi(context->Communicator());
            const auto &model = fv.Settings().numerics.wallModel;
            const auto &search = model.search;
            const size_t width = search.heights.size();
            R::Array<ImmersedColumn> columnRows;
            R::Array<WallModel::PointRow> stationRows;
            index remote = 0;
            ImmersedSampling sampling;
            sampling.fixed = true;
            sampling.polynomial = search.sampling == "fixedReconstruction";
            std::vector<Target> targets;
            std::vector<index> fallback, checks;
            std::vector<Segment> segments;
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(width && rays.size() <= size_t(INT32_MAX) / width, "too many fixed wall targets");
                targets.resize(rays.size() * width);
                fallback.resize(rays.size(), -1);
                OMP::ForSetupRows(0, index(rays.size()), [&](index i)
                                  { LocateTargets(rays[i], search, model.referenceLength, traced, {&targets[i * width], index(width)}, fallback[i]); });
                if (!sampling.polynomial) return; // A visible upper bracket certifies the ray prefix.
                checks.reserve(targets.size());
                segments.reserve(targets.size());
                for (size_t j = 0; j < targets.size(); ++j)
                {
                    const auto &t = targets[j];
                    if (t.donor < 0) continue;
                    const auto &q = sites[rays[j / width].site];
                    checks.push_back(index(j));
                    segments.push_back({q.point, q.point + t.height * q.normal, q.body, q.primitive});
                } });
            if (sampling.polynomial)
            {
                const auto visible = Visible(source, *fv.PreparedGeometry().Immersed(), segments);
                for (size_t j = 0; j < checks.size(); ++j)
                    if (!visible[j])
                        targets[checks[j]].donor = -1;
            }

            std::vector<std::array<real, 4>> points;
            std::vector<std::vector<index>> send(mpi.size);
            std::vector<R::RowRequest> requests;
            context->LocalStage([&]
                                {
                std::vector<ImmersedColumn> columns(rays.size());
                std::vector<WallModel::PointRow> stations;
                std::vector<ImmersedRayBracket> brackets;
                stations.reserve(targets.size());
                if (sampling.polynomial) points.reserve(targets.size() + rays.size());
                else brackets.reserve(targets.size());
                std::map<std::pair<int,int>,int> slots;
                const auto query = [&](const Station &s, bool backup, const tPoint &delta)
                {
                    const int slot = Slot(index(points.size()));
                    send[s.donor].push_back(slot);
                    points.push_back({backup ? -1. - s.cell : real(s.cell), delta.x(), delta.y(), delta.z()});
                    remote += s.donor != mpi.rank;
                    return slot;
                };
                const auto center = [&](index j)
                {
                    if (j < 0) return -1;
                    const auto &s = traced[j];
                    const auto key = std::make_pair(s.donor, s.cell);
                    auto [it, added] = slots.try_emplace(key, -1);
                    if (added)
                    {
                        if (sampling.polynomial)
                            it->second = query(s, true, tPoint::Zero());
                        else
                        {
                            it->second = Slot(index(requests.size()));
                            requests.push_back({s.donor, s.cell, it->second});
                            remote += s.donor != mpi.rank;
                        }
                    }
                    return it->second;
                };
                for (size_t i = 0; i < rays.size(); ++i)
                {
                    auto &c = columns[i];
                    c.site = rays[i].site;
                    const auto &q = sites[c.site];
                    c.wall = {{q.normal.x(), q.normal.y(), q.normal.z()}, fv.Settings().boundaries.at(std::to_string(q.zone)).temperature};
                    c.molecular = center(fallback[i]);
                    if (c.molecular >= 0) c.height = traced[fallback[i]].height;
                    c.first = index(stations.size());
                    bool inRange = false;
                    for (size_t k = 0; k < width; ++k)
                    {
                        const auto &t = targets[i * width + k];
                        inRange |= t.height > 0;
                        if (t.donor < 0) continue;
                        int slot;
                        if (sampling.polynomial)
                        {
                            const auto &s = traced[t.donor];
                            slot = query(s, false, (q.point + t.height * q.normal - s.center) / s.halfSide);
                        }
                        else
                        {
                            if (t.upper < 0) continue;
                            slot = Slot(index(brackets.size()));
                            ImmersedRayBracket b{center(t.lower),center(t.upper),-1,Slot(c.molecular),0,0,0};
                            if (t.lower != t.upper)
                            {
                                const real l = t.lower < 0 ? 0 : traced[t.lower].height;
                                const real r = traced[t.upper].height;
                                b.fraction = (t.height-l)/(r-l);
                                if (t.third != -2)
                                {
                                    const real x = t.third < 0 ? 0 : traced[t.third].height;
                                    b.third = center(t.third);
                                    b.thirdWeight = (t.height-l)*(t.height-r)/((x-l)*(x-r));
                                    b.rightCorrection = -b.thirdWeight*(x-l)/(r-l);
                                }
                            }
                            brackets.push_back(b);
                        }
                        stations.push_back({slot,false,t.height});
                    }
                    c.end = index(stations.size());
                    sampling.clipped += !inRange;
                    sampling.unsupported += inRange && c.first == c.end;
                }
                columnRows = ArrayOf(columns);
                stationRows = ArrayOf(stations);
                columnRows.SetName("Cauchy/WallModel/IBM/columns", DNDS_ALLOCATION_SITE());
                stationRows.SetName("Cauchy/WallModel/IBM/stations", DNDS_ALLOCATION_SITE());
                if (!sampling.polynomial)
                {
                    sampling.brackets = R::MetadataBuffer<ImmersedRayBracket>(brackets);
                    sampling.brackets.SetDiagnosticName("Cauchy/WallModel/IBM/rayBrackets", DNDS_ALLOCATION_SITE());
                } });
            auto route = sampling.polynomial
                             ? PolynomialRoute(source, points, std::move(send), sampling)
                             : R::RowTransferPlan(context, source.numbering->Cells().NumOwned(), index(requests.size()), requests);
            return {std::move(columnRows), std::move(stationRows), PrepareFluxProjection(fv, sites), std::move(route), index(sites.size()), remote, {model.referenceLength, model.heatFluxFloor, 0, 0}, std::move(sampling)};
        }

        template <int dim>
        ImmersedColumnPlan Build(const FiniteVolume &fv, const CartesianDomainSource<dim> &source)
        {
            const auto context = fv.Metrics().Communication();
            const MPIInfo mpi(context->Communicator());
            const auto &wall = *fv.PreparedGeometry().Immersed();
            const auto &settings = fv.Settings();
            const auto &model = settings.numerics.wallModel;
            const auto &search = model.search;
            const auto sites = OwnedColumnSites(fv);
            std::vector<Ray> rays;
            context->LocalStage([&]
                                {
                for (auto zone:search.zones)
                    DNDS_check_throw_info(wall.HasZone(zone),"wall search must target immersed zones");
                rays.resize(sites.size());
                OMP::ForSetupRows(0, index(sites.size()), [&](index i)
                                  {
                    const auto &q=sites[i];
                    if (!q.selected) return;
                    real lo=search.minHeight,hi=search.maxHeight;
                    for (const auto &region:search.regions)
                    {
                        if (region.zone!=-1 && region.zone!=q.zone) continue;
                        const tPoint x=q.point/model.referenceLength;
                        if ((x.array()<tPointConstMap(region.lower.data()).array()).any() ||
                            (x.array()>tPointConstMap(region.upper.data()).array()).any()) continue;
                        lo=region.minHeight;hi=region.maxHeight;break;
                    }
                    rays[size_t(i)] = {i,lo*model.referenceLength,hi*model.referenceLength};
                });
                rays.erase(std::remove_if(rays.begin(), rays.end(), [](const Ray &ray) { return ray.site < 0; }), rays.end()); });
            DNDS_check_throw_info(MPI::AllreduceValue<MPI::Reduction::Sum>(index(rays.size()), mpi.comm) > 0,
                                  "empty immersed wall-model selection");
            auto traced = Trace(source, wall, sites, search, model.referenceLength, rays);
            if (search.Fixed())
                return FixedPlan(fv, source, sites, rays, traced);
            R::Array<ImmersedColumn> columnRows;
            R::Array<WallModel::PointRow> stationRows;
            index remote = 0;
            std::vector<R::RowRequest> requests;
            context->LocalStage([&]
                                {
                struct MolecularDonor
                {
                    int rank = -1, cell = -1;
                    real height = 0;
                };
                std::vector<MolecularDonor> molecule(rays.size());
                std::vector<ImmersedColumn> columns(rays.size());
                const index count = index(rays.size());
                const index parts = std::min(index(OMP::DistributedThreads()), std::max(count, index(1)));
                const index stride = count / parts, remainder = count % parts;
                OMP::ForSetupRows(0, parts, [&](index part)
                                  {
                    const index first = part * stride + std::min(part, remainder);
                    const index end = first + stride + (part < remainder);
                    index maximum = 0;
                    for (index i = first; i < end; ++i)
                        maximum = std::max(maximum, rays[size_t(i)].end - rays[size_t(i)].first);
                    std::vector<Station> eligible;
                    eligible.reserve(size_t(maximum));
                    WallModel::StationSelectionScratch scratch;
                    scratch.logHeight.reserve(size_t(maximum));
                    scratch.chosen.reserve(size_t(std::min(index(search.stations), maximum)));
                    for (index i = first; i < end; ++i)
                    {
                        auto &ray = rays[size_t(i)];
                        auto &column = columns[size_t(i)];
                        const auto &q = sites[ray.site];
                        column.site = ray.site;
                        column.wall = {{q.normal.x(), q.normal.y(), q.normal.z()}, settings.boundaries.at(std::to_string(q.zone)).temperature};
                        auto &fallback = molecule[size_t(i)];
                        eligible.clear();
                        for (index j = ray.first; j < ray.end; ++j)
                        {
                            const auto &station = traced[size_t(j)];
                            if (!station.active) continue;
                            if (fallback.rank < 0) fallback = {station.donor, station.cell, station.height};
                            if (station.depth >= search.skipLayers && station.height >= ray.low && station.height <= ray.high)
                                eligible.push_back(station);
                        }
                        WallModel::SelectStations(eligible, search.stations, scratch);
                        std::copy(eligible.begin(), eligible.end(), traced.begin() + ray.first);
                        ray.end = ray.first + index(eligible.size());
                    }
                });
                std::vector<index> stationOffsets(rays.size() + 1);
                const auto stationCount = OMP::ExclusivePrefixRows(count, [&](index i)
                    { const auto &ray = rays[size_t(i)]; return ray.end - ray.first; },
                    [&](index i, index offset) { stationOffsets[size_t(i)] = offset; }, "selected immersed station offsets");
                std::vector<WallModel::PointRow> stations(static_cast<size_t>(stationCount));
                std::map<std::pair<int,int>,int> slots;
                const auto insert=[&](int rank, int cell){
                    auto [it,added]=slots.try_emplace({rank,cell},Slot(requests.size()));
                    if (added)
                    {
                        requests.push_back({rank,cell,it->second});
                        remote+=rank!=mpi.rank;
                    }
                    return it->second;
                };
                for (index i = 0; i < count; ++i)
                {
                    const auto &r = rays[size_t(i)];
                    const auto &fallback = molecule[size_t(i)];
                    auto &c = columns[size_t(i)];
                    if (fallback.rank >= 0)
                    {
                        c.molecular = insert(fallback.rank, fallback.cell);
                        c.height = fallback.height;
                    }
                    c.first = stationOffsets[size_t(i)];
                    c.end = stationOffsets[size_t(i + 1)];
                    int previous=-2;
                    for (index j = r.first; j < r.end; ++j)
                    {
                        const auto &s = traced[size_t(j)];
                        stations[size_t(c.first + j - r.first)] = {insert(s.donor,s.cell),s.depth==previous+1,s.height};
                        previous=s.depth;
                    }
                }
                columnRows=ArrayOf(columns);
                stationRows=ArrayOf(stations);
                columnRows.SetName("Cauchy/WallModel/IBM/columns", DNDS_ALLOCATION_SITE());
                stationRows.SetName("Cauchy/WallModel/IBM/stations", DNDS_ALLOCATION_SITE()); });
            R::RowTransferPlan route(context, source.numbering->Cells().NumOwned(), index(requests.size()), requests);
            return {std::move(columnRows), std::move(stationRows), PrepareFluxProjection(fv, sites), std::move(route), index(sites.size()), remote, {model.referenceLength, model.heatFluxFloor, model.eta.value_or(-1), 0}, {}};
        }
    }

    ImmersedColumnPlan ImmersedColumnPlan::Prepare(const FiniteVolume &fv)
    {
        return fv.PreparedGeometry().VisitSource([&](const auto &source) -> ImmersedColumnPlan
                                                 {
            if constexpr (std::is_same_v<std::decay_t<decltype(source)>,ssp<Geom::UnstructuredMesh>>)
                throw std::logic_error("immersed column search requires Cartesian tree");
            else return Build(fv,source); });
    }
}
