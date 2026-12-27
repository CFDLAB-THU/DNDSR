#include "ImmersedFluxProjection.hpp"
#include "ImmersedObservations.hpp"
#include "ImmersedWall.hpp"
#include "FiniteVolume.hpp"
#include "Geom/Cartesian/WallFootprint.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include "DNDS/Runtime/Array/RowBuilder.hpp"
#include "DNDS/Core/OMP.hpp"
#include <unordered_map>

namespace DNDS::Cauchy
{
    namespace
    {
        namespace C = Geom::Cartesian;
        namespace R = Runtime;
        using Geom::tPoint;
        using Geom::tPointConstMap;
        using Geom::Setup::ExchangeRecords;

        bool Selected(const DomainSettings &settings, int zone)
        {
            const auto &bc = settings.boundaries.at(std::to_string(zone));
            const auto &zones = settings.numerics.wallModel.search.zones;
            const bool selected = std::find(zones.begin(), zones.end(), zone) != zones.end();
            const bool eligible = bc.kind == "noSlipWall" && bc.thermal == "isothermal" && bc.temperature > 0;
            DNDS_check_throw_info(!selected || eligible, "immersed wall model needs a stationary isothermal wall");
            return eligible && (zones.empty() || selected);
        }

        // Integrate each quadrature point over a distinct rectangular tile.
        // The indexing of a tensor-product quadrature need not be lexicographic.
        struct Tile
        {
            tPoint center = tPoint::Zero();
            std::array<real, 2> span{};
            real fraction = 1;
        };
        template <int dim>
        std::vector<Tile> Tiles(const DomainSettings &settings)
        {
            const bool modal = settings.numerics.reconstruction == "variational";
            const Geom::Elem::Quadrature rule(Geom::Elem::Element{dim == 2 ? Geom::Elem::Line2 : Geom::Elem::Quad4},
                                              modal ? settings.numerics.RHSIntegrationOrder() : 1);
            std::vector<Tile> tiles(rule.GetNumPoints());
            real sum = 0;
            for (int i = 0; i < rule.GetNumPoints(); ++i)
                sum += rule.GetWeight(i);
            for (int i = 0; i < rule.GetNumPoints(); ++i)
            {
                auto &tile = tiles[i];
                const auto [x, w] = rule.GetQuadraturePointInfo(i);
                for (int d = 0; d < dim - 1; ++d)
                {
                    real before = 0, width = 0;
                    for (int j = 0; j < rule.GetNumPoints(); ++j)
                    {
                        const auto [p, area] = rule.GetQuadraturePointInfo(j);
                        if (p[d] < x[d])
                            before += area;
                        if (p[d] == x[d])
                            width += area;
                    }
                    tile.span[d] = width / sum;
                    tile.center[d] = (2 * before + width) / sum - 1;
                    tile.fraction *= tile.span[d];
                }
                DNDS_check_throw_info(w > 0 && std::abs(tile.fraction - w / sum) < 1e-13,
                                      "projected wall loads require a positive tensor quadrature");
            }
            return tiles;
        }

        struct AngularPatch
        {
            C::PhysicalWallCell cell;
            tPoint normal;
            int rank;
        };
        struct Body
        {
            index id;
            tPoint center = tPoint::Zero();
            std::vector<AngularPatch> patches;
            std::optional<Geom::BoundingBoxTree> boxes;
        };

        struct Part
        {
            index body, first, end, point, face;
            real weight, cosine, fraction;
            bool repaired;
        };
        struct Block
        {
            std::vector<Part> parts;
            std::vector<C::WallOverlap> hits;
        };
        template <class Point>
        tPoint World(const Point &v)
        {
            tPoint x = tPoint::Zero();
            std::copy(v.begin(), v.end(), x.data());
            return x;
        }

        // One row per selected point, on the active cell owner only. Face
        // numbering includes every ordinary outer boundary as well.
        template <int dim>
        std::vector<Block> Intersections(const FiniteVolume &fv, const CartesianDomainSource<dim> &source,
                                         const std::map<int, Body> &bodies)
        {
            const auto &wall = *fv.PreparedGeometry().Immersed();
            const auto tile = Tiles<dim>(fv.Settings());
            const auto mesh = source.space.Mesh().AcquireRead();
            const auto grid = mesh.HostView();
            const auto read = fv.ReadBoundaryFaces();
            const auto faces = read.View();
            constexpr index batch = 256;
            std::vector<Block> blocks((faces.RowCount() + batch - 1) / batch);
            OMP::ForSetupRows(0, index(blocks.size()), [&](index b)
                              {
                auto &out = blocks[b];
                for (index j = batch*b; j < std::min<index>(batch*(b+1),faces.RowCount()); ++j)
                {
                    const auto &f = faces(j,0);
                    const auto it = bodies.find(f.zone);
                    if (it == bodies.end()) continue;
                    const auto &body = it->second;
                    const index leaf = source.numbering->CellToLeaf(f.cell);
                    DNDS_check_throw_info(leaf >= 0 && leaf < grid.ownedCells, "wall projection requires an owned active receiver");
                    const real h = grid.CellSide(leaf), side = grid.FaceSide(f.face);
                    const real area = dim == 2 ? side : side * side;
                    const tPoint owner = World(grid.CellCenter(leaf));
                    const tPoint center = tPointConstMap(f.point.data());
                    const tPoint m = tPointConstMap(f.normal.data());
                    C::WallIntercept ref;
                    if (wall.stationary)
                        ref = wall.stationary->Project(center, 2*h, owner);
                    else
                        ref.normal = (center - body.center).normalized();
                    C::WallFootprint part{};
                    part.normal = m;
                    part.dimension = dim;
                    const unsigned parent = grid.FaceCells(f.face)[0] == leaf ? 0 : 1;
                    for (int d = 0; d < dim-1; ++d)
                    {
                        C::Point<dim-1> axis{};
                        axis[d] = 1;
                        part.tangent[d] = (World(grid.FacePointInParent(f.face, parent, axis)) - center).normalized();
                    }
                    for (index k = 0; k < index(tile.size()); ++k)
                    {
                        const auto &q = tile[k];
                        part.center = center;
                        for (int d = 0; d < dim-1; ++d)
                        {
                            part.center += (.5 * side * q.center[d]) * part.tangent[d];
                            part.span[d] = .5 * side * q.span[d];
                        }
                        const index first = index(out.hits.size());
                        if (wall.stationary)
                            wall.stationary->Overlaps(part, ref, owner, h, out.hits);
                        else
                        {
                            const tPoint pad = tPoint::Constant(3*h);
                            body.boxes->QueryBox({owner-pad,owner+pad}, [&](index indexInRule) {
                                const auto &patch=body.patches[indexInRule];
                                if (patch.normal.dot(ref.normal) <= 0) return;
                                tPoint witness;
                                const auto &c = patch.cell;
                                const real a = part.Overlap({c.nodes.data(), c.nodeCount}, patch.normal, witness);
                                if (a > 0 && (witness - owner).squaredNorm() <= 9*h*h && patch.normal.dot(owner - witness) > 0)
                                    out.hits.push_back({c.site, patch.rank, a});
                            });
                        }
                        const real w = q.fraction * area;
                        const real cosine = std::max(real(0), -m.dot(ref.normal));
                        const bool gap = first == index(out.hits.size()) && cosine > 1e-13;
                        if (gap)
                        {
                            // At a crease the nearest sheet may end inside this
                            // tile. Repair only a positive missing footprint.
                            if (!wall.stationary)
                            {
                                OptionalRef<const AngularPatch> best;
                                real score = 0;
                                for (const auto &p : body.patches)
                                    if (p.normal.dot(ref.normal) > score)
                                    {
                                        best.Emplace(p);
                                        score = p.normal.dot(ref.normal);
                                    }
                                DNDS_check_throw_info(best, "missing angular wall patch");
                                ref.primitive = best->cell.site;
                                ref.ownerRank = best->rank;
                            }
                            out.hits.push_back({ref.primitive,ref.ownerRank,w*cosine});
                        }
                        std::sort(out.hits.begin()+first, out.hits.end(), [](const auto &a, const auto &b){return a.site < b.site;});
                        out.parts.push_back({body.id,first,index(out.hits.size()),j*index(tile.size())+k,j,w,cosine,q.fraction,gap});
                    }
                } });
            return blocks;
        }

        struct Key
        {
            index body, site;
            bool operator==(const Key &other) const { return body == other.body && site == other.site; }
        };
        struct Hash
        {
            size_t operator()(const Key &k) const { return std::hash<index>{}(k.site) ^ (std::hash<index>{}(k.body) << 1); }
        };

        // A single set of remote slots covers both the residual and the
        // independent polynomial observation route. Only partial areas cross
        // to the owner in setup. The reverse route carries scales once and
        // the six per-site results on subsequent evaluations.
        struct Slots
        {
            index owned;
            std::unordered_map<Key, index, Hash> lookup;
            std::vector<std::array<index, 3>> keys;
            std::vector<std::vector<index>> send;
            std::vector<std::array<real, 1>> area;

            index Resolve(Key key, int rank, int local)
            {
                auto [it, added] = lookup.try_emplace(key, index(area.size()));
                if (added)
                {
                    DNDS_check_throw_info(rank >= 0 && rank < int(send.size()) && rank != local, "unknown physical site owner");
                    const index ghost = index(keys.size());
                    send[rank].push_back(ghost);
                    keys.push_back({key.body, key.site, ghost});
                    area.push_back({0});
                }
                return it->second;
            }

            void Normalize(const std::shared_ptr<R::CommunicationContext> &context, const std::vector<ImmersedColumnSite> &sites,
                           ImmersedFluxProjection &plan)
            {
                const MPIInfo mpi(context->Communicator());
                plan.ghosts = index(keys.size());
                if (MPI::AllreduceValue<MPI::Reduction::Sum>(plan.ghosts, mpi.comm))
                {
                    std::vector<std::array<real, 1>> partial;
                    context->LocalStage([&]
                                        { partial.assign(area.begin() + owned, area.end()); });
                    const auto ids = ExchangeRecords(context, keys, send);
                    const auto sums = ExchangeRecords(context, partial, std::move(send));
                    std::vector<std::array<index, 2>> reply;
                    std::vector<std::vector<index>> back(mpi.size);
                    context->LocalStage([&]
                                        {
                        DNDS_check_throw_info(ids.sourceOffsets==sums.sourceOffsets,"inconsistent wall area routes");
                        const auto a = ids.rows.Read();
                        const auto b = sums.rows.Read();
                        const auto key = a.View();
                        const auto sum = b.View();
                        for (int peer=0;peer<mpi.size;++peer)
                            for (index i=ids.sourceOffsets[peer]; i<ids.sourceOffsets[peer+1];++i)
                            {
                                const index row = lookup.at({key(i,0),key(i,1)});
                                DNDS_check_throw_info(row < owned,"wall area delivered to non-owner");
                                area[row][0] += sum(i,0);
                                back[peer].push_back(index(reply.size()));
                                reply.push_back({key(i,2),row});
                            } });
                    const auto rows = ExchangeRecords(context, reply, std::move(back));
                    std::vector<R::RowRequest> requests;
                    context->LocalStage([&]
                                        {
                        const auto read = rows.rows.Read();
                        const auto row = read.View();
                        for (int peer=0;peer<mpi.size;++peer)
                            for (index i=rows.sourceOffsets[peer];i<rows.sourceOffsets[peer+1];++i)
                                requests.push_back({peer,row(i,1),row(i,0)});
                        DNDS_check_throw_info(index(requests.size())==plan.ghosts,"missing physical site slot"); });
                    plan.route.emplace(context, owned, plan.ghosts, requests);
                }
                context->LocalStage([&]
                                    {
                    for (index i=0;i<owned;++i)
                    {
                        if (!sites[i].selected) continue;
                        auto &a = area[i][0];
                        const real target = sites[i].weight;
                        DNDS_check_throw_info(a >= 0 && target > 0 && std::isfinite(a), "invalid wall area");
                        plan.maxSourceDefect = std::max(plan.maxSourceDefect, std::abs(a/target-1));
                        // An isolated clipped sliver must never be amplified
                        // without bound. Use the unique visible observer for
                        // an otherwise uncovered physical site.
                        if (a <= 1e-12*target)
                        {
                            ++plan.repairedSites;
                            a = 0;
                        }
                        else
                            a = target/a;
                    } });
                if (plan.route)
                {
                    R::Array<real> local;
                    context->LocalStage([&]
                                        { local = R::BuildArrayRows<real>(owned, [](size_t)
                                                                          { return 1; }, [&](size_t i, auto row)
                                                                          { row[0] = area[i][0]; }, 1); });
                    const auto remote = Geom::Setup::Transfer(*plan.route, local);
                    const auto read = remote.Read();
                    for (index i = 0; i < plan.ghosts; ++i)
                        area[owned + i][0] = read.View()(i, 0);
                }
            }
        };
    }

    std::vector<ImmersedColumnSite> OwnedColumnSites(const FiniteVolume &fv)
    {
        const auto context = fv.Metrics().Communication();
        const auto &wall = *fv.PreparedGeometry().Immersed();
        const auto poses = wall.At(0, context);
        std::vector<ImmersedColumnSite> sites;
        context->LocalStage([&]
                            {
            for (size_t b=0;b<wall.bodies.size();++b)
            {
                const auto &surface = wall.bodies[b].surface;
                const bool selected = Selected(fv.Settings(),surface.Zone());
                const auto rule = wall.stationary ? wall.stationary->Quadrature() : surface.Quadrature(poses[b].pose);
                for (const auto &s : rule)
                {
                    DNDS_check_throw_info(s.site == s.primitive,"wall model requires one quadrature site per primitive");
                    sites.push_back({s.point,s.normal,s.weight,surface.Body(),s.primitive,surface.Zone(),selected});
                }
            } });
        return sites;
    }

    ImmersedFluxProjection PrepareFluxProjection(const FiniteVolume &fv, const std::vector<ImmersedColumnSite> &sites)
    {
        const auto context = fv.Metrics().Communication();
        const MPIInfo mpi(context->Communicator());
        const auto &wall = *fv.PreparedGeometry().Immersed();
        const auto poses = wall.At(0, context);
        const auto &obs = ImmersedObservations::Of(fv).Sites();
        ImmersedFluxProjection plan;
        Slots slots{};
        std::vector<Block> blocks;
        std::map<int, Body> bodies;
        std::vector<index> observers;
        index count = 0, entries = 0;
        context->LocalStage([&]
                            {
            for (size_t b=0;b<wall.bodies.size();++b)
            {
                const auto &s = wall.bodies[b].surface;
                if (!Selected(fv.Settings(),s.Zone())) continue;
                auto &body = bodies[s.Zone()];
                body.id = s.Body();
                if (!wall.stationary)
                {
                    body.center = s.BoundingBall(poses[b].pose).first;
                    // The fixed analytic rule is generated locally. Only
                    // imported walls require the distributed support.
                    std::vector<Geom::SpatialBox> boxes;
                    s.VisitAngularPatches(poses[b].pose, [&](const auto &cell,const auto &normal,int rank) {
                        auto &box = boxes.emplace_back();
                        for (int k=0;k<cell.nodeCount;++k) box.Add(cell.nodes[k]);
                        body.patches.push_back({cell,normal,rank});
                    });
                    body.boxes.emplace(boxes, Geom::BoundingBoxBackend::Native);
                }
            }
            fv.PreparedGeometry().VisitSource([&](const auto &source) {
                if constexpr (!std::is_same_v<std::decay_t<decltype(source)>,ssp<Geom::UnstructuredMesh>>)
                    blocks = Intersections(fv,source,bodies);
            });
            slots.owned = index(sites.size());
            slots.area.resize(sites.size());
            slots.send.resize(mpi.size);
            slots.lookup.reserve(sites.size());
            for (index i=0;i<slots.owned;++i)
                DNDS_check_throw_info(slots.lookup.emplace(Key{sites[i].body,sites[i].primitive},i).second,"duplicate wall site");
            observers.reserve(obs.size());
            for (const auto &q : obs)
                observers.push_back(bodies.count(q.zone) ? slots.Resolve({q.body,q.site},q.ownerRank,mpi.rank) : -1);
            for (auto &block : blocks)
            {
                count += index(block.parts.size());
                entries += index(block.hits.size());
                for (const auto &row : block.parts)
                    for (index j=row.first;j<row.end;++j)
                    {
                        auto &hit = block.hits[j];
                        hit.site = slots.Resolve({row.body,hit.site},hit.rank,mpi.rank);
                        slots.area[hit.site][0] += hit.area;
                    }
            } });
        slots.Normalize(context, sites, plan);
        context->LocalStage([&]
                            {
            slots.lookup.clear();
            const auto &scales = slots.area;
            // The visible observation anchor is unique across partitions.
            // Spread a lost site over its anchor subface in proportion to
            // the original quadrature weights, once, on that rank.
            std::map<index,std::vector<std::pair<index,real>>> missing;
            for (size_t i=0;i<obs.size();++i)
                if (observers[i] >= 0 && scales[observers[i]][0] == 0)
                    missing[obs[i].faceRow].emplace_back(observers[i],obs[i].weight);
            std::vector<ImmersedFluxRow> rows;
            std::vector<ImmersedFluxWeight> weights;
            rows.reserve(count);
            weights.reserve(entries);
            for (auto &block : blocks)
            {
                for (size_t k=0;k<block.parts.size();++k)
                {
                    const auto &row = block.parts[k];
                    const index first = index(weights.size());
                    real capacity = 0;
                    plan.repairedRows += row.repaired;
                    const auto append = [&](index slot,real area) {
                        if (area <= 0) return;
                        capacity += area/row.weight;
                        weights.push_back({slot,area/row.weight});
                    };
                    for (index j=row.first;j<row.end;++j)
                    {
                        const auto &hit = block.hits[j];
                        append(hit.site, hit.area*scales[hit.site][0]);
                    }
                    auto it = missing.find(row.face);
                    if (it != missing.end())
                    {
                        for (auto [slot,area] : it->second)
                            append(slot,area*row.fraction);
                        if (k+1 == block.parts.size() || block.parts[k+1].face != row.face)
                            missing.erase(it);
                    }
                    plan.maxRowDefect = std::max(plan.maxRowDefect,std::abs(capacity-row.cosine));
                    rows.push_back({first,index(weights.size()),row.point});
                }
                block = {};
            }
            DNDS_check_throw_info(missing.empty(),"unassigned physical wall load");
            plan.rows = R::BuildArrayRows<ImmersedFluxRow>(rows.size(), [](size_t){return 1;},
                [&](size_t i,auto row){row[0]=rows[i];},1);
            plan.weights = R::BuildArrayRows<ImmersedFluxWeight>(weights.size(), [](size_t){return 1;},
                [&](size_t i,auto row){row[0]=weights[i];},1);
            plan.observers = R::MetadataBuffer<index>(observers);
            plan.observers.SetDiagnosticName("Cauchy/WallModel/IBM/observationSlots",DNDS_ALLOCATION_SITE());
            plan.rows.SetName("Cauchy/WallModel/IBM/projectionRows",DNDS_ALLOCATION_SITE());
            plan.weights.SetName("Cauchy/WallModel/IBM/projectionWeights",DNDS_ALLOCATION_SITE()); });
        return plan;
    }
}
