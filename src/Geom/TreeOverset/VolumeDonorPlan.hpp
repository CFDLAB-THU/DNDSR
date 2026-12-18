#pragma once

#include "ActiveAssembly.hpp"
#include "Geom/Interface/DistributedDonorPointRoute.hpp"
#include <set>
#include <tuple>

namespace DNDS::Geom::TreeOverset
{
    /// Domains 0..bodyCount-1 are FG; bodyCount denotes BG. A foreground
    /// receiver may use only BG, and a background receiver only active FG.
    struct VolumeQuery
    {
        index id;
        uint32_t receiverDomain;
        ElementsGeometry::GeometryPoint point;
    };
    struct VolumeLocation
    {
        bool solid = false;
        uint32_t donorDomain = UINT32_MAX;
        DonorPointMatch match;
    };
    struct VolumeQueryCounters
    {
        uint64_t queries = 0, leafCandidates = 0, servedCandidates = 0, pointTests = 0, boxRejects = 0;
        uint64_t solidQueries = 0, fluidQueries = 0, sentBytes = 0, receivedBytes = 0;
        uint64_t preparedPointGeometries = 0, mappedExclusionBoxes = 0;
        DyadicTree::TreeQueryCounters tree;
    };

    /// Time-specific active-volume location through the existing BG overlay.
    /// Complete closed-contact tree queries route exact points to leaf owners;
    /// only local requested support is tested there. No FG-FG search or BVH is
    /// constructed. Solid classification is explicit. Every other required
    /// query must obtain an active donor, or collective preparation fails.
    template <int dim>
    class VolumeDonorPlan
    {
        struct Geometry
        {
            ActiveAssembly<dim> active;
            real lambda;
            uint64_t time, layout;
            Geometry(ActiveAssembly<dim> source, real fraction, uint64_t stage, uint64_t sampling)
                : active(std::move(source)), lambda(fraction), time(stage), layout(sampling) {}
        };
        struct State
        {
            std::shared_ptr<const Geometry> geometry;
            std::vector<VolumeQuery> queries;
            std::vector<VolumeLocation> locations;
            std::vector<DistributedDonorPointRoute> routes;
            VolumeQueryCounters counters;
        };
        std::shared_ptr<const State> _state;
        explicit VolumeDonorPlan(std::shared_ptr<const State> state) : _state(std::move(state)) {}

    public:
        static VolumeDonorPlan Prepare(ActiveAssembly<dim> active, std::vector<VolumeQuery> queries,
                                       real lambda, uint64_t timeId, uint64_t layoutId, size_t pointByteLimit = 65536, bool buildRoutes = true)
        {
            const auto &epoch = active.AssemblyEpoch();
            const auto &assembly = epoch.Masks();
            const auto &overlay = assembly.Overlay();
            const auto &tree = overlay.Tree();
            const auto context = tree.Context();
            const auto bodies = epoch.Foreground().size();
            Setup::AgreeControl(context, std::array<uint64_t, 7>{epoch.Id(), RealBits(lambda), timeId, layoutId, bodies, pointByteLimit, buildRoutes});
            std::shared_ptr<State> result;
            std::vector<ElementsGeometry::RigidPose> poses;
            std::vector<DyadicTree::LatticeBox<dim>> boxes;
            std::vector<std::string> encoded;
            const RootGeometry<dim> root(overlay.Root(), tree.Topology().Height());
            context->LocalStage([&]
                                {
                active.Validate();
                DNDS_check_throw_info(bodies<UINT32_MAX && pointByteLimit>0,"invalid donor domain or exact-point payload limit");
                poses=epoch.Motion().Poses(lambda);
                std::set<index> ids;
                for (const auto &query:queries)
                {
                    DNDS_check_throw_info(query.id>=0 && ids.insert(query.id).second && query.receiverDomain<=bodies,
                                          "invalid or duplicate volume query identity/domain");
                    const auto box=root.LatticeEnclosure(query.point.Bounds());
                    DNDS_check_throw_info(box,"required volume query lies outside the background root");
                    boxes.push_back(*box);
                    encoded.push_back(query.point.CanonicalEncoding());
                    DNDS_check_throw_info(encoded.back().size()<=pointByteLimit,"exact volume query exceeds point payload limit");
                }
                result=std::make_shared<State>();
                result->geometry=std::make_shared<const Geometry>(active,lambda,timeId,layoutId);
                result->queries=std::move(queries);
                result->locations.resize(result->queries.size());
                result->counters.queries=result->queries.size(); });
            const auto leaves = tree.IntersectBoxes(boxes);
            result->counters.tree = leaves.counters;
            struct Request
            {
                index query, leaf;
                int owner;
            };
            std::vector<Request> requests;
            std::vector<std::vector<index>> destinations;
            Runtime::Array<index> metadata;
            Runtime::Array<uint8_t> points;
            context->LocalStage([&]
                                {
                tree.ValidateFor(leaves);
                const auto candidates=leaves.leaves.Read();
                destinations.resize(size_t(tree.Size()));
                for (size_t query=0;query<result->queries.size();++query)
                {
                    DNDS_check_throw_info(!candidates.View()[query].empty(),"required volume query has no candidate BG leaf");
                    for (const auto &leaf:candidates.BorrowRow(query))
                    {
                        destinations[size_t(leaf.owner)].push_back(index(requests.size()));
                        requests.push_back({index(query),leaf.local,leaf.owner});
                        if (leaf.owner!=tree.Rank()) result->counters.sentBytes+=3*sizeof(index)+encoded[query].size();
                    }
                }
                result->counters.leafCandidates=requests.size();
                metadata=Runtime::BuildArrayRows<index>(requests.size(),[](size_t) { return size_t(3); },
                    [&](size_t row,auto out) { out[0]=index(row); out[1]=requests[row].leaf;
                        out[2]=result->queries[size_t(requests[row].query)].receiverDomain; },3);
                points=Runtime::BuildArrayRows<uint8_t>(requests.size(),
                    [&](size_t row) { return encoded[size_t(requests[row].query)].size(); },
                    [&](size_t row,auto out) { const auto &text=encoded[size_t(requests[row].query)];
                        std::copy(text.begin(),text.end(),out.begin()); }); });
            const auto requestRoute = Runtime::SparseBatchExchange::Build(context, index(requests.size()), std::move(destinations));
            metadata = requestRoute.Exchange(metadata);
            // SparseBatchExchange's convenience Exchange is intentionally for
            // fixed records. Bind its same route through the ordinary dynamic
            // row-layout PayloadPlan for exact-coordinate byte strings.
            const Runtime::PayloadPlan requestPayload(requestRoute.Route(), points.Layout(), Runtime::ElementSchema::Arithmetic<uint8_t>());
            Runtime::Array<uint8_t> receivedPoints;
            context->LocalStage([&]
                                {
                const auto &shape=requestPayload.DestinationLayout();
                for (size_t row=0;row<shape.RowCount();++row)
                    DNDS_check_throw_info(shape.RowSize(row)<=pointByteLimit,"received exact point row exceeds its byte cap");
                receivedPoints=Runtime::Array<uint8_t>(shape); });
            auto requestBinding = requestPayload.Bind(points, receivedPoints);
            requestBinding.Begin().Wait();
            points = std::move(receivedPoints);
            Runtime::Array<index> replyIds;
            Runtime::Array<real> replyPoints;
            context->LocalStage([&]
                                {
                active.Validate();
                const auto fields=metadata.Read();
                const auto payload=points.Read();
                const auto membership=overlay.ReadLeafSupport();
                const auto selected=assembly.ReadSupportActive();
                const auto bgActive=assembly.ReadBackgroundActive();
                const auto nativeRows=active.ReadSupportNativeRows();
                replyIds=Runtime::Array<index>(Runtime::RowLayout::Dense(metadata.RowCount(),6));
                replyPoints=Runtime::Array<real>(Runtime::RowLayout::Dense(metadata.RowCount(),4));
                auto ids=replyIds.Write();
                auto locations=replyPoints.Write();
                MaterialBounds vertices(poses);
                std::vector<std::optional<ElementsGeometry::QueryBox>> posedBounds(overlay.SupportGeometry().size());
                std::vector<std::optional<ElementsGeometry::PreparedP1Point>> pointGeometry(overlay.SupportGeometry().size());
                for (int origin=0;origin<tree.Size();++origin)
                    for (index row=requestRoute.ReceiveOffsets()[size_t(origin)];row<requestRoute.ReceiveOffsets()[size_t(origin)+1];++row)
                    {
                        const auto record=fields.BorrowRow(row);
                        const auto leaf=record[1],receiver=record[2];
                        DNDS_check_throw_info(leaf>=0 && leaf<tree.OwnedCount() && receiver>=0 && uint64_t(receiver)<=bodies,
                                              "invalid routed volume query leaf/domain");
                        const auto bytes=payload.BorrowRow(row);
                        DNDS_check_throw_info(bytes.size()<=pointByteLimit,"received exact point exceeds its payload limit");
                        std::string text(bytes.begin(),bytes.end());
                        const auto point=ElementsGeometry::GeometryPoint::FromCanonicalEncoding(text,pointByteLimit);
                        const auto pointBounds=point.Bounds();
                        ++result->counters.servedCandidates;
                        if (origin!=tree.Rank()) result->counters.receivedBytes+=3*sizeof(index)+bytes.size();
                        auto answer=ids.BorrowRow(row);
                        answer[0]=record[0]; answer[1]=0;
                        for (int field=2;field<6;++field) answer[field]=-1;
                        for (int axis=0;axis<4;++axis) locations.View()(row,axis)=0;
                        if (!root.NormalizedPoint(point).InBox(root.NormalizedCellBounds(tree.OwnedNode(leaf)))) continue;
                        std::optional<std::tuple<uint32_t,index,int,index>> best;
                        std::optional<ElementsGeometry::PointApproximation> approximation;
                        for (index incidence:membership.BorrowRow(leaf))
                        {
                            const auto &support=overlay.Support()[size_t(incidence)];
                            const auto &cell=support.material;
                            const bool solid=cell.role==MaterialRole::Solid;
                            if (!solid && (uint64_t(receiver)!=bodies || !selected.View()(incidence,0))) continue;
                            auto &bounds=posedBounds[size_t(support.geometryRow)];
                            if (!bounds) bounds=vertices.Bounds(cell);
                            if (!RootGeometry<dim>::Intersects(pointBounds,*bounds)) { ++result->counters.boxRejects; continue; }
                            ++result->counters.pointTests;
                            const auto materialPoint = poses[cell.body].Inverse(point);
                            auto &prepared = pointGeometry[size_t(support.geometryRow)];
                            if (!prepared)
                            {
                                prepared = ElementsGeometry::PreparedP1Point::Prepare(cell.Geometry(), overlay.GeometrySettings());
                                ++result->counters.preparedPointGeometries;
                            }
                            const auto contained = prepared->ClassifyPoint(materialPoint);
                            result->counters.mappedExclusionBoxes += contained.exclusionBoxes;
                            DNDS_check_throw_info(contained.status==ElementsGeometry::QueryStatus::Inside ||
                                contained.status==ElementsGeometry::QueryStatus::Boundary || contained.status==ElementsGeometry::QueryStatus::Outside,
                                "volume donor point is unresolved or its geometry is unsupported, inverted or degenerate");
                            if (!contained.Contained()) continue;
                            if (solid) { answer[1]=1; best.reset(); break; }
                            const auto local=nativeRows.View()(incidence,0);
                            DNDS_check_throw_info(local>=0,"active FG support lacks a native owned-cell row");
                            const auto candidate=std::make_tuple(cell.body,cell.persistentId,support.sourceRank,local);
                            if (!best || candidate<*best)
                            {
                                best=candidate;
                                approximation=materialPoint.Approximate();
                            }
                        }
                        if (!answer[1] && uint64_t(receiver)<bodies && bgActive.View()(leaf,0))
                        {
                            best=std::make_tuple(uint32_t(bodies),epoch.BackgroundCells().OwnedRouteCellId(leaf),tree.Rank(),leaf);
                            approximation=point.Approximate();
                        }
                        if (best)
                        {
                            const auto [domain,id,rank,local]=*best;
                            answer[2]=domain; answer[3]=rank; answer[4]=local; answer[5]=id;
                            for (int axis=0;axis<3;++axis) locations.View()(row,axis)=approximation->value[axis];
                            locations.View()(row,3)=approximation->errorUpper;
                        }
                    } });
            // Reverse the exact request route: one response per candidate,
            // including explicit no-donor and solid responses. Omitted rows
            // cannot be mistaken for an exhaustive negative search.
            const auto back = requestRoute.Route().Reverse();
            Runtime::Array<index> returnedIds;
            Runtime::Array<real> returnedPoints;
            const Runtime::PayloadPlan idPayload(back, replyIds.Layout(), Runtime::ElementSchema::Arithmetic<index>());
            const Runtime::PayloadPlan pointPayload(back, replyPoints.Layout(), Runtime::ElementSchema::Arithmetic<real>());
            context->LocalStage([&]
                                {
                returnedIds=Runtime::Array<index>(idPayload.DestinationLayout());
                returnedPoints=Runtime::Array<real>(pointPayload.DestinationLayout()); });
            auto idBinding = idPayload.Bind(replyIds, returnedIds);
            auto pointBinding = pointPayload.Bind(replyPoints, returnedPoints);
            idBinding.Begin().Wait();
            pointBinding.Begin().Wait();
            context->LocalStage([&]
                                {
                const auto ids=returnedIds.Read();
                const auto locations=returnedPoints.Read();
                DNDS_check_throw_info(returnedIds.RowCount()==requests.size(),"incomplete volume donor replies");
                for (int peer=0;peer<tree.Size();++peer) if (peer!=tree.Rank())
                {
                    result->counters.sentBytes+=back.SendRows()[size_t(peer)].size()*(6*sizeof(index)+4*sizeof(real));
                    result->counters.receivedBytes+=back.ReceiveRows()[size_t(peer)].size()*(6*sizeof(index)+4*sizeof(real));
                }
                for (size_t row=0;row<requests.size();++row)
                {
                    const auto answer=ids.BorrowRow(row);
                    DNDS_check_throw_info(answer[0]==index(row) && (answer[1]==0 || answer[1]==1),"mismatched volume query reply");
                    const size_t query=size_t(requests[row].query);
                    auto &output=result->locations[query];
                    if (answer[1]) output.solid=true;
                    if (answer[2]<0) continue;
                    DNDS_check_throw_info(uint64_t(answer[2])<=bodies && answer[3]>=0 && answer[3]<tree.Size() && answer[4]>=0 && answer[5]>=0,
                                          "invalid selected volume donor reply");
                    DNDS_check_throw_info((result->queries[query].receiverDomain==bodies) == (uint64_t(answer[2])<bodies),
                                          "volume search attempted a forbidden FG-FG or BG-BG donor");
                    const auto candidate=std::make_tuple(uint32_t(answer[2]),answer[5],int(answer[3]),answer[4]);
                    const auto previous=std::make_tuple(output.donorDomain,output.match.donorCellId,output.match.donorRank,output.match.donorOwnedCell);
                    if (output.donorDomain==UINT32_MAX || candidate<previous)
                    {
                        output.donorDomain=uint32_t(answer[2]);
                        output.match.queryId=result->queries[query].id;
                        output.match.donorCellId=answer[5]; output.match.donorRank=int(answer[3]); output.match.donorOwnedCell=answer[4];
                        output.match.receiverPoint=result->queries[query].point.Approximate().value;
                        for (int axis=0;axis<3;++axis) output.match.donorPoint[axis]=locations.View()(row,axis);
                        output.match.coordinateError=locations.View()(row,3);
                    }
                }
                for (auto &location:result->locations)
                    if (location.solid)
                    {
                        location.donorDomain=UINT32_MAX; location.match={}; ++result->counters.solidQueries;
                    }
                    else
                    {
                        DNDS_check_throw_info(location.donorDomain!=UINT32_MAX,"required fluid volume query has no active FG-BG donor");
                        ++result->counters.fluidQueries;
                    } });
            // A multi-domain consumer may need its own rank translation and one
            // return channel per directed connection.
            for (size_t domain = 0; buildRoutes && domain <= bodies; ++domain)
            {
                std::vector<DonorPointMatch> matches;
                std::optional<EntitySpace> donorCells;
                context->LocalStage([&]
                                    {
                    for (const auto &location:result->locations) if (location.donorDomain==domain) matches.push_back(location.match);
                    if (domain==bodies) donorCells=epoch.BackgroundCells().Cells();
                    else if (epoch.Snapshots()[domain]) donorCells=epoch.Snapshots()[domain]->cellSpace; });
                const auto retained = result->geometry;
                result->routes.push_back(DistributedDonorPointRoute::Prepare(context, std::move(donorCells), std::move(matches), retained, [retained]
                                                                             { retained->active.Validate(); }, [epoch, domain, bodies](index row)
                                                                             { return domain == bodies ? epoch.BackgroundCells().OwnedRouteCellId(row) : epoch.Snapshots()[domain]->cells.at(size_t(row)).persistentId; }, {domain, epoch.Id(), timeId, layoutId}, true));
            }
            return VolumeDonorPlan(std::move(result));
        }
        void Validate() const { _state->geometry->active.Validate(); }
        void ValidateFor(const ActiveAssembly<dim> &active, real lambda, uint64_t timeId, uint64_t layoutId) const
        {
            Validate();
            DNDS_check_throw_info(_state->geometry->active.Publication() == active.Publication() &&
                                      RealBits(_state->geometry->lambda) == RealBits(lambda) && _state->geometry->time == timeId && _state->geometry->layout == layoutId,
                                  "volume donor plan belongs to another active assembly, time or layout");
        }
        const auto &Queries() const { return _state->queries; }
        const auto &Locations() const { return _state->locations; }
        const auto &Routes() const { return _state->routes; }
        const auto &Counters() const { return _state->counters; }
        std::shared_ptr<const void> Publication() const { return _state; }
    };
}
