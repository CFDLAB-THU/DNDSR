#pragma once

#include "ActiveAssembly.hpp"
#include "Geom/Setup/QueryRound.hpp"
#include "Geom/Interface/DistributedDonorPointRoute.hpp"
#include "DNDS/Runtime/Communication/FixedBindingBatch.hpp"
#include <set>
#include <tuple>
#include <type_traits>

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
        Setup::RoundCounters traffic;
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

        /// One credited host geometry round. Keep indices, canonical byte
        /// strings and real coordinates in their original typed storage.
        /// Reserve both columns before posting either, including on idle ranks.
        template <class T>
        static void TransferColumns(const Runtime::RowTransferPlan &route, Runtime::Array<index> &ids,
                                    Runtime::Array<T> &points)
        {
            const auto context = route.Context();
            Runtime::Array<index> incomingIds;
            Runtime::Array<T> incomingPoints;
            std::vector<Runtime::TransferBinding> bindings;
            if constexpr (std::is_same_v<T, uint8_t>)
            {
                // Request points have different exact lengths. Infer the CSR
                // shape before launching the two independent payloads.
                const Runtime::PayloadPlan headers(route, ids.Layout(), Runtime::ElementSchema::For<index>());
                const Runtime::PayloadPlan bytes(route, points.Layout(), Runtime::ElementSchema::For<uint8_t>());
                context->LocalStage([&]
                                    {
                    incomingIds = Runtime::Array<index>(headers.DestinationLayout());
                    incomingPoints = Runtime::Array<T>(bytes.DestinationLayout());
                    bindings.reserve(2); });
                bindings.push_back(headers.Bind(ids, incomingIds));
                bindings.push_back(bytes.Bind(points, incomingPoints));
            }
            else
            {
                static_assert(std::is_same_v<T, real>);
                // Reply widths are fixed, so both bindings can be compiled
                // together without a row-length exchange.
                Runtime::FixedBindingBatch::Requests requests;
                context->LocalStage([&]
                                    {
                    incomingIds = Runtime::Array<index>(ids.Layout().WithRowCount(route.DestinationRows()));
                    incomingPoints = Runtime::Array<T>(points.Layout().WithRowCount(route.DestinationRows()));
                    auto &slot = requests.emplace_back();
                    slot.emplace_back(route, ids, incomingIds);
                    slot.emplace_back(route, points, incomingPoints); });
                auto prepared = Runtime::FixedBindingBatch::Prepare(MPIInfo(context->Communicator()), requests);
                bindings = std::move(prepared.front());
            }
            auto posted = Runtime::TransferGroup(context, std::move(bindings)).Begin();
            for (auto &operation : posted)
                operation.Wait();
            ids = std::move(incomingIds);
            points = std::move(incomingPoints);
        }

    public:
        static VolumeDonorPlan Prepare(ActiveAssembly<dim> active, std::vector<VolumeQuery> queries,
                                       real lambda, uint64_t timeId, uint64_t layoutId, size_t pointByteLimit = 65536, bool buildRoutes = true, size_t requestBytes = 8u << 20, size_t replyBytes = 8u << 20)
        {
            const auto &epoch = active.AssemblyEpoch();
            const auto &assembly = epoch.Masks();
            const auto &overlay = assembly.Overlay();
            const auto &tree = overlay.Tree();
            const auto context = tree.Context();
            const auto bodies = epoch.Foreground().size();
            Setup::AgreeControl(context, std::array<uint64_t, 9>{epoch.Id(), RealBits(lambda), timeId, layoutId, bodies, pointByteLimit, buildRoutes, requestBytes, replyBytes});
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
            };
            using Packet = std::pair<int, Request>;
            size_t largest = 0;
            for (const auto &bytes : encoded)
                largest = std::max(largest, bytes.size());
            largest = MPI::AllreduceValue<MPI::Reduction::Max>(uint64_t(largest), context->Communicator());
            constexpr size_t responseBytes = 6 * sizeof(index) + 4 * sizeof(real);
            const size_t capacity = std::min(requestBytes / (3 * sizeof(index) + largest), replyBytes / responseBytes);
            context->LocalStage([&]
                                {
                tree.ValidateFor(leaves);
                DNDS_check_throw_info(capacity,"one exact donor request or response exceeds the byte budget"); });
            const auto candidates = leaves.leaves.Read();
            size_t queryCursor = 0, candidateCursor = 0;
            MaterialBounds vertices(poses);
            std::vector<std::optional<ElementsGeometry::QueryBox>> posedBounds(overlay.SupportGeometry().size());
            std::vector<std::optional<ElementsGeometry::PreparedP1Point>> pointGeometry(overlay.SupportGeometry().size());
            auto &traffic = result->counters.traffic;
            Setup::ForBatches<Packet>(context, capacity, [&]() -> std::optional<Packet>
                                      {
                if(queryCursor==result->queries.size())return {};
                const auto hits=candidates.BorrowRow(queryCursor);
                DNDS_check_throw_info(hits.size()!=0,"required volume query has no candidate BG leaf");
                const auto &leaf=hits[candidateCursor++];
                const auto query=queryCursor;
                if(candidateCursor==hits.size()){++queryCursor;candidateCursor=0;}
                if(leaf.owner!=tree.Rank())result->counters.sentBytes+=3*sizeof(index)+encoded[query].size();
                ++result->counters.leafCandidates;
                return Packet{leaf.owner,{index(query),leaf.local}}; }, [&](const auto &requests, const auto &requestRoute)
                                      {
            Runtime::Array<index> metadata;
            Runtime::Array<uint8_t> points;
            context->LocalStage([&]{
                metadata=Runtime::BuildArrayRows<index>(requests.size(),[](size_t) { return size_t(3); },
                    [&](size_t row,auto out) { out[0]=index(row); out[1]=requests[row].second.leaf;
                        out[2]=result->queries[size_t(requests[row].second.query)].receiverDomain; },3);
                points=Runtime::BuildArrayRows<uint8_t>(requests.size(),
                    [&](size_t row) { return encoded[size_t(requests[row].second.query)].size(); },
                    [&](size_t row,auto out) { const auto &text=encoded[size_t(requests[row].second.query)];
                        std::copy(text.begin(),text.end(),out.begin()); }); });
            TransferColumns(requestRoute.Route(), metadata, points);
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
                traffic.peakServed=std::max<uint64_t>(traffic.peakServed,metadata.RowCount());
                traffic.peakRequests=std::max<uint64_t>(traffic.peakRequests,requests.size());
                traffic.peakReplyBytes=std::max<uint64_t>(traffic.peakReplyBytes,responseBytes*metadata.RowCount());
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
            metadata = {};
            points = {};
            const auto back = requestRoute.Route().Reverse();
            TransferColumns(back, replyIds, replyPoints);
            context->LocalStage([&]
                                {
                const auto ids=replyIds.Read();
                const auto locations=replyPoints.Read();
                DNDS_check_throw_info(replyIds.RowCount()==requests.size() && replyPoints.RowCount()==requests.size(),"incomplete volume donor replies");
                for (int peer=0;peer<tree.Size();++peer) if (peer!=tree.Rank())
                {
                    result->counters.sentBytes+=back.SendRows()[size_t(peer)].size()*(6*sizeof(index)+4*sizeof(real));
                    result->counters.receivedBytes+=back.ReceiveRows()[size_t(peer)].size()*(6*sizeof(index)+4*sizeof(real));
                }
                for (size_t row=0;row<requests.size();++row)
                {
                    const auto answer=ids.BorrowRow(row);
                    DNDS_check_throw_info(answer[0]==index(row) && (answer[1]==0 || answer[1]==1),"mismatched volume query reply");
                    const size_t query=size_t(requests[row].second.query);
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
            }); }, traffic);
            context->LocalStage([&]
                                {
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
            if (buildRoutes)
            {
                std::vector<DistributedDonorPointRoute::Input> inputs;
                context->LocalStage([&]
                                    {
                    inputs.reserve(bodies + 1);
                    const auto retained = result->geometry;
                    for (size_t domain = 0; domain <= bodies; ++domain)
                    {
                        std::optional<EntitySpace> donorCells;
                        if (domain == bodies)
                            donorCells = epoch.BackgroundCells().Cells();
                        else if (epoch.Snapshots()[domain])
                            donorCells = epoch.Snapshots()[domain]->cellSpace;
                        inputs.push_back({std::move(donorCells), {}, retained, [retained]
                            { retained->active.Validate(); }, [epoch, domain, bodies](index row)
                            { return domain == bodies ? epoch.BackgroundCells().OwnedRouteCellId(row)
                                                      : epoch.Snapshots()[domain]->cells.at(size_t(row)).persistentId; },
                            {domain, epoch.Id(), timeId, layoutId}, false});
                    }
                    for (const auto &location : result->locations)
                        if (!location.solid)
                            inputs.at(location.donorDomain).matches.push_back(location.match); });
                result->routes = DistributedDonorPointRoute::PrepareBatch(context, std::move(inputs));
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
