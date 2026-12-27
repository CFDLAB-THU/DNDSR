#pragma once

#include "MaterialGeometry.hpp"
#include "RootGeometry.hpp"
#include "Geom/Setup/ControlRecord.hpp"
#include "Geom/Elements/Geometry/P1VolumeCoverage.hpp"
#include "DNDS/Core/OMP.hpp"
#include <cstring>
#include <set>
#include <map>

namespace DNDS::Geom::TreeOverset
{
    struct OverlayCounters
    {
        uint64_t ownedPrimitives = 0, requestedIncidences = 0, servedIncidences = 0;
        uint64_t remoteRequestedIncidences = 0, remoteServedIncidences = 0;
        uint64_t geometrySentBytes = 0, geometryReceivedBytes = 0;
        uint64_t uniqueSupportGeometry = 0, remoteGeometrySentRows = 0, remoteGeometryReceivedRows = 0;
        /// Owner/row requests in the Runtime route, separate from payload.
        uint64_t routeRequestRows = 0;
        DyadicTree::TreeQueryCounters treeQueries;
        Setup::ExchangeCounters headers;
    };

    struct OverlayIncidence
    {
        index leaf = -1, sourceRow = -1;
        int sourceRank = -1;
        index geometryRow = -1;
        /// Borrowed from the overlay's immutable unique geometry table. Retain
        /// the overlay publication when copying an incidence descriptor.
        const MaterialCell &material;
    };

    inline uint64_t RealBits(real value)
    {
        static_assert(sizeof(real) == sizeof(uint64_t));
        uint64_t result;
        std::memcpy(&result, &value, sizeof(result));
        return result;
    }

    /// Complete cell-envelope incidence service. Geometry is sent only to BG
    /// leaves touching each body's declared padding. It retains the original
    /// owner-to-support route for all-hit votes and active-only donor filtering.
    /// Each collective includes ranks without any FG or without any BG leaves.
    /// Storage is owned primitives + received incidences + O(P) route metadata.
    template <int dim>
    class SpatialOverlay
    {
        struct State
        {
            DyadicTree::DistributedDyadicTree<dim> tree;
            Cartesian::CartesianRoot<dim> root;
            uint64_t revision;
            std::shared_ptr<const std::vector<MaterialCell>> owned;
            std::vector<real> padding;
            std::vector<ElementsGeometry::RigidPose> poses;
            ElementsGeometry::P1VolumePreparationSettings geometrySettings;
            std::vector<MaterialCell> supportGeometry;
            std::vector<OverlayIncidence> support;
            Runtime::Array<index> leafSupport;
            Runtime::Array<DyadicTree::LeafLocation<dim>> ownedHits;
            std::vector<ElementsGeometry::QueryBox> ownedBounds;
            std::optional<Runtime::RowTransferPlan> route, geometryRoute;
            OverlayCounters counters;
            State(DyadicTree::DistributedDyadicTree<dim> t, Cartesian::CartesianRoot<dim> r, uint64_t v)
                : tree(std::move(t)), root(r), revision(v) {}
        };
        std::shared_ptr<const State> _state;
        explicit SpatialOverlay(std::shared_ptr<const State> state) : _state(std::move(state)) {}

    public:
        static SpatialOverlay Build(const DyadicTree::DistributedDyadicTree<dim> &tree,
                                    const Cartesian::CartesianRoot<dim> &root,
                                    std::vector<MaterialCell> owned, std::vector<real> padding,
                                    uint64_t revision, std::vector<ElementsGeometry::RigidPose> poses = {},
                                    ElementsGeometry::P1VolumePreparationSettings geometrySettings = {})
        {
            const auto context = tree.Context();
            const MPIInfo mpi(context->Communicator());
            Setup::ControlRecord controls;
            std::shared_ptr<State> result;
            std::vector<DyadicTree::LatticeBox<dim>> boxes;
            Runtime::Array<real> geometry;
            context->LocalStage([&]
                                {
                controls.Append(std::array<uint64_t, 4>{uint64_t(dim), tree.Generation(), revision, padding.size()});
                controls.Append(std::array<uint64_t, 7>{RealBits(geometrySettings.maximumRelativeJacobianDeviation),
                                                                     RealBits(geometrySettings.faces.maximumDeviation), geometrySettings.faces.maximumLevel,
                                                                     geometrySettings.faces.maximumTriangles, geometrySettings.maximumBoundaryTriangles,
                                                                     geometrySettings.exclusion.maximumBoxes, geometrySettings.exclusion.maximumDepth});
                result = std::make_shared<State>(tree, root, revision);
                geometrySettings.Validate();result->geometrySettings=geometrySettings;
                result->owned = std::make_shared<const std::vector<MaterialCell>>(std::move(owned));
                result->padding = padding;
                if (poses.empty())
                    poses.resize(padding.size());
                DNDS_check_throw_info(poses.size() == padding.size(), "material pose/body count mismatch");
                if constexpr (dim == 2)
                    for (const auto &pose : poses)
                        DNDS_check_throw_info(pose.PreservesXY(), "2D material pose leaves the XY plane");
                result->poses = std::move(poses);
                const RootGeometry<dim> world(root, tree.Topology().Height());
                for (real radius : padding)
                    DNDS_check_throw_info(std::isfinite(radius) && radius >= 0, "invalid body support padding");
                std::set<std::tuple<uint32_t, MaterialRole, index>> unique;
                const size_t count = result->owned->size();
                boxes.resize(count);
                result->ownedBounds.resize(count);
                for (const auto &cell : *result->owned)
                {
                    cell.Validate(dim);
                    DNDS_check_throw_info(cell.body < padding.size(), "material body has no agreed support contract");
                    DNDS_check_throw_info(unique.emplace(cell.body, cell.role, cell.persistentId).second, "duplicate owned material identity");
                }
                // Exact mapped-cell certification is independent of the
                // routing pass. Vertex enclosures can only be cached within
                // a worker, as adjacent ranges can share material nodes.
                const int parts = int(std::min<size_t>(OMP::DistributedThreads(), 1 + count / 2048));
                OMP::ForSetupRowsWithThreads(0, parts, parts, [&](index part)
                {
                    MaterialBounds posedBounds(result->poses);
                    const size_t chunk = count / parts;
                    const size_t end = part + 1 == parts ? count : (part + 1) * chunk;
                    for (size_t row = part * chunk; row < end; ++row)
                    {
                        const auto &cell = (*result->owned)[row];
                        const auto status = ElementsGeometry::ValidateP1Geometry(cell.Geometry(), geometrySettings);
                        DNDS_check_throw_info(status == ElementsGeometry::QueryStatus::Inside,
                                              "overlay needs a supported nondegenerate, correctly oriented P1 geometry certificate");
                        result->ownedBounds[row] = posedBounds.Bounds(cell);
                        boxes[row] = *world.LatticeEnclosure(world.Expand(result->ownedBounds[row], padding[cell.body]), true);
                    }
                });
                geometry = Runtime::BuildArrayRows<real>(result->owned->size(), [](size_t) { return MaterialPayload::Width; },
                    [&](size_t row, auto out)
                    {
                        const auto values = MaterialPayload::Encode((*result->owned)[row]);
                        std::copy(values.begin(), values.end(), out.begin());
                    }, MaterialPayload::Width);
                result->counters.ownedPrimitives = result->owned->size();
                for (real radius : padding)
                    controls.Append(RealBits(radius));
                for (const auto &pose : result->poses)
                    controls.Append(pose.CanonicalEncoding());
                controls.Append(RealBits(root.side));
                for (int axis = 0; axis < dim; ++axis)
                {
                    controls.Append(RealBits(root.origin[axis]));
                    for (int row = 0; row < dim; ++row)
                        controls.Append(RealBits(root.axes[row][axis]));
                } });
            controls.Agree(context);
            const auto touched = tree.IntersectBoxes(boxes);
            std::vector<std::array<uint64_t, 6>> headers;
            std::vector<std::vector<index>> peers;
            context->LocalStage([&]
                                {
                result->counters.treeQueries = touched.counters;
                result->ownedHits = touched.leaves;
                headers.reserve(touched.leaves.Layout().Elements());
                peers.resize(size_t(mpi.size));
                const auto read = touched.leaves.Read();
                for (size_t row = 0; row < result->owned->size(); ++row)
                {
                    const auto &cell = (*result->owned)[row];
                    const auto hits = read.BorrowRow(row);
                    DNDS_check_throw_info(!hits.empty(), "complete material envelope has no BG support");
                    result->counters.requestedIncidences += hits.size();
                    for (const auto &hit : hits)
                    {
                        peers[size_t(hit.owner)].push_back(index(headers.size()));
                        headers.push_back({uint64_t(hit.local), row, cell.body, uint64_t(cell.role), uint64_t(cell.type), uint64_t(cell.persistentId)});
                        result->counters.remoteRequestedIncidences += hit.owner != mpi.rank;
                    }
                } });
            const auto incoming = Setup::ExchangeRecords(context, headers, peers);
            std::vector<Runtime::RowRequest> requests, geometryRequests;
            std::vector<std::array<index, 4>> supportMetadata;
            context->LocalStage([&]
                                {
                result->counters.headers = incoming.counters;
                result->counters.servedIncidences = incoming.rows.RowCount();
                requests.reserve(size_t(incoming.rows.RowCount()));
                supportMetadata.reserve(size_t(incoming.rows.RowCount()));
                std::map<std::pair<int,index>,index> geometryRows;
                const auto read = incoming.rows.Read();
                for (int rank = 0; rank < mpi.size; ++rank)
                    for (index row = incoming.sourceOffsets[size_t(rank)]; row < incoming.sourceOffsets[size_t(rank) + 1]; ++row)
                    {
                        const auto fields = read.BorrowRow(size_t(row));
                        DNDS_check_throw_info(fields[0] < uint64_t(tree.OwnedCount()) && fields[1] <= uint64_t(INT64_MAX), "invalid overlay incidence row");
                        DNDS_check_throw_info(fields[2] < padding.size() && fields[3] <= 1 && fields[4] < Elem::ElemType_NUM && fields[5] <= uint64_t(INT64_MAX), "invalid overlay material header");
                        // Each source usually emits all hits of a row together.
                        // Keep the directory fallback for interleaved headers.
                        const auto key = std::make_pair(rank, index(fields[1]));
                        const bool repeated = !supportMetadata.empty() && supportMetadata.back()[2] == rank &&
                                              supportMetadata.back()[1] == key.second;
                        const index geometryRow = repeated ? supportMetadata.back()[3] :
                            geometryRows.try_emplace(key, index(result->supportGeometry.size())).first->second;
                        if (geometryRow == index(result->supportGeometry.size()))
                        {
                            MaterialCell material;
                            material.body=uint32_t(fields[2]); material.role=MaterialRole(fields[3]);
                            material.type=Elem::ElemType(fields[4]); material.persistentId=index(fields[5]);
                            result->supportGeometry.push_back(material);
                            geometryRequests.push_back({rank,index(fields[1]),geometryRow});
                        }
                        const auto &material = result->supportGeometry[size_t(geometryRow)];
                        DNDS_check_throw_info(material.body == fields[2] && uint64_t(material.role) == fields[3] &&
                            uint64_t(material.type) == fields[4] && uint64_t(material.persistentId) == fields[5],
                            "one material source row has inconsistent incidence headers");
                        supportMetadata.push_back({index(fields[0]),index(fields[1]),rank,geometryRow});
                        requests.push_back({rank, index(fields[1]), row});
                        result->counters.remoteServedIncidences += rank != mpi.rank;
                    }
                result->counters.routeRequestRows = requests.size()+geometryRequests.size();
                result->counters.uniqueSupportGeometry = geometryRequests.size(); });
            result->route.emplace(context, index(result->owned->size()), index(requests.size()), requests);
            const auto &geometryRoute = result->geometryRoute.emplace(context, index(result->owned->size()), index(geometryRequests.size()), geometryRequests);
            const Runtime::PayloadPlan payload(geometryRoute, geometry.Layout(), Runtime::ElementSchema::Arithmetic<real>());
            Runtime::Array<real> received;
            context->LocalStage([&]
                                { received = Runtime::Array<real>(payload.DestinationLayout()); });
            auto binding = payload.Bind(geometry, received);
            auto operation = binding.Begin();
            operation.Wait();
            context->LocalStage([&]
                                {
                const auto values = received.Read();
                std::vector<std::vector<index>> incidence(size_t(tree.OwnedCount()));
                for (size_t row = 0; row < result->supportGeometry.size(); ++row)
                {
                    auto &material = result->supportGeometry[row];
                    const auto fields = values.BorrowRow(row);
                    MaterialPayload::Decode(fields, material);
                    material.Validate(dim);
                }
                // No geometry-table growth after these references are formed.
                result->support.reserve(supportMetadata.size());
                for (size_t row = 0; row < supportMetadata.size(); ++row)
                {
                    const auto &meta = supportMetadata[row];
                    result->support.push_back({meta[0],meta[1],int(meta[2]),meta[3],result->supportGeometry[size_t(meta[3])]});
                    incidence[size_t(meta[0])].push_back(index(row));
                }
                result->leafSupport = Runtime::BuildArrayRows<index>(incidence.size(),
                    [&](size_t row) { return incidence[row].size(); },
                    [&](size_t row, auto out) { std::copy(incidence[row].begin(), incidence[row].end(), out.begin()); });
                for (int rank=0; rank<mpi.size; ++rank)
                    if (rank != mpi.rank)
                    {
                        result->counters.remoteGeometrySentRows += geometryRoute.SendRows()[size_t(rank)].size();
                        result->counters.remoteGeometryReceivedRows += geometryRoute.ReceiveRows()[size_t(rank)].size();
                    }
                result->counters.geometrySentBytes = result->counters.remoteGeometrySentRows * MaterialPayload::Width * sizeof(real);
                result->counters.geometryReceivedBytes = result->counters.remoteGeometryReceivedRows * MaterialPayload::Width * sizeof(real); });
            return SpatialOverlay(std::move(result));
        }

        const auto &Tree() const { return _state->tree; }
        const auto &Root() const { return _state->root; }
        const auto &Owned() const { return *_state->owned; }
        const auto &Support() const { return _state->support; }
        const auto &SupportGeometry() const { return _state->supportGeometry; }
        const auto &GeometrySettings() const { return _state->geometrySettings; }
        const auto &Padding() const { return _state->padding; }
        const auto &Poses() const { return _state->poses; }
        ElementsGeometry::PosedGeometryView Geometry(const MaterialCell &cell) const
        {
            return {cell.Geometry(), _state->poses.at(cell.body)};
        }
        auto ReadLeafSupport() const { return _state->leafSupport.Read(); }
        auto ReadOwnedHits() const { return _state->ownedHits.Read(); }
        const auto &OwnedBounds() const { return _state->ownedBounds; }
        const Runtime::RowTransferPlan &SourceToSupport() const { return *_state->route; }
        const Runtime::RowTransferPlan &SourceToGeometry() const { return *_state->geometryRoute; }
        const OverlayCounters &Counters() const { return _state->counters; }
        uint64_t Revision() const { return _state->revision; }
        std::shared_ptr<const void> Publication() const { return _state; }
    };
}
