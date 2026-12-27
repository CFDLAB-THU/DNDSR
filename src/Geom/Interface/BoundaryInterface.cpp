#include "Geom/Interface/BoundaryInterface.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/MPI/ControlRanks.hpp"
#include "Geom/Setup/QueryRound.hpp"
#include "DNDS/Core/OMP.hpp"
#include "Geom/Unstructured/UnstructuredMeshState.hpp"

namespace DNDS::Geom
{
    namespace R = Runtime;
    namespace Detail
    {
        struct BoundaryPatchData
        {
            ssp<UnstructuredMesh> mesh;
            R::VersionStamp stamp;
            EntitySpace cells;
            std::vector<BoundaryElementRecord> elements;
            std::optional<SurfacePatch> surface;
            explicit BoundaryPatchData(ssp<UnstructuredMesh> m)
                : mesh(std::move(m)), stamp(mesh->versions.Stamp(R::Change::Topology | R::Change::Geometry | R::Change::Distribution | R::Change::Layout)),
                  cells(mesh->Entities(EntityKind::Cell)) {}
        };
        struct InterfacePointMapData
        {
            BoundaryPatch donor;
            std::vector<InterfacePointMatch> matches;
            explicit InterfacePointMapData(BoundaryPatch patch) : donor(std::move(patch)) {}
        };
        struct DistributedInterfaceMapData
        {
            std::optional<BoundaryPatch> donor;
            std::shared_ptr<R::CommunicationContext> context;
            std::vector<DistributedInterfaceMatch> matches;
            DistributedInterfaceMapData(std::shared_ptr<R::CommunicationContext> coupling, std::optional<BoundaryPatch> patch)
                : donor(std::move(patch)), context(std::move(coupling)) {}
        };
    }
    BoundaryStencilPlan BoundaryStencilPlan::Prepare(UnstructuredMesh &mesh, const GhostSpec &spec, MeshReadRequirements requirements)
    {
        AdjacencyRegistry registry(mesh.getMPI());
        registry.RegisterMesh(mesh, requirements);
        std::optional<CompiledGhostTree> program;
        mesh.Entities(EntityKind::Cell).LocalStage([&]
                                                   { program.emplace(CompiledGhostTree::compile(spec)); });
        auto result = registry.BuildGhosted(registry.Evaluate(*program));
        BoundaryStencilPlan plan;
        plan._publication = std::make_shared<const AdjacencyGhostPublication>(std::move(result));
        return plan;
    }
    MeshAdjacencyRead BoundaryStencilPlan::Read(const AdjacencyDescriptor &descriptor) const
    {
        DNDS_check_throw_info(_publication, "boundary stencil is unprepared");
        const auto found = _publication->relations.find(descriptor);
        DNDS_check_throw_info(found != _publication->relations.end(), "adjacency is absent from boundary stencil publication");
        return found->second.Read();
    }
    BoundaryPatch BoundaryPatch::Create(ssp<UnstructuredMesh> mesh, const std::vector<index> &boundaries, RigidPose pose, BoundingBoxBackend backend)
    {
        DNDS_check_throw_info(mesh, "boundary patch requires a mesh");
        pose.Validate();
        auto meshRead = mesh->AcquireRead(MeshReadRequirements::CellFlux());
        const auto view = meshRead.HostView();
        auto data = std::make_shared<Detail::BoundaryPatchData>(mesh);
        data->elements.resize(boundaries.size());
        std::vector<size_t> lengths(boundaries.size());
        std::vector<SurfaceElementRecord> elements(boundaries.size());
        auto sorted = boundaries;
        std::sort(sorted.begin(), sorted.end());
        DNDS_check_throw_info(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end(), "boundary patch contains duplicate elements");
        for (index i = 0; i < index(boundaries.size()); ++i)
        {
            const index iBnd = boundaries[size_t(i)];
            DNDS_check_throw_info(iBnd >= 0 && iBnd < view.NumBnd(), "patch selection must name owned boundary rows");
            const auto links = view.BoundaryFaces(iBnd);
            DNDS_check_throw_info(links.size() == 1 && links[0] >= 0 && links[0] < view.NumFaceProc(), "boundary patch requires a linked face");
            const index face = links[0];
            DNDS_check_throw_info(FaceIDIsExternalBC(view.GetFaceZone(face)), "periodic interface images require explicit image selection");
            const index cell = view.FaceCells(face)[0];
            DNDS_check_throw_info(cell >= 0 && cell < view.NumCellProc(), "boundary patch lacks adjacent volume cell");
            const auto faces = view.CellFaces(cell);
            const auto slot = std::find(faces.begin(), faces.end(), face) - faces.begin();
            DNDS_check_throw_info(slot < faces.size(), "boundary patch face absent from cell incidence");
            const auto type = view.GetFaceElement(face).type;
            const index id = mesh->OriginalEntityId(EntityKind::Bnd, iBnd);
            data->elements[size_t(i)] = {iBnd, face, cell, slot, id, type};
            elements[size_t(i)] = {id, type};
            lengths[size_t(i)] = 3 * view.FaceNodes(face).size();
        }
        R::Array<real> coordinates(R::RowLayout::Ragged(lengths));
        {
            auto write = coordinates.Write();
            const auto coords = write.View<R::CSRRows>();
            tSmallCoords faceCoordinates;
            for (index i = 0; i < index(boundaries.size()); ++i)
            {
                view.GetCoordsOnFace(data->elements[size_t(i)].face, faceCoordinates);
                std::copy_n(faceCoordinates.data(), 3 * faceCoordinates.cols(), coords[i].data());
            }
        }
        data->surface.emplace(SurfacePatch::Create(std::move(elements), std::move(coordinates), pose, backend));
        return BoundaryPatch(std::move(data));
    }
    BoundaryPatch BoundaryPatch::WithPose(RigidPose pose) const
    {
        Validate();
        auto next = std::make_shared<Detail::BoundaryPatchData>(*_data);
        next->surface.emplace(_data->surface->WithPose(pose));
        return BoundaryPatch(std::move(next));
    }
    BoundaryPatch BoundaryPatch::WithBackend(BoundingBoxBackend backend) const
    {
        Validate();
        auto next = std::make_shared<Detail::BoundaryPatchData>(*_data);
        next->surface.emplace(_data->surface->WithBackend(backend));
        return BoundaryPatch(std::move(next));
    }
    BoundingBoxBackend BoundaryPatch::Backend() const { return _data->surface->Backend(); }
    void BoundaryPatch::Validate() const
    {
        DNDS_check_throw_info(_data && _data->stamp.Valid() && _data->cells.Valid(), "boundary patch geometry/order is stale");
    }
    index BoundaryPatch::Size() const { return index(_data->elements.size()); }
    BoundaryElementRecord BoundaryPatch::Element(index i) const
    {
        Validate();
        DNDS_check_throw_info(i >= 0 && i < Size(), "boundary patch element index out of range");
        return _data->elements[size_t(i)];
    }
    const EntitySpace &BoundaryPatch::Cells() const { return _data->cells; }
    RigidPose BoundaryPatch::Pose() const { return _data->surface->Pose(); }
    SurfacePatch BoundaryPatch::SurfaceGeometry() const
    {
        Validate();
        return *_data->surface;
    }

    InterfacePointMap InterfacePointMap::Match(BoundaryPatch donor, const R::Array<real> &points,
                                               const R::Array<index> &queryIds, InterfaceSearchSettings settings)
    {
        donor.Validate();
        DNDS_check_throw_info(donor._data->mesh->getMPI().size == 1, "distributed interface search requires DistributedInterfacePointMap");
        auto meshRead = donor._data->mesh->AcquireRead(MeshReadRequirements::CellFlux());
        donor.Validate();
        const auto map = SurfacePointMap::Match(donor.SurfaceGeometry(), points, queryIds, settings);
        auto data = std::make_shared<Detail::InterfacePointMapData>(donor);
        data->matches.resize(size_t(map.Size()));
        const auto queryRead = points.Read();
        OMP::ForSetupRows(0, map.Size(), [&](index iQuery)
                          {
            const auto match = map.Get(iQuery);
            const auto record = donor.Element(match.element);
            auto &recorded = data->matches[size_t(iQuery)];
            recorded = {match.queryId, match.element, record.boundary, record.cell, match.elementId, match.reference, match.projectedPoint, match.surfacePoint, match.distance};
            for (int axis = 0; axis < 3; ++axis) recorded.queryPoint[axis] = queryRead.View()(iQuery, axis); });
        return InterfacePointMap(std::move(data));
    }
    void InterfacePointMap::Validate() const
    {
        DNDS_check_throw_info(_data, "unprepared interface map");
        _data->donor.Validate();
    }
    index InterfacePointMap::Size() const { return index(_data->matches.size()); }
    InterfacePointMatch InterfacePointMap::Get(index i) const
    {
        Validate();
        DNDS_check_throw_info(i >= 0 && i < Size(), "interface map index out of range");
        return _data->matches[size_t(i)];
    }
    const BoundaryPatch &InterfacePointMap::Donor() const { return _data->donor; }

    DistributedInterfacePointMap DistributedInterfacePointMap::Match(BoundaryPatch donor, const R::Array<real> &points,
                                                                     const R::Array<index> &queryIds, InterfaceRoutingMode mode, InterfaceSearchSettings settings)
    {
        const auto policy = donor._data->mesh->PreparationCommunication();
        auto context = std::make_shared<R::CommunicationContext>(donor._data->mesh->getMPI().comm,
                                                                 !policy || policy->ChecksCollectivePreflight());
        return Match(std::move(context), std::move(donor), points, queryIds, mode, settings);
    }
    DistributedInterfacePointMap DistributedInterfacePointMap::Match(std::shared_ptr<R::CommunicationContext> coupling,
                                                                     std::optional<BoundaryPatch> donor, const R::Array<real> &points,
                                                                     const R::Array<index> &queryIds, InterfaceRoutingMode mode, InterfaceSearchSettings settings)
    {
        DNDS_check_throw_info(coupling, "distributed interface needs a coupling context");
        R::CommunicationDetail::AgreePolicy(coupling->Communicator(), coupling->ChecksCollectivePreflight());
        std::vector<Input> inputs;
        coupling->LocalStage([&]
                             { inputs.push_back({std::move(donor), points, queryIds, mode, settings}); });
        auto maps = MatchBatch(coupling, std::move(inputs));
        return std::move(maps.front());
    }

    std::vector<DistributedInterfacePointMap> DistributedInterfacePointMap::MatchBatch(
        const std::shared_ptr<R::CommunicationContext> &coupling, std::vector<Input> inputs)
    {
        DNDS_check_throw_info(coupling, "distributed interface needs a coupling context");
        const MPIInfo mpi(coupling->Communicator());
        R::CommunicationDetail::AgreePolicy(mpi.comm, coupling->ChecksCollectivePreflight());
        struct Slot
        {
            std::optional<MeshReadAccess> mesh;
            std::optional<R::Array<real>::ReadLease> queries;
            std::vector<int> owners;
            std::shared_ptr<Detail::DistributedInterfaceMapData> data;
            index next = 0;
        };
        std::vector<Slot> slots;
        std::vector<DistributedSurfacePointMap::Input> surfaces;
        size_t requestBytes = SIZE_MAX, replyBytes = SIZE_MAX;
        coupling->LocalStage([&]
                             {
            slots.resize(inputs.size());
            surfaces.reserve(inputs.size());
            for (size_t i = 0; i < inputs.size(); ++i)
            {
                auto &[donor, points, ids, mode, settings] = inputs[i];
                auto &slot = slots[i];
                DNDS_check_throw_info(mode == InterfaceRoutingMode::CoarseBoxes || mode == InterfaceRoutingMode::AllGatherBoundary,
                                      "unknown interface routing mode");
                if (donor)
                {
                    donor->Validate();
                    const auto group = donor->_data->mesh->getMPI();
                    slot.mesh.emplace(donor->_data->mesh->AcquireRead(MeshReadRequirements::CellFlux()));
                    slot.owners = MPI::ControlRanks(group.comm, group.size, mpi.comm);
                }
                slot.queries.emplace(points.Read());
                surfaces.push_back({donor ? donor->SurfaceGeometry() : SurfacePatch::Create({}, R::Array<real>(R::RowLayout::Dense(0, 6))),
                                    std::move(points), std::move(ids),
                                    mode == InterfaceRoutingMode::CoarseBoxes ? SurfaceRoutingMode::CoarseBoxes : SurfaceRoutingMode::AllGatherSurface,
                                    settings});
                requestBytes = std::min(requestBytes, settings.requestBytes);
                replyBytes = std::min(replyBytes, settings.replyBytes);
            } });
        const auto maps = DistributedSurfacePointMap::MatchBatch(mpi, std::move(surfaces), coupling);
        if (maps.empty())
            return {};

        // Resolve volume metadata only for winning surface elements. Keep the
        // geometry and cell owners distinct and return into original query
        // order. Every slot shares this bounded round, including empty owners.
        std::vector<DistributedInterfacePointMap> results;
        std::vector<size_t> active;
        coupling->LocalStage([&]
                             {
            results.reserve(inputs.size());
            for (size_t i = 0; i < inputs.size(); ++i)
            {
                auto &slot = slots[i];
                slot.data = std::make_shared<Detail::DistributedInterfaceMapData>(coupling, std::move(inputs[i].donor));
                slot.data->matches.resize(size_t(maps[i].Size()));
                if (maps[i].Size())
                    active.push_back(i);
                results.push_back(DistributedInterfacePointMap(slot.data));
            } });
        using Request = std::pair<int, std::array<uint64_t, 3>>;
        Setup::RoundCounters traffic;
        size_t cursor = 0;
        Setup::PullRows<3>(coupling, requestBytes, replyBytes, 6, [&]() -> std::optional<Request>
                           {
            if (active.empty())
                return {};
            if (cursor >= active.size())
                cursor = 0;
            const auto i = active[cursor];
            const auto row = slots[i].next++;
            const auto match = maps[i].Get(row);
            if (slots[i].next == maps[i].Size())
            {
                active[cursor] = active.back();
                active.pop_back();
            }
            else
                ++cursor;
            return Request{match.geometryRank, {i, uint64_t(row), uint64_t(match.element)}}; }, [&](const uint64_t *request, std::vector<uint64_t> &reply)
                           {
            const auto &slot = slots.at(request[0]);
            DNDS_check_throw_info(slot.data->donor, "selected geometry owner has no donor patch");
            const auto &donor = *slot.data->donor;
            const auto record = donor.Element(index(request[2]));
            const auto &cells = donor.Cells();
            const auto global = cells.LocalToGlobal(record.cell);
            reply = {uint64_t(record.boundary), uint64_t(record.cell), uint64_t(record.originalId),
                     uint64_t(slot.owners.at(cells.Owner(global))), uint64_t(cells.OwnerLocalRow(global)),
                     uint64_t(donor.OriginalCellId(record.cell))}; }, [&](int owner, const auto &request, auto reply)
                           {
            const auto &slot = slots.at(request[0]);
            const auto row = index(request[1]);
            const auto match = maps[request[0]].Get(row);
            DNDS_check_throw_info(reply.size() == 6 && owner == match.geometryRank && index(reply[2]) == match.elementId,
                                  "selected surface metadata ID or owner mismatch");
            auto &entry = slot.data->matches[size_t(row)];
            entry = {{match.queryId, match.element, index(reply[0]), index(reply[1]), match.elementId,
                      match.reference, match.projectedPoint, match.surfacePoint, match.distance},
                     owner, int(reply[3]), index(reply[4]), index(reply[5])};
            const auto queries = slot.queries->template View<R::FixedRows<3>>();
            for (int axis = 0; axis < 3; ++axis)
                entry.geometry.queryPoint[axis] = queries(row, axis); }, traffic);
        return results;
    }
    void DistributedInterfacePointMap::Validate() const
    {
        DNDS_check_throw_info(_data, "unprepared distributed interface map");
        if (_data->donor)
            _data->donor->Validate();
    }
    void DistributedInterfacePointMap::ValidateFor(const BoundaryPatch &active) const
    {
        Validate();
        active.Validate();
        DNDS_check_throw_info(_data->donor && active._data == _data->donor->_data, "active interface patch or pose differs from map");
    }
    index DistributedInterfacePointMap::Size() const { return index(_data->matches.size()); }
    const BoundaryPatch &DistributedInterfacePointMap::Donor() const
    {
        DNDS_check_throw_info(_data && _data->donor, "no local donor mesh belongs to this coupling rank");
        return *_data->donor;
    }
    bool DistributedInterfacePointMap::HasLocalDonor() const { return _data && bool(_data->donor); }
    std::shared_ptr<R::CommunicationContext> DistributedInterfacePointMap::Context() const
    {
        DNDS_check_throw_info(_data, "unprepared distributed interface map");
        return _data->context;
    }
    DistributedInterfaceMatch DistributedInterfacePointMap::Get(index iQuery) const
    {
        Validate();
        DNDS_check_throw_info(iQuery >= 0 && iQuery < Size(), "distributed interface query outside map");
        return _data->matches[size_t(iQuery)];
    }
    index BoundaryPatch::OriginalCellId(index localCell) const
    {
        Validate();
        DNDS_check_throw_info(localCell >= 0 && localCell < Cells().NumLocal(), "boundary donor cell is outside its entity space");
        return _data->mesh->CurrentNativeState()->OriginalEntityId(EntityKind::Cell, localCell);
    }
}
