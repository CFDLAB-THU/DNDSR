#include "DNDS/MPI/GroupDescriptions.hpp"
#include "Geom/Setup/PreparationBatch.hpp"
#include "Geom/Transition/MeshTransition.hpp"
#include "Geom/Transition/CompanionRows.hpp"
#include "Geom/Transition/NativeMeshTransition.hpp"
#include "Geom/Transition/NativeMeshAssembler.hpp"
#include "Geom/Connectivity/NativeMeshTopology.hpp"
#include <array>
#include <type_traits>

namespace DNDS::Geom
{
    namespace
    {
        template <class Pair, class RowSize, class Value>
        void CloneRows(Pair &destination, index n, const MPIInfo &mpi,
                       const char *name, RowSize &&width, Value &&value)
        {
            destination.InitPair(name, mpi);
            destination.father->Resize(n);
            destination.son->Resize(0);
            for (index i = 0; i < n; ++i)
            {
                if constexpr (Pair::IsCSR())
                    destination.ResizeRow(i, rowsize(width(i)));
                for (rowsize j = 0; j < rowsize(width(i)); ++j)
                    destination(i, j) = value(i, j);
            }
            if constexpr (Pair::IsCSR())
            {
                destination.father->Compress();
                destination.son->Compress();
            }
            destination.TransAttach();
        }

        // Legacy primary-file encoding is an I/O compatibility boundary. Stage
        // one payload at a time; never reconstruct a complete legacy mesh just
        // to serialize the native publication. Ghost rows come from owners,
        // whose incidence rows are complete even at the closure boundary.
        void WritePrimaryPayloads(UnstructuredMesh &source, const UnstructuredMeshView &view,
                                  const Serializer::SerializerBaseSSP &serializer, const std::string &name)
        {
            const auto cwd = serializer->GetCurrentPath();
            struct RestorePath
            {
                Serializer::SerializerBaseSSP serializer;
                std::string path;
                ~RestorePath() { serializer->GoToPath(path); }
            } restore{serializer, cwd};
            serializer->CreatePath(name);
            serializer->GoToPath(name);
            serializer->WriteString("mesh", "UnstructuredMesh");
            serializer->WriteIndex("dim", view.Dimension());
            if (serializer->IsPerRank())
                serializer->WriteIndex("MPIRank", source.mpi.rank);
            serializer->WriteIndex("MPISize", source.mpi.size);
            serializer->WriteInt("isPeriodic", view.IsPeriodic());

            auto write = [&](auto pair, EntityKind kind, const char *field, auto width, auto value)
            {
                const auto space = source.Entities(kind);
                FieldTransferDetail::LocalStage(source.mpi, [&]
                                                {
                    CloneRows(pair, space.NumOwned(), source.mpi, field, width, value);
                    LegacyFieldBridge::BorrowIndexing(pair.trans, space); });
                pair.trans.createMPITypes();
                pair.trans.pullOnce();
                pair.WriteSerialize(serializer, field);
            };
            const auto one = [](index)
            { return rowsize(1); };
            const auto nodes = source.Entities(EntityKind::Node);
            write(tCoordPair{}, EntityKind::Node, "coords", [](index)
                  { return rowsize(3); }, [&](index row, rowsize slot)
                  { return view.Coord(row)[slot]; });
            write(tAdjPair{}, EntityKind::Cell, "cell2node", [&](index row)
                  { return view.CellNodes(row).size(); }, [&](index row, rowsize slot)
                  { return nodes.LocalToGlobal(view.CellNodes(row)[slot]); });
            write(tElemInfoArrayPair{}, EntityKind::Cell, "cellElemInfo", one,
                  [&](index row, rowsize)
                  { return view.GetCellInfo(row); });
            write(tAdjPair{}, EntityKind::Bnd, "bnd2node", [&](index row)
                  { return view.BoundaryNodes(row).size(); }, [&](index row, rowsize slot)
                  { return nodes.LocalToGlobal(view.BoundaryNodes(row)[slot]); });
            write(tElemInfoArrayPair{}, EntityKind::Bnd, "bndElemInfo", one,
                  [&](index row, rowsize)
                  { return view.GetBndInfo(row); });
            if (view.IsPeriodic())
            {
                write(tPbiPair{}, EntityKind::Cell, "cell2nodePbi", [&](index row)
                      { return view.CellNodes(row).size(); }, [&](index row, rowsize slot)
                      { return view.CellNodePeriodicBits(row)[slot]; });
                write(tPbiPair{}, EntityKind::Bnd, "bnd2nodePbi", [&](index row)
                      { return view.BoundaryNodes(row).size(); }, [&](index row, rowsize slot)
                      { return view.BoundaryNodePeriodicBits(row)[slot]; });
                auto periodic = view.Periodic();
                periodic.WriteSerializer(serializer, "periodicInfo");
            }
            for (const auto &entry : std::array<std::pair<EntityKind, const char *>, 3>{
                     {{EntityKind::Bnd, "bnd2bndOrig"}, {EntityKind::Cell, "cell2cellOrig"}, {EntityKind::Node, "node2nodeOrig"}}})
            {
                const auto kind = entry.first;
                const auto *field = entry.second;
                write(tAdj1Pair{}, kind, field, one,
                      [&](index row, rowsize)
                      { return source.OriginalEntityId(kind, row); });
            }
        }

        void CheckInventory(const UnstructuredMesh &mesh, const UnstructuredMeshView &view, const ReorderInput &input,
                            const std::vector<CompanionEntry> &fields)
        {
            DNDS_check_throw_info(view.Dimension() >= 1 && view.Dimension() <= 3, "transition requires dimension one, two or three");
            const bool faces = view.HasRelation(MeshRelation::FaceNodes);
            const bool edges = view.HasRelation(MeshRelation::EdgeNodes);
            DNDS_check_throw_info(!view.HasRelation(MeshRelation::CellFaceCells) || faces,
                                  "transition face-neighbor storage requires prepared facial storage");
            DNDS_check_throw_info(!view.HasRelation(MeshRelation::EdgeNodes) || (faces && view.Dimension() == 3),
                                  "transition edge reconstruction requires prepared 3D faces");
            for (auto kind : input.destroyKinds)
                DNDS_check_throw_info(kind == EntityKind::Face || kind == EntityKind::Edge, "transition may only destroy/reconstruct faces or edges");
            auto supportedKind = [](EntityKind kind)
            { return kind == EntityKind::Cell || kind == EntityKind::Node || kind == EntityKind::Bnd || kind == EntityKind::Face || kind == EntityKind::Edge; };
            std::unordered_set<EntityKind> explicitKinds;
            for (const auto &map : input.explicitMaps)
            {
                DNDS_check_throw_info(supportedKind(map.kind) && !input.destroyKinds.count(map.kind) &&
                                          explicitKinds.insert(map.kind).second,
                                      "unsupported or duplicate transition entity map");
                index owned = map.kind == EntityKind::Cell ? view.NumCell() : map.kind == EntityKind::Node ? view.NumNode()
                                                                          : map.kind == EntityKind::Bnd    ? view.NumBnd()
                                                                          : map.kind == EntityKind::Face   ? (faces ? view.NumFace() : -1)
                                                                                                           : (edges ? view.NumEdge() : -1);
                DNDS_check_throw_info(owned >= 0 && map.targetRanks.size() == size_t(owned), "transition entity map shape mismatch");
                for (auto rank : map.targetRanks)
                    DNDS_check_throw_info(rank >= 0 && rank < mesh.mpi.size, "transition destination rank out of range");
            }
            auto mappedKinds = explicitKinds;
            for (const auto &follow : input.follows)
            {
                DNDS_check_throw_info(supportedKind(follow.follower) && supportedKind(follow.leader) &&
                                          !input.destroyKinds.count(follow.follower) && !input.destroyKinds.count(follow.leader) &&
                                          mappedKinds.count(follow.leader) && follow.follower2leader.from == follow.follower &&
                                          follow.follower2leader.to == follow.leader,
                                      "invalid or unresolvable transition follow placement");
                mappedKinds.insert(follow.follower);
            }
            for (const auto &field : fields)
            {
                DNDS_check_throw_info(field.prepare && field.preflight && field.attachment && field.fn &&
                                          supportedKind(field.kind) && !input.destroyKinds.count(field.kind) &&
                                          (field.kind != EntityKind::Face || faces) && (field.kind != EntityKind::Edge || edges),
                                      "transition requires staged fields on retained entity spaces");
                const auto attached = field.attachment();
                const index owned = field.kind == EntityKind::Cell ? view.NumCell() : field.kind == EntityKind::Node ? view.NumNode()
                                                                                  : field.kind == EntityKind::Bnd    ? view.NumBnd()
                                                                                  : field.kind == EntityKind::Face   ? view.NumFace()
                                                                                                                     : view.NumEdge();
                DNDS_check_throw_info(attached.allocation && attached.rows == size_t(owned) &&
                                          attached.owned == size_t(owned) && attached.ghosts == 0,
                                      "transition requires owned-only source field rows, including unchanged entity families; rebuild field ghosts after publication");
                if (field.requiresEntityBinding)
                {
                    DNDS_check_throw_info(field.validateSourceSpace && field.prepareUnchanged,
                                          "entity-bound field lacks source validation or unchanged staging");
                    field.validateSourceSpace(mesh.Entities(field.kind));
                }
            }
        }

        bool SameAttachment(const CompanionAttachment &a, const CompanionAttachment &b)
        {
            return a.schema == b.schema && a.association == b.association && a.hasDistribution == b.hasDistribution &&
                   a.domain == b.domain && a.epoch == b.epoch && a.destination == b.destination &&
                   a.allocation == b.allocation && a.valuesVersion == b.valuesVersion && a.shapeVersion == b.shapeVersion &&
                   a.rows == b.rows && a.owned == b.owned && a.ghosts == b.ghosts;
        }
    }

    MeshTransitionHandle::MeshTransitionHandle(std::shared_ptr<UnstructuredMesh> mesh) : _slot(std::make_shared<Slot>(std::move(mesh)))
    {
        DNDS_check_throw_info(_slot->mesh, "transition handle requires a mesh");
    }

    std::shared_ptr<UnstructuredMesh> MeshTransitionHandle::Get() const
    {
        DNDS_check_throw_info(_slot, "transition handle was moved");
        std::lock_guard<std::mutex> lock(_slot->mutex);
        return _slot->mesh;
    }

    PreparedMeshTransition PreparedMeshTransition::Prepare(
        MeshTransitionHandle &handle, const ReorderInput &input, const std::vector<CompanionEntry> &fields,
        const std::function<void(const char *)> &checkpoint, int ghostLayers, TransitionCachePolicy caches)
    {
        auto source = handle.Get();
        auto results = PrepareBatch(source->getMPI(), {Request{handle, input, fields, ghostLayers, caches}}, checkpoint);
        return std::move(*results._slots.front());
    }

    PreparedMeshTransition::Batch PreparedMeshTransition::PrepareBatch(
        const MPIInfo &control, const std::vector<std::optional<Request>> &requests,
        const std::function<void(const char *)> &checkpoint)
    {
        return PrepareBatchImpl(control, nullptr, requests, checkpoint);
    }

    PreparedMeshTransition::Batch PreparedMeshTransition::PrepareBatch(
        const std::shared_ptr<Runtime::CommunicationContext> &control, const std::vector<std::optional<Request>> &requests,
        const std::function<void(const char *)> &checkpoint)
    {
        DNDS_check_throw_info(control, "mesh transition requires a communication context");
        return PrepareBatchImpl(MPIInfo(control->Communicator()), control, requests, checkpoint);
    }

    PreparedMeshTransition::Batch PreparedMeshTransition::PrepareBatchImpl(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<std::optional<Request>> &requests, const std::function<void(const char *)> &checkpoint)
    {
        const auto n = requests.size();
        // Every control rank must enter the topology round if any membership
        // requested it. Piggyback this decision on the slot-count agreement.
        std::array<index, 2> extent{index(n), 0};
        for (const auto &slot : requests)
            if (slot && !slot->input.destroyKinds.empty())
                extent[1] = 1;
        MPI::AllreduceInPlace<MPI::Reduction::Max>(extent, control.comm);
        Batch batch;
        auto &results = batch._slots;
        std::vector<MPI::GroupDescription> descriptions;
        std::vector<ReorderPlan> plans;
        std::vector<size_t> local;
        std::vector<std::optional<NativeOwnedMeshData>> captures;
        std::vector<std::optional<NativeMeshTransition::CapturedInput>> moves;
        std::vector<std::optional<NativeMeshTransition::Recreation>> recreation;
        MPI::LocalStage(control, [&]
                        {
            DNDS_check_throw_info(index(n)==extent[0],"transition slot count differs");
            if (extent[1]) recreation.resize(n);
            results.resize(n);
            plans.resize(n);
            captures.resize(n);
            moves.resize(n);
            descriptions.resize(n);
            std::unordered_set<const void *> targets,attachments;
            for(size_t k=0;k<n;++k)
            {
                if(!requests[k]) continue;
                local.push_back(k);
                const auto &[handle,input,fields,ghostLayers,caches]=*requests[k];
                auto destination=handle._slot;
                DNDS_check_throw_info(destination && targets.insert(destination.get()).second,"invalid or repeated transition handle");
                std::lock_guard<std::mutex> lock(destination->mutex);
                auto &result=results[k].emplace(PreparedMeshTransition(handle));
                result._source=destination->mesh;
                result._recreated=input.destroyKinds;
                auto &source=*result._source;
            DNDS_check_throw_info(ghostLayers >= 1, "transition requires at least one explicit ghost layer");
            DNDS_check_throw_info(caches == TransitionCachePolicy::Invalidate || caches == TransitionCachePolicy::RebuildOutput,
                                  "unknown transition cache policy");
            DNDS_check_throw_info(source.HasNativeState(), "detached transition requires native mesh authority");
            const auto requirements = source.CurrentNativeRequirements();
            result._sourceRead = std::make_unique<MeshReadAccess>(source.AcquireRead(requirements));
            auto view = result._sourceRead->HostView();
            CheckInventory(source, view, input, fields);
            for (auto kind : {EntityKind::Cell, EntityKind::Node, EntityKind::Bnd})
            {
                auto rows = kind == EntityKind::Cell ? view.NumCell() : kind == EntityKind::Node ? view.NumNode() : view.NumBnd();
                for (index row = 0; row < rows; ++row)
                    (void)source.OriginalEntityId(kind, row);
            }
            result._sourceStamp = source.versions.Stamp();
            for (auto kind : {EntityKind::Cell, EntityKind::Node, EntityKind::Bnd})
                result._sourceSpaces.push_back(source.Entities(kind));
            if (view.HasRelation(MeshRelation::FaceNodes))
                result._sourceSpaces.push_back(source.Entities(EntityKind::Face));
            if (view.HasRelation(MeshRelation::EdgeNodes))
            {
                result._sourceSpaces.push_back(source.Entities(EntityKind::Edge));
            }
                result._fields.fields.reserve(fields.size());
                result._bindings.reserve(fields.size());
                result._bindingPrepared.assign(fields.size(), false);
                result._attachments = fields;
                for (const auto &field : fields)
                    result._attachmentStamps.push_back(field.attachment());

                for(const auto &attachment:result._attachmentStamps)
                    DNDS_check_throw_info(attachments.insert(attachment.destination).second,"duplicate destination across mesh transitions");
        const bool hasFaces = view.HasRelation(MeshRelation::FaceNodes), hasEdges = view.HasRelation(MeshRelation::EdgeNodes);
        const bool hasAux = view.HasRelation(MeshRelation::CellFaceCells), hasWall = view.HasNodeWallDist();

        // Every following optional collective must have one schedule on all ranks.
        int inventory = int(hasFaces) | (int(hasAux) << 1) | (int(hasEdges) << 2) | (int(hasWall) << 3) |
                        (int(caches) << 4) | (int(view.IsPeriodic()) << 5) |
                        (int(input.destroyKinds.count(EntityKind::Face)) << 6) | (view.Dimension() << 7) |
                        (int(input.destroyKinds.count(EntityKind::Edge)) << 9);

                auto &description=descriptions[k];
                description.members=source.mpi.size;
                description.leader=source.mpi.rank==0;
                const auto communication=source.PreparationCommunication();
                auto &schedule=description.bytes;
                schedule=std::to_string(inventory)+"/"+std::to_string(ghostLayers)+"/"+
                         std::to_string(!communication || communication->ChecksCollectivePreflight())+"/";
                for(const auto &map:input.explicitMaps)
                    schedule+="m"+std::to_string(int(map.kind))+";";
                for(const auto &follow:input.follows)
                    schedule+="f"+std::to_string(int(follow.follower))+":"+std::to_string(int(follow.leader))+":"+follow.follower2leader.Signature()+";";
                auto state = source.RequireNative();
                if (input.sourceOrder)
                    input.sourceOrder->Validate([&](EntityKind kind) { return state->Entities(kind); });
                std::string captured;
                auto &capture = captures[k].emplace(NativeMeshAssembler::CaptureLocal(*state, source.mpi, captured));
                schedule += "c" + std::to_string(captured.size()) + ":" + captured;
                const auto &placement = input.destroyKinds.empty() ? input : recreation[k].emplace(capture, input).retained;
                moves[k].emplace(NativeMeshTransition::CapturedInput{capture, source.mpi, placement});
                if (checkpoint) checkpoint("cloned");
            } });
        MPI::AgreeGroupDescriptions(control, descriptions);
        auto moved = NativeMeshTransition::MoveCaptured(control, context, moves);
        moves.clear();
        captures.clear();

        // Rebuild only missing families, from their new owned parents. Keep
        // the original slot numbers, including on ranks with no such mesh.
        std::vector<std::optional<NativeOwnedMeshData>> rebuilt;
        if (extent[1])
        {
            std::vector<std::optional<NativeMeshTopology::Input>> topology;
            MPI::LocalStage(control, [&]
                            {
                topology.resize(n);
                for (auto k : local)
                    if (recreation[k])
                    {
                        const auto &kinds = requests[k]->input.destroyKinds;
                        topology[k].emplace(NativeMeshTopology::Input{
                            results[k]->_source->mpi, std::move(moved[k]->owned),
                            bool(kinds.count(EntityKind::Face)), bool(kinds.count(EntityKind::Edge)),
                            std::move(recreation[k]->starts)});
                    } });
            recreation.clear();
            rebuilt = NativeMeshTopology::BuildBatch(control, context, std::move(topology));
        }
        std::vector<std::optional<NativeMeshAssembler::Input>> assembly;
        MPI::LocalStage(control, [&]
                        {
            assembly.resize(n);
            for (auto k : local)
            {
                auto &owned = !rebuilt.empty() && rebuilt[k] ? *rebuilt[k] : moved[k]->owned;
                assembly[k].emplace(NativeMeshAssembler::Input{results[k]->_source->mpi, std::move(owned),
                                                              requests[k]->ghostLayers, {}});
            } });
        auto closed = NativeMeshAssembler::BuildBatch(control, context, std::move(assembly));
        // The shared assembly is complete. Finish every independent
        // local candidate and validation hook, even after a checked
        // rejection. Agree once on control before any companion work.
        Setup::PrepareGroups(control, local, [&](size_t k)
                             {
                auto &result = *results[k];
                auto &source = *result._source;
                const auto &input = requests[k]->input;
                result._next = UnstructuredMesh::FromNative(source.mpi, std::move(closed[k]));
                result._next->mRank = source.mRank;
                result._next->hdf5OutSetting = source.hdf5OutSetting;
                if (checkpoint)
                    checkpoint("reordered");
                auto &plan = plans[k];
                plan.transfers = std::move(moved[k]->transfers);
                result._incoming = std::move(moved[k]->incoming);
                // Only selected families are active field operations. Local cell
                // permutations also return identity maps. Unchanged owned fields
                // keep their existing storage and epochs.
                for (const auto &map : input.explicitMaps)
                    plan.reorderedKinds.insert(map.kind);
                for (const auto &follow : input.follows)
                    plan.reorderedKinds.insert(follow.follower);
                if (input.follows.empty() && plan.reorderedKinds.count(EntityKind::Cell))
                    for (auto kind : {EntityKind::Node, EntityKind::Bnd})
                        plan.reorderedKinds.insert(kind);
                for (const auto &[kind, permutation] : input.localPermutations)
                    plan.reorderedKinds.insert(kind); }, "mesh rebuild failed on another rank");

        // Capture the registered local adapters after mesh ownership is
        // fixed. All active scalar columns share one prepared transfer round.
        using namespace FieldTransferDetail;
        std::vector<std::vector<size_t>> active;
        std::vector<std::vector<std::unique_ptr<PreparedCompanion>>> staged;
        std::vector<std::optional<CompanionInput>> columns;
        std::array<int, 3> schedule{}; // native host payload, standalone provider, output cache
        MPI::LocalStage(control, [&]
                        {
            active.resize(n);
            staged.resize(n);
            columns.resize(n);
            for(auto k:local)
            {
                const auto &fields=requests[k]->fields;
                auto &description=descriptions[k].bytes;
                description=plans[k].CompanionDescription(fields,true);
                bool joint = true;
                for(size_t i=0;i<fields.size();++i)
                    if(plans[k].reorderedKinds.count(fields[i].kind))
                    {
                        active[k].push_back(i);
                        joint = joint && fields[i].prepare.target<HostPreparation>();
                    }
                schedule[2]|=requests[k]->caches==TransitionCachePolicy::RebuildOutput;
                if (active[k].empty()) continue;
                description+=joint ? "/joint" : "/standalone";
                staged[k].resize(fields.size());
                if (joint)
                {
                    schedule[0]=1;
                    columns[k].emplace(CompanionInput{results[k]->_source->mpi, plans[k],
                        results[k]->_incoming, fields, active[k], staged[k]});
                }
                else
                {
                    DNDS_check_throw_info(n==1, "multi-mesh fields require native host scalar adapters");
                    schedule[1]=1;
                }
            } });
        MPI::AgreeGroupDescriptions(control, descriptions);
        MPI::AllreduceInPlace<MPI::Reduction::Max>(schedule, control.comm);
        if (schedule[0])
            PrepareHostRows(control, context, columns);
        // Single-mesh compatibility for device fields and application-defined
        // callbacks with their own transfer protocol.
        if (schedule[1])
            Setup::PrepareGroups(control, local, [&](size_t k)
                                 {
                for (auto i : active[k])
                {
                    const auto &field=requests[k]->fields[i];
                    staged[k][i]=field.prepare(plans[k].transfers.at(field.kind),results[k]->_source->mpi);
                    DNDS_check_throw_info(staged[k][i],"standalone field preparation returned no value");
                } }, "standalone field preparation failed");
        MPI::LocalStage(control, [&]
                        {
            for(auto k:local)
            {
                auto &result=*results[k];
                const auto &fields=requests[k]->fields;
                for(auto i:active[k])
                {
                    auto &field=staged[k][i];
                    DNDS_check_throw_info(field,"native field preparation returned no value");
                    if(fields[i].requiresEntityBinding)
                    {
                        result._bindings.emplace_back(fields[i].kind,field.get());
                        result._bindingPrepared[i]=true;
                    }
                    result._fields.fields.push_back(std::move(field));
                }
                for (size_t i = 0; i < fields.size(); ++i)
                    if (fields[i].requiresEntityBinding && !result._bindingPrepared[i])
                    {
                        auto staged = fields[i].prepareUnchanged();
                        DNDS_check_throw_info(staged, "unchanged native field preparation returned no value");
                        result._bindings.emplace_back(fields[i].kind, staged.get());
                        result._fields.fields.push_back(std::move(staged));
                    }
                for (const auto &[kind, staged] : result._bindings)
                    staged->BindEntitySpace(result._next->Entities(kind));

                if(checkpoint) checkpoint("rebuilt");
                result._parentTransfers=std::move(plans[k].transfers);
            } });
        if (schedule[2])
        {
            // Each detached mesh retains its state until publication. Keep
            // invalidated slots empty, including on control-only ranks.
            std::vector<std::optional<NativeMeshOutput::Input>> layouts;
            MPI::LocalStage(control, [&]
                            {
                layouts.resize(n);
                for (auto k : local)
                    if (requests[k]->caches == TransitionCachePolicy::RebuildOutput)
                    {
                        const auto &result = *results[k];
                        layouts[k].emplace(NativeMeshOutput::Input{*result._next->CurrentNativeState(), result._source->mpi});
                    } });
            auto outputs = NativeMeshOutput::BuildBatch(control, context, layouts);
            MPI::LocalStage(control, [&]
                            {
                for (auto k : local)
                    if (layouts[k])
                        results[k]->_output = std::make_shared<NativeMeshOutput>(std::move(outputs[k].value())); }, "mesh output preparation failed");
        }
        return batch;
    }

    const std::shared_ptr<UnstructuredMesh> &PreparedMeshTransition::SourceMesh() const
    {
        DNDS_check_throw_info(!_published && _source && _sourceStamp.Valid(), "mesh transition is no longer available for derived setup");
        return _source;
    }
    const std::shared_ptr<UnstructuredMesh> &PreparedMeshTransition::DestinationMesh() const
    {
        (void)SourceMesh();
        return _next;
    }
    const std::unordered_map<EntityKind, PermutationTransfer> &PreparedMeshTransition::ParentTransfers() const
    {
        (void)SourceMesh();
        return _parentTransfers;
    }

    Runtime::RowTransferPlan::KnownRows PreparedMeshTransition::DescribeParentRows(EntityKind kind) const
    {
        const auto &source = SourceMesh();
        const auto &mpi = source->getMPI();
        DNDS_check_throw_info(!Recreated(kind), "recreated mesh family has no parent-row correspondence");
        const auto old = source->Entities(kind), next = _next->Entities(kind);
        DNDS_check_throw_info(old.NumGlobal() == next.NumGlobal(), "parent family count changed during migration");
        Runtime::RowTransferPlan::KnownRows rows;
        rows.sourceRows = old.NumOwned();
        rows.destinationRows = next.NumOwned();
        rows.dependencies = {_sourceStamp, next.Stamp()};
        rows.send.resize(size_t(mpi.size));
        rows.receive.resize(size_t(mpi.size));
        const auto found = _parentTransfers.find(kind);
        if (found == _parentTransfers.end() || found->second.isLocalOnly)
        {
            DNDS_check_throw_info(rows.sourceRows == rows.destinationRows, "local parent family extent changed");
            auto &send = rows.send[mpi.rank];
            send.resize(size_t(rows.sourceRows));
            std::iota(send.begin(), send.end(), index(0));
            if (found == _parentTransfers.end())
                rows.receive[mpi.rank] = send;
            else
            {
                const auto &order = found->second.localOld2New;
                DNDS::ValidatePermutation(order, rows.sourceRows, "invalid local parent permutation");
                rows.receive[mpi.rank] = order;
            }
            return rows;
        }

        // The mesh payloads landed in sender-rank buckets, preserving each
        // sender's pushIndex order. Reuse those exact offsets, including
        // empty peers, without another count discovery or remote row lookup.
        const auto &map = found->second;
        const auto &offsets = _incoming.at(kind);
        const auto prefix = [&](const std::vector<index> &values, index extent)
        {
            return values.size() == size_t(mpi.size) + 1 && values.front() == 0 && values.back() == extent &&
                   std::is_sorted(values.begin(), values.end());
        };
        DNDS_check_throw_info(map.size() == rows.sourceRows && prefix(map.pushStart, rows.sourceRows) &&
                                  prefix(offsets, rows.destinationRows) && prefix(map.newGlobalOffsets, next.NumGlobal()) &&
                                  map.newGlobalOffsets[mpi.rank + 1] - map.newGlobalOffsets[mpi.rank] == rows.destinationRows,
                              "parent placement offsets differ from mesh extents");
        DNDS::ValidatePermutation(map.pushIndex, rows.sourceRows, "invalid parent push permutation");
        for (int peer = 0; peer < mpi.size; ++peer)
        {
            auto &send = rows.send[peer], &receive = rows.receive[peer];
            send.assign(map.pushIndex.begin() + map.pushStart[peer], map.pushIndex.begin() + map.pushStart[peer + 1]);
            for (auto row : send)
                DNDS_check_throw_info(map.targetRanks[row] == peer, "parent row assigned to the wrong peer");
            receive.resize(size_t(offsets[peer + 1] - offsets[peer]));
            std::iota(receive.begin(), receive.end(), offsets[peer]);
        }
        return rows;
    }

    void PreparedMeshTransition::Batch::PrepareParentRows(
        const MPIInfo &control, const std::vector<std::shared_ptr<Runtime::CommunicationContext>> &domains)
    {
        (void)PrepareParentRows(control, domains, {});
    }

    std::vector<std::vector<Runtime::RowTransferPlan>> PreparedMeshTransition::Batch::PrepareParentRows(
        const MPIInfo &control, const std::vector<std::shared_ptr<Runtime::CommunicationContext>> &domains,
        std::vector<Runtime::RowTransferPlan::KnownGroup> groups)
    {
        using Plan = Runtime::RowTransferPlan;
        MPI::LocalStage(control, [&]
                        {
            DNDS_check_throw_info(domains.size() == _slots.size() && (groups.empty() || groups.size() == _slots.size()),
                                  "parent route slot count differs");
            if (groups.empty()) groups.resize(_slots.size());
            for (size_t k = 0; k < _slots.size(); ++k)
            {
                const auto &mesh = _slots[k];
                DNDS_check_throw_info(bool(mesh) == bool(domains[k]), "parent route membership differs");
                if (!mesh)
                    continue;
                int order = MPI_UNEQUAL;
                DNDS_check_throw_info(!mesh->_cellRows && !mesh->_boundaryRows &&
                                          MPI_Comm_compare(domains[k]->Communicator(), mesh->SourceMesh()->getMPI().comm, &order) == MPI_SUCCESS &&
                                          (order == MPI_IDENT || order == MPI_CONGRUENT),
                                      "parent routes already prepared or communicator order differs");
                auto &group = groups[k];
                DNDS_check_throw_info(!group.context && group.rows.empty(), "two sets of parent routes occupy the same mesh slot");
                group.context = domains[k];
                for (auto kind : {EntityKind::Cell, EntityKind::Bnd})
                    group.rows.push_back(mesh->DescribeParentRows(kind));
            } });
        auto routes = Plan::KnownGroups(control, std::move(groups));
        for (size_t k = 0; k < _slots.size(); ++k)
            if (auto &mesh = _slots[k])
            {
                mesh->_cellRows.emplace(std::move(routes[k][0]));
                mesh->_boundaryRows.emplace(std::move(routes[k][1]));
                routes[k].clear();
            }
        return routes;
    }

    const Runtime::RowTransferPlan &PreparedMeshTransition::Batch::CellRows(size_t slot) const
    {
        const auto &mesh = At(slot);
        (void)mesh.SourceMesh();
        DNDS_check_throw_info(mesh._cellRows && mesh._cellRows->Valid(), "cell parent route unavailable");
        return *mesh._cellRows;
    }

    Runtime::RowTransferPlan PreparedMeshTransition::ParentRows(EntityKind kind) const
    {
        const auto &source = SourceMesh();
        if (kind == EntityKind::Cell && _cellRows)
            return *_cellRows;
        if (kind == EntityKind::Bnd && _boundaryRows)
            return *_boundaryRows;
        const auto &mpi = source->getMPI();
        auto context = source->PreparationCommunication();
        if (!context)
            context = std::make_shared<Runtime::CommunicationContext>(mpi.comm);
        Runtime::RowTransferPlan::KnownRows rows;
        context->LocalStage([&]
                            { rows = DescribeParentRows(kind); });
        return Runtime::RowTransferPlan::Known(context, rows.sourceRows, rows.destinationRows, std::move(rows.send),
                                               std::move(rows.receive), std::move(rows.dependencies));
    }

    void PreparedMeshTransition::CheckPublication(const std::shared_ptr<MeshTransitionHandle::Slot> &destination) const
    {
        DNDS_check_throw_info(!_published && _next && destination->mesh == _source && _sourceStamp.Valid(),
                              "transition source handle/order changed or transition already published");
        for (const auto &space : _sourceSpaces)
            DNDS_check_throw_info(space.SameOrder(_source->Entities(space.Kind())),
                                  "transition source entity mapping identity changed before publication");
        for (size_t i = 0; i < _attachments.size(); ++i)
            DNDS_check_throw_info(SameAttachment(_attachments[i].attachment(), _attachmentStamps[i]),
                                  "transition field attachment changed before publication");
    }
    void PreparedMeshTransition::CommitPublication(MeshTransitionHandle::Slot &destination) noexcept
    {
        _fields.Publish();
        destination.mesh.swap(_next);
        _published = true;
        _sourceRead.reset();
    }
    void PreparedMeshTransition::Publish()
    {
        DNDS_check_throw_info(_source, "invalid moved-from mesh transition");
        auto destination = _destination.lock();
        std::unique_lock<std::mutex> lock;
        FieldTransferDetail::LocalStage(_source->mpi, _source->PreparationCommunication(), [&]
                                        {
            DNDS_check_throw_info(destination,"transition publication target expired");
            lock=std::unique_lock<std::mutex>(destination->mutex);
            CheckPublication(destination); });
        CommitPublication(*destination);
    }
    void PreparedMeshTransition::PublishBatch(const MPIInfo &control, Batch &batch)
    {
        auto &prepared = batch._slots;
        std::vector<std::shared_ptr<MeshTransitionHandle::Slot>> destinations;
        std::vector<std::unique_lock<std::mutex>> locks;
        MPI::LocalStage(control, [&]
                        {
            destinations.resize(prepared.size());
            locks.reserve(prepared.size());
            std::unordered_set<const void *> unique;
            for(size_t i=0;i<prepared.size();++i)
                if(auto &result=prepared[i])
                {
                    auto &destination=destinations[i];
                    destination=result->_destination.lock();
                    DNDS_check_throw_info(result->_source && destination && unique.insert(destination.get()).second,
                                          "invalid or repeated batch publication target");
                    locks.emplace_back(destination->mutex);
                    result->CheckPublication(destination);
                } });
        for (size_t i = 0; i < prepared.size(); ++i)
            if (prepared[i])
                prepared[i]->CommitPublication(*destinations[i]);
    }

    void WriteCurrentPrimaryMeshSnapshot(UnstructuredMesh &source, Serializer::SerializerBaseSSP serializer,
                                         const std::string &name, int ghostLayers, CurrentMeshCheckpointPolicy policy)
    {
        int mode = 0, rebuild = 0;
        std::unique_ptr<MeshReadAccess> retained;
        FieldTransferDetail::LocalStage(source.mpi, [&]
                                        {
            DNDS_check_throw_info(source.HasNativeState(), "current primary checkpoint requires native mesh authority");
            DNDS_check_throw_info(serializer, "current checkpoint requires a serializer");
            DNDS_check_throw_info(policy == CurrentMeshCheckpointPolicy::RequireNoAuxiliaryValues ||
                                      policy == CurrentMeshCheckpointPolicy::DropAuxiliary, "unknown primary checkpoint auxiliary policy");
            retained = std::make_unique<MeshReadAccess>(source.AcquireRead());
            const auto requirements = source.CurrentNativeRequirements();
            DNDS_check_throw_info(!requirements.wallDistance || policy == CurrentMeshCheckpointPolicy::DropAuxiliary,
                                  "primary mesh checkpoint cannot preserve wall values; explicitly choose CurrentMeshCheckpointPolicy::DropAuxiliary");
            // Primary restart rebuilds these relation groups and all output/
            // partition caches. Bit 64 records explicitly discarded wall data.
            rebuild = int(requirements.faces) | (int(requirements.edges) << 1) | (int(requirements.inverse) << 2) |
                      (int(requirements.cellFaceNeighbors) << 3) | 16 | 32 | (int(requirements.wallDistance) << 6);
            mode = int(serializer->IsPerRank());
            DNDS_check_throw_info(mode || source.mpi == serializer->getMPI(), "current checkpoint serializer communicator differs");
            DNDS_check_throw_info(name.size() <= size_t(std::numeric_limits<int>::max()), "current checkpoint path too long"); });
        int modes[]{mode, -mode};
        MPI_Allreduce(MPI_IN_PLACE, modes, 2, MPI_INT, MPI_MIN, source.mpi.comm);
        DNDS_check_throw_info(modes[0] == -modes[1], "current checkpoint serializer mode differs between ranks");
        int metadata[]{int(policy), rebuild, -int(policy), -rebuild};
        MPI_Allreduce(MPI_IN_PLACE, metadata, 4, MPI_INT, MPI_MIN, source.mpi.comm);
        DNDS_check_throw_info(metadata[0] == -metadata[2] && metadata[1] == -metadata[3],
                              "primary checkpoint policy or rebuild inventory differs between ranks");
        int length = int(name.size());
        MPI_Bcast(&length, 1, MPI_INT, 0, source.mpi.comm);
        std::string expected;
        FieldTransferDetail::LocalStage(source.mpi, [&]
                                        { expected = source.mpi.rank == 0 ? name : std::string(size_t(length), '\0'); });
        MPI_Bcast(expected.data(), length, MPI_CHAR, 0, source.mpi.comm);
        FieldTransferDetail::LocalStage(source.mpi, [&]
                                        { DNDS_check_throw_info(name == expected, "current checkpoint path differs between ranks"); });
        FieldTransferDetail::LocalStage(source.mpi, [&]
                                        { DNDS_check_throw_info(ghostLayers >= 1, "primary checkpoint ghost layers must be positive"); });
        WritePrimaryPayloads(source, retained->HostView(), serializer, name);
        auto cwd = serializer->GetCurrentPath();
        serializer->GoToPath(name);
        serializer->WriteString("checkpoint_kind", "DNDSR.CurrentPrimaryMeshSnapshot");
        serializer->WriteInt("checkpoint_schema", 1);
        serializer->WriteInt("rebuild_inventory", rebuild);
        serializer->WriteString("auxiliary_policy", policy == CurrentMeshCheckpointPolicy::DropAuxiliary ? "drop_auxiliary" : "require_no_auxiliary_values");
        serializer->GoToPath(cwd);
    }

    void WriteCurrentMeshSnapshot(UnstructuredMesh &source, Serializer::SerializerBaseSSP serializer,
                                  const std::string &name, int ghostLayers, CurrentMeshCheckpointPolicy policy)
    {
        WriteCurrentPrimaryMeshSnapshot(source, std::move(serializer), name, ghostLayers, policy);
    }
}
