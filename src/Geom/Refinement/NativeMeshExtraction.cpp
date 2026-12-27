#include "Geom/Refinement/NativeMeshExtraction.hpp"
#include "Geom/Connectivity/NativePeriodicMatch.hpp"
#include "Geom/Setup/MeshPulls.hpp"
#include "Geom/Setup/OwnedSpaces.hpp"
#include "Geom/Transition/NativeMeshAssembler.hpp"
#include "Geom/Unstructured/PrimaryMeshes.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "DNDS/Runtime/Communication/CommunicationPolicies.hpp"
#include "DNDS/Core/OMP.hpp"
#include <algorithm>
#include <sstream>
#include <unordered_map>

namespace DNDS::Geom
{
    namespace
    {
        template <class T>
        Runtime::Array<T> BoundaryRows(const std::vector<std::vector<T>> &rows)
        {
            Runtime::RowBuilder builder(rows.size(), sizeof(T));
            for (size_t row = 0; row < rows.size(); ++row)
            {
                builder.ResizeRow(row, rows[row].size());
                std::copy(rows[row].begin(), rows[row].end(), builder.Row<T>(row).data);
            }
            return Runtime::Array<T>::FromSharedStorage(builder.Commit());
        }
    }

    NativeMeshExtraction::BoundaryCones NativeMeshExtraction::PhysicalBoundary(
        const UnstructuredMeshState &source, const UnstructuredMeshView &sourceView)
    {
        {
            DNDS_check_throw_info(sourceView.Dimension() >= 2 && sourceView.Dimension() <= 3,
                                  "native boundary extraction requires two- or three-dimensional input");
            for (index row = 0; row < source.NumOwned(EntityKind::Bnd); ++row)
                DNDS_check_throw_info(FaceIDIsExternalBC(sourceView.GetBndInfo(row).zone) ||
                                          (sourceView.IsPeriodic() && FaceIDIsPeriodic(sourceView.GetBndInfo(row).zone)),
                                      "native boundary extraction requires external or declared periodic boundary zones");
        }
        const auto oldNodes = source.Entities(EntityKind::Node);
        const auto oldBoundaries = source.Entities(EntityKind::Bnd);
        BoundaryCones result;
        auto &[cones, images, selectedBoundaries] = result;
        selectedBoundaries.reserve(size_t(oldBoundaries.NumOwned()));
        cones.reserve(size_t(oldBoundaries.NumOwned()));
        images.reserve(size_t(oldBoundaries.NumOwned()));
        {
            for (size_t row = 0; row < size_t(oldBoundaries.NumOwned()); ++row)
            {
                if (FaceIDIsPeriodic(sourceView.GetBndInfo(index(row)).zone))
                    continue;
                selectedBoundaries.push_back(row);
                cones.emplace_back();
                for (const auto node : sourceView.BoundaryNodes(index(row)))
                    cones.back().push_back(oldNodes.LocalToGlobal(node));
                images.emplace_back();
                if (sourceView.IsPeriodic())
                {
                    const auto values = sourceView.BoundaryNodePeriodicBits(index(row));
                    DNDS_check_throw_info(values.size() == cones.back().size(),
                                          "boundary periodic metadata has the wrong row width");
                    images.back().assign(values.begin(), values.end());
                }
            }
        }
        if (source.Requirements().faces)
        {
            // Published boundary-to-face indices already address the retained
            // owned/ghost face pair. Read its oriented cone directly; fetching
            // the same face from its owner adds a route and payload transfers
            // without supplying any information absent from this snapshot.
            {
                for (index iRow = 0; iRow < index(cones.size()); ++iRow)
                {
                    const auto boundary = selectedBoundaries[iRow];
                    const auto mappedFaces = sourceView.BoundaryFaces(index(boundary));
                    DNDS_check_throw_info(mappedFaces.size() <= 1, "boundary extraction requires at most one mapped physical face");
                    if (mappedFaces.size() == 0 || mappedFaces[0] == UnInitIndex)
                        continue;
                    const auto iFace = mappedFaces[0];
                    DNDS_check_throw_info(iFace >= 0 && iFace < sourceView.NumFaceProc(),
                                          "boundary extraction mapped face is absent from the source closure");
                    const auto faceNodes = sourceView.FaceNodes(iFace);
                    std::vector<index> values;
                    values.reserve(faceNodes.size());
                    for (const auto iNode : faceNodes)
                        values.push_back(oldNodes.LocalToGlobal(iNode));
                    std::vector<index> expected = cones[iRow], actual = values;
                    std::sort(expected.begin(), expected.end());
                    std::sort(actual.begin(), actual.end());
                    DNDS_check_throw_info(actual == expected, "mapped boundary face has different nodes");
                    if (sourceView.IsPeriodic())
                    {
                        const auto frames = sourceView.FaceNodePeriodicBits(iFace);
                        DNDS_check_throw_info(frames.size() == index(values.size()),
                                              "face periodic metadata has the wrong row width");
                        NativePeriodicNodes facePattern, boundaryPattern;
                        for (index slot = 0; slot < index(values.size()); ++slot)
                        {
                            facePattern.emplace_back(values[slot], uint8_t(frames[slot]));
                            boundaryPattern.emplace_back(cones[iRow][slot], uint8_t(images[iRow][slot]));
                        }
                        const auto delta = NativePeriodicFrame(std::move(facePattern), std::move(boundaryPattern));
                        DNDS_check_throw_info(delta, "mapped boundary face images disagree with physical boundary");
                        for (index slot = 0; slot < index(values.size()); ++slot)
                            images[iRow][slot] = NodePeriodicBits{uint8_t(uint8_t(frames[slot]) ^ uint8_t(*delta))};
                    }
                    cones[iRow] = std::move(values);
                }
            }
        }
        return result;
    }

    struct NativeMeshExtraction::Member : Setup::MeshPulls
    {
        const UnstructuredMeshState &source;
        NativeMeshBuildOptions options;
        MeshReadAccess read;
        EntitySpace nodes;
        BoundaryCones surface;
        std::vector<index> selected, remote;
        Array labels, replies;
        int policy = 0;

        explicit Member(const Input &input)
            : MeshPulls(input.mpi), source(input.source), options(input.options),
              read(source.Snapshot(Runtime::Device::Host()).AcquireRead()), nodes(source.Entities(EntityKind::Node))
        {
            if (!options.communication)
                options.communication = source.PreparationCommunication();
            if (!options.audit)
                options.audit = source.AuditOptions();
            // Validate and snapshot transport metadata at group admission.
            if (options.communication)
            {
                EntitySpace::CheckCommunicator(options.communication->Communicator(), mpi.comm);
                policy = options.communication->ChecksCollectivePreflight() ? 2 : 1;
            }
            for (auto kind : {EntityKind::Node, EntityKind::Bnd})
                EntitySpace::CheckCommunicator(source.Entities(kind)._mpi.comm, mpi.comm);
        }

        DNDS_LOCAL_OPERATOR std::string Describe() const
        {
            DNDS_check_throw_info(options.cellLayers > 0, "invalid boundary mesh layer count");
            const auto view = read.HostView();
            std::ostringstream inventory;
            inventory << source.MeshNamespace() << '/' << view.Dimension() << '/' << view.IsPeriodic() << '/'
                      << source.Requirements().faces << '/' << options.cellLayers << '/' << options.completeNodeStar
                      << '/' << options.audit->persistentIdentity << '/' << options.audit->closure << '/' << options.audit->globalOwnedIds
                      << '/' << policy;
            for (auto kind : {EntityKind::Node, EntityKind::Bnd})
            {
                const auto family = source.Entities(kind);
                inventory << '/';
                for (auto count : family._global->RLengths())
                    inventory << count << ',';
            }
            return inventory.str();
        }

        DNDS_LOCAL_OPERATOR void Discover()
        {
            surface = PhysicalBoundary(source, read.HostView());
            const Setup::PullSource old(nodes);
            for (const auto &cone : surface.nodes)
                for (auto global : cone)
                {
                    const auto [peer, row] = old.numbering.OwnerRow(global);
                    if (peer == mpi.rank)
                        selected.push_back(row);
                    else
                        remote.push_back(global);
                }
            std::sort(remote.begin(), remote.end());
            remote.erase(std::unique(remote.begin(), remote.end()), remote.end());
            // Retain the column handle now. The pull's request records are
            // also the discovery of used nodes on their original owners.
            // Compact labels become known only after the prefix phase.
            labels = Array(Runtime::RowLayout::Dense(nodes.NumOwned(), 1));
            Pull(old, remote, {{labels, replies}});
        }

        DNDS_LOCAL_OPERATOR void Select()
        {
            for (const auto &request : received)
            {
                DNDS_check_throw_info(request.key == 0 && request.value >= 0 && request.value < nodes.NumOwned(),
                                      "invalid boundary node owner row");
                selected.push_back(request.value);
            }
            std::sort(selected.begin(), selected.end());
            selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
        }

        DNDS_LOCAL_OPERATOR void Label(const OwnedSpaces &spaces)
        {
            const auto compact = spaces.nodes.ReadNumbering();
            auto write = labels.Write();
            OMP::ForSetupRows(0, index(selected.size()), [&](index row)
                              { write.View()(selected[size_t(row)], 0) = compact.LocalToGlobal(row); });
        }

        DNDS_LOCAL_OPERATOR void Remap(index globalCount)
        {
            const auto numbering = nodes.ReadNumbering();
            const auto local = labels.Read();
            const auto pulled = replies.Read();
            DNDS_check_throw_info(replies.RowCount() == index(remote.size()), "missing compact boundary node labels");
            for (auto &cone : surface.nodes)
                for (auto &global : cone)
                {
                    const auto [peer, row] = numbering.OwnerRow(global);
                    if (peer == mpi.rank)
                        global = local.View()(row, 0);
                    else
                    {
                        const auto found = std::lower_bound(remote.begin(), remote.end(), global);
                        DNDS_check_throw_info(found != remote.end() && *found == global, "missing boundary node request");
                        global = pulled.View()(index(found - remote.begin()), 0);
                    }
                    DNDS_check_throw_info(global >= 0 && global < globalCount, "invalid compact boundary node label");
                }
        }

        DNDS_LOCAL_OPERATOR PrimaryMeshInput Finish(OwnedSpaces spaces, NativeMeshProvenance &ancestry)
        {
            Remap(spaces.nodes.NumGlobal());
            const auto view = read.HostView();
            const auto &boundaries = surface.boundaries;
            Runtime::Array<real> coordinates(Runtime::RowLayout::Dense(selected.size(), 3));
            Runtime::Array<ElemInfo> info(Runtime::RowLayout::Dense(boundaries.size(), 1));
            Array parentNodes(Runtime::RowLayout::Dense(selected.size(), 1));
            Array parentCells(Runtime::RowLayout::Dense(boundaries.size(), 1));
            {
                const auto originalIds = source.ReadOriginalEntityIds(EntityKind::Node);
                const auto boundaryIds = source.ReadOriginalEntityIds(EntityKind::Bnd);
                auto points = coordinates.Write();
                auto elements = info.Write();
                auto nodeIds = parentNodes.Write();
                auto cellIds = parentCells.Write();
                OMP::ForSetupRows(0, index(selected.size()), [&](index row)
                                  {
                    const auto original = selected[size_t(row)];
                    const auto point = view.Coord(original);
                    for (int j = 0; j < 3; ++j)
                        points.View()(row, j) = point[j];
                    nodeIds.View()(row, 0) = originalIds->View()(original, 0); });
                OMP::ForSetupRows(0, index(boundaries.size()), [&](index row)
                                  {
                    const auto original = index(boundaries[size_t(row)]);
                    elements.View()(row, 0) = view.GetBndInfo(original);
                    cellIds.View()(row, 0) = boundaryIds->View()(original, 0); });
            }
            ancestry.sourceNamespace = source.MeshNamespace();
            ancestry.sourceKinds = {{EntityKind::Node, EntityKind::Node}, {EntityKind::Cell, EntityKind::Bnd}};
            ancestry.sourceIds.emplace(EntityKind::Node, std::move(parentNodes));
            ancestry.sourceIds.emplace(EntityKind::Cell, std::move(parentCells));

            NativeMeshInput input{mpi, view.Dimension() - 1, std::move(spaces.cells), std::move(spaces.nodes),
                                  std::move(spaces.boundaries), BoundaryRows(surface.nodes), BoundaryRows<index>({}),
                                  std::move(coordinates), std::move(info), Runtime::Array<ElemInfo>(Runtime::RowLayout::Dense(0, 1))};
            input.provenance = ancestry;
            if (view.IsPeriodic())
            {
                input.periodic = true;
                input.periodicInfo = view.Periodic();
                input.cellNodesPbi = BoundaryRows(surface.images);
                input.boundaryNodesPbi = BoundaryRows<NodePeriodicBits>({});
            }
            return {std::move(input), options};
        }
    };

    std::vector<std::optional<NativeMeshDerivedResult>> NativeMeshExtraction::ExtractBoundaryBatch(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<std::optional<Input>> &inputs)
    {
        std::vector<std::optional<NativeMeshDerivedResult>> results;
        std::vector<std::optional<PrimaryMeshInput>> primary;
        auto transport = context;
        {
            Setup::MeshGroup<Member> batch(control, context, inputs);
            if (inputs.empty())
                return {};
            transport = batch.Context();
            // Raw communicators default to checked preparation. Reuse a
            // matching control context, including in the one-slot driver.
            int needsContexts = 0;
            for (Member &mesh : batch.members)
                if (!mesh.options.communication)
                {
                    if (mesh.mpi.comm == control.comm && transport->ChecksCollectivePreflight())
                        mesh.options.communication = transport;
                    else
                        needsContexts = 1;
                }
            if (MPI::AllreduceValue<MPI::Reduction::Max>(needsContexts, control.comm))
            {
                std::vector<Runtime::CommunicationPolicies::Setting> policies;
                MPI::LocalStage(control, [&]
                                {
                    policies.resize(inputs.size());
                    for (Member &mesh : batch.members)
                        if (!mesh.options.communication)
                            policies[mesh.slot].duplicate = mesh.mpi.comm; });
                auto prepared = Runtime::CommunicationPolicies::Prepare(control, policies);
                for (Member &mesh : batch.members)
                    if (!mesh.options.communication)
                        mesh.options.communication = std::move(prepared[mesh.slot]);
            }

            using Requests = Setup::MeshPhase<&Member::Discover, Setup::MeshRecords<Member>, &Member::Select>;
            Setup::RunMeshPhases<Requests>(batch);
            std::vector<std::optional<OwnedSpaces::Counts>> counts;
            MPI::LocalStage(control, [&]
                            {
                counts.resize(inputs.size());
                for (Member &mesh : batch.members)
                    counts[mesh.slot].emplace(OwnedSpaces::Counts{mesh.mpi, index(mesh.selected.size()), index(mesh.surface.boundaries.size()), 0}); });
            auto spaces = OwnedSpaces::Build(control, counts);

            // Complete the original pull with the new global labels. Reuse
            // its received owner rows without another request exchange.
            MPI::LocalStage(control, [&]
                            {
                for (Member &mesh : batch.members)
                    mesh.Label(spaces[mesh.slot].value()); });
            using Replies = Setup::MeshPhase<&Member::ResolveRequests, Setup::PayloadRound<index>, &Member::RetirePulls>;
            Setup::RunMeshPhases<Replies>(batch);
            MPI::LocalStage(control, [&]
                            {
                primary.resize(inputs.size());
                results.resize(inputs.size());
                for (Member &mesh : batch.members)
                {
                    const auto k = mesh.slot;
                    primary[k].emplace(mesh.Finish(std::move(spaces[k].value()), results[k].emplace().provenance));
                } });
        }
        auto owned = BuildPrimaryMeshes(control, transport, std::move(primary));
        std::vector<std::optional<NativeMeshAssembler::Input>> assemblies;
        MPI::LocalStage(control, [&]
                        {
            assemblies.resize(inputs.size());
            for (size_t k = 0; k < inputs.size(); ++k)
                if (const auto &input = inputs[k])
                {
                    auto &data = owned[k].value();
                    auto spec = DefaultNativeMeshGhostSpec(data, input->options.cellLayers, input->options.completeNodeStar);
                    assemblies[k].emplace(NativeMeshAssembler::Input{input->mpi, std::move(data), 0, std::move(spec)});
                } });
        auto states = NativeMeshAssembler::BuildBatch(control, transport, std::move(assemblies));
        for (size_t k = 0; k < results.size(); ++k)
            if (results[k])
                results[k]->state = std::move(states[k]);
        return results;
    }

    NativeMeshDerivedResult NativeMeshExtraction::ExtractBoundary(const UnstructuredMeshState &source, const MPIInfo &mpi,
                                                                  NativeMeshBuildOptions options)
    {
        DNDS_check_throw_info(mpi.comm != MPI_COMM_NULL, "native boundary extraction requires a communicator");
        const auto context = options.communication ? options.communication : source.PreparationCommunication();
        const bool checks = !context || context->ChecksCollectivePreflight();
        Runtime::CommunicationDetail::AgreePolicy(mpi.comm, checks);
        std::vector<std::optional<Input>> inputs;
        Runtime::CommunicationDetail::LocalStage(mpi.comm, checks, [&]
                                                 { inputs.emplace_back(Input{source, mpi, std::move(options)}); }, "boundary extraction input failed");
        try
        {
            auto results = ExtractBoundaryBatch(mpi, context, inputs);
            return std::move(results.front().value());
        }
        catch (...)
        {
            if (!checks)
                MPI::AbortCaught(mpi.comm, "unchecked boundary extraction failed");
            throw;
        }
    }

    struct BoundaryExtractionBatch::Publication : Setup::MeshPulls
    {
        UnstructuredMesh &source, &destination;
        Runtime::VersionTracker::ReadLease sourceGuard;
        std::shared_ptr<const UnstructuredMeshState> original, extracted;
        Runtime::VersionStamp stamp;
        Array ghostParents;
        std::vector<index> sourceToBoundary, boundaryToSource, cellParents;
        std::shared_ptr<UnstructuredMeshState> prepared;
        std::shared_ptr<const uint8_t> identity;

        explicit Publication(const Input &input)
            : MeshPulls(input.source.getMPI()), source(input.source), destination(input.destination),
              sourceGuard(source.versions.Read()), original(source.CurrentNativeState()), stamp(destination.versions.Stamp())
        {
            EntitySpace::CheckCommunicator(mpi.comm, destination.mpi.comm);
        }

        DNDS_LOCAL_OPERATOR std::string Describe() const
        {
            DNDS_check_throw_info(destination.getDim() == source.getDim() - 1 &&
                                      destination.mpi.size == mpi.size && destination.mpi.rank == mpi.rank &&
                                      destination.versions.CanMutate(),
                                  "boundary destination must be idle and dimension/communicator compatible");
            return original->MeshNamespace();
        }

        DNDS_LOCAL_OPERATOR void RequestParents()
        {
            const auto nodes = extracted->Entities(EntityKind::Node);
            const Setup::PullSource numbering(nodes);
            std::vector<index> ghosts;
            ghosts.reserve(size_t(nodes.NumGhost()));
            for (index row = nodes.NumOwned(); row < nodes.NumLocal(); ++row)
                ghosts.push_back(numbering.numbering.LocalToGlobal(row));
            const auto &parents = extracted->Provenance()->sourceIds.at(EntityKind::Node);
            Pull(numbering, ghosts, {{parents, ghostParents}});
        }

        DNDS_LOCAL_OPERATOR void Prepare()
        {
            const auto nodes = extracted->Entities(EntityKind::Node);
            const auto &ancestry = extracted->Provenance()->sourceIds;
            Runtime::ArrayPair<index> parents{ancestry.at(EntityKind::Node), ghostParents};
            const auto read = parents.ReadCombined();
            const auto nodeIds = original->ReadOriginalEntityIds(EntityKind::Node);
            std::unordered_map<index, index> sourceRows;
            const auto count = source.NumNodeProc();
            sourceRows.reserve(size_t(count));
            for (index row = 0; row < count; ++row)
                sourceRows.emplace(nodeIds->View()(row, 0), row);
            sourceToBoundary.assign(size_t(count), UnInitIndex);
            boundaryToSource.assign(size_t(nodes.NumLocal()), UnInitIndex);
            // A wider derived closure can include a ghost absent from the
            // volume snapshot. Keep the sentinel for such parent rows.
            for (index row = 0; row < nodes.NumLocal(); ++row)
            {
                const auto found = sourceRows.find(read.View()(row, 0));
                if (found != sourceRows.end())
                {
                    boundaryToSource[size_t(row)] = found->second;
                    sourceToBoundary[size_t(found->second)] = row;
                }
            }
            cellParents.resize(size_t(extracted->NumOwned(EntityKind::Cell)));
            sourceRows.clear();
            sourceRows.reserve(size_t(source.NumBnd()));
            const auto boundaryIds = original->ReadOriginalEntityIds(EntityKind::Bnd);
            for (index row = 0; row < source.NumBnd(); ++row)
                sourceRows.emplace(boundaryIds->View()(row, 0), row);
            const auto cellAncestry = ancestry.at(EntityKind::Cell).Read();
            for (size_t row = 0; row < cellParents.size(); ++row)
            {
                const auto found = sourceRows.find(cellAncestry.View()(row, 0));
                DNDS_check_throw_info(found != sourceRows.end(), "extracted boundary cell ancestry is not owned by its source");
                cellParents[row] = found->second;
            }
            stamp.Validate();
            DNDS_check_throw_info(destination.versions.CanMutate() && source.CurrentNativeState() == original,
                                  "boundary publication target or source changed during extraction");
            identity = nodes._identity;
            prepared = std::make_shared<UnstructuredMeshState>(*extracted);
        }

        void Commit() noexcept
        {
            const auto &view = extracted->BorrowHostView();
            MeshMutationToken mutation(&destination, destination.versions, Runtime::Change::All);
            prepared->BindPreparedEpoch(destination.versions, mutation.Underlying());
            destination._entityIdentity = std::move(identity);
            destination.isPeriodic = view.IsPeriodic();
            destination.periodicInfo = view.Periodic();
            destination._nativeState.Store(std::move(prepared));
            destination._nativeSmoothing.Reset();
            {
                std::scoped_lock lock(source._cacheMutex, destination._cacheMutex);
                destination.node2parentNode.swap(boundaryToSource);
                destination.cell2parentCell.swap(cellParents);
                destination.node2bndNode.clear();
                source.node2bndNode.swap(sourceToBoundary);
            }
            mutation.Commit();
        }
    };

    void BoundaryExtractionBatch::Apply(const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
                                        const std::vector<std::optional<Input>> &inputs)
    {
        Setup::MeshGroup<Publication> batch(control, context, inputs);
        if (inputs.empty())
            return;
        std::vector<std::optional<NativeMeshExtraction::Input>> requests;
        MPI::LocalStage(control, [&]
                        {
            requests.resize(inputs.size());
            std::vector<Runtime::VersionTracker> controllers;
            for (Publication &mesh : batch.members)
            {
                for (const auto &versions : {mesh.source.versions, mesh.destination.versions})
                {
                    for (const auto &previous : controllers)
                        DNDS_check_throw_info(!versions.SameController(previous), "boundary extraction requires distinct source and destination facades");
                    controllers.push_back(versions);
                }
                requests[mesh.slot].emplace(NativeMeshExtraction::Input{*mesh.original, mesh.mpi});
            } });
        auto results = NativeMeshExtraction::ExtractBoundaryBatch(control, batch.Context(), requests);
        for (Publication &mesh : batch.members)
            mesh.extracted = std::move(results[mesh.slot]->state);
        Setup::RunMeshPulls<&Publication::RequestParents>(batch);

        // Construct all state copies and parent maps before taking any writer.
        // The caller serializes facade access through this publication point.
        MPI::LocalStage(control, [&]
                        {
            for (Publication &mesh : batch.members)
                mesh.Prepare(); }, "another rank rejected boundary publication");
        for (Publication &mesh : batch.members)
            mesh.Commit();
    }
}
