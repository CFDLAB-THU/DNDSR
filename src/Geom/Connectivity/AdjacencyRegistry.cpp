#include "DNDS/Core/IndexBounds.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "Geom/Connectivity/AdjacencyRegistry.hpp"
#include "Geom/Connectivity/NativePeriodicMatch.hpp"
#include "Geom/Setup/GhostRows.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "Geom/Connectivity/ConnectivityInterpolateRows.hpp"
#include "Geom/Connectivity/ConnectivitySetupRows.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include <set>

namespace DNDS::Geom
{
    namespace
    {
        template <class T>
        Runtime::Array<T> BuildRows(const std::vector<std::vector<T>> &rows, size_t first, size_t count)
        {
            return Runtime::BuildArrayRows<T>(count, [&](size_t row)
                                              { return rows[first + row].size(); }, [&](size_t row, auto output)
                                              {
                const auto &values = rows[first + row];
                std::copy(values.begin(), values.end(), output.begin()); });
        }
    }

    RelationPeriodicBits::RelationPeriodicBits(const MeshAdjacencyRead &relation, Runtime::Array<NodePeriodicBits> owned,
                                               std::optional<Runtime::Array<NodePeriodicBits>> ghost)
        : _source(relation.Source()), _target(relation.Target()), _kind(relation.Kind()),
          _owned(std::move(owned)), _ghost(std::move(ghost)), _ownedRead(_owned.Read())
    {
        DNDS_check_throw_info(_owned.GetDevice() == Runtime::Device::Host() &&
                                  (!_ghost || _ghost->GetDevice() == Runtime::Device::Host()),
                              "periodic relation setup requires host placement");
        _view.owned = _ownedRead->View();
        if (_ghost)
        {
            _ghostRead.emplace(_ghost->Read());
            _view.ghost = _ghostRead->View();
        }
        Validate(relation);
    }
    void RelationPeriodicBits::Validate(const MeshAdjacencyRead &relation) const
    {
        if (_meshRead)
            (void)_meshRead->HostView();
        DNDS_check_throw_info(_source.SameOrder(relation.Source()) && _target.SameOrder(relation.Target()) && _kind == relation.Kind(),
                              "periodic companion belongs to another relation/order");
        DNDS_check_throw_info(_view.owned.RowCount() == size_t(relation.NumOwned()) &&
                                  _view.owned.RowCount() + _view.ghost.RowCount() == size_t(relation.RowCount()),
                              "periodic companion row extent differs from relation");
        OMP::ForSetupRows(0, relation.RowCount(), [&](index row)
                          { DNDS_check_throw_info(_view.RowSize(size_t(row)) == relation.RowSize(row), "periodic companion slots differ from relation"); });
    }

    void AdjacencyRegistry::ValidateCollectively(const std::function<void()> &validate) const
    {
        if (!_policyAgreed)
        {
            Runtime::CommunicationDetail::AgreePolicy(_mpi.comm, !_communication || _communication->ChecksCollectivePreflight());
            _policyAgreed = true;
        }
        Runtime::CommunicationDetail::LocalStage(_mpi.comm, !_communication || _communication->ChecksCollectivePreflight(), [&]
                                                 {
            if (_communication)
                EntitySpace::CheckCommunicator(_mpi.comm, _communication->Communicator());
            validate(); }, "native connectivity setup validation failed on a rank");
    }
    void AdjacencyRegistry::Register(MeshAdjacencyRead relation)
    {
        relation.Validate();
        relation.CheckCommunicator(_mpi.comm);
        const auto kind = relation.Kind();
        if (_spaces.empty())
        {
            DNDS_check_throw_info(!_policyAgreed || relation.Source().ChecksCollectivePreflight() ==
                                                        (!_communication || _communication->ChecksCollectivePreflight()),
                                  "registry preparation policy is already frozen; use a fresh registry");
            _communication = relation.Source().Communication();
        }
        for (const auto *space : {&relation.Source(), &relation.Target()})
            DNDS_check_throw_info(space->ChecksCollectivePreflight() == (!_communication || _communication->ChecksCollectivePreflight()),
                                  "native setup registry entity preparation policies differ");
        DNDS_check_throw_info(!_relations.count(kind), "duplicate native setup relation");
        for (const auto *space : {&relation.Source(), &relation.Target()})
        {
            auto found = _spaces.find(space->Kind());
            DNDS_check_throw_info(found == _spaces.end() || found->second.SameOrder(*space),
                                  "native setup registry entity order mismatch");
        }
        _spaces.emplace(relation.Source().Kind(), relation.Source());
        _spaces.emplace(relation.Target().Kind(), relation.Target());
        _relations.emplace(kind, std::make_shared<MeshAdjacencyRead>(std::move(relation)));
    }
    std::shared_ptr<const MeshAdjacencyRead> AdjacencyRegistry::Find(const AdjacencyDescriptor &kind) const
    {
        kind.Validate();
        const auto found = _relations.find(kind);
        return found == _relations.end() ? nullptr : found->second;
    }

    /// Retain parent numbering and local enumeration across the two
    /// dependent rounds. Owners resolve incidence slots before any parent
    /// can publish its complete row to readers on other ranks.
    struct AdjacencyRegistry::Interpolation : Setup::MeshMember
    {
        struct Occurrence
        {
            int peer;
            index parent, global, sub, bits;
            static constexpr int width = 4;
            void Pack(SpanView<index> dst) const
            {
                dst[0] = parent;
                dst[1] = global;
                dst[2] = sub;
                dst[3] = bits;
            }
            static Occurrence Unpack(int peer, SpanView<const index> src)
            {
                return {peer, src[0], src[1], src[2], src[3]};
            }
        };
        const MeshAdjacencyRead &cone;
        const EntityKind entityKind;
        const SubEntityQueryPbi &query;
        const OwnershipResolverMulti &resolver;
        const RelationPeriodicBits *periodic;
        std::optional<ConnectivityRows::SubEntityRows> rows;
        std::vector<std::vector<NodePeriodicBits>> nodeBits, parentBits;
        std::vector<index> parentGlobal, oldToOwned, ownedEntities, nodeGlobal;
        std::vector<MPI_int> parentOwner;
        index nOwned = 0;
        std::optional<EntitySpace> numbering;
        std::vector<Occurrence> outgoing, received;
        Setup::GhostRows route;
        Runtime::ArrayPair<index> parentRows;
        Runtime::ArrayPair<NodePeriodicBits> images;
        std::tuple<std::vector<Setup::PartitionColumn<index>>, std::vector<Setup::PartitionColumn<NodePeriodicBits>>> payloads;
        std::optional<NativeInterpolation> result;

        explicit Interpolation(const InterpolationInput &input)
            : MeshMember(input.cone.MPI()), cone(input.cone), entityKind(input.kind), query(input.query),
              resolver(input.resolver), periodic(input.periodic) {}

        std::string Describe() const
        {
            cone.Validate();
            return std::to_string(int(entityKind)) + "/" + std::to_string(int(cone.Source().Kind())) +
                   (periodic ? "/periodic" : "/ordinary") + (cone.Source().ChecksCollectivePreflight() ? "/checked" : "/local");
        }

        DNDS_LOCAL_OPERATOR void Enumerate()
        {
            std::vector<uint8_t> owned;
            cone.Validate();
            DNDS_check_throw_info(cone.Target().Kind() == EntityKind::Node && entityKind != cone.Source().Kind() &&
                                      (entityKind == EntityKind::Face || entityKind == EntityKind::Edge) && bool(query.numSubEntities) && bool(query.describe) &&
                                      bool(query.extractNodes) && bool(resolver),
                                  "invalid native interpolation query/kinds");
            DNDS_check_throw_info(cone.RowCount() == cone.Source().NumLocal(), "interpolation requires every parent ghost row");
            if (periodic)
            {
                periodic->Validate(cone);
                DNDS_check_throw_info(bool(query.extractPbi), "periodic interpolation requires ordered bit extraction");
            }
            // The cone already validated index encodings under its leases.
            // Check that each target is locally available while caching its
            // local index, before the candidate builder uses any of them.
            const auto localIndex = [&](index row, size_t slot)
            {
                const auto count = cone._view.RowSize(size_t(row));
                DNDS_check_throw_info(slot < count, "interpolation node slot outside cone");
                const auto value = cone._view.Row(size_t(row))[slot];
                if (cone._state == Adj_PointToLocal)
                {
                    DNDS_check_throw_info(value >= 0, "interpolation requires local node closure");
                    return value;
                }
                const auto local = cone._target.GlobalToLocalPinned(value);
                DNDS_check_throw_info(local.has_value(), "interpolation requires local node closure");
                return *local;
            };
            const auto globalIndex = [&](index row, size_t slot)
            {
                const auto count = cone._view.RowSize(size_t(row));
                DNDS_check_throw_info(slot < count, "interpolation node slot outside cone");
                const auto value = cone._view.Row(size_t(row))[slot];
                return cone._state == Adj_PointToLocal && value >= 0
                           ? cone._target.LocalToGlobalPinned(value)
                           : (cone._state == Adj_PointToLocal ? -1 - value : value);
            };
            // Extract each parent-node mapping once. Face enumeration revisits
            // a vertex for every adjacent subentity and candidate match. The
            // retained cone leases keep this local-sized cache valid throughout
            // enumeration; periodic identity still uses the original globals.
            std::vector<size_t> localStarts(size_t(cone.RowCount()) + 1, 0);
            std::vector<index> localNodes;
            OMP::ExclusivePrefixRows(
                cone.RowCount(),
                [&](index row)
                { return index(cone._view.RowSize(row)); },
                [&](index row, index offset)
                { localStarts[size_t(row)] = size_t(offset); });
            localNodes.resize(localStarts.back());
            OMP::ForSetupRows(0, cone.RowCount(), [&](index iRow)
                              {
                for (index iSlot = 0; iSlot < cone._view.RowSize(iRow); ++iSlot)
                    localNodes[localStarts[size_t(iRow)] + size_t(iSlot)] = localIndex(iRow, size_t(iSlot)); });
            SubEntityQueryPbi enumeration = query;
            if (periodic)
            {
                enumeration.matchExtra = [&](index parent, int sub, index entity, index originalParent, int originalSub)
                {
                    if (query.matchExtra && !query.matchExtra(parent, sub, entity, originalParent, originalSub))
                        return false;
                    auto extract = [&](index p, int slot)
                    {
                        const auto desc = query.describe(p, slot);
                        std::vector<index> nodes(size_t(desc.nNodes));
                        std::vector<NodePeriodicBits> bits(size_t(desc.nNodes));
                        query.extractNodes(p, slot, [&](int j)
                                           { return globalIndex(p, size_t(j)); }, nodes.data());
                        query.extractPbi(p, slot, [&](int j)
                                         { return (*periodic)(p, size_t(j)); }, bits.data());
                        std::vector<std::pair<index, uint8_t>> result;
                        for (size_t j = 0; j < nodes.size(); ++j)
                            result.emplace_back(nodes[j], uint8_t(bits[j]));
                        return result;
                    };
                    auto current = extract(parent, sub), original = extract(originalParent, originalSub);
                    return bool(NativePeriodicFrame(std::move(current), std::move(original)));
                };
                enumeration.matchExtraSupportsParallelGrouping =
                    !query.matchExtra || query.matchExtraSupportsParallelGrouping;
            }
            rows.emplace(ConnectivityRows::EnumerateSubEntities([&](index row, int slot)
                                                                {
                const auto first = localStarts[size_t(row)], end = localStarts[size_t(row) + 1];
                DNDS_check_throw_info(slot >= 0 && size_t(slot) < end - first, "node extraction slot outside cone");
                return localNodes[first + size_t(slot)]; }, enumeration, cone.RowCount(), cone.Target().NumLocal()));
            if (periodic)
            {
                nodeBits.resize(size_t(rows->nEntities));
                parentBits.resize(size_t(cone.RowCount()));
                OMP::ForSetupRows(0, rows->nEntities, [&](index entity)
                                  {
                    const auto parent = rows->entity2parent[size_t(entity)].front();
                    const auto &slots = rows->parent2entity[size_t(parent)];
                    const auto found = std::find(slots.begin(), slots.end(), entity);
                    DNDS_check_throw_info(found != slots.end(),
                                          "periodic entity origin is missing from its parent row");
                    const int sub = int(found - slots.begin());
                    const auto desc = query.describe(parent, sub);
                    auto &stored = nodeBits[size_t(entity)];
                    stored.resize(size_t(desc.nNodes));
                    query.extractPbi(parent, sub, [&](int slot)
                    {
                        DNDS_check_throw_info(slot >= 0 && size_t(slot) < cone.RowSize(parent),
                                              "periodic extraction slot outside cone");
                        return (*periodic)(parent, size_t(slot));
                    }, stored.data()); });
                OMP::ForSetupRows(0, cone.RowCount(), [&](index parent)
                                  {
                    parentBits[size_t(parent)].resize(rows->parent2entity[size_t(parent)].size());
                    for (size_t sub = 0; sub < rows->parent2entity[size_t(parent)].size(); ++sub)
                    {
                        auto entity = rows->parent2entity[size_t(parent)][sub];
                        auto desc = query.describe(parent, int(sub));
                        std::vector<NodePeriodicBits> bits(size_t(desc.nNodes));
                        std::vector<index> nodes(size_t(desc.nNodes));
                        query.extractPbi(parent, int(sub), [&](int slot)
                        {
                            DNDS_check_throw_info(slot >= 0 && size_t(slot) < cone.RowSize(parent), "periodic extraction slot outside cone");
                            return (*periodic)(parent, size_t(slot));
                        }, bits.data());
                        query.extractNodes(parent, int(sub), [&](int slot)
                        { return localIndex(parent, size_t(slot)); }, nodes.data());
                        const auto &stored = nodeBits[size_t(entity)];
                        const auto &entityNodes = rows->entity2node[size_t(entity)];
                        DNDS_check_throw_info(entityNodes.size() == nodes.size(), "periodic subentity node count mismatch");
                        std::vector<std::pair<index, uint8_t>> current, original;
                        for (size_t node = 0; node < nodes.size(); ++node)
                        {
                            current.emplace_back(nodes[node], uint8_t(bits[node]));
                            original.emplace_back(entityNodes[node], uint8_t(stored[node]));
                        }
                        // Repeated periodic node IDs are distinguished by their
                        // per-node frame bits, matching the legacy sorted-pair math.
                        auto uniform = NativePeriodicFrame(std::move(current), std::move(original));
                        DNDS_check_throw_info(uniform, "periodic subentity has nonuniform frame transform");
                        parentBits[size_t(parent)][sub] = NodePeriodicBits{*uniform};
                    } });
            }
            parentGlobal.resize(size_t(cone.RowCount()));
            parentOwner.resize(size_t(cone.RowCount()));
            const auto parentNumbering = cone.Source().ReadNumbering();
            const auto ownedParents = cone.NumOwned();
            OMP::ForSetupRows(0, cone.RowCount(), [&](index parent)
                              {
                const auto global = parentNumbering.LocalToGlobal(parent);
                parentGlobal[size_t(parent)] = global;
                parentOwner[size_t(parent)] = parent < ownedParents ? mpi.rank : parentNumbering.OwnerRow(global).first; });
            owned.resize(size_t(rows->nEntities));
            // The user-supplied resolver owns the decision even for entities
            // with exclusively local parents. Reuse one rank list per worker.
            const index workers = std::min<index>(OMP::DistributedThreads(), rows->nEntities);
            OMP::ForSetupRows(0, workers, [&](index worker)
                              {
                const auto perWorker = rows->nEntities / workers;
                const auto extra = rows->nEntities % workers;
                const auto first = worker * perWorker + std::min(worker, extra);
                const auto end = first + perWorker + (worker < extra);
                std::vector<MPI_int> ranks;
                for (index entity = first; entity < end; ++entity)
                {
                    const auto &parents = rows->entity2parent[size_t(entity)];
                    bool anyOwned = false;
                    ranks.clear();
                    for (auto parent : parents)
                    {
                        anyOwned = anyOwned || parent < ownedParents;
                        ranks.push_back(parentOwner[size_t(parent)]);
                    }
                    owned[size_t(entity)] = anyOwned ? resolver(parents, ranks, ownedParents).owned : 0;
                } });
            oldToOwned.assign(size_t(rows->nEntities), UnInitIndex);
            nOwned = OMP::ExclusivePrefixRows(
                rows->nEntities,
                [&](index entity)
                { return index(bool(owned[size_t(entity)])); },
                [&](index entity, index offset)
                {
                    // ExclusivePrefixRows also publishes the terminal total at
                    // entity == nEntities.  It is not an entity row.
                    if (entity < rows->nEntities && owned[size_t(entity)])
                        oldToOwned[size_t(entity)] = offset;
                });

            ownedEntities.resize(size_t(nOwned));
            nodeGlobal.resize(size_t(cone.Target().NumLocal()));
            OMP::ForSetupRows(0, cone.Target().NumLocal(), [&](index iNode)
                              { nodeGlobal[size_t(iNode)] = cone.Target().LocalToGlobalPinned(iNode); });
            OMP::ForSetupRows(0, rows->nEntities, [&](index entity)
                              {
            auto output = oldToOwned[size_t(entity)];
            if (output != UnInitIndex)
                ownedEntities[size_t(output)] = entity; });
        }

        /// Translate rank-major counts to the original mesh rank order.
        DNDS_LOCAL_OPERATOR void Number(const std::vector<index> &counts, size_t stride)
        {
            const auto &anchor = cone.Source();
            auto global = std::make_shared<GlobalOffsetsMapping>();
            auto &offsets = global->ROffsets(), &lengths = global->RLengths();
            offsets.assign(size_t(mpi.size) + 1, 0);
            lengths.resize(mpi.size);
            for (int r = 0; r < mpi.size; ++r)
            {
                lengths[r] = counts.at(size_t(controlRanks[r]) * stride + slot);
                offsets[r + 1] = CheckedSize::Add(offsets[r], lengths[r]);
            }
            auto ghosts = std::make_shared<OffsetAscendIndexMapping>(offsets[mpi.rank], nOwned,
                                                                     OffsetAscendIndexMapping::OwnedOnly{mpi.size});
            Runtime::VersionTracker versions;
            EntitySpace space(entityKind, anchor._mpi, nOwned, 0, anchor._identity, versions.Stamp(), global, ghosts, versions);
            space._publishedMaps = true;
            space._communication = anchor._communication;
            numbering.emplace(std::move(space));
        }

        DNDS_LOCAL_OPERATOR void Emit()
        {
            const auto entityNumbering = numbering->ReadNumbering();
            // Peer batches preserve entity/parent/slot order. The shared per-peer
            // append and ownership numbering stay on the controller.
            for (index entity = 0; entity < rows->nEntities; ++entity)
            {
                const auto output = oldToOwned[size_t(entity)];
                if (output == UnInitIndex)
                    continue;
                const auto global = entityNumbering.LocalToGlobal(output);
                for (auto parent : rows->entity2parent[size_t(entity)])
                {
                    if (parent >= cone.NumOwned())
                    {
                        const auto &slots = rows->parent2entity[size_t(parent)];
                        for (size_t slot = 0; slot < slots.size(); ++slot)
                            if (slots[slot] == entity)
                            {
                                outgoing.push_back({parentOwner[size_t(parent)], parentGlobal[size_t(parent)], global,
                                                    index(slot), periodic ? index(uint8_t(parentBits[size_t(parent)][slot])) : 0});
                            }
                    }
                }
            }
        }

        DNDS_LOCAL_OPERATOR void Resolve()
        {
            const auto &entities = *numbering;
            const auto entityNumbering = entities.ReadNumbering();
            auto &p2e = rows->parent2entity;
            OMP::ForSetupRows(0, cone.NumOwned(), [&](index parent)
                              {
            for (auto &entity : p2e[size_t(parent)])
            {
                const auto output = oldToOwned[size_t(entity)];
                entity = output == UnInitIndex ? UnInitIndex : entityNumbering.LocalToGlobal(output);
            } });
            for (const auto &record : received)
            {
                const auto parent = cone._source.GlobalToLocalPinned(record.parent);
                const auto entity = record.global, sub = record.sub;
                DNDS_check_throw_info(parent && *parent < cone.NumOwned() && entity >= 0 && entity < entities.NumGlobal() &&
                                          entityNumbering.OwnerRow(entity).first == record.peer && sub >= 0 && size_t(sub) < p2e[size_t(*parent)].size(),
                                      "interpolation owner message outside entity domain");
                auto &destination = p2e[size_t(*parent)][size_t(sub)];
                DNDS_check_throw_info(destination == UnInitIndex || destination == entity, "conflicting interpolation owners");
                destination = entity;
                if (periodic)
                {
                    // The generated entity keeps its OWNER's first-parent
                    // frame. A peer's rank-local first parent can have a
                    // different frame, so its pre-ownership XOR is not the
                    // published parent->entity transform. Send/install the
                    // owner's XOR with the entity ID (legacy triplets sent
                    // only the ID and could leave wrong cross-rank flags).
                    const auto bits = record.bits;
                    DNDS_check_throw_info(bits >= 0 && bits <= 255, "invalid interpolation periodic frame bits");
                    parentBits[size_t(*parent)][size_t(sub)] = NodePeriodicBits{uint8_t(bits)};
                }
            }
            for (index parent = 0; parent < cone.NumOwned(); ++parent)
                for (auto entity : p2e[size_t(parent)])
                    DNDS_check_throw_info(entity != UnInitIndex, "interpolation owner did not resolve an owned parent slot");

            // A ghost parent's row may involve entities absent from this
            // rank. Only the owner can supply the complete ordered row.
            const auto &source = cone.Source();
            const auto &map = *source._ghostMap;
            route.incoming.assign(map.ghostStart.begin(), map.ghostStart.end());
            route.sendOffsets.assign(map.pushIndexStarts.begin(), map.pushIndexStarts.end());
            const auto first = source._global->ROffsets()[mpi.rank];
            route.sendRows.reserve(map.pushingIndexGlobal.size());
            for (auto global : map.pushingIndexGlobal)
                route.sendRows.push_back(global - first);
            route.Append(parentRows, BuildRows(p2e, 0, size_t(cone.NumOwned())), payloads);
            if (periodic)
                route.Append(images, BuildRows(parentBits, 0, size_t(cone.NumOwned())), payloads);
        }

        DNDS_LOCAL_OPERATOR void Finish()
        {
            const auto &entities = *numbering;
            auto parentRelation = MeshAdjacency::WithGhostValues({cone.Source().Kind(), entityKind},
                                                                 cone.Source(), entities, std::move(parentRows.owned), std::move(parentRows.ghost));
            const auto publishIndices = [&](const auto &input, const auto &global)
            {
                return Runtime::BuildArrayRows<index>(ownedEntities.size(), [&](size_t row)
                                                      { return input[size_t(ownedEntities[row])].size(); }, [&](size_t row, auto output)
                                                      {
                const auto &local = input[size_t(ownedEntities[row])];
                std::transform(local.begin(), local.end(), output.begin(), [&](index i) { return global[size_t(i)]; }); }, {}, true);
            };
            auto entityNodes = publishIndices(rows->entity2node, nodeGlobal);
            auto entityParents = publishIndices(rows->entity2parent, parentGlobal);
            auto info = Runtime::BuildArrayRows<ElemInfo>(ownedEntities.size(), [](size_t)
                                                          { return 1; }, [&](size_t row, auto output)
                                                          { output[0] = rows->entityElemInfo[size_t(ownedEntities[row])]; }, {}, true);
            NativeInterpolation value{entities, std::move(parentRelation), MeshAdjacency({entityKind, cone.Target().Kind()}, entities, cone.Target(), std::move(entityNodes)), MeshAdjacency({entityKind, cone.Source().Kind()}, entities, cone.Source(), std::move(entityParents)), {}, {}, {}, std::move(info)};
            if (periodic)
            {

                value.parent2entityPbi.emplace(std::move(images.owned));
                value.parent2entityGhostPbi.emplace(std::move(images.ghost));
                value.entity2nodePbi.emplace(Runtime::BuildArrayRows<NodePeriodicBits>(ownedEntities.size(), [&](size_t row)
                                                                                       { return nodeBits[size_t(ownedEntities[row])].size(); }, [&](size_t row, auto output)
                                                                                       {
                const auto &bits = nodeBits[size_t(ownedEntities[row])];
                std::copy(bits.begin(), bits.end(), output.begin()); }, {}, true));
            }

            result.emplace(std::move(value));
        }
    };

    std::vector<std::optional<NativeInterpolation>> AdjacencyRegistry::InterpolateBatch(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<std::optional<InterpolationInput>> &inputs)
    {
        Setup::MeshGroup<Interpolation> batch(control, context, inputs);
        if (inputs.empty())
            return {};
        std::vector<index> local, counts;
        MPI::LocalStage(control, [&]
                        {
            local.resize(inputs.size());
            counts.resize(CheckedSize::Multiply(inputs.size(),size_t(control.size)));
            for(Interpolation &mesh : batch.members)
            {
                mesh.Enumerate();
                local[mesh.slot]=mesh.nOwned;
            } });
        MPI::Allgather(local.data(), int(local.size()), DNDS_MPI_INDEX, counts.data(), int(local.size()), DNDS_MPI_INDEX, control.comm);
        MPI::LocalStage(control, [&]
                        {
            for(Interpolation &mesh : batch.members)mesh.Number(counts,inputs.size()); });
        using Owners = Setup::MeshPhase<&Interpolation::Emit, Setup::MeshRecords<Interpolation, Interpolation::Occurrence>>;
        using Parents = Setup::MeshPhase<&Interpolation::Resolve, Setup::PayloadRound<index, NodePeriodicBits>, &Interpolation::Finish>;
        Setup::RunMeshPhases<Owners, Parents>(batch);
        std::vector<std::optional<NativeInterpolation>> results;
        MPI::LocalStage(control, [&]
                        {
            results.resize(inputs.size());
            for(Interpolation &mesh : batch.members)results[mesh.slot].emplace(std::move(*mesh.result)); });
        return results;
    }

    NativeInterpolation AdjacencyRegistry::Interpolate(const MeshAdjacencyRead &cone, EntityKind entityKind,
                                                       const SubEntityQueryPbi &query, const OwnershipResolverMulti &resolver,
                                                       const RelationPeriodicBits *periodic)
    {
        auto result = InterpolateBatch(cone.MPI(), cone.Source().Communication(),
                                       {InterpolationInput{cone, entityKind, query, resolver, periodic}});
        return std::move(*result.front());
    }

}

namespace DNDS::Geom
{
    namespace
    {
        const std::vector<std::pair<AdjacencyDescriptor, MeshRelation>> &MeshRelations()
        {
            static const std::vector<std::pair<AdjacencyDescriptor, MeshRelation>> bindings{
                {Adj::Cell2Node, MeshRelation::CellNodes}, {Adj::Bnd2Node, MeshRelation::BoundaryNodes}, {Adj::Bnd2Cell, MeshRelation::BoundaryCells}, {Adj::Cell2Cell, MeshRelation::CellCells}, {Adj::Cell2CellFace, MeshRelation::CellFaceCells}, {Adj::Node2Cell, MeshRelation::NodeCells}, {Adj::Node2Bnd, MeshRelation::NodeBoundaries}, {Adj::Cell2Face, MeshRelation::CellFaces}, {Adj::Face2Node, MeshRelation::FaceNodes}, {Adj::Face2Cell, MeshRelation::FaceCells}, {Adj::Face2Bnd, MeshRelation::FaceBoundaries}, {Adj::Bnd2Face, MeshRelation::BoundaryFaces}, {Adj::Cell2Edge, MeshRelation::CellEdges}, {Adj::Edge2Node, MeshRelation::EdgeNodes}, {Adj::Edge2Cell, MeshRelation::EdgeCells}};
            return bindings;
        }
        MeshRelation QueryRelation(AdjacencyDescriptor kind)
        {
            for (auto binding : MeshRelations())
                if (binding.first == kind)
                    return binding.second;
            DNDS_check_throw_info(false, "no mesh facade relation for requested setup kind");
            return MeshRelation::Count;
        }
    }
    MeshAdjacencyRead::MeshAdjacencyRead(AdjacencyDescriptor kind, std::shared_ptr<MeshReadAccess> meshRead,
                                         EntitySpace source, EntitySpace target)
        : _source(std::move(source)), _target(std::move(target)),
          _sourceLease(_source._versions.Read()), _targetLease(_target._versions.Read()), _kind(kind)
    {
        DNDS_check_throw_info(meshRead, "mesh relation needs a retained scope");
        auto view = meshRead->HostView();
        const auto relation = QueryRelation(kind);
        DNDS_check_throw_info(view.HasRelation(relation), "mesh scope does not contain requested setup relation");
        _view = meshRead->_storage.relations[size_t(relation)];
        _state = view.RelationState(relation);
        auto hold = std::make_unique<MeshHold>(std::move(meshRead));
        DNDS_check_throw_info(hold->read->_nativeOwner, "mesh adjacency requires retained native storage metadata");
        const auto &rows = *hold->read->_nativeOwner->Snapshot(Runtime::Device::Host()).Live().relations[size_t(relation)];
        hold->ownedLayout = rows.owned.Layout();
        hold->ghostLayout = rows.ghost.Layout();
        _owned = std::move(hold);
        Validate();
    }
    MeshAdjacencyRead MeshAdjacencyRead::Current(UnstructuredMesh &mesh, AdjacencyDescriptor kind, MeshReadRequirements requirements)
    {
        auto read = std::make_shared<MeshReadAccess>(mesh.AcquireRead(requirements));
        return MeshAdjacencyRead(kind, std::move(read), mesh.Entities(kind.from), mesh.Entities(kind.to));
    }
    void AdjacencyRegistry::RegisterMesh(UnstructuredMesh &mesh, MeshReadRequirements requirements)
    {
        if (!_policyAgreed && _relations.empty() && !_communication)
            _communication = mesh.PreparationCommunication();
        std::shared_ptr<MeshReadAccess> read;
        ValidateCollectively([&]
                             {
            EntitySpace::CheckCommunicator(mesh.mpi.comm, _mpi.comm);
            read = std::make_shared<MeshReadAccess>(mesh.AcquireRead(requirements));
            DNDS_check_throw_info(_relations.empty(), "register the current mesh into an empty setup registry"); });
        ValidateCollectively([&]
                             {
            auto view = read->HostView();
            for (auto binding : MeshRelations())
                if (view.HasRelation(binding.second))
                    Register(MeshAdjacencyRead(binding.first, read, mesh.Entities(binding.first.from), mesh.Entities(binding.first.to)));
            if (mesh.HasNativeState())
                for (const auto &key : mesh.NativeRelationKeys())
                    if (!_relations.count(key))
                        Register(mesh.ReadNativeRelation(key)); });
    }
    RelationPeriodicBits::RelationPeriodicBits(const MeshAdjacencyRead &relation)
        : _source(relation.Source()), _target(relation.Target()), _kind(relation.Kind())
    {
        const auto *hold = dynamic_cast<const MeshAdjacencyRead::MeshHold *>(relation._owned.get());
        DNDS_check_throw_info(hold, "periodic companion requires a current-mesh relation scope");
        _meshRead = hold->read;
        DNDS_check_throw_info(_meshRead && _meshRead->HostView().IsPeriodic(), "periodic metadata needs a retained periodic mesh scope");
        const auto &storage = _meshRead->_storage;
        if (_kind == Adj::Cell2Node)
            _view = storage.cell2nodePbi;
        else if (_kind == Adj::Bnd2Node)
            _view = storage.bnd2nodePbi;
        else if (_kind == Adj::Face2Node)
            _view = storage.face2nodePbi;
        else if (_kind == Adj::Edge2Node)
            _view = storage.edge2nodePbi;
        else
            DNDS_check_throw_info(false, "requested relation has no node-periodic companion");
        Validate(relation);
    }
}
