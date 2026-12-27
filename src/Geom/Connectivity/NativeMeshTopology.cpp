#include "Geom/Connectivity/NativeMeshTopology.hpp"
#include "Geom/Connectivity/TopologySubEntityQuery.hpp"
#include "Geom/Setup/MeshPulls.hpp"
#include <limits>
#include "Geom/Connectivity/NativeMeshClosure.hpp"
#include "Geom/Connectivity/AdjacencyRegistry.hpp"
#include "Geom/Connectivity/NativePeriodicMatch.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "Geom/Interface/BoundaryCondition.hpp"
#include "DNDS/Runtime/Array/RowBuilder.hpp"
#include "DNDS/Core/OMP.hpp"
#include <set>

namespace DNDS::Geom
{
    namespace
    {
        namespace R = Runtime;
        using Array = R::Array<index>;

        Array BuildIndexRows(const std::vector<std::vector<index>> &rows, std::optional<size_t> width = {})
        {
            return R::BuildArrayRows<index>(rows.size(), [&](size_t row)
                                            { return rows[row].size(); }, [&](size_t row, auto output)
                                            { std::copy(rows[row].begin(), rows[row].end(), output.begin()); }, width, true);
        }

        Array BitRows(const R::Array<NodePeriodicBits> &values)
        {
            auto read = values.Read();
            std::vector<std::vector<index>> rows(values.RowCount());
            OMP::ForSetupRows(0, index(rows.size()), [&](index iRow)
                              {
                auto &output = rows[size_t(iRow)];
                output.reserve(read.View().RowSize(iRow));
                for (auto bits : read.BorrowRow(iRow))
                    output.push_back(uint8_t(bits)); });
            return BuildIndexRows(rows);
        }

        using detail::CanonicalRoleKey;
        using detail::Query;

        void AddIdentity(NativeOwnedMeshData &data, const EntitySpace &space, const std::map<EntityKind, index> &starts)
        {
            const auto found = starts.find(space.Kind());
            const index first = found == starts.end() ? 0 : found->second;
            DNDS_check_throw_info(first >= 0 && space.NumGlobal() <= std::numeric_limits<index>::max() - first,
                                  "generated native persistent IDs exceed high-water range");
            Array ids(R::RowLayout::Dense(size_t(space.NumOwned()), 1));
            {
                const auto numbering = space.ReadNumbering();
                auto write = ids.Write();
                const auto output = write.View();
                OMP::ForSetupRows(0, space.NumOwned(), [&](index iRow)
                                  { output(iRow, 0) = first + numbering.LocalToGlobal(iRow); });
            }
            data.spaces.emplace(space.Kind(), space);
            data.ids.emplace(space.Kind(), std::move(ids));
            data.identity.nextIds[space.Kind()] = first + space.NumGlobal();
        }

        // Detached refresh maps use CURRENT global row numbers. Persistent IDs
        // remain payload; no table is sized or addressed by an ID magnitude.
        struct RefreshMap
        {
            EntitySpace oldSpace, newSpace;
            Array oldToNew, newToOld;
        };

        R::Array<ElemInfo> Information(const R::Array<ElemInfo> &original, const std::vector<t_index> &zones)
        {
            R::Array<ElemInfo> result(R::RowLayout::Dense(original.RowCount(), 1));
            auto read = original.Read();
            auto write = result.Write();
            const auto input = read.View();
            const auto output = write.View();
            OMP::ForSetupRows(0, input.RowCount(), [&](index iRow)
                              {
                output(iRow, 0) = input(iRow, 0);
                output(iRow, 0).zone = zones[iRow]; });
            return result;
        }

        // Persistent ID matching uses canonical full-node/image keys. All
        // fresh and previous families share the node pull, key exchange,
        // reply exchange and number allocation, even on dislocated groups.
        struct RecoveryInput
        {
            MPIInfo mpi;
            const NativeOwnedMeshData &previous;
            NativeOwnedMeshData &data;
            EntitySpace space;
            std::optional<index> generatedFloor;
            std::map<EntityKind, RefreshMap> &refresh;
        };

        struct Recovery : Setup::MeshPulls
        {
            RecoveryInput &input;
            const NativeOwnedMeshData &previous;
            NativeOwnedMeshData &data;
            const EntitySpace &space, &old;
            const EntityKind kind;
            const MeshRelation coneSlot;
            std::optional<index> generatedFloor;
            std::vector<index> globals;
            Array fetched;
            std::vector<std::vector<index>> outbox, inbox;
            std::vector<index> ids, oldGlobals, newGlobals;
            index missing = 0;

            explicit Recovery(RecoveryInput &in)
                : MeshPulls(in.mpi), input(in), previous(in.previous), data(in.data), space(in.space),
                  old(in.previous.spaces.at(in.space.Kind())), kind(space.Kind()),
                  coneSlot(kind == EntityKind::Face ? MeshRelation::FaceNodes : MeshRelation::EdgeNodes),
                  generatedFloor(in.generatedFloor) {}

            std::string Describe() const
            {
                return std::to_string(int(kind)) + "/" + std::to_string(previous.identity.nextIds.at(kind)) +
                       "/" + std::to_string(generatedFloor.value_or(-1));
            }

            DNDS_LOCAL_OPERATOR void Nodes()
            {
                for (const auto *mesh : {&previous, static_cast<const NativeOwnedMeshData *>(&data)})
                {
                    const auto &cone = mesh->relations.at(size_t(coneSlot)).value();
                    auto read = cone.Read();
                    for (index row = 0; row < index(cone.RowCount()); ++row)
                        for (auto global : read.BorrowRow(row))
                            globals.push_back(global);
                }
                SortUnique(globals);
                Pull(Setup::PullSource(previous.spaces.at(EntityKind::Node)), globals, {{previous.ids.at(EntityKind::Node), fetched}});
            }

            DNDS_LOCAL_OPERATOR std::vector<std::vector<index>> IdentityKeys(const NativeOwnedMeshData &mesh) const
            {
                const auto &cone = mesh.relations.at(size_t(coneSlot)).value();
                const auto &information = kind == EntityKind::Face ? mesh.faceInfo.value() : mesh.edgeInfo.value();
                const auto &periodic = kind == EntityKind::Face ? mesh.faceNodesPbi : mesh.edgeNodesPbi;
                std::vector<std::vector<index>> keys;
                auto nodeIds = fetched.Read(), rows = cone.Read();
                auto info = information.Read();
                std::optional<R::Array<NodePeriodicBits>::ReadLease> bits;
                if (periodic)
                    bits.emplace(periodic->Read());
                DNDS_check_throw_info(information.RowCount() == cone.RowCount(), "native topology identity information extent mismatch");
                keys.resize(cone.RowCount());
                OMP::ForSetupRows(0, index(keys.size()), [&](index iRow)
                                  {
                    const auto row = size_t(iRow);
                    NativePeriodicNodes pattern;
                    pattern.reserve(rows.View().RowSize(row));
                    for (size_t slot = 0; slot < rows.View().RowSize(row); ++slot)
                    {
                        const auto global = rows.View()(row, slot);
                        const auto found = std::lower_bound(globals.begin(), globals.end(), global);
                        DNDS_check_throw_info(found != globals.end() && *found == global,
                                              "native topology identity fetch lost a node row");
                        pattern.emplace_back(nodeIds.View()(size_t(found - globals.begin()), 0),
                                             bits ? uint8_t(bits->View()(row, slot)) : 0);
                    }
                    // Same full-node/image equivalence as NativePeriodicFrame:
                    // orientation may change, and a uniform XOR frame is free.
                    keys[row] = CanonicalRoleKey(Elem::Element{info.View()(row, 0).getElemType()}, pattern, bool(periodic)); });
                return keys;
            }

            DNDS_LOCAL_OPERATOR void SendKeys()
            {
                auto oldKeys = IdentityKeys(previous);
                auto newKeys = IdentityKeys(data);
                globals.clear();
                fetched = {};
                outbox.resize(mpi.size);
                auto persistent = previous.ids.at(kind).Read();
                auto append = [&](const std::vector<std::vector<index>> &keys, const EntitySpace &family, bool isNew)
                {
                    for (size_t row = 0; row < keys.size(); ++row)
                    {
                        uint64_t hash = 1469598103934665603ULL;
                        // Routing uses the full-node part. Vertex roles remain
                        // in the exact key; sharing a hash server is harmless.
                        for (size_t slot = 0; slot < size_t(2 + 2 * keys[row][1]); ++slot)
                            hash = (hash ^ uint64_t(keys[row][slot])) * 1099511628211ULL;
                        auto &message = outbox[size_t(hash % uint64_t(mpi.size))];
                        message.insert(message.end(), {int(isNew), index(row), family.LocalToGlobal(index(row)),
                                                       isNew ? UnInitIndex : persistent.View()(row, 0), index(keys[row].size())});
                        message.insert(message.end(), keys[row].begin(), keys[row].end());
                    }
                };
                append(oldKeys, old, false);
                append(newKeys, space, true);
            }

            DNDS_LOCAL_OPERATOR void Match()
            {
                outbox.assign(mpi.size, {});
                struct Entry
                {
                    int rank;
                    index row, global, id;
                };
                std::map<std::vector<index>, Entry> oldByKey, newByKey;
                for (int peer = 0; peer < mpi.size; ++peer)
                {
                    const auto &message = inbox[peer];
                    for (size_t slot = 0; slot < message.size();)
                    {
                        DNDS_check_throw_info(message.size() - slot >= 5, "malformed native topology identity record");
                        const bool isNew = message[slot] == 1;
                        const index count = message[slot + 4];
                        DNDS_check_throw_info((message[slot] == 0 || isNew) && count >= 2 && size_t(count) <= message.size() - slot - 5,
                                              "malformed native topology identity key");
                        std::vector<index> key(message.data() + slot + 5, message.data() + slot + 5 + size_t(count));
                        DNDS_check_throw_info((isNew ? newByKey : oldByKey).emplace(std::move(key), Entry{peer, message[slot + 1], message[slot + 2], message[slot + 3]}).second,
                                              "duplicate canonical key in native topology refresh");
                        slot += 5 + size_t(count);
                    }
                }
                for (const auto &[key, fresh] : newByKey)
                {
                    const auto found = oldByKey.find(key);
                    const auto oldGlobal = found == oldByKey.end() ? UnInitIndex : found->second.global;
                    const auto id = found == oldByKey.end() || generatedFloor ? UnInitIndex : found->second.id;
                    auto &reply = outbox[size_t(fresh.rank)];
                    reply.insert(reply.end(), {1, fresh.row, id, oldGlobal});
                }
                for (const auto &[key, prior] : oldByKey)
                {
                    const auto found = newByKey.find(key);
                    auto &reply = outbox[size_t(prior.rank)];
                    reply.insert(reply.end(), {0, prior.row, found == newByKey.end() ? UnInitIndex : found->second.global, 0});
                }
                inbox.clear();
            }

            DNDS_LOCAL_OPERATOR void Receive()
            {
                ids.assign(size_t(space.NumOwned()), UnInitIndex);
                oldGlobals.assign(ids.size(), UnInitIndex);
                newGlobals.assign(size_t(old.NumOwned()), UnInitIndex);
                std::vector<bool> seenOld(newGlobals.size()), seenNew(ids.size());
                for (int peer = 0; peer < mpi.size; ++peer)
                {
                    const auto &message = inbox[peer];
                    DNDS_check_throw_info(message.size() % 4 == 0, "malformed native topology identity reply");
                    for (size_t slot = 0; slot < message.size(); slot += 4)
                    {
                        const auto row = message[slot + 1];
                        auto &seen = message[slot] == 1 ? seenNew : seenOld;
                        DNDS_check_throw_info(row >= 0 && size_t(row) < seen.size() && !seen[size_t(row)], "invalid native topology identity reply row");
                        seen[size_t(row)] = true;
                        if (message[slot] == 1)
                        {
                            ids[size_t(row)] = message[slot + 2];
                            oldGlobals[size_t(row)] = message[slot + 3];
                        }
                        else
                            newGlobals[size_t(row)] = message[slot + 2];
                    }
                }
                DNDS_check_throw_info(std::all_of(seenOld.begin(), seenOld.end(), [](bool value)
                                                  { return value; }) &&
                                          std::all_of(seenNew.begin(), seenNew.end(), [](bool value)
                                                      { return value; }),
                                      "incomplete native topology identity replies");
                missing = std::count(ids.begin(), ids.end(), UnInitIndex);
                inbox.clear();
            }

            DNDS_LOCAL_OPERATOR void Publish(const std::vector<index> &counts, size_t stride)
            {
                index prefix = 0, total = 0;
                for (int peer = 0; peer < mpi.size; ++peer)
                {
                    if (peer == mpi.rank)
                        prefix = total;
                    total = CheckedSize::Add(total, counts.at(size_t(controlRanks[peer]) * stride + slot));
                }
                const index first = generatedFloor.value_or(previous.identity.nextIds.at(kind));
                DNDS_check_throw_info(total <= std::numeric_limits<index>::max() - first, "refreshed native persistent IDs exceed high-water range");
                index next = first + prefix;
                for (auto &id : ids)
                    if (id == UnInitIndex)
                        id = next++;
                Array idRows(R::RowLayout::Dense(ids.size(), 1));
                {
                    auto write = idRows.Write();
                    const auto output = write.View();
                    OMP::ForSetupRows(0, index(ids.size()), [&](index row)
                                      { output(row, 0) = ids[size_t(row)]; });
                }
                data.ids[kind] = std::move(idRows);
                data.identity.nextIds[kind] = first + total;
                Array forward(R::RowLayout::Dense(newGlobals.size(), 1));
                Array reverse(R::RowLayout::Dense(oldGlobals.size(), 1));
                {
                    auto forwardWrite = forward.Write();
                    auto reverseWrite = reverse.Write();
                    const auto forwardView = forwardWrite.View();
                    const auto reverseView = reverseWrite.View();
                    OMP::ForSetupRows(0, index(newGlobals.size()), [&](index row)
                                      { forwardView(row, 0) = newGlobals[size_t(row)]; });
                    OMP::ForSetupRows(0, index(oldGlobals.size()), [&](index row)
                                      { reverseView(row, 0) = oldGlobals[size_t(row)]; });
                }
                data.spaces.emplace(kind, space);
                input.refresh.emplace(kind, RefreshMap{old, space, std::move(forward), std::move(reverse)});
            }
        };

        void Recover(const MPIInfo &control, const std::shared_ptr<R::CommunicationContext> &context,
                     std::vector<std::optional<RecoveryInput>> &inputs)
        {
            Setup::MeshGroup<Recovery> batch(control, context, inputs);
            Setup::RunMeshPulls<&Recovery::Nodes>(batch);
            using Messages = Setup::MeshRecords<Recovery, Setup::PeerMessage>;
            using Keys = Setup::MeshPhase<&Recovery::SendKeys, Messages>;
            using Replies = Setup::MeshPhase<&Recovery::Match, Messages, &Recovery::Receive>;
            Setup::RunMeshPhases<Keys, Replies>(batch);

            // Slot-major prefix sums must follow each mesh's rank order.
            std::vector<index> local, counts;
            MPI::LocalStage(control, [&]
                            {
                local.resize(inputs.size());
                counts.resize(CheckedSize::Multiply(inputs.size(),size_t(control.size)));
                for(Recovery &m : batch.members) local[m.slot]=m.missing; });
            MPI::Allgather(local.data(), int(local.size()), DNDS_MPI_INDEX, counts.data(), int(local.size()), DNDS_MPI_INDEX, control.comm);
            MPI::LocalStage(control, [&]
                            {
                for(Recovery &m : batch.members) m.Publish(counts,inputs.size()); });
        }

        /// One detached owned candidate per mesh. Communication lives in
        /// BuildBatch and the typed providers. No phase mutates a published
        /// source, even when a later family or a companion fails validation.
        struct Topology : Setup::MeshPulls
        {
            NativeOwnedMeshData data, previous;
            const bool buildFaces, buildEdges;
            std::map<EntityKind, index> generatedIdStarts;
            std::map<EntityKind, RefreshMap> refresh;
            std::set<AdjacencyDescriptor> regenerated;

            std::optional<MeshAdjacencyRead> cone;
            std::optional<R::ArrayPair<ElemInfo>::ReadLease> metadata;
            std::optional<RelationPeriodicBits> periodic;
            OwnershipResolverMulti owner;
            std::array<SubEntityQueryPbi, 2> queries;
            std::array<std::optional<NativeInterpolation>, 2> families;
            std::array<std::optional<MeshAdjacency>, 2> inverse;
            std::vector<t_index> zones;
            std::vector<index> remote;
            Array physical, remotePhysical, candidateFaces, candidateNodes, candidateTypes, boundaryFaces;
            std::optional<Array> candidateBits, candidateFaceFrames;
            std::vector<std::vector<index>> outbox, inbox;

            explicit Topology(NativeMeshTopology::Input &in)
                : MeshPulls(in.mpi), data(std::move(in.owned)), buildFaces(in.faces), buildEdges(in.edges),
                  generatedIdStarts(std::move(in.generatedIdStarts)) {}

            std::string Describe() const
            {
                for (const auto &[kind, space] : data.spaces)
                    DNDS_check_throw_info(space.ChecksCollectivePreflight() ==
                                              (!data.communication || data.communication->ChecksCollectivePreflight()),
                                          "owned topology entity preparation policy differs from its pipeline");
                DNDS_check_throw_info(data.dimension >= 2 && data.dimension <= 3, "native topology construction requires dimension two or three");
                DNDS_check_throw_info(!buildEdges || data.dimension == 3, "native edge completion currently requires three dimensions");
                std::array<index, 2> idStarts{-1, -1};
                for (const auto &[kind, first] : generatedIdStarts)
                {
                    DNDS_check_throw_info(first >= 0 && ((kind == EntityKind::Face && buildFaces) || (kind == EntityKind::Edge && buildEdges)),
                                          "generated ID floor requires a requested target family");
                    DNDS_check_throw_info(!data.identity.nextIds.count(kind) || first >= data.identity.nextIds.at(kind),
                                          "explicit topology ID floor would reuse a previous ID");
                    idStarts[kind == EntityKind::Face ? 0 : 1] = first;
                }
                std::string result = std::to_string(data.dimension) + "/" + std::to_string(buildFaces) +
                                     std::to_string(buildEdges) + std::to_string(data.periodic) +
                                     std::to_string(!data.communication || data.communication->ChecksCollectivePreflight()) + "/" +
                                     std::to_string(idStarts[0]) + "/" + std::to_string(idStarts[1]);
                for (const auto &[kind, space] : data.spaces)
                    result += "/s" + std::to_string(int(kind));
                for (const auto &[key, values] : data.namedRelations)
                    result += "/r" + key.Signature();
                if (data.provenance)
                    result += "/p" + data.provenance->Signature();
                return result;
            }

            DNDS_LOCAL_OPERATOR void Detach()
            {
                previous = data;
                for (auto kind : {EntityKind::Face, EntityKind::Edge})
                {
                    if (!(kind == EntityKind::Face ? buildFaces : buildEdges) || !data.spaces.count(kind))
                        continue;
                    data.spaces.erase(kind);
                    data.ids.erase(kind);
                    const auto slots = kind == EntityKind::Face
                                           ? std::vector<MeshRelation>{MeshRelation::CellFaces, MeshRelation::FaceNodes, MeshRelation::FaceCells,
                                                                       MeshRelation::FaceBoundaries, MeshRelation::BoundaryFaces, MeshRelation::CellFaceCells}
                                           : std::vector<MeshRelation>{MeshRelation::CellEdges, MeshRelation::EdgeNodes, MeshRelation::EdgeCells};
                    for (auto slot : slots)
                        data.relations[size_t(slot)].reset();
                    if (kind == EntityKind::Face)
                    {
                        data.faceInfo.reset();
                        data.cellFacesPbi.reset();
                        data.faceNodesPbi.reset();
                    }
                    else
                    {
                        data.edgeInfo.reset();
                        data.cellEdgesPbi.reset();
                        data.edgeNodesPbi.reset();
                    }
                }
                // Reinsert affected named rows after exact source/target remapping.
                for (auto item = data.namedRelations.begin(); item != data.namedRelations.end();)
                {
                    const auto path = item->first.Path();
                    if ((buildFaces && std::find(path.begin(), path.end(), EntityKind::Face) != path.end()) ||
                        (buildEdges && std::find(path.begin(), path.end(), EntityKind::Edge) != path.end()))
                        item = data.namedRelations.erase(item);
                    else
                        ++item;
                }
            }

            DNDS_LOCAL_OPERATOR void DescribeFamilies(NativeCellClosure &closure,
                                                      std::vector<std::optional<AdjacencyRegistry::InterpolationInput>> &requests)
            {
                cone.emplace(closure.cellNodes.Read());
                metadata.emplace(closure.cellInfo.ReadCombined());
                if (closure.cellNodesPbi)
                    periodic.emplace(*cone, closure.cellNodesPbi->owned, closure.cellNodesPbi->ghost);
                owner = [rank = mpi.rank](const std::vector<index> &, const std::vector<MPI_int> &ranks, index)
                { return OwnershipDecision{*std::min_element(ranks.begin(), ranks.end()) == rank, {}}; };
                for (size_t i = 0; i < 2; ++i)
                {
                    if (!(i ? buildEdges : buildFaces))
                        continue;
                    const auto *bits = periodic ? &*periodic : nullptr;
                    queries[i] = Query(metadata->View(), *cone, i != 0, bits);
                    requests[2 * slot + i].emplace(AdjacencyRegistry::InterpolationInput{*cone,
                                                                                         i ? EntityKind::Edge : EntityKind::Face, queries[i], owner, bits});
                }
            }

            DNDS_LOCAL_OPERATOR void RequestFaces()
            {
                if (!buildFaces)
                    return;
                const auto &faces = families[0].value();
                const Setup::PullSource faceRows(faces.entities);
                const auto &faceNumbering = faceRows.numbering;
                const auto &boundaries = data.spaces.at(EntityKind::Bnd);
                const auto &cells = data.spaces.at(EntityKind::Cell);
                const auto cellTypes = metadata->View();
                auto support = inverse[0]->Read();
                auto occurrences = faces.entity2parent.Read();
                zones.resize(size_t(faces.entities.NumOwned()));
                DNDS_check_throw_info(occurrences.State() == Adj_PointToGlobal && support.State() == Adj_PointToGlobal,
                                      "native face incidence requires global construction rows");
                physical = Array(R::RowLayout::Dense(size_t(faces.entities.NumOwned()), 2));
                auto write = physical.Write();
                const auto output = write.View<R::FixedRows<2, 2>>();
                const auto occurrenceRows = occurrences.View(), supportRows = support.View();
                OMP::ForSetupRows(0, faces.entities.NumOwned(), [&](index face)
                                  {
                    const auto parents = occurrenceRows[face], complete = supportRows[face];
                    DNDS_check_throw_info(parents.size() >= 1 && parents.size() <= 2,
                                          "native face has missing or nonmanifold parent incidences");
                    const auto first = parents[0], second = parents.size() == 2 ? parents[1] : first;
                    const index uniqueCount = parents.size() == 2 && first != second ? 2 : 1;
                    DNDS_check_throw_info((data.periodic || parents.size() == uniqueCount) &&
                                              complete.size() == uniqueCount && complete[0] == std::min(first, second) &&
                                              (uniqueCount == 1 || complete[1] == std::max(first, second)),
                                          "native face has missing, repeated or nonmanifold parent incidences");
                    zones[size_t(face)] = parents.size() == 1 ? BC_ID_NULL : BC_ID_INTERNAL;
                    output(face, 0) = first;
                    output(face, 1) = parents.size() == 1 ? UnInitIndex : second; });

                // The parent pull is indexed by boundary occurrence, so the
                // same parent can be requested in several positions.
                std::vector<index> requests(size_t(boundaries.NumOwned()));
                Array types(R::RowLayout::Dense(size_t(cells.NumOwned()), 1));
                {
                    auto write = types.Write();
                    OMP::ForSetupRows(0, cells.NumOwned(), [&](index cell)
                                      { write.View()(size_t(cell), 0) = cellTypes(size_t(cell), 0).type; });
                    auto boundaryCells = data.relations[size_t(MeshRelation::BoundaryCells)]->Read();
                    OMP::ForSetupRows(0, boundaries.NumOwned(), [&](index boundary)
                                      {
                        DNDS_check_throw_info(boundaryCells.View().RowSize(size_t(boundary)) == 2,
                                              "native topology boundary must have two physical slots");
                        const auto cell = boundaryCells.View()(size_t(boundary), 0);
                        requests[size_t(boundary)]=cell; });
                }
                std::vector<Field> fields{{faces.parent2entity.Owned(), candidateFaces},
                                          {data.relations.at(size_t(MeshRelation::CellNodes)).value(), candidateNodes},
                                          {types, candidateTypes}};
                if (data.periodic)
                {
                    fields.push_back({BitRows(data.cellNodesPbi.value()), candidateBits.emplace()});
                    fields.push_back({BitRows(faces.parent2entityPbi.value()), candidateFaceFrames.emplace()});
                }
                Pull(Setup::PullSource(cells), requests, std::move(fields));

                // Face-to-cell pairs are already authoritative. Their remote
                // rows can travel with the boundary-parent requests.
                auto parentFaces = faces.parent2entity.Read();
                const auto parentRows = parentFaces.View();
                DNDS_check_throw_info(parentFaces.State() == Adj_PointToGlobal,
                                      "native neighbor construction requires global face rows");
                std::vector<index> counts(size_t(parentFaces.NumOwned()));
                OMP::ForSetupRows(0, parentFaces.NumOwned(), [&](index cell)
                                  {
                    index count = 0;
                    for (auto face : parentRows[cell])
                        count += faceNumbering.OwnerRow(face).first != mpi.rank;
                    counts[size_t(cell)] = count; });
                std::vector<index> starts(size_t(parentFaces.NumOwned()) + 1);
                const index total = OMP::ExclusivePrefixRows(
                    parentFaces.NumOwned(),
                    [&](index cell)
                    { return counts[size_t(cell)]; },
                    [&](index cell, index offset)
                    { starts[size_t(cell)] = offset; });
                remote.resize(size_t(total));
                OMP::ForSetupRows(0, parentFaces.NumOwned(), [&](index cell)
                                  {
                    index output = starts[size_t(cell)];
                    for (auto face : parentRows[cell])
                        if (faceNumbering.OwnerRow(face).first != mpi.rank)
                            remote[size_t(output++)] = face; });
                std::sort(remote.begin(), remote.end());
                remote.erase(std::unique(remote.begin(), remote.end()), remote.end());
                Pull(faceRows, remote, {{physical, remotePhysical}});
            }

            DNDS_LOCAL_OPERATOR void MatchBoundaries()
            {
                outbox.resize(size_t(mpi.size));
                if (!buildFaces)
                    return;
                const auto &faces = families[0].value();
                const auto faceNumbering = faces.entities.ReadNumbering();
                const auto &boundaries = data.spaces.at(EntityKind::Bnd);
                const auto boundaryNumbering = boundaries.ReadNumbering();
                const auto nBoundary = boundaries.NumOwned();
                boundaryFaces = Array(R::RowLayout::Dense(size_t(nBoundary), 1));
                struct BoundaryAssignment
                {
                    int owner = -1;
                    std::array<index, 5> payload{};
                };
                std::vector<BoundaryAssignment> boundaryAssignments(static_cast<size_t>(nBoundary));
                auto foundFaces = candidateFaces.Read(), foundNodes = candidateNodes.Read(), foundTypes = candidateTypes.Read();
                auto boundaryNodes = data.relations[size_t(MeshRelation::BoundaryNodes)]->Read();
                auto boundaryCells = data.relations[size_t(MeshRelation::BoundaryCells)]->Read();
                auto boundaryInfo = data.bndInfo->Read();
                auto boundaryOutput = boundaryFaces.Write();
                const auto boundaryFace = boundaryOutput.View<R::FixedRows<1, 1>>();
                std::optional<R::Array<index>::ReadLease> parentBits, parentFaceFrames;
                std::optional<R::Array<NodePeriodicBits>::ReadLease> boundaryBits;
                if (data.periodic)
                {
                    parentBits.emplace(candidateBits->Read());
                    parentFaceFrames.emplace(candidateFaceFrames->Read());
                    boundaryBits.emplace(data.bndNodesPbi->Read());
                }
                OMP::ForSetupRows(0, nBoundary, [&](index boundary)
                                  {
                    const auto b = size_t(boundary);
                    const auto raw = foundNodes.BorrowRow(b);
                    std::vector<index> parent(raw.begin(), raw.end());
                    const auto rawBoundary = boundaryNodes.BorrowRow(b);
                    NativePeriodicNodes expectedImages;
                    for (size_t slot = 0; slot < rawBoundary.size(); ++slot)
                        expectedImages.emplace_back(rawBoundary[slot], boundaryBits ? uint8_t(boundaryBits->View()(b, slot)) : 0);
                    Elem::Element element{static_cast<Elem::ElemType>(foundTypes.View()(b, 0))};
                    index match = UnInitIndex;
                    index matchFrame = 0;
                    for (t_index slot = 0; slot < element.GetNumFaces(); ++slot)
                    {
                        const auto face = element.ObtainFace(slot);
                        if (face.type != boundaryInfo.View()(b, 0).type) continue;
                        std::vector<index> actual(size_t(face.GetNumNodes()));
                        element.ExtractFaceNodes(slot, parent, actual);
                        std::vector<index> frameValues(parent.size(), 0), faceFrames(actual.size());
                        if (parentBits)
                            for (size_t i = 0; i < frameValues.size(); ++i) frameValues[i] = parentBits->View()(b, i);
                        element.ExtractFaceNodes(slot, frameValues, faceFrames);
                        NativePeriodicNodes actualImages;
                        for (size_t i = 0; i < actual.size(); ++i) actualImages.emplace_back(actual[i], uint8_t(faceFrames[i]));
                        auto delta = NativePeriodicFrame(std::move(actualImages), expectedImages);
                        if (delta && *delta == 0)
                        {
                            DNDS_check_throw_info(match == UnInitIndex, "boundary matches multiple element faces");
                            match = foundFaces.View()(b, size_t(slot));
                            if (parentFaceFrames) matchFrame = parentFaceFrames->View()(b, size_t(slot));
                        }
                    }
                    DNDS_check_throw_info(match != UnInitIndex && (FaceIDIsExternalBC(boundaryInfo.View()(b, 0).zone) ||
                                                                   (data.periodic && FaceIDIsPeriodic(boundaryInfo.View()(b, 0).zone))),
                                          "boundary does not match a physical element face in its frame");
                    boundaryFace(boundary, 0) = match;
                    auto &assignment = boundaryAssignments[b];
                    const auto [ownerRank, ownerRow] = faceNumbering.OwnerRow(match);
                    assignment.owner = ownerRank;
                    assignment.payload = {ownerRow,
                                          boundaryNumbering.LocalToGlobal(boundary),
                                          boundaryInfo.View()(b, 0).zone,
                                          boundaryCells.View()(b, 0), matchFrame}; });
                for (const auto &assignment : boundaryAssignments)
                {
                    DNDS_assert(assignment.owner >= 0 && assignment.owner < mpi.size);
                    auto &message = outbox[size_t(assignment.owner)];
                    message.insert(message.end(), assignment.payload.begin(), assignment.payload.end());
                }
                candidateFaces = {};
                candidateNodes = {};
                candidateTypes = {};
                candidateBits.reset();
                candidateFaceFrames.reset();
            }

            DNDS_LOCAL_OPERATOR void InstallFaces()
            {
                const auto &faces = families[0].value();
                const auto &cells = data.spaces.at(EntityKind::Cell);
                const auto faceNumbering = faces.entities.ReadNumbering();
                const auto cellNumbering = cells.ReadNumbering();
                const auto boundaryNumbering = data.spaces.at(EntityKind::Bnd).ReadNumbering();
                const auto physicalRead = physical.Read(), remoteRead = remotePhysical.Read();
                const auto faceCells = physicalRead.View<R::FixedRows<2, 2>>();
                Array faceBoundaries(R::RowLayout::Dense(size_t(faces.entities.NumOwned()), 1));
                {
                    struct Assignment
                    {
                        index face, boundary, cell, frame;
                        t_index zone;
                    };
                    std::vector<Assignment> labels;
                    auto faceOutput = faceBoundaries.Write();
                    const auto faceBoundary = faceOutput.View<R::FixedRows<1, 1>>();
                    OMP::ForSetupRows(0, faces.entities.NumOwned(), [&](index face)
                                      { faceBoundary(face, 0) = UnInitIndex; });
                    for (int peer = 0; peer < mpi.size; ++peer)
                    {
                        DNDS_check_throw_info(inbox[peer].size() % 5 == 0, "malformed native face-boundary assignment");
                        for (size_t slot = 0; slot < inbox[peer].size(); slot += 5)
                        {
                            const auto face = inbox[peer][slot], boundary = inbox[peer][slot + 1], zone = inbox[peer][slot + 2];
                            DNDS_check_throw_info(face >= 0 && face < faces.entities.NumOwned() &&
                                                      boundaryNumbering.OwnerRow(boundary).first == peer && zone >= BC_ID_PERIODIC_3_DONOR && zone <= std::numeric_limits<t_index>::max(),
                                                  "invalid native face-boundary owner or zone");
                            labels.push_back({face, boundary, inbox[peer][slot + 3], inbox[peer][slot + 4], t_index(zone)});
                        }
                    }
                    std::sort(labels.begin(), labels.end(), [](const Assignment &a, const Assignment &b)
                              { return a.face < b.face; });
                    for (auto first = labels.begin(); first != labels.end();)
                    {
                        const auto face = first->face;
                        auto end = std::find_if(first + 1, labels.end(), [&](const Assignment &entry)
                                                { return entry.face != face; });
                        const Assignment *selected = nullptr;
                        if (FaceIDIsPeriodic(first->zone))
                        {
                            DNDS_check_throw_info(end - first == 2 && faceCells[face][1] != UnInitIndex &&
                                                      std::abs(int(first[0].zone) - int(first[1].zone)) == 3 &&
                                                      FaceIDIsPeriodic(first[1].zone) && first[0].frame != first[1].frame,
                                                  "periodic face requires one complementary main/donor boundary pair");
                            for (auto entry = first; entry != end; ++entry)
                                if (entry->cell == faceCells[face][0] && entry->frame == 0)
                                    selected = &*entry;
                            DNDS_check_throw_info(selected, "periodic boundary pair lacks the ordered face reference side");
                        }
                        else
                        {
                            DNDS_check_throw_info(end - first == 1 && FaceIDIsExternalBC(first->zone) && faceCells[face][1] == UnInitIndex,
                                                  "boundary face is internal or has duplicate boundary assignments");
                            selected = &*first;
                        }
                        faceBoundary(face, 0) = selected->boundary;
                        zones[face] = selected->zone;
                        first = end;
                    }
                }
                auto parentFaces = faces.parent2entity.Read();
                const auto parentRows = parentFaces.View();
                const auto physicalRows = physicalRead.View(), otherRows = remoteRead.View();
                auto neighbors = R::BuildArrayRows<index>(size_t(cells.NumOwned()), [&](size_t cell)
                                                          { return parentRows.RowSize(index(cell)); }, [&](size_t cell, auto cellNeighbors)
                                                          {
                    const auto global = cellNumbering.LocalToGlobal(index(cell));
                    const auto facesOfCell = parentRows[index(cell)];
                    for (index slot = 0; slot < facesOfCell.size(); ++slot)
                    {
                        const auto face=facesOfCell[slot];
                        const auto local=faceNumbering.GlobalToLocal(face);
                        const auto found=local ? remote.end() : std::lower_bound(remote.begin(),remote.end(),face);
                        DNDS_check_throw_info(local || (found!=remote.end() && *found==face),
                                              "owned cell face missing from native local closure");
                        const auto pair=local ? physicalRows[*local] : otherRows[index(found-remote.begin())];
                DNDS_check_throw_info(pair.size() == 2, "native physical face must have two parent slots");
                        DNDS_check_throw_info(pair[0] == global || pair[1] == global, "native physical face omits its parent cell");
                        cellNeighbors[slot] = pair[0] == global ? pair[1] : pair[0];
                    } }, {}, true);
                data.relations[size_t(MeshRelation::CellFaces)] = faces.parent2entity.Owned();
                data.relations[size_t(MeshRelation::FaceNodes)] = faces.entity2node.Owned();
                data.relations[size_t(MeshRelation::FaceCells)] = physical;
                data.relations[size_t(MeshRelation::FaceBoundaries)] = std::move(faceBoundaries);
                data.relations[size_t(MeshRelation::BoundaryFaces)] = std::move(boundaryFaces);
                data.relations[size_t(MeshRelation::CellFaceCells)] = std::move(neighbors);
                data.namedRelations.emplace(inverse[0]->Kind(), inverse[0]->Owned());
                data.faceInfo = Information(faces.entityElemInfo, zones);
                if (data.periodic)
                {
                    data.cellFacesPbi = *faces.parent2entityPbi;
                    data.faceNodesPbi = *faces.entity2nodePbi;
                }
                data.requirements.faces = true;
                data.requirements.cellFaceNeighbors = true;
                data.requirements.allFaceCellsLocal = true;
                regenerated.insert(inverse[0]->Kind());
                inbox.clear();
                remotePhysical = {};
                remote.clear();
            }

            DNDS_LOCAL_OPERATOR void InstallEdges()
            {
                const auto &edges = families[1].value();
                data.relations[size_t(MeshRelation::CellEdges)] = edges.parent2entity.Owned();
                data.relations[size_t(MeshRelation::EdgeNodes)] = edges.entity2node.Owned();
                data.relations[size_t(MeshRelation::EdgeCells)] = inverse[1]->Owned();
                data.namedRelations.emplace(inverse[1]->Kind(), inverse[1]->Owned());
                data.edgeInfo = Information(edges.entityElemInfo, std::vector<t_index>(size_t(edges.entities.NumOwned()), BC_ID_INTERNAL));
                if (data.periodic)
                {
                    data.cellEdgesPbi = *edges.parent2entityPbi;
                    data.edgeNodesPbi = *edges.entity2nodePbi;
                }
                data.requirements.edges = true;
                regenerated.insert(inverse[1]->Kind());
            }

            DNDS_LOCAL_OPERATOR void Install(std::vector<std::optional<RecoveryInput>> &requests)
            {
                if (buildFaces)
                    InstallFaces();
                if (buildEdges)
                    InstallEdges();
                for (size_t i = 0; i < 2; ++i)
                    if (families[i])
                    {
                        const auto &space = families[i]->entities;
                        const auto kind = space.Kind();
                        if (previous.spaces.count(kind))
                        {
                            std::optional<index> floor;
                            if (generatedIdStarts.count(kind))
                                floor = generatedIdStarts.at(kind);
                            requests[2 * slot + i].emplace(RecoveryInput{mpi, previous, data, space, floor, refresh});
                        }
                        else
                            AddIdentity(data, space, generatedIdStarts);
                        families[i].reset();
                        inverse[i].reset();
                    }
            }

            // Every refreshed named payload has two possible dependencies.
            // First relocate complete source rows, then translate any target
            // references inside those rows. Provenance uses the first only.
            struct Target
            {
                Array &values;
                const RefreshMap &mapping;
                bool sortedUnique;
                std::vector<index> globals;
                Array fetched;
            };
            std::vector<Target> targets;

            DNDS_LOCAL_OPERATOR void SourceRows(Array &values, const RefreshMap &mapping)
            {
                std::vector<index> globals;
                auto read = mapping.newToOld.Read();
                for (size_t row = 0; row < mapping.newToOld.RowCount(); ++row)
                {
                    const auto global = read.View()(row, 0);
                    DNDS_check_throw_info(global != UnInitIndex, "new topology rows have no inferable named-relation or ancestry payload");
                    globals.push_back(global);
                }
                Pull(Setup::PullSource(mapping.oldSpace), globals, {{values, values}});
            }

            DNDS_LOCAL_OPERATOR void Sources()
            {
                for (const auto &entry : previous.namedRelations)
                {
                    const auto &key = entry.first;
                    const auto &original = entry.second;
                    if (data.namedRelations.count(key) || regenerated.count(key))
                        continue;
                    // An explicit fixed-slot alias means the current physical facade
                    // relation, whose first-parent orientation may have changed.
                    // Regenerate these aliases instead of preserving an obsolete frame.
                    bool fixedAlias = false;
                    {
                        for (const auto &[alias, slot] : std::initializer_list<std::pair<AdjacencyDescriptor, MeshRelation>>{
                                 {Adj::Cell2Face, MeshRelation::CellFaces}, {Adj::Face2Node, MeshRelation::FaceNodes}, {Adj::Face2Cell, MeshRelation::FaceCells}, {Adj::Face2Bnd, MeshRelation::FaceBoundaries}, {Adj::Bnd2Face, MeshRelation::BoundaryFaces}, {Adj::Cell2CellFace, MeshRelation::CellFaceCells}, {Adj::Cell2Edge, MeshRelation::CellEdges}, {Adj::Edge2Node, MeshRelation::EdgeNodes}, {Adj::Edge2Cell, MeshRelation::EdgeCells}})
                            if (key == alias && data.relations[size_t(slot)])
                            {
                                data.namedRelations.emplace(key, *data.relations[size_t(slot)]);
                                fixedAlias = true;
                                break;
                            }
                    }
                    if (fixedAlias)
                        continue;
                    const auto path = key.Path();
                    {
                        for (auto kind : {EntityKind::Face, EntityKind::Edge})
                        {
                            if (refresh.count(kind) && key.from != kind && key.to != kind &&
                                std::find(path.begin(), path.end(), kind) != path.end())
                            {
                                auto read = refresh.at(kind).oldToNew.Read();
                                for (size_t row = 0; row < refresh.at(kind).oldToNew.RowCount(); ++row)
                                    DNDS_check_throw_info(read.View()(row, 0) != UnInitIndex,
                                                          "named relation through a removed topology key cannot be inferred");
                                auto reverse = refresh.at(kind).newToOld.Read();
                                for (size_t row = 0; row < refresh.at(kind).newToOld.RowCount(); ++row)
                                    DNDS_check_throw_info(reverse.View()(row, 0) != UnInitIndex,
                                                          "named relation through an added topology key cannot be inferred");
                            }
                        }
                    }
                    auto &values = data.namedRelations.emplace(key, original).first->second;
                    if (refresh.count(key.from))
                        SourceRows(values, refresh.at(key.from));
                    if (refresh.count(key.to))
                        targets.push_back({values, refresh.at(key.to), key.order == RelationOrder::SortedUnique, {}, {}});
                }
                if (data.provenance)
                    for (auto &[kind, values] : data.provenance->sourceIds)
                        if (refresh.count(kind))
                            SourceRows(values, refresh.at(kind));
            }

            DNDS_LOCAL_OPERATOR void Targets()
            {
                for (auto &target : targets)
                {
                    auto &globals = target.globals;
                    const auto &values = target.values;
                    auto read = values.Read();
                    for (size_t row = 0; row < values.RowCount(); ++row)
                        for (auto global : read.BorrowRow(row))
                            if (global != UnInitIndex)
                                globals.push_back(global);
                    std::sort(globals.begin(), globals.end());
                    globals.erase(std::unique(globals.begin(), globals.end()), globals.end());
                    Pull(Setup::PullSource(target.mapping.oldSpace), globals, {{target.mapping.oldToNew, target.fetched}});
                }
            }

            DNDS_LOCAL_OPERATOR void Translate()
            {
                for (auto &item : targets)
                {
                    const auto &values = item.values;
                    const auto &globals = item.globals;
                    const auto &fetched = item.fetched;
                    const bool sortedUnique = item.sortedUnique;
                    std::vector<std::vector<index>> rows;
                    auto read = fetched.Read();
                    auto original = values.Read();
                    rows.resize(values.RowCount());
                    OMP::ForSetupRows(0, index(rows.size()), [&](index iRow)
                                      {
                        const auto row = size_t(iRow);
                        for (auto global : original.BorrowRow(row))
                        {
                            if (global == UnInitIndex)
                            {
                                rows[row].push_back(global);
                                continue;
                            }
                            const auto found = std::lower_bound(globals.begin(), globals.end(), global);
                            DNDS_check_throw_info(found != globals.end() && *found == global,
                                                  "named relation target fetch lost a topology row");
                            const auto target = read.View()(size_t(found - globals.begin()), 0);
                            DNDS_check_throw_info(target != UnInitIndex, "named relation references a removed topology key");
                            rows[row].push_back(target);
                        }
                        if (sortedUnique)
                        {
                            std::sort(rows[row].begin(), rows[row].end());
                            rows[row].erase(std::unique(rows[row].begin(), rows[row].end()), rows[row].end());
                        } });
                    item.values = BuildIndexRows(rows);
                }
            }
        };

        using Batch = Setup::MeshGroup<Topology>;
        using Registry = AdjacencyRegistry;

        // Each mesh may request neither, one, or both generated families.
        // Keep both the cone and the metadata pinned across enumeration.
        void Generate(Batch &batch, const std::vector<std::optional<NativeMeshTopology::Input>> &inputs)
        {
            const auto &control = batch.control;
            std::vector<std::optional<CellClosureInput>> sources;
            MPI::LocalStage(control, [&]
                            {
                sources.resize(inputs.size());
                for(Topology &mesh : batch.members)
                {
                    mesh.Detach();
                    sources[mesh.slot].emplace(CellClosureInput{mesh.data,mesh.mpi});
                } });
            auto closures = BuildNativeCellClosures(control, batch.Context(), sources);
            std::vector<std::optional<Registry::InterpolationInput>> families;
            MPI::LocalStage(control, [&]
                            {
                families.resize(2*inputs.size());
                for(Topology &mesh : batch.members) mesh.DescribeFamilies(closures[mesh.slot].value(),families); });
            auto generated = Registry::InterpolateBatch(control, batch.context, families);
            std::vector<std::optional<Registry::InverseInput>> inverses;
            std::vector<std::optional<MeshAdjacencyRead>> reads;
            MPI::LocalStage(control, [&]
                            {
                inverses.resize(families.size());
                reads.resize(families.size());
                for(Topology &mesh : batch.members)
                    for(size_t i=0;i<2;++i)
                    {
                        const size_t k=2*mesh.slot+i;
                        if(!generated[k]) continue;
                        auto &family=mesh.families[i].emplace(std::move(*generated[k]));
                        reads[k].emplace(family.parent2entity.Read());
                        inverses[k].emplace(Registry::InverseInput{*reads[k],mesh.mpi});
                    } });
            auto supports = Registry::InverseBatch(control, batch.context, inverses);
            MPI::LocalStage(control, [&]
                            {
                for(Topology &mesh : batch.members)
                {
                    for(size_t i=0;i<2;++i)
                        if(auto &support=supports[2*mesh.slot+i])
                            mesh.inverse[i].emplace(std::move(*support));
                    mesh.queries={};
                    mesh.periodic.reset();
                    mesh.cone.reset();
                } });
        }
    }

    std::vector<std::optional<NativeOwnedMeshData>> NativeMeshTopology::BuildBatch(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        std::vector<std::optional<Input>> inputs)
    {
        Batch batch(control, context, inputs);
        if (inputs.empty())
            return {};
        Generate(batch, inputs);

        Setup::RunMeshPulls<&Topology::RequestFaces>(batch);
        using BoundaryLabels = Setup::MeshPhase<&Topology::MatchBoundaries,
                                                Setup::MeshRecords<Topology, Setup::PeerMessage>>;
        Setup::RunMeshPhases<BoundaryLabels>(batch);

        std::vector<std::optional<RecoveryInput>> recovery;
        int active = 0;
        MPI::LocalStage(control, [&]
                        {
            recovery.resize(inputs.size()*2);
            for(Topology &mesh : batch.members)
            {
                mesh.metadata.reset();
                mesh.Install(recovery);
            }
            for(const auto &slot:recovery) active|=bool(slot); });
        if (MPI::AllreduceValue<MPI::Reduction::Max>(active, control.comm))
        {
            Recover(control, batch.context, recovery);
            Setup::RunMeshPulls<&Topology::Sources>(batch);
            Setup::RunMeshPulls<&Topology::Targets>(batch);
        }

        std::vector<std::optional<NativeOwnedMeshData>> results;
        MPI::LocalStage(control, [&]
                        {
            results.resize(inputs.size());
            for(Topology &mesh : batch.members)
            {
                mesh.Translate();
                results[mesh.slot].emplace(std::move(mesh.data));
            } });
        return results;
    }

    NativeOwnedMeshData NativeMeshTopology::Build(NativeOwnedMeshData data, const MPIInfo &mpi,
                                                  bool buildFaces, bool buildEdges, const std::map<EntityKind, index> &starts)
    {
        const auto context = data.communication;
        std::vector<std::optional<Input>> inputs(1);
        inputs[0].emplace(Input{mpi, std::move(data), buildFaces, buildEdges, starts});
        auto result = BuildBatch(mpi, context, std::move(inputs));
        return std::move(*result.front());
    }
}
