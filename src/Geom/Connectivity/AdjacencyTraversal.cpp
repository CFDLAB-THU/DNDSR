#include "Geom/Connectivity/AdjacencyRegistry.hpp"
#include "Geom/Connectivity/ConnectivitySetupRows.hpp"
#include "Geom/Setup/GhostRows.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "DNDS/Core/Algorithm.hpp"
#include <set>

namespace DNDS::Geom
{
    Runtime::Array<index> AdjacencyRegistry::GlobalValues(const MeshAdjacencyRead &relation)
    {
        relation.CheckActive();
        relation.Source().Validate();
        relation.Target().Validate();
        const auto *owned = dynamic_cast<const MeshAdjacencyRead::ArrayHold *>(relation._owned.get());
        if (relation.State() == Adj_PointToGlobal && owned)
            return owned->array;
        const auto *mesh = dynamic_cast<const MeshAdjacencyRead::MeshHold *>(relation._owned.get());
        DNDS_check_throw_info(owned || mesh, "adjacency fetch requires retained storage metadata");
        const auto &shape = owned ? owned->read.Layout() : mesh->ownedLayout;
        return Runtime::BuildArrayRows<index>(shape, [&](size_t row, auto output)
                                              { relation.ConvertRowTo(index(row), Adj_PointToGlobal, output.data()); }, true);
    }

    /// One frontier per compiled branch. Variables that depend on a remote
    /// parent survive the request/reply boundary. Separate terminal filters
    /// keep unrelated branches from growing additional cell rings.
    struct AdjacencyRegistry::Traversal : Setup::MeshMember
    {
        const AdjacencyRegistry &registry;
        const CompiledGhostTree &tree;
        std::vector<std::vector<index>> sets;
        GhostResult result;
        std::vector<size_t> expansionOffsets;
        struct PendingHop
        {
            size_t entry, relation;
            std::vector<index> remote;
            index targetBegin = 0, targetEnd = 0;
            bool retainOwnedTargets = true;
        };

        std::vector<PendingHop> pending;
        std::vector<const MeshAdjacencyRead *> relations;
        std::vector<std::vector<index>> requested;
        std::vector<size_t> group;
        std::vector<Setup::GhostRows> routes;
        std::vector<Setup::MeshRecord> outgoing, received;
        std::tuple<std::vector<Setup::PartitionColumn<index>>> payloads;
        std::map<AdjacencyDescriptor, Runtime::Array<index>> values;
        std::vector<Runtime::Array<index>> replies;

        explicit Traversal(const TraversalInput &input)
            : MeshMember(input.registry._mpi), registry(input.registry), tree(input.tree) {}

        std::string Describe()
        {
            for (const auto &kind : tree.requiredAdjs())
            {
                auto found = registry._relations.find(kind);
                DNDS_check_throw_info(found != registry._relations.end(), "native ghost traversal relation is missing");
                found->second->Validate();
            }
            return tree.Signature() + "/" + std::to_string(!registry._communication || registry._communication->ChecksCollectivePreflight());
        }

        DNDS_LOCAL_OPERATOR void Initialize()
        {
            if (tree.Levels().empty())
                return;
            sets.resize(size_t(tree.NodeCount()));
            for (const auto &root : tree.Levels().front())
            {
                const auto &space = registry._spaces.at(root.kind);
                auto &output = sets[size_t(root.nodeId)];
                output.resize(size_t(space.NumOwned()));
                const auto first = (*space._global)(mpi.rank, 0);
                OMP::ForSetupRows(0, index(output.size()), [&](index iRow)
                                  { output[size_t(iRow)] = first + iRow; });
            }

            Collect(0);
        }

        void Collect(int level)
        {
            for (const auto &entry : tree.Levels()[size_t(level)])
            {
                if (!entry.collect)
                    continue;
                const auto &space = registry._spaces.at(entry.kind);
                auto &output = result.ghostIndices[entry.kind];
                // Registered adjacency scopes retain the numbering leases.
                // Collected values are validated global IDs; identifying the
                // remote subset only needs the owned rank-offset interval.
                const auto firstOwned = space._global->ROffsets()[size_t(mpi.rank)];
                const auto endOwned = firstOwned + space.NumOwned();
                for (auto global : sets[size_t(entry.nodeId)])
                    if (global < firstOwned || global >= endOwned)
                        output.push_back(global);
                DNDS::SortUnique(output);
            }
        }

        DNDS_LOCAL_OPERATOR void Expand(int level)
        {
            if (level >= tree.MaxLevel())
                return;
            const auto &hops = tree.Levels()[size_t(level + 1)];
            pending.resize(hops.size());
            std::vector<size_t> hopRelation(hops.size(), SIZE_MAX);
            std::vector<uint8_t> seenNodes(size_t(tree.NodeCount()), 0);
            for (size_t hopEntry = 0; hopEntry < hops.size(); ++hopEntry)
            {
                const auto &entry = hops[hopEntry];
                DNDS_check_throw_info(size_t(entry.nodeId) < seenNodes.size() && !seenNodes[size_t(entry.nodeId)],
                                      "native ghost traversal repeats a child node in one level");
                seenNodes[size_t(entry.nodeId)] = 1;
                const auto &relation = *registry._relations.at(entry.hop);
                size_t relationSlot = 0;
                while (relationSlot < relations.size() && relations[relationSlot] != &relation)
                    ++relationSlot;
                if (relationSlot == relations.size())
                    relations.push_back(&relation);
                hopRelation[hopEntry] = relationSlot;
            }
            // Expand rows within each exact branch. Parallelizing only the
            // small number of branches left a large single-hop recipe serial.
            // No worker mutates a registry, route or another branch frontier.
            for (size_t hopEntry = 0; hopEntry < hops.size(); ++hopEntry)
            {
                const auto &entry = hops[hopEntry];
                const auto &relation = *relations[hopRelation[hopEntry]];
                relation.CheckActive();
                auto &candidate = pending[hopEntry];
                candidate.entry = hopEntry;
                candidate.relation = hopRelation[hopEntry];
                const auto &targetSpace = relation.Target();
                candidate.targetBegin = targetSpace._global->ROffsets()[size_t(mpi.rank)];
                candidate.targetEnd = candidate.targetBegin + targetSpace.NumOwned();
                candidate.retainOwnedTargets = entry.hasChildren;
                // A terminal hop can discover only remote targets. Keep
                // its schedule, but don't allocate or walk a frontier that
                // cannot contribute any ghosts on this rank.
                if (!candidate.retainOwnedTargets && mpi.size == 1)
                    continue;
                auto &output = sets[size_t(entry.nodeId)];
                const auto &parentValues = sets[size_t(entry.parentId)];
                const auto &sourceView = relation._view.owned;
                const size_t sourceElements = sourceView.offsets ? sourceView.offsets[sourceView.RowCount()]
                                                                 : sourceView.RowCount() * sourceView.stride;
                const size_t averageRow = sourceView.RowCount()
                                              ? std::max<size_t>(1, (sourceElements + sourceView.RowCount() - 1) /
                                                                        sourceView.RowCount())
                                              : 1;
                // Each branch starts empty. Reserve for local and remote
                // expansions once; SortUnique later owns the exact shape.
                const size_t reserveRows = CheckedSize::Multiply(parentValues.size(),
                                                                 CheckedSize::Multiply(averageRow, size_t(2)));
                output.reserve(CheckedSize::Add(output.size(), reserveRows));
                const auto &source = relation.Source();
                const auto first = (*source._global)(mpi.rank, 0);
                const bool globalState = relation._state == Adj_PointToGlobal;
                // Local incidence is already retained and validated. A DSL
                // traversal needs its union, not another transferred copy
                // of every local row. Only remote parents need a route.
                ConnectivityRows::AppendSetupRows(index(parentValues.size()), output, expansionOffsets, [&](index iRow, const auto &emit)
                                                  {
                        const index global = parentValues[size_t(iRow)];
                        const auto appendTarget = [&](index value)
                        {
                            // Terminal nodes collect only remote targets;
                            // intermediates retain owned values for descendants.
                            if (value != UnInitIndex && (candidate.retainOwnedTargets ||
                                                        value < candidate.targetBegin || value >= candidate.targetEnd))
                                emit(value);
                        };
                        if (global >= first && global - first < source.NumOwned())
                        {
                            const auto row = global - first;
                            if (globalState)
                            {
                                const auto &view = relation._view.owned;
                                const auto count = view.RowSize(size_t(row));
                                const auto *values = count ? view.Row(size_t(row)) : nullptr;
                                for (size_t slot = 0; slot < count; ++slot)
                                    appendTarget(values[slot]);
                            }
                            else
                            {
                                for (size_t slot = 0; slot < relation.RowSize(row); ++slot)
                                {
                                    const auto value = relation.ConvertedIndex(row, slot, Adj_PointToGlobal);
                                    appendTarget(value);
                                }
                            }
                        } });
                if (source.NumOwned() != source.NumGlobal())
                    ConnectivityRows::AppendSetupRows(index(parentValues.size()), candidate.remote, expansionOffsets, [&](index iRow, const auto &emit)
                                                      {
                        const index global = parentValues[size_t(iRow)];
                        if (global < first || global - first >= source.NumOwned())
                            emit(global); });
            }

            requested.resize(relations.size());
            std::vector<std::vector<size_t>> parents(relations.size());
            for (const auto &hop : pending)
            {
                auto &keys = requested[hop.relation];
                keys.insert(keys.end(), hop.remote.begin(), hop.remote.end());
                parents[hop.relation].push_back(hops[hop.entry].parentId);
            }

            // Relations with identical parent sets and source numbering
            // have identical sparse row requests, even on an empty owner.
            std::map<std::pair<EntityKind, std::vector<size_t>>, size_t> shared;
            for (size_t i = 0; i < relations.size(); ++i)
            {
                DNDS::SortUnique(requested[i]);
                DNDS::SortUnique(parents[i]);
                const auto &space = relations[i]->Source();
                const auto [it, inserted] = shared.emplace(std::make_pair(space.Kind(), parents[i]), routes.size());
                group.push_back(it->second);
                if (inserted)
                    routes.emplace_back().Request(space, requested[i], mpi.size, index(it->second), outgoing);
            }
        }

        DNDS_LOCAL_OPERATOR void PrepareReplies(int level)
        {
            if (level >= tree.MaxLevel())
                return;
            Setup::GhostRows::Resolve(routes, received);
            replies.resize(relations.size());
            for (size_t i = 0; i < relations.size(); ++i)
            {
                const auto &route = routes[group[i]];
                if (route.Empty())
                    continue;
                const auto &relation = *relations[i];
                auto it = values.find(relation.Kind());
                if (it == values.end())
                    it = values.emplace(relation.Kind(), GlobalValues(relation)).first;
                std::get<0>(payloads).push_back(route.Column(it->second, replies[i]));
            }
        }

        DNDS_LOCAL_OPERATOR void Consume(int level)
        {
            if (level >= tree.MaxLevel())
                return;
            const auto &hops = tree.Levels()[size_t(level + 1)];
            std::vector<std::optional<Runtime::Array<index>::ReadLease>> fetchViews(relations.size());
            for (size_t i = 0; i < relations.size(); ++i)
                if (!requested[i].empty())
                {
                    auto &scratch = registry._fetchedRows[relations[i]->Kind()];
                    scratch.globals = requested[i];
                    scratch.values.emplace(std::move(replies[i]));
                    scratch.version = scratch.values->Version();
                    fetchViews[i].emplace(scratch.values->Read());
                }
            for (size_t hopIndex = 0; hopIndex < pending.size(); ++hopIndex)
            {
                const auto &hop = pending[size_t(hopIndex)];
                const auto &entry = hops[hop.entry];
                auto &output = sets[size_t(entry.nodeId)];
                if (!hop.remote.empty())
                {
                    const auto &fetchView = fetchViews[hop.relation]->View();
                    ConnectivityRows::AppendSetupRows(index(hop.remote.size()), output, expansionOffsets, [&](index iRow, const auto &emit)
                                                      {
                        const index global = hop.remote[size_t(iRow)];
                        const auto found = std::lower_bound(requested[hop.relation].begin(),
                                                            requested[hop.relation].end(), global);
                        DNDS_check_throw_info(found != requested[hop.relation].end() && *found == global,
                                              "native ghost traversal lost a remote source row");
                        const auto row = size_t(found - requested[hop.relation].begin());
                        for (size_t slot = 0; slot < fetchView.RowSize(row); ++slot)
                        {
                            const auto value = fetchView(row, slot);
                            if (value != UnInitIndex && (hop.retainOwnedTargets ||
                                                         value < hop.targetBegin || value >= hop.targetEnd))
                                emit(value);
                        } });
                }
                DNDS::SortUnique(output);
            }
            Collect(level + 1);
            pending.clear();
            relations.clear();
            requested.clear();
            replies.clear();
            group.clear();
            routes.clear();
            received.clear();
            std::get<0>(payloads).clear();
        }

        DNDS_LOCAL_OPERATOR int ActiveMask()
        {
            int mask = 0;
            for (auto it = result.ghostIndices.begin(); it != result.ghostIndices.end();)
                if (it->second.empty())
                    it = result.ghostIndices.erase(it);
                else
                {
                    mask |= 1 << int(it->first);
                    ++it;
                }
            return mask;
        }
    };

    std::vector<GhostResult> AdjacencyRegistry::EvaluateBatch(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<std::optional<TraversalInput>> &inputs)
    {
        Setup::MeshGroup<Traversal> batch(control, context, inputs);
        int levels = 0;
        MPI::LocalStage(control, [&]
                        {
            std::set<const AdjacencyRegistry *> registries;
            for (Traversal &mesh : batch.members)
            {
                DNDS_check_throw_info(registries.insert(&mesh.registry).second,
                                      "ghost traversals cannot share mutable registry scratch between slots");
                mesh.Initialize();
                levels = std::max(levels, mesh.tree.MaxLevel());
            } });
        levels = MPI::AllreduceValue<MPI::Reduction::Max>(levels, control.comm);
        using Request = Setup::MeshPhase<&Traversal::Expand, Setup::MeshRecords<Traversal>>;
        using Reply = Setup::MeshPhase<&Traversal::PrepareReplies, Setup::PayloadRound<index>, &Traversal::Consume>;
        for (int level = 0; level < levels; ++level)
            Setup::RunMeshPhases<Request, Reply>(batch, level);

        std::vector<int> masks;
        std::vector<GhostResult> result;
        MPI::LocalStage(control, [&]
                        {
            result.resize(inputs.size());
            masks.resize(inputs.size());
            for (Traversal &mesh : batch.members)
                masks[mesh.slot] = mesh.ActiveMask(); });
        if (!masks.empty() && MPI_Allreduce(MPI_IN_PLACE, masks.data(), int(masks.size()), MPI_INT, MPI_BOR,
                                            control.comm) != MPI_SUCCESS)
            MPI::Abort(control.comm, "ghost activity reduction failed");
        MPI::LocalStage(control, [&]
                        {
            for (Traversal &mesh : batch.members)
            {
                for (int kind = 0; kind < int(EntityKind::NUM_KINDS); ++kind)
                    if (masks[mesh.slot] & (1 << kind))
                        mesh.result.activeKinds.insert(EntityKind(kind));
                result[mesh.slot] = std::move(mesh.result);
            } });
        return result;
    }

    GhostResult AdjacencyRegistry::Evaluate(const CompiledGhostTree &tree) const
    {
        auto result = EvaluateBatch(_mpi, _communication, {TraversalInput{*this, tree}});
        return std::move(result.front());
    }
}
