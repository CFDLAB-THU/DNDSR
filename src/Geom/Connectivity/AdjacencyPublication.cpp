#include "Geom/Connectivity/AdjacencyRegistry.hpp"
#include "Geom/Setup/GhostRows.hpp"
#include "DNDS/Core/Algorithm.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "DNDS/Core/Span.hpp"
#include <map>
#include <set>

namespace DNDS::Geom
{
    struct AdjacencyRegistry::Publication : Setup::MeshMember
    {
        using Array = Runtime::Array<index>;
        using PayloadKey = std::tuple<EntityKind, EntityKind, MeshAdjState, Runtime::RowLayoutKind,
                                      uintptr_t, size_t, size_t, size_t, uintptr_t, uintptr_t>;
        struct Column
        {
            int alias = -1;
            bool reuse = false;
            Array owned, ghost;
            std::optional<Array::ReadLease> pin;
        };
        const AdjacencyRegistry &registry;
        const GhostResult &discovery;
        std::vector<AdjacencyDescriptor> relations;
        std::vector<EntityKind> kinds;
        std::map<EntityKind, std::vector<index>> globals;
        std::vector<Setup::GhostRows> routes;
        std::vector<Setup::MeshRecord> outgoing, received;
        std::vector<Column> columns;
        std::tuple<std::vector<Setup::PartitionColumn<index>>> payloads;
        AdjacencyGhostPublication result;

        explicit Publication(const PublicationInput &input)
            : MeshMember(input.registry._mpi), registry(input.registry), discovery(input.discovery)
        {
            for (const auto &[kind, space] : registry._spaces)
                kinds.push_back(kind);
            std::sort(kinds.begin(), kinds.end());
            if (input.selection)
                relations = *input.selection;
            else
                for (const auto &[key, relation] : registry._relations)
                    relations.push_back(key);
            std::sort(relations.begin(), relations.end());
        }

        std::string Describe()
        {
            std::vector<AdjacencyDescriptor> registered;
            for (const auto &[descriptor, read] : registry._relations)
            {
                read->Validate();
                registered.push_back(descriptor);
            }
            std::sort(registered.begin(), registered.end());
            DNDS_check_throw_info(relations.size() <= size_t(INT_MAX / 3) &&
                                      std::adjacent_find(relations.begin(), relations.end()) == relations.end(),
                                  "invalid ghost publication descriptor list");
            for (const auto &key : relations)
                DNDS_check_throw_info(registry._relations.count(key), "ghost publication requests an unregistered payload");
            for (const auto &[kind, entries] : discovery.ghostIndices)
            {
                const auto &space = registry._spaces.at(kind);
                for (auto global : entries)
                    DNDS_check_throw_info(space.Owner(global) != mpi.rank, "ghost discovery contains an owned row");
                auto &keys = globals[kind];
                keys = entries;
                DNDS::SortUnique(keys);
            }
            std::string description = !registry._communication || registry._communication->ChecksCollectivePreflight()
                                          ? "checked/"
                                          : "local/";
            for (const auto list : {std::cref(registered), std::cref(relations)})
            {
                description += "|";
                for (const auto &kind : list.get())
                {
                    const auto signature = kind.Signature();
                    description += std::to_string(signature.size()) + ":" + signature;
                }
            }
            return description;
        }

        /// Every group must agree on the same earlier descriptor to share a
        /// payload. Cache hits require an exact frontier, shape and epoch.
        /// Keep the read pin until the publication acquires the array.
        DNDS_LOCAL_OPERATOR void Candidates(SpanView<int> packet, bool requireValidCache)
        {
            std::map<PayloadKey, int> identities;
            columns.resize(relations.size());
            for (size_t i = 0; i < relations.size(); ++i)
            {
                const auto &kind = relations[i];
                const auto &read = *registry._relations.at(kind);
                const auto &view = read._view.owned;
                const auto *hold = dynamic_cast<const MeshAdjacencyRead::ArrayHold *>(read._owned.get());
                const auto *mesh = dynamic_cast<const MeshAdjacencyRead::MeshHold *>(read._owned.get());
                DNDS_check_throw_info(hold || mesh, "ghost publication requires retained storage metadata");
                const auto &shape = hold ? hold->read.Layout() : mesh->ownedLayout;
                const PayloadKey key{kind.from, kind.to, read.State(), shape.Kind(), reinterpret_cast<uintptr_t>(view.data),
                                     view.rows, view.width, view.stride, reinterpret_cast<uintptr_t>(view.offsets),
                                     reinterpret_cast<uintptr_t>(view.sizes)};
                auto [at, fresh] = identities.emplace(key, int(i));
                const auto alias = fresh ? -1 : at->second;
                packet[3 * i] = alias;
                packet[3 * i + 1] = -alias;
                packet[3 * i + 2] = 0;
                const auto scratch = registry._fetchedRows.find(kind);
                if (scratch == registry._fetchedRows.end() || !scratch->second.values ||
                    scratch->second.globals != globals[kind.from])
                    continue;
                try
                {
                    const auto &cached = *scratch->second.values;
                    columns[i].pin.emplace(cached.Read());
                    const auto target = cached.Layout();
                    packet[3 * i + 2] = scratch->second.version == cached.Version() &&
                                        shape.Kind() == target.Kind() &&
                                        (shape.IsRagged() || shape.Stride() == target.Stride()) &&
                                        (shape.IsVariable() || shape.Width() == target.Width());
                }
                catch (...)
                {
                    // A library caller may fall back to an ordinary fetch.
                    // Fatal solver errors belong to the enclosing controller.
                    if (requireValidCache)
                        throw;
                }
            }
        }

        DNDS_LOCAL_OPERATOR void Select(SpanView<const int> packet)
        {
            for (size_t i = 0; i < relations.size(); ++i)
            {
                auto &column = columns[i];
                column.alias = packet[3 * i] == -packet[3 * i + 1] ? packet[3 * i] : -1;
                column.reuse = column.alias < 0 && packet[3 * i + 2] != 0;
                if (!column.reuse)
                    column.pin.reset();
            }
        }

        DNDS_LOCAL_OPERATOR void Request()
        {
            routes.resize(size_t(EntityKind::NUM_KINDS));
            for (auto kind : kinds)
                routes[size_t(kind)].Request(registry._spaces.at(kind), globals[kind], mpi.size, index(kind), outgoing);
        }

        /// Reuse the owner requests for the published map and every column
        /// on the same family. Preserve the domain rank order on both sides.
        DNDS_LOCAL_OPERATOR void PrepareColumns()
        {
            Setup::GhostRows::Resolve(routes, received);
            for (auto kind : kinds)
            {
                const auto &space = registry._spaces.at(kind);
                const auto &route = routes[size_t(kind)];
                auto map = route.Publish(space._global->ROffsets()[mpi.rank], space.NumOwned(), std::move(globals[kind]));
                result.spaces.emplace(kind, space.WithGhostMap(std::move(map)));
            }
            for (size_t i = 0; i < relations.size(); ++i)
            {
                auto &column = columns[i];
                if (column.alias >= 0)
                    continue;
                const auto &kind = relations[i];
                column.owned = GlobalValues(*registry._relations.at(kind));
                const auto &route = routes[size_t(kind.from)];
                if (column.reuse)
                    column.ghost = *registry._fetchedRows.at(kind).values;
                else if (route.Empty())
                    column.ghost = Array(Runtime::TransferLayout{}.Apply(column.owned.Layout(), std::vector<size_t>{}));
                else
                    std::get<0>(payloads).push_back(route.Column(column.owned, column.ghost));
            }
        }

        DNDS_LOCAL_OPERATOR void Finish()
        {
            for (size_t i = 0; i < relations.size(); ++i)
            {
                const auto &kind = relations[i];
                const auto &column = columns[i];
                const auto &data = column.alias >= 0 ? columns.at(size_t(column.alias)) : column;
                auto relation = MeshAdjacency::WithGhostValues(kind, result.spaces.at(kind.from), result.spaces.at(kind.to),
                                                               data.owned, data.ghost);
                if (column.reuse)
                    registry._fetchedRows.at(kind).values.reset();
                result.relations.emplace(kind, std::move(relation));
            }
        }
    };

    std::vector<AdjacencyGhostPublication> AdjacencyRegistry::PublishBatch(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<std::optional<PublicationInput>> &inputs)
    {
        Setup::MeshGroup<Publication> batch(control, context, inputs);
        auto widths = batch.Maxima([](const auto &member)
                                   { return int(member.relations.size()) * 3; });
        std::vector<int> packet;
        MPI::LocalStage(control, [&]
                        {
            int total = 0;
            for (int &width : widths)
            {
                const int offset = total;
                total = CheckedSize::Add(total, width);
                width = offset;
            }
            packet.assign(size_t(total), INT_MAX);
            std::set<const AdjacencyRegistry *> registries;
            for (Publication &mesh : batch.members)
            {
                DNDS_check_throw_info(registries.insert(&mesh.registry).second,
                                      "ghost publications cannot share mutable registry scratch between slots");
                if (!mesh.relations.empty())
                    mesh.Candidates({packet.data() + widths[mesh.slot], 3 * index(mesh.relations.size())},
                                    MPI::SolverFailureScopeActive());
            } });
        if (!packet.empty())
            MPI::AllreduceInPlace<MPI::Reduction::Min>(MPI::ContiguousView<int>{packet.data(), packet.size()}, control.comm);
        MPI::LocalStage(control, [&]
                        {
            for (Publication &mesh : batch.members)
                if (!mesh.relations.empty())
                    mesh.Select({packet.data() + widths[mesh.slot], 3 * index(mesh.relations.size())}); });
        using Requests = Setup::MeshPhase<&Publication::Request, Setup::MeshRecords<Publication>>;
        using Values = Setup::MeshPhase<&Publication::PrepareColumns, Setup::PayloadRound<index>, &Publication::Finish>;
        Setup::RunMeshPhases<Requests, Values>(batch);

        std::vector<AdjacencyGhostPublication> result;
        MPI::LocalStage(control, [&]
                        {
            result.resize(inputs.size());
            for (Publication &mesh : batch.members)
            {
                result[mesh.slot] = std::move(mesh.result);
                if (auto lists = inputs[mesh.slot]->pushLists)
                    *lists = std::move(mesh.routes);
            } });
        return result;
    }

    AdjacencyGhostPublication AdjacencyRegistry::BuildGhosted(const GhostResult &discovery) const
    {
        std::vector<AdjacencyDescriptor> payloads;
        for (const auto &entry : _relations)
            payloads.push_back(entry.first);
        return BuildGhosted(discovery, payloads);
    }

    AdjacencyGhostPublication AdjacencyRegistry::BuildGhosted(const GhostResult &discovery,
                                                              const std::vector<AdjacencyDescriptor> &payloads) const
    {
        auto results = PublishBatch(_mpi, _communication, {PublicationInput{*this, discovery, std::cref(payloads)}});
        auto &result = results.front();
        std::vector<EntityKind> kinds;
        for (const auto &[kind, space] : result.spaces)
            kinds.push_back(kind);
        std::sort(kinds.begin(), kinds.end());
        for (auto kind : kinds)
            result.routes.emplace(kind, EntityGhostMapping(result.spaces.at(kind)));
        return std::move(result);
    }
}
