#pragma once

#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "Geom/Setup/MeshRecords.hpp"
#include <algorithm>
#include <optional>

namespace DNDS::Geom::Setup
{
    /// One ID space. Source IDs are unique. Every target must have a source.
    /// Bijection also requires every source to be requested exactly once.
    /// The CPU tables stay alive and unchanged through BuildIdRows.
    struct IdRowInput
    {
        std::shared_ptr<Runtime::CommunicationContext> context;
        const Runtime::Array<index> &source, &target;
        bool requireBijection = true;
    };

    namespace IdRowDetail
    {
        /// Both rounds carry one row index. In the directory round key is
        /// a persistent ID. In the reply it is the opposite member rank.
        /// Exactly one of source and target is present, including for self.
        struct Record
        {
            int peer;
            index key, source, target;
            static constexpr int width = 3;

            void Pack(SpanView<index> row) const
            {
                row[0] = key;
                row[1] = source;
                row[2] = target;
            }
            static Record Unpack(int peer, SpanView<const index> row)
            {
                return {peer, row[0], row[1], row[2]};
            }
        };

        struct Directory : MeshMember
        {
            const Runtime::Array<index> &sources, &targets;
            bool exact;
            std::vector<Record> outgoing, received;
            Runtime::RowTransferPlan::KnownRows rows;

            static MPIInfo Group(const IdRowInput &input)
            {
                DNDS_check_throw_info(input.context, "missing ID row group context");
                return MPIInfo(input.context->Communicator());
            }

            explicit Directory(const IdRowInput &input)
                : MeshMember(Group(input)), sources(input.source), targets(input.target), exact(input.requireBijection) {}

            std::string Describe() const { return exact ? "bijection" : "gather"; }

            // Mix aligned Morton starts before taking the rank modulus.
            // Only the destination depends on this hash. MeshRecords keeps
            // the slot separate and Match compares the complete signed ID.
            int Bucket(index id) const
            {
                uint64_t h = uint64_t(id) + (slot + 1) * 0x9e3779b97f4a7c15ULL;
                h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
                h = (h ^ (h >> 27)) * 0x94d049bb133111ebULL;
                return int((h ^ (h >> 31)) % uint64_t(mpi.size));
            }

            DNDS_LOCAL_OPERATOR void Publish()
            {
                const auto append = [&](const Runtime::Array<index> &ids, bool source)
                {
                    DNDS_check_throw_info(ids.GetDevice() == Runtime::Device::Host() &&
                                              !ids.Layout().IsVariable() && ids.Layout().Width() == 1,
                                          "ID transfer requires a host scalar table");
                    const auto read = ids.Read();
                    const auto values = read.View<Runtime::UniformTableRows>();
                    for (index row = 0; row < ids.RowCount(); ++row)
                    {
                        const index id = values(row, 0);
                        DNDS_check_throw_info(id >= 0, "negative persistent ID");
                        outgoing.push_back({Bucket(id), id, source ? row : -1, source ? -1 : row});
                    }
                };
                append(sources, true);
                append(targets, false);
            }

            DNDS_LOCAL_OPERATOR void Match()
            {
                std::sort(received.begin(), received.end(), [](const Record &a, const Record &b)
                          { return a.key != b.key ? a.key < b.key : a.source > b.source; });
                size_t next = 0;
                while (next < received.size())
                {
                    const auto &source = received[next++];
                    DNDS_check_throw_info(source.source >= 0, "target persistent ID has no source");
                    const auto begin = next;
                    while (next < received.size() && received[next].key == source.key)
                    {
                        const auto &target = received[next++];
                        DNDS_check_throw_info(target.target >= 0, "duplicate source persistent ID");
                        // Both lists use the same directory origin and issue
                        // order, even when the source and target rank coincide.
                        outgoing.push_back({source.peer, target.peer, source.source, -1});
                        outgoing.push_back({target.peer, source.peer, -1, target.target});
                    }
                    DNDS_check_throw_info(!exact || next - begin == 1, "ID transfer targets are not a bijection");
                }
                received.clear();
            }

            DNDS_LOCAL_OPERATOR void Finish()
            {
                rows.sourceRows = sources.RowCount();
                rows.destinationRows = targets.RowCount();
                rows.send.resize(mpi.size);
                rows.receive.resize(mpi.size);
                for (const auto &reply : received)
                    if (reply.source >= 0)
                        rows.send.at(size_t(reply.key)).push_back(reply.source);
                    else
                        rows.receive.at(size_t(reply.key)).push_back(reply.target);
            }
        };
    }

    /// Match independent ID spaces in two sparse rounds on the common
    /// control group. A null slot denotes a nonmember. A participating rank
    /// with no rows supplies both typed empty tables. Each result retains
    /// the member group's peer numbering and communication namespace.
    inline std::vector<std::optional<Runtime::RowTransferPlan>> BuildIdRows(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &joint,
        const std::vector<std::optional<IdRowInput>> &inputs)
    {
        using Lane = IdRowDetail::Directory;
        using Messages = MeshRecords<Lane, IdRowDetail::Record>;
        using Publish = MeshPhase<&Lane::Publish, Messages>;
        using Match = MeshPhase<&Lane::Match, Messages, &Lane::Finish>;
        std::vector<Runtime::RowTransferPlan::KnownGroup> groups;
        std::vector<std::optional<Runtime::RowTransferPlan>> result;
        {
            MeshGroup<Lane> batch(control, joint, inputs);
            RunMeshPhases<Publish, Match>(batch);
            MPI::LocalStage(control, [&]
                            {
                groups.resize(inputs.size());
                result.resize(inputs.size());
                for (Lane &lane : batch.members)
                {
                    auto &group = groups[lane.slot];
                    group.context = inputs[lane.slot]->context;
                    group.rows.push_back(std::move(lane.rows));
                } });
        }
        auto plans = Runtime::RowTransferPlan::KnownGroups(control, std::move(groups));
        for (size_t i = 0; i < plans.size(); ++i)
            if (!plans[i].empty())
                result[i].emplace(std::move(plans[i].front()));
        return result;
    }
}
