#pragma once

#include "Geom/Transition/FieldTransfer.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "Geom/Setup/PartitionRows.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include <variant>

namespace DNDS::Geom::FieldTransferDetail
{
    /// One mesh's active attachments. Row ownership and sender prefixes
    /// come from the same transition that moved the mesh. The field plan
    /// never discovers a second partition or reorders received buckets.
    struct CompanionInput
    {
        MPIInfo mpi;
        const ReorderPlan &plan;
        const std::map<EntityKind, std::vector<index>> &incoming;
        const std::vector<CompanionEntry> &fields;
        const std::vector<size_t> &active;
        std::vector<std::unique_ptr<PreparedCompanion>> &staged;
    };

    template <class Types>
    struct CompanionRows;

    template <class... T>
    struct CompanionRows<std::tuple<T...>> : Setup::MeshMember
    {
        using Provider = Setup::PayloadRound<T...>;
        template <class U>
        using Columns = std::vector<Setup::PartitionColumn<U>>;
        struct Pending
        {
            size_t field;
            HostRows description;
            std::variant<Runtime::Array<T>...> output;
        };

        const CompanionInput &input;
        std::vector<Pending> pending;
        std::tuple<Columns<T>...> payloads;
        explicit CompanionRows(const CompanionInput &data) : MeshMember(data.mpi), input(data) {}

        DNDS_LOCAL_OPERATOR std::string Describe() const
        {
            // Attachment metadata and order were agreed by CompanionDescription.
            // Require the same registered scalar and route on every member.
            std::string schedule;
            for (auto i : input.active)
            {
                const auto &field = input.fields.at(i);
                const auto *adapter = field.prepare.target<HostPreparation>();
                DNDS_check_throw_info(adapter, "joint companion preparation requires a native host adapter");
                schedule += std::to_string(i) + "/" + adapter->type.name() + "/" +
                            std::to_string(input.plan.transfers.at(field.kind).isLocalOnly) + ";";
            }
            return schedule;
        }

        template <class U>
        void Append(Pending &item, EntityKind kind)
        {
            const auto &map = input.plan.transfers.at(kind);
            auto source = Runtime::Array<U>::FromSharedStorage(item.description.source);
            auto &output = item.output.template emplace<Runtime::Array<U>>();
            const auto &layout = item.description.destination;
            DNDS_check_throw_info(source.RowCount() == index(map.size()), "field source no longer matches mesh placement");
            if (!map.isLocalOnly)
            {
                std::get<Columns<U>>(payloads).push_back({source, output, map.pushStart, map.pushIndex,
                                                          input.incoming.at(kind), layout});
                return;
            }
            DNDS::ValidatePermutation(map.localOld2New, source.RowCount(), "invalid local companion permutation");
            auto read = source.Read();
            const auto in = read.View();
            std::vector<size_t> lengths(map.localOld2New.size());
            for (size_t row = 0; row < lengths.size(); ++row)
                lengths[size_t(map.localOld2New[row])] = size_t(in.RowSize(index(row)));
            output = Runtime::Array<U>(layout.Apply(read.Layout(), lengths));
            auto write = output.Write();
            const auto out = write.View();
            Runtime::FillKnownRows(lengths.size(), true, [&](size_t row)
                                   {
                const index target = map.localOld2New[row];
                for (index j = 0; j < in.RowSize(index(row)); ++j)
                    out(target, j) = in(index(row), j); });
        }

        DNDS_LOCAL_OPERATOR void Prepare()
        {
            // Each column borrows its output slot until grouped completion.
            pending.reserve(input.active.size());
            for (auto i : input.active)
            {
                const auto &field = input.fields.at(i);
                const auto &adapter = *field.prepare.target<HostPreparation>();
                auto &item = pending.emplace_back(Pending{i, adapter.describe(), {}});
                const bool bound = ((adapter.type == typeid(T) && (Append<T>(item, field.kind), true)) || ...);
                DNDS_check_throw_info(bound, "unregistered host scalar type in companion batch");
            }
        }

        DNDS_LOCAL_OPERATOR void Finish()
        {
            for (auto &item : pending)
            {
                auto storage = std::visit([](const auto &output)
                                          { return output.SharedStorage(); }, item.output);
                input.staged.at(item.field) = item.description.finish(std::move(storage));
            }
        }
    };

    using NativeColumns = CompanionRows<HostScalarTypes>;

    inline void PrepareHostRows(const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
                                const std::vector<std::optional<CompanionInput>> &inputs)
    {
        Setup::MeshGroup<NativeColumns> batch(control, context, inputs);
        using Move = Setup::MeshPhase<&NativeColumns::Prepare, NativeColumns::Provider, &NativeColumns::Finish>;
        Setup::RunMeshPhases<Move>(batch);
    }
}
