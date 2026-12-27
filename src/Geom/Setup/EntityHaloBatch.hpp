#pragma once

#include "DNDS/Core/OptionalRef.hpp"
#include "DNDS/Core/PointerAnnotations.hpp"
#include "Geom/Access/EntitySpace.hpp"
#include "Geom/Setup/RecordBatch.hpp"

namespace DNDS::Geom::Setup
{
    /// A present slot supplies one mesh's owned rows. A zero-row member
    /// still supplies its space and communicator. A nonmember uses nullopt.
    /// The caller retains the space and domain communicator through Exchange.
    /// Columns is the logical width, which may be unknown on empty owners.
    template <class T, size_t width>
    struct EntityHaloRows
    {
        const EntitySpace &space;
        DNDS_RAW_POINTER(abi, "MPI group handle for the halo")
        MPI_Comm domain;
        size_t columns = 0;
        std::vector<std::array<T, width>> values;
        /// Agreed over all members. If any member lacks a retained domain
        /// context, every member must participate in creating one for output.
        bool needsContext = false;
    };

    /// Controller for one setup or motion round on a set of independent
    /// numbering spaces. The only replicated data are counts, widths and
    /// group memberships. Each ghost requests exactly one coupling-rank row.
    /// All ranks use the same ordered slot list, including absent slots.
    class EntityHaloBatch
    {
        struct Input
        {
            OptionalRef<const EntitySpace> space{};
            DNDS_RAW_POINTER(abi, "MPI group handle for route admission")
            MPI_Comm domain;
            size_t columns;
            bool needsContext = false;
            OptionalRef<const std::vector<index>> requested = {};
        };
        static Runtime::RowTransferPlan Route(const std::shared_ptr<Runtime::CommunicationContext> &control,
                                              std::vector<Input> &inputs, bool optionalSlots = false);

    public:
        /// Present members lend their numbering until Compile returns.
        struct Space
        {
            OptionalRef<const EntitySpace> space{};
            DNDS_RAW_POINTER(abi, "MPI group handle for compiled numbering")
            MPI_Comm domain = MPI_COMM_NULL;
        };

        /// Compile once for repeated exchanges with these memberships.
        /// Pack owned rows in slot order. Replies concatenate each slot's
        /// ghosts in its local numbering. Globally absent slots are valid.
        static Runtime::RowTransferPlan Compile(const std::shared_ptr<Runtime::CommunicationContext> &control,
                                                const std::vector<Space> &sets);

        /// Ordered sparse pulls on independent numberings. An empty space borrow
        /// denotes an absent membership or a slot unused in this round.
        /// Supply every owned row even on members with no requests.
        struct IndexLookup
        {
            OptionalRef<const EntitySpace> space{};
            DNDS_RAW_POINTER(abi, "MPI group handle for sparse lookup")
            MPI_Comm domain = MPI_COMM_NULL;
            OptionalRef<const std::vector<index>> values = {};
            OptionalRef<const std::vector<index>> requested = {};
        };

        /// Transport belongs to the coordinator. Local builders retain no
        /// requests. BeginLookup copies the inputs into one Runtime transfer.
        /// Caller-owned numbering and rows are borrowed only until it returns.
        /// Wait returns replies in slot order, then in requested row order.
        class LookupOperation
        {
            friend class EntityHaloBatch;
            Runtime::Array<index> _replies;
            Runtime::TransferOperation _operation;

        public:
            Runtime::Array<index> Wait()
            {
                _operation.Wait();
                return std::move(_replies);
            }
        };

        static LookupOperation BeginLookup(const std::shared_ptr<Runtime::CommunicationContext> &control,
                                           const std::vector<IndexLookup> &sets);

        /// Append ghosts in each original local numbering. The source group
        /// order may differ from coupling order. Return the agreed logical
        /// width to members whose local owned extent was zero.
        template <class T, size_t width>
        static void Exchange(const std::shared_ptr<Runtime::CommunicationContext> &control,
                             std::vector<std::optional<EntityHaloRows<T, width>>> &sets)
        {
            static_assert(width > 0 && std::is_arithmetic_v<T>);
            DNDS_check_throw_info(control, "missing halo batch communicator");
            std::vector<Input> inputs;
            control->LocalStage([&]
                                {
                inputs.reserve(sets.size());
                for (const auto &slot : sets)
                {
                    if (!slot)
                    {
                        inputs.push_back({{}, MPI_COMM_NULL, 0});
                        continue;
                    }
                    slot->space.Validate();
                    DNDS_check_throw_info(slot->domain != MPI_COMM_NULL &&
                                          slot->values.size() == size_t(slot->space.NumOwned()) &&
                                          slot->columns <= width && (slot->columns || slot->values.empty()),
                                          "entity halo slot shape mismatch");
                    inputs.push_back({std::cref(slot->space), slot->domain, slot->columns});
                } });
            auto route = Route(control, inputs);
            Runtime::Array<T> source;
            control->LocalStage([&]
                                {
                source = Runtime::Array<T>(Runtime::RowLayout::Dense(route.SourceRows(),width));
                auto write = source.Write();
                index row = 0;
                for (const auto &slot : sets)
                    if (slot)
                        for (const auto &record : slot->values)
                            std::copy_n(record.data(), width, write.BorrowData(row++)); });
            const auto ghosts = Transfer(route, source);
            control->LocalStage([&]
                                {
                const auto read = ghosts.Read();
                index row = 0;
                for (size_t id = 0; id < sets.size(); ++id)
                    if (auto &slot = sets[id])
                    {
                        slot->columns = inputs[id].columns;
                        slot->needsContext = inputs[id].needsContext;
                        slot->values.resize(slot->space.NumLocal());
                        for(index j = slot->space.NumOwned(); j < slot->space.NumLocal(); ++j)
                            std::copy_n(read.BorrowData(row++), width, slot->values[j].data());
                    }
                DNDS_check_throw_info(row == ghosts.RowCount(), "entity halo reply count mismatch"); });
        }
    };
}
