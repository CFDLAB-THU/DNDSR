#pragma once
#include "Cauchy/Core/FieldTransferRound.hpp"
#include "Cauchy/Discretization/SpatialPreparation.hpp"
#include "CFV/Transition/DerivedDataTransfer.hpp"
#include <type_traits>

namespace DNDS::Cauchy
{
    /// Allocate a detached partition with the same physical grouping, logical
    /// component map and per-field storage policy. No payload is transferred.
    class FieldMigration
    {
        const FiniteVolume &_destination;

    public:
        explicit FieldMigration(const FiniteVolume &destination) : _destination(destination) {}
        EquationDofs Allocate(const EquationDofs &source) const
        {
            Algebra::DofBundle fields(_destination.Metrics().Space());
            for (index i = 0; i < source.PhysicalFieldNumber(); ++i)
                fields.Add(source.Fields().Name(i), _destination.Metrics().BuildField(source.PhysicalField(i).Owned().Layout()));
            return source.RebindPartition(std::move(fields));
        }
    };

    /// Construction and Add are local. Admit them together across the control
    /// group before Execute. Retain the plans, transfers and detached destination
    /// fields at stable addresses until completion. Empty owners declare the
    /// same fields in the same order as their peers. Nonmembers leave slots empty.
    class FieldMigrationBatch
    {
        struct Record
        {
            CFV::DerivedDataTransfer &transfer;
            std::string name;
            uint64_t bytes;
        };
        const Runtime::CommunicationContext &_control;
        RankExecution &_rank;
        Runtime::FixedBindingBatch::Requests _owned;
        std::vector<std::vector<SpatialPreparation::Halo>> _halos;
        std::vector<Record> _records;

    public:
        FieldMigrationBatch(const Runtime::CommunicationContext &control, RankExecution &rank, size_t slots)
            : _control(control), _rank(rank), _owned(slots), _halos(slots) {}

        /// Bare cell arrays have no halo. Pressure component labels remain on
        /// the host even when the numerical fields share a CUDA rank.
        template <class T>
        void Add(size_t slot, const FiniteVolume &plan, CFV::DerivedDataTransfer &transfer,
                 Runtime::Array<T> &destination, const Runtime::Array<T> &source, const std::string &name)
        {
            static_assert(std::is_same_v<T, real> || std::is_same_v<T, index>);
            const auto &route = transfer.Cells();
            DNDS_check_throw_info(slot < _owned.size() && !name.empty() && route.DestinationRows() == plan.Metrics().NumCell(),
                                  "invalid migration slot, field name or destination cell route");
            const auto width = source.Layout().Width();
            const auto bytes = IndexBounds::Multiply<uint64_t>(route.DestinationRows(),
                                                               IndexBounds::Multiply<uint64_t>(width, sizeof(T), "derived row bytes"), "derived cell bytes");
            Runtime::TransferOptions options;
            options.channel = "Cauchy/migration/" + name;
            const bool host = source.GetDevice() == Runtime::Device::Host() && destination.GetDevice() == Runtime::Device::Host();
            const auto transport = host ? Runtime::TransferTransport::Direct : Runtime::TransferTransport::HostPacked;
            _owned[slot].emplace_back(route, source, destination, transport, std::move(options));
            _records.push_back({transfer, name, bytes});
        }

        void Add(size_t slot, const FiniteVolume &plan, CFV::DerivedDataTransfer &transfer,
                 EquationDofs &destination, const EquationDofs &source)
        {
            source.Validate();
            destination.RequireSchema(source.Schema());
            DNDS_check_throw_info(destination.PhysicalFieldNumber() == source.PhysicalFieldNumber(), "migration changed equation field grouping");
            for (index i = 0; i < source.BlockNumber(); ++i)
            {
                const auto old = source.LocateBlock(i), target = destination.LocateBlock(i);
                DNDS_check_throw_info(old.physicalField == target.physicalField && old.firstComponent == target.firstComponent,
                                      "migration changed logical component mapping");
            }
            for (index i = 0; i < source.PhysicalFieldNumber(); ++i)
            {
                auto &target = destination.PhysicalField(i);
                const auto &old = source.PhysicalField(i);
                DNDS_check_throw_info(target.Width() == old.Width() && destination.Fields().Name(i) == source.Fields().Name(i),
                                      "migration changed field width or physical name");
                Add(slot, plan, transfer, target.Owned(), old.Owned(), source.Fields().Name(i));
                _halos[slot].push_back({plan, target});
            }
        }

        /// Compile both schedules before touching candidate values. Each round
        /// submits every local group before waiting. Failed admission drops the
        /// temporary bindings and their tag reservations without recording a move.
        void Execute()
        {
            const MPIInfo control(_control.Communicator());
            auto owned = Runtime::FixedBindingBatch::Prepare(control, _owned);
            auto halos = SpatialPreparation::BindHalos(control, _halos);
            ExchangeFieldRound(_control, _rank, owned);
            ExchangeFieldRound(_control, _rank, halos);
            _control.LocalStage([&]
                                {
                for (auto &record : _records)
                    record.transfer.Record(std::move(record.name), record.bytes, true); },
                                "migration records failed on another rank");
            _records.clear();
            for (auto &slot : _owned)
                slot.clear();
            for (auto &slot : _halos)
                slot.clear();
        }
    };
}
