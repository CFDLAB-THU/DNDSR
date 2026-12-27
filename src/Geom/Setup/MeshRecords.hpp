#pragma once

#include "Geom/Setup/MeshGroup.hpp"
#include "DNDS/Core/Span.hpp"
#include "DNDS/Runtime/Array/RowBuilder.hpp"
#include "DNDS/Runtime/Communication/SparseBatchExchange.hpp"

namespace DNDS::Geom::Setup
{
    /// Mesh-local sparse integer record. The peer names the destination
    /// before submission and the sender after completion. The provider adds
    /// the group slot to the wire format, never to an entity identifier.
    struct MeshRecord
    {
        int peer;
        index key, value;
        static constexpr int width = 2;
        void Pack(SpanView<index> dst) const
        {
            dst[0] = key;
            dst[1] = value;
        }
        static MeshRecord Unpack(int peer, SpanView<const index> src) { return {peer, src[0], src[1]}; }
    };

    /// One variable-length index message per nonempty peer. Providers
    /// preserve the mesh rank order of lane.outbox and lane.inbox.
    struct PeerMessage
    {
        static constexpr int width = 0;
    };

    /// One count discovery and one transient Runtime transfer for a whole
    /// batch of inverse incidences or row requests. A rank with no outgoing
    /// rows can still receive. No global entity table is materialized.
    template <class Lane, class Record = MeshRecord>
    class MeshRecords
    {
        using Batch = MeshGroup<Lane>;
        static constexpr int columns = 1 + Record::width;
        static constexpr bool variable = std::is_same_v<Record, PeerMessage>;
        using Layout = std::conditional_t<variable, Runtime::RowLayout, Runtime::FixedRows<columns, columns>>;
        Batch &_batch;
        Runtime::Array<index> _incoming;
        Runtime::TransferOperation _pending;
        std::vector<index> _offsets;

        explicit MeshRecords(Batch &batch) : _batch(batch) {}

    public:
        static MeshRecords Submit(Batch &batch)
        {
            MeshRecords round(batch);
            int any = 0;
            for (Lane &lane : batch.members)
                if constexpr (variable)
                {
                    for (const auto &packet : lane.outbox)
                        any |= !packet.empty();
                }
                else
                    any |= !lane.outgoing.empty();
            if constexpr (variable)
                MPI::LocalStage(batch.control, [&]
                                {
                    for(Lane &lane : batch.members)
                    {
                        lane.inbox.clear();
                        lane.inbox.resize(lane.mpi.size);
                        DNDS_check_throw_info(lane.outbox.size()==size_t(lane.mpi.size),"invalid mesh message peer count");
                    } });
            if (!MPI::AllreduceValue<MPI::Reduction::Max>(any, batch.control.comm))
                return round;
            std::vector<std::vector<index>> destinations;
            Runtime::Array<index> source;
            MPI::LocalStage(batch.control, [&]
                            {
                destinations.resize(size_t(batch.control.size));
                if constexpr(variable)
                {
                    std::vector<size_t> sizes;
                    for(Lane &lane : batch.members)
                        for(const auto &packet:lane.outbox)
                            if(!packet.empty()) sizes.push_back(CheckedSize::Add(packet.size(),size_t(1)));
                    source=Runtime::Array<index>(Runtime::RowLayout::Ragged(sizes));
                    auto write=source.Write();
                    index i=0;
                    for(Lane &lane : batch.members)
                    {
                        for(size_t peer=0;peer<lane.outbox.size();++peer)
                        {
                            const auto &packet=lane.outbox[peer];
                            if(packet.empty()) continue;
                            destinations.at(lane.controlRanks.at(peer)).push_back(i);
                            auto *row=write.View().Row(i++);
                            row[0]=index(lane.slot);
                            std::copy(packet.begin(),packet.end(),row+1);
                        }
                        lane.outbox.clear();
                    }
                }
                else
                {
                size_t count = 0;
                for (Lane &lane : batch.members)
                    count = CheckedSize::Add(count, lane.outgoing.size());
                source = Runtime::Array<index>(Runtime::RowLayout::Dense(count, columns));
                auto write = source.Write();
                auto values = write.View<Runtime::FixedRows<columns, columns>>();
                index row = 0;
                for (Lane &lane : batch.members)
                {
                    for (const auto &entry : lane.outgoing)
                    {
                        destinations.at(lane.controlRanks.at(entry.peer)).push_back(row);
                        values(row, 0) = index(lane.slot);
                        entry.Pack({values.Row(row)+1, Record::width});
                        ++row;
                    }
                    lane.outgoing.clear();
                }
                } });
            const auto route = Runtime::SparseBatchExchange::Build(batch.Context(), source.RowCount(), std::move(destinations));
            const Runtime::PayloadPlan payload(route.Route(), source.Layout(), Runtime::ElementSchema::Arithmetic<index>());
            MPI::LocalStage(batch.control, [&]
                            {
                round._offsets = route.ReceiveOffsets();
                round._incoming = Runtime::Array<index>(payload.DestinationLayout()); });
            Runtime::TransferOptions options;
            options.mode = Runtime::TransferMode::Transient;
            options.channel = "mesh-setup-records";
            round._pending = payload.Bind(source, round._incoming, Runtime::TransferTransport::Direct, options).Begin();
            return round;
        }

        /// Common result of the admission vote, including receive-only ranks.
        bool HasPayload() const { return !_offsets.empty(); }

        /// Retire already posted traffic on coordinated rejection. No
        /// unpacking, validation or further inter-rank agreement is allowed.
        void Drain() { _pending.Wait(); }

        void Wait()
        {
            if (_offsets.empty())
                return;
            _pending.Wait();
            MPI::LocalStage(_batch.control, [&]
                            {
                const auto read = _incoming.Read();
                const auto rows = read.View<Layout>();
                for (int r = 0; r < _batch.control.size; ++r)
                    for (index i = _offsets[r]; i < _offsets[r+1]; ++i)
                    {
                        DNDS_check_throw_info(rows.RowSize(i)>0,"missing mesh record envelope");
                        auto &lane = _batch.slots.at(size_t(rows(i, 0)));
                        DNDS_check_throw_info(lane && lane->memberRanks[r] >= 0, "mesh record outside membership");
                        if constexpr(variable)
                        {
                            auto &packet=lane->inbox.at(lane->memberRanks[r]);
                            DNDS_check_throw_info(packet.empty() && rows.RowSize(i)>1, "duplicate or empty mesh message");
                            packet.assign(rows.Row(i)+1,rows.Row(i)+rows.RowSize(i));
                        }
                        else lane->received.push_back(Record::Unpack(lane->memberRanks[r],{rows.Row(i)+1, Record::width}));
                    } });
        }
    };
}
