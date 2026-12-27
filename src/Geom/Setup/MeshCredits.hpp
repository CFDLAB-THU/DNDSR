#pragma once
#include "MeshRecords.hpp"
#include "RecordBatch.hpp"

namespace DNDS::Geom::Setup
{
    /// One bounded round across all mesh slots. A source retains unsent
    /// proposals until granted. Each receiver rotates the first sender and
    /// grants at most that mesh's own capacity, even for all-to-one traffic.
    /// A full queue on one mesh cannot consume another mesh's allowance.
    /// This is transient setup state. The controller owns the payload call.
    template <class Lane>
    class MeshCredits
    {
        using Group = MeshGroup<Lane>;
        using Offer = std::array<uint64_t, 2>; // slot, rows
        struct Counts
        {
            size_t capacity = 0;
            std::vector<size_t> offered, granted;
            ExchangeCounters controls;
        };
        std::vector<Counts> counts;
        std::vector<uint64_t> totals;

        template <bool reply>
        void Exchange(Group &group)
        {
            std::vector<Offer> rows;
            std::vector<std::vector<index>> destinations;
            MPI::LocalStage(group.control, [&]
                            {
                destinations.resize(group.control.size);
                for (Lane &lane : group.members)
                {
                    auto &c = counts[lane.slot];
                    if (totals[lane.slot] <= c.capacity) continue;
                    const auto &send = reply ? c.granted : c.offered;
                    for (int peer = 0; peer < lane.mpi.size; ++peer)
                        if (send[peer])
                        {
                            destinations.at(lane.controlRanks[peer]).push_back(index(rows.size()));
                            rows.push_back({lane.slot, send[peer]});
                            ++c.controls.issuedRows;
                            if (peer != lane.mpi.rank)
                            {
                                ++c.controls.sentRows;
                                c.controls.sentBytes += sizeof(Offer);
                            }
                        }
                    c.granted.assign(lane.mpi.size, 0);
                } });
            auto incoming = ExchangeRecords(group.Context(), rows, std::move(destinations));
            MPI::LocalStage(group.control, [&]
                            {
                auto read = incoming.rows.Read();
                for (int sender = 0; sender < group.control.size; ++sender)
                    for (index i = incoming.sourceOffsets[sender]; i < incoming.sourceOffsets[sender+1]; ++i)
                    {
                        const size_t slot = read.View()(i,0);
                        const auto &lane = group.slots.at(slot);
                        DNDS_check_throw_info(lane && lane->memberRanks[sender] >= 0, "credit outside mesh membership");
                        const auto peer = lane->memberRanks[sender];
                        auto &c = counts[slot];
                        const auto n = read.View()(i,1);
                        DNDS_check_throw_info(n && n <= c.capacity && !c.granted[peer] && (!reply || n <= c.offered[peer]),
                                              "invalid mesh credit");
                        c.granted[peer] = size_t(n);
                        if (sender != group.control.rank)
                        {
                            ++c.controls.receivedRows;
                            c.controls.receivedBytes += sizeof(Offer);
                        }
                    } });
        }

    public:
        /// Next supplies only a local proposal. Return false collectively when
        /// there is no work. Every member, including a receive-only rank, must
        /// enter the following payload phase on true.
        template <class... Args>
        bool Prepare(Group &group, uint64_t round, const Args &...args)
        {
            if (group.slots.empty())
                return false;
            MPI::LocalStage(group.control, [&]
                            {
                counts.resize(group.slots.size());
                totals.assign(group.slots.size(),0);
                for (Lane &lane : group.members)
                {
                    auto &c = counts[lane.slot];
                    c.capacity = lane.Capacity(args...);
                    DNDS_check_throw_info(c.capacity && c.capacity <= size_t(INT64_MAX) / size_t(lane.mpi.size),
                                          "invalid mesh credit capacity");
                    while (lane.pending.size() < c.capacity)
                    {
                        auto packet = lane.Next(args...);
                        if (!packet) break;
                        lane.pending.push_back(std::move(*packet));
                    }
                    totals[lane.slot] = lane.pending.size();
                } });
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<uint64_t>{totals.data(), totals.size()}, group.control.comm);
            if (std::none_of(totals.begin(), totals.end(), [](auto n)
                             { return n != 0; }))
                return false;
            int needGrants = 0;
            MPI::LocalStage(group.control, [&]
                            {
                for (Lane &lane : group.members)
                {
                    auto &c = counts[lane.slot];
                    c.offered.assign(lane.mpi.size,0);
                    for (const auto &packet : lane.pending) ++c.offered.at(packet.peer);
                    if (totals[lane.slot] <= c.capacity) c.granted = c.offered;
                    else needGrants = 1;
                } });
            if (MPI::AllreduceValue<MPI::Reduction::Max>(needGrants, group.control.comm))
            {
                Exchange<false>(group);
                for (Lane &lane : group.members)
                {
                    auto &c = counts[lane.slot];
                    if (totals[lane.slot] <= c.capacity)
                        continue;
                    size_t remaining = c.capacity;
                    for (int i = 0; i < lane.mpi.size; ++i)
                    {
                        auto &n = c.granted[(round + uint64_t(i)) % uint64_t(lane.mpi.size)];
                        n = std::min(n, remaining);
                        remaining -= n;
                    }
                }
                Exchange<true>(group);
            }
            return true;
        }

        /// Emit only granted proposals in original issue order. A reply to a
        /// granted request must fit the capacity assumed by the submitting lane.
        template <class Emit>
        void Pack(Lane &lane, Emit emit)
        {
            auto &c = counts[lane.slot];
            size_t retained = 0;
            for (size_t i = 0; i < lane.pending.size(); ++i)
            {
                auto &packet = lane.pending[i];
                auto &remaining = c.granted.at(packet.peer);
                if (remaining)
                {
                    --remaining;
                    emit(packet);
                }
                else
                {
                    if (retained != i)
                        lane.pending[retained] = std::move(packet);
                    ++retained;
                }
            }
            lane.pending.erase(lane.pending.begin() + retained, lane.pending.end());
        }
        bool Active(const Lane &lane) const { return totals[lane.slot] != 0; }
        const ExchangeCounters &Traffic(const Lane &lane) const { return counts[lane.slot].controls; }
    };

    template <class Lane, class... Args>
    bool ExchangeCredited(MeshGroup<Lane> &group, uint64_t round, const Args &...args)
    {
        MeshCredits<Lane> credits;
        if (!credits.Prepare(group, round, args...))
            return false;
        MPI::LocalStage(group.control, [&]
                        {
            for (Lane &lane : group.members)
                credits.Pack(lane,[&](auto &packet) { lane.outgoing.push_back(std::move(packet)); }); });
        using Record = typename decltype(std::declval<Lane>().outgoing)::value_type;
        auto pending = MeshRecords<Lane, Record>::Submit(group);
        pending.Wait();
        return true;
    }
}
