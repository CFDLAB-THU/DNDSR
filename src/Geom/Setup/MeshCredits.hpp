#pragma once
#include "MeshRecords.hpp"
#include "RecordBatch.hpp"
#include <numeric>
#include "DNDS/Core/CommunicationAnnotations.hpp"

namespace DNDS::Geom::Setup
{
    /// The unit is one worst-case wire record of the provider. A query
    /// with a larger reply reserves enough units for that reply as well.
    struct MeshCreditLimit
    {
        size_t rows, units;
        MeshCreditLimit(size_t rows, size_t units = 1) : rows(rows), units(units) {}
    };

    /// Each rank shares the largest local allowance across its mesh slots,
    /// independently for proposals and grants. The per-slot limit also holds.
    /// Only control counts scale with peer memberships. Retained proposals
    /// are charged before refilling. A receiver rotates both slot and peer
    /// priority and can serve a different set of slots from a sender.
    template <class Lane>
    class MeshCredits
    {
        using Group = MeshGroup<Lane>;
        using Offer = std::array<uint64_t, 2>; // slot, rows
        struct Counts
        {
            MeshCreditLimit limit{0};
            std::vector<size_t> offered, granted;
            ExchangeCounters controls;
            size_t accepted = 0;
        };
        std::vector<Counts> counts;
        std::vector<uint64_t> totals;

        size_t budget = 0;

        // Give each member a share, then lend unused space to ready work.
        // If there are fewer credits than slots, the second pass starts at
        // a different slot each round. Never skip completion on that basis.
        template <bool grant, class... Args>
        DNDS_LOCAL_OPERATOR void Share(const std::vector<std::reference_wrapper<Lane>> &members,
                                       uint64_t round, size_t remaining, const Args &...args)
        {
            const size_t n = members.size();
            if (!n)
                return;
            const auto first = size_t(round % n);
            const size_t share = remaining / n;
            for (size_t pass = 0; pass < 2 && remaining; ++pass)
                for (size_t i = 0; i < n && remaining; ++i)
                {
                    Lane &lane = members[(first + i) % n];
                    const auto &limit = counts[lane.slot].limit;
                    // A wide reply may cost more than its equal share.
                    const size_t target = i ? share : std::max(share, limit.units);
                    const size_t rows = (pass ? remaining : std::min(target, remaining)) / limit.units;
                    if (!rows)
                        continue;
                    auto &c = counts[lane.slot];
                    if constexpr (grant)
                    {
                        const size_t requested = std::accumulate(c.granted.begin(), c.granted.end(), size_t(0));
                        const auto take = std::min(rows, std::min(requested, limit.rows) - c.accepted);
                        c.accepted += take;
                        remaining -= take * limit.units;
                    }
                    else
                    {
                        const auto before = lane.pending.size();
                        const auto count = std::min(rows, limit.rows - before);
                        while (lane.pending.size() - before < count)
                        {
                            auto packet = lane.Next(args...);
                            if (!packet)
                                break;
                            lane.pending.push_back(std::move(*packet));
                        }
                        remaining -= (lane.pending.size() - before) * limit.units;
                    }
                }
        }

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
                    if (!totals[lane.slot]) continue;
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
            if (!group.members.empty())
                counts[group.members.front().get().slot].controls.countMetadataBytes += incoming.counters.countMetadataBytes;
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
                        DNDS_check_throw_info(n && n <= c.limit.rows && !c.granted[peer] && (!reply || n <= c.offered[peer]),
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
            budget = 0;
            if (group.slots.empty())
                return false;
            MPI::LocalStage(group.control, [&]
                            {
                counts.assign(group.slots.size(), Counts{});
                totals.assign(group.slots.size(),0);
                size_t held = 0;
                for (Lane &lane : group.members)
                {
                    auto &c = counts[lane.slot];
                    c.limit = lane.Capacity(args...);
                    const auto &limit = c.limit;
                    DNDS_check_throw_info(limit.rows && limit.units && limit.rows <= size_t(INT64_MAX) / size_t(lane.mpi.size)
                                          && lane.pending.size() <= limit.rows, "invalid mesh credit capacity");
                    budget = std::max(budget, CheckedSize::Multiply(limit.rows, limit.units));
                    held = CheckedSize::Add(held, CheckedSize::Multiply(lane.pending.size(), limit.units));
                }
                DNDS_check_throw_info(held <= budget, "retained mesh requests exceed the shared pool");
                Share<false>(group.members, round, budget - held, args...);
                for (Lane &lane : group.members)
                    totals[lane.slot] = lane.pending.size(); });
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<uint64_t>{totals.data(), totals.size()}, group.control.comm);
            if (std::none_of(totals.begin(), totals.end(), [](auto n)
                             { return n != 0; }))
                return false;
            // Skip negotiation only when every possible receiver can absorb
            // every offer on every mesh it participates in, all at once.
            int needGrants = 0;
            MPI::LocalStage(group.control, [&]
                            {
                size_t available = budget;
                for (Lane &lane : group.members)
                {
                    auto &c = counts[lane.slot];
                    c.offered.assign(lane.mpi.size,0);
                    for (const auto &packet : lane.pending) ++c.offered.at(packet.peer);
                    const auto total = totals[lane.slot];
                    if (total > std::min(c.limit.rows, available / c.limit.units))
                        needGrants = 1;
                    else
                        available -= size_t(total) * c.limit.units;
                    c.granted = c.offered;
                } });
            if (MPI::AllreduceValue<MPI::Reduction::Max>(needGrants, group.control.comm))
            {
                Exchange<false>(group);
                MPI::LocalStage(group.control, [&]
                                {
                    // First allocate per-slot counts. Preserve peer requests
                    // until the second pass has redistributed spare credits.
                    Share<true>(group.members, round, budget);
                    for (Lane &lane : group.members)
                    {
                        auto &c = counts[lane.slot];
                        size_t remaining = c.accepted;
                        const size_t first = (round / group.members.size()) % c.granted.size();
                        for (size_t i = 0; i < c.granted.size(); ++i)
                        {
                            auto &n = c.granted[(first + i) % c.granted.size()];
                            n = std::min(n, remaining);
                            remaining -= n;
                        }
                    } });
                Exchange<true>(group);
            }
            return true;
        }

        /// Emit only granted proposals in original issue order. A reply to a
        /// granted request must fit the capacity assumed by the submitting lane.
        template <class Emit>
        DNDS_LOCAL_OPERATOR void Pack(Lane &lane, Emit emit)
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
            // A slot may have borrowed the entire pool earlier. Do not let
            // high-water capacities accumulate when the next slot borrows it.
            if (counts.size() > 1 && retained < lane.pending.capacity() - retained)
                decltype(lane.pending)(std::make_move_iterator(lane.pending.begin()),
                                       std::make_move_iterator(lane.pending.end()))
                    .swap(lane.pending);
        }

        /// Once a fixed-record round is consumed, return its buffers to the
        /// shared allowance. A single slot can reuse them on the next round.
        static void ReleaseRecords(Group &group)
        {
            if (group.members.size() <= 1)
                return;
            for (Lane &lane : group.members)
            {
                DNDS_check_throw_info(lane.received.empty() && lane.outgoing.empty(),
                                      "mesh payload was not consumed before the next round");
                decltype(lane.outgoing){}.swap(lane.outgoing);
                decltype(lane.received){}.swap(lane.received);
            }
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
