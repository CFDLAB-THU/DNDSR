#pragma once

#include "Geom/DyadicTree/DistributedDyadicTree.hpp"

namespace DNDS::Geom::Cartesian
{
    /// Visit the positive-measure common refinement of two complete leaf
    /// partitions. Only overlapping rank cuts receive data. Payloads are
    /// small integer annotations, e.g. a mask or a requested minimum level.
    template <int dim, class Payload, class Emit>
    Setup::ExchangeCounters VisitOverlaps(const DyadicTree::DistributedDyadicTree<dim> &source,
                                          const DyadicTree::DistributedDyadicTree<dim> &destination,
                                          Payload payload, Emit emit)
    {
        const auto context = source.Context();
        context->Preflight(destination.Context()->SharesResource(*context) &&
                               source.Topology().Height() == destination.Topology().Height() &&
                               source.Codec().Ordering() == destination.Codec().Ordering(),
                           "incompatible Cartesian transition lattices, ordering or ranks");
        using Location = DyadicTree::LeafLocation<dim>;
        const bool same = source.PublicationIdentity() == destination.PublicationIdentity();
        Setup::AgreeControl(context, std::array<uint64_t, 1>{same});
        if (same)
        {
            context->LocalStage([&]
                                {
                for (index row = 0; row < source.OwnedCount(); ++row)
                    emit(row, Location{source.OwnedNode(row), source.Rank(), row}, payload(row)); });
            return {};
        }

        std::vector<std::array<uint64_t, 4>> records;
        std::vector<std::vector<index>> peers;
        context->LocalStage([&]
                            {
            peers.resize(source.Size());
            records.reserve(size_t(source.OwnedCount()));
            const auto &cuts = destination.Directory().Cuts();
            int peer = 0;
            for (index row = 0; row < source.OwnedCount(); ++row)
            {
                const auto key = source.OwnedNode(row);
                const auto interval = source.Codec().Interval(key);
                records.push_back({interval.begin, key.level, uint64_t(row), uint64_t(payload(row))});
                while (cuts[peer + 1] <= interval.begin) ++peer;
                for (int rank = peer; cuts[rank] < interval.end; ++rank)
                    if (cuts[rank] != cuts[rank + 1]) peers[rank].push_back(row);
            } });
        const auto batch = Setup::ExchangeRecords(context, records, peers);
        context->LocalStage([&]
                            {
            const auto read = batch.rows.Read();
            const auto rows = ReadGeometryRows<4>(read);
            index dest = 0;
            const auto range = destination.Directory().RankInterval(destination.Rank());
            uint64_t cursor = range.begin;
            for (int rank = 0; rank < source.Size(); ++rank)
                for (index i = batch.sourceOffsets[rank]; i < batch.sourceOffsets[rank + 1]; ++i)
                {
                    const auto record = rows[i];
                    const auto key = source.Codec().NodeAt(record[0], unsigned(record[1]));
                    const auto old = source.Codec().Interval(key);
                    const auto stop = std::min(old.end, range.end);
                    DNDS_check_throw_info(std::max(old.begin, range.begin) == cursor && stop > cursor, "incomplete source leaf cover");
                    while (cursor < stop)
                    {
                        const auto target = destination.Codec().Interval(destination.OwnedNode(dest));
                        DNDS_check_throw_info(target.Contains(cursor), "inconsistent target leaf cover");
                        emit(dest, Location{key, rank, index(record[2])}, record[3]);
                        cursor = std::min(stop, target.end);
                        if (cursor == target.end) ++dest;
                    }
                }
            DNDS_check_throw_info(cursor == range.end && dest == destination.OwnedCount(), "incomplete Cartesian overlap"); });
        return batch.counters;
    }
}
