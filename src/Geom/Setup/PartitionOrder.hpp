#pragma once

#include "Geom/Setup/PartitionRows.hpp"

namespace DNDS::Geom::Setup
{
    /// Reuse an admitted domain route in a control-wide PayloadRound.
    /// Preserve each peer's row order and scatter receives into the original
    /// destination order. Retain this object at a stable address and do not
    /// reassign it until all columns have completed.
    class PartitionOrder
    {
        std::vector<index> _sendOffsets, _send, _receiveOffsets, _receive;
        index _sourceRows = -1;

    public:
        /// A gather may omit or repeat sources, for example dense legacy
        /// archives with holes. A permutation covers both sides exactly once.
        void Assign(const Runtime::RowTransferPlan &plan, bool requirePermutation = false)
        {
            DNDS_check_throw_info(plan.Valid() && !plan.HasCollisions(), "invalid partition route or repeated destination");
            const auto flatten = [](const auto &peers, auto &offsets, auto &rows)
            {
                offsets.assign(1, 0);
                rows.clear();
                for (const auto &peer : peers)
                {
                    rows.insert(rows.end(), peer.begin(), peer.end());
                    offsets.push_back(index(rows.size()));
                }
            };
            flatten(plan.SendRows(), _sendOffsets, _send);
            flatten(plan.ReceiveRows(), _receiveOffsets, _receive);
            DNDS_check_throw_info(index(_receive.size()) == plan.DestinationRows(), "partition route misses destination rows");
            if (requirePermutation)
                DNDS_check_throw_info(index(_send.size()) == plan.SourceRows() && !plan.Reverse().HasCollisions(),
                                      "partition route is not a permutation");
            _sourceRows = plan.SourceRows();
        }

        template <class T>
        PartitionColumn<T> Column(const Runtime::Array<T> &source, Runtime::Array<T> &output) const &
        {
            DNDS_check_throw_info(source.RowCount() == _sourceRows, "partition route source row count differs");
            return {source, output, _sendOffsets, _send, _receiveOffsets, {}, std::cref(_receive)};
        }
        template <class T>
        PartitionColumn<T> Column(const Runtime::Array<T> &, Runtime::Array<T> &) const && = delete;
    };
}
