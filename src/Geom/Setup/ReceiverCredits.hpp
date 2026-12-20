#pragma once

#include "RecordBatch.hpp"
#include <algorithm>
#include <limits>

namespace DNDS::Geom::Setup
{
    namespace CreditDetail
    {
        inline std::vector<size_t> ExchangeCounts(const std::shared_ptr<Runtime::CommunicationContext> &context,
                                                  const std::vector<size_t> &counts, ExchangeCounters &measured)
        {
            std::vector<std::array<uint64_t, 1>> rows;
            std::vector<std::vector<index>> destinations;
            context->LocalStage([&]
                                {
                destinations.resize(counts.size());
                for (size_t peer = 0; peer < counts.size(); ++peer)
                    if (counts[peer])
                    {
                        destinations[peer].push_back(index(rows.size()));
                        rows.push_back({counts[peer]});
                    } });
            const auto incoming = ExchangeRecords(context, rows, destinations);
            std::vector<size_t> result;
            context->LocalStage([&]
                                {
                measured += incoming.counters;
                result.assign(counts.size(), 0);
                const auto read = incoming.rows.Read();
                for (size_t peer = 0; peer < counts.size(); ++peer)
                {
                    const index begin = incoming.sourceOffsets[peer], end = incoming.sourceOffsets[peer + 1];
                    DNDS_check_throw_info(end - begin <= 1, "duplicate peer credit controls");
                    if (begin != end)
                    {
                        const auto value = read.View()(begin, 0);
                        DNDS_check_throw_info(value <= std::numeric_limits<size_t>::max(), "credit count exceeds local size");
                        result[peer] = size_t(value);
                    }
                } });
            return result;
        }
    }

    /// Matching setup collective: count-only proposals and receiver grants.
    /// Returned entries limit sends to each peer; every receiver grants at
    /// most budget rows in total. Sources retain their ungranted rows. The
    /// round rotates receiver priority; it must agree across all ranks.
    /// Payloads remain ordinary Runtime sparse routes, never sent here.
    inline std::vector<size_t> AllocateReceiverCredits(
        const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<size_t> &proposals, size_t budget, uint64_t round, ExchangeCounters &measured)
    {
        context->LocalStage([&]
                            {
            const MPIInfo mpi(context->Communicator());
            DNDS_check_throw_info(proposals.size() == size_t(mpi.size) && budget > 0, "invalid receiver credit budget or peer count"); });
        const auto offered = CreditDetail::ExchangeCounts(context, proposals, measured);
        std::vector<size_t> grants;
        context->LocalStage([&]
                            {
            grants.assign(proposals.size(), 0);
            size_t remaining = budget;
            const size_t first = round % proposals.size();
            for (size_t slot = 0; slot < proposals.size(); ++slot)
            {
                const size_t peer = (first + slot) % proposals.size();
                grants[peer] = std::min(offered[peer], remaining);
                remaining -= grants[peer];
            } });
        auto result = CreditDetail::ExchangeCounts(context, grants, measured);
        context->LocalStage([&]
                            {
            for (size_t peer = 0; peer < result.size(); ++peer)
                DNDS_check_throw_info(result[peer] <= proposals[peer], "receiver granted unproposed requests"); });
        return result;
    }
}
