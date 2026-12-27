#pragma once

#include "ReceiverCredits.hpp"
#include <optional>

namespace DNDS::Geom::Setup
{
    struct RoundCounters
    {
        uint64_t rounds = 0, peakRequests = 0, peakServed = 0, peakReplyBytes = 0, peakQueuedBytes = 0;
        ExchangeCounters controls, requests, replies;
    };

    /// One packet per request slot, including any local slots retained by
    /// the caller. Only accepted packets enter the batch. Refill the queue
    /// after consumption to allow keyed continuations without extra epochs.
    template <class Packet, class Next, class Process>
    void ForBatches(const std::shared_ptr<Runtime::CommunicationContext> &context,
                    size_t capacity, Next next, Process process, RoundCounters &stats)
    {
        const MPIInfo mpi(context->Communicator());
        AgreeControl(context, std::array<uint64_t, 1>{capacity});
        context->Preflight(capacity > 0 && capacity <= size_t(INT_MAX), "invalid setup query batch capacity");
        std::vector<Packet> pending;
        bool done = false;
        for (;;)
        {
            std::vector<size_t> counts;
            context->LocalStage([&]
                                {
                counts.assign(mpi.size,0);
                while(!done && pending.size()<capacity)
                {
                    auto packet=next();
                    if(!packet) done=true;
                    else pending.emplace_back(std::move(*packet));
                }
                for(const auto &request:pending)
                {
                    DNDS_check_throw_info(request.first>=0 && request.first<mpi.size,
                                          "invalid remote setup peer");
                    ++counts[request.first];
                }
                stats.peakQueuedBytes=std::max<uint64_t>(stats.peakQueuedBytes,pending.size()*sizeof(Packet)); });
            // A small global batch cannot overload a receiver, even if all
            // proposals target one peer. It needs no grant exchange.
            const auto global = MPI::AllreduceValue<MPI::Reduction::Sum>(uint64_t(pending.size()), mpi.comm);
            if (!global)
                break;
            std::vector<size_t> grants;
            if (global <= capacity)
                grants = std::move(counts);
            else
                grants = AllocateReceiverCredits(context, counts, capacity, stats.rounds, stats.controls);
            ++stats.rounds;
            std::vector<Packet> sent;
            std::vector<std::vector<index>> peers;
            context->LocalStage([&]
                                {
                peers.resize(mpi.size);
                size_t retained=0;
                for(const auto &request:pending)
                {
                    auto &left=grants[request.first];
                    if(!left) { pending[retained++]=request; continue; }
                    --left;
                    peers[request.first].push_back(index(sent.size()));
                    sent.push_back(request);
                }
                pending.resize(retained); });
            const auto route = Runtime::SparseBatchExchange::Build(context, index(sent.size()), std::move(peers));
            process(sent, route);
            done = false;
        }
    }

    /// Remote pull only. Each proposal has one destination and exactly one
    /// (possibly empty) reply row. A fan-out uses distinct proposal slots.
    /// The caller enumerates incrementally, retaining only its own cursor.
    /// Size each reply for the worst case or split into separately keyed
    /// chunks before proposing it. No reply can consume the next row's credit.
    template <size_t width, class Next, class Execute, class Consume>
    void PullRows(const std::shared_ptr<Runtime::CommunicationContext> &context,
                  size_t requestBytes, size_t replyBytes, size_t maxRowWords, Next next, Execute execute,
                  Consume consume, RoundCounters &stats)
    {
        using Record = std::array<uint64_t, width>;
        using Packet = std::pair<int, Record>;
        const MPIInfo mpi(context->Communicator());
        AgreeControl(context, std::array<uint64_t, 4>{width, requestBytes, replyBytes, maxRowWords});
        context->Preflight(maxRowWords > 0 && requestBytes >= sizeof(Record) &&
                               maxRowWords <= replyBytes / sizeof(uint64_t),
                           "a setup query or response does not fit a round");
        const auto capacity = std::min(requestBytes / sizeof(Record), replyBytes / sizeof(uint64_t) / maxRowWords);
        ForBatches<Packet>(context, capacity, std::move(next), [&](const auto &sent, const auto &route)
                           {
            Runtime::Array<uint64_t> requests;
            context->LocalStage([&]{
                requests=Runtime::BuildArrayRows<uint64_t>(sent.size(),[](size_t){return width;},
                    [&](size_t i,auto dst){std::copy_n(sent[i].second.begin(),width,dst.begin());},width);
            });
            const auto incoming=Transfer(route.Route(),requests);
            if constexpr(std::is_same_v<Consume,std::nullptr_t>)
            {
                context->LocalStage([&]{
                    const auto read=incoming.Read();
                    for(size_t i=0;i<incoming.RowCount();++i) execute(read.View().Row(i));
                    stats.peakRequests=std::max<uint64_t>(sent.size(),stats.peakRequests);
                    stats.peakServed=std::max<uint64_t>(incoming.RowCount(),stats.peakServed);
                    stats.requests.issuedRows+=sent.size();
                    stats.requests.sentRows+=sent.size();
                    stats.requests.receivedRows+=incoming.RowCount();
                    stats.requests.sentBytes+=sent.size()*sizeof(Record);
                    stats.requests.receivedBytes+=incoming.RowCount()*sizeof(Record);
                    stats.requests.countMetadataBytes+=2*uint64_t(mpi.size)*sizeof(index);
                });
            }
            else
            {
            Runtime::Array<uint64_t> responses;
            context->LocalStage([&] {
                DNDS_check_throw_info(incoming.RowCount()<=capacity,"setup query credit exceeded");
                const auto read=incoming.Read();
                Runtime::RowBuilder builder(incoming.RowCount(),sizeof(uint64_t));
                size_t total=0;
                std::vector<uint64_t> reply;
                for(size_t row=0;row<incoming.RowCount();++row)
                {
                    reply.clear();
                    execute(read.View().Row(row),reply);
                    DNDS_check_throw_info(reply.size()<=maxRowWords,"setup reply exceeds agreed maximum");
                    builder.ResizeRow(row,reply.size());
                    if(!reply.empty()) std::copy(reply.begin(),reply.end(),builder.Row<uint64_t>(row).data);
                    total+=reply.size();
                }
                responses=Runtime::Array<uint64_t>::FromSharedStorage(builder.Commit());
                stats.peakRequests=std::max<uint64_t>(sent.size(),stats.peakRequests);
                stats.peakServed=std::max<uint64_t>(incoming.RowCount(),stats.peakServed);
                stats.requests.issuedRows+=sent.size();
                stats.requests.sentRows+=sent.size();
                stats.requests.receivedRows+=incoming.RowCount();
                stats.requests.sentBytes+=sent.size()*sizeof(Record);
                stats.requests.receivedBytes+=incoming.RowCount()*sizeof(Record);
                stats.requests.countMetadataBytes+=2*uint64_t(mpi.size)*sizeof(index);
                stats.replies.issuedRows+=incoming.RowCount();
                stats.replies.sentRows+=incoming.RowCount();
                stats.replies.sentBytes+=total*sizeof(uint64_t);
                stats.peakReplyBytes=std::max<uint64_t>(stats.peakReplyBytes,total*sizeof(uint64_t));
            });
            const auto received=Transfer(route.Route().Reverse(),responses);
            context->LocalStage([&] {
                const auto read=received.Read();
                DNDS_check_throw_info(received.RowCount()==sent.size(),"missing setup query completion");
                size_t total=0;
                for(size_t slot=0;slot<sent.size();++slot)
                {
                    const auto row=read.BorrowRow(slot);
                    total+=row.size();
                    consume(sent[slot].first,sent[slot].second,row);
                }
                stats.replies.receivedRows+=sent.size();
                stats.replies.receivedBytes+=total*sizeof(uint64_t);
                stats.peakReplyBytes=std::max<uint64_t>(stats.peakReplyBytes,total*sizeof(uint64_t));
            });
            } }, stats);
    }

    template <size_t width, class Next, class Execute>
    void SendRows(const std::shared_ptr<Runtime::CommunicationContext> &context, size_t bytes, Next next, Execute execute, RoundCounters &stats)
    {
        PullRows<width>(context, bytes, bytes, 1, std::move(next), std::move(execute), nullptr, stats);
    }
}
