#pragma once

#include "DNDS/Runtime/Array/RowBuilder.hpp"
#include "DNDS/Runtime/Communication/SparseBatchExchange.hpp"
#include <array>
#include <string>

namespace DNDS::Geom::Setup
{
    /// One-time host transfer of a typed column on an already agreed row route.
    template <class T>
    Runtime::Array<T> Transfer(const Runtime::RowTransferPlan &route, const Runtime::Array<T> &source)
    {
        const Runtime::PayloadPlan payload(route, source.Layout(), Runtime::ElementSchema::For<T>());
        Runtime::Array<T> result;
        route.Context()->LocalStage([&]
                                    { result = Runtime::Array<T>(payload.DestinationLayout()); });
        Runtime::TransferOptions options;
        options.mode = Runtime::TransferMode::Transient;
        auto binding = payload.Bind(source, result, Runtime::TransferTransport::Direct, options);
        binding.Begin().Wait();
        return result;
    }

    struct ExchangeCounters
    {
        uint64_t issuedRows = 0, sentRows = 0, receivedRows = 0;
        uint64_t sentBytes = 0, receivedBytes = 0, countMetadataBytes = 0;

        ExchangeCounters &operator+=(const ExchangeCounters &other)
        {
            issuedRows += other.issuedRows;
            sentRows += other.sentRows;
            receivedRows += other.receivedRows;
            sentBytes += other.sentBytes;
            receivedBytes += other.receivedBytes;
            countMetadataBytes += other.countMetadataBytes;
            return *this;
        }
    };

    template <size_t width>
    void AgreeControl(const std::shared_ptr<Runtime::CommunicationContext> &context,
                      const std::array<uint64_t, width> &local)
    {
        auto lower = local, upper = local;
        MPI::AllreduceInPlace<MPI::Reduction::Min>(lower, context->Communicator());
        MPI::AllreduceInPlace<MPI::Reduction::Max>(upper, context->Communicator());
        context->Preflight(lower == upper, "tree setup phase/control disagreement");
    }

    /// Exact agreement for small variable-size control descriptions (for
    /// example rational body poses). No hash collision can hide a difference.
    /// This is replicated metadata, never a mesh/entity transfer mechanism.
    inline void AgreeControl(const std::shared_ptr<Runtime::CommunicationContext> &context,
                             const std::string &local)
    {
        AgreeControl(context, std::array<uint64_t, 1>{local.size()});
        std::vector<uint64_t> encoded, lower;
        context->LocalStage([&]
                            {
            encoded.assign(local.size() / 8 + (local.size() % 8 != 0), 0);
            for (size_t i = 0; i < local.size(); ++i)
                encoded[i / 8] |= uint64_t(static_cast<unsigned char>(local[i])) << (8 * (i % 8));
            lower = encoded; });
        MPI::AllreduceInPlace<MPI::Reduction::Min>(MPI::ContiguousView<uint64_t>{lower.data(), lower.size()}, context->Communicator());
        context->Preflight(lower == encoded, "tree setup variable control disagreement");
    }

    template <class T>
    struct ReceivedBatch
    {
        Runtime::Array<T> rows;
        std::vector<index> sourceOffsets;
        ExchangeCounters counters;
    };

    /// CPU setup adapter for arithmetic record fields. Caller appends records
    /// in a LocalStage, joins producers, then enters this matching collective.
    /// Width is fixed per protocol, peer counts are dynamic. No object bytes,
    /// independent MPI backend or per-record Array allocation is introduced.
    template <class T, size_t width>
    ReceivedBatch<T> ExchangeRecords(const std::shared_ptr<Runtime::CommunicationContext> &context,
                                     const std::vector<std::array<T, width>> &records,
                                     std::vector<std::vector<index>> destinations)
    {
        static_assert(std::is_arithmetic_v<T> && width > 0);
        DNDS_check_throw_info(context, "setup record exchange requires a context");
        const MPIInfo mpi(context->Communicator());
        Runtime::Array<T> source;
        ExchangeCounters counters;
        context->LocalStage([&]
                            {
            DNDS_check_throw_info(destinations.size() == size_t(mpi.size), "setup destination count differs from communicator");
            source = Runtime::BuildArrayRows<T>(records.size(), [](size_t) { return width; },
                [&](size_t row, auto output) { std::copy_n(records[row].begin(), width, output.begin()); }, width);
            counters.issuedRows = records.size();
            for (int peer = 0; peer < mpi.size; ++peer)
                if (peer != mpi.rank)
                    counters.sentRows += destinations[size_t(peer)].size();
            counters.sentBytes = counters.sentRows * width * sizeof(T);
            counters.countMetadataBytes = 2 * uint64_t(mpi.size) * sizeof(index); });
        const auto route = Runtime::SparseBatchExchange::Build(context, source.RowCount(), std::move(destinations));
        auto received = route.Exchange(source);
        const auto &offsets = route.ReceiveOffsets();
        counters.receivedRows = uint64_t(received.RowCount() - (offsets[size_t(mpi.rank) + 1] - offsets[size_t(mpi.rank)]));
        counters.receivedBytes = counters.receivedRows * width * sizeof(T);
        std::vector<index> sourceOffsets;
        context->LocalStage([&]
                            { sourceOffsets = offsets; });
        return {std::move(received), std::move(sourceOffsets), counters};
    }

    /// Small replicated control metadata only; never use this for entity rows.
    template <size_t width>
    std::vector<std::array<uint64_t, width>> GatherRankMetadata(
        const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::array<uint64_t, width> &local)
    {
        static_assert(width > 0 && width <= size_t(INT_MAX));
        const MPIInfo mpi(context->Communicator());
        std::vector<std::array<uint64_t, width>> result;
        context->LocalStage([&]
                            { result.resize(size_t(mpi.size)); });
        DNDS_check_throw_info(MPI::Allgather(local.data(), int(width), MPI_UINT64_T,
                                             result.data(), int(width), MPI_UINT64_T, mpi.comm) == MPI_SUCCESS,
                              "tree rank metadata exchange failed");
        return result;
    }
}
