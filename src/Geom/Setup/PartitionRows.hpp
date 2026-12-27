#pragma once

#include "DNDS/Core/OptionalRef.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/Runtime/Array/RowBuilder.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include "DNDS/Runtime/Communication/TransferLayout.hpp"
#include <functional>
#include <tuple>

namespace DNDS::Geom::Setup
{
    /// A source array and a stable output slot in an unpublished mesh.
    /// Partition and incoming offsets use domain ranks. The batch translates
    /// them into control ranks without changing the sender order of a column.
    /// The array handle retains source storage. The builder owns the target
    /// slot and maps through Wait(). Only packed arrays cross the transport
    /// boundary. Required maps cannot bind temporary vectors.
    template <class T>
    struct PartitionColumn
    {
        Runtime::Array<T> rows;
        Runtime::Array<T> &output;
        std::reference_wrapper<const std::vector<index>> sendOffsets;
        std::reference_wrapper<const std::vector<index>> sendRows;
        std::reference_wrapper<const std::vector<index>> incoming;
        Runtime::TransferLayout destinationLayout{};
        /// Optional permutation from peer-grouped slots to caller request
        /// order. Repeated requests still have distinct destination rows.
        OptionalRef<const std::vector<index>> receiveRows{};
    };

    /// Combine columns of one element type, in mesh slot then column order.
    /// Only logical entries travel. Preserve the local prototype, including
    /// stride and padded capacity, on the independently allocated output.
    /// The wire representation is private setup scratch and never published.
    template <class T>
    class PartitionRows
    {
        using Array = Runtime::Array<T>;
        struct Slice
        {
            const PartitionColumn<T> &column;
            index first;
        };
        std::vector<Slice> _slices;
        std::vector<size_t> _lengths;
        Array _send, _receive;

    public:
        void Append(Runtime::RowTransferPlan::KnownRows &route, const std::vector<int> &peers,
                    const std::vector<PartitionColumn<T>> &columns)
        {
            for (const auto &column : columns)
            {
                const auto &start = column.sendOffsets.get();
                const auto &order = column.sendRows.get();
                const auto &incoming = column.incoming.get();
                DNDS_check_throw_info(start.size() == peers.size() + 1 && start.front() == 0 &&
                                          start.back() == index(order.size()) && std::is_sorted(start.begin(), start.end()) &&
                                          incoming.size() == peers.size() + 1 && incoming.front() == 0 &&
                                          std::is_sorted(incoming.begin(), incoming.end()) &&
                                          (!column.receiveRows || index(column.receiveRows->size()) == incoming.back()),
                                      "partition column extent mismatch");
                _slices.push_back({column, route.destinationRows});
                const auto source = route.sourceRows, target = route.destinationRows;
                route.sourceRows = CheckedSize::Add(source, index(order.size()));
                route.destinationRows = CheckedSize::Add(target, incoming.back());
                for (size_t r = 0; r < peers.size(); ++r)
                {
                    auto &send = route.send.at(peers[r]);
                    auto &receive = route.receive.at(peers[r]);
                    for (auto i = start[r]; i < start[r + 1]; ++i)
                        send.push_back(source + i);
                    for (auto i = incoming[r]; i < incoming[r + 1]; ++i)
                    {
                        const auto dst = column.receiveRows ? column.receiveRows->at(size_t(i)) : i;
                        DNDS_check_throw_info(dst >= 0 && dst < incoming.back(), "invalid requested destination row");
                        receive.push_back(target + dst);
                    }
                }
                const auto shape = column.rows.Layout();
                for (auto row : order)
                {
                    DNDS_check_throw_info(row >= 0 && row < shape.RowCount(), "invalid partition payload row");
                    _lengths.push_back(size_t(shape.RowSize(row)));
                }
            }
        }

        void Pack()
        {
            _send = Array(Runtime::RowLayout::Ragged(_lengths));
            std::vector<size_t>().swap(_lengths);
            auto writer = _send.Write();
            const auto out = writer.View();
            index start = 0;
            for (const auto &slice : _slices)
            {
                const auto &column = slice.column;
                const auto &order = column.sendRows.get();
                auto reader = column.rows.Read();
                const auto in = reader.View();
                Runtime::FillKnownRows(order.size(), true, [&](size_t i)
                                       {
                    const auto row = order[i];
                    if (auto n = in.RowSize(row))
                    {
                        if (reader.Layout().IsContiguousRows())
                            std::copy_n(in.Row(row), n, out.Row(start + index(i)));
                        else
                            for (index j = 0; j < n; ++j)
                                out(start + index(i), j) = in(row, j);
                    } });
                start += index(order.size());
            }
        }

        Runtime::TransferBinding Bind(const Runtime::RowTransferPlan &route)
        {
            const Runtime::PayloadPlan payload(route, _send.Layout(), Runtime::ElementSchema::For<T>());
            route.Context()->LocalStage([&]
                                        { _receive = Array(payload.DestinationLayout()); });
            Runtime::TransferOptions options;
            options.channel = "native-mesh-transition";
            return payload.Bind(_send, _receive, Runtime::TransferTransport::Direct, options);
        }

        void Unpack()
        {
            if (_slices.empty())
                return;
            auto reader = _receive.Read();
            const auto in = reader.View();
            std::vector<size_t> sizes;
            for (const auto &slice : _slices)
            {
                const auto &column = slice.column;
                const auto first = slice.first;
                sizes.resize(size_t(column.incoming.get().back()));
                for (size_t i = 0; i < sizes.size(); ++i)
                    sizes[i] = size_t(in.RowSize(first + index(i)));
                const auto layout = column.destinationLayout.Apply(column.rows.Layout(), sizes);
                column.output = Runtime::BuildArrayRows<T>(layout, [&](size_t i, auto row)
                                                           {
                    if (!sizes[i]) return;
                    if (layout.IsContiguousRows())
                        std::copy_n(in.Row(first + index(i)), sizes[i], row.begin());
                    else
                        for (size_t j = 0; j < sizes[i]; ++j)
                            row[j] = in(first + index(i), index(j)); }, true);
            }
        }
    };

    /// One control route per active element type, shared by relations
    /// and companions from every member. All binding setup precedes
    /// the grouped Begin, so no per-domain admission can delay a peer.
    template <class... T>
    struct PayloadRound
    {
        const MPIInfo &control;
        std::tuple<PartitionRows<T>...> rows;
        std::vector<Runtime::TransferOperation> pending;

        template <class Batch, size_t... I>
        void Begin(Batch &batch, std::index_sequence<I...>)
        {
            std::array<int, sizeof...(I)> active{};
            for (const auto mesh : batch.members)
                ((active[I] |= !std::get<I>(mesh.get().payloads).empty()), ...);
            MPI::AllreduceInPlace<MPI::Reduction::Max>(active, control.comm);
            if (std::none_of(active.begin(), active.end(), [](int value)
                             { return value != 0; }))
                return;

            using Route = Runtime::RowTransferPlan;
            std::vector<Route::KnownRows> plans;
            std::vector<Runtime::TransferBinding> bindings;
            MPI::LocalStage(control, [&]
                            {
                plans.reserve(active.size());
                bindings.reserve(active.size());
                auto prepare = [&](auto field)
                {
                    constexpr size_t i = decltype(field)::value;
                    if (!active[i]) return;
                    auto &plan = plans.emplace_back();
                    plan.send.resize(control.size);
                    plan.receive.resize(control.size);
                    auto &array = std::get<i>(rows);
                    for (const auto mesh : batch.members)
                        array.Append(plan, mesh.get().controlRanks, std::get<i>(mesh.get().payloads));
                    array.Pack();
                };
                (prepare(std::integral_constant<size_t, I>{}), ...); });
            auto routes = Route::KnownBatch(batch.Context(), std::move(plans));
            size_t next = 0;
            auto bind = [&](auto field)
            {
                constexpr size_t i = decltype(field)::value;
                if (active[i])
                    bindings.push_back(std::get<i>(rows).Bind(routes.at(next++)));
            };
            (bind(std::integral_constant<size_t, I>{}), ...);
            pending = Runtime::TransferGroup(batch.context, std::move(bindings)).Begin();
        }

        template <class Batch>
        static PayloadRound Submit(Batch &batch)
        {
            PayloadRound round{batch.control, {}, {}};
            round.Begin(batch, std::make_index_sequence<sizeof...(T)>{});
            return round;
        }

        void Wait()
        {
            for (auto &operation : pending)
                operation.Wait();
            pending.clear();
            MPI::LocalStage(control, [&]
                            { std::apply([](auto &...columns)
                                         { (columns.Unpack(), ...); }, rows); });
        }
    };

}
