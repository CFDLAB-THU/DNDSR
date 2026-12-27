#pragma once

#include "DNDS/Core/OptionalRef.hpp"
#include "PiecewiseQ1.hpp"
#include "RootGeometry.hpp"
#include <chrono>
#include <set>

namespace DNDS::Geom::TreeOverset
{
    template <int dim>
    class Assembly;

    struct TraceExchangeCounters
    {
        uint64_t localBytes = 0, transfers = 0;
        real packSeconds = 0, waitSeconds = 0, unpackSeconds = 0;
    };

    struct SharedFieldCounters
    {
        uint64_t localLeaves = 0, haloLeaves = 0, nodalSlots = 0, actualNodes = 0, constrainedNodes = 0;
        uint64_t sentBytes = 0, receivedBytes = 0;
        unsigned levelRounds = 0;
        TraceExchangeCounters exchange;
        DyadicTree::TreeQueryCounters queries;
    };

    /// One frozen represented BG stack. Actual leaf corners retain their
    /// supplied binary nominal value. Other boundary knots use the coarsest
    /// incident leaf's trace; remaining knots are convex corner combinations.
    /// The 3D construction requires face+edge 2:1 (full balance also works).
    /// Storage is local leaves plus requested touching leaves and sparse body
    /// components. Collective level rounds visit actual leaves, never a raster.
    template <int dim>
    class SharedDistanceField
    {
        Cartesian::CartesianRoot<dim> _root;
        uint64_t _epoch = 0;

    public:
        using Patch = PiecewiseQ1<dim>;
        using Key = typename Patch::Key;
        using Node = typename Patch::Node;

    private:
        using Clock = std::chrono::steady_clock;
        static constexpr index Actual = -1, Synthetic = -2;
        static constexpr unsigned Corners = 1u << dim;
        static constexpr unsigned CornerWidth = 1 + 2 * Corners;
        static unsigned CornerSlot(unsigned corner)
        {
            std::array<unsigned, dim> digits;
            for (int axis = 0; axis < dim; ++axis)
                digits[axis] = 2 * ((corner >> axis) & 1u);
            return Patch::Slot(digits);
        }
        struct Slice
        {
            size_t row;
            uint32_t mask;
        };
        struct TraceRound
        {
            std::optional<Runtime::RowTransferPlan> route;
            std::vector<Slice> send, receive;
        };

    public:
        /// Only topology and routing survive between epochs. The source
        /// publication pins the exact tree numbering, including its partition.
        class Layout
        {
            friend class SharedDistanceField;
            DyadicTree::LeafQueryResult<dim> source;
            std::vector<Key> nodes, haloKeys;
            std::vector<std::vector<size_t>> incidence;
            std::optional<Runtime::RowTransferPlan> route;
            std::array<int, 32> levels{};
            std::vector<index> localRows;
            std::vector<std::array<index, Patch::NodeCount>> knotSources;
            std::array<TraceRound, 32> traces;
        };

    private:
        std::shared_ptr<const Layout> _layout;

    public:
        const auto &SearchLayout() const { return _layout; }
        struct Body
        {
            bool available = false, reserved = false;
            Patch patch;
        };
        using Row = std::map<uint32_t, Body>;
        /// One label per owned leaf, built from this publication's source rows.
        class OwnerRows
        {
            friend class SharedDistanceField;
            Runtime::Array<int64_t> labels;

        public:
            auto Read() const { return labels.Read(); }
        };

    private:
        friend class Assembly<dim>;
        static constexpr unsigned Width = 4 + 4 * Patch::NodeCount;
        std::vector<Row> _owned;
        SharedFieldCounters _counters;
        bool _eagerExchange = false;
        std::shared_ptr<const OwnerRows> _owners;
        SharedDistanceField() = default;

    public:
        const auto &Owned() const { return _owned; }
        const auto &Counters() const { return _counters; }
        bool EagerExchange() const { return _eagerExchange; }
        const OwnerRows &Owners() const { return *_owners; }

        void ValidateOwners(const OwnerRows &labels) const
        {
            DNDS_check_throw_info(_owners && _owners.get() == &labels, "categorical labels belong to another field publication");
        }

        static bool Categorical(const Row &row)
        {
            return std::any_of(row.begin(), row.end(), [](const auto &entry)
                               {
                                   const auto &data = entry.second;
                                   return data.reserved || (data.available && !data.patch.Finite()); });
        }

        void ValidateFor(const DyadicTree::DistributedDyadicTree<dim> &tree,
                         const Cartesian::CartesianRoot<dim> &root, uint64_t epoch = 0) const
        {
            DNDS_check_throw_info(_layout, "missing shared trace layout");
            tree.ValidateFor(_layout->source);
            DNDS_check_throw_info(_root.origin == root.origin && _root.axes == root.axes && _root.side == root.side && _epoch == epoch,
                                  "shared BG trace belongs to a different root or epoch");
        }

    private:
        template <class View>
        static void WriteValue(const Q1Value &value, View &output, size_t &slot)
        {
            output[slot++] = value.finite;
            output[slot++] = value.represented.lower;
            output[slot++] = value.represented.upper;
            output[slot++] = value.sourceError;
        }
        template <class View>
        static Q1Value ReadValue(const View &input, size_t &slot)
        {
            Q1Value value;
            value.finite = input[slot++] != 0;
            value.represented.lower = input[slot++];
            value.represented.upper = input[slot++];
            value.sourceError = input[slot++];
            DNDS_check_throw_info(!value.finite || (Q1Arithmetic::Finite(value.represented) &&
                                                    std::isfinite(value.sourceError) && value.sourceError >= 0),
                                  "invalid finite BG trace value");
            return value;
        }
        static uint32_t ReadBody(real value)
        {
            DNDS_check_throw_info(value >= 0 && value <= UINT32_MAX && value == std::floor(value), "invalid BG trace body ID");
            return uint32_t(value);
        }

        template <class Encoder, class Decoder>
        static void Exchange(const Runtime::RowTransferPlan &route, uint64_t &sent, uint64_t &received,
                             TraceExchangeCounters &metrics, Encoder encode, Decoder decode)
        {
            const auto context = route.Context();
            Runtime::Array<real> packed, returned;
            context->LocalStage([&]
                                {
                const auto start = Clock::now();
                packed = encode();
                metrics.packSeconds += std::chrono::duration<real>(Clock::now() - start).count(); });
            const Runtime::PayloadPlan payload(route, packed.Layout(), Runtime::ElementSchema::Arithmetic<real>());
            context->LocalStage([&]
                                { returned = Runtime::Array<real>(payload.DestinationLayout()); });
            auto binding = payload.Bind(packed, returned);
            auto operation = binding.Begin();
            const auto start = Clock::now();
            operation.Wait();
            metrics.waitSeconds += std::chrono::duration<real>(Clock::now() - start).count();
            ++metrics.transfers;
            context->LocalStage([&]
                                {
                const auto unpack = Clock::now();
                const auto read = returned.Read();
                decode(read.View());
                metrics.unpackSeconds += std::chrono::duration<real>(Clock::now() - unpack).count();
                const MPIInfo mpi(context->Communicator());
                for (int peer = 0; peer < mpi.size; ++peer)
                {
                    for (auto row : route.SendRows()[peer])
                        (peer == mpi.rank ? metrics.localBytes : sent) += packed.RowSize(row) * sizeof(real);
                    if (peer != mpi.rank)
                        for (auto row : route.ReceiveRows()[peer])
                            received += returned.RowSize(row) * sizeof(real);
                } });
        }

        static Runtime::Array<real> Pack(const std::vector<Row> &rows, OptionalRef<const Runtime::Array<int64_t>> owners = {},
                                         bool cornersOnly = false)
        {
            const auto width = cornersOnly ? CornerWidth : Width;
            const auto labels = owners ? std::make_optional(owners->Read()) : std::nullopt;
            return Runtime::BuildArrayRows<real>(rows.size(), [&](size_t row)
                                                 { return rows[row].size() * width + bool(labels); }, [&](size_t row, auto output)
                                                 {
                    size_t slot = 0;
                    if (labels)
                    {
                        // Body IDs are uint32 and the two negative control
                        // codes are exactly representable in this payload.
                        const auto owner = labels->View()(row, 0);
                        DNDS_check_throw_info(owner >= -2 && owner <= int64_t(UINT32_MAX), "invalid categorical owner");
                        output[slot++] = real(owner);
                    }
                    for (const auto &[body, data] : rows[row])
                    {
                        output[slot++] = body;
                        if (cornersOnly)
                        {
                            for (unsigned i = 0; i < Corners; ++i)
                            {
                                const auto &v = data.patch.values[CornerSlot(i)];
                                output[slot++] = v.represented.lower;
                                output[slot++] = v.finite ? v.sourceError : -1;
                            }
                            continue;
                        }
                        output[slot++] = data.available;
                        output[slot++] = data.reserved;
                        output[slot++] = data.patch.variationPerUnit;
                        for (const auto &v : data.patch.values)
                            WriteValue(v, output, slot);
                    } });
        }
        template <class View>
        static Row Unpack(const View &input, int64_t *owner = nullptr, bool cornersOnly = false)
        {
            const auto width = cornersOnly ? CornerWidth : Width;
            const size_t header = bool(owner);
            DNDS_check_throw_info(input.size() >= header && (input.size() - header) % width == 0, "incomplete shared BG trace payload");
            if (owner)
            {
                DNDS_check_throw_info(input[0] >= -2 && input[0] <= UINT32_MAX && input[0] == std::floor(input[0]), "invalid categorical owner");
                *owner = int64_t(input[0]);
            }
            Row result;
            for (size_t base = header; base < input.size(); base += width)
            {
                auto [it, inserted] = result.emplace(ReadBody(input[base]), Body{});
                DNDS_check_throw_info(inserted, "duplicate BG trace body");
                auto &data = it->second;
                if (cornersOnly)
                {
                    for (unsigned i = 0; i < Corners; ++i)
                    {
                        const real nominal = input[base + 1 + 2 * i], error = input[base + 2 + 2 * i];
                        DNDS_check_throw_info(std::isfinite(nominal) && std::isfinite(error) && (error == -1 || error >= 0),
                                              "invalid actual corner payload");
                        if (error >= 0)
                            data.patch.values[CornerSlot(i)] = {true, {nominal, nominal}, error};
                    }
                    continue;
                }
                data.available = input[base + 1] != 0;
                data.reserved = input[base + 2] != 0;
                data.patch.variationPerUnit = input[base + 3];
                size_t slot = base + 4;
                for (auto &v : data.patch.values)
                    v = ReadValue(input, slot);
            }
            return result;
        }
        static std::vector<Row> Fetch(const Runtime::RowTransferPlan &route, const std::vector<Row> &source,
                                      const std::shared_ptr<Runtime::CommunicationContext> &context,
                                      uint64_t &sent, uint64_t &received, TraceExchangeCounters *counters = nullptr,
                                      OptionalRef<const Runtime::Array<int64_t>> owners = {}, OptionalRef<std::vector<int64_t>> labels = {},
                                      bool cornersOnly = false)
        {
            std::vector<Row> result;
            TraceExchangeCounters unused;
            Exchange(route, sent, received, counters ? *counters : unused, [&]
                     {
                         DNDS_check_throw_info(context->SharesResource(*route.Context()) && size_t(route.SourceRows()) == source.size() && bool(owners) == bool(labels), "invalid BG trace transfer");
                         return Pack(source, owners, cornersOnly); }, [&](const auto &read)
                     {
                         result.reserve(size_t(route.DestinationRows()));
                         if (labels)
                             labels->resize(size_t(route.DestinationRows()));
                         for (index row = 0; row < route.DestinationRows(); ++row)
                             result.push_back(Unpack(read[row], labels ? &labels->at(size_t(row)) : nullptr, cornersOnly)); });
            return result;
        }

    private:
        /// Only nonzero coarse basis functions participate at a fine knot.
        /// All positions are doubled lattice integers, including quarter points.
        static uint32_t TraceMask(Key coarse, unsigned height, const Node &node)
        {
            const auto side = uint64_t(1) << (height - coarse.level);
            uint32_t mask = 0;
            for (unsigned slot = 0; slot < Patch::NodeCount; ++slot)
            {
                const auto knot = Patch::Position(coarse, height, slot);
                bool needed = true;
                for (int axis = 0; axis < dim; ++axis)
                    needed &= knot[axis] < node[axis] + side && node[axis] < knot[axis] + side;
                if (needed)
                    mask |= uint32_t(1) << slot;
            }
            return mask;
        }

        static void BuildTraceRoutes(Layout &layout, const std::vector<Runtime::RowRequest> &requests,
                                     unsigned height, DyadicTree::TreeQueryCounters &queries)
        {
            const auto context = layout.route->Context();
            const MPIInfo mpi(context->Communicator());
            std::vector<std::array<index, 2>> wanted;
            std::vector<std::vector<index>> peers;
            std::array<int, 32> active{};
            context->LocalStage([&]
                                {
                layout.localRows.resize(requests.size(), -1);
                std::vector<uint32_t> masks(requests.size());
                layout.knotSources.resize(layout.nodes.size());
                for (size_t row = 0; row < layout.nodes.size(); ++row)
                {
                    const auto key = layout.nodes[row];
                    for (unsigned slot = 0; slot < Patch::NodeCount; ++slot)
                    {
                        const auto node = Patch::Position(key, height, slot);
                        auto &source = layout.knotSources[row][slot];
                        source = Synthetic;
                        for (auto adjacent : layout.incidence[row])
                        {
                            const auto other = layout.haloKeys[adjacent];
                            if (!Patch::Contains(other, height, node)) continue;
                            const auto side = uint64_t(1) << (height - other.level);
                            bool corner = true;
                            for (int axis = 0; axis < dim; ++axis)
                                corner &= node[axis] % (2 * side) == 0;
                            if (corner)
                            {
                                source = Actual;
                                break;
                            }
                            if (other.level < key.level && (source == Synthetic || other < layout.haloKeys[size_t(source)]))
                                source = index(adjacent);
                        }
                        if (source >= 0 && requests[size_t(source)].sourceRank != mpi.rank)
                            masks[size_t(source)] |= TraceMask(layout.haloKeys[size_t(source)], height, node);
                    }
                }
                peers.resize(size_t(mpi.size));
                for (size_t i = 0; i < requests.size(); ++i)
                {
                    const auto &request = requests[i];
                    if (request.sourceRank == mpi.rank)
                        layout.localRows[i] = request.sourceRow;
                    if (!masks[i]) continue;
                    const unsigned level = layout.haloKeys[i].level;
                    active[level] = 1;
                    peers[size_t(request.sourceRank)].push_back(index(wanted.size()));
                    wanted.push_back({request.sourceRow, masks[i]});
                    layout.traces[level].receive.push_back({i, masks[i]});
                } });
            MPI::AllreduceInPlace<MPI::Reduction::Max>(active, context->Communicator());
            if (std::none_of(active.begin(), active.end(), [](int x)
                             { return x != 0; }))
                return;
            // One topology-only sparse handshake. A peer requests the union
            // of all coarse face/edge slots it needs from each remote leaf.
            const auto incoming = Setup::ExchangeRecords(context, wanted, peers);
            queries.exchange += incoming.counters;
            for (unsigned level = 0; level < active.size(); ++level)
            {
                if (!active[level])
                    continue;
                auto &round = layout.traces[level];
                std::vector<std::vector<index>> send, receive;
                context->LocalStage([&]
                                    {
                    send.resize(size_t(mpi.size));
                    receive.resize(size_t(mpi.size));
                    const auto read = incoming.rows.Read();
                    for (int peer = 0; peer < mpi.size; ++peer)
                        for (index i = incoming.sourceOffsets[peer]; i < incoming.sourceOffsets[peer + 1]; ++i)
                        {
                            const auto item = read.BorrowRow(i);
                            const auto row = size_t(item[0]);
                            if (layout.nodes.at(row).level != level) continue;
                            send[peer].push_back(index(round.send.size()));
                            round.send.push_back({row, uint32_t(item[1])});
                        }
                    for (size_t i = 0; i < round.receive.size(); ++i)
                        receive[requests[round.receive[i].row].sourceRank].push_back(index(i)); });
                round.route = Runtime::RowTransferPlan::Known(context, index(round.send.size()), index(round.receive.size()),
                                                              std::move(send), std::move(receive));
            }
        }

        void SendTraces(const TraceRound &round, std::vector<Row> &halo, real variation)
        {
            auto width = [](uint32_t mask)
            {
                size_t size = 1;
                for (; mask; mask &= mask - 1)
                    size += 4;
                return size;
            };
            Exchange(*round.route, _counters.sentBytes, _counters.receivedBytes, _counters.exchange, [&]
                     { return Runtime::BuildArrayRows<real>(round.send.size(), [&](size_t i)
                                                            { return _owned[round.send[i].row].size() * width(round.send[i].mask); }, [&](size_t i, auto output)
                                                            {
                             const auto [row, mask] = round.send[i];
                             size_t slot = 0;
                             for (const auto &[body, data] : _owned[row])
                             {
                                 output[slot++] = body;
                                 for (unsigned j = 0; j < Patch::NodeCount; ++j)
                                     if (mask & (uint32_t(1) << j))
                                         WriteValue(data.patch.values[j], output, slot);
                             } }); }, [&](const auto &read)
                     {
                         for (size_t i = 0; i < round.receive.size(); ++i)
                         {
                             const auto [row, mask] = round.receive[i];
                             const auto input = read[index(i)];
                             DNDS_check_throw_info(input.size() % width(mask) == 0, "incomplete constrained Q1 trace");
                             size_t slot = 0;
                             while (slot < input.size())
                             {
                                 auto &patch = halo[row][ReadBody(input[slot++])].patch;
                                 patch.variationPerUnit = variation;
                                 for (unsigned j = 0; j < Patch::NodeCount; ++j)
                                     if (mask & (uint32_t(1) << j))
                                         patch.values[j] = ReadValue(input, slot);
                             }
                         } });
        }

        static std::shared_ptr<const Layout> BuildLayout(const DyadicTree::DistributedDyadicTree<dim> &tree,
                                                         DyadicTree::TreeQueryCounters &queries)
        {
            const auto context = tree.Context();
            DyadicTree::TreeQueryCounters balanceQueries;
            context->Preflight(tree.IsBalanced(dim == 3 ? DyadicTree::BalanceMode::FaceEdge : DyadicTree::BalanceMode::Face, &balanceQueries),
                               "shared Q1 traces require face balance in 2D and face-edge balance in 3D");
            std::shared_ptr<Layout> layout;
            context->LocalStage([&]
                                {
                layout = std::make_shared<Layout>();
                layout->nodes.reserve(size_t(tree.OwnedCount()));
                for (index row = 0; row < tree.OwnedCount(); ++row)
                {
                    const auto key = tree.OwnedNode(row);
                    layout->nodes.push_back(key);
                    layout->levels.at(key.level) = 1;
                } });
            const auto neighbors = tree.BoundaryLeafNeighbors(layout->nodes, DyadicTree::BalanceMode::Full);
            layout->source.sourcePublication = neighbors.sourcePublication;
            layout->source.generation = neighbors.generation;
            queries = neighbors.counters;
            queries.routeNodeVisits += balanceQueries.routeNodeVisits;
            queries.localNodeVisits += balanceQueries.localNodeVisits;
            queries.servedQueries += balanceQueries.servedQueries;
            queries.exchange += balanceQueries.exchange;
            std::vector<Runtime::RowRequest> requests;
            context->LocalStage([&]
                                {
                const MPIInfo mpi(context->Communicator());
                const auto read = neighbors.leaves.Read();
                std::map<Key, size_t> haloIndex;
                auto insert = [&](Key key, int owner, index local)
                {
                    auto [it, created] = haloIndex.try_emplace(key, layout->haloKeys.size());
                    if (created)
                    {
                        layout->haloKeys.push_back(key);
                        requests.push_back({owner, local, index(it->second)});
                    }
                    return it->second;
                };
                layout->incidence.resize(layout->nodes.size());
                for (size_t row = 0; row < layout->nodes.size(); ++row)
                {
                    auto &adjacent = layout->incidence[row];
                    adjacent.push_back(insert(layout->nodes[row], mpi.rank, index(row)));
                    for (const auto &neighbor : read.BorrowRow(index(row)))
                        adjacent.push_back(insert(neighbor.key, neighbor.owner, neighbor.local));
                } });
            layout->route.emplace(context, tree.OwnedCount(), index(requests.size()), requests);
            MPI::AllreduceInPlace<MPI::Reduction::Max>(layout->levels, context->Communicator());
            BuildTraceRoutes(*layout, requests, tree.Topology().Height(), queries);
            return layout;
        }

    public:
        static SharedDistanceField Build(const DyadicTree::DistributedDyadicTree<dim> &tree,
                                         const Cartesian::CartesianRoot<dim> &root, const std::vector<std::vector<BodyDistanceStack<dim>>> &stack,
                                         real sourceLipschitz = 1, uint64_t epoch = 0,
                                         std::shared_ptr<const Layout> layout = {}, bool eagerTraceExchange = false)
        {
            return BuildImpl(tree, root, stack, sourceLipschitz, epoch, std::move(layout), eagerTraceExchange, nullptr);
        }

        /// Collective full-row fetch. The compact corner wire format stays internal.
        auto FetchRows(const Runtime::RowTransferPlan &route, uint64_t &sent, uint64_t &received,
                       TraceExchangeCounters *exchange = nullptr) const
        {
            return Fetch(route, _owned, _layout->route->Context(), sent, received, exchange);
        }

        auto FetchBoundary(const Runtime::RowTransferPlan &route, const OwnerRows &labels,
                           uint64_t &sent, uint64_t &received, TraceExchangeCounters &exchange,
                           std::vector<int64_t> &owners) const
        {
            const auto context = _layout->route->Context();
            context->LocalStage([&]
                                { ValidateOwners(labels); });
            auto halo = Fetch(route, _owned, context, sent, received, &exchange,
                              _eagerExchange ? nullptr : OptionalRef(_owners->labels), _eagerExchange ? nullptr : OptionalRef(owners));
            if (_eagerExchange)
            {
                const Runtime::PayloadPlan payload(route, _owners->labels.Layout(), Runtime::ElementSchema::Arithmetic<int64_t>());
                Runtime::Array<int64_t> returned;
                context->LocalStage([&]
                                    { returned = Runtime::Array<int64_t>(payload.DestinationLayout()); });
                auto binding = payload.Bind(_owners->labels, returned);
                auto operation = binding.Begin();
                const auto start = Clock::now();
                operation.Wait();
                exchange.waitSeconds += std::chrono::duration<real>(Clock::now() - start).count();
                ++exchange.transfers;
                context->LocalStage([&]
                                    {
                    const auto unpack = Clock::now();
                    const auto read = returned.Read();
                    owners.resize(halo.size());
                    for (size_t hit = 0; hit < halo.size(); ++hit)
                        owners[hit] = read.View()(hit, 0);
                    exchange.unpackSeconds += std::chrono::duration<real>(Clock::now() - unpack).count();
                    const MPIInfo mpi(context->Communicator());
                    exchange.localBytes += route.SendRows()[mpi.rank].size() * sizeof(int64_t);
                    for (int peer = 0; peer < mpi.size; ++peer)
                    {
                        if (peer == mpi.rank)
                            continue;
                        sent += route.SendRows()[peer].size() * sizeof(int64_t);
                        received += route.ReceiveRows()[peer].size() * sizeof(int64_t);
                    } });
            }
            return halo;
        }

    private:
        /// Assembly has already computed the votes while sampling the very
        /// same stack. Standalone construction derives them from the rows.
        static SharedDistanceField BuildImpl(const DyadicTree::DistributedDyadicTree<dim> &tree,
                                             const Cartesian::CartesianRoot<dim> &root,
                                             const std::vector<std::vector<BodyDistanceStack<dim>>> &stack,
                                             real sourceLipschitz, uint64_t epoch, std::shared_ptr<const Layout> layout,
                                             bool eagerTraceExchange, OptionalRef<const Runtime::Array<int64_t>> base)
        {
            const auto context = tree.Context();
            Setup::AgreeControl(context, std::array<uint64_t, 3>{epoch, bool(layout), eagerTraceExchange});
            std::array<real, dim * dim + dim + 2> controls{};
            context->LocalStage([&]
                                {
                root.Validate();
                DNDS_check_throw_info(std::isfinite(sourceLipschitz) && sourceLipschitz>=0,"invalid distance-target Lipschitz bound");
                size_t slot=0;for(auto value:root.origin) controls[slot++]=value;
                for(auto axis:root.axes) for(auto value:axis) controls[slot++]=value;
                controls[slot++]=root.side;controls[slot]=sourceLipschitz; });
            auto lower = controls, upper = controls;
            MPI::AllreduceInPlace<MPI::Reduction::Min>(lower, context->Communicator());
            MPI::AllreduceInPlace<MPI::Reduction::Max>(upper, context->Communicator());
            context->Preflight(lower == upper, "shared BG trace root/error contract differs between ranks");
            SharedDistanceField result;
            result._root = root;
            result._epoch = epoch;
            result._eagerExchange = eagerTraceExchange;
            const real variation = Patch::VariationPerUnit(root, sourceLipschitz);
            if (layout)
                context->LocalStage([&]
                                    { tree.ValidateFor(layout->source); });
            else
                layout = BuildLayout(tree, result._counters.queries);
            result._layout = std::move(layout);
            const auto &nodes = result._layout->nodes;
            std::vector<Row> corners;
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(std::isfinite(sourceLipschitz) && sourceLipschitz>=0 && stack.size()==size_t(tree.OwnedCount()),"invalid shared BG source contract");
                corners.resize(stack.size());
                result._owned.resize(stack.size());
                auto owners = std::make_shared<OwnerRows>();
                if (base)
                {
                    DNDS_check_throw_info(base->RowCount() == tree.OwnedCount(), "categorical row count differs from BG");
                    owners->labels = *base;
                }
                else
                    owners->labels = Runtime::Array<int64_t>(Runtime::RowLayout::Dense(stack.size(), 1));
                std::optional<Runtime::Array<int64_t>::WriteLease> votes;
                if (!base)
                    votes.emplace(owners->labels.Write());
                for (size_t row = 0; row < stack.size(); ++row)
                {
                    DNDS_check_throw_info(owners->labels.RowSize(row) == 1, "expected one owner per BG leaf");
                    std::map<uint32_t, BodyDistanceStack<dim>> nominations;
                    for (const auto &entry : stack[row])
                    {
                        const auto [it, inserted] = corners[row].try_emplace(entry.body);
                        DNDS_check_throw_info(inserted, "duplicate source body in a BG trace row");
                        if (votes)
                            nominations.emplace(entry.body, entry);
                        auto &data = it->second;
                        data.available = entry.available;
                        data.reserved = entry.reserved;
                    }
                    if (votes)
                        votes->View()(row, 0) = CornerOwner(nominations, true);
                }
                result._owners = std::move(owners);
                for (size_t row = 0; row < stack.size(); ++row)
                    for (const auto &entry : stack[row])
                    {
                        auto &data = corners[row].at(entry.body);
                        for (unsigned corner = 0; corner < Corners; ++corner)
                        {
                            const auto &sample=entry.samples[corner];
                            if(sample.tag==DistanceTag::Finite)
                            {
                                const real error=Q1Arithmetic::Up(std::max(sample.nominal-sample.value.lower,sample.value.upper-sample.nominal));
                                DNDS_check_throw_info(std::isfinite(sample.nominal) && Q1Arithmetic::Finite(sample.value) && std::isfinite(error) && error>=0,"invalid shared actual corner");
                                data.patch.values[CornerSlot(corner)]={true,{sample.nominal,sample.nominal},error};
                            }
                        }
                    } });
            const auto &haloKeys = result._layout->haloKeys;
            const auto &incidence = result._layout->incidence;
            const auto &levels = result._layout->levels;
            const auto &route = *result._layout->route;
            const auto haloCorners = Fetch(route, corners, context, result._counters.sentBytes, result._counters.receivedBytes,
                                           &result._counters.exchange, nullptr, nullptr, !eagerTraceExchange);
            std::vector<Row> completedHalo;
            context->LocalStage([&]
                                { completedHalo.resize(haloKeys.size()); });
            for (unsigned level = 0; level < 32; ++level)
            {
                if (!levels[level])
                    continue;
                ++result._counters.levelRounds;
                context->LocalStage([&]
                                    {
                    for(size_t row=0;row<nodes.size();++row) if(nodes[row].level==level)
                    {
                        std::set<uint32_t> bodies;
                        for(auto adjacent:incidence[row]) for(const auto &[body,data]:haloCorners[adjacent]) bodies.insert(body);
                        for(auto body:bodies)
                        {
                            auto &data=result._owned[row][body];
                            data.patch.variationPerUnit = variation;
                            if(auto it=corners[row].find(body);it!=corners[row].end())
                            {data.available=it->second.available;data.reserved=it->second.reserved;}
                            std::map<Node,Q1Value> actual;
                            for(auto adjacent:incidence[row])
                            {
                                const auto found=haloCorners[adjacent].find(body);if(found==haloCorners[adjacent].end()) continue;
                                for(unsigned corner=0;corner<(1u<<dim);++corner)
                                {
                                    const auto slot=CornerSlot(corner);const auto node=Patch::Position(haloKeys[adjacent],tree.Topology().Height(),slot);
                                    const auto value=found->second.patch.values[slot];
                                    auto [it,inserted]=actual.emplace(node,value);
                                    DNDS_check_throw_info(inserted || (it->second.finite==value.finite && (!value.finite || it->second.represented.lower==value.represented.lower)),"shared actual corner has inconsistent donors/tags");
                                    if(!inserted && value.finite) it->second.sourceError=std::max(it->second.sourceError,value.sourceError);
                                }
                            }
                            for(unsigned slot=0;slot<Patch::NodeCount;++slot)
                            {
                                const auto node=Patch::Position(nodes[row],tree.Topology().Height(),slot);
                                const auto source = result._layout->knotSources[row][slot];
                                if (source == Actual)
                                {
                                    // A geometrically present corner without a sample for
                                    // this body stays unresolved on every incident leaf.
                                    if (auto found = actual.find(node); found != actual.end())
                                        data.patch.values[slot] = found->second;
                                    ++result._counters.actualNodes;
                                    continue;
                                }
                                Q1Value value;
                                if (source >= 0)
                                {
                                    const auto coarse = size_t(source);
                                    const index local = result._layout->localRows[coarse];
                                    const auto &resolved = (!eagerTraceExchange && local >= 0) ?
                                        result._owned[size_t(local)] : completedHalo[coarse];
                                    const auto found = resolved.find(body);
                                    if (found != resolved.end())
                                    {
                                        ElementsGeometry::QueryBox point;
                                        for(int axis=0;axis<dim;++axis) point.lower[axis]=point.upper[axis]=std::ldexp(real(node[axis]),-int(tree.Topology().Height())-1);
                                        value=found->second.patch.Evaluate(haloKeys[coarse],point,tree.Topology().Height());
                                    }
                                    ++result._counters.constrainedNodes;
                                }
                                else
                                {
                                    const auto digits=Patch::Digits(slot);
                                    std::vector<Q1Value> inputs;
                                    for(unsigned corner=0;corner<(1u<<dim);++corner)
                                    {
                                        std::array<unsigned,dim> ends;bool include=true;
                                        for(int axis=0;axis<dim;++axis){ends[axis]=2*((corner>>axis)&1u);include=include&&(digits[axis]==1 || digits[axis]==ends[axis]);}
                                        if(include)
                                        {
                                            const auto found=actual.find(Patch::Position(nodes[row],tree.Topology().Height(),Patch::Slot(ends)));
                                            inputs.push_back(found==actual.end() ? Q1Value{} : found->second);
                                        }
                                    }
                                    value.finite=std::all_of(inputs.begin(),inputs.end(),[](auto v){return v.finite;});
                                    if(value.finite)
                                    {
                                        const real weight=1/real(inputs.size());
                                        for(auto input:inputs)
                                        {
                                            value.represented=Q1Arithmetic::Add(value.represented,Q1Arithmetic::Mul(input.represented,{weight,weight}));
                                            value.sourceError=std::max(value.sourceError,input.sourceError);
                                        }
                                        const real radius = std::ldexp(real(std::count(digits.begin(), digits.end(), 1u)), -int(level) - 1);
                                        value.sourceError = Q1Arithmetic::AddUpper(value.sourceError, Q1Arithmetic::MultiplyUpper(variation, radius));
                                    }
                                }
                                if(value.finite)
                                    DNDS_check_throw_info(Q1Arithmetic::Finite(value.represented) && std::isfinite(value.sourceError),"nonfinite shared trace constraint");
                                data.patch.values[slot]=value;
                            }
                        }
                    } });
                const auto &round = result._layout->traces[level];
                if (eagerTraceExchange)
                {
                    if (std::find(levels.begin() + level + 1, levels.end(), 1) != levels.end())
                        completedHalo = Fetch(route, result._owned, context, result._counters.sentBytes, result._counters.receivedBytes,
                                              &result._counters.exchange);
                }
                else if (round.route)
                    result.SendTraces(round, completedHalo, variation);
            }
            result._counters.localLeaves = nodes.size();
            result._counters.haloLeaves = haloKeys.size();
            for (const auto &row : result._owned)
                result._counters.nodalSlots += row.size() * Patch::NodeCount;
            return result;
        }
    };
}
