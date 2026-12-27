#include "Geom/TreeOverset/UnifiedMigration.hpp"
#include "DNDS/Core/CheckedSize.hpp"
#include "DNDS/Core/PointerAnnotations.hpp"
#include "DNDS/Runtime/Communication/FixedBindingBatch.hpp"
#include "Geom/Transition/NativeMeshTransition.hpp"
#include "DNDS/MPI/ControlRanks.hpp"
#include <numeric>

namespace DNDS::Geom::TreeOverset
{
    namespace
    {
        struct Lane
        {
            ReorderInput input;
            std::optional<MeshTransitionHandle> handle;
            std::vector<CompanionEntry> registrations;
        };

        /// One descriptor exchange for the full body table. Translation is
        /// local, including for reversed and partially overlapping subgroups.
        std::vector<NativeMigrationResult> Membership(
            const std::shared_ptr<Runtime::CommunicationContext> &coupling,
            const std::vector<NativeMigrationInput> &inputs, int ghostLayers, bool keepRoutes = false)
        {
            const MPIInfo mpi(coupling->Communicator());
            const auto width = inputs.size();
            std::string description;
            std::vector<int> local, all;
            std::vector<NativeMigrationResult> results;
            coupling->LocalStage([&]
                                 {
                DNDS_check_throw_info(width<=INT_MAX/2 && ghostLayers>0,"invalid native migration batch");
                description=std::to_string(ghostLayers) + "/" + std::to_string(keepRoutes);
                for(const auto &request:inputs)
                    description+="/"+std::to_string(request.body);
                results.resize(width);
                local.assign(2*width,0);
                all.resize(2*width*size_t(mpi.size));
                for(size_t i=0;i<width;++i)
                {
                    const auto &source=inputs[i].source;
                    if(!source) continue;
                    auto &translated=results[i].domainToCoupling;
                    const auto domain = source->getMPI();
                    local[2*i] = domain.rank + 1;
                    local[2*i+1] = domain.size;
                    translated = MPI::ControlRanks(domain.comm, domain.size, mpi.comm);
                } });
            Setup::AgreeControl(coupling, description);
            if (!width)
                return results;
            DNDS_check_throw_info(MPI::Allgather(local.data(), int(2 * width), MPI_INT, all.data(), int(2 * width), MPI_INT, mpi.comm) == MPI_SUCCESS,
                                  "native migration membership exchange failed");
            coupling->LocalStage([&]
                                 {
                for(size_t i=0;i<width;++i)
                {
                    const auto position=[&](size_t rank){return 2*(rank*width+i);};
                    int count=0;
                    for(int rank=0;rank<mpi.size;++rank)
                        count+=all[position(rank)]!=0;
                    std::vector<int> canonical(count,-1);
                    for(int rank=0;rank<mpi.size;++rank)
                    {
                        const int member=all[position(rank)]-1;
                        if(member<0) continue;
                        DNDS_check_throw_info(all[position(rank)+1]==count && member<count && canonical[member]==-1,
                                              "FG communicator has missing or inconsistent members");
                        canonical[member]=rank;
                    }
                    auto &result=results[i];
                    result.source=inputs[i].source;
                    DNDS_check_throw_info(!result.source || canonical==result.domainToCoupling,"FG communicator rank translation differs");
                    result.domainToCoupling=std::move(canonical);
                } });
            return results;
        }
    }

    std::vector<int> NativeDomainRanks(const std::shared_ptr<Runtime::CommunicationContext> &coupling,
                                       uint64_t bodyId, const std::shared_ptr<UnstructuredMesh> &source)
    {
        return Membership(coupling, {{bodyId, source, {}, {}}}, 1).front().domainToCoupling;
    }

    namespace
    {
        /// Stable storage for all FG handles and their borrowed companion
        /// requests. Membership and target translation precede any topology
        /// communication. Publication only replaces these detached handles.
        struct ForegroundPlan
        {
            std::shared_ptr<Runtime::CommunicationContext> coupling;
            MPIInfo mpi;
            bool keepRoutes;
            std::vector<NativeMigrationResult> results;
            std::vector<Lane> lanes;
            std::vector<uint64_t> moved;
            std::vector<std::optional<PreparedMeshTransition::Request>> requests;
            std::vector<Runtime::RowTransferPlan> routes;

            explicit ForegroundPlan(std::shared_ptr<Runtime::CommunicationContext> context)
                : coupling(std::move(context)), mpi(coupling->Communicator()), keepRoutes(false) {}

            void Prepare(const std::vector<NativeMigrationInput> &inputs, int ghostLayers, bool retain)
            {
                keepRoutes = retain;
                results = Membership(coupling, inputs, ghostLayers, keepRoutes);
                coupling->LocalStage([&]
                                     {
                    lanes.resize(inputs.size());
                    moved.resize(inputs.size());
                    for(size_t i=0;i<inputs.size();++i)
                    {
                        auto &result=results[i];
                        auto &lane=lanes[i];
                        const auto &source=result.source;
                        const auto &targets=inputs[i].targets;
                        const auto &fields=inputs[i].fields;
                        if(!source)
                        {
                            DNDS_check_throw_info(fields.Size()==0 && targets.empty(),"nonmember supplied native fields/targets");
                            continue;
                        }
                        DNDS_check_throw_info(targets.size()==size_t(source->NumCell()),"native cell target extent mismatch");
                        std::vector<int> inverse(size_t(mpi.size), -1);
                        for (size_t local = 0; local < result.domainToCoupling.size(); ++local)
                            inverse[size_t(result.domainToCoupling[local])] = int(local);
                        std::vector<MPI_int> targetDomain;
                        targetDomain.reserve(targets.size());
                        for (int rank : targets)
                        {
                            DNDS_check_throw_info(rank >= 0 && rank < mpi.size && inverse[size_t(rank)] >= 0,
                                                  "partition target is outside the existing FG communicator");
                            targetDomain.push_back(inverse[size_t(rank)]);
                            moved[i] += rank != mpi.rank;
                        }
                        result.fields = fields.Fork(*source);
                        lane.registrations = result.fields.Register();
                        lane.input.explicitMaps.push_back({EntityKind::Cell, std::move(targetDomain)});
                        // An explicit list replaces the node/boundary defaults. Keep the
                        // physical periodic side for Bnd. Face and Edge follow an incident
                        // cell so a vacated rank cannot keep the entire old cell closure.
                        const auto state=source->CurrentNativeState();
                        lane.input.follows={{EntityKind::Node,EntityKind::Cell,Adj::Node2Cell},
                                            {EntityKind::Bnd,EntityKind::Cell,NativeBoundaryPlacementRelation(*state)}};
                        if(state->HasEntities(EntityKind::Face))
                            lane.input.follows.push_back({EntityKind::Face,EntityKind::Cell,Adj::Face2Cell});
                        if(state->HasEntities(EntityKind::Edge))
                            lane.input.follows.push_back({EntityKind::Edge,EntityKind::Cell,Adj::Edge2Cell});
                        lane.handle.emplace(source);
                    }
                    requests.resize(lanes.size());
                    for(size_t i=0;i<lanes.size();++i)
                    {
                        auto &lane=lanes[i];
                        if(lane.handle)
                            requests[i].emplace(PreparedMeshTransition::Request{*lane.handle,lane.input,lane.registrations,ghostLayers});
                    } });
            }

            void Publish(PreparedMeshTransition::Batch prepared)
            {
                if (keepRoutes)
                {
                    std::vector<Runtime::RowTransferPlan::KnownRows> rows;
                    coupling->LocalStage([&]
                                         {
                        rows.resize(lanes.size());
                        for (size_t i = 0; i < lanes.size(); ++i)
                        {
                            auto &slot = rows[i];
                            slot.send.resize(mpi.size);
                            slot.receive.resize(mpi.size);
                            if (!lanes[i].handle) continue;
                            auto local = prepared.At(i).DescribeParentRows(EntityKind::Cell);
                            const auto &peers = results[i].domainToCoupling;
                            DNDS_check_throw_info(local.send.size() == peers.size() && local.receive.size() == peers.size(),
                                                  "native cell migration peer count changed");
                            slot.sourceRows = local.sourceRows;
                            slot.destinationRows = local.destinationRows;
                            slot.dependencies = std::move(local.dependencies);
                            for (size_t peer = 0; peer < peers.size(); ++peer)
                            {
                                slot.send[peers[peer]] = std::move(local.send[peer]);
                                slot.receive[peers[peer]] = std::move(local.receive[peer]);
                            }
                        } });
                    routes = Runtime::RowTransferPlan::KnownBatch(coupling, std::move(rows));
                }
                PreparedMeshTransition::PublishBatch(mpi, prepared);
                for (size_t i = 0; i < lanes.size(); ++i)
                    if (lanes[i].handle)
                        results[i].mesh = lanes[i].handle->Get();
                MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<uint64_t>{moved.data(), moved.size()}, mpi.comm);
                for (size_t i = 0; i < lanes.size(); ++i)
                    results[i].movedCells = moved[i];
            }
        };

        /// The independent solid and tree columns share count discovery,
        /// but keep separate typed buffers, routes and Runtime tag leases.
        /// This owner cannot move while MPI borrows the count buffer.
        class PlacementRound
        {
            using Route = Runtime::RowTransferPlan;
            const MPIInfo _mpi;
            std::vector<index> _counts;
            DNDS_RAW_POINTER(abi, "nonblocking MPI count discovery")
            MPI_Request _pending = MPI_REQUEST_NULL;
            std::vector<Runtime::TransferOperation> _payload;

        public:
            void WaitCounts() noexcept
            {
                if (_pending != MPI_REQUEST_NULL && MPI_Wait(&_pending, MPI_STATUS_IGNORE) != MPI_SUCCESS)
                    MPI::Abort(_mpi.comm, "overset placement count discovery failed");
            }

            std::vector<Route::KnownRows> columns;
            Runtime::Array<uint64_t> solid, incomingSolid;
            Runtime::Array<uint32_t> incomingKeys;

            explicit PlacementRound(const MPIInfo &mpi) : _mpi(mpi) {}
            PlacementRound(const PlacementRound &) = delete;
            PlacementRound &operator=(const PlacementRound &) = delete;
            ~PlacementRound()
            {
                // Only fully posted work survives a coordinated FG rejection.
                // Production rank-local failures must abort before any drain.
                if (std::uncaught_exceptions())
                    MPI::AbortIfSolverFailure("FG migration failed with pending placement");
                WaitCounts();
                WaitPayload();
            }

            void Prepare(bool changed)
            {
                columns.resize(changed ? 2 : 1);
                _counts.resize(size_t(_mpi.size) * columns.size());
                for (auto &column : columns)
                    column.send.resize(size_t(_mpi.size));
            }

            void PostCounts() noexcept
            {
                const int width = int(columns.size());
                for (int peer = 0; peer < _mpi.size; ++peer)
                    for (int i = 0; i < width; ++i)
                        _counts[size_t(peer) * width + i] = index(columns[i].send[peer].size());
                if (MPI_Ialltoall(MPI_IN_PLACE, 0, DNDS_MPI_INDEX, _counts.data(), width,
                                  DNDS_MPI_INDEX, _mpi.comm, &_pending) != MPI_SUCCESS)
                    MPI::Abort(_mpi.comm, "failed to post overset placement counts");
            }

            /// Preserve incoming rank buckets and sender order, including
            /// empty ranks. Leaf sender order is also global curve order.
            void CompleteCounts()
            {
                for (size_t i = 0; i < columns.size(); ++i)
                {
                    auto &column = columns[i];
                    column.receive.resize(size_t(_mpi.size));
                    for (int peer = 0; peer < _mpi.size; ++peer)
                    {
                        const auto count = _counts[size_t(peer) * columns.size() + i];
                        const auto begin = column.destinationRows;
                        column.destinationRows = CheckedSize::Add(begin, count);
                        column.receive[peer].resize(size_t(count));
                        std::iota(column.receive[peer].begin(), column.receive[peer].end(), begin);
                    }
                }
            }

            void Submit(const std::shared_ptr<Runtime::CommunicationContext> &coupling,
                        const Runtime::Array<uint32_t> &keys, std::optional<Route> &leaves)
            {
                auto routes = Route::KnownBatch(coupling, std::move(columns));
                Runtime::FixedBindingBatch::Requests requests;
                coupling->LocalStage([&]
                                     {
                    requests.resize(1);
                    Runtime::TransferOptions options;
                    options.channel = "overset-solid-ownership";
                    incomingSolid = Runtime::Array<uint64_t>(Runtime::RowLayout::Dense(routes[0].DestinationRows(), MaterialPayload::SolidWords));
                    requests[0].emplace_back(routes[0], solid, incomingSolid, Runtime::TransferTransport::Direct, options);
                    if (routes.size() == 2)
                    {
                        leaves = routes[1];
                        options.channel = "overset-leaf-ownership";
                        incomingKeys = Runtime::Array<uint32_t>(Runtime::RowLayout::Dense(leaves->DestinationRows(), keys.Layout().Width()));
                        requests[0].emplace_back(*leaves, keys, incomingKeys, Runtime::TransferTransport::Direct, options);
                    } });
                // Reserve distinct free tags on the inherited coupling
                // namespace. Pending operations retain both reservations as
                // the FG transition binds its own messages on this context.
                auto bindings = Runtime::FixedBindingBatch::Prepare(_mpi, requests);
                _payload = Runtime::TransferGroup(coupling, std::move(bindings.front())).Begin();
            }

            void WaitPayload() noexcept
            {
                for (auto &operation : _payload)
                    operation.Wait();
                _payload.clear();
            }
        };

        Setup::ExchangeCounters Measure(const Runtime::RowTransferPlan::KnownRows &column, int rank, size_t bytes)
        {
            Setup::ExchangeCounters result;
            result.issuedRows = uint64_t(column.sourceRows);
            result.sentRows = result.issuedRows - column.send[rank].size();
            result.receivedRows = uint64_t(column.destinationRows) - column.receive[rank].size();
            result.sentBytes = result.sentRows * bytes;
            result.receivedBytes = result.receivedRows * bytes;
            result.countMetadataBytes = 2 * column.send.size() * sizeof(index);
            return result;
        }
    }

    std::vector<NativeMigrationResult> PrepareNativeMigrations(
        const std::shared_ptr<Runtime::CommunicationContext> &coupling, const std::vector<NativeMigrationInput> &inputs,
        const std::function<void(const char *)> &checkpoint, int ghostLayers,
        OptionalRef<std::vector<Runtime::RowTransferPlan>> cellRoutes)
    {
        DNDS_check_throw_info(coupling, "native overset migration requires a coupling context");
        ForegroundPlan plan(coupling);
        plan.Prepare(inputs, ghostLayers, bool(cellRoutes));
        plan.Publish(PreparedMeshTransition::PrepareBatch(coupling, plan.requests, checkpoint));
        if (cellRoutes)
            *cellRoutes = std::move(plan.routes);
        return std::move(plan.results);
    }

    template <int dim>
    UnifiedMigration<dim> UnifiedMigration<dim>::Prepare(
        const std::shared_ptr<Runtime::CommunicationContext> &coupling, const UnifiedPartition<dim> &proposal,
        const std::vector<NativeMigrationInput> &inputs, int ghostLayers, bool keepCellRoutes,
        const std::function<void(std::string_view)> &checkpoint)
    {
        DNDS_check_throw_info(coupling, "overset placement requires a coupling context");
        const MPIInfo mpi(coupling->Communicator());
        const auto &tree = proposal.Source().Overlay().Tree();
        const bool changed = tree.Directory().Cuts() != proposal.Cuts();
        Setup::AgreeControl(coupling, std::array<uint64_t, 5>{dim, tree.Generation(), tree.Topology().Height(),
                                                              uint64_t(tree.Codec().Ordering()), changed});
        UnifiedMigration result{tree, {}, {}, {}, {}, {}, {}};
        PlacementRound round(mpi);
        std::vector<uint64_t> cuts;
        coupling->LocalStage([&]
                             {
            DNDS_check_throw_info(tree.Context()->SharesResource(*coupling) && proposal.HasCandidate() &&
                                      tree.Generation() < UINT64_MAX && proposal.Cuts().size() == size_t(mpi.size) + 1,
                                  "invalid overset placement source or cut extent");
            cuts = proposal.Cuts();
            round.Prepare(changed);
            auto &solid = round.columns[0];
            std::vector<MaterialPayload::SolidRecord> records;
            proposal.PackSolid(records, solid.send);
            solid.sourceRows = CheckedSize::Cast<index>(records.size());
            round.solid = Runtime::BuildArrayRows<uint64_t>(records.size(), [](size_t) { return MaterialPayload::SolidWords; },
                [&](size_t i, auto row) { std::copy(records[i].begin(), records[i].end(), row.begin()); }, MaterialPayload::SolidWords);
            if (!changed) return;
            const DyadicTree::SfcPartition partition(cuts, tree.Topology().RootEnd());
            auto &leaves = round.columns[1];
            leaves.sourceRows = tree.OwnedCount();
            for (index row = 0; row < tree.OwnedCount(); ++row)
            {
                const auto interval = tree.Codec().Interval(tree.OwnedNode(row));
                const int owner = partition.Owner(interval.begin);
                DNDS_check_throw_info(interval.end <= partition.RankInterval(owner).end, "overset cut splits an indivisible leaf");
                leaves.send[owner].push_back(row);
            } });
        MPI::AllreduceInPlace<MPI::Reduction::Min>(MPI::ContiguousView<uint64_t>{cuts.data(), cuts.size()}, mpi.comm);
        coupling->Preflight(cuts == proposal.Cuts(), "overset migration cuts differ between ranks");

        // Count discovery is independent of FG membership and target checks.
        round.PostCounts();
        ForegroundPlan foreground(coupling);
        foreground.Prepare(inputs, ghostLayers, keepCellRoutes);
        round.WaitCounts();
        coupling->LocalStage([&]
                             {
            round.CompleteCounts();
            result.solidMigration = Measure(round.columns[0], mpi.rank, MaterialPayload::SolidWords * sizeof(uint64_t));
            if (changed)
                result.backgroundMigration = Measure(round.columns[1], mpi.rank, (dim + 1) * sizeof(uint32_t)); });
        // Keep the retained leaf route on the original tree context even
        // when the controller uses a different preflight policy alias.
        round.Submit(tree.Context(), tree.OwnedKeys(), result.leaves);
        // The synchronous validation hook borrows the phase name. Adapt
        // the older transition API without copying a user's callback.
        if (checkpoint)
            foreground.Publish(PreparedMeshTransition::PrepareBatch(coupling, foreground.requests, std::cref(checkpoint)));
        else
            foreground.Publish(PreparedMeshTransition::PrepareBatch(coupling, foreground.requests));
        round.WaitPayload();

        coupling->LocalStage([&]
                             { result.solid = proposal.UnpackSolid(round.incomingSolid); });
        if (changed)
        {
            result.tree = Tree::FromOwnedArray(tree.Context(), tree.Topology().Height(), tree.Codec().Ordering(),
                                               std::move(round.incomingKeys), tree.Generation() + 1);
            coupling->Preflight(result.tree.Directory().Cuts() == cuts, "overset received tree differs from agreed cuts");
        }
        result.foreground = std::move(foreground.results);
        result.cells = std::move(foreground.routes);
        return result;
    }

    template struct UnifiedMigration<2>;
    template struct UnifiedMigration<3>;

    NativeMigrationResult PrepareNativeMigration(
        const std::shared_ptr<Runtime::CommunicationContext> &coupling, uint64_t bodyId,
        std::shared_ptr<UnstructuredMesh> source, const NativeFieldBundle &fields,
        const std::vector<int> &targets, const std::function<void(const char *)> &checkpoint, int ghostLayers)
    {
        auto results = PrepareNativeMigrations(coupling, {{bodyId, std::move(source), fields, targets}}, checkpoint, ghostLayers);
        return std::move(results.front());
    }
}
