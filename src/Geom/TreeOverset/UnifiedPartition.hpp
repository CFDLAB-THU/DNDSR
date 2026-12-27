#pragma once

#include "Assembly.hpp"
#include "PartitionPolicy.hpp"
#include <functional>

namespace DNDS::Geom::TreeOverset
{
    struct PartitionCounters
    {
        DyadicTree::TreeQueryCounters anchors;
        bool candidateBuilt = false;
        real candidateSeconds = 0, measurementSeconds = 0;
        Setup::ExchangeCounters anchorWeights;
        uint64_t anchorCodeSentBytes = 0, anchorCodeReceivedBytes = 0;
        uint64_t localMaterialRows = 0, localLeafRows = 0, localIncidenceRows = 0;
    };

    /// Unified positive BG/FG/solid bundles along the existing BG curve.
    /// Node-average anchors control ownership only; all geometry uses the complete
    /// overlay. Rho counts FG incidences, including inactive FG, while solid
    /// maintenance/service work has separate counters and weights.
    template <int dim>
    class UnifiedPartition
    {
        struct State
        {
            Assembly<dim> assembly;
            PlacementMetrics current, candidate;
            MigrationEstimate migration;
            std::vector<uint64_t> anchors, cuts;
            std::vector<int> targets;
            std::vector<real> leafWeights;
            PartitionCounters counters;
            explicit State(Assembly<dim> source) : assembly(std::move(source)) {}
        };
        std::shared_ptr<const State> _state;
        explicit UnifiedPartition(std::shared_ptr<const State> state) : _state(std::move(state)) {}
        const State &ProposalState() const
        {
            DNDS_check_throw_info(HasCandidate(), "no partition candidate was requested");
            return *_state;
        }
        static real Value(uint64_t bits)
        {
            real result;
            std::memcpy(&result, &bits, sizeof(result));
            return result;
        }

    public:
        /// balancedCuts=false evaluates reassociation to current BG cuts, useful
        /// for a locality-only repair. No entity-sized vector is replicated.
        /// A collective request may decline the candidate after measuring actual
        /// load and locality. The default always constructs a complete proposal.
        static UnifiedPartition Prepare(Assembly<dim> assembly, PartitionWeights weights = {}, bool balancedCuts = true,
                                        DyadicTree::CutRule rule = DyadicTree::CutRule::NearestPrefix,
                                        const std::function<bool(const PlacementMetrics &)> &request = {})
        {
            using Clock = std::chrono::steady_clock;
            const auto start = Clock::now();
            const auto &overlay = assembly.Overlay();
            const auto &tree = overlay.Tree();
            const auto context = tree.Context();
            const MPIInfo mpi(context->Communicator());
            Setup::AgreeControl(context, std::array<uint64_t, 5>{dim, overlay.Revision(), balancedCuts, uint64_t(rule), bool(request)});
            context->LocalStage([&]
                                {
                weights.Validate();
                DNDS_check_throw_info(rule == DyadicTree::CutRule::NearestPrefix || rule == DyadicTree::CutRule::FirstCrossing,
                                      "invalid overset cut rule"); });
            Setup::AgreeControl(context, std::array<uint64_t, 7>{RealBits(weights.backgroundBase), RealBits(weights.backgroundActive),
                                                                 RealBits(weights.foregroundBase), RealBits(weights.foregroundActive), RealBits(weights.solidBase),
                                                                 RealBits(weights.foregroundIncidence), RealBits(weights.solidIncidence)});
            std::shared_ptr<State> result;
            struct Deposit
            {
                int owner;
                index local;
                real work;
            };
            std::vector<Deposit> locations;
            Runtime::Array<uint64_t> anchorCodes;
            real currentWork = 0;
            context->LocalStage([&]
                                {
                result = std::make_shared<State>(assembly);
                const RootGeometry<dim> world(overlay.Root(), tree.Topology().Height());
                const auto fg = assembly.ReadForegroundActive(), bg = assembly.ReadBackgroundActive();
                result->anchors.resize(overlay.Owned().size());
                locations.reserve(overlay.Owned().size());
                const auto read = overlay.ReadOwnedHits();
                for (size_t row = 0; row < overlay.Owned().size(); ++row)
                {
                    const auto &cell = overlay.Owned()[row];
                    const auto point = world.NormalizedPoint(overlay.Geometry(cell).NodeAverage());
                    const auto bounds = point.Bounds();
                    const real work = cell.role == MaterialRole::Solid ? weights.solidBase :
                        weights.foregroundBase + weights.foregroundActive * fg.View()(row, 0);
                    currentWork += work;
                    const auto hits = read.BorrowRow(row);
                    DyadicTree::LeafLocation<dim> anchor;
                    auto code = std::numeric_limits<uint64_t>::max();
                    for (const auto &hit : hits)
                    {
                        const auto leaf = world.NormalizedCellBounds(hit.key);
                        if (!world.Intersects(bounds, leaf)) continue;
                        // The closed leaf contains the entire enclosure, or an
                        // exact comparison must resolve a rounded face contact.
                        const bool contained = (leaf.lower.array() <= bounds.lower.array()).all() &&
                                               (bounds.upper.array() <= leaf.upper.array()).all();
                        if (!contained && !point.InBox(leaf)) continue;
                        // Only genuine shared-boundary contacts can tie.
                        const auto next = tree.Codec().Interval(hit.key).begin;
                        if (next < code) { code = next; anchor = hit; }
                    }
                    DNDS_check_throw_info(anchor.owner >= 0, "placement anchor has no BG leaf");
                    result->anchors[row] = code;
                    locations.push_back({anchor.owner, anchor.local, work});
                }
                auto &leafWork = result->leafWeights;
                leafWork.resize(size_t(tree.OwnedCount()));
                for (index row = 0; row < tree.OwnedCount(); ++row)
                    leafWork[size_t(row)] = weights.backgroundBase + weights.backgroundActive * bg.View()(size_t(row), 0);
                for (const auto &support : overlay.Support())
                    leafWork[size_t(support.leaf)] += support.material.role == MaterialRole::Solid ?
                        weights.solidIncidence : weights.foregroundIncidence;
                // Charge current owners before anchor deposits turn these into candidate bundle weights.
                for (real work : leafWork) currentWork += work;
                DNDS_check_throw_info(std::isfinite(currentWork), "local partition weight overflow");
                result->counters.localMaterialRows = overlay.Owned().size();
                result->counters.localLeafRows = leafWork.size();
                result->counters.localIncidenceRows = overlay.Support().size();
                anchorCodes = Runtime::BuildArrayRows<uint64_t>(result->anchors.size(), [](size_t) { return size_t(1); },
                    [&](size_t row, auto out) { out[0] = result->anchors[row]; }, 1); });
            const Runtime::PayloadPlan anchorPayload(overlay.SourceToGeometry(), anchorCodes.Layout(), Runtime::ElementSchema::Arithmetic<uint64_t>());
            Runtime::Array<uint64_t> supportAnchors;
            context->LocalStage([&]
                                { supportAnchors = Runtime::Array<uint64_t>(anchorPayload.DestinationLayout()); });
            auto binding = anchorPayload.Bind(anchorCodes, supportAnchors);
            auto operation = binding.Begin();
            operation.Wait();
            std::array<uint64_t, 5> actual{};
            context->LocalStage([&]
                                {
                result->current.rankWork.resize(size_t(mpi.size));
                const auto read = supportAnchors.Read();
                std::vector<int> owners(overlay.SupportGeometry().size());
                for (size_t row = 0; row < owners.size(); ++row)
                    owners[row] = tree.Directory().Owner(read.View()(row, 0));
                for (const auto &support : overlay.Support())
                {
                    const bool remote = support.sourceRank != mpi.rank;
                    if (support.material.role == MaterialRole::Foreground)
                    {
                        ++actual[0];
                        actual[1] += remote;
                        actual[2] += owners[size_t(support.geometryRow)] != mpi.rank;
                    }
                    else { ++actual[3]; actual[4] += remote; }
                }
                const auto &route = overlay.SourceToGeometry();
                for (int rank = 0; rank < mpi.size; ++rank)
                    if (rank != mpi.rank)
                    {
                        result->counters.anchorCodeSentBytes += route.SendRows()[size_t(rank)].size() * sizeof(uint64_t);
                        result->counters.anchorCodeReceivedBytes += route.ReceiveRows()[size_t(rank)].size() * sizeof(uint64_t);
                    } });
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(actual, mpi.comm);
            auto &current = result->current;
            DNDS_check_throw_info(MPI::Allgather(&currentWork, 1, MPI_DOUBLE, current.rankWork.data(), 1, MPI_DOUBLE, mpi.comm) == MPI_SUCCESS,
                                  "rank work exchange failed");
            bool propose = true;
            context->LocalStage([&]
                                {
                current.imbalance = WorkImbalance(current.rankWork);
                current.foregroundIncidences = actual[0];
                current.remoteForegroundIncidences = actual[1];
                current.anchorRemoteForegroundIncidences = actual[2];
                current.solidIncidences = actual[3];
                current.remoteSolidIncidences = actual[4];
                if (actual[0])
                {
                    current.rho = real(actual[1]) / actual[0];
                    current.rhoAnchor = real(actual[2]) / actual[0];
                }
                if (request) propose = request(current); });
            if (request)
                Setup::AgreeControl(context, std::array<uint64_t, 1>{propose});
            const auto measured = Clock::now();
            result->counters.measurementSeconds = std::chrono::duration<real>(measured - start).count();
            if (!propose)
                return UnifiedPartition(std::move(result));

            std::vector<std::array<uint64_t, 2>> deposits;
            std::vector<std::vector<index>> peers;
            context->LocalStage([&]
                                {
                peers.resize(size_t(mpi.size));
                deposits.reserve(locations.size());
                result->targets.resize(locations.size());
                for (const auto &entry : locations)
                {
                    peers[size_t(entry.owner)].push_back(index(deposits.size()));
                    deposits.push_back({uint64_t(entry.local), RealBits(entry.work)});
                } });
            const auto incoming = Setup::ExchangeRecords(context, deposits, peers);
            context->LocalStage([&]
                                {
                result->counters.anchorWeights = incoming.counters;
                const auto read = incoming.rows.Read();
                for (size_t row = 0; row < size_t(incoming.rows.RowCount()); ++row)
                {
                    const auto record = read.BorrowRow(row);
                    DNDS_check_throw_info(record[0] < uint64_t(tree.OwnedCount()), "anchor weight targets absent BG row");
                    result->leafWeights[size_t(record[0])] += Value(record[1]);
                } });
            result->cuts = balancedCuts ? tree.WeightedCuts(result->leafWeights, rule) : tree.Directory().Cuts();
            const DyadicTree::SfcPartition candidate(result->cuts, tree.Topology().RootEnd());
            std::array<uint64_t, 5> predicted{};
            context->LocalStage([&]
                                {
                result->candidate.rankWork.assign(size_t(mpi.size), 0);
                std::vector<int> futureLeafOwners(result->leafWeights.size());
                for (index row = 0; row < tree.OwnedCount(); ++row)
                {
                    const int owner = candidate.Owner(tree.Codec().Interval(tree.OwnedNode(row)).begin);
                    futureLeafOwners[size_t(row)] = owner;
                    result->candidate.rankWork[size_t(owner)] += result->leafWeights[size_t(row)];
                    predicted[3] += owner != mpi.rank;
                }
                for (size_t row = 0; row < overlay.Owned().size(); ++row)
                {
                    const int owner = candidate.Owner(result->anchors[row]);
                    result->targets[row] = owner;
                    predicted[overlay.Owned()[row].role == MaterialRole::Foreground ? 2 : 4] += owner != mpi.rank;
                }
                const auto read = supportAnchors.Read();
                std::vector<int> owners(overlay.SupportGeometry().size());
                for (size_t row = 0; row < owners.size(); ++row)
                    owners[row] = candidate.Owner(read.View()(row, 0));
                for (const auto &support : overlay.Support())
                {
                    const bool remote = owners[size_t(support.geometryRow)] != futureLeafOwners[size_t(support.leaf)];
                    predicted[support.material.role == MaterialRole::Foreground ? 0 : 1] += remote;
                } });
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(predicted, mpi.comm);
            auto &next = result->candidate;
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<real>{next.rankWork.data(), next.rankWork.size()}, mpi.comm);
            context->LocalStage([&]
                                {
                next.imbalance = WorkImbalance(next.rankWork);
                next.foregroundIncidences = actual[0];
                next.remoteForegroundIncidences = next.anchorRemoteForegroundIncidences = predicted[0];
                next.solidIncidences = actual[3];
                next.remoteSolidIncidences = predicted[1];
                if (actual[0]) next.rho = next.rhoAnchor = real(predicted[0]) / actual[0];
                result->migration = {predicted[2], predicted[3], predicted[4]}; });
            result->counters.candidateBuilt = true;
            result->counters.candidateSeconds = std::chrono::duration<real>(Clock::now() - measured).count();
            return UnifiedPartition(std::move(result));
        }
        void ValidateFor(const Assembly<dim> &assembly) const
        {
            DNDS_check_throw_info(assembly.Publication() == _state->assembly.Publication(), "partition proposal belongs to another assembly");
        }
        const Assembly<dim> &Source() const { return _state->assembly; }
        const PlacementMetrics &Current() const { return _state->current; }
        bool HasCandidate() const { return _state->counters.candidateBuilt; }
        const PlacementMetrics &Candidate() const { return ProposalState().candidate; }
        const MigrationEstimate &Migration() const { return ProposalState().migration; }
        /// Empty on a metrics-only result. Anchor codes are available in both modes.
        const auto &Cuts() const { return _state->cuts; }
        const auto &OwnedAnchorCodes() const { return _state->anchors; }
        const auto &OwnedTargetRanks() const { return ProposalState().targets; }
        const auto &LeafWeights() const { return ProposalState().leafWeights; }
        const PartitionCounters &Counters() const { return _state->counters; }
        PartitionDecision Decide(const PartitionPolicy &policy, uint64_t epoch,
                                 std::optional<uint64_t> lastMigration = {}, bool force = false) const
        {
            const auto context = Source().Overlay().Tree().Context();
            policy.Agree(context);
            Setup::AgreeControl(context, std::array<uint64_t, 4>{epoch, lastMigration.has_value(), lastMigration.value_or(0), force});
            PartitionDecision decision;
            context->LocalStage([&]
                                {
                decision = policy.AssessCurrent(Current(), epoch, lastMigration, force);
                if (decision.reason == PartitionReason::Requested)
                    decision = policy.Decide(Current(), Candidate(), Migration(), epoch, lastMigration, force); });
            Setup::AgreeControl(context, std::array<uint64_t, 6>{uint64_t(decision.action), uint64_t(decision.reason),
                                                                 decision.loadTriggered, decision.localityTriggered, decision.forced, decision.degraded});
            return decision;
        }

    private:
        template <int>
        friend struct UnifiedMigration;

        // The standalone and joint protocols preserve the same per-peer
        // record order, material IDs and validation of represented solids.
        void PackSolid(std::vector<MaterialPayload::SolidRecord> &records, std::vector<std::vector<index>> &peers) const
        {
            const auto &overlay = Source().Overlay();
            const auto &targets = OwnedTargetRanks();
            peers.resize(size_t(overlay.Tree().Size()));
            for (size_t row = 0; row < overlay.Owned().size(); ++row)
            {
                const auto &cell = overlay.Owned()[row];
                if (cell.role != MaterialRole::Solid)
                    continue;
                peers.at(size_t(targets.at(row))).push_back(index(records.size()));
                records.push_back(MaterialPayload::EncodeSolid(cell));
            }
        }

        std::vector<MaterialCell> UnpackSolid(const Runtime::Array<uint64_t> &rows) const
        {
            const auto read = rows.Read();
            std::vector<MaterialCell> result(size_t(rows.RowCount()));
            for (size_t row = 0; row < result.size(); ++row)
            {
                result[row] = MaterialPayload::DecodeSolid(read.View()[row], Source().Overlay().Poses().size());
                result[row].Validate(dim);
            }
            return result;
        }

    public:
        /// Auxiliary represented-solid primitives follow the same anchor cuts.
        /// Authoritative FG cells must use native mesh/field migration instead.
        std::vector<MaterialCell> MigrateSolid(Setup::ExchangeCounters *counters = nullptr) const
        {
            DNDS_check_throw_info(HasCandidate(), "solid migration requires a partition proposal");
            const auto context = Source().Overlay().Tree().Context();
            std::vector<MaterialPayload::SolidRecord> records;
            std::vector<std::vector<index>> peers;
            context->LocalStage([&]
                                { PackSolid(records, peers); });
            const auto incoming = Setup::ExchangeRecords(context, records, std::move(peers));
            std::vector<MaterialCell> result;
            context->LocalStage([&]
                                { result = UnpackSolid(incoming.rows); });
            if (counters)
                *counters += incoming.counters;
            return result;
        }
    };
}
