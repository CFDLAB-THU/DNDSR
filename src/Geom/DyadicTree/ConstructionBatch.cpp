#include "ConstructionBatch.hpp"
#include "LeafRepartition.hpp"
#include "Geom/Setup/MeshCounts.hpp"
#include "Geom/Setup/GatherRound.hpp"
#include "Geom/Setup/PartitionOrder.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include <numeric>

namespace DNDS::Geom::DyadicTree
{
    template <int dim>
    DistributedDyadicTree<dim> ConstructionBatch::Root(const std::shared_ptr<Runtime::CommunicationContext> &context,
                                                       unsigned height, SfcOrdering ordering)
    {
        using Mesh = DistributedDyadicTree<dim>;
        const MPIInfo mpi(context->Communicator());
        auto rows = Runtime::BuildArrayRows<uint32_t>(mpi.rank ? 0 : 1, [](size_t)
                                                      { return dim + 1; }, [](size_t, auto row)
                                                      { std::fill(row.begin(), row.end(), 0); }, dim + 1);
        auto state = Mesh::PrepareOwned(context, SfcCodec<dim>(height, ordering), std::move(rows), 1);
        state->rankExtents.resize(size_t(mpi.size));
        state->rankExtents.front() = {0, state->codec.Topology().RootEnd(), 1};
        Mesh::PrepareDirectory(*state);
        return Mesh(std::move(state));
    }
    template DistributedDyadicTree<2> ConstructionBatch::Root<2>(const std::shared_ptr<Runtime::CommunicationContext> &, unsigned, SfcOrdering);
    template DistributedDyadicTree<3> ConstructionBatch::Root<3>(const std::shared_ptr<Runtime::CommunicationContext> &, unsigned, SfcOrdering);

    struct ConstructionBatch::Import : Setup::MeshMember
    {
        Owned &input;
        using Plane = DistributedDyadicTree<2>;
        using Volume = DistributedDyadicTree<3>;
        std::variant<std::shared_ptr<Plane::State>, std::shared_ptr<Volume::State>> state;

        static MPIInfo Membership(const Owned &in)
        {
            DNDS_check_throw_info(in.context && (in.dimension == 2 || in.dimension == 3), "invalid imported tree membership");
            return MPIInfo(in.context->Communicator());
        }
        explicit Import(Owned &in) : MeshMember(Membership(in)), input(in) {}
        std::string Describe() const
        {
            return std::to_string(input.dimension) + "/" + std::to_string(input.height) + "/" +
                   std::to_string(int(input.ordering)) + "/" + std::to_string(input.generation);
        }
        template <int dim>
        DNDS_LOCAL_OPERATOR void Prepare()
        {
            using Mesh = DistributedDyadicTree<dim>;
            auto keys = Mesh::PrepareOwned(input.context, SfcCodec<dim>(input.height, input.ordering),
                                           std::move(input.keys), input.generation);
            keys->rankExtents.resize(size_t(mpi.size));
            keys->rankExtents[mpi.rank] = Mesh::OwnedExtent(*keys);
            state = std::move(keys);
        }
        DNDS_LOCAL_OPERATOR Tree Publish()
        {
            return std::visit([](auto &keys) -> Tree
                              {
                using Mesh = std::conditional_t<std::is_same_v<std::decay_t<decltype(keys)>, std::shared_ptr<Plane::State>>, Plane, Volume>;
                Mesh::PrepareDirectory(*keys);
                return Mesh(std::move(keys)); }, state);
        }
        auto &Extents() noexcept
        {
            return std::visit([](auto &keys) -> auto &
                              { return keys->rankExtents; }, state);
        }
    };

    std::vector<std::optional<ConstructionBatch::Tree>> ConstructionBatch::Restore(
        const std::shared_ptr<Runtime::CommunicationContext> &context, std::vector<OwnedSlot> inputs)
    {
        DNDS_check_throw_info(context, "missing tree archive control context");
        const MPIInfo control(context->Communicator());
        Setup::MeshGroup<Import> group(control, context, inputs);
        std::vector<std::optional<Tree>> results;
        MPI::LocalStage(control, [&]
                        {
            results.resize(inputs.size());
            for(Import &lane : group.members)
            {
                if(lane.input.dimension == 2) lane.Prepare<2>();
                else lane.Prepare<3>();
            } });
        static_assert(sizeof(std::array<uint64_t, 3>) == 3 * sizeof(uint64_t));
        Setup::GatherRound round(control, group.members.size(), 1);
        for (Import &lane : group.members)
            round.PostFixed(lane.mpi, lane.Extents(), 3, MPI_UINT64_T);
        round.Wait();
        MPI::LocalStage(control, [&]
                        {
            for(Import &lane : group.members) results[lane.slot].emplace(lane.Publish()); });
        return results;
    }

    struct ConstructionBatch::Member : Setup::MeshMember
    {
        Result result;
        const std::vector<uint8_t> &original;
        ConstructionPolicy policy;
        std::vector<index> predicted;
        std::vector<uint64_t> cuts;
        std::vector<uint8_t> moved;
        Setup::PartitionOrder order;
        Runtime::Array<uint8_t> received;
        std::tuple<std::vector<Setup::PartitionColumn<uint8_t>>> payloads;

        explicit Member(const Slot::value_type &input)
            : MeshMember(MPIInfo(std::visit([](const auto &r)
                                            { return r.tree.Context()->Communicator(); }, input))),
              result{std::visit([](const auto &r) -> Tree
                                { return r.tree; }, input),
                     {},
                     {}},
              original(std::visit([](const auto &r) -> const auto &
                                  { return r.marks; }, input)),
              policy(std::visit([](const auto &r)
                                { return r.policy; }, input))
        {
            std::visit([&](const auto &tree)
                       {
                result.report.owners = policy.LocalOwners(tree);
                DNDS_check_throw_info(original.size() == size_t(tree.OwnedCount()), "construction mark count differs");
                for (index row = 0; row < tree.OwnedCount(); ++row)
                    if (original[row])
                        DNDS_check_throw_info(original[row] == 1 && tree.OwnedNode(row).level < tree.Topology().Height(),
                                              "invalid mark or refinement exceeds tree depth"); }, result.tree);
        }

        std::string Describe() const
        {
            std::string text = std::to_string(result.tree.index());
            for (auto value : policy.Controls())
                text += "/" + std::to_string(value);
            std::visit([&](const auto &tree)
                       {
                text += "/" + std::to_string(tree.Generation()) + "/" + std::to_string(tree.Topology().Height()) +
                        "/" + std::to_string(int(tree.Codec().Ordering()));
                for (auto cut : tree.Directory().Cuts()) text += "/" + std::to_string(cut); }, result.tree);
            return text;
        }

        const auto &Marks() const { return result.report.precut ? moved : original; }
        std::array<index, 2> Counts() const
        {
            const auto &marks = Marks();
            return {index(marks.size()), std::count(marks.begin(), marks.end(), uint8_t(1))};
        }
        bool NeedsPrecut() const { return policy.maximumLocalLeaves && result.report.peak > policy.maximumLocalLeaves; }
        bool NeedsCut(bool before) const
        {
            const auto &r = result.report;
            return r.splits && r.owners > 1 && (NeedsPrecut() || (!before && policy.NeedsCut(r.peak, r.ceiling)));
        }

        /// Recount after moving indivisible parents, preserving the original
        /// prediction in the public diagnostic and verifying actual capacity.
        DNDS_LOCAL_OPERATOR void Predict(const Setup::MeshCounts<2> &counts, bool after)
        {
            auto &r = result.report;
            const auto extra = std::visit([](const auto &tree)
                                          { return tree.Topology().ChildCount - 1; }, result.tree);
            predicted.resize(size_t(mpi.size));
            uint64_t input = 0, splits = 0, total = 0, peak = 0;
            for (int peer = 0; peer < mpi.size; ++peer)
            {
                const auto [rows, marked] = counts.Peer(*this, peer);
                const auto count = CheckedSize::Add(rows, CheckedSize::Multiply(index(extra), marked));
                predicted[peer] = count;
                DNDS_check_throw_info(uint64_t(count) <= UINT64_MAX - total, "global construction count overflow");
                input += rows;
                splits += marked;
                total += count;
                peak = std::max(peak, uint64_t(count));
            }
            if (after)
            {
                DNDS_check_throw_info(total == r.total && splits == r.splits && input == r.input &&
                                          (!policy.maximumLocalLeaves || peak <= policy.maximumLocalLeaves),
                                      "indivisible parent families exceed construction memory limit");
                return;
            }
            r.input = input;
            r.splits = splits;
            r.total = total;
            r.peak = peak;
            r.ceiling = total / r.owners + uint64_t(total % r.owners != 0);
            DNDS_check_throw_info(!NeedsPrecut() || (policy.mode != ConstructionMode::Never && r.ceiling <= policy.maximumLocalLeaves),
                                  "construction memory budget cannot admit split");
        }

        /// The unique old owner supplies each nonterminal SFC cut. Before
        /// expansion, round forward to the end of an indivisible family.
        DNDS_LOCAL_OPERATOR void Contribute(bool before, std::vector<uint64_t> &edges, size_t stride) const
        {
            if (!NeedsCut(before))
                return;
            const auto first = std::accumulate(predicted.begin(), predicted.begin() + mpi.rank, uint64_t{0});
            const auto end = first + predicted[mpi.rank];
            const auto &r = result.report;
            auto out = edges.begin() + slot * stride;
            std::visit([&](const auto &tree)
                       {
                std::fill_n(out, mpi.size + 1, tree.Topology().RootEnd());
                out[0] = 0;
                uint64_t ordinal = first;
                index row = 0;
                for (int rank = 1; rank < r.owners; ++rank)
                {
                    const auto target = (r.total / r.owners) * rank + std::min<uint64_t>(r.total % r.owners, rank);
                    if (target < first || target >= end) continue;
                    if (before)
                    {
                        while (ordinal < target)
                            ordinal += 1 + (tree.Topology().ChildCount - 1) * original.at(row++);
                    }
                    else row = index(target - first);
                    out[rank] = row == tree.OwnedCount() ? tree.Directory().RankInterval(mpi.rank).end :
                                tree.Codec().Interval(tree.OwnedNode(row)).begin;
                } }, result.tree);
        }

        DNDS_LOCAL_OPERATOR void RequestCut(bool before, const std::vector<uint64_t> &edges, size_t stride,
                                            std::optional<LeafRepartition::Input> &request)
        {
            if (!NeedsCut(before))
                return;
            auto first = edges.begin() + slot * stride;
            cuts.assign(first, first + mpi.size + 1);
            std::visit([&](const auto &tree)
                       {
                if (cuts == tree.Directory().Cuts()) return;
                constexpr int dim = std::is_same_v<std::decay_t<decltype(tree)>, DistributedDyadicTree<2>> ? 2 : 3;
                request.emplace(LeafRepartition::Request<dim>{tree, cuts}); }, result.tree);
        }

        DNDS_LOCAL_OPERATOR void Adopt(bool before, LeafRepartition::Output &output)
        {
            std::visit([&](auto &value)
                       {
                const auto &route = value.leaves;
                const size_t bytes = (1 + value.tree.Topology().Root().anchor.size()) * sizeof(uint32_t);
                Setup::ExchangeCounters traffic;
                traffic.issuedRows = route.SourceRows();
                traffic.sentRows = traffic.issuedRows - route.SendRows()[mpi.rank].size();
                traffic.receivedRows = route.DestinationRows() - route.ReceiveRows()[mpi.rank].size();
                traffic.sentBytes = traffic.sentRows * bytes;
                traffic.receivedBytes = traffic.receivedRows * bytes;
                traffic.countMetadataBytes = 2 * uint64_t(mpi.size) * sizeof(index);
                result.migration += traffic;
                result.tree = std::move(value.tree);
                if (before)
                {
                    result.report.precut = true;
                    order.Assign(route, true);
                    auto flags = Runtime::BuildArrayRows<uint8_t>(original.size(), [](size_t) { return 1; },
                        [&](size_t row, auto dst) { dst[0] = original[row]; }, 1);
                    std::get<0>(payloads).push_back(order.Column(flags, received));
                }
                else result.report.cut = true; }, output);
        }

        DNDS_LOCAL_OPERATOR void ReadMarks()
        {
            if (!result.report.precut)
                return;
            auto read = received.Read();
            moved.resize(size_t(received.RowCount()));
            for (size_t i = 0; i < moved.size(); ++i)
                moved[i] = read.View()(i, 0);
            std::get<0>(payloads).clear();
        }

        DNDS_LOCAL_OPERATOR void Expand()
        {
            if (!result.report.splits)
                return;
            std::visit([&](auto &tree)
                       {
                using Mesh = std::decay_t<decltype(tree)>;
                DNDS_check_throw_info(tree.Generation() < UINT64_MAX && Marks().size() == size_t(tree.OwnedCount()),
                                      "invalid refinement generation or migrated marks");
                constexpr size_t dim = std::tuple_size_v<decltype(tree.Topology().Root().anchor)>;
                Runtime::Array<uint32_t> keys(Runtime::RowLayout::Dense(predicted[mpi.rank], dim + 1));
                {
                    auto write = keys.Write();
                    auto view = write.View();
                    index i = 0;
                    tree.VisitRefined(Marks(), [&](const auto &node, index)
                                      {
                        std::copy(node.anchor.begin(), node.anchor.end(), view.Row(i));
                        view(i++, dim) = node.level; });
                    DNDS_check_throw_info(i == predicted[mpi.rank], "incomplete expansion");
                }
                auto state = Mesh::PrepareOwned(tree.Context(), tree.Codec(), std::move(keys), tree.Generation() + 1);
                state->rankExtents = tree._state->rankExtents;
                for (int r = 0; r < mpi.size; ++r)
                    state->rankExtents[r][2] = predicted[r];
                Mesh::PrepareDirectory(*state);
                tree = Mesh(std::move(state)); }, result.tree);
        }

        DNDS_LOCAL_OPERATOR void Validate()
        {
            auto &r = result.report;
            std::visit([&](const auto &tree)
                       {
                for (int peer = 0; peer < mpi.size; ++peer)
                    r.postPeak = std::max(r.postPeak, uint64_t(tree.RankLeafCount(peer)));
                DNDS_check_throw_info((mpi.rank < r.owners || !tree.OwnedCount()) && (!r.cut || r.postPeak <= r.ceiling) &&
                                       (!policy.maximumLocalLeaves || r.postPeak <= policy.maximumLocalLeaves),
                                       "invalid construction cut or BG ownership"); }, result.tree);
        }

        using Group = Setup::MeshGroup<Member>;
        static void PredictAll(Group &group, bool after)
        {
            const Setup::MeshCounts<2> counts(group, [](const Member &m)
                                              { return m.Counts(); });
            MPI::LocalStage(group.control, [&]
                            { for (Member &m : group.members) m.Predict(counts, after); });
        }

        static void Recut(Group &group, bool before)
        {
            const double start = MPI_Wtime();
            const auto stride = size_t(group.control.size) + 1;
            std::vector<uint64_t> edges;
            std::vector<std::optional<LeafRepartition::Input>> requests;
            MPI::LocalStage(group.control, [&]
                            {
                edges.assign(CheckedSize::Multiply(stride, group.slots.size()), UINT64_MAX);
                requests.resize(group.slots.size());
                for (Member &m : group.members) m.Contribute(before, edges, stride); });
            MPI::AllreduceInPlace<MPI::Reduction::Min>(MPI::ContiguousView<uint64_t>{edges.data(), edges.size()}, group.control.comm);
            MPI::LocalStage(group.control, [&]
                            { for (Member &m : group.members) m.RequestCut(before, edges, stride, requests[m.slot]); });
            auto results = LeafRepartition::PrepareBatch(group.control, group.context, requests);
            MPI::LocalStage(group.control, [&]
                            {
                for (Member &m : group.members)
                    if (auto &changed = results[m.slot]) m.Adopt(before, *changed); });
            if (before)
            {
                auto pending = Setup::PayloadRound<uint8_t>::Submit(group);
                pending.Wait();
                MPI::LocalStage(group.control, [&]
                                { for (Member &m : group.members) m.ReadMarks(); });
                PredictAll(group, true);
            }
            const auto elapsed = MPI_Wtime() - start;
            for (Member &m : group.members)
                if (m.NeedsCut(before))
                    m.result.report.migrationSeconds += elapsed;
        }
    };

    std::vector<std::optional<ConstructionBatch::Result>> ConstructionBatch::Split(
        const std::shared_ptr<Runtime::CommunicationContext> &context, const std::vector<Slot> &inputs)
    {
        DNDS_check_throw_info(context, "missing tree construction context");
        const MPIInfo control(context->Communicator());
        Setup::MeshGroup<Member> group(control, context, inputs);
        Member::PredictAll(group, false);
        std::array<int, 2> cuts{};
        for (Member &member : group.members)
        {
            cuts[0] |= member.NeedsCut(true);
            cuts[1] |= member.NeedsCut(false);
        }
        MPI::AllreduceInPlace<MPI::Reduction::Max>(cuts, control.comm);
        if (cuts[0])
            Member::Recut(group, true);
        MPI::LocalStage(control, [&]
                        { for (Member &m : group.members) m.Expand(); });
        if (cuts[1])
            Member::Recut(group, false);
        std::vector<std::optional<Result>> results;
        MPI::LocalStage(control, [&]
                        {
            results.resize(inputs.size());
            for (Member &m : group.members)
            {
                m.Validate();
                results[m.slot].emplace(std::move(m.result));
            } });
        return results;
    }

    template <class Tree>
    Tree ConstructionSplit(const Tree &input, const std::vector<uint8_t> &marks, const ConstructionPolicy &policy,
                           Setup::ExchangeCounters &migration, std::vector<ConstructionRound> &history)
    {
        constexpr int dim = std::tuple_size_v<decltype(input.Topology().Root().anchor)>;
        auto batch = ConstructionBatch::Split(input.Context(), {ConstructionBatch::Request<dim>{input, marks, policy}});
        auto &result = batch.front().value();
        if (result.report.splits)
        {
            input.Context()->LocalStage([&]
                                        { history.push_back(result.report); });
            migration += result.migration;
        }
        return std::get<Tree>(std::move(result.tree));
    }

    template DistributedDyadicTree<2> ConstructionSplit(const DistributedDyadicTree<2> &, const std::vector<uint8_t> &, const ConstructionPolicy &, Setup::ExchangeCounters &, std::vector<ConstructionRound> &);
    template DistributedDyadicTree<3> ConstructionSplit(const DistributedDyadicTree<3> &, const std::vector<uint8_t> &, const ConstructionPolicy &, Setup::ExchangeCounters &, std::vector<ConstructionRound> &);
}
