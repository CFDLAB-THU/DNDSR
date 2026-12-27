#include "Geom/DyadicTree/LeafRepartition.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "Geom/Setup/PartitionRows.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include <numeric>

namespace DNDS::Geom::DyadicTree
{
    namespace
    {
        using Route = Runtime::RowTransferPlan;
        using Routes = std::vector<std::vector<Route>>;

        /// Expand the same peer offsets used to ship the keys. Row
        /// numbers refer to the complete local interval in each order.
        std::vector<std::vector<index>> Intersections(const std::vector<index> &offsets)
        {
            std::vector<std::vector<index>> rows(offsets.size() - 1);
            for (size_t peer = 0; peer < rows.size(); ++peer)
            {
                rows[peer].resize(size_t(offsets[peer + 1] - offsets[peer]));
                std::iota(rows[peer].begin(), rows[peer].end(), offsets[peer]);
            }
            return rows;
        }
    }

    struct LeafRepartition::Member : Setup::MeshMember
    {
        const Input input;
        std::vector<index> source, destination;
        std::vector<index> sendOffsets, sendRows, incoming;
        std::tuple<std::vector<Setup::PartitionColumn<uint32_t>>> payloads;
        Runtime::Array<uint32_t> received;
        std::optional<Output> result;

        explicit Member(const Input &request)
            : MeshMember(MPIInfo(std::visit([](const auto &r)
                                            { return r.tree.Context()->Communicator(); }, request))),
              input(request)
        {
            std::visit([&](const auto &r)
                       {
                DNDS_check_throw_info(r.tree.Generation() < UINT64_MAX && r.cuts.size() == size_t(mpi.size) + 1 &&
                                          r.cuts != r.tree.Directory().Cuts(), "expected a changed tree partition");
                (void)SfcPartition(r.cuts, r.tree.Topology().RootEnd());
                source.resize(r.cuts.size());
                for (int i = 0; i < mpi.size; ++i)
                    source[i + 1] = CheckedSize::Add(source[i], r.tree.RankLeafCount(i)); }, input);
        }

        std::string Describe() const
        {
            return std::visit([&](const auto &r)
                              {
                const auto &tree = r.tree;
                auto text = std::to_string(input.index()) + "/" + std::to_string(tree.Generation()) + "/" +
                            std::to_string(tree.Topology().Height()) + "/" + std::to_string(int(tree.Codec().Ordering()));
                for (size_t i = 0; i < source.size(); ++i)
                    text += "/" + std::to_string(source[i]) + "," + std::to_string(tree.Directory().Cuts()[i]) +
                            "," + std::to_string(r.cuts[i]);
                return text; }, input);
        }

        /// A cut inside a local half-open SFC interval must be the start of
        /// a real leaf. Every nonterminal edge has exactly one old owner.
        DNDS_LOCAL_OPERATOR void Contribute(std::vector<index> &offsets, size_t stride) const
        {
            std::visit([&](const auto &r)
                       {
                const auto range = r.tree.Directory().RankInterval(mpi.rank);
                const auto &starts = r.tree._state->starts;
                for (size_t i = 0; i < r.cuts.size(); ++i)
                {
                    const auto cut = r.cuts[i];
                    if (cut == r.tree.Topology().RootEnd())
                        offsets[slot * stride + i] = source.back();
                    else if (range.begin <= cut && cut < range.end)
                    {
                        const auto found = std::lower_bound(starts.begin(), starts.end(), cut);
                        DNDS_check_throw_info(found != starts.end() && *found == cut, "SFC cut would split an indivisible leaf");
                        offsets[slot * stride + i] = source[mpi.rank] + index(found - starts.begin());
                    }
                } }, input);
        }

        /// Each peer receives a contiguous slice. Concatenating slices in
        /// member order gives the exact destination order, even for empty
        /// intervals and reversed subcommunicators. The provider translates
        /// the peers to control ranks only after these columns are formed.
        DNDS_LOCAL_OPERATOR void Pack(const std::vector<index> &offsets, size_t stride)
        {
            const auto first = offsets.begin() + slot * stride;
            destination.assign(first, first + source.size());
            DNDS_check_throw_info(destination.front() == 0 && destination.back() == source.back() &&
                                      std::is_sorted(destination.begin(), destination.end()),
                                  "incomplete recut leaf offsets");
            const auto rank = mpi.rank;
            for (size_t i = 0; i < source.size(); ++i)
            {
                sendOffsets.push_back(std::clamp(destination[i], source[rank], source[rank + 1]) - source[rank]);
                incoming.push_back(std::clamp(source[i], destination[rank], destination[rank + 1]) - destination[rank]);
            }
            sendRows.resize(size_t(sendOffsets.back()));
            std::iota(sendRows.begin(), sendRows.end(), index(0));
            std::visit([&](const auto &r)
                       { std::get<0>(payloads).push_back({r.tree.OwnedKeys(), received, sendOffsets, sendRows, incoming}); }, input);
        }

        DNDS_LOCAL_OPERATOR void MakeRoute(Route::KnownRows &rows) const
        {
            rows.sourceRows = sendOffsets.back();
            rows.destinationRows = incoming.back();
            rows.send = Intersections(sendOffsets);
            rows.receive = Intersections(incoming);
        }

        /// Reconstruct metadata from the agreed offsets and cuts. The same
        /// local key and rank interval checks apply as for FromOwnedArray.
        DNDS_LOCAL_OPERATOR void Publish(const Routes &plans)
        {
            std::visit([&](const auto &r)
                       {
                constexpr int dim = std::decay_t<decltype(r)>::dimension;
                using Tree = DistributedDyadicTree<dim>;
                auto state = Tree::PrepareOwned(r.tree.Context(), r.tree.Codec(), std::move(received), r.tree.Generation() + 1);
                state->rankExtents.resize(size_t(mpi.size));
                for (int i = 0; i < mpi.size; ++i)
                {
                    const auto count = destination[i + 1] - destination[i];
                    if (count)
                        state->rankExtents[i] = {r.cuts[i], r.cuts[i + 1], uint64_t(count)};
                }
                Tree::PrepareDirectory(*state);
                DNDS_check_throw_info(state->directory->Cuts() == r.cuts, "received leaves differ from requested cuts");
                result.emplace(Result<dim>{Tree(std::move(state)), plans.at(slot).at(0)}); }, input);
        }
    };

    struct LeafRepartition::Round::State
    {
        const MPIInfo control;
        Setup::MeshGroup<Member> batch;
        std::optional<Setup::PayloadRound<uint32_t>> keys;

        State(const MPIInfo &mpi, const std::shared_ptr<Runtime::CommunicationContext> &context,
              const std::vector<std::optional<Input>> &inputs)
            : control(mpi), batch(control, context, inputs) {}

        ~State()
        {
            if (!keys || keys->pending.empty())
                return;
            // All sends have matching receives after Submit. A checked
            // rejection in a sibling batch must drain without unpacking or
            // entering another agreement. Fatal solver failures abort first.
            if (std::uncaught_exceptions())
                MPI::AbortIfSolverFailure("mesh transition failed with outstanding leaf keys");
            for (auto &operation : keys->pending)
                operation.Wait();
        }
    };

    LeafRepartition::Round::Round(const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
                                  const std::vector<std::optional<Input>> &inputs)
        : _state(std::make_unique<State>(control, context, inputs)) {}

    LeafRepartition::Round::~Round() = default;

    void LeafRepartition::Round::Submit()
    {
        DNDS_check_throw_info(_state && !_state->keys, "leaf transfer already submitted");
        auto &batch = _state->batch;
        const auto &control = batch.control;
        const size_t stride = size_t(control.size) + 1;
        std::vector<index> offsets;
        MPI::LocalStage(control, [&]
                        {
            offsets.assign(CheckedSize::Multiply(batch.slots.size(), stride), -1);
            for (Member &member : batch.members)
                member.Contribute(offsets, stride); });
        if (!offsets.empty())
            MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<index>{offsets.data(), offsets.size()}, control.comm);
        MPI::LocalStage(control, [&]
                        {
            for (Member &member : batch.members)
                member.Pack(offsets, stride); });
        _state->keys.emplace(Setup::PayloadRound<uint32_t>::Submit(batch));
    }

    std::vector<std::optional<LeafRepartition::Output>> LeafRepartition::Round::Wait()
    {
        DNDS_check_throw_info(_state && _state->keys, "no submitted leaf transfer");
        auto state = std::move(_state);
        auto &batch = state->batch;
        const auto &control = batch.control;
        state->keys->Wait();
        state->keys.reset();
        std::vector<Route::KnownGroup> groups;
        std::vector<std::optional<Output>> results;
        MPI::LocalStage(control, [&]
                        {
            groups.resize(batch.slots.size());
            results.resize(batch.slots.size());
            for (Member &member : batch.members)
            {
                auto &group = groups[member.slot];
                group.context = std::visit([](const auto &r) { return r.tree.Context(); }, member.input);
                member.MakeRoute(group.rows.emplace_back());
            } });
        auto plans = Route::KnownGroups(control, std::move(groups));
        MPI::LocalStage(control, [&]
                        {
            for (Member &member : batch.members)
            {
                member.Publish(plans);
                results[member.slot] = std::move(member.result);
            } });
        return results;
    }

    std::vector<std::optional<LeafRepartition::Output>> LeafRepartition::PrepareBatch(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<std::optional<Input>> &inputs)
    {
        Round round(control, context, inputs);
        round.Submit();
        return round.Wait();
    }
}
