#include "Geom/Transition/MixedMeshTransition.hpp"
#include "Geom/Cartesian/CartesianSolidSnapshot.hpp"
#include "Geom/Cartesian/CartesianTreeArchiveData.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "Geom/Setup/PartitionOrder.hpp"
#include "Geom/Cartesian/CartesianSpaceBatch.hpp"
#include "Geom/DyadicTree/LeafRepartition.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include <numeric>

namespace DNDS::Geom::Cartesian
{
    namespace
    {
        using Recut = CartesianRecut;
        using Route = Runtime::RowTransferPlan;

        auto TreeContext(const Recut::Input &input)
        {
            return std::visit([](const auto &request)
                              { return request.space.Mesh().Topology().Context(); }, input);
        }

        struct Member : Setup::MeshMember
        {
            const Recut::Input &input;
            Recut::State geometry;
            std::optional<DyadicTree::WeightedPrefix> prefix;
            std::vector<uint64_t> cuts;
            std::optional<Route> leaves;
            Setup::PartitionOrder order;
            std::tuple<std::vector<Setup::PartitionColumn<uint8_t>>> payloads;
            Runtime::Array<uint8_t> received;
            std::vector<uint8_t> support;

            explicit Member(const Recut::Input &source)
                : MeshMember(MPIInfo(TreeContext(source)->Communicator())), input(source),
                  geometry(std::visit([&](const auto &request) -> Recut::State
                                      {
                constexpr int dim = std::decay_t<decltype(request)>::dimension;
                const auto &mesh = request.space.Mesh();
                request.space.ValidateFor(mesh);
                request.solid.ValidateFor(request.space);
                DNDS_check_throw_info(mesh.GetDevice() == Runtime::Device::Host() && request.solid.GetDevice() == Runtime::Device::Host(),
                                      "Cartesian recut requires host geometry");
                DNDS_check_throw_info(!request.numbering || request.numbering->Leaves().SameOrder(request.space.Cells()),
                                      "Cartesian migration numbering differs");
                return Recut::Geometry<dim>{request.space, request.space, request.solid, request.solid,
                                            request.numbering, request.numbering}; }, source))
            {
                std::visit([&](const auto &request)
                           {
                    constexpr int dim = std::decay_t<decltype(request)>::dimension;
                    if (std::holds_alternative<Recut::Routed<dim>>(request.selection))
                        return;
                    const auto &tree = request.space.Mesh().Topology();
                    DNDS_check_throw_info(tree.Generation() < UINT64_MAX, "invalid tree partition generation");
                    if (std::holds_alternative<Recut::Weighted>(request.selection))
                    {
                        const auto &choice = std::get<Recut::Weighted>(request.selection);
                        prefix.emplace(tree.OwnedCount(), choice.weights, choice.rule);
                    }
                    else
                    {
                        cuts = std::get<Recut::Cuts>(request.selection).values;
                        DNDS_check_throw_info(cuts.size() == size_t(mpi.size) + 1, "invalid tree partition extent");
                        (void)DyadicTree::SfcPartition(cuts, tree.Topology().RootEnd());
                    } }, input);
            }

            /// Admit the exact source and requests before deciding collectively
            /// which providers can be skipped. Only owned weights may differ.
            std::string Describe() const
            {
                return std::visit([&](const auto &request)
                                  {
                    constexpr int dim = std::decay_t<decltype(request)>::dimension;
                    const auto &mesh = request.space.Mesh();
                    const auto &tree = mesh.Topology();
                    auto text = TreeArchiveDetail::Metadata<dim>(tree.Topology().Height(), tree.Codec().Ordering(),
                        DyadicTree::BalanceMode::Face, tree.Generation(), mesh.Root(), mesh.BoundaryZones(), mesh.Periodic().Mask(), mpi.size);
                    text += "/" + std::to_string(request.solid.Generation()) + "/" + std::to_string(bool(request.numbering)) +
                            "/" + std::to_string(request.selection.index());
                    if (prefix)
                        text += "/" + std::to_string(int(std::get<Recut::Weighted>(request.selection).rule));
                    for (auto edge : tree.Directory().Cuts())
                        text += "," + std::to_string(edge);
                    for (auto edge : cuts)
                        text += "," + std::to_string(edge);
                    return text; }, input);
            }

            /// A supplied leaf route always needs replay, even for self rows.
            bool ChangedCuts() const
            {
                return !cuts.empty() && std::visit([&](const auto &request)
                                                   { return cuts != request.space.Mesh().Topology().Directory().Cuts(); }, input);
            }

            DNDS_LOCAL_OPERATOR void PackSupport()
            {
                if (!leaves)
                    return;
                order.Assign(*leaves, true);
                Runtime::Array<uint8_t> flags(Runtime::RowLayout::Dense(leaves->SourceRows(), 1));
                std::visit([&](const auto &state)
                           {
                    auto write = flags.Write();
                    const auto view = write.View();
                    for (index row = 0; row < leaves->SourceRows(); ++row)
                        view(row, 0) = state.sourceNumbering->LeafToCell(row) != UnInitIndex; }, geometry);
                std::get<0>(payloads).push_back(order.Column(flags, received));
            }

            DNDS_LOCAL_OPERATOR void UnpackSupport()
            {
                if (!leaves)
                    return;
                support.resize(size_t(leaves->DestinationRows()));
                const auto read = received.Read();
                const auto view = read.View();
                for (index row = 0; row < leaves->DestinationRows(); ++row)
                    support[size_t(row)] = view(row, 0);
            }

            DNDS_LOCAL_OPERATOR void CompactRows(Route::KnownRows &rows) const
            {
                rows.send.resize(size_t(mpi.size));
                rows.receive.resize(size_t(mpi.size));
                std::visit([&](const auto &state)
                           {
                    const auto &from = *state.sourceNumbering;
                    const auto &to = *state.destinationNumbering;
                    rows.sourceRows = from.Cells().NumOwned();
                    rows.destinationRows = to.Cells().NumOwned();
                    if (!leaves)
                    {
                        auto &self = rows.send[size_t(mpi.rank)];
                        self.resize(size_t(rows.sourceRows));
                        std::iota(self.begin(), self.end(), index(0));
                        rows.receive[size_t(mpi.rank)] = self;
                        return;
                    }
                    for (size_t peer = 0; peer < rows.send.size(); ++peer)
                    {
                        for (auto leaf : leaves->SendRows()[peer])
                            if (auto cell = from.LeafToCell(leaf); cell != UnInitIndex)
                                rows.send[peer].push_back(cell);
                        for (auto leaf : leaves->ReceiveRows()[peer])
                            if (auto cell = to.LeafToCell(leaf); cell != UnInitIndex)
                                rows.receive[peer].push_back(cell);
                    } }, geometry);
            }
        };
        using Batch = Setup::MeshGroup<Member>;

        /// One gather of rank totals. Evaluate in the original member rank
        /// order, including zero-row members, then combine actual leaf edges.
        void WeightedCuts(Batch &batch)
        {
            const auto &control = batch.control;
            const size_t count = batch.slots.size(), stride = size_t(control.size) + 1;
            std::vector<double> local, all;
            std::vector<uint64_t> candidates;
            MPI::LocalStage(control, [&]
                            {
                local.resize(count);
                all.resize(CheckedSize::Multiply(count, size_t(control.size)));
                candidates.assign(CheckedSize::Multiply(count, stride), UINT64_MAX);
                for (Member &m : batch.members)
                    if (m.prefix)
                        local[m.slot] = m.prefix->Total(); });
            DNDS_check_throw_info(MPI::Allgather(local.data(), int(count), MPI_DOUBLE, all.data(), int(count), MPI_DOUBLE,
                                                 control.comm) == MPI_SUCCESS,
                                  "tree rank weights exchange failed");
            MPI::LocalStage(control, [&]
                            {
                for (Member &m : batch.members)
                    if (m.prefix)
                    {
                        std::vector<double> totals;
                        for (auto rank : m.controlRanks)
                            totals.push_back(all[size_t(rank) * count + m.slot]);
                        m.cuts = std::visit([&](const auto &request)
                            { return request.space.Mesh().Topology().LocalCutCandidates(*m.prefix, totals); }, m.input);
                        std::copy(m.cuts.begin(), m.cuts.end(), candidates.begin() + stride * m.slot);
                    } });
            MPI::AllreduceInPlace<MPI::Reduction::Min>(MPI::ContiguousView<uint64_t>{candidates.data(), candidates.size()}, control.comm);
            MPI::LocalStage(control, [&]
                            {
                for (Member &m : batch.members)
                    if (m.prefix)
                        std::copy_n(candidates.begin() + stride * m.slot, m.cuts.size(), m.cuts.begin()); });
        }

        /// Reuse the member's oriented face incidence through a pure SFC
        /// permutation. A supplied route already has its destination space.
        using Leaves = DyadicTree::LeafRepartition;

        void SubmitLeaves(Batch &batch, std::optional<Leaves::Round> &pending)
        {
            std::vector<std::optional<Leaves::Input>> requests;
            MPI::LocalStage(batch.control, [&]
                            {
                requests.resize(batch.slots.size());
                for (Member &m : batch.members)
                    if (m.ChangedCuts())
                        std::visit([&](const auto &request)
                        {
                            constexpr int dim = std::decay_t<decltype(request)>::dimension;
                            requests[m.slot].emplace(Leaves::Request<dim>{request.space.Mesh().Topology(), m.cuts});
                        }, m.input); });
            pending.emplace(batch.control, batch.Context(), requests);
            pending->Submit();
        }

        void AssembleSpaces(Batch &batch, Leaves::Round &pending)
        {
            using Space = CartesianSpaceBatch;
            auto trees = pending.Wait();
            std::vector<Space::Slot> slots;
            MPI::LocalStage(batch.control, [&]
                            {
                slots.resize(batch.slots.size());
                for (Member &m : batch.members)
                    if (trees[m.slot])
                        std::visit([&](const auto &request)
                        {
                            constexpr int dim = std::decay_t<decltype(request)>::dimension;
                            auto &tree = std::get<Leaves::Result<dim>>(*trees[m.slot]);
                            m.leaves.emplace(std::move(tree.leaves));
                            slots[m.slot].emplace(Space::Input<dim>{request.space, *m.leaves, tree.tree});
                        }, m.input); });
            auto spaces = Space::Build(batch.control, slots, batch.Context());
            MPI::LocalStage(batch.control, [&]
                            {
                for (Member &m : batch.members)
                    if (trees[m.slot])
                        std::visit([&](auto &state)
                        {
                            constexpr int dim = std::decay_t<decltype(state)>::dimension;
                            state.destinationSpace = std::get<CartesianCellSpace<dim>>(std::move(spaces[m.slot].value()));
                        }, m.geometry); });
        }

        void Replay(Batch &batch)
        {
            using Solid = CartesianSolidSnapshotBatch;
            std::vector<Solid::Slot> slots;
            MPI::LocalStage(batch.control, [&]
                            {
                slots.resize(batch.slots.size());
                for (Member &m : batch.members)
                    std::visit([&](const auto &request)
                    {
                        constexpr int dim = std::decay_t<decltype(request)>::dimension;
                        auto &state = std::get<Recut::Geometry<dim>>(m.geometry);
                        if (std::holds_alternative<Recut::Routed<dim>>(request.selection))
                        {
                            const auto &routed = std::get<Recut::Routed<dim>>(request.selection);
                            m.leaves = routed.leaves;
                            state.destinationSpace = routed.destination;
                        }
                        if (m.leaves)
                            slots[m.slot].emplace(Solid::Input<dim>{request.space, request.solid, *m.leaves, state.destinationSpace});
                    }, m.input); });
            auto routed = Solid::Routed(batch.control, slots, batch.Context());
            auto masks = Solid::Replay(batch.Context(), slots, routed);
            MPI::LocalStage(batch.control, [&]
                            {
                for (Member &m : batch.members)
                    if (m.leaves)
                        std::visit([&](auto &state)
                        {
                            constexpr int dim = std::decay_t<decltype(state)>::dimension;
                            state.destinationSolid = std::get<CartesianSolidMask<dim>>(std::move(masks[m.slot].value()));
                        }, m.geometry); });
        }

        void Number(Batch &batch, bool destination)
        {
            using Numbering = CartesianCellNumbering;
            std::vector<std::optional<Numbering::Input>> requests;
            MPI::LocalStage(batch.control, [&]
                            {
                requests.resize(batch.slots.size());
                for (Member &m : batch.members)
                    std::visit([&](const auto &state)
                    {
                        if (destination && m.leaves)
                            requests[m.slot].emplace(state.destinationSpace.Cells(), m.support);
                        if (!destination && !state.sourceNumbering)
                            requests[m.slot].emplace(state.sourceSolid.Faces());
                    }, m.geometry); });
            auto results = Numbering::BuildBatch(batch.control, requests, batch.Context());
            MPI::LocalStage(batch.control, [&]
                            {
                for (Member &m : batch.members)
                    if (results[m.slot])
                        std::visit([&](auto &state)
                        {
                            state.destinationNumbering = std::make_shared<const Numbering>(std::move(*results[m.slot]));
                            if (!destination)
                                state.sourceNumbering = state.destinationNumbering;
                        }, m.geometry); });
        }
    }

    static MixedMeshTransition PrepareRecuts(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<std::optional<Recut::Input>> &inputs,
        OptionalRef<const std::vector<std::optional<PreparedMeshTransition::Request>>> meshes,
        const std::vector<std::shared_ptr<Runtime::CommunicationContext>> &meshDomains)
    {
        using Result = Recut::Result;
        std::optional<PreparedMeshTransition::Batch> native;
        Batch batch(control, context, inputs);
        std::array<int, 2> needed{};
        for (Member &member : batch.members)
        {
            needed[0] |= bool(member.prefix);
            needed[1] |= std::visit([](const auto &request)
                                    { return !request.numbering; }, member.input);
        }
        MPI::AllreduceInPlace<MPI::Reduction::Max>(needed, control.comm);
        if (needed[0])
            WeightedCuts(batch);

        std::array<int, 2> changes{};
        for (Member &member : batch.members)
        {
            changes[0] |= member.ChangedCuts();
            changes[1] |= member.cuts.empty(); // prebuilt route
        }
        MPI::AllreduceInPlace<MPI::Reduction::Max>(changes, control.comm);
        std::optional<Leaves::Round> leaves;
        if (changes[0])
            SubmitLeaves(batch, leaves);
        // Both builders borrow the common matching namespace. The posted
        // key transfer keeps its own tag and leases until AssembleSpaces.
        // Even a control-only rank participates in the same agreements.
        if (meshes)
            native.emplace(PreparedMeshTransition::PrepareBatch(context, *meshes));
        if (needed[1])
            Number(batch, false);
        if (leaves)
            AssembleSpaces(batch, *leaves);
        if (changes[0] || changes[1])
        {
            Replay(batch);
            using Support = Setup::MeshPhase<&Member::PackSupport, Setup::PayloadRound<uint8_t>, &Member::UnpackSupport>;
            Setup::RunMeshPhases<Support>(batch);
            Number(batch, true);
        }

        std::vector<Route::KnownGroup> groups;
        std::vector<std::optional<Result>> results;
        MPI::LocalStage(control, [&]
                        {
            groups.resize(inputs.size());
            results.resize(inputs.size());
            for (Member &member : batch.members)
            {
                auto &group = groups[member.slot];
                group.context = member.leaves ? member.leaves->Context() : TreeContext(member.input);
                member.CompactRows(group.rows.emplace_back());
            } });
        auto routes = native ? native->PrepareParentRows(control, meshDomains, std::move(groups))
                             : Route::KnownGroups(control, std::move(groups));
        MPI::LocalStage(control, [&]
                        {
            for (Member &member : batch.members)
                results[member.slot].emplace(Result{std::move(member.geometry), std::move(routes[member.slot].front())}); });
        return {std::move(native), std::move(results)};
    }

    std::vector<std::optional<CartesianRecut::Result>> CartesianRecut::PrepareBatch(
        const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<std::optional<Input>> &inputs)
    {
        return PrepareRecuts(control, context, inputs, {}, {}).trees;
    }

    CartesianRecut::Result CartesianRecut::Prepare(const Input &input)
    {
        const auto context = TreeContext(input);
        auto results = PrepareBatch(MPIInfo(context->Communicator()), context, {input});
        return std::move(*results.front());
    }
}

namespace DNDS::Geom
{
    MixedMeshTransition MixedMeshTransition::PrepareBatch(
        const std::shared_ptr<Runtime::CommunicationContext> &control,
        const std::vector<std::optional<PreparedMeshTransition::Request>> &meshes,
        const std::vector<std::shared_ptr<Runtime::CommunicationContext>> &meshDomains,
        const std::vector<std::optional<Cartesian::CartesianRecut::Input>> &inputs)
    {
        DNDS_check_throw_info(control, "missing mesh transition control");
        const MPIInfo mpi(control->Communicator());
        std::array<int, 2> needed{};
        MPI::LocalStage(mpi, [&]
                        {
            DNDS_check_throw_info(inputs.size() == meshes.size() && meshes.size() == meshDomains.size(),
                                  "mixed transition slot count differs");
            for (size_t i = 0; i < inputs.size(); ++i)
            {
                DNDS_check_throw_info(bool(meshes[i]) == bool(meshDomains[i]) && !(meshes[i] && inputs[i]),
                                      "invalid mixed transition membership");
                needed[0] |= bool(meshes[i]);
                needed[1] |= bool(inputs[i]);
            } });
        MPI::AllreduceInPlace<MPI::Reduction::Max>(needed, mpi.comm);
        if (needed[1])
            return Cartesian::PrepareRecuts(mpi, control, inputs, needed[0] ? OptionalRef(meshes) : nullptr, meshDomains);

        auto native = PreparedMeshTransition::PrepareBatch(control, meshes);
        native.PrepareParentRows(mpi, meshDomains);
        return {std::move(native), {}};
    }
}
