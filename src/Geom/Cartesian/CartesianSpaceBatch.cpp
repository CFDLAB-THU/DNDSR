#include "Geom/Cartesian/CartesianSpaceBatch.hpp"
#include "Geom/Setup/GhostRows.hpp"
#include "Geom/Setup/PartitionOrder.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "DNDS/MPI/ControlRanks.hpp"
#include <iomanip>
#include <sstream>

namespace DNDS::Geom::Cartesian
{
    // Global ordinal is invariant under a pure SFC recut. Keep the key
    // with it so a remote neighbor needs no subsequent geometry lookup.
    struct RecutContact
    {
        index ordinal = UnInitIndex;
        std::array<uint32_t, 3> anchor{};
        uint8_t level = 0;
        uint8_t side = 0;
        uint16_t reserved = 0;

        template <int dim>
        DyadicTree::DyadicNodeKey<dim> Key() const
        {
            DyadicTree::DyadicNodeKey<dim> result;
            result.level = level;
            std::copy_n(anchor.begin(), dim, result.anchor.begin());
            return result;
        }
    };
}

namespace DNDS::Runtime
{
    template <>
    struct ElementSchemaProvider<Geom::Cartesian::RecutContact>
    {
        static ElementSchema Get()
        {
            using T = Geom::Cartesian::RecutContact;
            return ElementSchema::Record("Geom.Cartesian.RecutContact.v1", sizeof(T),
                                         {{"ordinal", offsetof(T, ordinal), ElementScalar::I64},
                                          {"anchor", offsetof(T, anchor), ElementScalar::U32, 3},
                                          {"level", offsetof(T, level), ElementScalar::U8},
                                          {"side", offsetof(T, side), ElementScalar::U8}},
                                         "DNDS::Geom::Cartesian::RecutContact", alignof(T));
        }
    };
}

namespace DNDS::Geom::Cartesian
{
    template <int dim>
    CartesianCellSpace<dim> CartesianSpaceBatch::OwnerPrefix(
        const CartesianCellSpace<dim> &source, const std::shared_ptr<Runtime::CommunicationContext> &destination)
    {
        using Tree = DyadicTree::DistributedDyadicTree<dim>;
        using Mesh = CartesianTreeMesh<dim>;
        using Space = CartesianCellSpace<dim>;
        DNDS_check_throw_info(destination && source._state && !source.Mesh()._state->projectedCells,
                              "Cartesian prefix requires a full leaf publication and a destination context");
        const auto &mesh = source.Mesh();
        const auto &tree = mesh.Topology();
        const auto &cells = source.Cells();
        source.ValidateFor(mesh);
        DNDS_check_throw_info(cells._publishedMaps && cells.Kind() == EntityKind::Cell &&
                                  cells.Communication() == tree.Context() && cells._mpi.rank == tree.Rank() &&
                                  cells._mpi.size == tree.Size() && cells.NumOwned() == tree.OwnedCount(),
                              "Cartesian prefix numbering differs from the leaf publication");
        if (tree.Context() == destination)
            return source;

        const MPIInfo mpi(destination->Communicator());
        const auto ranks = MPI::ControlRanks(mpi.comm, mpi.size, tree.Context()->Communicator());
        for (int peer = 0; peer < mpi.size; ++peer)
            DNDS_check_throw_info(ranks[peer] == peer, "Cartesian owner group must be an ordered prefix of the coupling group");
        const auto &lengths = cells._global->RLengths();
        const auto &halo = *cells._ghostMap;
        for (int peer = 0; peer < tree.Size(); ++peer)
        {
            DNDS_check_throw_info(lengths.at(peer) == tree.RankLeafCount(peer), "Cartesian numbering and tree ownership differ");
            if (peer >= mpi.size)
                DNDS_check_throw_info(!lengths[peer] && !halo.ghostSizes.at(peer) && !halo.pushIndexSizes.at(peer),
                                      "Cartesian prefix cannot discard leaf owners or halo peers");
        }

        // Prefix ownership preserves all local and global row numbers. Only
        // peer directories shrink. Keep pull and push maps in the exact order
        // already admitted by the source, including any empty prefix ranks.
        auto global = std::make_shared<GlobalOffsetsMapping>(*cells._global);
        global->RLengths().resize(mpi.size);
        global->ROffsets().resize(size_t(mpi.size) + 1);
        auto ghosts = std::make_shared<OffsetAscendIndexMapping>(halo);
        ghosts->ghostSizes.resize(mpi.size);
        ghosts->ghostStart.resize(size_t(mpi.size) + 1);
        ghosts->pushIndexSizes.resize(mpi.size);
        ghosts->pushIndexStarts.resize(size_t(mpi.size) + 1);
        Runtime::VersionTracker versions;
        EntitySpace projected(EntityKind::Cell, mpi, cells.NumOwned(), cells.NumGhost(), std::make_shared<const uint8_t>(0),
                              versions.Stamp(), std::move(global), std::move(ghosts), versions);
        projected._publishedMaps = true;
        projected._communication = destination;

        // Re-pin the existing Runtime key table. The local SFC search index
        // survives verbatim. No balance checks, searches or face discovery.
        auto local = std::make_shared<typename Tree::State>(destination, tree.Codec(), tree.Generation(), tree.OwnedKeys());
        local->starts = tree._state->starts;
        local->rankExtents.assign(tree._state->rankExtents.begin(), tree._state->rankExtents.begin() + mpi.size);
        Tree::PrepareDirectory(*local);
        auto state = std::make_shared<typename Mesh::State>(*mesh._state);
        state->tree = Tree(std::move(local));
        // The Runtime arrays are immutable. Publish a distinct identity so
        // routes or readers for the coupling group cannot bind by accident.
        state->identity = std::make_shared<const uint8_t>(0);
        return Space(std::make_shared<typename Space::State>(Mesh(std::move(state)), std::move(projected)));
    }

    template CartesianCellSpace<2> CartesianSpaceBatch::OwnerPrefix(
        const CartesianCellSpace<2> &, const std::shared_ptr<Runtime::CommunicationContext> &);
    template CartesianCellSpace<3> CartesianSpaceBatch::OwnerPrefix(
        const CartesianCellSpace<3> &, const std::shared_ptr<Runtime::CommunicationContext> &);

    struct CartesianSpaceBatch::Common : Setup::MeshMember
    {
        std::vector<Setup::MeshRecord> outgoing, received;
        std::vector<Setup::GhostRows> routes{1};
        std::vector<index> ghosts;
        std::optional<EntitySpace> owned;
        std::variant<std::monostate, CartesianTreeMesh<2>, CartesianTreeMesh<3>> mesh;

        explicit Common(MPIInfo group) : MeshMember(group) {}

        template <int dim>
        void AssembleMesh(const DyadicTree::DistributedDyadicTree<dim> &tree, CartesianRoot<dim> root,
                          std::array<int32_t, 2 * dim> zones, PeriodicAxes<dim> periodic,
                          const DyadicTree::LeafFaceContacts<dim> &contacts)
        {
            auto global = std::make_shared<GlobalOffsetsMapping>();
            auto &offsets = global->ROffsets();
            offsets.push_back(0);
            for (int peer = 0; peer < mpi.size; ++peer)
            {
                const auto length = tree.RankLeafCount(peer);
                global->RLengths().push_back(length);
                offsets.push_back(CheckedSize::Add(offsets.back(), length));
            }
            const auto count = tree.OwnedCount();
            auto empty = std::make_shared<OffsetAscendIndexMapping>(offsets[mpi.rank], count, OffsetAscendIndexMapping::OwnedOnly{mpi.size});
            Runtime::VersionTracker versions;
            EntitySpace cells(EntityKind::Cell, mpi, count, 0, std::make_shared<const uint8_t>(0), versions.Stamp(), global, empty, versions);
            cells._publishedMaps = true;
            cells._communication = tree.Context();
            owned.emplace(std::move(cells));
            using Mesh = CartesianTreeMesh<dim>;
            mesh = Mesh(Mesh::AssembleLocal(tree, root, zones, periodic, contacts));
            const auto geometry = std::get<Mesh>(mesh).AcquireRead();
            const auto view = geometry.HostView();
            ghosts.reserve(size_t(view.localCells - count));
            for (index i = 0; i < view.localCells; ++i)
            {
                const auto owner = view.cellOwners(i, 0), local = view.cellOwners(i, 1);
                DNDS_check_throw_info(owner >= 0 && owner < mpi.size && local >= 0 &&
                                          local < global->RLengths().at(size_t(owner)),
                                      "invalid Cartesian cell owner row");
                if (i < count)
                    DNDS_check_throw_info(owner == mpi.rank && local == i, "Cartesian owned order differs from tree");
                else
                {
                    const auto id = offsets.at(size_t(owner)) + local;
                    DNDS_check_throw_info(owner != mpi.rank && (ghosts.empty() || ghosts.back() < id),
                                          "Cartesian ghost order is not canonical");
                    ghosts.push_back(id);
                }
            }
            routes.front().Request(*owned, ghosts, mpi.size, 0, outgoing);
        }

        void PublishSpace(std::vector<Result> &results)
        {
            Setup::GhostRows::Resolve(routes, received);
            auto mapping = routes.front().Publish(owned->_global->ROffsets()[mpi.rank], owned->NumOwned(), std::move(ghosts));
            auto cells = owned->WithGhostMap(std::move(mapping));
            const auto publish = [&](auto &tree)
            {
                constexpr int dim = std::is_same_v<std::decay_t<decltype(tree)>, CartesianTreeMesh<2>> ? 2 : 3;
                using Space = CartesianCellSpace<dim>;
                auto state = std::make_shared<typename Space::State>(std::move(tree), std::move(cells));
                results[slot].emplace(Space(std::move(state)));
            };
            if (std::holds_alternative<CartesianTreeMesh<2>>(mesh))
                publish(std::get<CartesianTreeMesh<2>>(mesh));
            else
                publish(std::get<CartesianTreeMesh<3>>(mesh));
        }
    };

    struct CartesianSpaceBatch::Member : Common
    {
        using Contact = RecutContact;
        using Request = Slot::value_type;
        const Request &input;
        Setup::PartitionOrder order;
        std::tuple<std::vector<Setup::PartitionColumn<Contact>>> payloads;
        Runtime::Array<Contact> incoming;

        explicit Member(const Request &request)
            : Common(MPIInfo(std::visit([](const auto &r)
                                        { return r.tree.Context()->Communicator(); }, request))),
              input(request) {}
        std::string Describe() const { return std::to_string(input.index()); }

        template <int dim>
        void Encode(const Input<dim> &r)
        {
            const auto &source = r.source.Mesh();
            const auto &prior = source.Topology();
            DNDS_check_throw_info(!source._state->projectedCells && prior.Context() == r.tree.Context() &&
                                      prior.Topology().Height() == r.tree.Topology().Height() &&
                                      prior.Codec().Ordering() == r.tree.Codec().Ordering() &&
                                      r.leaves.SourceRows() == prior.OwnedCount() &&
                                      r.leaves.DestinationRows() == r.tree.OwnedCount(),
                                  "Cartesian contact migration requires a pure leaf recut");
            order.Assign(r.leaves, true);
            const auto read = source.AcquireRead();
            const auto view = read.HostView();
            const auto numbering = r.source.Cells().ReadNumbering();
            const auto rows = Runtime::BuildArrayRows<Contact>(size_t(prior.OwnedCount()), [&](index cell)
                                                               { return view.CellFaces(cell).size() + 1; }, [&](index cell, auto row)
                                                               {
                    const auto store = [&](Contact &record, index leaf, uint8_t side)
                    {
                        record = {};
                        record.side = side;
                        if (leaf == UnInitIndex) return;
                        const auto key = view.CellKey(leaf);
                        record.ordinal = numbering.LocalToGlobal(leaf);
                        record.level = key.level;
                        std::copy(key.anchor.begin(), key.anchor.end(), record.anchor.begin());
                    };
                    store(row[0], cell, 0);
                    const auto faces = view.CellFaces(cell);
                    for (index i = 0; i < index(faces.size()); ++i)
                    {
                        const auto face = faces[i];
                        // Keep the incidence slot even on a self-periodic face.
                        store(row[i+1], view.OtherCell(cell, face, i), view.FaceInCell(cell, face, i).boxSide);
                    } });
            std::get<0>(payloads).push_back(order.Column(rows, incoming));
        }

        DNDS_LOCAL_OPERATOR void Pack()
        {
            std::visit([&](const auto &r)
                       { Encode(r); }, input);
        }

        template <int dim>
        void Assemble(const Input<dim> &r)
        {
            const auto &tree = r.tree;
            const auto &previous = r.source.Mesh();
            const auto count = tree.OwnedCount();
            auto global = std::make_shared<GlobalOffsetsMapping>();
            auto &offsets = global->ROffsets();
            offsets.push_back(0);
            for (int peer = 0; peer < mpi.size; ++peer)
            {
                const auto length = tree.RankLeafCount(peer);
                global->RLengths().push_back(length);
                offsets.push_back(CheckedSize::Add(offsets.back(), length));
            }
            DNDS_check_throw_info(offsets.back() == r.source.Cells().NumGlobal() && index(incoming.RowCount()) == count,
                                  "Cartesian recut changed the number of leaves");
            const index first = offsets[mpi.rank];
            DyadicTree::LeafFaceContacts<dim> contacts;
            contacts._sides.resize(CheckedSize::Multiply(size_t(count), size_t(2 * dim)));
            const auto read = incoming.Read();
            const auto rows = read.View();
            for (index cell = 0; cell < count; ++cell)
            {
                const auto row = rows[cell];
                DNDS_check_throw_info(row.size() && row[0].ordinal == first + cell && row[0].template Key<dim>() == tree.OwnedNode(cell),
                                      "Cartesian recut changed leaf identity or order");
                for (index i = 1; i < index(row.size()); ++i)
                {
                    const auto &record = row[i];
                    if (record.ordinal == UnInitIndex)
                        continue;
                    DNDS_check_throw_info(record.side < 2 * dim, "invalid Cartesian contact side");
                    auto &side = contacts._sides[size_t(cell) * (2 * dim) + record.side];
                    DNDS_check_throw_info(side.count < side.neighbors.size(), "too many neighbors on Cartesian face");
                    int peer = mpi.rank;
                    index local = record.ordinal - first;
                    if (local < 0 || local >= count)
                        DNDS_check_throw_info(global->search(record.ordinal, peer, local), "Cartesian neighbor ordinal outside tree");
                    side.neighbors[side.count++] = {record.template Key<dim>(), peer, local};
                }
            }
            AssembleMesh(tree, previous.Root(), previous.BoundaryZones(), previous.Periodic(), contacts);
        }

        DNDS_LOCAL_OPERATOR void RequestGhosts()
        {
            std::get<0>(payloads).clear();
            std::visit([&](const auto &r)
                       { Assemble(r); }, input);
            incoming = {};
        }

        DNDS_LOCAL_OPERATOR void Publish(std::vector<Result> &results) { PublishSpace(results); }
    };

    struct CartesianSpaceBatch::FreshMember : Common
    {
        using Request = FreshSlot::value_type;
        OptionalRef<const Request> input;
        explicit FreshMember(const Request &request)
            : Common(MPIInfo(std::visit([](const auto &r)
                                        { return r.tree.Context()->Communicator(); }, request))),
              input(std::cref(request)) {}

        std::string Describe() const
        {
            std::ostringstream description;
            description << input->index() << '/' << std::hexfloat;
            std::visit([&](const auto &r)
                       {
                r.root.Validate();
                auto add = [&](double value) { description << (value == 0. ? 0. : value) << ','; };
                for (auto value : r.root.origin) add(value);
                for (auto row : r.root.axes) for (auto value : row) add(value);
                add(r.root.side);
                description << '/' << r.periodic.Mask() << '/';
                for (auto zone : r.zones)
                {
                    DNDS_check_throw_info(zone >= 0, "Cartesian root boundary zones must be nonnegative");
                    description << zone << ',';
                } }, *input);
            return description.str();
        }
        DNDS_LOCAL_OPERATOR void RequestGhosts()
        {
            std::visit([&](const auto &r)
                       {
                DNDS_check_throw_info(r.contacts.Matches(r.tree, r.periodic.Mask()) &&
                                          r.contacts.SideCount() == CheckedSize::Multiply(size_t(r.tree.OwnedCount()), r.zones.size()),
                                      "Cartesian fresh contacts do not match tree publication or periodicity");
                auto root = r.root;
                for (auto &value : root.origin) if (value == 0.) value = 0.;
                for (auto &row : root.axes) for (auto &value : row) if (value == 0.) value = 0.;
                AssembleMesh(r.tree, root, r.zones, r.periodic, r.contacts); }, *input);
            input.reset();
        }
        DNDS_LOCAL_OPERATOR void Publish(std::vector<Result> &results) { PublishSpace(results); }
    };

    struct CartesianSpaceBatch::FreshRound::State
    {
        const MPIInfo control;
        Setup::MeshGroup<FreshMember> batch;
        std::optional<Setup::MeshRecords<FreshMember>> requests;

        State(const std::shared_ptr<Runtime::CommunicationContext> &context, const std::vector<FreshSlot> &inputs)
            : control(context->Communicator()), batch(control, context, inputs) {}

        ~State()
        {
            if (!requests)
                return;
            if (std::uncaught_exceptions())
                MPI::AbortIfSolverFailure("mesh construction failed with outstanding Cartesian ghost requests");
            requests->Drain();
        }
    };

    CartesianSpaceBatch::FreshRound::FreshRound() = default;
    CartesianSpaceBatch::FreshRound::~FreshRound() = default;

    void CartesianSpaceBatch::FreshRound::Submit(const std::shared_ptr<Runtime::CommunicationContext> &context,
                                                 const std::vector<FreshSlot> &inputs)
    {
        DNDS_check_throw_info(context && !_state, "invalid Cartesian ghost submission");
        _state = std::make_unique<State>(context, inputs);
        auto &batch = _state->batch;
        MPI::LocalStage(batch.control, [&]
                        {
            for (FreshMember &member : batch.members)
                member.RequestGhosts(); });
        _state->requests.emplace(Setup::MeshRecords<FreshMember>::Submit(batch));
    }

    std::vector<CartesianSpaceBatch::Result> CartesianSpaceBatch::FreshRound::Wait()
    {
        DNDS_check_throw_info(_state && _state->requests, "no Cartesian ghost request to finish");
        auto state = std::move(_state);
        state->requests->Wait();
        state->requests.reset();
        auto &batch = state->batch;
        std::vector<Result> results;
        MPI::LocalStage(batch.control, [&]
                        {
            results.resize(batch.slots.size());
            for (FreshMember &member : batch.members) member.Publish(results); });
        return results;
    }

    std::vector<CartesianSpaceBatch::Result> CartesianSpaceBatch::BuildFresh(
        const std::shared_ptr<Runtime::CommunicationContext> &context, const std::vector<FreshSlot> &inputs)
    {
        FreshRound round;
        round.Submit(context, inputs);
        return round.Wait();
    }

    std::vector<CartesianSpaceBatch::Result> CartesianSpaceBatch::Build(
        const MPIInfo &control, const std::vector<Slot> &inputs, std::shared_ptr<Runtime::CommunicationContext> context)
    {
        Setup::MeshGroup<Member> batch(control, std::move(context), inputs);
        if (inputs.empty())
            return {};
        using Contacts = Setup::MeshPhase<&Member::Pack, Setup::PayloadRound<RecutContact>>;
        using Ghosts = Setup::MeshPhase<&Member::RequestGhosts, Setup::MeshRecords<Member>>;
        Setup::RunMeshPhases<Contacts, Ghosts>(batch);
        std::vector<Result> results;
        MPI::LocalStage(control, [&]
                        {
            results.resize(inputs.size());
            for (Member &member : batch.members)
                member.Publish(results); });
        return results;
    }
}
