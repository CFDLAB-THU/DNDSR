#include "CartesianSolidSnapshot.hpp"
#include "CartesianArchiveBatch.hpp"
#include "Geom/DyadicTree/LeafContacts.hpp"
#include "DNDS/Core/OMP.hpp"
#include "Geom/Setup/EntityHaloBatch.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "Geom/Setup/PartitionOrder.hpp"
#include <set>

namespace DNDS::Geom::Cartesian
{
    template <int dim>
    std::pair<CartesianCellSpace<dim>, CartesianSolidMask<dim>> CartesianSolidSnapshot<dim>::ReadMesh(
        const std::shared_ptr<Runtime::CommunicationContext> &context, const Serializer::SerializerBaseSSP &serializer,
        Serializer::ArrayGlobalOffset partition, DyadicTree::BalanceMode *balance)
    {
        auto input = CartesianArchiveBatch::Read(dim, context, serializer, partition);
        const auto mode = std::get<CartesianArchiveBatch::Image<dim>>(*input).rows.mode;
        std::vector<CartesianArchiveBatch::Slot> slots;
        context->LocalStage([&]
                            { slots.emplace_back(std::move(input)); });
        auto result = CartesianArchiveBatch::Restore(context, std::move(slots));
        if (balance)
            *balance = mode;
        return {std::get<CartesianCellSpace<dim>>(std::move(*result.spaces.front())),
                std::get<CartesianSolidMask<dim>>(std::move(*result.masks.front()))};
    }

    template <int dim>
    void CartesianSolidSnapshot<dim>::Data::ValidateRows() const
    {
        root.Validate();
        DNDS_check_throw_info(context && height <= DyadicTree::DyadicTopology<dim>::MaxHeight && periodicMask < (1u << dim),
                              "invalid solid snapshot geometry metadata");
        for (auto zone : zones)
            DNDS_check_throw_info(zone >= 0, "negative root boundary zone in solid snapshot");
        DNDS_check_throw_info(keys.GetDevice() == Runtime::Device::Host() && records.GetDevice() == Runtime::Device::Host() &&
                                  faceZones.GetDevice() == Runtime::Device::Host() && holes.GetDevice() == Runtime::Device::Host() &&
                                  !keys.Layout().IsVariable() && keys.Layout().Width() == dim + 1 &&
                                  !records.Layout().IsVariable() && records.Layout().Width() == 1 &&
                                  !holes.Layout().IsVariable() && holes.Layout().Width() == 1 &&
                                  records.RowCount() == keys.RowCount() && faceZones.RowCount() == keys.RowCount() && holes.RowCount() == keys.RowCount(),
                              "solid snapshot rows or placement differ");
        const DyadicTree::DyadicTopology<dim> topology(height);
        const auto keyRead = keys.Read();
        const auto recordRead = records.Read();
        const auto zoneRead = faceZones.Read();
        const auto holeRead = holes.Read();
        std::set<DyadicTree::DyadicNodeKey<dim>> unique;
        for (index row = 0; row < keys.RowCount(); ++row)
        {
            DyadicTree::DyadicNodeKey<dim> key;
            for (int axis = 0; axis < dim; ++axis)
                key.anchor[axis] = keyRead.View()(row, axis);
            DNDS_check_throw_info(keyRead.View()(row, dim) <= height, "invalid solid snapshot key level");
            key.level = uint8_t(keyRead.View()(row, dim));
            topology.Validate(key);
            DNDS_check_throw_info(unique.insert(key).second, "duplicate solid snapshot cell key");
            const auto &record = recordRead.BorrowElement(row, 0);
            DNDS_check_throw_info(record.kind == SolidCellKind::Fluid || record.kind == SolidCellKind::ForcingBand || record.kind == SolidCellKind::Hole,
                                  "invalid solid snapshot cell kind");
            DNDS_check_throw_info(record.kind == SolidCellKind::Fluid ? record.body == UnInitIndex && record.zone == 0 : record.body >= 0 && record.zone > 0, "invalid solid snapshot body/default zone");
            DNDS_check_throw_info(holeRead.View()(row, 0) == uint8_t(!record.IsActive()), "solid snapshot hole flag disagrees with cell kind");
            std::array<bool, 2 * dim * (1 + (1u << (dim - 1)))> seen{};
            for (const auto &face : zoneRead.BorrowRow(row))
            {
                DNDS_check_throw_info(record.IsActive() && face.boxSide < 2 * dim && face.subface <= (1u << (dim - 1)) && face.zone > 0,
                                      "invalid solid snapshot face route or zone");
                const size_t route = size_t(face.boxSide) * (1 + (1u << (dim - 1))) + face.subface;
                DNDS_check_throw_info(!seen[route], "duplicate solid snapshot face route");
                seen[route] = true;
            }
        }
    }

    template <int dim>
    void CartesianSolidSnapshot<dim>::Data::ValidateTarget(const CartesianCellSpace<dim> &space) const
    {
        const auto &mesh = space.Mesh();
        const auto &tree = mesh.Topology();
        space.ValidateFor(mesh);
        DNDS_check_throw_info(mesh.GetDevice() == Runtime::Device::Host() && tree.Topology().Height() == height &&
                                  mesh.Root().origin == root.origin && mesh.Root().axes == root.axes && mesh.Root().side == root.side &&
                                  mesh.Periodic().Mask() == periodicMask && mesh.BoundaryZones() == zones &&
                                  tree.OwnedCount() == keys.RowCount(),
                              "solid snapshot physical geometry or owned row count differs");
        const auto read = keys.Read();
        const auto view = read.View();
        OMP::ForSetupRows(0, tree.OwnedCount(), [&](index row)
                          {
            const auto key = tree.OwnedNode(row);
            for (int axis = 0; axis < dim; ++axis)
                DNDS_check_throw_info(view(row, axis) == key.anchor[axis], "solid snapshot cell anchor differs");
            DNDS_check_throw_info(view(row, dim) == key.level, "solid snapshot cell level differs"); });
    }

    template <int dim>
    void CartesianSolidSnapshot<dim>::Data::ValidateIO(const std::shared_ptr<Runtime::CommunicationContext> &io) const
    {
        DNDS_check_throw_info(io, "solid snapshot requires an explicit I/O context");
        io->LocalStage([&]
                       {
            int relation = MPI_UNEQUAL;
            MPI_Comm_compare(context->Communicator(), io->Communicator(), &relation);
            DNDS_check_throw_info(relation == MPI_IDENT || relation == MPI_CONGRUENT,
                                  "solid snapshot I/O communicator differs"); });
    }

    template <int dim>
    std::shared_ptr<const typename CartesianSolidSnapshot<dim>::Data> CartesianSolidSnapshot<dim>::CaptureRows(
        const CartesianCellSpace<dim> &space, const CartesianSolidMask<dim> &mask, DyadicTree::BalanceMode balance)
    {
        const auto &mesh = space.Mesh();
        const auto &tree = mesh.Topology();
        const auto context = tree.Context();
        mask.ValidateFor(space);
        DNDS_check_throw_info(mesh.GetDevice() == Runtime::Device::Host() && mask.GetDevice() == Runtime::Device::Host() &&
                                  int(balance) >= 1 && int(balance) <= 3,
                              "solid snapshot capture requires host data and a valid balance mode");
        auto result = std::make_shared<Data>();
        result->context = context;
        result->root = mesh.Root();
        result->height = tree.Topology().Height();
        result->periodicMask = mesh.Periodic().Mask();
        result->zones = mesh.BoundaryZones();
        result->generation = mask.Generation();
        result->keys = tree.OwnedKeys();
        result->treeMetadata = TreeArchiveDetail::Metadata<dim>(result->height, tree.Codec().Ordering(), balance,
                                                                tree.Generation(), result->root, result->zones, result->periodicMask, MPIInfo(context->Communicator()).size);
        const auto solidRead = mask.AcquireRead();
        const auto solid = solidRead.HostView();
        const auto meshRead = mesh.AcquireRead();
        const auto geometry = meshRead.HostView();
        const size_t count = size_t(space.Cells().NumOwned());
        result->records = Runtime::BuildArrayRows<SolidCellRecord>(count, [](size_t)
                                                                   { return size_t(1); }, [&](size_t row, auto out)
                                                                   { out[0] = solid.Record(index(row)); }, 1);
        result->holes = Runtime::BuildArrayRows<uint8_t>(count, [](size_t)
                                                         { return size_t(1); }, [&](size_t row, auto out)
                                                         { out[0] = !solid.IsActive(index(row)); }, 1);
        const auto physicalCount = [&](size_t row)
        {
            size_t total = 0;
            for (const auto &face : solid.faces.CellFaces(index(row)))
                total += face.kind == TreeOverset::ActiveFaceKind::PhysicalSolid;
            return total;
        };
        result->faceZones = Runtime::BuildArrayRows<SolidFaceZoneRecord>(count, physicalCount,
                                                                         [&](size_t row, auto out)
                                                                         {
                                                                             size_t at = 0;
                                                                             for (const auto &face : solid.faces.CellFaces(index(row)))
                                                                                 if (face.kind == TreeOverset::ActiveFaceKind::PhysicalSolid)
                                                                                 {
                                                                                     const auto route = geometry.FaceInCell(index(row), face.face, face.slot);
                                                                                     out[at++] = {route.boxSide, route.subface, face.zone};
                                                                                 }
                                                                         });
        result->ValidateRows();
        return result;
    }

    template <int dim>
    CartesianSolidSnapshot<dim> CartesianSolidSnapshot<dim>::CaptureFaceLocal(
        const CartesianCellSpace<dim> &space, const CartesianSolidMask<dim> &mask, std::string &inventory)
    {
        // Build admits only balanced contacts bound to this tree publication
        // and periodic mask. Rebuilt repeats admission. ValidateFor ties the
        // captured mask and cell order to that same immutable publication.
        auto result = CaptureRows(space, mask, DyadicTree::BalanceMode::Face);
        inventory = result->treeMetadata + "/" + std::to_string(result->generation);
        return CartesianSolidSnapshot(std::move(result));
    }

    template <int dim>
    CartesianSolidSnapshot<dim> CartesianSolidSnapshot<dim>::Capture(const CartesianCellSpace<dim> &space,
                                                                     const CartesianSolidMask<dim> &mask,
                                                                     DyadicTree::BalanceMode balance)
    {
        using Batch = CartesianSolidSnapshotBatch;
        auto result = Batch::Capture(space.Mesh().Topology().Context(), {Batch::Source<dim>{space, mask, balance}});
        return std::get<CartesianSolidSnapshot>(std::move(*result.front()));
    }

    std::vector<CartesianSolidSnapshotBatch::Snapshot> CartesianSolidSnapshotBatch::Capture(
        const std::shared_ptr<Runtime::CommunicationContext> &control, const std::vector<SourceSlot> &sources)
    {
        using Contacts = DyadicTree::LeafContacts;
        DNDS_check_throw_info(control, "solid capture requires a control context");
        const MPIInfo mpi(control->Communicator());
        std::vector<Snapshot> result;
        std::vector<MPI::GroupDescription> groups;
        std::vector<Contacts::Slot> scans;
        std::vector<DyadicTree::TreeQueryCounters> counters;
        std::vector<std::vector<uint8_t>> marks;
        const int n = sources.size() <= size_t(INT_MAX) ? int(sources.size()) : -1;
        std::array<int, 2> extent{n, -n};
        MPI::AllreduceInPlace<MPI::Reduction::Min>(extent, mpi.comm);
        DNDS_check_throw_info(extent[0] >= 0 && extent[0] == -extent[1], "solid capture slot counts differ");
        int scan = 0;
        MPI::LocalStage(mpi, [&]
                        {
            result.resize(sources.size());
            groups.resize(sources.size());
            scans.resize(sources.size());
            counters.resize(sources.size());
            marks.resize(sources.size());
            for (size_t i = 0; i < sources.size(); ++i)
                if (sources[i])
                    std::visit([&](const auto &in) {
                        constexpr int dim = std::decay_t<decltype(in)>::dimension;
                        using SnapshotType = CartesianSolidSnapshot<dim>;
                        const auto &mesh = in.space.Mesh();
                        const auto &tree = mesh.Topology();
                        auto data = SnapshotType::CaptureRows(in.space, in.mask, in.balance);
                        groups[i] = {tree.Size(), tree.Rank() == 0, data->treeMetadata + "/" + std::to_string(data->generation)};
                        result[i].emplace(SnapshotType(std::move(data)));
                        if (in.balance == DyadicTree::BalanceMode::Face) return;
                        scans[i].emplace(Contacts::Input<dim>{tree, in.balance, mesh.Periodic().Mask(), 65536, counters[i], marks[i]});
                        scan = 1;
                    }, *sources[i]); });
        MPI::AgreeGroupDescriptions(mpi, groups);
        if (MPI::AllreduceValue<MPI::Reduction::Max>(scan, mpi.comm))
        {
            Contacts::Build(control, scans);
            MPI::LocalStage(mpi, [&]
                            {
                for (const auto &rows : marks)
                    DNDS_check_throw_info(std::none_of(rows.begin(), rows.end(), [](uint8_t flag) { return flag != 0; }),
                                          "cannot capture a tree violating its declared balance"); });
        }
        return result;
    }

    /// Keep each permutation and output at a stable address through the
    /// payload round. Replay also accepts detached archive images, for which
    /// the source mesh and its old communicator need not still be present.
    struct CartesianSolidSnapshotBatch::Batch : Setup::MeshMember
    {
        template <int dim>
        struct Job
        {
            static constexpr int dimension = dim;
            CartesianSolidSnapshot<dim> image;
            const CartesianCellSpace<dim> &target;
            OptionalRef<const Runtime::RowTransferPlan> route{};
        };
        using Request = std::variant<Job<2>, Job<3>>;
        using Requests = std::vector<std::optional<Request>>;
        using Records = Runtime::Array<SolidCellRecord>;
        const Request &request;
        std::string inventory;
        Setup::PartitionOrder order;
        std::variant<std::shared_ptr<CartesianSolidSnapshot<2>::Data>,
                     std::shared_ptr<CartesianSolidSnapshot<3>::Data>>
            destination;
        std::tuple<std::vector<Setup::PartitionColumn<uint32_t>>, std::vector<Setup::PartitionColumn<SolidCellRecord>>,
                   std::vector<Setup::PartitionColumn<SolidFaceZoneRecord>>, std::vector<Setup::PartitionColumn<uint8_t>>>
            payloads;

        explicit Batch(const Request &input)
            : MeshMember(std::visit([](const auto &job)
                                    { return MPIInfo(job.target.Mesh().Topology().Context()->Communicator()); }, input)),
              request(input)
        {
            std::visit([&](const auto &job)
                       { Prepare(job); }, input);
        }

        const std::string &Describe() const { return inventory; }

        template <int dim>
        void Prepare(const Job<dim> &job)
        {
            const auto &source = job.image._data;
            DNDS_check_throw_info(source, "empty solid snapshot");
            inventory = std::to_string(dim) + "/" + source->treeMetadata + "/" + std::to_string(source->generation);
            if (!job.route)
            {
                source->ValidateRows();
                source->ValidateTarget(job.target);
                return;
            }
            const auto &tree = job.target.Mesh().Topology();
            job.target.ValidateFor(job.target.Mesh());
            const auto &route = *job.route;
            DNDS_check_throw_info(route.Valid() && route.Context(), "empty solid snapshot migration route");
            int relation = MPI_UNEQUAL;
            MPI_Comm_compare(mpi.comm, route.Context()->Communicator(), &relation);
            DNDS_check_throw_info((relation == MPI_IDENT || relation == MPI_CONGRUENT) && route.SourceRows() == job.image.NumOwned() &&
                                      route.DestinationRows() == job.target.Cells().NumOwned(),
                                  "solid snapshot migration route differs");
            MPI_Comm_compare(mpi.comm, source->context->Communicator(), &relation);
            DNDS_check_throw_info(relation == MPI_IDENT || relation == MPI_CONGRUENT,
                                  "solid snapshot source communicator differs from migration target");
            auto result = std::make_shared<typename CartesianSolidSnapshot<dim>::Data>(*source);
            result->context = tree.Context();
            auto metadata = nlohmann::json::parse(result->treeMetadata);
            metadata["ordering"] = uint64_t(tree.Codec().Ordering());
            metadata["generation"] = tree.Generation();
            metadata["writer_ranks"] = mpi.size;
            result->treeMetadata = metadata.dump();
            inventory += "/" + result->treeMetadata;
            order.Assign(route, true);
            std::get<0>(payloads).push_back(order.Column(source->keys, result->keys));
            std::get<1>(payloads).push_back(order.Column(source->records, result->records));
            std::get<2>(payloads).push_back(order.Column(source->faceZones, result->faceZones));
            std::get<3>(payloads).push_back(order.Column(source->holes, result->holes));
            destination = std::move(result);
        }

        static std::vector<Snapshot> Route(const MPIInfo &control, const Requests &requests,
                                           std::shared_ptr<Runtime::CommunicationContext> context)
        {
            Setup::MeshGroup<Batch> batch(control, std::move(context), requests);
            auto pending = Setup::PayloadRound<uint32_t, SolidCellRecord, SolidFaceZoneRecord, uint8_t>::Submit(batch);
            pending.Wait();
            std::vector<Snapshot> result;
            MPI::LocalStage(control, [&]
                            {
                result.resize(requests.size());
                for (Batch &member : batch.members)
                    std::visit([&](const auto &job)
                               {
                        using Image = decltype(job.image);
                        auto &image = std::get<std::shared_ptr<typename Image::Data>>(member.destination);
                        image->ValidateRows();
                        image->ValidateTarget(job.target);
                        result[member.slot].emplace(Image(std::move(image))); }, member.request); });
            return result;
        }

        template <int dim>
        static CartesianSolidMask<dim> Restore(const Job<dim> &job, SolidMaskSummary summary,
                                               const Records::ReadLease &ghosts, index offset)
        {
            using Solid = CartesianSolidMask<dim>;
            using Faces = TreeOverset::ActiveCellFaces;
            const auto &space = job.target;
            const auto &mesh = space.Mesh();
            const auto &cells = space.Cells();
            const auto &data = *job.image._data;
            summary.rootVolumeUnits = uint64_t(1) << (dim * data.height);
            summary.rootVolume = 1;
            for (int axis = 0; axis < dim; ++axis)
                summary.rootVolume *= mesh.Root().side;
            (void)ElementsGeometry::NonnegativeSumUpper(summary.rootVolume, 0);
            DNDS_check_throw_info(summary.rootVolume > 0, "solid snapshot root measure is unrepresentable");
            DNDS_check_throw_info(summary.volumeUnits[0] + summary.volumeUnits[1] + summary.volumeUnits[2] == summary.rootVolumeUnits,
                                  "solid replay does not cover the complete tree");

            const auto owned = data.records.Read();
            auto allRecords = Runtime::BuildArrayRows<SolidCellRecord>(size_t(cells.NumLocal()), [](size_t)
                                                                       { return size_t(1); }, [&](size_t row, auto out)
                                                                       { out[0] = index(row) < cells.NumOwned() ? owned.BorrowElement(index(row), 0)
                                                                                                                : ghosts.BorrowElement(offset + index(row) - cells.NumOwned(), 0); }, 1);
            allRecords.SetName("Geom/Cartesian/SolidMask/localCellRecords", DNDS_ALLOCATION_SITE());
            // One record halo defines both ghost body identity and activity.
            // Only owned rows belong in CellActivity. Classify reads both.
            std::vector<uint8_t> active(size_t(cells.NumOwned()));
            for (index row = 0; row < cells.NumOwned(); ++row)
                active[size_t(row)] = owned.BorrowElement(row, 0).IsActive();
            auto masks = std::make_shared<const typename Solid::Masks>(space, active, std::move(allRecords),
                                                                       std::vector<SolidBodyCertificate>{}, summary, data.generation);
            active.resize(size_t(cells.NumLocal()));
            for (index row = cells.NumOwned(); row < cells.NumLocal(); ++row)
                active[size_t(row)] = ghosts.BorrowElement(offset + row - cells.NumOwned(), 0).IsActive();

            const auto zoneRead = data.faceZones.Read();
            const auto zones = zoneRead.View();
            const auto meshRead = mesh.AcquireRead();
            const auto geometry = meshRead.HostView();
            TreeOverset::InactiveBoundaryPolicy policy;
            policy.kind = TreeOverset::InactiveBoundaryPolicy::Kind::PhysicalSolid;
            policy.identity = data.generation;
            policy.physicalZone = [zones, geometry](index cell, index face, index)
            {
                const auto route = geometry.FaceInCell(cell, face);
                for (const auto &zone : zones[cell])
                    if (zone.boxSide == route.boxSide && zone.subface == route.subface)
                        return zone.zone;
                DNDS_check_throw_info(false, "solid snapshot lacks a physical active-hole face route");
                return int32_t(0);
            };
            Faces::Input input{mesh.Topology().Context()->Communicator(), cells, geometry.Incidence(), {}, mesh.Publication(), masks->identity, [masks]
                               { masks->Validate(); }};
            input.incidence.ValidateDevice(Runtime::Device::Host());
            DNDS_check_throw_info(input.incidence.cellFaces.owned.RowCount() == size_t(cells.NumOwned()),
                                  "solid snapshot incidence owned extent mismatch");
            auto faces = Faces::Classify(input, {}, active, policy);
            const auto read = faces.AcquireRead();
            const auto restored = read.HostView();
            for (index cell = 0; cell < cells.NumOwned(); ++cell)
            {
                size_t count = 0;
                for (const auto &face : restored.CellFaces(cell))
                    count += face.kind == TreeOverset::ActiveFaceKind::PhysicalSolid;
                DNDS_check_throw_info(count == zones[cell].size(), "solid snapshot has unused physical face routes");
            }
            return Solid(std::make_shared<const typename Solid::State>(std::move(masks), std::move(faces)));
        }

        static std::vector<Mask> Project(const std::shared_ptr<Runtime::CommunicationContext> &control, const Requests &requests)
        {
            const MPIInfo mpi(control->Communicator());
            Setup::MeshGroup<Batch> batch(mpi, control, requests);
            if (requests.empty())
                return {};
            std::vector<Setup::EntityHaloBatch::Space> spaces;
            std::vector<uint64_t> totals;
            MPI::LocalStage(mpi, [&]
                            {
                DNDS_check_throw_info(requests.size() <= size_t(INT_MAX) / 6, "too many solid replay slots");
                spaces.resize(requests.size());
                totals.resize(6 * requests.size());
                for (Batch &member : batch.members)
                    std::visit([&](const auto &job)
                               {
                        const auto &cells = job.target.Cells();
                        spaces[member.slot] = {std::cref(cells), member.mpi.comm};
                        const auto &tree = job.target.Mesh().Topology();
                        const auto &data = *job.image._data;
                        const auto records = data.records.Read();
                        for (index row = 0; row < cells.NumOwned(); ++row)
                        {
                            const auto key = tree.OwnedNode(row);
                            const size_t slot = member.slot * 6 + size_t(records.BorrowElement(row, 0).kind);
                            ++totals[slot];
                            totals[slot + 3] += uint64_t(1) << (job.dimension * (data.height - key.level));
                        } }, member.request); });
            if (!totals.empty())
                MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<uint64_t>{totals.data(), totals.size()}, mpi.comm);
            const auto route = Setup::EntityHaloBatch::Compile(control, spaces);
            Records source;
            MPI::LocalStage(mpi, [&]
                            {
                source = Records(Runtime::RowLayout::Dense(size_t(route.SourceRows()), 1));
                auto writer = source.Write();
                const auto out = writer.View();
                index first = 0;
                for (Batch &member : batch.members)
                    std::visit([&](const auto &job)
                               {
                        const auto read = job.image._data->records.Read();
                        for (index row = 0; row < job.image.NumOwned(); ++row)
                            out(first++, 0) = read.BorrowElement(row, 0); }, member.request);
                DNDS_check_throw_info(first == route.SourceRows(), "solid halo owned row extent mismatch"); });
            const auto ghosts = Setup::Transfer(route, source);
            std::vector<Mask> result;
            MPI::LocalStage(mpi, [&]
                            {
                const auto read = ghosts.Read();
                result.resize(requests.size());
                index first = 0;
                for (Batch &member : batch.members)
                {
                    SolidMaskSummary summary;
                    const auto begin = totals.begin() + member.slot * 6;
                    std::copy_n(begin, 3, summary.cells.begin());
                    std::copy_n(begin + 3, 3, summary.volumeUnits.begin());
                    std::visit([&](const auto &job)
                               {
                        const auto &cells = job.target.Cells();
                        result[member.slot].emplace(Restore(job, summary, read, first));
                        first += cells.NumLocal() - cells.NumOwned(); }, member.request);
                }
                DNDS_check_throw_info(first == ghosts.RowCount(), "solid halo ghost row extent mismatch"); });
            return result;
        }
    };

    std::vector<CartesianSolidSnapshotBatch::Snapshot> CartesianSolidSnapshotBatch::Routed(
        const MPIInfo &control, const std::vector<Slot> &slots, std::shared_ptr<Runtime::CommunicationContext> context)
    {
        Batch::Requests requests;
        MPI::LocalStage(control, [&]
                        {
            requests.resize(slots.size());
            for (size_t i = 0; i < slots.size(); ++i)
                if (slots[i])
                    std::visit([&](const auto &input)
                               {
                        constexpr int dim = std::decay_t<decltype(input)>::dimension;
                        std::string inventory;
                        auto image = CartesianSolidSnapshot<dim>::CaptureFaceLocal(input.source, input.mask, inventory);
                        requests[i].emplace(Batch::Job<dim>{std::move(image), input.target, std::cref(input.route)}); }, *slots[i]); });
        return Batch::Route(control, requests, std::move(context));
    }

    std::vector<CartesianSolidSnapshotBatch::Mask> CartesianSolidSnapshotBatch::ReplayTargets(
        const std::shared_ptr<Runtime::CommunicationContext> &control,
        const std::vector<CartesianSpaceBatch::Result> &spaces, const std::vector<Snapshot> &images)
    {
        DNDS_check_throw_info(control, "solid replay requires a control context");
        Batch::Requests requests;
        MPI::LocalStage(MPIInfo(control->Communicator()), [&]
                        {
            DNDS_check_throw_info(spaces.size() == images.size(), "archive slot count differs");
            requests.resize(spaces.size());
            for (size_t i = 0; i < spaces.size(); ++i)
            {
                DNDS_check_throw_info(bool(spaces[i]) == bool(images[i]), "archive slot membership differs");
                if (images[i])
                    std::visit([&](const auto &image) {
                        constexpr int dim = std::is_same_v<std::decay_t<decltype(image)>, CartesianSolidSnapshot<2>> ? 2 : 3;
                        requests[i].emplace(Batch::Job<dim>{image, std::get<CartesianCellSpace<dim>>(*spaces[i])});
                    }, *images[i]);
            } });
        return Batch::Project(control, requests);
    }

    std::vector<CartesianSolidSnapshotBatch::Mask> CartesianSolidSnapshotBatch::Replay(
        const std::shared_ptr<Runtime::CommunicationContext> &control, const std::vector<Slot> &slots,
        const std::vector<Snapshot> &routed)
    {
        DNDS_check_throw_info(control, "solid replay requires a control context");
        Batch::Requests requests;
        MPI::LocalStage(MPIInfo(control->Communicator()), [&]
                        {
            DNDS_check_throw_info(slots.size() == routed.size(), "solid replay slot count differs");
            requests.resize(slots.size());
            for (size_t i = 0; i < slots.size(); ++i)
            {
                DNDS_check_throw_info(bool(slots[i]) == bool(routed[i]), "solid replay membership differs");
                if (slots[i])
                    std::visit([&](const auto &input)
                               {
                        constexpr int dim = std::decay_t<decltype(input)>::dimension;
                        requests[i].emplace(Batch::Job<dim>{std::get<CartesianSolidSnapshot<dim>>(*routed[i]), input.target}); }, *slots[i]);
            } });
        return Batch::Project(control, requests);
    }

    template <int dim>
    CartesianSolidMask<dim> CartesianSolidSnapshot<dim>::Replay(const CartesianCellSpace<dim> &space) const
    {
        using Batch = CartesianSolidSnapshotBatch::Batch;
        const auto context = space.Mesh().Topology().Context();
        Batch::Requests requests;
        context->LocalStage([&]
                            { requests.emplace_back(Batch::Job<dim>{*this, space}); });
        auto result = Batch::Project(context, requests);
        return std::get<CartesianSolidMask<dim>>(std::move(*result.front()));
    }

    template <int dim>
    CartesianSolidSnapshot<dim> CartesianSolidSnapshot<dim>::Routed(const Runtime::RowTransferPlan &route,
                                                                    const CartesianCellSpace<dim> &target) const
    {
        using Batch = CartesianSolidSnapshotBatch::Batch;
        const auto context = target.Mesh().Topology().Context();
        Batch::Requests requests;
        context->LocalStage([&]
                            { requests.emplace_back(Batch::Job<dim>{*this, target, std::cref(route)}); });
        auto result = Batch::Route(MPIInfo(context->Communicator()), requests, context);
        return std::get<CartesianSolidSnapshot<dim>>(std::move(*result.front()));
    }

    template <int dim>
    void CartesianSolidSnapshot<dim>::WriteTreeArchive(std::shared_ptr<Runtime::CommunicationContext> io,
                                                       Serializer::SerializerBaseSSP serializer, const std::string &name) const
    {
        DNDS_check_throw_info(io, "tree snapshot archive needs an explicit I/O context");
        io->LocalStage([&]
                       { DNDS_check_throw_info(_data, "empty solid snapshot"); });
        _data->ValidateIO(io);
        const MPIInfo mpi(io->Communicator());
        ArchiveProtocol::Arguments(mpi, serializer, name);
        Runtime::Detail::IOAgree(_data->treeMetadata, mpi, false);
        TreeArchiveDetail::WriteCaptured(mpi, serializer, name, _data->treeMetadata, _data->keys, _data->holes);
    }

    template <int dim>
    void CartesianSolidSnapshot<dim>::WriteArchive(std::shared_ptr<Runtime::CommunicationContext> io,
                                                   Serializer::SerializerBaseSSP serializer, const std::string &name) const
    {
        DNDS_check_throw_info(io, "solid snapshot archive needs an explicit I/O context");
        io->LocalStage([&]
                       { DNDS_check_throw_info(_data, "empty solid snapshot"); });
        _data->ValidateIO(io);
        const MPIInfo mpi(io->Communicator());
        ArchiveProtocol::Arguments(mpi, serializer, name);
        std::string encoded;
        ArchiveProtocol::Local(mpi, [&]
                               { encoded = nlohmann::json{{"schema", "DNDS.CartesianSolidSnapshot"}, {"version", 1}, {"generation", _data->generation}, {"tree", nlohmann::json::parse(_data->treeMetadata)}}.dump(); });
        Runtime::Detail::IOAgree(encoded, mpi, false);
        Runtime::Detail::SerializerPath path(serializer);
        ArchiveProtocol::IO(mpi, serializer, [&]
                            {
            serializer->CreatePath(name);
            serializer->GoToPath(name);
            serializer->WriteString("metadata_json", encoded);
            if (serializer->IsPerRank()) serializer->WriteInt("writer_rank", mpi.rank);
            Runtime::WriteArray(_data->keys, serializer, "cell_keys", mpi);
            Runtime::WriteArray(_data->records, serializer, "cell_records", mpi);
            Runtime::WriteArray(_data->faceZones, serializer, "physical_face_zones", mpi); });
    }

    template <int dim>
    CartesianSolidSnapshot<dim> CartesianSolidSnapshot<dim>::ReadArchive(std::shared_ptr<Runtime::CommunicationContext> context,
                                                                         Serializer::SerializerBaseSSP serializer, const std::string &name, Serializer::ArrayGlobalOffset partition)
    {
        DNDS_check_throw_info(context, "solid snapshot read requires a communication context");
        const MPIInfo mpi(context->Communicator());
        ArchiveProtocol::Arguments(mpi, serializer, name);
        Runtime::Detail::SerializerPath path(serializer);
        std::string encoded;
        ArchiveProtocol::IO(mpi, serializer, [&]
                            {
            serializer->GoToPath(name);
            serializer->ReadString("metadata_json", encoded);
            if (serializer->IsPerRank())
            {
                int rank = -1; serializer->ReadInt("writer_rank", rank);
                DNDS_check_throw_info(rank == mpi.rank, "solid snapshot rank file differs");
            } });
        Runtime::Detail::IOAgree(encoded, mpi, false);
        std::shared_ptr<Data> result;
        ArchiveProtocol::Local(mpi, [&]
                               {
            result = std::make_shared<Data>();
            result->context = context;
            const auto m = nlohmann::json::parse(encoded);
            DNDS_check_throw_info(m.at("schema") == "DNDS.CartesianSolidSnapshot" && m.at("version") == 1,
                                  "unsupported solid snapshot archive schema");
            result->generation = ArchiveProtocol::Integer(m.at("generation"), UINT64_MAX);
            auto tree = m.at("tree");
            DNDS_check_throw_info(tree.at("schema") == "DNDS.CartesianTreeMesh" && tree.at("version") == 2 &&
                                  tree.at("dimension") == dim && tree.at("key_layout") == "uint32 anchors[dimension],level" &&
                                  tree.at("hole_convention") == "0=active,1=hole", "invalid solid snapshot tree metadata");
            result->height = unsigned(ArchiveProtocol::Integer(tree.at("height"), DyadicTree::DyadicTopology<dim>::MaxHeight));
            result->periodicMask = unsigned(ArchiveProtocol::Integer(tree.at("periodic_mask"), (1u<<dim)-1));
            (void)ArchiveProtocol::Integer(tree.at("ordering"), 1);
            (void)ArchiveProtocol::Integer(tree.at("generation"), UINT64_MAX);
            DNDS_check_throw_info(ArchiveProtocol::Integer(tree.at("balance"), 3) >= 1, "invalid solid snapshot balance mode");
            result->root.origin = tree.at("origin").template get<Point<dim>>();
            result->root.axes = tree.at("axes").template get<std::array<Point<dim>, dim>>();
            result->root.side = tree.at("side").template get<double>();
            const auto &zones = tree.at("boundary_zones");
            DNDS_check_throw_info(zones.is_array() && zones.size() == 2*dim, "invalid solid snapshot root zones");
            for (size_t i = 0; i < result->zones.size(); ++i)
                result->zones[i] = int32_t(ArchiveProtocol::Integer(zones[i], INT32_MAX));
            const auto writers = ArchiveProtocol::Integer(tree.at("writer_ranks"), INT_MAX);
            DNDS_check_throw_info(writers > 0 && (!serializer->IsPerRank() ||
                                  (writers == uint64_t(mpi.size) && partition == Serializer::ArrayGlobalOffset_Unknown)),
                                  "per-rank solid snapshot requires matching partitions");
            tree["writer_ranks"] = mpi.size;
            result->treeMetadata = tree.dump(); });
        result->keys = ArchiveProtocol::ReadRows<uint32_t>(mpi, serializer, "cell_keys", partition, dim + 1);
        result->records = ArchiveProtocol::ReadRows<SolidCellRecord>(mpi, serializer, "cell_records", partition, 1);
        ArchiveProtocol::IO(mpi, serializer, [&]
                            { result->faceZones = Runtime::ReadArray<SolidFaceZoneRecord>(serializer, "physical_face_zones", mpi, partition); });
        ArchiveProtocol::Local(mpi, [&]
                               {
            const auto read = result->records.Read();
            result->holes = Runtime::BuildArrayRows<uint8_t>(size_t(result->records.RowCount()), [](size_t) { return size_t(1); },
                [&](size_t row, auto out) { out[0] = !read.View()(index(row), 0).IsActive(); }, 1);
            result->ValidateRows(); });
        return CartesianSolidSnapshot(std::move(result));
    }

    template <int dim>
    index CartesianSolidSnapshot<dim>::NumOwned() const
    {
        DNDS_check_throw_info(_data, "empty solid snapshot");
        return _data->keys.RowCount();
    }
    template <int dim>
    uint64_t CartesianSolidSnapshot<dim>::Generation() const
    {
        DNDS_check_throw_info(_data, "empty solid snapshot");
        return _data->generation;
    }
    template <int dim>
    const Runtime::Array<uint32_t> &CartesianSolidSnapshot<dim>::Keys() const
    {
        DNDS_check_throw_info(_data, "empty solid snapshot");
        return _data->keys;
    }
    template <int dim>
    const Runtime::Array<SolidCellRecord> &CartesianSolidSnapshot<dim>::Records() const
    {
        DNDS_check_throw_info(_data, "empty solid snapshot");
        return _data->records;
    }
    template <int dim>
    const Runtime::Array<SolidFaceZoneRecord> &CartesianSolidSnapshot<dim>::FaceZones() const
    {
        DNDS_check_throw_info(_data, "empty solid snapshot");
        return _data->faceZones;
    }
    template class CartesianSolidSnapshot<2>;
    template class CartesianSolidSnapshot<3>;
}
