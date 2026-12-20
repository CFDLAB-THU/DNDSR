#include "CartesianSolidSnapshot.hpp"
#include "CartesianTreeArchiveData.hpp"
#include <set>

namespace DNDS::Geom::Cartesian
{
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
        for (index row = 0; row < tree.OwnedCount(); ++row)
        {
            const auto key = tree.OwnedNode(row);
            for (int axis = 0; axis < dim; ++axis)
                DNDS_check_throw_info(read.View()(row, axis) == key.anchor[axis], "solid snapshot cell anchor differs");
            DNDS_check_throw_info(read.View()(row, dim) == key.level, "solid snapshot cell level differs");
        }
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
    CartesianSolidSnapshot<dim> CartesianSolidSnapshot<dim>::Capture(const CartesianCellSpace<dim> &space,
                                                                     const CartesianSolidMask<dim> &mask,
                                                                     DyadicTree::BalanceMode balance)
    {
        const auto &mesh = space.Mesh();
        const auto &tree = mesh.Topology();
        const auto context = tree.Context();
        std::shared_ptr<Data> result;
        context->LocalStage([&]
                            {
            mask.ValidateFor(space);
            DNDS_check_throw_info(mesh.GetDevice() == Runtime::Device::Host() && mask.GetDevice() == Runtime::Device::Host() &&
                                  int(balance) >= 1 && int(balance) <= 3, "solid snapshot capture requires host data and a valid balance mode");
            result = std::make_shared<Data>();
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
            result->records = Runtime::BuildArrayRows<SolidCellRecord>(count, [](size_t) { return size_t(1); },
                [&](size_t row, auto out) { out[0] = solid.Record(index(row)); }, 1);
            result->holes = Runtime::BuildArrayRows<uint8_t>(count, [](size_t) { return size_t(1); },
                [&](size_t row, auto out) { out[0] = !solid.IsActive(index(row)); }, 1);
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
            result->ValidateRows(); });
        Runtime::Detail::IOAgree(result->treeMetadata, MPIInfo(context->Communicator()), false);
        Setup::AgreeControl(context, std::array<uint64_t, 1>{result->generation});
        DNDS_check_throw_info(mesh.Periodic().IsBalanced(tree, balance), "cannot capture a tree violating its declared balance");
        return CartesianSolidSnapshot(std::move(result));
    }

    template <int dim>
    CartesianSolidMask<dim> CartesianSolidSnapshot<dim>::Replay(const CartesianCellSpace<dim> &space) const
    {
        const auto &mesh = space.Mesh();
        const auto &tree = mesh.Topology();
        const auto context = tree.Context();
        std::vector<SolidCellRecord> records;
        std::vector<uint8_t> active;
        SolidMaskSummary summary;
        context->LocalStage([&]
                            {
            DNDS_check_throw_info(_data, "empty solid snapshot");
            _data->ValidateRows();
            _data->ValidateTarget(space);
            const auto values = _data->records.Read();
            records.resize(size_t(tree.OwnedCount()));
            active.resize(records.size());
            summary.rootVolumeUnits = uint64_t(1) << (dim * _data->height);
            summary.rootVolume = 1;
            for (int axis = 0; axis < dim; ++axis) summary.rootVolume *= mesh.Root().side;
            (void)ElementsGeometry::NonnegativeSumUpper(summary.rootVolume, 0);
            DNDS_check_throw_info(summary.rootVolume > 0, "solid snapshot root measure is unrepresentable");
            for (index row = 0; row < tree.OwnedCount(); ++row)
            {
                const auto key = tree.OwnedNode(row);
                const auto record = values.View()(row, 0);
                records[size_t(row)] = record;
                active[size_t(row)] = record.IsActive();
                ++summary.cells[size_t(record.kind)];
                summary.volumeUnits[size_t(record.kind)] += uint64_t(1) << (dim * (_data->height-key.level));
            } });
        Setup::AgreeControl(context, std::array<uint64_t, 1>{_data->generation});
        MPI::AllreduceInPlace<MPI::Reduction::Sum>(summary.cells, context->Communicator());
        MPI::AllreduceInPlace<MPI::Reduction::Sum>(summary.volumeUnits, context->Communicator());
        context->LocalStage([&]
                            { DNDS_check_throw_info(summary.volumeUnits[0] + summary.volumeUnits[1] + summary.volumeUnits[2] == summary.rootVolumeUnits,
                                                    "solid replay does not cover the complete tree"); });
        const auto zoneRead = _data->faceZones.Read();
        const auto zones = zoneRead.View();
        const auto meshRead = mesh.AcquireRead();
        const auto geometry = meshRead.HostView();
        const auto resolve = [zones, geometry](index cell, index face, index)
        {
            const auto route = geometry.FaceInCell(cell, face);
            for (const auto &zone : zones[cell])
                if (zone.boxSide == route.boxSide && zone.subface == route.subface)
                    return zone.zone;
            DNDS_check_throw_info(false, "solid snapshot lacks a physical active-hole face route");
            return int32_t(0);
        };
        auto mask = CartesianSolidMask<dim>::PublishRecords(space, std::move(records), std::move(active), {}, summary, _data->generation, resolve);
        context->LocalStage([&]
                            {
            const auto read = mask.Faces().AcquireRead();
            const auto restored = read.HostView();
            for (index cell = 0; cell < space.Cells().NumOwned(); ++cell)
            {
                size_t count = 0;
                for (const auto &face : restored.CellFaces(cell)) count += face.kind == TreeOverset::ActiveFaceKind::PhysicalSolid;
                DNDS_check_throw_info(count == zones[cell].size(), "solid snapshot has unused physical face routes");
            } });
        return mask;
    }

    template <int dim>
    CartesianSolidSnapshot<dim> CartesianSolidSnapshot<dim>::Routed(const Runtime::RowTransferPlan &route,
                                                                    const CartesianCellSpace<dim> &target) const
    {
        const auto context = target.Mesh().Topology().Context();
        std::shared_ptr<Data> result;
        context->LocalStage([&]
                            {
            DNDS_check_throw_info(_data, "empty solid snapshot");
            target.ValidateFor(target.Mesh());
            int relation = MPI_UNEQUAL;
            const auto routeContext = route.Context();
            DNDS_check_throw_info(routeContext, "empty solid snapshot migration route");
            MPI_Comm_compare(context->Communicator(), routeContext->Communicator(), &relation);
            DNDS_check_throw_info((relation == MPI_IDENT || relation == MPI_CONGRUENT) && route.SourceRows() == NumOwned() &&
                                  route.DestinationRows() == target.Cells().NumOwned(), "solid snapshot migration route differs");
            MPI_Comm_compare(context->Communicator(), _data->context->Communicator(), &relation);
            DNDS_check_throw_info(relation == MPI_IDENT || relation == MPI_CONGRUENT,
                                  "solid snapshot source communicator differs from migration target");
            result = std::make_shared<Data>(*_data);
            result->context = target.Mesh().Topology().Context(); });
        const auto transfer = [&](const auto &source)
        {
            using Array = std::decay_t<decltype(source)>;
            using Value = typename Array::value_type;
            Runtime::PayloadPlan payload(route, source.Layout(), Runtime::ElementSchema::For<Value>());
            Array destination;
            context->LocalStage([&]
                                { destination = Array(payload.DestinationLayout()); });
            auto binding = payload.Bind(source, destination);
            binding.Begin().Wait();
            return destination;
        };
        result->keys = transfer(_data->keys);
        result->records = transfer(_data->records);
        result->faceZones = transfer(_data->faceZones);
        result->holes = transfer(_data->holes);
        context->LocalStage([&]
                            {
            result->ValidateRows();
            result->ValidateTarget(target);
            auto metadata = nlohmann::json::parse(result->treeMetadata);
            metadata["ordering"] = uint64_t(target.Mesh().Topology().Codec().Ordering());
            metadata["generation"] = target.Mesh().Topology().Generation();
            metadata["writer_ranks"] = MPIInfo(context->Communicator()).size;
            result->treeMetadata = metadata.dump(); });
        Runtime::Detail::IOAgree(result->treeMetadata, MPIInfo(context->Communicator()), false);
        return CartesianSolidSnapshot(std::move(result));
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
