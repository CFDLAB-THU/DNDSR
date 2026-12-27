#include "PosedMeshOutput.hpp"
#include "ArchiveProtocol.hpp"
#include "DNDS/Runtime/Communication/IdRowTransfer.hpp"
#include "DNDS/Runtime/Array/RowBuilder.hpp"

namespace DNDS::Geom
{
    namespace
    {
        struct ReferenceRows
        {
            Runtime::Array<index> cells, nodes, cones;
            Runtime::Array<real> coordinates;
        };
        ReferenceRows CaptureRows(UnstructuredMesh &mesh, const MPIInfo &mpi)
        {
            ReferenceRows result;
            ArchiveProtocol::Local(mpi, [&]
                                   {
                const auto access = mesh.AcquireRead(MeshReadRequirements::Primary());
                const auto view = access.HostView();
                DNDS_check_throw_info(!view.IsPeriodic(), "posed output requires a nonperiodic reference mesh");
                const auto source = mesh.CurrentNativeState();
                const auto cellIds = source->ReadOriginalEntityIds(EntityKind::Cell);
                const auto nodeIds = source->ReadOriginalEntityIds(EntityKind::Node);
                const auto cells = mesh.Entities(EntityKind::Cell).NumOwned();
                const auto nodes = mesh.Entities(EntityKind::Node).NumOwned();
                result.cells = Runtime::BuildArrayRows<index>(size_t(cells), [](size_t) { return 1; },
                    [&](size_t row, auto out) { out[0] = cellIds->View()(row, 0); }, 1);
                result.nodes = Runtime::BuildArrayRows<index>(size_t(nodes), [](size_t) { return 1; },
                    [&](size_t row, auto out) { out[0] = nodeIds->View()(row, 0); }, 1);
                result.coordinates = Runtime::BuildArrayRows<real>(size_t(nodes), [](size_t) { return 3; },
                    [&](size_t row, auto out) { for (int d = 0; d < 3; ++d) out[d] = view.Coord(index(row))[d]; }, 3);
                result.cones = Runtime::BuildArrayRows<index>(size_t(cells),
                    [&](size_t row) { return size_t(view.CellNodes(index(row)).size()) + 1; },
                    [&](size_t row, auto out)
                    {
                        const auto type = view.GetCellInfo(index(row)).getElemType();
                        DNDS_check_throw_info(ElementsGeometry::Capabilities(type).firstOrder, "posed output refuses P2 elements");
                        out[0] = index(type); const auto nodes = view.CellNodes(index(row));
                        for (index j = 0; j < nodes.size(); ++j) out[j + 1] = nodeIds->View()(nodes[j], 0);
                    }); });
            return result;
        }
        template <class T>
        Runtime::Array<T> Transfer(const Runtime::RowTransferPlan &route, const Runtime::Array<T> &source, const MPIInfo &mpi)
        {
            const Runtime::PayloadPlan payload(route, source.Layout(), Runtime::ElementSchema::Arithmetic<T>());
            std::optional<Runtime::Array<T>> result;
            ArchiveProtocol::Local(mpi, [&]
                                   { result.emplace(payload.DestinationLayout()); });
            auto binding = payload.Bind(source, *result);
            auto operation = binding.Begin();
            operation.Wait();
            return std::move(*result);
        }
        template <class T>
        bool Equal(const Runtime::Array<T> &a, const Runtime::Array<T> &b)
        {
            if (a.RowCount() != b.RowCount())
                return false;
            const auto ar = a.Read(), br = b.Read();
            for (index i = 0; i < a.RowCount(); ++i)
            {
                if (a.RowSize(i) != b.RowSize(i))
                    return false;
                for (index j = 0; j < a.RowSize(i); ++j)
                    if (ar.View()(i, j) != br.View()(i, j))
                        return false;
            }
            return true;
        }
    }

    struct PosedMeshOutput::State
    {
        std::shared_ptr<Runtime::CommunicationContext> context;
        NativeMeshOutput output;
        ReferenceRows reference;
        std::string meshNamespace;
        std::shared_ptr<const UnstructuredMeshState> current;
        std::optional<Runtime::RowTransferPlan> cells, nodes;
    };

    PosedMeshOutput PosedMeshOutput::Capture(UnstructuredMesh &mesh)
    {
        const auto source = mesh.CurrentNativeState();
        const auto context = Runtime::CommunicationContext::Duplicate(mesh.mpi.comm);
        const MPIInfo mpi(context->Communicator());
        std::shared_ptr<State> state;
        ArchiveProtocol::Local(mpi, [&]
                               { state = std::make_shared<State>(); state->context = context; state->meshNamespace = source->MeshNamespace(); });
        Runtime::Detail::IOAgree(state->meshNamespace, mpi, false);
        state->reference = CaptureRows(mesh, mpi);
        state->output = NativeMeshOutput::Build(*source, mpi);
        return PosedMeshOutput(std::move(state));
    }

    PosedMeshOutput::Frame PosedMeshOutput::Prepare(UnstructuredMesh &mesh, const ElementsGeometry::RigidPose &pose,
                                                    const Runtime::Array<uint8_t> &holes, const VTKHDFArrayList &cellArrays, const VTKHDFArrayList &pointArrays)
    {
        const MPIInfo mpi(_state->context->Communicator());
        const auto source = mesh.CurrentNativeState();
        std::string signature;
        ArchiveProtocol::Local(mpi, [&]
                               {
            int relation = MPI_UNEQUAL; MPI_Comm_compare(mesh.mpi.comm, mpi.comm, &relation);
            DNDS_check_throw_info(relation == MPI_CONGRUENT || relation == MPI_IDENT, "posed output mesh communicator differs");
            DNDS_check_throw_info(source->MeshNamespace() == _state->meshNamespace, "posed output reference identity differs");
            const auto cells = mesh.Entities(EntityKind::Cell).NumOwned(), nodes = mesh.Entities(EntityKind::Node).NumOwned();
            DNDS_check_throw_info(holes.GetDevice() == Runtime::Device::Host() && holes.RowCount() == cells &&
                !holes.Layout().IsVariable() && holes.Layout().Width() == 1, "posed output requires owned scalar holes");
            const auto read = holes.Read();
            for (index row = 0; row < cells; ++row) DNDS_check_throw_info(read.View()(row, 0) <= 1, "posed output holes must be binary");
            nlohmann::json description;
            const auto describe = [&](const VTKHDFArrayList &arrays, const char *key, index rows)
            {
                for (const auto &[name, values] : arrays)
                {
                    DNDS_check_throw_info(values.GetDevice() == Runtime::Device::Host() && !values.Layout().IsVariable() &&
                        values.Layout().Width() > 0 && values.RowCount() == rows, "posed field rows differ");
                    description[key].push_back({name, values.Layout().Width()});
                }
            };
            describe(cellArrays, "cells", cells);
            describe(pointArrays, "nodes", nodes);
            description["pose"] = pose.CanonicalEncoding(); signature = description.dump(); });
        Runtime::Detail::IOAgree(signature, mpi, false);
        // All ranks rebuild together, including an empty rank whose local
        // publication pointer happened not to change during migration.
        const bool changed = MPI::AllreduceValue<MPI::Reduction::Max>(int(_state->current != source), mpi.comm);
        if (changed)
        {
            auto current = CaptureRows(mesh, mpi);
            auto cells = Runtime::BuildRowTransferById(_state->context, current.cells, _state->reference.cells, true);
            auto nodes = Runtime::BuildRowTransferById(_state->context, current.nodes, _state->reference.nodes, true);
            auto cones = Transfer(cells, current.cones, mpi);
            auto coordinates = Transfer(nodes, current.coordinates, mpi);
            ArchiveProtocol::Local(mpi, [&]
                                   { DNDS_check_throw_info(Equal(cones, _state->reference.cones) && Equal(coordinates, _state->reference.coordinates),
                                                           "reference geometry/topology changed; capture a new posed output"); });
            _state->cells = std::move(cells);
            _state->nodes = std::move(nodes);
            _state->current = source;
        }
        auto mask = Transfer(*_state->cells, holes, mpi);
        VTKHDFArrayList cells, nodes;
        for (const auto &[name, data] : cellArrays)
            cells.emplace_back(name, Transfer(*_state->cells, data, mpi));
        for (const auto &[name, data] : pointArrays)
            nodes.emplace_back(name, Transfer(*_state->nodes, data, mpi));
        return Frame(_state, pose, std::move(mask), std::move(cells), std::move(nodes));
    }

    void PosedMeshOutput::Frame::WriteArchive(Serializer::SerializerBaseSSP serializer, const std::string &name,
                                              const std::string &referenceLocator, double time) const
    {
        const MPIInfo mpi(_state->context->Communicator());
        ArchiveProtocol::Arguments(mpi, serializer, name);
        std::string metadata;
        ArchiveProtocol::Local(mpi, [&]
                               {
            DNDS_check_throw_info(!referenceLocator.empty() && std::isfinite(time), "pose archive requires a reference and finite time");
            nlohmann::json m{{"schema", "DNDS.PosedMeshFrame"}, {"version", 1}, {"reference", referenceLocator},
                {"mesh_namespace", _state->meshNamespace}, {"pose", _pose.CanonicalEncoding()}, {"time", time},
                {"hole_convention", "0=active,1=hole"}};
            for (const auto &[key, value] : _cells) m["cell_arrays"].push_back(key);
            for (const auto &[key, value] : _nodes) m["node_arrays"].push_back(key);
            metadata = m.dump(); });
        Runtime::Detail::IOAgree(metadata, mpi, false);
        Runtime::Detail::SerializerPath path(serializer);
        ArchiveProtocol::IO(mpi, serializer, [&]
                            {
            serializer->CreatePath(name); serializer->GoToPath(name);
            serializer->WriteString("metadata_json", metadata);
            Runtime::WriteArray(_holes, serializer, "holes", mpi);
            size_t i = 0;
            for (const auto &[key, value] : _cells) Runtime::WriteArray(value, serializer, "cell_" + std::to_string(i++), mpi);
            i = 0;
            for (const auto &[key, value] : _nodes) Runtime::WriteArray(value, serializer, "node_" + std::to_string(i++), mpi); });
    }

    void PosedMeshOutput::Frame::WriteVTKHDF(std::string filename, std::string series, double time,
                                             bool includeHoles, VTKHDFSettings settings) const
    {
        const MPIInfo mpi(_state->context->Communicator());
        Runtime::Detail::IOAgree(includeHoles ? "include" : "hide", mpi, false);
        std::vector<uint8_t> mask, hidden;
        VTKHDFExtraFields extra;
        ArchiveProtocol::Local(mpi, [&]
                               {
            const auto read = _holes.Read(); mask.resize(size_t(_holes.RowCount())); hidden.resize(mask.size());
            for (size_t i = 0; i < mask.size(); ++i) { mask[i] = read.View()(i, 0); hidden[i] = mask[i] ? 32 : 0; }
            extra.cellArrays = _cells; extra.pointArrays = _nodes;
            extra.cellBytes.emplace_back("Hole", SpanView<const uint8_t>(mask.data(), index(mask.size())));
            if (!includeHoles) extra.cellBytes.emplace_back("vtkGhostType", SpanView<const uint8_t>(hidden.data(), index(hidden.size())));
            extra.fieldStrings.emplace_back("DNDS_PoseCanonical", std::vector<std::string>{_pose.CanonicalEncoding()});
            extra.fieldStrings.emplace_back("DNDS_ReferenceNamespace", std::vector<std::string>{_state->meshNamespace});
            extra.fieldIntegers.emplace_back("DNDS_PosedFormatVersion", std::vector<int>{1});
            extra.fieldReals.emplace_back("TimeValue", std::vector<real>{time}); });
        settings.sharedMesh = true;
        Geom::WriteVTKHDF(_state->output, mpi, 0, std::move(filename), std::move(series), time, settings, extra);
    }
}
