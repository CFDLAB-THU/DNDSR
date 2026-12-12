#include "Cauchy/IO/OutputMeasurement.hpp"
#include "Cauchy/IO/PreparedVisualization.hpp"

#include "Cauchy/IO/BoundaryOutputPlan.hpp"
#include "Cauchy/IO/HDFOutputCompression.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "Geom/IO/VTKHDFOutput.hpp"
#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;

    struct PreparedVisualization::Data
    {
        std::shared_ptr<Geom::UnstructuredMesh> mesh;
        std::optional<Geom::MeshReadAccess> read;
        std::variant<std::monostate, Geom::Cartesian::CartesianTreeMesh<2>, Geom::Cartesian::CartesianTreeMesh<3>> tree;
        R::Array<uint8_t> holes;
        Geom::VTKHDFArrayList cellArrays;
        MPI_Comm sourceCommunicator = MPI_COMM_NULL;
        bool includeHoles, hasForegroundMask = false;
        R::Array<real> fields;
        std::vector<std::string> names;
        std::shared_ptr<const BoundaryOutputGeometry> boundary;
        std::optional<R::Array<real>> flux;
        std::optional<BoundaryFluxOrigin> origin;
        std::vector<std::string> fluxNames;
        std::optional<StatisticsFrame> statistics;

        real time;
        Geom::UnstructuredMesh::HDF5OutSetting settings;
        static auto Requirements(const Geom::UnstructuredMesh &mesh)
        {
            auto request = Geom::MeshReadRequirements::CellFlux();
            request.wallDistance = mesh.HasNodeWallDist();
            return request;
        }
        Data(const PreparedDomainGeometry &geometry, R::Array<real> values,
             std::vector<std::string> labels, std::shared_ptr<const BoundaryOutputGeometry> surface,
             std::optional<R::Array<real>> fluxValues, std::vector<std::string> fluxLabels, real when, int deflate, bool sharedMesh,
             index chunkSize, bool bitshuffleLZ4, std::string compression, int compressionLevel, bool showHoles)
            : sourceCommunicator(geometry.Communicator()), includeHoles(showHoles),
              fields(std::move(values)), names(std::move(labels)), boundary(std::move(surface)),
              flux(std::move(fluxValues)), fluxNames(std::move(fluxLabels)), time(when)
        {
            DNDS_check_throw_info(fields.GetDevice() == R::Device::Host() && fields.Layout().Width() == index(names.size()),
                                  "visualization requires matching host fields");
            geometry.VisitSource([&](const auto &source)
                                 {
                if constexpr (std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
                {
                    mesh = source;
                    if (geometry.Activity())
                    {
                        hasForegroundMask = true;
                        const auto active = geometry.Activity()->AcquireRead();
                        const auto view = active.HostView();
                        holes = R::Array<uint8_t>(R::RowLayout::Dense(view.ownedCells,1));
                        auto write = holes.Write();
                        for (index i=0;i<view.ownedCells;++i) write.View()(i,0) = !view.IsActive(i);
                    }
                    read.emplace(mesh->AcquireRead(Requirements(*mesh)));
                    settings = mesh->hdf5OutSetting;
                    DNDS_check_throw_info(fields.RowCount() == mesh->NumCell(), "visualization volume field shape differs");
                }
                else
                {
                    tree = source.space.Mesh();
                    const index rows = source.space.Mesh().Topology().OwnedCount();
                    DNDS_check_throw_info(fields.RowCount() == rows, "Cartesian visualization volume field shape differs");
                    holes = R::Array<uint8_t>(R::RowLayout::Dense(rows, 1));
                    const auto solidRead = (geometry.Activity() ? *geometry.Activity() : source.solid.Faces()).AcquireRead();
                    const auto solid = solidRead.HostView();
                    auto holeWrite = holes.Write();
                    for (index row = 0; row < rows; ++row) holeWrite.View()(row, 0) = !solid.IsActive(row);
                    // Output-only scalar arrays, detached on the controller.
                    // They never become numerical per-cell metric storage.
                    const auto valueRead = fields.Read();
                    for (index field = 0; field < index(names.size()); ++field)
                    {
                        R::Array<real> column(R::RowLayout::Dense(rows, 1));
                        auto write = column.Write();
                        for (index row = 0; row < rows; ++row) write.View()(row, 0) = valueRead.View()(row, field);
                        cellArrays.emplace_back(names[size_t(field)], std::move(column));
                    }
                } });
            settings.deflateLevel = deflate;
            settings.bitshuffleLZ4 = bitshuffleLZ4;
            settings.compression = std::move(compression);
            settings.compressionLevel = compressionLevel;
            settings.chunkSize = chunkSize;
            settings.sharedMesh = sharedMesh;
            DNDS_check_throw_info(fields.GetDevice() == R::Device::Host(), "visualization requires host fields");
            DNDS_check_throw_info(!flux || (flux->GetDevice() == R::Device::Host() && flux->RowCount() == boundary->rows.RowCount() &&
                                            flux->Layout().Width() == index(fluxNames.size()) + 3),
                                  "visualization face flux differs from the frozen boundary layout");
        }
    };

    PreparedVisualization::PreparedVisualization(const PreparedDomainGeometry &geometry, R::Array<real> fields,
                                                 std::vector<std::string> names, std::shared_ptr<const BoundaryOutputGeometry> boundary,
                                                 std::optional<R::Array<real>> flux, std::vector<std::string> fluxNames, real time, int deflate, bool sharedMesh,
                                                 index chunkSize, bool bitshuffleLZ4, std::string compression, int compressionLevel, bool includeHoles,
                                                 std::optional<BoundaryFluxOrigin> origin)
        : _data(std::make_shared<Data>(geometry, std::move(fields), std::move(names), std::move(boundary),
                                       std::move(flux), std::move(fluxNames), time, deflate, sharedMesh, chunkSize, bitshuffleLZ4,
                                       std::move(compression), compressionLevel, includeHoles))
    {
        _data->origin = origin;
    }

    void PreparedVisualization::AttachStatistics(StatisticsFrame frame)
    {
        auto &data = *_data;
        if (frame.cellNames.empty() && frame.faceNames.empty())
            return;
        DNDS_check_throw_info((frame.cellNames.empty() || frame.cells.RowCount() == data.fields.RowCount()) &&
                                  (frame.faceNames.empty() || frame.faces.RowCount() == data.boundary->rows.RowCount()),
                              "statistics output layout mismatch");
        if (!data.mesh && !frame.cellNames.empty())
        {
            auto read = frame.cells.Read();
            const auto rows = read.View<R::TableRows>();
            for (index j = 0; j < rows.Width(); ++j)
            {
                R::Array<real> column(R::RowLayout::Dense(rows.RowCount(), 1));
                auto write = column.Write();
                const auto dest = write.View();
                for (index i = 0; i < rows.RowCount(); ++i)
                    dest(i, 0) = rows(i, j);
                data.cellArrays.emplace_back(frame.cellNames[j], std::move(column));
            }
        }
        data.statistics.emplace(std::move(frame));
    }

    void PreparedVisualization::Write(const std::string &prefix, std::shared_ptr<R::CommunicationContext> communication) const
    {
        DNDS_check_throw_info(communication, "visualization writer needs a retained I/O communicator");
        const auto &data = *_data;
        const auto comm = communication->Communicator();
        communication->LocalStage([&]
                                  {
            int relation = MPI_UNEQUAL;
            DNDS_check_throw_info(MPI_Comm_compare(comm, data.sourceCommunicator, &relation) == MPI_SUCCESS &&
                (relation == MPI_IDENT || relation == MPI_CONGRUENT), "visualization communicator must retain source rank order"); });
        auto settings = data.settings;
        const auto selection = SelectHDFOutput(comm, settings.chunkSize, settings.deflateLevel,
                                               settings.bitshuffleLZ4, settings.compression);
        settings.chunkSize = selection.chunkSize;
        settings.compression = selection.filter;
        const auto &volume = data.fields;
        R::Array<real> surface;
        const auto &boundary = *data.boundary;
        std::optional<Geom::UnstructuredMeshView> meshView;
        if (data.read)
            meshView.emplace(data.read->HostView());
        const bool exportDistance = meshView && meshView->HasNodeWallDist();
        const index nFields = index(data.names.size()) + index(exportDistance);
        const index nFlux = index(data.fluxNames.size());
        const index nMean = data.statistics ? index(data.statistics->cellNames.size()) : 0;
        const index nFaceMean = data.statistics ? index(data.statistics->faceNames.size()) : 0;
        const index nScalars = nFields + nFlux + nFaceMean;
        MPI::LocalStage(MPIInfo(comm), [&]
                        {
            auto fieldsRead = volume.Read();
            const auto fields = fieldsRead.View<R::TableRows>();
            DNDS_check_throw_info(fields.Width() == index(data.names.size()), "visualization volume field shape differs");
            std::optional<R::Array<real>::ReadLease> fluxRead;
            if (data.flux)
            {
                fluxRead.emplace(data.flux->Read());
            }
            const auto flux = fluxRead ? fluxRead->View<R::TableRows>() : decltype(fields){};
            std::optional<R::Array<real>::ReadLease> stats;
            if (nFaceMean)
                stats.emplace(data.statistics->faces.Read());
            surface = R::Array<real>(R::RowLayout::Dense(boundary.rows.RowCount(), nScalars + (fluxRead ? 3 : 0)));
            surface.SetName("Cauchy/output/boundaryParentRows", DNDS_ALLOCATION_SITE());
            auto rowsRead = boundary.rows.Read();
            const auto rows = rowsRead.View<R::FixedRows<1>>();
            auto write = surface.Write();
            const auto output = write.View<R::TableRows>();
            for (index iRow = 0; iRow < output.RowCount(); ++iRow)
            {
                const index cell = rows(iRow, 0).cell;
                for (index j = 0; j < fields.Width(); ++j)
                    output(iRow, j) = fields(cell, j);
                if (exportDistance)
                {
                    // Geometric center sample, before any SST floor or first-layer override.
                    const auto nodes = meshView->CellNodes(cell);
                    const auto &shape = Geom::Elem::GetCachedShapeAtQuadrature(meshView->GetCellElement(cell).type, 1, 0);
                    real distance = 0;
                    for (index j = 0; j < index(nodes.size()); ++j)
                        distance += shape(0, j) * meshView->NodeWallDist(nodes[j]).norm();
                    output(iRow, fields.Width()) = distance;
                }
                if (fluxRead)
                {
                    for (index j = 0; j < nFlux; ++j)
                        output(iRow, nFields + j) = flux(iRow, j);
                    for (index j = 0; j < 3; ++j)
                        output(iRow, nScalars + j) = flux(iRow, nFlux + j);
                }
                for (index j = 0; j < nFaceMean; ++j)
                    output(iRow, nFields + nFlux + j) = stats->View()(iRow, j);
            } });
        surface = boundary.InFileOrder(std::move(surface), communication);
        const auto read = volume.Read();
        const auto values = read.View<R::TableRows>();
        std::optional<R::Array<real>::ReadLease> means;
        if (nMean && data.mesh)
            means.emplace(data.statistics->cells.Read());
        const auto name = [&](int i)
        { return size_t(i) < data.names.size() ? data.names.at(i) : data.statistics->cellNames.at(i - data.names.size()); };
        const auto value = [&](int i, index iCell)
        { return size_t(i) < data.names.size() ? values(iCell, i) : means->View()(iCell, i - index(data.names.size())); };
        const OutputMeasurement files("visualization_files");
        if (data.mesh)
        {
            Geom::VTKHDFExtraFields volumeExtra;
            std::vector<uint8_t> mask, hidden;
            if (data.hasForegroundMask)
            {
                const auto holes = data.holes.Read();
                mask.resize(data.holes.RowCount());
                for (size_t i = 0; i < mask.size(); ++i)
                    mask[i] = holes.View()(i, 0);
                volumeExtra.cellBytes.emplace_back("Hole", SpanView<const uint8_t>(mask.data(), index(mask.size())));
                if (!data.includeHoles)
                {
                    for (auto hole : mask)
                        hidden.push_back(hole ? 32 : 0);
                    volumeExtra.cellBytes.emplace_back("vtkGhostType", SpanView<const uint8_t>(hidden.data(), index(hidden.size())));
                }
            }
            data.mesh->PrintParallelVTKHDFDataArray(prefix, "", int(data.names.size() + nMean), 0, 0, 0,
                                                    name, value, {}, {}, {}, {}, {}, {}, data.time, comm, &settings, volumeExtra);
        }
        else
            std::visit([&](const auto &tree)
                       {
                if constexpr (!std::is_same_v<std::decay_t<decltype(tree)>, std::monostate>)
                    tree.WriteVTKHDF(prefix, "", data.time, data.cellArrays, data.holes, data.includeHoles, settings, communication);
                else DNDS_check_throw_info(false, "visualization has no retained volume geometry"); }, data.tree);

        const auto faceRead = surface.Read(), normalRead = boundary.normals.Read();
        const auto faces = faceRead.View<R::TableRows>();
        const auto normals = normalRead.View<R::FixedRows<3>>();

        Geom::UnstructuredMesh::VTKHDFExtraFields extra;
        extra.cellIntegers.push_back({"bnd_zone_id", {boundary.zones->data(), index(boundary.zones->size())}});
        extra.fieldIntegers.push_back({"bnd_zone_ids", {}});
        extra.fieldStrings.push_back({"bnd_zone_names", {}});
        for (const auto &[id, label] : *boundary.names)
        {
            extra.fieldIntegers.front().second.push_back(id);
            extra.fieldStrings.front().second.push_back(label);
        }
        if (data.statistics)
            extra.fieldStrings.push_back({"statistics_json", {data.statistics->metadata.dump()}});
        if (data.flux && data.origin)
        {
            const auto &source = *data.origin;
            extra.fieldReals.emplace_back("flux_evaluation_time", std::vector<real>{source.evaluationTime});
            extra.fieldIntegers.push_back({"flux_stage", {int(source.epoch.stage)}});
            extra.fieldIntegers.push_back({"flux_coupled_stage", {int(source.epoch.coupledStage)}});
            extra.fieldStrings.push_back({"flux_trial", {std::to_string(source.epoch.trial)}});
            extra.fieldStrings.push_back({"flux_iteration", {std::to_string(source.iteration)}});
        }
        const auto scalarName = [&](int i)
        { if (i >= nFields + nFlux) return data.statistics->faceNames.at(i - nFields - nFlux);
          if (i >= nFields) return data.fluxNames.at(i - nFields);
          if (i == int(data.names.size())) return std::string("wall_distance_cell_center");
          return data.names.at(i); };
        const auto scalarValue = [&](int i, index iFace)
        { return faces(iFace, i); };
        const auto vectorName = [](int i) -> std::string
        { return i == 0 ? "norm" : "force_tangential"; };
        const auto vectorValue = [&](int i, index iFace, int d)
        { return i == 0 ? normals(iFace, d) : faces(iFace, nScalars + d); };
        if (boundary.mesh)
            boundary.mesh->PrintParallelVTKHDFDataArray(prefix + "_bnd", "", int(nScalars), data.flux ? 2 : 1, 0, 0,
                                                        scalarName, scalarValue, vectorName, vectorValue,
                                                        {}, {}, {}, {}, data.time, comm, &settings, extra);
        else
        {
            DNDS_check_throw_info(boundary.patches, "visualization has no retained boundary geometry");
            Geom::WriteVTKHDF(*boundary.patches, MPIInfo(comm), 0, prefix + "_bnd", "", data.time, settings, extra,
                              int(nScalars), data.flux ? 2 : 1, 0, 0, scalarName, scalarValue, vectorName, vectorValue);
        }
    }
}
