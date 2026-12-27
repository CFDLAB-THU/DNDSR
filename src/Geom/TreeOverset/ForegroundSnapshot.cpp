#include "ForegroundSnapshot.hpp"
#include "Geom/Unstructured/UnstructuredMeshState.hpp"
#include "Geom/Setup/EntityHaloBatch.hpp"
#include <cmath>

namespace DNDS::Geom::TreeOverset
{
    void MaterialCell::Validate(int dimension) const
    {
        DNDS_check_throw_info(persistentId >= 0, "material geometry needs a persistent nonnegative cell ID");
        DNDS_check_throw_info(role == MaterialRole::Foreground || role == MaterialRole::Solid, "invalid material geometry role");
        const auto geometry = Geometry(); // also rejects every P2 type
        DNDS_check_throw_info(geometry.GetCapabilities().dimension == dimension, "material geometry dimension mismatch");
        DNDS_check_throw_info(std::isfinite(interpolationError) && interpolationError >= 0, "invalid cell interpolation error");
        if (role == MaterialRole::Foreground)
            for (int node = 0; node < geometry.GetCapabilities().nodes; ++node)
                DNDS_check_throw_info(std::isfinite(distance[node]) && std::isfinite(nodalError[node]) && nodalError[node] >= 0,
                                      "finite material distance and nonnegative error are required; tags are not infinities");
    }

    ForegroundSnapshot ForegroundSnapshot::Capture(UnstructuredMesh &mesh, uint32_t body,
                                                   EntityField<real> &nodalDistanceAndError,
                                                   const EntityField<real> &cellInterpolationError,
                                                   uint64_t fieldVersion)
    {
        auto context = mesh.CurrentNativeState()->PreparationCommunication();
        if (!context)
            context = Runtime::CommunicationContext::Duplicate(mesh.mpi.comm);
        auto result = CaptureBatch(context, {{&mesh, body, &nodalDistanceAndError, &cellInterpolationError, fieldVersion, {}, {}}});
        return std::move(*result.front());
    }

    std::vector<std::optional<ForegroundSnapshot>> ForegroundSnapshot::CaptureBatch(
        const std::shared_ptr<Runtime::CommunicationContext> &context, const std::vector<Input> &inputs)
    {
        using Rows = Setup::EntityHaloRows<real, 4>;
        DNDS_check_throw_info(context, "missing foreground snapshot context");
        std::vector<std::optional<ForegroundSnapshot>> snapshots(inputs.size());
        std::vector<std::optional<EntitySpace>> nodes(inputs.size());
        std::vector<std::optional<Rows>> fields(inputs.size());
        std::string signature;
        context->LocalStage([&]
                            {
            for(size_t i=0;i<inputs.size();++i)
            {
                const auto &slot = inputs[i];
                signature += std::to_string(slot.body) + "/" + std::to_string(slot.version) + "/";
                for (const auto *name : {&slot.distanceName, &slot.errorName})
                    signature += std::to_string(name->size()) + "/" + *name;
                if (!slot.mesh) continue;
                auto &mesh = *slot.mesh;
                DNDS_check_throw_info(slot.distance && slot.error, "missing foreground fields");
                nodes[i].emplace(mesh.Entities(EntityKind::Node));
                const auto cells = mesh.Entities(EntityKind::Cell);
                slot.distance->Validate(*nodes[i]);
                slot.error->Validate(cells);
                const auto nodal = slot.distance->Read(*nodes[i]);
                const auto errors = slot.error->Read(cells);
                for(index row = 0; row < cells.NumOwned(); ++row)
                    DNDS_check_throw_info(errors.View()[size_t(row)].size() == 1, "cell interpolation error needs one column");
                auto &values = fields[i].emplace(Rows{*nodes[i], mesh.getMPI().comm, 0, {}});
                values.values.resize(nodes[i]->NumOwned());
                for(index row=0;row<nodes[i]->NumOwned();++row)
                {
                    const auto data = nodal.View()[size_t(row)];
                    DNDS_check_throw_info((data.size()==2 || data.size()==4) && (!values.columns || values.columns==size_t(data.size())),
                                          "distance descriptor needs consistent pairs of values and errors");
                    values.columns = data.size();
                    for (size_t j = 0; j < values.columns; ++j)
                        values.values[row][j] = data[j];
                }
                snapshots[i].emplace(ForegroundSnapshot{mesh.CurrentNativeState(),cells,slot.body,slot.version,{},{}});
            } });
        Setup::AgreeControl(context, signature);
        if (inputs.empty())
            return snapshots;
        Setup::EntityHaloBatch::Exchange(context, fields);
        context->LocalStage([&]
                            {
        for(size_t i=0;i<inputs.size();++i)
        {
            if(!fields[i]) continue;
            const auto &slotInput = inputs[i];
            auto &mesh = *slotInput.mesh;
            auto &result = *snapshots[i];
            const auto &source = result.source;
            const auto &cells = result.cellSpace;
            const auto &field = *fields[i];
            cells.Validate();
            field.space.Validate();
            DNDS_check_throw_info(source == mesh.CurrentNativeState(), "foreground changed during capture");
            const uint32_t body = slotInput.body;
            const auto errors = slotInput.error->Read(cells);
            const auto meshRead = mesh.AcquireRead(MeshReadRequirements::Primary());
            const auto view = meshRead.HostView();
            const auto ids = source->ReadOriginalEntityIds(EntityKind::Cell);
            result.cells.resize(size_t(cells.NumOwned()));
            if (field.columns == 4) result.numericalDistance.resize(result.cells.size());
            tSmallCoords coordinates;
            for (index row = 0; row < cells.NumOwned(); ++row)
            {
                auto &cell = result.cells[size_t(row)];
                cell.body = body;
                cell.persistentId = ids->View()(size_t(row), 0);
                cell.type = view.GetCellInfo(row).getElemType();
                const auto capability = ElementsGeometry::Capabilities(cell.type);
                DNDS_check_throw_info(capability.firstOrder && capability.nodes <= 8, "foreground capture refuses P2 or unknown elements");
                view.GetCoordsOnCell(row, coordinates);
                DNDS_check_throw_info(coordinates.cols() == capability.nodes, "foreground cell node count mismatch");
                std::copy_n(coordinates.data(), size_t(3 * capability.nodes), cell.coordinates.begin());
                const auto cone = view.CellNodes(row);
                for (int slot = 0; slot < capability.nodes; ++slot)
                {
                    const auto node = cone[slot];
                    const auto &values = field.values.at(size_t(node));
                    if (field.columns == 4)
                    {
                        DNDS_check_throw_info(std::isfinite(values[2]) && values[2] >= 0 && std::isfinite(values[3]) && values[3] >= 0,
                                              "invalid numerical wall field");
                        result.numericalDistance[row][slot] = values[2];
                        result.numericalDistance[row][slot+8] = values[3];
                    }
                    cell.distance[slot] = values[0];
                    cell.nodalError[slot] = values[1];
                }
                cell.interpolationError = errors.View()(size_t(row), 0);
                cell.Validate(mesh.dim);
            }
        } });
        return snapshots;
    }
}
