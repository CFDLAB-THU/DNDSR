#include "ForegroundSnapshot.hpp"
#include "Geom/Unstructured/UnstructuredMeshState.hpp"
#include "Geom/Setup/RecordBatch.hpp"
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
        const auto cells = mesh.Entities(EntityKind::Cell), nodes = mesh.Entities(EntityKind::Node);
        const auto source = mesh.CurrentNativeState();
        auto communication = source->PreparationCommunication();
        if (!communication)
            communication = Runtime::CommunicationContext::Duplicate(mesh.mpi.comm);
        Setup::AgreeControl(communication, std::array<uint64_t, 2>{body, fieldVersion});
        cells.LocalStage([&]
                         {
            nodalDistanceAndError.Validate(nodes);
            cellInterpolationError.Validate(cells);
            const auto nodal = nodalDistanceAndError.Read(nodes);
            const auto error = cellInterpolationError.Read(cells);
            for (index row = 0; row < nodes.NumOwned(); ++row)
                DNDS_check_throw_info(nodal.View()[size_t(row)].size() == 2, "distance descriptor needs value/error columns");
            for (index row = 0; row < cells.NumOwned(); ++row)
                DNDS_check_throw_info(error.View()[size_t(row)].size() == 1, "cell interpolation error needs one column"); });
        const auto route = nodalDistanceAndError.BuildHaloRoute(nodes);
        auto binding = route.Bind(nodalDistanceAndError, nodes);
        auto operation = binding.Begin();
        operation.Wait();
        ForegroundSnapshot result{source, cells, body, fieldVersion, {}};
        cells.LocalStage([&]
                         {
            const auto meshRead = mesh.AcquireRead(MeshReadRequirements::Primary());
            const auto view = meshRead.HostView();
            const auto owned = nodalDistanceAndError.Read(nodes);
            const auto ghosts = binding.GhostValues().Read();
            const auto errors = cellInterpolationError.Read(cells);
            const auto ids = source->ReadOriginalEntityIds(EntityKind::Cell);
            result.cells.resize(size_t(cells.NumOwned()));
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
                    // EntityField defaults to unchecked rows. Match the Runtime ghost row policy.
                    const auto values = node < nodes.NumOwned()
                                            ? owned.BorrowRow<Runtime::RowLayout, Runtime::AccessBoundsChecks>(size_t(node))
                                            : ghosts.BorrowRow(size_t(node - nodes.NumOwned()));
                    DNDS_check_throw_info(values.size() == 2, "ghost distance descriptor needs value/error columns");
                    cell.distance[slot] = values[0];
                    cell.nodalError[slot] = values[1];
                }
                cell.interpolationError = errors.View()(size_t(row), 0);
                cell.Validate(mesh.dim);
            } });
        return result;
    }
}
