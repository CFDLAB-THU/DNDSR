#include "DistributedSizeField.hpp"

namespace DNDS::Geom::Cartesian
{
    std::vector<SizeContribution> NativeSizeContributions(UnstructuredMesh &mesh,
                                                          const EntityField<real> &ownedCellSize,
                                                          real supportPadding)
    {
        const auto cells = mesh.Entities(EntityKind::Cell);
        std::vector<SizeContribution> result;
        cells.LocalStage([&]
                         {
            DNDS_check_throw_info(std::isfinite(supportPadding) && supportPadding >= 0, "invalid size support padding");
            const auto field = ownedCellSize.Read(cells);
            const auto read = mesh.AcquireRead(MeshReadRequirements::Primary());
            const auto view = read.HostView();
            result.reserve(size_t(cells.NumOwned()));
            tSmallCoords coordinates;
            for (index row = 0; row < cells.NumOwned(); ++row)
            {
                const auto values = field.BorrowRow(size_t(row));
                DNDS_check_throw_info(values.size() == 1 && std::isfinite(values[0]) && values[0] > 0, "native size field requires one positive finite cell cap");
                view.GetCoordsOnCell(row, coordinates);
                const ElementsGeometry::P1GeometryView geometry(view.GetCellInfo(row).getElemType(), coordinates.data(), coordinates.cols());
                if (mesh.dim == 2)
                    DNDS_check_throw_info(geometry.Bounds().lower[2] == 0 && geometry.Bounds().upper[2] == 0, "2D Cartesian size support requires the XY plane");
                auto box = geometry.SweptBounds(supportPadding);
                if (mesh.dim == 2) box.lower[2] = box.upper[2] = 0;
                result.push_back({box, values[0]});
            } });
        return result;
    }
}
