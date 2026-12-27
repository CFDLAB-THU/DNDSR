#include "MaterialSizing.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"

namespace DNDS::Geom::Cartesian
{
    SizeContribution P1SizeContribution(const ElementsGeometry::P1GeometryView &geometry,
                                        const MeshSizeSource &source, std::optional<real> size)
    {
        DNDS_check_throw_info(std::isfinite(source.multiplier) && source.multiplier > 0 &&
                                  std::isfinite(source.padding) && source.padding >= 0,
                              "invalid size multiplier or padding");
        const real cap = source.multiplier * (size ? *size : geometry.Diameter().upper);
        DNDS_check_throw_info(std::isfinite(cap) && cap > 0, "invalid P1 cell size");
        auto box = ElementsGeometry::PosedGeometryView(geometry, source.pose).Bounds();
        const bool planar = geometry.GetCapabilities().dimension == 2;
        DNDS_check_throw_info(!planar || (box.lower[2] == 0 && box.upper[2] == 0), "2D Cartesian size support requires the XY plane");
        box = box.Expanded(source.padding);
        if (planar)
            box.lower[2] = box.upper[2] = 0;
        return {box, cap};
    }

    DNDS_LOCAL_OPERATOR void AppendLocalSizeContributions(std::vector<SizeContribution> &owned, UnstructuredMesh &mesh,
                                                          const MeshSizeSource &source)
    {
        const auto cells = mesh.Entities(EntityKind::Cell);
        DNDS_check_throw_info(std::isfinite(source.padding) && source.padding >= 0 &&
                                  std::isfinite(source.multiplier) && source.multiplier > 0,
                              "invalid native sizing controls");
        const auto field = source.cellSize ? std::make_optional(source.cellSize->Read(cells)) : std::nullopt;
        const auto read = mesh.AcquireRead(MeshReadRequirements::Primary());
        const auto view = read.HostView();
        owned.reserve(owned.size() + size_t(cells.NumOwned()));
        tSmallCoords coordinates;
        for (index row = 0; row < cells.NumOwned(); ++row)
        {
            std::optional<real> size;
            if (field)
            {
                const auto values = field->BorrowRow(size_t(row));
                DNDS_check_throw_info(values.size() == 1, "native sizing requires a scalar cell field");
                size = values[0];
            }
            view.GetCoordsOnCell(row, coordinates);
            const ElementsGeometry::P1GeometryView geometry(view.GetCellInfo(row).getElemType(), coordinates.data(), coordinates.cols());
            owned.push_back(P1SizeContribution(geometry, source, size));
            owned.back().persistentCell = mesh.OriginalEntityId(EntityKind::Cell, row);
        }
    }

    void AppendNativeSizeContributions(std::vector<SizeContribution> &owned, UnstructuredMesh &mesh,
                                       const MeshSizeSource &source)
    {
        mesh.Entities(EntityKind::Cell).LocalStage([&]
                                                   { AppendLocalSizeContributions(owned, mesh, source); });
    }

    std::vector<SizeContribution> NativeSizeContributions(UnstructuredMesh &mesh,
                                                          const EntityField<real> &ownedCellSize,
                                                          real supportPadding)
    {
        std::vector<SizeContribution> result;
        AppendNativeSizeContributions(result, mesh, {{}, 1, supportPadding, &ownedCellSize});
        return result;
    }
}
