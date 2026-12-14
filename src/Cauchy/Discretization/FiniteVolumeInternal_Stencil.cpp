#include "Cauchy/Discretization/FiniteVolumeInternal.hpp"
#include "ImmersedWall.hpp"
#include "DNDS/Core/Algorithm.hpp"
#include "DNDS/Core/IndexBounds.hpp"
#include "Cauchy/Config/LinearProvider.hpp"
#include "DNDS/Core/OMP.hpp"

namespace DNDS::Cauchy
{
    void FiniteVolume::Data::BuildStencil()
    {
        namespace R = Runtime;
        const MPIInfo mpi(metrics.Communicator());
        DNDS_check_throw_info(settings.immersedWall.enabled == bool(geometry.Immersed()),
                              "immersed wall must be prepared through Simulation");
        std::optional<CFV::FiniteVolumeTopologyRead> topologyRead;
        if (!metrics.IsCartesian())
            topologyRead.emplace(metrics.AcquireTopologyRead());
        const auto metricRead = metrics.AcquireRead();
        std::optional<Geom::TreeOverset::ActiveCellFaces::Read> active;
        if (geometry.Activity())
            active.emplace(geometry.Activity()->AcquireRead());
        const auto *eligible = metrics.OversetRows();
        const auto &coreCells = eligible ? eligible->core : partition.Core();
        const auto activeView = active ? active->HostView() : Geom::TreeOverset::ActiveCellFacesView{};
        std::set<int> localZones;
        const auto build = [&](const auto &topology, const auto &metric)
        {
            const index owned = metrics.NumCell(), faces = metrics.NumFaceProc();
            IndexBounds::Cast<LocalIndex>(faces, "Cauchy local face slots", mpi.rank);
            IndexBounds::Cast<LocalIndex>(metrics.NumCellProc(), "Cauchy local cell slots", mpi.rank);
            IndexBounds::Cast<LocalIndex>(metric.FaceQuadratureBegin(faces), "Cauchy local face quadrature rows", mpi.rank);
            std::vector<index> activeFaces, coreFaces, dependentFaces, rhsCore, rhsDependent,
                independentFaces, interfaceFaces, independentCells, interfaceCells;
            if (!metrics.IsCartesian())
                stencil.incidenceOffsets = metrics.CellFaceOffsets();
            else
            {
                stencil.incidenceOffsets = R::Array<CFV::LocalIndex>(R::RowLayout::Dense(owned + 1, 1));
                auto write = stencil.incidenceOffsets.Write();
                OMP::ExclusivePrefixRows<CFV::LocalIndex>(owned, [&](index cell) -> index
                                                          { return topology.CellFaces(cell).size(); }, [&](index row, index value)
                                                          { write.View()(row, 0) = value; }, "Cauchy numerical incidences");
                stencil.incidenceOffsets.SetName("Cauchy/stencil/incidenceOffsets", DNDS_ALLOCATION_SITE());
            }
            const auto incidenceRead = stencil.incidenceOffsets.Read();
            const auto incidence = incidenceRead.View<R::FixedRows<1>>();
            const auto *offsets = incidence.data;
            std::vector<index> cellAuxiliary;
            std::vector<BoundaryFaceRange> boundaryRanges;
            std::set<int> mirrorZones;

            metrics.Communication()->LocalStage([&]
                                                {
            for (const auto &[zone, condition] : settings.boundaries)
            {
                zoneIds.push_back(std::stoi(zone));
                hasInterfaces = hasInterfaces || condition.kind == "interface";
                if (settings.numerics.wbapMirrorBoundaries.Selected(zone, condition.kind)) mirrorZones.insert(std::stoi(zone));
            }
            DNDS::SortUnique(zoneIds);
            const auto interiorSlot = IndexBounds::Cast<std::int32_t>(zoneIds.size(), "Cauchy condition table", mpi.rank);
            for (std::int32_t i = 0; i < interiorSlot; ++i)
            {
                zoneSlots.emplace(zoneIds[i], i);
                boundaryConditions.push_back(boundary.At(zoneIds[i]));
                if (geometry.Immersed() && zoneIds[i] == geometry.Immersed()->surface.Zone())
                    boundaryConditions.back().immersed = true;
            }
            boundaryConditions.emplace_back();
            for (index iCell = 0; iCell < owned; ++iCell)
                maximumGradientPoints = std::max(maximumGradientPoints, index(topology.CellFaces(iCell).size()));
            // Prefixes and boundary numbering stay in canonical cell order.
            // Every worker owns one preallocated incidence range; no concurrent
            // append, Array lease acquisition or MPI occurs in the fill.
            activeFaces.resize(size_t(offsets[owned]));
            OMP::ForRows(0, owned, [&](index iCell)
            {
                const auto row = topology.CellFaces(iCell);
                std::copy(row.begin(), row.end(), activeFaces.begin() + offsets[iCell]);
            });
            DNDS::SortUnique(activeFaces);
            stencil.routing = R::Array<FaceRouting>(R::RowLayout::Dense(faces, 1));
            stencil.columns = R::Array<LocalIndex>(R::RowLayout::Dense(faces, 2));
            stencil.mirrorBarthBounds = settings.numerics.P1Limiter() == "WBAP_Barth";
            stencil.quadratureBoundaryValues = settings.numerics.reconstruction == "variational";
            stencil.routing.SetName("Cauchy/stencil/faceRouting", DNDS_ALLOCATION_SITE());
            stencil.columns.SetName("Cauchy/stencil/jacobianColumns", DNDS_ALLOCATION_SITE());
            auto routingWrite = stencil.routing.Write();
            auto columnWrite = stencil.columns.Write();
            const auto routing = routingWrite.View<R::FixedRows<1>>();
            const auto slots = columnWrite.View<R::FixedRows<2>>();
            OMP::ForRows(0, faces, [&](index iFace)
            {
                routing(iFace, 0) = FaceRouting{};
                routing(iFace, 0).zoneSlot = interiorSlot;
                slots(iFace, 0) = slots(iFace, 1) = FaceRouting::Absent;
            });
            for (index cell = 0; cell < owned; ++cell)
            {
                const auto row = topology.CellFaces(cell);
                for (rowsize slot = 0; slot < rowsize(row.size()); ++slot)
                {
                    const auto face = row[slot];
                    if (topology.CellFaceOther(cell, face, slot) != UnInitIndex) continue;
                    auto &route = routing(face, 0);
                    if constexpr (std::is_same_v<std::decay_t<decltype(topology)>, Geom::CellFaceIncidenceView>)
                        route.zone = topology.GetFaceZone(face);
                    else route.zone = topology.Incidence(cell, slot).zone;
                    if (active && activeView.CellFaces(cell)[slot].kind == Geom::TreeOverset::ActiveFaceKind::OversetHole)
                        route.internalInterfaceSide = topology.CellIsFaceBack(cell, face, slot) ? 0 : 1;
                    route.zoneSlot = zoneSlots.at(route.zone);
                    localZones.insert(route.zone);
                    route.mirror = mirrorZones.count(route.zone) != 0;
                }
            }
            rhsPeriodic = false;
            if constexpr (std::is_same_v<std::decay_t<decltype(metric)>, CFV::FiniteVolumeHostView>)
                rhsPeriodic = metric.periodic.codes.RowCount() != 0;
            for (index iAux = 0; iAux < index(activeFaces.size()); ++iAux)
            {
                const index iFace = activeFaces[iAux];
                const int points = IndexBounds::Cast<int>(metric.FaceQuadratureEnd(iFace) - metric.FaceQuadratureBegin(iFace), "Cauchy quadrature points per face", mpi.rank);
                if (iAux == 0)
                    rhsUniformFacePoints = points;
                else if (rhsUniformFacePoints != points)
                    rhsUniformFacePoints = 0;
                const auto parents = topology.FaceCells(iFace);
                DNDS_check_throw_info((parents[0] == UnInitIndex || (parents[0] >= 0 && parents[0] < metrics.NumCellProc())) &&
                                      (parents[1] == UnInitIndex || (parents[1] >= 0 && parents[1] < metrics.NumCellProc())),
                                      "canonical face parents require complete local input closure");
                auto &route = routing(iFace, 0);
                route.auxiliaryFace = static_cast<LocalIndex>(iAux);
                const bool core = (parents[0] == UnInitIndex || parents[0] < owned) && (parents[1] == UnInitIndex || parents[1] < owned);
                (core ? coreFaces : dependentFaces).push_back(iAux);
                hasRotatedFrames = hasRotatedFrames || metric.periodic.Rotates(iFace);
            }
            std::vector<std::vector<index>> columns(static_cast<size_t>(owned));
            OMP::ForSetupRows(0, owned, [&](index iCell)
            {
                auto &row = columns[iCell];
                const auto cellFaces = topology.CellFaces(iCell);
                for (rowsize slot = 0; slot < rowsize(cellFaces.size()); ++slot)
                {
                    const auto other = topology.CellFaceOther(iCell, cellFaces[slot], slot);
                    if (other != UnInitIndex && other != iCell)
                        row.push_back(other);
                }
                DNDS::SortUnique(row);
                for (rowsize slot = 0; slot < rowsize(cellFaces.size()); ++slot)
                {
                    const auto iFace = cellFaces[slot];
                    const int side = topology.CellIsFaceBack(iCell, iFace, slot) ? 0 : 1;
                    const auto other = topology.CellFaceOther(iCell, iFace, slot);
                    if (other != UnInitIndex && other != iCell)
                        slots(iFace, side) = DNDS::CheckedLowerBoundRow(row, other, "stencil face neighbor missing from Jacobian row");
                }
            });
            jacobianColumns = std::make_shared<LinearPatternStorage>(columns,
                std::vector<index>{}, std::vector<index>{}, std::vector<index>{}, std::vector<index>{},
                ResolveLinearIndices(settings.implicit.linear.matrixStorage.indices));
            boundaryLayout = std::make_shared<Detail::BoundaryPointLayout>();
            boundaryLayout->geometry = geometry;
            boundaryLayout->integrationOrder = settings.numerics.RHSIntegrationOrder();
            boundaryLayout->meanIntegrationOrder = settings.numerics.cfv.intOrder;
            boundaryLayout->axisymmetric = metrics.Axisymmetric();
            cellAuxiliary.resize(size_t(offsets[owned]));
            OMP::ForSetupRows(0, owned, [&](index iCell)
            {
                const auto cellFaces = topology.CellFaces(iCell);
                auto begin = cellAuxiliary.begin() + offsets[iCell];
                for (rowsize slot = 0; slot < rowsize(cellFaces.size()); ++slot)
                    begin[slot] = routing(cellFaces[slot], 0).auxiliaryFace;
                std::sort(begin, cellAuxiliary.begin() + offsets[iCell + 1]);
            });
            // Stable boundary IDs are a controller publication, independent
            // of worker completion order and identical at OMP=1.
            for (index boundaryRow = 0; boundaryRow < gradient.NumBoundaryQuadrature(); ++boundaryRow)
            {
                    const auto receiver = gradient.GetBoundaryQuadrature(boundaryRow);
                    const index iCell = receiver.cell, iFace = receiver.face;
                    auto &route = routing(iFace, 0);
                    const auto &condition = boundaryConditions[route.zoneSlot];
                    const bool interface = condition.kind == BoundaryKind::Interface;
                    const index count = stencil.quadratureBoundaryValues ? metric.FaceQuadratureEnd(iFace) - metric.FaceQuadratureBegin(iFace) : 0;
                    route.boundaryFace = static_cast<LocalIndex>(boundaryRanges.size());
                    route.boundaryBegin = stencil.quadratureBoundaryValues ? static_cast<LocalIndex>(boundaryLayout->quadratureRows) : FaceRouting::Absent;
                    boundaryRanges.push_back({static_cast<LocalIndex>(iFace), static_cast<LocalIndex>(boundaryLayout->quadratureRows),
                                              static_cast<LocalIndex>(count), interface, static_cast<LocalIndex>(iCell), route.zone});
                    const index begin = metric.FaceQuadratureBegin(iFace), end = metric.FaceQuadratureEnd(iFace);
                    const auto normal = receiver.normal;
                    real area = 0;
                    for (index iPoint = begin; iPoint < end; ++iPoint)
                        area += metric.GetFaceWeight(iPoint);
                    boundaryOutputRows.push_back({static_cast<LocalIndex>(iFace), static_cast<LocalIndex>(iCell), route.auxiliaryFace, count ? route.boundaryBegin : route.boundaryFace,
                                                  static_cast<LocalIndex>(begin), static_cast<LocalIndex>(end - begin), {normal[0], normal[1], normal[2]}, area,
                                                  route.zone, !stencil.quadratureBoundaryValues});
                    boundaryLayout->quadratureRows = IndexBounds::Add<LocalIndex>(boundaryLayout->quadratureRows, count, "Cauchy boundary quadrature rows", mpi.rank);
                    hasLocalInterfaceRows = hasLocalInterfaceRows || interface;
            }
            DNDS_check_throw_info(index(boundaryRanges.size()) == gradient.NumBoundaryQuadrature(),
                                  "gradient boundary-center row count differs from canonical boundary faces");
            for (index iBoundary = 0; iBoundary < index(boundaryRanges.size()); ++iBoundary)
                DNDS_check_throw_info(gradient.GetBoundaryQuadrature(iBoundary).face == boundaryRanges[iBoundary].face,
                                      "gradient boundary centers have a different order");
            boundaryLayout->faces = R::Array<BoundaryFaceRange>(R::RowLayout::Dense(index(boundaryRanges.size()), 1));
            {
                auto write = boundaryLayout->faces.Write();
                const auto values = write.View<R::FixedRows<1>>();
                OMP::ForRows(0, index(boundaryRanges.size()), [&](index iBoundary)
                { values(iBoundary, 0) = boundaryRanges[iBoundary]; });
            }
            boundaryLayout->faces.SetName("Cauchy/boundary/faceRanges", DNDS_ALLOCATION_SITE());
            const auto isInterface = [&](index iAux)
            {
                const auto &route = routing(activeFaces[iAux], 0);
                return route.boundaryFace != FaceRouting::Absent && boundaryRanges[route.boundaryFace].interface;
            };
            for (auto iAux : coreFaces)
                (isInterface(iAux) ? interfaceFaces : independentFaces).push_back(iAux);
            for (auto iCell : coreCells)
            {
                bool interface = false;
                for (index entry = offsets[iCell]; entry < offsets[iCell + 1]; ++entry)
                {
                    const auto iAux = cellAuxiliary[entry];
                    const auto parents = topology.FaceCells(activeFaces[iAux]);
                    DNDS_check_throw_info(parents[0] < owned && (parents[1] == UnInitIndex || parents[1] < owned),
                                          "core auxiliary work depends on a ghost input");
                    interface = interface || isInterface(iAux);
                }
                (interface ? interfaceCells : independentCells).push_back(iCell);
            }
            const auto collectFaces = [&](const auto &cells, auto &output)
            {
                for (auto iCell : cells)
                    output.insert(output.end(), cellAuxiliary.begin() + offsets[iCell], cellAuxiliary.begin() + offsets[iCell + 1]);
                std::sort(output.begin(), output.end());
                output.erase(std::unique(output.begin(), output.end()), output.end());
            };
            collectFaces(coreCells, rhsCore);
            collectFaces(partition.HaloDependent(), rhsDependent);
            stencil.rhsRegions = {R::RowSelectionShape::FromIndices(coreCells, owned),
                                 R::RowSelectionShape::FromIndices(partition.HaloDependent(), owned),
                                 R::RowSelectionShape::FromIndices(rhsCore, index(activeFaces.size())),
                                 R::RowSelectionShape::FromIndices(rhsDependent, index(activeFaces.size()))};
            const auto setAuxiliaryRegion = [&](AuxiliaryRegion region, const auto &faces, const auto &cells)
            {
                stencil.auxiliaryRegions[size_t(region)] = {
                    R::RowSelectionShape::FromIndices(faces, index(activeFaces.size())),
                    R::RowSelectionShape::FromIndices(cells, owned)};
            };
            setAuxiliaryRegion(AuxiliaryRegion::Independent, independentFaces, independentCells);
            setAuxiliaryRegion(AuxiliaryRegion::Core, coreFaces, coreCells);
            setAuxiliaryRegion(AuxiliaryRegion::InterfaceCore, interfaceFaces, interfaceCells);
            setAuxiliaryRegion(AuxiliaryRegion::Dependent, dependentFaces, partition.HaloDependent());
            IndexBounds::Cast<LocalIndex>(offsets[owned], "Cauchy cell-face incidence offsets", mpi.rank);
            // The row spaces for all selections were bounded above.
            const auto publish = [](const auto &values, auto &array, const char *name)
            {
                array = R::Array<LocalIndex>(R::RowLayout::Dense(index(values.size()), 1));
                auto write = array.Write();
                const auto output = write.View();
                OMP::ForRows(0, index(values.size()), [&](index iRow)
                { output(iRow, 0) = values[iRow]; });
                array.SetName(std::string("Cauchy/stencil/") + name, DNDS_ALLOCATION_SITE());
            };
            stencil.incidenceCount = offsets[owned];
            publish(activeFaces, stencil.stencilFaces, "activeFaces");
            publish(coreFaces, stencil.auxiliaryCoreFaces, "auxiliaryCoreFaces");
            publish(dependentFaces, stencil.auxiliaryDependentFaces, "auxiliaryDependentFaces");
            publish(rhsCore, stencil.rhsCoreFaces, "rhsCoreFaces");
            publish(rhsDependent, stencil.rhsDependentFaces, "rhsDependentFaces");
            publish(cellAuxiliary, stencil.auxiliaryCellFaces, "auxiliaryCellFaces");
            if (eligible && !eligible->inactive.empty())
            {
                stencil.rhsRegions.allCells = eligible->allShape;
                if (eligible->allShape.form == R::RowSelectionForm::IndexList)
                    publish(eligible->all,stencil.allCells,"activeCells");
                publish(eligible->inactive,stencil.inactiveCells,"inactiveCells");
            }
            publish(coreCells, stencil.coreCells, "coreCells");
            publish(partition.HaloDependent(), stencil.dependentCells, "dependentCells");
            publish(independentFaces, stencil.auxiliaryInterfaceIndependentFaces, "auxiliaryInterfaceIndependentFaces");
            publish(interfaceFaces, stencil.auxiliaryInterfaceFaces, "auxiliaryInterfaceFaces");
            publish(independentCells, stencil.interfaceIndependentCells, "interfaceIndependentCells");
            publish(interfaceCells, stencil.interfaceCoreCells, "interfaceCoreCells");
            boundaryZones.assign(localZones.begin(), localZones.end()); });
        };
        metricRead.VisitTyped([&](const auto &metric)
                              {
            using Metric = std::decay_t<decltype(metric)>;
            if constexpr (std::is_same_v<Metric, CFV::FiniteVolumeHostView>) build(topologyRead->View(), metric);
            else
            {
                constexpr int dim = std::is_same_v<Metric, CFV::CartesianFiniteVolumeView<2>> ? 2 : 3;
                build(CartesianStencilTopologyView<dim>{metric.NumericalTopology()}, CartesianStencilMetricView<dim>::From(metric));
            } });
        std::vector<int> zones(localZones.begin(), localZones.end()), counts(mpi.size), starts(counts.size() + 1, 0);
        const int localCount = IndexBounds::Cast<int>(zones.size(), "Cauchy MPI zone count", mpi.rank);
        MPI_Allgather(&localCount, 1, MPI_INT, counts.data(), 1, MPI_INT, metrics.Communicator());
        for (index i = 0; i < index(counts.size()); ++i)
            starts[i + 1] = IndexBounds::Add<int>(starts[i], counts[i], "Cauchy MPI zone displacements", mpi.rank);
        std::vector<int> global(size_t(starts.back()));
        MPI_Allgatherv(zones.data(), localCount, MPI_INT, global.data(), counts.data(), starts.data(), MPI_INT, metrics.Communicator());
        // A settled hole may remove every occurrence of a configured wall or far zone.
        if (geometry.Activity())
        {
            for (const int zone : global)
                boundary.At(zone);
        }
        else
            boundary.ValidateUsed(std::set<int>(global.begin(), global.end()));
        hasPressureBoundary = std::any_of(global.begin(), global.end(), [&](int zone)
                                          {
            const auto kind = boundary.At(zone).kind;
            return kind == BoundaryKind::PressureOutlet || kind == BoundaryKind::Farfield; });
    }
}
