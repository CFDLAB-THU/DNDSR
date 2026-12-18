#include "CFV/Plans/WallDistanceSamples.hpp"
#include "CFV/Transition/DerivedDataTransfer.hpp"
#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "Geom/Boundary/PreparedBoundaryQueries.hpp"
#include "Geom/Access/MeshFacade.hpp"
#include <map>
#include "DNDS/Core/IndexBounds.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include <limits>

namespace DNDS::CFV
{
    namespace R = Runtime;
    namespace Detail
    {
        struct WallDistanceData
        {
            ssp<Geom::UnstructuredMesh> mesh;
            R::VersionStamp stamp;
            std::function<void()> validateCartesian;
            void Validate() const
            {
                if (validateCartesian)
                    validateCartesian();
                else
                    stamp.Validate();
            }
            int intOrder;
            real localMinimumCellCenter = std::numeric_limits<real>::infinity();
            real localMinimumFirstLayer = std::numeric_limits<real>::infinity();
            R::Array<real> cells, faces, mean;
            QuadratureLayout cellLayout, faceLayout;
            std::optional<R::Array<WallCellDistance>> firstLayerCells;
        };
    }
    namespace
    {
        Geom::MeshReadRequirements Requirements()
        {
            auto requirements = Geom::MeshReadRequirements::CellFlux();
            requirements.wallDistance = true;
            return requirements;
        }

        template <int dim>
        std::shared_ptr<Detail::WallDistanceData> CartesianWallSamples(
            const FiniteVolumePlan &plan, const CartesianFiniteVolumeView<dim> &metric, const WallDistanceOptions &options)
        {
            const auto communication = plan.Communication();
            const auto &mesh = metric.mesh;
            const auto topology = metric.NumericalTopology();
            auto zones = options.wallZones;
            DNDS::SortUnique(zones);
            Geom::Setup::AgreeControl(communication, nlohmann::ordered_json{
                                                         options.integrationOrder, options.minimumDistance, zones, int(options.firstLayerMethod),
                                                         options.retainFirstLayer, options.replaceFirstLayerSamples, options.centerQuadratureSamples}
                                                         .dump());
            std::vector<std::array<real, 9>> patches;
            std::vector<uint8_t> firstLayer(size_t(mesh.localCells));
            communication->LocalStage([&]
                                      {
                DNDS_check_throw_info(options.integrationOrder >= 1 && options.integrationOrder <= Geom::Elem::INT_ORDER_MAX &&
                    std::isfinite(options.minimumDistance) && options.minimumDistance >= 0,
                    "invalid Cartesian wall sampling options");
                if (options.externalPatches)
                    patches = *options.externalPatches;
                for (index cell = 0; cell < mesh.ownedCells; ++cell)
                    for (index slot = 0; slot < topology.FaceCount(cell); ++slot)
                    {
                        const auto incidence = topology.FaceInfo(cell, slot);
                        if (incidence.neighbor != UnInitIndex || !std::binary_search(zones.begin(), zones.end(), incidence.zone)) continue;
                        firstLayer[size_t(cell)] = 1;
                        std::array<Geom::tPoint, 1 << (dim - 1)> corners;
                        for (unsigned corner = 0; corner < corners.size(); ++corner)
                        {
                            Geom::Cartesian::Point<dim - 1> reference;
                            for (int axis = 0; axis < dim - 1; ++axis) reference[axis] = (corner >> axis) & 1u ? 1 : -1;
                            const auto point = mesh.FacePointInParent(incidence.face, incidence.back ? 0 : 1, reference);
                            corners[corner].setZero();
                            for (int axis = 0; axis < dim; ++axis) corners[corner][axis] = point[axis];
                        }
                        const auto append = [&](std::array<int, 3> nodes)
                        {
                            std::array<real, 9> values{};
                            for (int node = 0; node < dim; ++node)
                                for (int axis = 0; axis < 3; ++axis) values[size_t(3 * node + axis)] = corners[size_t(nodes[node])][axis];
                            patches.push_back(values);
                        };
                        if constexpr (dim == 2) append({0, 1, 0});
                        else { append({0, 1, 3}); append({0, 3, 2}); }
                    } });
            auto flags = plan.BuildField(1);
            {
                auto write = flags.Owned().Write();
                for (index cell = 0; cell < mesh.ownedCells; ++cell)
                    write.View()(cell, 0) = firstLayer[size_t(cell)];
            }
            plan.BindHalo(flags).Begin().Wait();
            {
                const auto read = flags.Ghost().Read();
                for (index cell = mesh.ownedCells; cell < mesh.localCells; ++cell)
                    firstLayer[size_t(cell)] = read.View()(cell - mesh.ownedCells, 0) != 0;
            }
            R::Array<real> coordinates(R::RowLayout::Dense(patches.size(), 3 * dim));
            {
                auto write = coordinates.Write();
                for (index row = 0; row < index(patches.size()); ++row)
                    for (int col = 0; col < 3 * dim; ++col)
                        write.View()(row, col) = patches[size_t(row)][size_t(col)];
            }
            const auto boundary = Geom::BoundaryGeometry::FromOwnedPatchUnion(dim, std::move(coordinates), communication);
            const auto queries = Geom::PreparedBoundaryQueries::Prepare(boundary, communication);
            struct Node
            {
                Geom::tPoint point;
                real radius, distance = 0;
                bool done = false;
            };
            std::map<std::array<real, 3>, index> nodeIds;
            std::vector<Node> nodes;
            std::vector<std::array<index, 1 << dim>> cellNodes(size_t(mesh.localCells));
            std::vector<std::array<index, 1 << (dim - 1)>> faceNodes(size_t(mesh.localFaces));
            const auto add = [&](const auto &point, real side)
            {
                std::array<real, 3> key{};
                for (int axis = 0; axis < dim; ++axis)
                    key[size_t(axis)] = point[axis];
                const auto [entry, inserted] = nodeIds.emplace(key, index(nodes.size()));
                if (inserted)
                    nodes.push_back({Geom::tPoint(key[0], key[1], key[2]), side});
                else
                    nodes[size_t(entry->second)].radius = std::min(nodes[size_t(entry->second)].radius, side);
                return entry->second;
            };
            communication->LocalStage([&]
                                      {
                for (index cell = 0; cell < mesh.localCells; ++cell)
                    for (unsigned corner = 0; corner < (1u << dim); ++corner)
                    {
                        Geom::Cartesian::Point<dim> reference;
                        for (int axis = 0; axis < dim; ++axis) reference[axis] = (corner >> axis) & 1u ? 1 : -1;
                        cellNodes[size_t(cell)][corner] = add(mesh.CellPoint(cell, reference), mesh.CellSide(cell));
                    }
                for (index face = 0; face < mesh.localFaces; ++face)
                    for (unsigned corner = 0; corner < (1u << (dim - 1)); ++corner)
                    {
                        Geom::Cartesian::Point<dim - 1> reference;
                        for (int axis = 0; axis < dim - 1; ++axis) reference[axis] = (corner >> axis) & 1u ? 1 : -1;
                        faceNodes[size_t(face)][corner] = add(mesh.FacePointInParent(face, 0, reference), mesh.FaceSide(face));
                    } });
            std::vector<Geom::tPoint> images{Geom::tPoint::Zero()};
            for (int axis = 0; axis < dim; ++axis)
                if (mesh.periodic.Mask() & (1u << axis))
                {
                    const auto original = images;
                    for (const auto &image : original)
                        for (int sign : {-1, 1})
                        {
                            Geom::tPoint shifted = image;
                            for (int physical = 0; physical < dim; ++physical)
                                shifted[physical] += sign * mesh.root.side * mesh.root.axes[physical][axis];
                            images.push_back(shifted);
                        }
                }
            const real maximumRadius = std::nextafter(std::sqrt(real(dim)) * mesh.root.side, std::numeric_limits<real>::infinity());
            DNDS_check_throw_info(std::isfinite(maximumRadius), "Cartesian wall search radius is unrepresentable");
            // Empty selected walls mean an unbounded wall distance, matching
            // the conventional finite far-wall sentinel without NaN/inf input.
            if (!boundary.GlobalPrimitiveCount())
                for (auto &node : nodes)
                {
                    node.distance = veryLargeReal;
                    node.done = true;
                }
            for (unsigned round = 0;; ++round)
            {
                const index pending = index(std::count_if(nodes.begin(), nodes.end(), [](const Node &node)
                                                          { return !node.done; }));
                if (!MPI::AllreduceValue<MPI::Reduction::Sum>(pending, communication->Communicator()))
                    break;
                DNDS_check_throw_info(round <= mesh.height + 2, "Cartesian wall distance expansion exceeded finite tree height");
                std::vector<Geom::BoundaryNearestQuery> requests;
                std::vector<index> owners;
                communication->LocalStage([&]
                                          {
                    for (index node = 0; node < index(nodes.size()); ++node)
                        if (!nodes[size_t(node)].done)
                        {
                            const auto &value = nodes[size_t(node)];
                            for (const auto &image : images)
                            {
                                requests.push_back({0, Geom::ElementsGeometry::GeometryPoint::FromCoordinates(value.point + image), std::min(maximumRadius, value.radius)});
                                owners.push_back(node);
                            }
                        } });
                const auto nearest = queries.NearestWithin(requests);
                communication->LocalStage([&]
                                          {
                    for (size_t row = 0; row < nearest.size(); ++row)
                        if (nearest[row])
                        {
                            const auto interval = nearest[row]->closest.Distance();
                            const real distance = interval.lower + .5 * (interval.upper - interval.lower);
                            auto &node = nodes[size_t(owners[row])];
                            node.distance = node.done ? std::min(node.distance, distance) : distance;
                            node.done = true;
                        }
                    for (auto &node : nodes)
                        if (!node.done)
                        {
                            DNDS_check_throw_info(node.radius < maximumRadius, "Cartesian wall search did not cover its selected patch union");
                            node.radius = std::min(maximumRadius, 2 * node.radius);
                        } });
            }
            auto data = std::make_shared<Detail::WallDistanceData>();
            const auto source = plan.MeshOwnerFacade();
            data->validateCartesian = [source]
            {
                source.VisitSource([](const auto &owner)
                                   {
                    if constexpr (!std::is_same_v<std::decay_t<decltype(owner)>, ssp<Geom::UnstructuredMesh>>)
                        owner.ValidateFor(owner.Mesh()); });
            };
            data->intOrder = options.integrationOrder;
            const Geom::Elem::Quadrature cellRule(Geom::Elem::Element{dim == 2 ? Geom::Elem::Quad4 : Geom::Elem::Hex8}, options.integrationOrder);
            const Geom::Elem::Quadrature faceRule(Geom::Elem::Element{dim == 2 ? Geom::Elem::Line2 : Geom::Elem::Quad4}, options.integrationOrder);
            const index nc = cellRule.GetNumPoints(), nf = faceRule.GetNumPoints();
            data->cellLayout = QuadratureLayout::Uniform(mesh.localCells, nc);
            data->faceLayout = QuadratureLayout::Uniform(mesh.localFaces, nf);
            data->cells = R::Array<real>(R::RowLayout::Dense(mesh.localCells * nc, 1));
            data->faces = R::Array<real>(R::RowLayout::Dense(mesh.localFaces * nf, 1));
            data->mean = R::Array<real>(R::RowLayout::Dense(mesh.localCells, 1));
            data->cells.SetName("CFV/wallDistance/cellQuadrature", DNDS_ALLOCATION_SITE());
            data->faces.SetName("CFV/wallDistance/faceQuadrature", DNDS_ALLOCATION_SITE());
            data->mean.SetName("CFV/wallDistance/cellMean", DNDS_ALLOCATION_SITE());
            auto cells = data->cells.Write(), faces = data->faces.Write(), means = data->mean.Write();
            std::vector<WallCellDistance> marked;
            std::vector<real> centers(size_t(mesh.localCells));
            const auto interpolate = [&](const auto &ids, const auto &reference, int dimension)
            {
                real value = 0;
                for (unsigned corner = 0; corner < ids.size(); ++corner)
                {
                    real weight = 1;
                    for (int axis = 0; axis < dimension; ++axis)
                        weight *= .5 * (1 + ((corner >> axis) & 1u ? 1 : -1) * reference[axis]);
                    value += weight * nodes[size_t(ids[corner])].distance;
                }
                return value;
            };
            for (index cell = 0; cell < mesh.localCells; ++cell)
            {
                const auto &ids = cellNodes[size_t(cell)];
                const real rawCenter = interpolate(ids, Geom::tPoint::Zero(), dim);
                const real center = centers[size_t(cell)] = std::max(options.minimumDistance, rawCenter);
                real first = center;
                if (firstLayer[size_t(cell)] && options.firstLayerMethod == FirstLayerWallDistance::HalfMaxNodal)
                {
                    first = 0;
                    for (index node : ids)
                        first = std::max(first, .5 * nodes[size_t(node)].distance);
                    first = std::max(options.minimumDistance, first);
                }
                real sum = 0;
                for (index q = 0; q < nc; ++q)
                {
                    real value = options.centerQuadratureSamples ? center : firstLayer[size_t(cell)] && options.replaceFirstLayerSamples ? first
                                                                                                                                         : std::max(options.minimumDistance, interpolate(ids, std::get<0>(cellRule.GetQuadraturePointInfo(int(q))), dim));
                    cells.View()(cell * nc + q, 0) = value;
                    sum += value;
                }
                means.View()(cell, 0) = firstLayer[size_t(cell)] && options.replaceFirstLayerSamples ? first : sum / real(nc);
                if (cell < mesh.ownedCells && topology.IsActive(cell))
                {
                    data->localMinimumCellCenter = std::min(data->localMinimumCellCenter, rawCenter);
                    if (firstLayer[size_t(cell)])
                    {
                        data->localMinimumFirstLayer = std::min(data->localMinimumFirstLayer, first);
                        if (options.retainFirstLayer)
                        {
                            DNDS_check_throw_info(first > 0, "resolved omega requires positive first-layer wall distance");
                            marked.push_back({IndexBounds::Cast<LocalIndex>(cell, "Cartesian first-layer cell"), first});
                        }
                    }
                }
            }
            for (index face = 0; face < mesh.localFaces; ++face)
            {
                const auto parents = mesh.FaceCells(face);
                const int active = topology.ActiveParentSlot(face);
                for (index q = 0; q < nf; ++q)
                {
                    real value = 0;
                    if (active >= 0)
                    {
                        const auto other = parents[1 - active];
                        value = options.centerQuadratureSamples ? (other != UnInitIndex && topology.IsActive(other) ? .5 * (centers[size_t(parents[active])] + centers[size_t(other)]) : centers[size_t(parents[active])]) : std::max(options.minimumDistance, interpolate(faceNodes[size_t(face)], std::get<0>(faceRule.GetQuadraturePointInfo(int(q))), dim - 1));
                    }
                    faces.View()(face * nf + q, 0) = value;
                }
            }
            if (options.retainFirstLayer)
            {
                data->firstLayerCells.emplace(R::RowLayout::Dense(marked.size(), 1));
                auto write = data->firstLayerCells->Write();
                for (index row = 0; row < index(marked.size()); ++row)
                    write.View()(row, 0) = marked[size_t(row)];
            }
            return data;
        }
    }
    WallDistanceSamples WallDistanceSamples::ConstructCartesian(const FiniteVolumePlan &geometry, const WallDistanceOptions &options)
    {
        DNDS_check_throw_info(geometry.IsCartesian() && geometry.Device() == R::Device::Host(), "Cartesian wall preparation requires host geometry");
        const auto read = geometry.AcquireRead();
        return read.VisitTyped([&](const auto &metric) -> WallDistanceSamples
                               {
            if constexpr (std::is_same_v<std::decay_t<decltype(metric)>, FiniteVolumeHostView>)
            {
                DNDS_check_throw_info(false, "Cartesian wall preparation received unstructured metrics");
                return WallDistanceSamples(nullptr);
            }
            else return WallDistanceSamples(CartesianWallSamples(geometry, metric, options)); });
    }
    R::ArrayPair<uint8_t> WallDistanceSamples::BuildFirstLayerMask(
        Geom::UnstructuredMesh &mesh, std::shared_ptr<R::CommunicationContext> communication,
        const std::function<bool(int)> &isWallZone)
    {
        R::ArrayPair<uint8_t> flags;
        communication->LocalStage([&]
                                  {
            auto access = mesh.AcquireRead(Geom::MeshReadRequirements::CellFlux());
            const auto view = access.HostView();
            flags.owned = R::Array<uint8_t>(R::RowLayout::Dense(view.NumCell(), 1));
            flags.ghost = R::Array<uint8_t>(R::RowLayout::Dense(view.NumCellGhost(), 1));
            auto write = flags.owned.Write();
            const auto marked = write.View<R::FixedRows<1>>();
            for (index iCell = 0; iCell < view.NumCell(); ++iCell)
            {
                const auto faces = view.CellFaces(iCell);
                marked(iCell, 0) = std::any_of(faces.begin(), faces.end(), [&](index iFace)
                                              {
                    const auto zone = view.GetFaceZone(iFace);
                    return Geom::FaceIDIsExternalBC(zone) && isWallZone(zone); });
            } });
        const auto route = mesh.Entities(Geom::EntityKind::Cell).BuildRowTransferPlan(communication);
        R::PayloadPlan(route, flags.owned.Layout(), flags.ghost.Layout(), R::ElementSchema::For<uint8_t>())
            .Bind(flags.owned, flags.ghost, R::TransferTransport::Direct,
                  {R::TransferMode::Transient, communication})
            .Begin()
            .Wait();
        return flags;
    }
    WallDistanceSamples WallDistanceSamples::Construct(ssp<Geom::UnstructuredMesh> mesh, int intOrder,
                                                       real minimumDistance,
                                                       OptionalRef<const R::ArrayPair<uint8_t>> firstLayer,
                                                       FirstLayerWallDistance method, bool retainFirstLayer, bool replaceSamples,
                                                       bool centerQuadratureSamples, const QuadratureLayout *cellLayout,
                                                       const QuadratureLayout *faceLayout,
                                                       const WallDistanceSamples *source, DerivedDataTransfer *transfer)
    {
        const auto build = [&]()
        {
            DNDS_check_throw_info(mesh && intOrder >= 1 && intOrder <= Geom::Elem::INT_ORDER_MAX &&
                                      std::isfinite(minimumDistance) && minimumDistance >= 0,
                                  "invalid wall-distance sampling setup");
            auto read = mesh->AcquireRead(Requirements());
            const auto view = read.HostView();
            std::optional<R::ArrayPair<uint8_t>::ReadLease> firstLayerRead;
            if (firstLayer)
            {
                DNDS_check_throw_info(firstLayer->owned.RowCount() == view.NumCell() &&
                                          firstLayer->ghost.RowCount() == view.NumCellGhost(),
                                      "wall-distance first-layer mask is not aligned to cell rows");
                firstLayerRead.emplace(firstLayer->Read());
            }
            using MaskView = R::PairReadView<uint8_t, R::AccessBoundsChecks, R::FixedRows<1>>;
            const MaskView selected = firstLayerRead ? firstLayerRead->View<R::FixedRows<1>>() : MaskView{};
            auto data = std::make_shared<Detail::WallDistanceData>();
            data->mesh = std::move(mesh);
            data->stamp = data->mesh->versions.Stamp(R::Change::All);
            data->intOrder = intOrder;
            std::vector<size_t> cellSizes(size_t(view.NumCellProc())), faceSizes(size_t(view.NumFaceProc()));
            for (index iCell = 0; iCell < view.NumCellProc(); ++iCell)
                cellSizes[size_t(iCell)] = Geom::Elem::Quadrature(view.GetCellElement(iCell), intOrder).GetNumPoints();
            for (index iFace = 0; iFace < view.NumFaceProc(); ++iFace)
                faceSizes[size_t(iFace)] = Geom::Elem::Quadrature(view.GetFaceElement(iFace), intOrder).GetNumPoints();
            const auto prepareLayout = [](const std::vector<size_t> &sizes, const QuadratureLayout *shared, const char *name)
            {
                if (shared)
                    return *shared;
                QuadratureLayout result(R::Array<LocalIndex>(R::RowLayout::Dense(sizes.size() + 1, 1)));
                auto write = result.Write();
                const auto offsets = write.View();
                offsets(0, 0) = 0;
                for (size_t i = 0; i < sizes.size(); ++i)
                    offsets(i + 1, 0) = IndexBounds::Add<LocalIndex>(offsets(i, 0), sizes[i], "wall quadrature prefix");
                result.SetName(name, DNDS_ALLOCATION_SITE());
                return result;
            };
            data->cellLayout = prepareLayout(cellSizes, cellLayout, "CFV/wallDistance/cellOffsets");
            data->faceLayout = prepareLayout(faceSizes, faceLayout, "CFV/wallDistance/faceOffsets");
            const auto cellOffsetsRead = data->cellLayout.Read(), faceOffsetsRead = data->faceLayout.Read();
            const auto cellOffsets = cellOffsetsRead.View(), faceOffsets = faceOffsetsRead.View();
            DNDS_check_throw_info(cellOffsets.RowCount() == view.NumCellProc() + 1 && faceOffsets.RowCount() == view.NumFaceProc() + 1,
                                  "wall sampling prefix must cover the full local parent range");
            data->cells = R::Array<real>(R::RowLayout::Dense(cellOffsets(view.NumCellProc(), 0), 1));
            data->faces = R::Array<real>(R::RowLayout::Dense(faceOffsets(view.NumFaceProc(), 0), 1));
            data->mean = R::Array<real>(R::RowLayout::Dense(view.NumCellProc(), 1));
            data->cells.SetName("CFV/wallDistance/cellQuadrature", DNDS_ALLOCATION_SITE());
            data->faces.SetName("CFV/wallDistance/faceQuadrature", DNDS_ALLOCATION_SITE());
            data->mean.SetName("CFV/wallDistance/cellMean", DNDS_ALLOCATION_SITE());
            auto cellWrite = data->cells.Write(), faceWrite = data->faces.Write(), meanWrite = data->mean.Write();
            const SampledScalarRows<real> cells{cellWrite.View().data, cellOffsets.data, view.NumCellProc(), R::Device::Host()};
            const SampledScalarRows<real> faces{faceWrite.View().data, faceOffsets.data, view.NumFaceProc(), R::Device::Host()};
            const auto mean = meanWrite.View<R::FixedRows<1>>();
            std::vector<WallCellDistance> marked;
            const auto fill = [&](const auto &nodes, Geom::Elem::Element element, auto row, OptionalRef<real> center, OptionalRef<real> firstDistance, bool evaluate = true)
            {
                // At most one element's nodal scratch; reuse the shared reference
                // shape cache rather than caching shape matrices per mesh entity.
                std::array<real, Geom::Elem::CellNumNodeMax> distances{};
                for (index iNode = 0; iNode < index(nodes.size()); ++iNode)
                {
                    const real distance = view.NodeWallDist(nodes[iNode]).norm();
                    DNDS_check_throw_info(std::isfinite(distance), "nonfinite nodal wall distance");
                    distances[size_t(iNode)] = distance;
                }
                const auto sample = [&](int order, index iPoint)
                {
                    const auto &shape = Geom::Elem::GetCachedShapeAtQuadrature(element.type, order, iPoint);
                    real distance = 0;
                    for (index iNode = 0; iNode < index(nodes.size()); ++iNode)
                        distance += shape(0, iNode) * distances[size_t(iNode)];
                    DNDS_check_throw_info(std::isfinite(distance), "nonfinite sampled wall distance");
                    return distance;
                };
                // Order-one volume quadrature uses the same reference center as
                // FiniteVolumePlan::GetCellCent, including higher-order geometry.
                if (center)
                    *center = sample(1, 0);
                const bool uniformVolume = center && centerQuadratureSamples;
                if (firstDistance)
                {
                    const real rawDistance = method == FirstLayerWallDistance::HalfMaxNodal
                                                 ? .5 * *std::max_element(distances.begin(), distances.end())
                                                 : *center;
                    const real distance = std::max(minimumDistance, rawDistance);
                    *firstDistance = distance;
                    if (replaceSamples)
                    {
                        std::fill(row.begin(), row.end(), uniformVolume ? std::max(minimumDistance, *center) : distance);
                        return distance;
                    }
                }
                if (!evaluate)
                    return real(0);
                if (uniformVolume)
                {
                    const real distance = std::max(minimumDistance, *center);
                    std::fill(row.begin(), row.end(), distance);
                    return distance;
                }
                real sum = 0;
                for (index iPoint = 0; iPoint < index(row.size()); ++iPoint)
                {
                    const real distance = center && intOrder == 1 && iPoint == 0 ? *center : sample(intOrder, iPoint);
                    row[iPoint] = std::max(minimumDistance, distance);
                    sum += row[iPoint];
                }
                return std::max(minimumDistance, sum / real(row.size()));
            };
            for (index iCell = 0; iCell < view.NumCellProc(); ++iCell)
            {
                real center = 0, firstDistance = 0;
                const bool replace = firstLayerRead && selected(iCell, 0);
                mean(iCell, 0) = fill(view.CellNodes(iCell), view.GetCellElement(iCell), cells[iCell], std::ref(center), replace ? OptionalRef<real>(firstDistance) : OptionalRef<real>{}, !source || iCell >= view.NumCell());
                if (iCell < view.NumCell())
                {
                    data->localMinimumCellCenter = std::min(data->localMinimumCellCenter, center);
                    if (replace)
                    {
                        data->localMinimumFirstLayer = std::min(data->localMinimumFirstLayer, firstDistance);
                        if (retainFirstLayer)
                        {
                            DNDS_check_throw_info(firstDistance > 0, "resolved cell omega requires positive first-layer wall distance");
                            marked.push_back({IndexBounds::Cast<LocalIndex>(iCell, "CFV first wall-layer cell", data->mesh->mpi.rank), firstDistance});
                        }
                    }
                }
            }
            for (index iFace = 0; iFace < view.NumFaceProc(); ++iFace)
            {
                auto row = faces[iFace];
                if (centerQuadratureSamples)
                {
                    const auto parents = view.FaceCells(iFace);
                    const index left = parents[0], right = parents[1];
                    // CellFlux guarantees local parents on all flux faces. Extra
                    // outer ghost faces may have a parent beyond the cell halo.
                    if (left >= 0 && (right >= 0 || right == UnInitIndex))
                    {
                        // Migrated owned cell samples are copied after this local
                        // build. Reconstruct just the center inputs here so faces
                        // never observe their still-unfilled owned payload.
                        const auto center = [&](index cell)
                        {
                            if (!source || cell >= view.NumCell())
                                return cells(cell, 0);
                            real raw = 0, first = 0;
                            const bool replace = firstLayerRead && selected(cell, 0);
                            std::array<real, 1> scratch{};
                            fill(view.CellNodes(cell), view.GetCellElement(cell), SpanView<real>(scratch.data(), 1), std::ref(raw),
                                 replace ? OptionalRef<real>(first) : OptionalRef<real>{}, false);
                            return std::max(minimumDistance, raw);
                        };
                        const real leftCenter = center(left);
                        const real distance = right == UnInitIndex ? leftCenter : .5 * leftCenter + .5 * center(right);
                        std::fill(row.begin(), row.end(), distance);
                        continue;
                    }
                }
                fill(view.FaceNodes(iFace), view.GetFaceElement(iFace), row, {}, {});
            }
            if (retainFirstLayer)
            {
                data->firstLayerCells = R::Array<WallCellDistance>(R::RowLayout::Dense(index(marked.size()), 1));
                data->firstLayerCells->SetName("CFV/wallDistance/firstLayerCells", DNDS_ALLOCATION_SITE());
                auto write = data->firstLayerCells->Write();
                const auto rows = write.View<R::FixedRows<1>>();
                for (index i = 0; i < rows.RowCount(); ++i)
                    rows(i, 0) = marked[i];
            }
            return data;
        };
        std::shared_ptr<Detail::WallDistanceData> data;
        if (!transfer)
            data = build();
        else
            transfer->Cells().Context()->LocalStage([&]
                                                    { data = build(); });
        if (source)
        {
            DNDS_check_throw_info(transfer, "wall migration needs its parent transaction");
            const auto oldOffsets = source->CellOffsets().To(R::Device::Host());
            const auto read = oldOffsets.Read();
            std::vector<index> prefix(size_t(transfer->Cells().SourceRows()) + 1);
            for (index i = 0; i < index(prefix.size()); ++i)
                prefix[i] = read.View()(i, 0);
            const auto &route = transfer->CellChildren("FV/volumeQ" + std::to_string(intOrder), std::move(prefix));
            route.Copy(source->CellValues(), data->cells, 1);
            transfer->CopyCells(source->CellMeans(), data->mean, 1, "FV/wallDistance/cellMean");
            transfer->Record("FV/wallDistance/cellSamples", IndexBounds::Multiply<uint64_t>(route.DestinationOffsets().back(), sizeof(real), "wall sample bytes"), true);
        }
        return WallDistanceSamples(std::move(data));
    }
    const R::Array<WallCellDistance> &WallDistanceSamples::FirstLayerCells() const
    {
        _data->Validate();
        return _data->firstLayerCells.value();
    }
    real WallDistanceSamples::LocalMinimumCellCenterDistance() const
    {
        _data->Validate();
        return _data->localMinimumCellCenter;
    }
    real WallDistanceSamples::LocalMinimumFirstLayerDistance() const
    {
        _data->Validate();
        return _data->localMinimumFirstLayer;
    }
    const R::Array<real> &WallDistanceSamples::CellValues() const
    {
        _data->Validate();
        return _data->cells;
    }
    const R::Array<real> &WallDistanceSamples::FaceValues() const
    {
        _data->Validate();
        return _data->faces;
    }
    const R::Array<real> &WallDistanceSamples::CellMeans() const
    {
        _data->Validate();
        return _data->mean;
    }
    const R::Array<LocalIndex> &WallDistanceSamples::CellOffsets() const { return _data->cellLayout.Offsets(); }
    const R::Array<LocalIndex> &WallDistanceSamples::FaceOffsets() const { return _data->faceLayout.Offsets(); }
    WallDistanceRead::WallDistanceRead(std::shared_ptr<const Detail::WallDistanceData> data, R::ExecutionContext context)
        : _data(std::move(data)), _mesh(_data->mesh ? std::optional<Geom::MeshReadAccess>(_data->mesh->AcquireRead(Requirements())) : std::nullopt),
          _cells(_data->cells.Read(context)), _faces(_data->faces.Read(context)), _mean(_data->mean.Read(context)),
          _cellOffsets(_data->cellLayout.IsUniform() ? std::nullopt : std::optional(_data->cellLayout.Read(context))),
          _faceOffsets(_data->faceLayout.IsUniform() ? std::nullopt : std::optional(_data->faceLayout.Read(context)))
    {
        // Pin first, then check the cache stamp: mutation cannot race this check.
        _data->Validate();
    }
    WallDistanceView WallDistanceRead::HostView() const DNDS_LIFETIME_BOUND
    {
        DNDS_check_throw_info(_data->cells.GetDevice() == R::Device::Host(), "host wall-distance view requires host placement");
        return View();
    }
    WallDistanceView WallDistanceRead::View() const DNDS_LIFETIME_BOUND
    {
        const auto cells = _cells.View(), faces = _faces.View();
        const auto rows = [](auto values, const QuadratureLayout &layout, const auto &prefix)
        {
            if (layout.IsUniform())
            {
                const auto uniform = layout.UniformView();
                return SampledScalarRows<const real>{values.data, nullptr, uniform.ParentCount(), values.device, uniform.RowSize(0)};
            }
            const auto offsets = prefix->View();
            return SampledScalarRows<const real>{values.data, offsets.data, offsets.rows - 1, values.device};
        };
        return {rows(cells, _data->cellLayout, _cellOffsets), rows(faces, _data->faceLayout, _faceOffsets), _mean.View<R::FixedRows<1>>()};
    }
    WallDistanceRead WallDistanceSamples::AcquireRead(R::ExecutionContext context) const { return WallDistanceRead(_data, context); }
    R::Device WallDistanceSamples::Device() const { return _data->cells.GetDevice(); }
    WallDistanceSamples WallDistanceSamples::Placed(R::Device device, R::ExecutionContext context,
                                                    const QuadratureLayout *cellLayout, const QuadratureLayout *faceLayout) const
    {
        const auto guard = _data->mesh ? std::optional<Geom::MeshReadAccess>(_data->mesh->AcquireRead(Requirements())) : std::nullopt;
        _data->Validate();
        if (device == Device())
            return *this;
        auto copy = std::make_shared<Detail::WallDistanceData>(*_data);
        copy->cells = _data->cells.To(device, context);
        copy->faces = _data->faces.To(device, context);
        copy->cellLayout = cellLayout ? *cellLayout : _data->cellLayout.To(device, context);
        copy->faceLayout = faceLayout ? *faceLayout : _data->faceLayout.To(device, context);
        if (_data->firstLayerCells)
            copy->firstLayerCells = _data->firstLayerCells->To(device, context);
        copy->mean = _data->mean.To(device, context);
        return WallDistanceSamples(std::move(copy));
    }
    int WallDistanceSamples::IntegrationOrder() const { return _data->intOrder; }
}
