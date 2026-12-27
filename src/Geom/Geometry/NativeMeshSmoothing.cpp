#include "Geom/Geometry/NativeMeshSmoothing.hpp"
#include "Geom/Geometry/NativeMeshSmoothingMath.hpp"
#include "Geom/Transition/NativeMeshAssembler.hpp"
#include "Geom/Connectivity/AdjacencyRegistry.hpp"
#include "Geom/Geometry/SmoothingKrylov.hpp"
#include "Geom/Setup/GhostRows.hpp"
#include "Geom/Setup/MeshCounts.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "Geom/Spatial/PointCloud.hpp"
#include "DNDS/Runtime/Array/RowBuilder.hpp"
#include "DNDS/Core/OMP.hpp"
#include <nanoflann.hpp>
#include <set>
#include <sstream>

namespace DNDS::Geom
{
    namespace
    {

        using Method = NativeMeshSmoothing::Method;
        using Context = NativeMeshSmoothing::Context;
        using Registry = AdjacencyRegistry;
        using Payloads = Setup::PayloadRound<real, uint8_t, ElemInfo, NodePeriodicBits>;
        template <class T>
        using Columns = std::vector<Setup::PartitionColumn<T>>;
        using Fields = std::tuple<Columns<real>, Columns<uint8_t>, Columns<ElemInfo>, Columns<NodePeriodicBits>>;

        Context OneMesh(const MPIInfo &mpi, const std::shared_ptr<const UnstructuredMeshState> &source)
        {
            // Enter on the supplied communicator even when just one rank
            // has an invalid source. MeshGroup checks membership before use.
            const auto context = source ? source->PreparationCommunication() : nullptr;
            return Runtime::CommunicationContext::Duplicate(mpi.comm, !context || context->ChecksCollectivePreflight());
        }

        DNDS_LOCAL_OPERATOR std::string DescribeSmoothing(const NativeSmoothingOptions &options, bool checked)
        {
            DNDS_check_throw_info(options.nSearch > 0 && options.nIter >= 0 &&
                                      std::isfinite(options.RBFRadius) && options.RBFRadius > 0 &&
                                      std::isfinite(options.RBFPower) && options.RBFPower > 0 &&
                                      std::isfinite(options.MaxIncludedAngle) && options.MaxIncludedAngle >= 0 &&
                                      options.MaxIncludedAngle <= 90 && options.kernel >= RBF::Distance && options.kernel <= RBF::CPC0,
                                  "invalid native smoothing options");
            std::ostringstream out;
            out << checked << '/' << std::hexfloat << options.RBFRadius << ';'
                << options.RBFPower << ';' << options.MaxIncludedAngle << ';' << options.refDWall << ';'
                << options.nSearch << ';' << options.nIter << ';' << int(options.kernel);
            return out.str();
        }

        // Unlike a cell-centered reconstruction closure, this stencil starts
        // at owned nodes. An isolated node owner can require remote parents
        // even when it has no owned cells or faces.
        struct SmoothingClosure
        {
            EntityKind parent;
            std::string inventory;
            NativeOwnedMeshData owned;
            Registry registry;
            std::optional<MeshAdjacencyRead> cone;
            std::optional<CompiledGhostTree> tree;
            AdjacencyGhostPublication publication;
            Runtime::ArrayPair<real> coordinates;
            Runtime::ArrayPair<ElemInfo> metadata;
            std::optional<Runtime::ArrayPair<NodePeriodicBits>> images;
            std::vector<Setup::GhostRows> routes;

            SmoothingClosure(const UnstructuredMeshState &source, const MPIInfo &mpi, EntityKind kind)
                : parent(kind), owned(NativeMeshAssembler::CaptureLocal(source, mpi, inventory)), registry(mpi)
            {
                const bool faces = parent == EntityKind::Face;
                if (faces)
                    source.CheckRequirements(MeshReadRequirements::CellFlux());
                const auto &rows = owned.relations[size_t(faces ? MeshRelation::FaceNodes : MeshRelation::CellNodes)];
                DNDS_check_throw_info((owned.dimension == 2 || owned.dimension == 3) && rows && owned.coords &&
                                          (faces ? owned.faceInfo : owned.cellInfo) &&
                                          (!owned.periodic || (faces ? owned.faceNodesPbi : owned.cellNodesPbi)),
                                      "missing native smoothing topology or companions");
                cone.emplace(MeshAdjacency(faces ? Adj::Face2Node : Adj::Cell2Node, owned.spaces.at(parent),
                                           owned.spaces.at(EntityKind::Node), *rows)
                                 .Read());
            }

            DNDS_LOCAL_OPERATOR void Compile(const MeshAdjacency &support)
            {
                const auto kind = parent == EntityKind::Face ? Adj::Face2Node : Adj::Cell2Node;
                registry.Register(std::move(*cone));
                registry.Register(support.Read());
                GhostSpec spec{{{EntityKind::Node, {support.Kind()}, parent},
                                {EntityKind::Node, {support.Kind(), kind}, EntityKind::Node}}};
                tree.emplace(CompiledGhostTree::compile(spec));
            }
            DNDS_LOCAL_OPERATOR void PrepareFields(Fields &payloads)
            {
                const bool faces = parent == EntityKind::Face;
                const auto &route = routes.at(size_t(parent));
                routes.at(size_t(EntityKind::Node)).Append(coordinates, *owned.coords, payloads);
                route.Append(metadata, *(faces ? owned.faceInfo : owned.cellInfo), payloads);
                if (owned.periodic)
                    route.Append(images.emplace(), *(faces ? owned.faceNodesPbi : owned.cellNodesPbi), payloads);
            }
        };

        template <class Lane>
        void BuildSmoothingClosure(Setup::MeshGroup<Lane> &batch)
        {
            const auto &control = batch.control;
            std::vector<std::optional<Registry::InverseInput>> requests;
            MPI::LocalStage(control, [&]
                            {
                requests.resize(batch.slots.size());
                for (Lane &lane : batch.members)
                    requests[lane.slot].emplace(Registry::InverseInput{*lane.closure.cone,lane.mpi}); });
            auto supports = Registry::InverseBatch(control, batch.Context(), requests);
            std::vector<std::optional<Registry::TraversalInput>> traversals;
            MPI::LocalStage(control, [&]
                            {
                traversals.resize(batch.slots.size());
                for (Lane &lane : batch.members)
                {
                    auto &c = lane.closure;
                    c.Compile(supports.at(lane.slot).value());
                    traversals[lane.slot].emplace(Registry::TraversalInput{c.registry,*c.tree});
                } });
            auto discovery = Registry::EvaluateBatch(control, batch.Context(), traversals);
            std::vector<std::optional<Registry::PublicationInput>> publications;
            MPI::LocalStage(control, [&]
                            {
                publications.resize(batch.slots.size());
                for (Lane &lane : batch.members)
                    publications[lane.slot].emplace(Registry::PublicationInput{lane.closure.registry,discovery[lane.slot],
                                                                             {},std::ref(lane.closure.routes)}); });
            auto ready = Registry::PublishBatch(control, batch.Context(), publications);
            MPI::LocalStage(control, [&]
                            {
                for (Lane &lane : batch.members)
                {
                    lane.closure.publication = std::move(ready[lane.slot]);
                    lane.closure.PrepareFields(lane.payloads);
                } });
            auto pending = Payloads::Submit(batch);
            pending.Wait();
            for (Lane &lane : batch.members)
                lane.payloads = {};
        }

        // Publish to the original halo, which can differ from the temporary
        // node star. Ghost numbering is sorted by global rank-offset index.
        template <class Lane>
        void PrepareSourceRoutes(Setup::MeshGroup<Lane> &batch)
        {
            MPI::LocalStage(batch.control, [&]
                            {
                for (Lane &lane : batch.members)
                {
                    const auto &nodes = lane.sourceNodes;
                    const auto read = nodes.ReadNumbering();
                    std::vector<index> globals;
                    globals.reserve(size_t(nodes.NumGhost()));
                    for (index i=nodes.NumOwned(); i<nodes.NumLocal(); ++i)
                        globals.push_back(read.LocalToGlobal(i));
                    lane.sourceRoute.Request(nodes,globals,lane.mpi.size,0,lane.outgoing);
                } });
            auto exchange = Setup::MeshRecords<Lane>::Submit(batch);
            exchange.Wait();
            MPI::LocalStage(batch.control, [&]
                            {
                for (Lane &lane : batch.members)
                {
                    std::vector<Setup::GhostRows> routes(1);
                    routes.front()=std::move(lane.sourceRoute);
                    Setup::GhostRows::Resolve(routes,lane.received);
                    lane.sourceRoute=std::move(routes.front());
                    lane.received.clear();
                } });
        }

        struct BoundaryLane : Setup::MeshMember
        {
            const NativeMeshSmoothing::BoundaryInput &input;
            SmoothingClosure closure;
            std::vector<uint8_t> selectedFaces, relevant;

            Runtime::Array<real> normalRows, ownedDisplacement;
            Runtime::Array<uint8_t> ownedRoles;
            Runtime::ArrayPair<real> normals, displacement;
            Runtime::ArrayPair<uint8_t> roles;
            index moved = 0;
            Setup::GhostRows sourceRoute;
            EntitySpace sourceNodes;
            const bool checked;
            std::vector<Setup::MeshRecord> outgoing, received;
            Fields payloads;

            static const UnstructuredMeshState &CheckedSource(const NativeMeshSmoothing::BoundaryInput &value)
            {
                DNDS_check_throw_info(value.source, "native smoothing requires a source");
                return *value.source;
            }
            explicit BoundaryLane(const NativeMeshSmoothing::BoundaryInput &value)
                : Setup::MeshMember(value.mpi), input(value), closure(CheckedSource(value), value.mpi, EntityKind::Face), sourceNodes(CheckedSource(value).Entities(EntityKind::Node)),
                  checked(!value.source->PreparationCommunication() || value.source->PreparationCommunication()->ChecksCollectivePreflight()) {}
            DNDS_LOCAL_OPERATOR std::string Describe() { return DescribeSmoothing(input.options, checked) + "/" + closure.inventory; }

            DNDS_LOCAL_OPERATOR tSmallCoords Physical(index face, const MeshAdjacencyRead &faceNodes, const EntitySpace::NumberingRead &nodes,
                                                      const Runtime::ArrayPair<real>::ReadLease &coordRead,
                                                      const std::optional<Runtime::ArrayPair<NodePeriodicBits>::ReadLease> &bitRead) const
            {
                const auto &owned = closure.owned;
                tSmallCoords result(3, Eigen::Index(faceNodes.RowSize(face)));
                for (size_t slot = 0; slot < faceNodes.RowSize(face); ++slot)
                {
                    const auto local = nodes.GlobalToLocal(faceNodes.ReadEntry(face, slot).global);
                    DNDS_check_throw_info(local, "native smoothing face node closure is incomplete");
                    tPoint point;
                    for (int component = 0; component < 3; ++component)
                        point[component] = coordRead.View()(size_t(*local), size_t(component));
                    if (bitRead)
                        point = owned.periodicInfo.GetCoordByBits(point, bitRead->View()(size_t(face), slot));
                    result.col(Eigen::Index(slot)) = point;
                }
                return result;
            }
            DNDS_LOCAL_OPERATOR void PrepareNormals()
            {
                auto &owned = closure.owned;
                const auto &nodes = closure.publication.spaces.at(EntityKind::Node);
                const auto &faceSpace = closure.publication.spaces.at(EntityKind::Face);
                auto faceNodes = closure.publication.relations.at(Adj::Face2Node).Read();
                const auto numbering = nodes.ReadNumbering();
                auto &coordinates = closure.coordinates;
                auto &metadata = closure.metadata;
                auto &images = closure.images;
                auto coordRead = coordinates.ReadCombined();
                auto infoRead = metadata.ReadCombined();
                std::optional<Runtime::ArrayPair<NodePeriodicBits>::ReadLease> bitRead;
                if (images)
                {
                    bitRead.emplace(images->ReadCombined());
                }
                const auto &selected = input.selected;
                DNDS_check_throw_info(selected, "native smoothing requires a boundary selector");
                selectedFaces.assign(size_t(faceSpace.NumLocal()), 0);
                relevant.assign(selectedFaces.size(), 0);
                std::vector<std::vector<tPoint>> clusters(static_cast<size_t>(nodes.NumOwned()));
                for (index face = 0; face < faceSpace.NumLocal(); ++face)
                {
                    for (auto global : faceNodes.GlobalRow(face))
                        relevant[size_t(face)] |= nodes.Owner(global) == mpi.rank;
                    if (!relevant[size_t(face)])
                        continue;
                    auto element = Elem::Element{infoRead.View()(size_t(face), 0).getElemType()};
                    DNDS_check_throw_info(element.GetOrder() == 2, "native boundary smoothing requires quadratic face topology");
                    selectedFaces[size_t(face)] = selected(infoRead.View()(size_t(face), 0).zone);
                    if (!selectedFaces[size_t(face)])
                        continue;
                    const auto coords = Physical(face, faceNodes, numbering, coordRead, bitRead);
                    tPoint normal = tPoint::Zero();
                    real area = 0;
                    Elem::Quadrature{element, 1}.Integration(area, [&](auto &increment, int, const tPoint &, const Elem::tD01Nj &shape)
                                                             {
                    const auto jacobian = Elem::ShapeJacobianCoordD01Nj(coords,shape);
                    normal = owned.dimension == 2 ? FacialJacobianToNormVec<2>(jacobian) : FacialJacobianToNormVec<3>(jacobian);
                    increment = normal.norm(); });
                    DNDS_check_throw_info(normal.allFinite() && normal.norm() > 0, "native smoothing face normal is degenerate");
                    const auto original = element.ObtainO1Elem();
                    for (size_t slot = 0; slot < size_t(original.GetNumNodes()); ++slot)
                    {
                        const auto global = faceNodes.ReadEntry(face, slot).global;
                        if (nodes.Owner(global) != mpi.rank)
                            continue;
                        const auto local = nodes.OwnerLocalRow(global);
                        const tPoint canonical = bitRead ? owned.periodicInfo.GetVectorBackByBits<3, 1>(normal, bitRead->View()(size_t(face), slot)) : normal;
                        clusters[size_t(local)].push_back(canonical);
                    }
                }
                Runtime::RowBuilder builder(clusters.size(), sizeof(real));
                for (size_t node = 0; node < clusters.size(); ++node)
                {
                    builder.ResizeRow(node, 3 * clusters[node].size());
                    auto values = builder.Row<real>(node);
                    for (size_t normal = 0; normal < clusters[node].size(); ++normal)
                        for (size_t component = 0; component < 3; ++component)
                            values[3 * normal + component] = clusters[node][normal][Eigen::Index(component)];
                }
                normalRows = Runtime::Array<real>::FromSharedStorage(builder.Commit());
                closure.routes.at(size_t(EntityKind::Node)).Append(normals, normalRows, payloads);
            }
            DNDS_LOCAL_OPERATOR void ClearPayloads() { payloads = {}; }
            DNDS_LOCAL_OPERATOR void PrepareDisplacement()
            {
                auto &owned = closure.owned;
                const auto &nodes = closure.publication.spaces.at(EntityKind::Node);
                const auto &faceSpace = closure.publication.spaces.at(EntityKind::Face);
                auto faceNodes = closure.publication.relations.at(Adj::Face2Node).Read();
                const auto numbering = nodes.ReadNumbering();
                auto &coordinates = closure.coordinates;
                auto &metadata = closure.metadata;
                auto &images = closure.images;
                auto coordRead = coordinates.ReadCombined();
                auto infoRead = metadata.ReadCombined();
                std::optional<Runtime::ArrayPair<NodePeriodicBits>::ReadLease> bitRead;
                if (images)
                {
                    bitRead.emplace(images->ReadCombined());
                }
                const auto &options = input.options;
                auto normalRead = normals.ReadCombined();
                ownedDisplacement = Runtime::Array<real>(Runtime::RowLayout::Dense(size_t(nodes.NumOwned()), 3));
                ownedRoles = Runtime::Array<uint8_t>(Runtime::RowLayout::Dense(size_t(nodes.NumOwned()), 1));
                auto &displacement = ownedDisplacement;
                auto &roles = ownedRoles;
                auto output = displacement.Write();
                auto mask = roles.Write();
                for (size_t node = 0; node < size_t(nodes.NumOwned()); ++node)
                {
                    mask.View()(node, 0) = uint8_t(NativeSmoothingConstraint::Interior);
                    for (int i = 0; i < 3; ++i)
                        output.View()(node, size_t(i)) = 0;
                }
                std::set<index> processed;
                for (index face = 0; face < faceSpace.NumLocal(); ++face)
                {
                    if (!relevant[size_t(face)])
                        continue;
                    auto element = Elem::Element{infoRead.View()(size_t(face), 0).getElemType()};
                    auto firstOrder = element.ObtainO1Elem();
                    const auto globals = faceNodes.GlobalRow(face);
                    if (!selectedFaces[size_t(face)])
                    {
                        if (!FaceIDIsInternal(infoRead.View()(size_t(face), 0).zone))
                            for (auto global : globals)
                                if (nodes.Owner(global) == mpi.rank)
                                {
                                    auto &role = mask.BorrowElement(size_t(nodes.OwnerLocalRow(global)), 0);
                                    if (role == uint8_t(NativeSmoothingConstraint::Interior))
                                        role = uint8_t(NativeSmoothingConstraint::OtherBoundary);
                                }
                        continue;
                    }
                    const auto coords = Physical(face, faceNodes, numbering, coordRead, bitRead);
                    for (size_t slot = 0; slot < size_t(firstOrder.GetNumNodes()); ++slot)
                        if (nodes.Owner(globals[slot]) == mpi.rank)
                            mask.View()(size_t(nodes.OwnerLocalRow(globals[slot])), 0) = uint8_t(NativeSmoothingConstraint::OriginalBoundary);
                    for (size_t slot = size_t(firstOrder.GetNumNodes()); slot < globals.size(); ++slot)
                    {
                        if (nodes.Owner(globals[slot]) != mpi.rank)
                            continue;
                        const auto row = size_t(nodes.OwnerLocalRow(globals[slot]));
                        const t_index span = t_index(slot - size_t(firstOrder.GetNumNodes()));
                        const auto desc = firstOrder.ObtainElevNodeSpan(span);
                        std::vector<index> spanNodes(size_t(desc.GetNumNodes()));
                        SmallCoordsAsVector spanCoords;
                        spanCoords.resize(3, desc.GetNumNodes());
                        firstOrder.ExtractElevNodeSpanNodes(span, globals, spanNodes);
                        std::vector<int> sequence(globals.size()), spanSlots(spanNodes.size());
                        std::iota(sequence.begin(), sequence.end(), 0);
                        firstOrder.ExtractElevNodeSpanNodes(span, sequence, spanSlots);
                        for (size_t vertex = 0; vertex < spanNodes.size(); ++vertex)
                            spanCoords.col(Eigen::Index(vertex)) = coords.col(spanSlots[vertex]);
                        std::vector<tPoint> edges;
                        DNDS_check_throw_info(spanNodes.size() == 2 || spanNodes.size() == 4, "unsupported native boundary smoothing span");
                        if (spanNodes.size() == 2)
                            edges.push_back((spanCoords.col(1) - spanCoords.col(0)).stableNormalized());
                        else
                            for (int edge = 0; edge < 4; ++edge)
                                edges.push_back((spanCoords.col((edge + 1) % 4) - spanCoords.col(edge)).stableNormalized());
                        Eigen::Matrix<real, 3, 4> accepted = Eigen::Matrix<real, 3, 4>::Zero();
                        for (size_t vertex = 0; vertex < spanNodes.size(); ++vertex)
                        {
                            const auto local = nodes.GlobalToLocal(spanNodes[vertex]);
                            DNDS_check_throw_info(local, "native smoothing normal node is absent");
                            const auto values = normalRead.BorrowRow(size_t(*local));
                            for (size_t at = 0; at < values.size(); at += 3)
                            {
                                tPoint normal{values[at], values[at + 1], values[at + 2]};
                                // Preserve the established new-node image basis.
                                if (bitRead)
                                    normal = owned.periodicInfo.GetVectorByBits<3, 1>(normal, bitRead->View()(size_t(face), slot));
                                real sine = 0;
                                for (const auto &edge : edges)
                                    sine = std::max(sine, std::abs(edge.dot(normal.stableNormalized())));
                                if (sine > std::sin(pi / 180 * options.MaxIncludedAngle))
                                    continue;
                                accepted.col(Eigen::Index(vertex)) += normal.stableNormalized();
                            }
                            if (accepted.col(Eigen::Index(vertex)).norm() != 0)
                                accepted.col(Eigen::Index(vertex)).normalize();
                        }
                        const tPoint point = spanNodes.size() == 2 ? NativeSmoothingDetail::LineMidpoint(spanCoords.col(0), spanCoords.col(1), accepted.col(0), accepted.col(1)) : NativeSmoothingDetail::QuadMidpoint(spanCoords.col(0), spanCoords.col(1), spanCoords.col(2), spanCoords.col(3), accepted.col(0), accepted.col(1), accepted.col(2), accepted.col(3));
                        tPoint increment = point - coords.col(Eigen::Index(slot));
                        if (bitRead)
                            increment = owned.periodicInfo.GetVectorBackByBits<3, 1>(increment, bitRead->View()(size_t(face), slot));
                        DNDS_check_throw_info(increment.allFinite(), "native boundary smoothing produced nonfinite displacement");
                        for (size_t component = 0; component < 3; ++component)
                            output.View()(row, component) = increment[Eigen::Index(component)];
                        mask.View()(row, 0) = uint8_t(NativeSmoothingConstraint::Prescribed);
                        processed.insert(index(row));
                    }
                }
                moved = index(processed.size());
            }
            DNDS_LOCAL_OPERATOR void PrepareOutputRows()
            {
                sourceRoute.Append(displacement, ownedDisplacement, payloads);
                sourceRoute.Append(roles, ownedRoles, payloads);
            }
        };

        void PrepareBoundaries(Setup::MeshGroup<BoundaryLane> &batch)
        {
            BuildSmoothingClosure(batch);

            using Normals = Setup::MeshPhase<&BoundaryLane::PrepareNormals, Payloads, &BoundaryLane::ClearPayloads>;
            Setup::RunMeshPhases<Normals>(batch);
            MPI::LocalStage(batch.control, [&]
                            {
        for (BoundaryLane &lane : batch.members) lane.PrepareDisplacement(); });
            std::vector<index> counts;
            MPI::LocalStage(batch.control, [&]
                            {
        counts.resize(batch.slots.size());
        for (BoundaryLane &lane : batch.members) counts[lane.slot] = lane.moved; });
            if (!counts.empty())
                MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<index>{counts.data(), counts.size()}, batch.control.comm);
            MPI::LocalStage(batch.control, [&]
                            {
        for (BoundaryLane &lane : batch.members) lane.moved = counts[lane.slot]; });
            PrepareSourceRoutes(batch);
            MPI::LocalStage(batch.control, [&]
                            {
        for (BoundaryLane &lane : batch.members) lane.PrepareOutputRows(); });
            auto output = Payloads::Submit(batch);
            output.Wait();
            MPI::LocalStage(batch.control, [&]
                            {
        for (BoundaryLane &lane : batch.members) lane.ClearPayloads(); });
        }
        struct SmoothingField
        {
            Runtime::Array<real> values;
            void Init(size_t rows)
            {
                values = Runtime::Array<real>(Runtime::RowLayout::Dense(rows, 3));
                SetConstant(0);
            }
            void SetConstant(real value)
            {
                auto write = values.Write();
                OMP::ForRows(0, values.RowCount(), [&](index row)
                             {
                    for (size_t component = 0; component < 3; ++component)
                        write.View()(row, component) = value; });
            }
            void operator=(SmoothingField &other)
            {
                if (this == &other)
                    return;
                auto read = other.values.Read();
                auto write = values.Write();
                OMP::ForRows(0, values.RowCount(), [&](index row)
                             {
                    for (size_t component = 0; component < 3; ++component)
                        write.View()(row, component) = read.View()(row, component); });
            }
            void addTo(SmoothingField &other, real factor)
            {
                auto read = other.values.Read();
                auto write = values.Write();
                OMP::ForRows(0, values.RowCount(), [&](index row)
                             {
                    for (size_t component = 0; component < 3; ++component)
                        write.View()(row, component) += factor * read.View()(row, component); });
            }
            void operator*=(real factor)
            {
                auto write = values.Write();
                OMP::ForRows(0, values.RowCount(), [&](index row)
                             {
                    for (size_t component = 0; component < 3; ++component)
                        write.View()(row, component) *= factor; });
            }
            DNDS_LOCAL_OPERATOR real DotLocal(SmoothingField &other)
            {
                // Keep native componentwise accumulation. Legacy added an Eigen
                // three-vector dot per row, with different rounding/grouping.
                // Global-RBF GMRES coefficients can therefore differ in bits.
                auto a = values.Read();
                auto b = other.values.Read();
                real result = 0;
                const index workers = OMP::DistributedThreads();
                std::vector<real> partials(size_t(workers > 1 ? workers : 0));
                const auto sumStatus = OMP::SumRows(values.RowCount(), {&result, 1}, {partials.data(), index(partials.size())}, [&](index row, auto sum) noexcept -> NumericalStatus
                                                    {
                    for (size_t component = 0; component < 3; ++component)
                        sum[0] += a.View()(row, component) * b.View()(row, component);
                    return {}; });
                DNDS_check_throw_info(sumStatus, "native smoothing dot product failed");
                // The team is joined before the controller's distributed dot.
                return result;
            }
        };

        // Purely local interpolation after constraint replication. The caller
        // owns collective validation and publication; this operator neither
        // submits communication nor retains transport state.
        DNDS_LOCAL_OPERATOR Runtime::Array<real> EvaluateLocalRBF(const NativeSmoothingWorkspace &workspace,
                                                                  const Runtime::Array<real> &points,
                                                                  NativeSmoothingOptions options)
        {
            const auto source = workspace.Source();
            const auto nodes = source->Entities(EntityKind::Node);
            auto displacement = workspace.Displacement().ReadCombined();
            auto roles = workspace.Constraints().ReadCombined();
            const auto &view = source->BorrowHostView();
            auto data = points.Read();
            PointCloudKDTree cloud;
            {
                cloud.pts.resize(points.RowCount());
                OMP::ForSetupRows(0, points.RowCount(), [&](index row)
                                  { cloud.pts[size_t(row)] = tPoint{data.View()(row, 0), data.View()(row, 1), data.View()(row, 2)}; });
            }
            using Tree = nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<real, PointCloudKDTree>, PointCloudKDTree, 3, index>;
            Tree tree(3, cloud);
            Runtime::Array<real> coordinates(Runtime::RowLayout::Dense(size_t(nodes.NumOwned()), 3));
            {
                auto write = coordinates.Write();
                // nanoflann eagerly builds its index in the constructor; knnSearch
                // is const and each row owns all query/RBF/Eigen scratch.
                OMP::ForSetupRows(0, nodes.NumOwned(), [&](index node)
                                  {
                const tPoint point = view.Coord(node);
                tPoint increment = tPoint::Zero();
                const auto role = NativeSmoothingConstraint(roles.View()(size_t(node),0));
                if (role == NativeSmoothingConstraint::Prescribed)
                    for (size_t component = 0; component < 3; ++component) increment[Eigen::Index(component)] = displacement.View()(size_t(node),component);
                else if (role != NativeSmoothingConstraint::OriginalBoundary)
                {
                    const auto count = std::min<size_t>(size_t(options.nSearch),cloud.pts.size());
                    std::vector<index> nearest(count);
                    Eigen::VectorXd distances{Eigen::Index(count)};
                    const auto found = tree.knnSearch(point.data(),count,nearest.data(),distances.data());
                    DNDS_check_throw_info(found > 0,"native smoothing nearest-boundary search is empty");
                    tSmallCoords boundaryCoords(3,Eigen::Index(found)), boundaryValues(3,Eigen::Index(found));
                    for (size_t row = 0; row < found; ++row)
                    {
                        boundaryCoords.col(Eigen::Index(row)) = cloud.pts[size_t(nearest[row])];
                        for (size_t component = 0; component < 3; ++component) boundaryValues(Eigen::Index(component),Eigen::Index(row)) = data.View()(size_t(nearest[row]),component+3);
                    }
                    const real minimum = std::sqrt(distances.head(Eigen::Index(found)).minCoeff());
                    // Preserve the legacy radius/units convention exactly.
                    if (minimum < sqr(options.RBFRadius*(RBF::KernelIsCompact(options.kernel)?1:5)))
                    {
                        const tPoint center = boundaryCoords.rowwise().mean();
                        const tSmallCoords relative = boundaryCoords.colwise()-center;
                        const MatrixXR coefficients = RBF::RBFInterpolateSolveCoefsNoPoly(relative,boundaryValues.transpose(),options.RBFRadius,options.kernel);
                        tSmallCoords query(3,1); query = point-center;
                        increment = (RBF::RBFCPC2(relative,query,options.RBFRadius,options.kernel).transpose()*coefficients.topRows(relative.cols())+
                                     coefficients(EigenLast-3,EigenAll)+query.transpose()*coefficients.bottomRows(3)).transpose();
                    }
                }
                DNDS_check_throw_info(increment.allFinite(),"native RBF smoothing produced nonfinite displacement");
                for (size_t component = 0; component < 3; ++component) write.View()(size_t(node),component) = point[Eigen::Index(component)]+increment[Eigen::Index(component)]; });
            }
            return coordinates;
        }

        struct ElasticInput
        {
            const UnstructuredMeshState &source;
            MPIInfo mpi;
        };
        struct ElasticLane : Setup::MeshMember
        {
            SmoothingClosure closure;
            Fields payloads;
            explicit ElasticLane(const ElasticInput &in)
                : MeshMember(in.mpi), closure(in.source, in.mpi, EntityKind::Cell) {}
            std::string Describe() const { return closure.inventory; }
        };

        using Tree = nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<real, PointCloudKDTree>, PointCloudKDTree, 3, index>;
        struct BoundaryCloud
        {
            // RBF alone replicates the selected constraint cloud. Iterative
            // products pull only referenced coefficients in ascending order.
            Runtime::Array<real> selected, values;
            std::vector<index> nodes;
            Setup::GhostRows replica, coefficients;
        };

        struct SolveLane : Setup::MeshMember, NativeSmoothingDetail::SmoothingKrylov<SmoothingField>
        {
            const NativeSmoothingWorkspace &workspace;
            const NativeSmoothingOptions &options;
            Method method;
            std::shared_ptr<const UnstructuredMeshState> source;
            EntitySpace sourceNodes;
            bool moved;
            BoundaryCloud problem;
            PointCloudKDTree cloud;
            std::vector<std::vector<std::pair<index, real>>> radial;
            std::vector<std::map<index, tJacobi>> stiffness;
            std::vector<Setup::MeshRecord> outgoing, received;
            Setup::GhostRows sourceRoute, elasticRoute;
            Runtime::Array<real> radii, allCoefficients, allRadii, receivedValues, coordinates;
            Runtime::ArrayPair<real> complete;
            Fields payloads;

            explicit SolveLane(const NativeMeshSmoothing::SolveInput &in)
                : MeshMember(in.mpi), workspace(in.workspace), options(in.options), method(in.method),
                  source(workspace.Source()), sourceNodes(source->Entities(EntityKind::Node)), moved(workspace.TotalMoved() != 0) {}
            std::string Describe() const
            {
                workspace.Validate(mpi);
                DNDS_check_throw_info(method == Method::LocalRBF || method == Method::GlobalRBF || method == Method::Elasticity,
                                      "unknown native smoothing method");
                return DescribeSmoothing(options, sourceNodes.ChecksCollectivePreflight()) + "/" + std::to_string(int(method)) + "/" + std::to_string(moved);
            }
            int Depth() const { return moved && method != Method::LocalRBF ? 5 : 0; }
            int Restarts() const { return options.nIter; }
            real Tolerance() const { return method == Method::GlobalRBF ? 1e-6 : 1e-10; }
            bool UsesCloud() const { return moved && method != Method::Elasticity; }

            DNDS_LOCAL_OPERATOR void Select()
            {
                if (!UsesCloud())
                    return;
                const auto roles = workspace.Constraints().ReadCombined();
                const auto motion = workspace.Displacement().ReadCombined();
                const auto &view = source->BorrowHostView();
                for (index i = 0; i < sourceNodes.NumOwned(); ++i)
                {
                    const auto role = NativeSmoothingConstraint(roles.View()(i, 0));
                    if (role == NativeSmoothingConstraint::Prescribed || role == NativeSmoothingConstraint::OriginalBoundary)
                        problem.nodes.push_back(i);
                }
                problem.selected = Runtime::Array<real>(Runtime::RowLayout::Dense(problem.nodes.size(), 6));
                auto output = problem.selected.Write();
                for (size_t i = 0; i < problem.nodes.size(); ++i)
                {
                    const auto row = problem.nodes[i];
                    const auto point = view.Coord(row);
                    const bool prescribed = NativeSmoothingConstraint(roles.View()(row, 0)) == NativeSmoothingConstraint::Prescribed;
                    for (int j = 0; j < 3; ++j)
                    {
                        output.View()(i, j) = point[j];
                        output.View()(i, j + 3) = prescribed ? motion.View()(row, j) : 0;
                    }
                }
            }

            DNDS_LOCAL_OPERATOR void Replicate(const Setup::MeshCounts<1> &counts)
            {
                if (!UsesCloud())
                    return;
                auto &route = problem.replica;
                route.incoming.push_back(0);
                route.sendOffsets.push_back(0);
                for (int peer = 0; peer < mpi.size; ++peer)
                {
                    route.incoming.push_back(CheckedSize::Add(route.incoming.back(), counts.Peer(*this, peer)[0]));
                    for (index i = 0; i < index(problem.nodes.size()); ++i)
                        route.sendRows.push_back(i);
                    route.sendOffsets.push_back(index(route.sendRows.size()));
                }
                DNDS_check_throw_info(route.incoming.back() > 0, "native smoothing has no interpolation constraints");
                std::get<0>(payloads).push_back(route.Column(problem.selected, problem.values));
            }
            DNDS_LOCAL_OPERATOR void Clear() { payloads = {}; }
            DNDS_LOCAL_OPERATOR void CloudReady(const Setup::MeshCounts<1> &) { Clear(); }

            // Preserve the established native constraint order, distance
            // division and componentwise dot grouping of global RBF.
            DNDS_LOCAL_OPERATOR void AssembleRadial()
            {
                const auto &view = source->BorrowHostView();
                auto &matrix = radial;
                auto data = problem.values.Read();

                {
                    cloud.pts.resize(problem.values.RowCount());
                    OMP::ForSetupRows(0, problem.values.RowCount(), [&](index row)
                                      { cloud.pts[size_t(row)] = tPoint{data.View()(row, 0), data.View()(row, 1), data.View()(row, 2)}; });
                }

                Tree tree(3, cloud);
                matrix.resize(problem.nodes.size());
                radii = Runtime::Array<real>(Runtime::RowLayout::Dense(problem.nodes.size(), 1));

                solution.Init(problem.nodes.size());
                rhs.Init(problem.nodes.size());
                {
                    auto radius = radii.Write();
                    auto b = rhs.values.Write();
                    OMP::ForSetupRows(0, index(problem.nodes.size()), [&](index iRow)
                                      {
                const auto row = size_t(iRow);
                const tPoint point = view.Coord(problem.nodes[row]);
                const auto count = std::min(size_t(options.nSearch),cloud.pts.size());
                std::vector<index> nearest(count); Eigen::VectorXd distances{Eigen::Index(count)};
                const auto found = tree.knnSearch(point.data(),count,nearest.data(),distances.data());
                DNDS_check_throw_info(found > 0,"native global RBF has no neighboring constraints");
                const real support = options.RBFRadius*std::sqrt(distances.head(Eigen::Index(found)).maxCoeff());
                DNDS_check_throw_info(std::isfinite(support) && support > 0,"native global RBF radius is zero; include another distinct constraint");
                radius.View()(row,0) = support;
                // Keep native division. Legacy multiplied by a rounded
                // reciprocal; different matrix-weight bits can propagate to
                // GMRES, mesh coordinates/metrics and the solver RHS.
                const Eigen::VectorXd normalized = distances.head(Eigen::Index(found)).array().pow(.5/options.RBFPower)/std::pow(support,1/options.RBFPower);
                const auto basis = RBF::FRBFBasis(normalized,options.kernel);
                for (size_t slot = 0; slot < found; ++slot) matrix[row].push_back({nearest[slot],basis(Eigen::Index(slot))});
                for (size_t component = 0; component < 3; ++component) b.View()(row,component) = data.View()(size_t(problem.replica.incoming[size_t(mpi.rank)])+row,component+3); });
                }

                std::map<index, index> columns;
                for (const auto &row : matrix)
                    for (const auto &term : row)
                        columns.emplace(term.first, 0);
                auto &route = problem.coefficients;
                route.incoming.assign(mpi.size + 1, 0);
                route.sendOffsets.assign(mpi.size + 1, 0);
                const auto &offsets = problem.replica.incoming;
                for (auto &[global, local] : columns)
                {
                    const int peer = int(std::upper_bound(offsets.begin(), offsets.end(), global) - offsets.begin()) - 1;
                    DNDS_check_throw_info(peer >= 0 && peer < mpi.size, "native RBF coefficient owner is unavailable");
                    local = index(outgoing.size());
                    ++route.incoming[size_t(peer) + 1];
                    outgoing.push_back({peer, 0, global - offsets[size_t(peer)]});
                }
                std::partial_sum(route.incoming.begin(), route.incoming.end(), route.incoming.begin());
                for (auto &row : matrix)
                    for (auto &term : row)
                        term.first = columns.at(term.first);
            }
            DNDS_LOCAL_OPERATOR void ResolveColumns()
            {
                if (!moved || method != Method::GlobalRBF)
                    return;
                std::vector<Setup::GhostRows> rows(1);
                rows.front() = std::move(problem.coefficients);
                Setup::GhostRows::Resolve(rows, received);
                problem.coefficients = std::move(rows.front());
                received.clear();
            }

            DNDS_LOCAL_OPERATOR void AssembleElastic(SmoothingClosure &closure)
            {
                auto &owned = closure.owned;
                auto &nodes = closure.publication.spaces.at(EntityKind::Node);
                auto &cellSpace = closure.publication.spaces.at(EntityKind::Cell);
                auto cones = closure.publication.relations.at(Adj::Cell2Node).Read();
                auto &coordinateRows = closure.coordinates;
                auto &metadata = closure.metadata;
                auto &images = closure.images;
                auto &matrix = stiffness;
                matrix.resize(size_t(nodes.NumOwned()));
                elasticRoute = std::move(closure.routes.at(size_t(EntityKind::Node)));
                rhs.Init(nodes.NumOwned());
                solution.Init(nodes.NumOwned());
                auto coordinateRead = coordinateRows.ReadCombined();
                auto infoRead = metadata.ReadCombined();
                std::optional<Runtime::ArrayPair<NodePeriodicBits>::ReadLease> bits;
                if (images)
                    bits.emplace(images->ReadCombined());
                auto roles = workspace.Constraints().ReadCombined();
                auto prescribed = workspace.Displacement().ReadCombined();
                auto b = rhs.values.Write();
                // Elements share nodal matrix/RHS destinations. Preserve ordered
                // assembly, including the accumulated periodic block transforms.
                // Per-row actions after assembly are independent below.
                for (index cell = 0; cell < cellSpace.NumLocal(); ++cell)
                {
                    const auto globals = cones.GlobalRow(cell);
                    if (std::none_of(globals.begin(), globals.end(), [&](index global)
                                     { return nodes.Owner(global) == mpi.rank; }))
                        continue;
                    SmallCoordsAsVector coordinates, displacements;
                    coordinates.resize(3, Eigen::Index(globals.size()));
                    displacements.resizeLike(coordinates);
                    std::vector<index> localNodes;
                    for (size_t slot = 0; slot < globals.size(); ++slot)
                    {
                        const auto local = nodes.GlobalToLocal(globals[slot]);
                        DNDS_check_throw_info(local, "native elasticity cell-node closure is incomplete");
                        localNodes.push_back(*local);
                        tPoint point;
                        for (size_t component = 0; component < 3; ++component)
                            point[Eigen::Index(component)] = coordinateRead.View()(size_t(*local), component);
                        tPoint zero = tPoint::Zero();
                        if (bits)
                        {
                            point = owned.periodicInfo.GetCoordByBits(point, bits->View()(size_t(cell), slot));
                            // Legacy GetCoordsOnCell(uCur) applies coordinate frames
                            // to its initially zero field. Its JDet ratio exponent
                            // remains -0.0 below, so preserve that calculation.
                            zero = owned.periodicInfo.GetCoordByBits(zero, bits->View()(size_t(cell), slot));
                        }
                        coordinates.col(Eigen::Index(slot)) = point;
                        displacements.col(Eigen::Index(slot)) = zero;
                    }
                    const auto element = Elem::Element{infoRead.View()(size_t(cell), 0).getElemType()};
                    DNDS_check_throw_info(element.GetOrder() == 2, "native elasticity smoothing requires quadratic cells");
                    auto stiffness = NativeSmoothingDetail::Stiffness(element, coordinates, displacements, owned.dimension);
                    DNDS_check_throw_info(stiffness.allFinite(), "native elasticity stiffness is nonfinite");
                    const index count = index(globals.size());
                    for (size_t i = 0; i < globals.size(); ++i)
                    {
                        const index node = localNodes[i];
                        if (node >= nodes.NumOwned())
                            continue;
                        auto &row = matrix[size_t(node)];
                        for (size_t j = 0; j < globals.size(); ++j)
                        {
                            auto found = row.try_emplace(localNodes[j], tJacobi::Zero()).first;
                            auto &block = found->second;
                            for (int a = 0; a < 3; ++a)
                                for (int c = 0; c < 3; ++c)
                                    block(a, c) += stiffness(a * count + index(i), c * count + index(j));
                            if (bits)
                            {
                                const tJacobi iFrame = owned.periodicInfo.GetVectorByBits<3, 3>(tJacobi::Identity(), bits->View()(size_t(cell), i));
                                const tJacobi jFrame = owned.periodicInfo.GetVectorByBits<3, 3>(tJacobi::Identity(), bits->View()(size_t(cell), j));
                                // Deliberately preserve the legacy accumulated-block
                                // transform, pending a separate numerical review.
                                block = jFrame.transpose() * block * iFrame;
                            }
                        }
                        for (size_t component = 0; component < 3; ++component)
                            b.View()(size_t(node), component) += stiffness(index(component) * count + index(i), EigenLast);
                        const auto role = NativeSmoothingConstraint(roles.View()(size_t(node), 0));
                        if (role != NativeSmoothingConstraint::Interior)
                        {
                            const real diagonal = row.at(node).array().abs().maxCoeff();
                            for (size_t component = 0; component < 3; ++component)
                                b.View()(size_t(node), component) = role == NativeSmoothingConstraint::Prescribed ? prescribed.View()(size_t(node), component) * diagonal : 0;
                            for (auto &[column, block] : row)
                            {
                                block.setZero();
                                if (column == node)
                                    block = tJacobi::Identity() * diagonal;
                            }
                        }
                        if (owned.dimension != 3)
                            row.at(node)(2, 2) += row.at(node).array().abs().maxCoeff();
                    }
                }
                for (index node = 0; node < nodes.NumOwned(); ++node)
                {
                    // Unused canonical points have no stiffness support. Retain
                    // them unchanged rather than introducing a singular work row.
                    auto &row = matrix[size_t(node)];
                    if (row.empty())
                        row.emplace(node, tJacobi::Identity());
                }
            }
            DNDS_LOCAL_OPERATOR void PrepareProduct()
            {
                if (!Active())
                    return;
                const auto &route = method == Method::GlobalRBF ? problem.coefficients : elasticRoute;
                std::get<0>(payloads).push_back(route.Column(Input().values, receivedValues));
            }
            DNDS_LOCAL_OPERATOR void ApplyProduct()
            {
                Clear();
                if (!Active())
                    return;
                if (method == Method::GlobalRBF)
                {
                    const auto &matrix = radial;
                    auto values = receivedValues.Read();
                    auto output = temporary.values.Write();
                    OMP::ForRows(0, index(matrix.size()), [&](index iRow)
                                 {
                    const auto row = size_t(iRow);
                    for (size_t component = 0; component < 3; ++component)
                    {
                        real sum = 0;
                        for (auto [column, value] : matrix[row])
                            sum += value * values.View()(size_t(column), component);
                        output.View()(row, component) = sum;
                    } });
                }
                else
                {
                    const auto &matrix = stiffness;
                    Runtime::ArrayPair<real> values{Input().values, receivedValues};
                    auto read = values.ReadCombined();
                    auto output = temporary.values.Write();
                    OMP::ForRows(0, index(matrix.size()), [&](index iRow)
                                 {
                    const auto row = size_t(iRow);
                    tPoint sum = tPoint::Zero();
                    for (const auto &[column, block] : matrix[row])
                        sum += block * tPoint{read.View()(size_t(column), 0), read.View()(size_t(column), 1), read.View()(size_t(column), 2)};
                    for (size_t component = 0; component < 3; ++component)
                        output.View()(row, component) = sum[Eigen::Index(component)]; });
                }
            }

            DNDS_LOCAL_OPERATOR void Precondition(SmoothingField &x, SmoothingField &result)
            {
                if (method == Method::GlobalRBF)
                {
                    // The established global RBF preconditioner is identity.
                    result = x;
                    return;
                }
                const auto &matrix = stiffness;
                auto input = x.values.Read();
                auto output = result.values.Write();
                OMP::ForSetupRows(0, index(matrix.size()), [&](index iRow)
                                  {
                    const auto row = size_t(iRow);
                    const tPoint value = matrix[row].at(index(row)).fullPivLu().solve(tPoint{input.View()(row, 0), input.View()(row, 1), input.View()(row, 2)});
                    for (size_t component = 0; component < 3; ++component)
                        output.View()(row, component) = value[Eigen::Index(component)]; });
            }
            DNDS_LOCAL_OPERATOR void PrepareResults()
            {
                if (!moved || method != Method::GlobalRBF)
                    return;
                auto &out = std::get<0>(payloads);
                out.push_back(problem.replica.Column(solution.values, allCoefficients));
                out.push_back(problem.replica.Column(radii, allRadii));
            }
            DNDS_LOCAL_OPERATOR void FinishRadial()
            {
                const auto &nodes = sourceNodes;
                const auto &view = source->BorrowHostView();
                auto coefficientRead = allCoefficients.Read();
                auto radiusRead = allRadii.Read();
                auto roles = workspace.Constraints().ReadCombined();
                auto prescribed = workspace.Displacement().ReadCombined();
                Runtime::Array<real> increments(Runtime::RowLayout::Dense(size_t(nodes.NumOwned()), 3));
                std::vector<index> insideNodes;
                PointCloudKDTree interior;
                {
                    auto write = increments.Write();
                    for (index node = 0; node < nodes.NumOwned(); ++node)
                    {
                        const auto role = NativeSmoothingConstraint(roles.View()(size_t(node), 0));
                        for (size_t component = 0; component < 3; ++component)
                            write.View()(size_t(node), component) = role == NativeSmoothingConstraint::Prescribed ? prescribed.View()(size_t(node), component) : 0;
                        if (role != NativeSmoothingConstraint::Prescribed && role != NativeSmoothingConstraint::OriginalBoundary)
                        {
                            insideNodes.push_back(node);
                            interior.pts.push_back(view.Coord(node));
                        }
                    }
                }
                Tree destinations(3, interior);
                {
                    auto write = increments.Write();
                    // Different constraint supports overlap in the destination nodes.
                    // Keep this accumulation in its prescribed constraint order; a
                    // parallel boundary loop would race and reorder FP summation.
                    for (size_t boundary = 0; boundary < cloud.pts.size(); ++boundary)
                    {
                        const real support = radiusRead.View()(boundary, 0);
#if NANOFLANN_VERSION < 0x150
                        std::vector<std::pair<index, real>> matches;
                        nanoflann::SearchParams parameters{};
#else
                        std::vector<nanoflann::ResultItem<index, real>> matches;
                        nanoflann::SearchParameters parameters{};
#endif
                        // Preserve the legacy squared-distance/radius convention.
                        destinations.radiusSearch(cloud.pts[boundary].data(), support, matches, parameters);
                        Eigen::VectorXd distances{Eigen::Index(matches.size())};
                        for (size_t found = 0; found < matches.size(); ++found)
                            distances[Eigen::Index(found)] = std::sqrt(matches[found].second) / std::pow(support, 1 / options.RBFPower);
                        const auto basis = RBF::FRBFBasis(distances, options.kernel);
                        for (size_t found = 0; found < matches.size(); ++found)
                            for (size_t component = 0; component < 3; ++component)
                                write.View()(size_t(insideNodes[size_t(matches[found].first)]), component) += basis(Eigen::Index(found)) * coefficientRead.View()(boundary, component);
                    }
                }
                coordinates = Runtime::Array<real>(Runtime::RowLayout::Dense(size_t(nodes.NumOwned()), 3));
                {
                    auto read = increments.Read();
                    auto write = coordinates.Write();
                    OMP::ForSetupRows(0, nodes.NumOwned(), [&](index node)
                                      {
                for (size_t component = 0; component < 3; ++component)
                {
                    const real value = view.Coord(node)[Eigen::Index(component)]+read.View()(size_t(node),component);
                    DNDS_check_throw_info(std::isfinite(value),"native global RBF produced nonfinite coordinates");
                    write.View()(size_t(node),component) = value;
                } });
                }
            }
            DNDS_LOCAL_OPERATOR void FinishElastic()
            {
                coordinates = Runtime::Array<real>(Runtime::RowLayout::Dense(size_t(sourceNodes.NumOwned()), 3));
                auto read = solution.values.Read();
                auto write = coordinates.Write();
                OMP::ForSetupRows(0, sourceNodes.NumOwned(), [&](index node)
                                  {
                for (size_t component = 0; component < 3; ++component)
                {
                    const real displacement = source->BorrowHostView().Dimension() == 2 && component == 2 ? 0 : read.View()(size_t(node),component);
                    const real value = source->BorrowHostView().Coord(node)[Eigen::Index(component)]+displacement;
                    DNDS_check_throw_info(std::isfinite(value),"native elasticity smoothing produced nonfinite coordinates");
                    write.View()(size_t(node),component) = value;
                } });
            }
            DNDS_LOCAL_OPERATOR void PrepareCoordinates()
            {
                if (!moved)
                    return;
                if (method == Method::GlobalRBF)
                    FinishRadial();
                if (method == Method::Elasticity)
                    FinishElastic();
                sourceRoute.Append(complete, coordinates, payloads);
            }
        };

        using SolveGroup = Setup::MeshGroup<SolveLane>;
        void AssembleSystems(SolveGroup &batch)
        {
            const auto &control = batch.control;
            std::vector<std::optional<ElasticInput>> cells;
            MPI::LocalStage(control, [&]
                            {
                cells.resize(batch.slots.size());
                for(SolveLane &lane:batch.members)
                {
                    lane.Select();
                    if (lane.moved && lane.method==Method::Elasticity)
                        cells[lane.slot].emplace(ElasticInput{*lane.source,lane.mpi});
                } });
            const Setup::MeshCounts<1> counts(batch, [](const SolveLane &lane)
                                              { return std::array<index, 1>{index(lane.problem.nodes.size())}; });
            using Clouds = Setup::MeshPhase<&SolveLane::Replicate, Payloads, &SolveLane::CloudReady>;
            Setup::RunMeshPhases<Clouds>(batch, counts);
            MPI::LocalStage(control, [&]
                            {
                for(SolveLane &lane:batch.members)
                    if(lane.UsesCloud())
                    {
                        if(lane.method==Method::LocalRBF)
                            lane.coordinates=EvaluateLocalRBF(lane.workspace,lane.problem.values,lane.options);
                        else lane.AssembleRadial();
                    } });
            const bool localElasticity = std::any_of(cells.begin(), cells.end(), [](const auto &item)
                                                     { return bool(item); });
            const auto useElasticity = MPI::AllreduceValue<MPI::Reduction::Max>(int(localElasticity), control.comm);
            // Radial column requests can progress during the cell-star closure.
            auto columns = Setup::MeshRecords<SolveLane>::Submit(batch);
            if (useElasticity)
            {
                Setup::MeshGroup<ElasticLane> elements(control, batch.Context(), cells);
                BuildSmoothingClosure(elements);
                MPI::LocalStage(control, [&]
                                {
                    for(ElasticLane &lane:elements.members) batch.slots[lane.slot]->AssembleElastic(lane.closure); });
            }
            columns.Wait();
            MPI::LocalStage(control, [&]
                            {
                for(SolveLane &lane:batch.members) lane.ResolveColumns(); });
        }
    }

    std::vector<std::shared_ptr<const NativeSmoothingWorkspace>> NativeMeshSmoothing::PrepareBoundaryBatch(
        const Context &control, const std::vector<std::optional<BoundaryInput>> &inputs)
    {
        DNDS_check_throw_info(control, "missing smoothing control context");
        const MPIInfo mpi(control->Communicator());
        Setup::MeshGroup<BoundaryLane> batch(mpi, control, inputs);
        std::vector<std::shared_ptr<const NativeSmoothingWorkspace>> outputs;
        if (inputs.empty())
            return outputs;
        PrepareBoundaries(batch);
        MPI::LocalStage(mpi, [&]
                        {
            outputs.resize(inputs.size());
            for(BoundaryLane &lane:batch.members)
            {
                auto result=std::make_shared<NativeSmoothingWorkspace>();
                result->_source=lane.input.source;
                result->_nodes=lane.sourceNodes;
                result->_mpi=lane.mpi;
                result->_totalMoved=lane.moved;
                result->_displacement=std::move(lane.displacement);
                result->_constraints=std::move(lane.roles);
                result->_ownedRead=std::make_shared<Runtime::Array<real>::ReadLease>(result->_displacement.owned.Read());
                result->_ghostRead=std::make_shared<Runtime::Array<real>::ReadLease>(result->_displacement.ghost.Read());
                result->_ownedRoles=std::make_shared<Runtime::Array<uint8_t>::ReadLease>(result->_constraints.owned.Read());
                result->_ghostRoles=std::make_shared<Runtime::Array<uint8_t>::ReadLease>(result->_constraints.ghost.Read());
                outputs[lane.slot]=std::move(result);
            } });
        return outputs;
    }

    std::vector<std::shared_ptr<const UnstructuredMeshState>> NativeMeshSmoothing::SolveBatch(
        const Context &control, const std::vector<std::optional<SolveInput>> &inputs)
    {
        DNDS_check_throw_info(control, "missing smoothing control context");
        const MPIInfo mpi(control->Communicator());
        SolveGroup batch(mpi, control, inputs);
        std::vector<std::shared_ptr<const UnstructuredMeshState>> outputs;
        if (inputs.empty())
            return outputs;
        const auto needs = batch.Maxima([](const SolveLane &lane)
                                        { return !lane.moved ? 0 : lane.Depth() ? 2
                                                                                : 1; });
        const int ready = needs.empty() ? 0 : *std::max_element(needs.begin(), needs.end());
        if (ready)
        {
            AssembleSystems(batch);
            if (ready > 1)
            {
                using Product = Setup::MeshPhase<&SolveLane::PrepareProduct, Payloads, &SolveLane::ApplyProduct>;
                NativeSmoothingDetail::Solve<Product>(batch);
                using Results = Setup::MeshPhase<&SolveLane::PrepareResults, Payloads, &SolveLane::Clear>;
                Setup::RunMeshPhases<Results>(batch);
            }
            PrepareSourceRoutes(batch);
            using Coordinates = Setup::MeshPhase<&SolveLane::PrepareCoordinates, Payloads, &SolveLane::Clear>;
            Setup::RunMeshPhases<Coordinates>(batch);
        }
        MPI::LocalStage(mpi, [&]
                        {
            outputs.resize(inputs.size());
            for(SolveLane &lane:batch.members)
                outputs[lane.slot]=!lane.moved ? lane.source :
                    lane.source->WithGeometry(std::move(lane.complete),{},lane.source->BorrowHostView().Periodic()); });
        return outputs;
    }

    std::shared_ptr<const NativeSmoothingWorkspace> NativeMeshSmoothing::PrepareBoundary(
        std::shared_ptr<const UnstructuredMeshState> source, const MPIInfo &mpi, NativeSmoothingOptions options,
        const std::function<bool(t_index)> &selected)
    {
        const auto context = OneMesh(mpi, source);
        auto outputs = PrepareBoundaryBatch(context, {BoundaryInput{std::move(source), mpi, options, selected}});
        return std::move(outputs.front());
    }

    std::shared_ptr<const UnstructuredMeshState> NativeMeshSmoothing::LocalRBF(
        const NativeSmoothingWorkspace &workspace, const MPIInfo &mpi, NativeSmoothingOptions options)
    {
        auto outputs = SolveBatch(OneMesh(mpi, workspace._source), {SolveInput{workspace, mpi, options, Method::LocalRBF}});
        return std::move(outputs.front());
    }

    std::shared_ptr<const UnstructuredMeshState> NativeMeshSmoothing::GlobalRBF(
        const NativeSmoothingWorkspace &workspace, const MPIInfo &mpi, NativeSmoothingOptions options)
    {
        auto outputs = SolveBatch(OneMesh(mpi, workspace._source), {SolveInput{workspace, mpi, options, Method::GlobalRBF}});
        return std::move(outputs.front());
    }

    std::shared_ptr<const UnstructuredMeshState> NativeMeshSmoothing::Elasticity(
        const NativeSmoothingWorkspace &workspace, const MPIInfo &mpi, NativeSmoothingOptions options)
    {
        auto outputs = SolveBatch(OneMesh(mpi, workspace._source), {SolveInput{workspace, mpi, options, Method::Elasticity}});
        return std::move(outputs.front());
    }
}
