#include "BoundaryGeometryData.hpp"
#include "Geom/Elements/Geometry/P1Queries.hpp"
#include "DNDS/Runtime/Communication/CommunicationContext.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include "Geom/Elements/Geometry/P1BoundaryQueries.hpp"
#include "Geom/Unstructured/NativeMeshBuilder.hpp"
#include "Geom/Unstructured/NativeMeshPreparation.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "Geom/Transition/FieldTransfer.hpp"
#include "Geom/Transition/NativeMeshAssembler.hpp"
#include "Geom/Transition/NativeMeshTransition.hpp"
#include <algorithm>
#include <limits>
#include <cmath>
#include <set>

namespace DNDS::Geom
{
    BoundaryGeometry BoundaryGeometry::FromOwnedPatchUnion(
        int dimension, Runtime::Array<real> coordinates,
        std::shared_ptr<Runtime::CommunicationContext> context,
        const std::vector<std::pair<index, index>> &sourcePieces)
    {
        return Detail::BoundaryGeometryBuilder::PatchGroups(dimension, std::move(coordinates), std::move(context),
                                                            sourcePieces, 1, {});
    }

    BoundaryGeometry BoundaryGeometry::FromOwnedPatchGroups(
        int dimension, Runtime::Array<real> coordinates,
        std::shared_ptr<Runtime::CommunicationContext> context,
        size_t groups, const std::vector<index> &groupIds)
    {
        return Detail::BoundaryGeometryBuilder::PatchGroups(dimension, std::move(coordinates), std::move(context),
                                                            {}, groups, groupIds);
    }

    BoundaryGeometry Detail::BoundaryGeometryBuilder::PatchGroups(
        int dimension, Runtime::Array<real> coordinates,
        std::shared_ptr<Runtime::CommunicationContext> context,
        const std::vector<std::pair<index, index>> &sourcePieces,
        size_t groups, const std::vector<index> &groupIds)
    {
        DNDS_check_throw_info(context, "owned boundary patches require a common communication context");
        context->LocalStage([&]
                            { DNDS_check_throw_info((dimension == 2 || dimension == 3) && coordinates.IsValid() &&
                                                        coordinates.GetDevice() == Runtime::Device::Host() &&
                                                        coordinates.Layout().Kind() == Runtime::RowLayoutKind::Table &&
                                                        coordinates.Layout().Width() == 3 * dimension,
                                                    "owned boundary patches require compact xyz Line2/Tri3 rows"); });
        Setup::AgreeControl(context, std::array<uint64_t, 2>{uint64_t(dimension), groups});
        const MPIInfo mpi(context->Communicator());
        const auto counts = Setup::GatherRankMetadata(context, std::array<uint64_t, 1>{uint64_t(coordinates.RowCount())});
        index first = 0, total = 0;
        context->LocalStage([&]
                            {
            for (int rank = 0; rank < mpi.size; ++rank)
            {
                DNDS_check_throw_info(counts[size_t(rank)][0] <= uint64_t(INT64_MAX - total), "boundary patch count overflow");
                if (rank == mpi.rank) first = total;
                total += index(counts[size_t(rank)][0]);
            } });
        std::vector<real> lower, upper;
        std::vector<index> sizes;
        Detail::NativeWallInput input;
        std::shared_ptr<Detail::BoundaryGeometryData> data;
        context->LocalStage([&]
                            {
            DNDS_check_throw_info(groups && groups <= size_t(INT_MAX/3) &&
                ((groups == 1 && groupIds.empty()) || groupIds.size() == size_t(coordinates.RowCount())),
                "invalid boundary patch groups");
            lower.assign(groups*3,std::numeric_limits<real>::infinity());
            upper.assign(groups*3,-std::numeric_limits<real>::infinity());
            sizes.resize(groups);
            data = std::make_shared<Detail::BoundaryGeometryData>();
            data->dimension = dimension;
            data->supportsClassification = false;
            data->distribution = context;
            data->globalPrimitives = data->globalSourceElements = total;
            const auto points = coordinates.Read();
            DNDS_check_throw_info(sourcePieces.empty() || sourcePieces.size()==coordinates.RowCount(),
                                  "patch provenance and coordinate count differ");
            input.cells.resize(coordinates.RowCount());
            for (index row = 0; row < coordinates.RowCount(); ++row)
            {
                auto &cell = input.cells[size_t(row)];
                const index group = groupIds.empty() ? 0 : groupIds[size_t(row)];
                DNDS_check_throw_info(group >= 0 && size_t(group)<groups, "unknown boundary patch group");
                ++sizes[size_t(group)];
                cell.labels = {first+row, first+row, first+row, 0,0,group};
                if(!sourcePieces.empty())
                {
                    const auto [source,piece]=sourcePieces[row];
                    DNDS_check_throw_info(source>=0 && piece>=0,"invalid patch identity");
                    cell.labels[2]=source;
                    cell.labels[3]=piece;
                }
                cell.type = dimension == 2 ? Elem::Line2 : Elem::Tri3;
                for (int node = 0; node < dimension; ++node)
                {
                    cell.nodes[node] = index(input.points.size());
                    auto &point = input.points.emplace_back();
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        const real value = points.View()(row, 3 * node + axis);
                        DNDS_check_throw_info(std::isfinite(value), "nonfinite owned boundary coordinate");
                        point[axis] = value;
                        const size_t i = 3 * size_t(group) + size_t(axis);
                        lower[i] = std::min(lower[i], value);
                        upper[i] = std::max(upper[i], value);
                    }
                }
            } });
        MPI::AllreduceInPlace<MPI::Reduction::Min>(MPI::ContiguousView<real>{lower.data(), lower.size()}, mpi.comm);
        MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<real>{upper.data(), upper.size()}, mpi.comm);
        if (groups == 1)
            sizes[0] = total;
        else
            MPI::AllreduceInPlace<MPI::Reduction::Sum>(MPI::ContiguousView<index>{sizes.data(), sizes.size()}, mpi.comm);
        context->LocalStage([&]
                            {
            for (size_t group=0;group<groups;++group)
            {
                BoundaryBody body;
                body.id = index(group);
                body.name = groups==1 ? "owned patch union" : "owned patch group " + std::to_string(group);
                body.primitives = sizes[group];
                for (int axis = 0; axis < 3; ++axis)
                {
                    const size_t i = 3 * group + size_t(axis);
                    body.lower[axis] = sizes[group] ? lower[i] : 0;
                    body.upper[axis] = sizes[group] ? upper[i] : 0;
                }
                data->bodies.push_back(std::move(body));
            } });
        return Detail::BoundaryGeometryBuilder::Build(std::move(data), std::move(input), mpi);
    }

    std::pair<tPoint, real> Detail::QuadCenter(const tSmallCoords &coordinates)
    {
        namespace Q = ElementsGeometry;
        const Q::P1GeometryView face(Elem::Quad4, coordinates.data(), 4);
        const auto certificate = Q::CertifyBilinearFace(face, 0);
        const auto midpoint = face.FacePoint(tPoint::Zero()).Approximate();
        const auto error = Q::NonnegativeSumUpper(certificate.parameterDeviation.upper, midpoint.errorUpper);
        DNDS_check_throw_info(std::isfinite(error), "Quad4 representation error overflow");
        return {midpoint.value, error};
    }

    NativeMeshInput Detail::PackWallInput(const std::shared_ptr<BoundaryGeometryData> &data,
                                          const NativeWallInput &input, MPIInfo mpi,
                                          const EntitySpace &cells, const EntitySpace &nodes, const EntitySpace &boundaries)
    {
        NativeMeshInput native{mpi, data->dimension - 1, cells, nodes, boundaries};
        native.boundaryInfo = Runtime::Array<ElemInfo>(Runtime::RowLayout::Dense(0, 1));
        native.cellInfo = Runtime::Array<ElemInfo>(Runtime::RowLayout::Dense(input.cells.size(), 1));
        native.coordinates = Runtime::Array<real>(Runtime::RowLayout::Dense(input.points.size(), 3));
        data->cellLabels = Runtime::Array<index>(Runtime::RowLayout::Dense(input.cells.size(), 6));
        auto coords = native.coordinates.Write();
        auto info = native.cellInfo.Write();
        auto labels = data->cellLabels.Write();
        for (size_t node = 0; node < input.points.size(); ++node)
            for (int axis = 0; axis < 3; ++axis)
                coords.View()(node, axis) = input.points[node][axis];
        Runtime::RowBuilder cones(input.cells.size(), sizeof(index));
        for (size_t i = 0; i < input.cells.size(); ++i)
        {
            const auto &cell = input.cells[i];
            const auto width = Elem::Element{cell.type}.GetNumNodes();
            cones.ResizeRow(i, width);
            for (int j = 0; j < width; ++j)
                cones.Row<index>(i).data[j] = nodes.LocalToGlobal(cell.nodes[j]);
            info.View()(i, 0) = ElemInfo{cell.type, 0};
            for (int j = 0; j < 6; ++j)
                labels.View()(i, j) = j ? cell.labels[j] : cells.LocalToGlobal(index(i));
        }
        native.cellNodes = Runtime::Array<index>::FromSharedStorage(cones.Commit());
        return native;
    }

    BoundaryGeometry Detail::BoundaryGeometryBuilder::Build(std::shared_ptr<BoundaryGeometryData> data,
                                                            NativeWallInput input, MPIInfo mpi)
    {
        auto nodes = EntitySpace::CreateOwned(EntityKind::Node, mpi, index(input.points.size()));
        auto cells = nodes.CreateSibling(EntityKind::Cell, index(input.cells.size()));
        auto boundaries = nodes.CreateSibling(EntityKind::Bnd, 0);
        std::optional<NativeMeshInput> native;
        MPI::LocalStage(mpi, [&]
                        { native.emplace(PackWallInput(data, input, mpi, cells, nodes, boundaries)); }, "invalid owned wall input");
        NativeMeshBuildOptions options;
        options.communication = data->distribution;
        auto owned = NativeMeshBuilder::Build(std::move(*native), options);
        GhostSpec spec;
        spec.chains.push_back({EntityKind::Cell, {Adj::Cell2Node}, EntityKind::Node});
        auto state = NativeMeshAssembler::Build(mpi, std::move(owned), spec);
        std::optional<BoundaryGeometry> result;
        MPI::LocalStage(mpi, [&]
                        {
            data->mesh=UnstructuredMesh::FromNative(mpi,std::move(state));
            result.emplace(BoundaryGeometryBuilder::Publish(data)); }, "invalid migrated wall primitives or labels");
        const index count = result->Size();
        index total = 0;
        MPI_Allreduce(&count, &total, 1, MPI_INT64_T, MPI_SUM, mpi.comm);
        DNDS_check_throw_info(total == data->globalPrimitives, "wall archive primitive count mismatch");
        return std::move(*result);
    }

    BoundaryGeometry Detail::BoundaryGeometryBuilder::Publish(std::shared_ptr<BoundaryGeometryData> data)
    {
        namespace Q = ElementsGeometry;
        const auto &mesh = *data->mesh;
        DNDS_check_throw_info(mesh.NumCell() == index(data->cellLabels.RowCount()), "wall label count mismatch");
        data->labelRead.emplace(data->cellLabels.Read());
        const auto labels = data->labelRead->View();
        const auto &view = mesh.CurrentNativeState()->BorrowHostView();
        for (index cell = 0; cell < mesh.NumCell(); ++cell)
        {
            const auto type = view.GetCellInfo(cell).getElemType();
            DNDS_check_throw_info(labels.RowSize(cell) == 6 && mesh.OriginalEntityId(EntityKind::Cell, cell) == labels(cell, 0) &&
                                      (data->dimension == 2 ? type == Elem::Line2 : type == Elem::Tri3 || type == Elem::Quad4),
                                  "invalid native wall source cell");
            if (data->supportsClassification)
            {
                const auto section = labels(cell, 3), bc = labels(cell, 4), body = labels(cell, 5);
                DNDS_check_throw_info(section >= 0 && size_t(section) < data->labels.size() &&
                                          data->labels[section].kind == BoundaryLabelKind::Section &&
                                          (bc == -1 || (bc >= 0 && size_t(bc) < data->labels.size() && data->labels[bc].kind == BoundaryLabelKind::BoundaryCondition)) &&
                                          (body == -1 || std::any_of(data->bodies.begin(), data->bodies.end(), [&](const auto &b)
                                                                     { return b.id == body; })),
                                      "invalid wall section, patch or body");
            }
            data->pieceCells.insert(data->pieceCells.end(), type == Elem::Quad4 ? 4 : 1, cell);
        }
        const auto rows = data->pieceCells.size();
        data->records = Runtime::Array<index>(Runtime::RowLayout::Dense(rows, 7));
        data->errors = Runtime::Array<real>(Runtime::RowLayout::Dense(rows, 1));
        {
            auto records = data->records.Write();
            auto errors = data->errors.Write();
            size_t row = 0;
            std::set<index> ids;
            for (index cell = 0; cell < mesh.NumCell(); ++cell)
            {
                const auto type = view.GetCellInfo(cell).getElemType();
                real error = 0;
                const int pieces = type == Elem::Quad4 ? 4 : 1;
                if (pieces == 4)
                {
                    tSmallCoords coords;
                    view.GetCoordsOnCell(cell, coords);
                    const auto center = QuadCenter(coords);
                    data->centers.emplace(cell, center.first);
                    error = center.second;
                }
                if (data->symmetry && labels(cell, 5) >= 0)
                {
                    const auto body = std::find_if(data->bodies.begin(), data->bodies.end(),
                                                   [&](const auto &b)
                                                   { return b.id == labels(cell, 5); });
                    DNDS_check_throw_info(body != data->bodies.end(), "missing symmetry wall body metadata");
                    error = std::max(error, body->maximumRepresentationError);
                }
                const index first = labels(cell, 1);
                DNDS_check_throw_info(first >= 0 && first <= data->globalPrimitives - pieces, "wall primitive ID out of range");
                for (int piece = 0; piece < pieces; ++piece, ++row)
                {
                    DNDS_check_throw_info(ids.insert(first + piece).second, "duplicate wall primitive ID");
                    records.View()(row, 0) = first + piece;
                    for (int j = 1; j < 5; ++j)
                        records.View()(row, j) = labels(cell, j + 1);
                    records.View()(row, 5) = index(type);
                    records.View()(row, 6) = piece;
                    if (!data->supportsClassification)
                    {
                        records.View()(row, 2) = 0;
                        records.View()(row, 6) = labels(cell, 3);
                    }
                    errors.View()(row, 0) = error;
                }
            }
        }
        data->recordRead.emplace(data->records.Read());
        data->errorRead.emplace(data->errors.Read());
        data->recordView = data->recordRead->View();
        data->errorView = data->errorRead->View();
        BoundaryGeometry result(data);
        for (index row = 0; row < result.Size(); ++row)
        {
            const auto piece = result.Geometry(row);
            const auto measure = Q::SurfaceSimplexMeasure(Q::P1GeometryView(piece.Type(), piece.points.data(), data->dimension));
            DNDS_check_throw_info(std::isfinite(measure.upper) && measure.upper > 0, "degenerate or unrepresentable wall primitive");
        }
        return result;
    }

    bool BoundaryGeometry::SupportsClassification() const { return _data->supportsClassification; }
    int BoundaryGeometry::PhysicalDimension() const { return _data->dimension; }
    index BoundaryGeometry::Size() const { return _data->recordView.RowCount(); }
    index BoundaryGeometry::GlobalPrimitiveCount() const { return _data->globalPrimitives; }
    index BoundaryGeometry::GlobalSourceElementCount() const { return _data->globalSourceElements; }
    const std::vector<BoundaryLabel> &BoundaryGeometry::Labels() const { return _data->labels; }
    const std::vector<BoundaryBody> &BoundaryGeometry::Bodies() const { return _data->bodies; }
    const std::optional<BoundarySymmetry> &BoundaryGeometry::Symmetry() const { return _data->symmetry; }
    bool BoundaryGeometry::SelfIntersectionChecked() const { return _data->selfIntersectionChecked; }
    BoundaryPrimitive BoundaryGeometry::Primitive(index row) const
    {
        DNDS_check_throw_info(row >= 0 && row < Size(), "boundary row outside snapshot");
        const auto values = _data->recordView[row];
        return {values[0], values[1], values[2], values[3], values[4], Elem::ElemType(values[5]), values[6]};
    }
    BoundarySimplex BoundaryGeometry::Geometry(index row) const
    {
        const auto record = Primitive(row);
        const index cell = _data->pieceCells[size_t(row)];
        tSmallCoords coords;
        _data->mesh->GetCoordsOnCell(cell, coords);
        BoundarySimplex simplex;
        if (record.sourceType == Elem::Quad4)
        {
            simplex.points.resize(3, 3);
            simplex.points.col(0) = coords.col(record.piece);
            simplex.points.col(1) = coords.col((record.piece + 1) % 4);
            simplex.points.col(2) = _data->centers.at(cell);
        }
        else
            simplex.points = coords;
        return simplex;
    }
    BoundarySimplex BoundaryGeometry::PredicateGeometry(index row) const
    {
        auto simplex = Geometry(row);
        if (_data->symmetry && Primitive(row).bodyId >= 0)
            for (index node = 0; node < simplex.points.cols(); ++node)
                simplex.points.col(node) = _data->symmetry->Snap(simplex.points.col(node));
        return simplex;
    }
    const UnstructuredMesh &BoundaryGeometry::Mesh() const { return *_data->mesh; }
    const Runtime::Array<index> &BoundaryGeometry::CellLabels() const { return _data->cellLabels; }
    Runtime::Array<real> BoundaryGeometry::ExchangeCoordinates(const Runtime::RowTransferPlan &route) const
    {
        std::vector<std::vector<index>> send;
        std::vector<index> rows;
        Runtime::Array<real> packed;
        route.Context()->LocalStage([&]
                                    {
            DNDS_check_throw_info(route.SourceRows()==Size(),"boundary exchange source mismatch");
            send=route.SendRows();
            std::map<index,index> slots;
            for(auto &peer:send)
                for(auto &row:peer)
                {
                    auto [it,added]=slots.emplace(row,index(rows.size()));
                    if(added) rows.push_back(row);
                    row=it->second;
                }
            const auto width=3*PhysicalDimension();
            packed=Runtime::Array<real>(Runtime::RowLayout::Dense(rows.size(),width));
            auto write=packed.Write();
            for(size_t i=0;i<rows.size();++i)
            {
                const auto piece=Geometry(rows[i]);
                std::copy_n(piece.points.data(),width,write.BorrowRow(i).data());
            } });
        auto packRoute = Runtime::RowTransferPlan::Known(route.Context(), index(rows.size()), route.DestinationRows(),
                                                         std::move(send), route.ReceiveRows());
        return Setup::Transfer(packRoute, packed);
    }
    real BoundaryGeometry::RepresentationError(index row) const
    {
        DNDS_check_throw_info(row >= 0 && row < Size(), "boundary row outside snapshot");
        return _data->errorView(row, 0);
    }
    const Runtime::Array<index> &BoundaryGeometry::Records() const { return _data->records; }
    const Runtime::Array<real> &BoundaryGeometry::RepresentationErrors() const { return _data->errors; }
    bool BoundaryGeometry::IsDistributed() const
    {
        DNDS_check_throw_info(_data, "boundary geometry was moved");
        return bool(_data->distribution);
    }
    std::shared_ptr<const void> BoundaryGeometry::Publication() const
    {
        DNDS_check_throw_info(_data, "boundary geometry was moved");
        return _data;
    }
    std::shared_ptr<Runtime::CommunicationContext> BoundaryGeometry::DistributionContext() const
    {
        DNDS_check_throw_info(_data, "boundary geometry was moved");
        return _data->distribution;
    }
    void BoundaryGeometry::ValidateDistributedFor(const Runtime::CommunicationContext &context) const
    {
        DNDS_check_throw_info(_data && _data->distribution, "distributed boundary queries require collectively assigned owned rows, not serial or replicated input");
        int relation = MPI_UNEQUAL;
        DNDS_check_throw_info(MPI_Comm_compare(_data->distribution->Communicator(), context.Communicator(), &relation) == MPI_SUCCESS &&
                                  (relation == MPI_IDENT || relation == MPI_CONGRUENT),
                              "boundary ownership context has different ranks or ordering");
    }
}
