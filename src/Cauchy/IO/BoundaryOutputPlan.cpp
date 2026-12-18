#include "Cauchy/IO/BoundaryOutputPlan.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    namespace
    {
        template <class Corners, class Coordinates>
        BoundaryOutputGeometry ActivePatches(const std::shared_ptr<R::CommunicationContext> &context,
                                             const std::vector<BoundaryOutputRow> &sourceRows,
                                             std::vector<std::pair<int, std::string>> names,
                                             Corners corners, Coordinates coordinates)
        {
            const MPIInfo mpi(context->Communicator());
            const index rows = index(sourceRows.size());
            auto patches = std::make_shared<Geom::NativeMeshOutput>();
            context->LocalStage([&]
                                {
                patches->offsets.resize(rows+1);
                patches->types.resize(rows);
                for (index row=0;row<rows;++row)
                {
                    const index width = corners(sourceRows[row]);
                    DNDS_check_throw_info(width >= 2 && width <= 4,"expected a P1 boundary patch");
                    patches->types[row] = width == 2 ? 3 : width == 3 ? 5 : 9;
                    patches->offsets[row+1] = CheckedSize::Add(patches->offsets[row],width);
                } });
            const auto points = patches->offsets.back();
            const auto counts = Geom::Setup::GatherRankMetadata(context, std::array<uint64_t, 2>{uint64_t(rows), uint64_t(points)});
            BoundaryOutputGeometry result;
            auto zones = std::make_shared<std::vector<int>>(rows);
            context->LocalStage([&]
                                {
                for (int rank = 0; rank < mpi.size; ++rank)
                {
                    if (rank == mpi.rank)
                    {
                        patches->cellOffset = patches->globalCells;
                        patches->nodeOffset = patches->globalNodes;
                    }
                    patches->globalCells = CheckedSize::Add(patches->globalCells,index(counts[rank][0]));
                    patches->globalNodes = CheckedSize::Add(patches->globalNodes,index(counts[rank][1]));
                }
                patches->globalConnectivity = patches->globalNodes;
                patches->coordinates = R::Array<real>(R::RowLayout::Dense(points,3));
                patches->pointSourceRows.resize(points);
                patches->connectivity.resize(points);
                result.rows = R::Array<BoundaryOutputRow>(R::RowLayout::Dense(rows,1));
                result.normals = R::Array<real>(R::RowLayout::Dense(rows,3));
                auto xyz = patches->coordinates.Write();
                auto rowWrite = result.rows.Write();
                auto normalWrite = result.normals.Write();
                for (index row=0;row<rows;++row)
                {
                    auto selected = sourceRows[row];
                    Geom::tSmallCoords face;
                    coordinates(selected,face);
                    const auto begin = patches->offsets[row];
                    DNDS_check_throw_info(begin+face.cols()==patches->offsets[row+1],"inconsistent output patch width");
                    if (face.cols()>2)
                    {
                        const Geom::tPoint cross = Geom::tPoint(face.col(1)-face.col(0)).cross(Geom::tPoint(face.col(face.cols()-1)-face.col(0)));
                        if (cross.dot(Eigen::Map<const Geom::tPoint>(selected.normal.data())) < 0)
                            face.col(1).swap(face.col(face.cols()-1));
                    }
                    rowWrite.View()(row,0) = selected;
                    (*zones)[row] = selected.zone;
                    for (int a=0;a<3;++a) normalWrite.View()(row,a) = selected.normal[a]*selected.area;
                    for (index corner=0;corner<face.cols();++corner)
                    {
                        const index point=begin+corner;
                        for (int a=0;a<3;++a) xyz.View()(point,a)=face(a,corner);
                        patches->pointSourceRows[point]=point;
                        patches->connectivity[point]=patches->nodeOffset+point;
                    }
                }
                for (auto &offset:patches->offsets) offset += patches->nodeOffset; });
            result.zones = std::move(zones);
            result.names = std::make_shared<const std::vector<std::pair<int, std::string>>>(std::move(names));
            result.patches = std::move(patches);
            return result;
        }

        template <int dim>
        BoundaryOutputGeometry CartesianPatches(const CartesianDomainSource<dim> &source,
                                                const Geom::TreeOverset::ActiveCellFaces &activity, const std::vector<BoundaryOutputRow> &rows,
                                                std::vector<std::pair<int, std::string>> names)
        {
            const auto &mesh = source.space.Mesh();
            const auto meshRead = mesh.AcquireRead();
            const auto view = meshRead.HostView();
            const auto solidRead = activity.AcquireRead();
            const auto solid = solidRead.HostView();
            static constexpr index width = 1 << (dim - 1);
            return ActivePatches(mesh.Topology().Context(), rows, std::move(names), [](const auto &)
                                 { return width; }, [&](BoundaryOutputRow &selected, Geom::tSmallCoords &face)
                                 {
                    DNDS_check_throw_info(selected.cell >= 0 && selected.cell < view.ownedCells && solid.IsActive(selected.cell) &&
                        selected.face >= 0 && selected.face < view.localFaces, "Cartesian output requires an owned active boundary parent");
                    const auto parents=view.FaceCells(selected.face);
                    const unsigned parent=parents[0]==selected.cell ? 0u : 1u;
                    DNDS_check_throw_info(parents[parent]==selected.cell &&
                        (parents[1-parent]==UnInitIndex || !solid.IsActive(parents[1-parent])), "invalid output boundary");
                    constexpr unsigned order[]{0,1,3,2};
                    face.setZero(3,width);
                    for (index corner=0;corner<width;++corner)
                    {
                        Geom::Cartesian::Point<dim-1> reference{};
                        for (int a=0;a<dim-1;++a) reference[a]=((order[corner]>>a)&1u) ? 1 : -1;
                        const auto world=view.FacePointInParent(selected.face,parent,reference);
                        for (int a=0;a<dim;++a) face(a,corner)=world[a];
                    }
                    selected.centerNormal=true; });
        }
    }

    BoundaryOutputGeometry BoundaryOutputGeometry::FromActiveFaces(const PreparedDomainGeometry &geometry,
                                                                   const std::vector<BoundaryOutputRow> &rows,
                                                                   std::vector<std::pair<int, std::string>> names)
    {
        return geometry.VisitSource([&](const auto &source) -> BoundaryOutputGeometry
                                    {
            if constexpr (std::is_same_v<std::decay_t<decltype(source)>, ssp<Geom::UnstructuredMesh>>)
            {
                DNDS_check_throw_info(geometry.Activity(), "active patch output needs an activity publication");
                const auto read=source->AcquireRead(Geom::MeshReadRequirements::CellFlux());
                const auto view=read.HostView();
                return ActivePatches(geometry.Activity()->Cells().Communication(),rows,std::move(names),
                    [&](const auto &selected){return view.GetFaceElement(selected.face).GetNumNodes();},
                    [&](const auto &selected,Geom::tSmallCoords &coords)
                    {
                        view.GetCoordsOnFace(selected.face,coords);
                        if (view.FaceCells(selected.face)[0]!=selected.cell && coords.cols()==2) coords.col(0).swap(coords.col(1));
                    });
            }
            else return CartesianPatches(source, geometry.Activity() ? *geometry.Activity() : source.solid.Faces(), rows, std::move(names)); });
    }
    R::Array<real> BoundaryOutputGeometry::InFileOrder(R::Array<real> source, std::shared_ptr<R::CommunicationContext> io) const
    {
        if (!route)
            return source;
        const MPIInfo mpi(io->Communicator());
        std::optional<R::RowTransferPlan> writerRoute;
        if (route->Context() != io)
        {
            int relation = MPI_UNEQUAL;
            MPI_Comm_compare(route->Communicator(), mpi.comm, &relation);
            DNDS_check_throw_info(relation == MPI_IDENT || relation == MPI_CONGRUENT, "boundary output requires the mesh rank order");
            writerRoute.emplace(R::RowTransferPlan::Known(io, route->SourceRows(), route->DestinationRows(), route->SendRows(), route->ReceiveRows()));
        }
        const auto &active = writerRoute ? *writerRoute : *route;
        R::Array<real> destination;
        MPI::LocalStage(mpi, [&]
                        { destination = R::Array<real>(R::RowLayout::Dense(route->DestinationRows(), source.Layout().Width())); });
        R::PayloadPlan payload(active, source.Layout(), destination.Layout(), R::ElementSchema::For<real>());
        R::TransferOptions options;
        options.mode = R::TransferMode::Transient;
        options.context = io;
        payload.Bind(source, destination, R::TransferTransport::Direct, options).Begin().Wait();
        return destination;
    }
}
