#pragma once

#include "Geom/Cartesian/CartesianCellSpace.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "DNDS/Runtime/Array/ArrayView.hpp"
#include <algorithm>
#include <type_traits>
#include <variant>

namespace DNDS::Geom
{
    /// Pointwise reference map. Face derivatives use the first d-1 columns.
    /// The canonical unit normal belongs to the stored face frame.
    struct MeshPointMap
    {
        tPoint point = tPoint::Zero();
        tJacobi derivative = tJacobi::Zero();
        tPoint normal = tPoint::Zero();
        real measure = 0;
    };

    /// Borrowed CPU view. Only owned rows have guaranteed cell-face closure.
    class MeshFacadeView
    {
        using Native = std::variant<UnstructuredMeshView, Cartesian::CartesianMeshView<2>, Cartesian::CartesianMeshView<3>>;
        Native _native;
        CellFaceIncidenceView _incidence;
        int _dim;
        index _owned, _local, _faces;

        void CheckIncidence() const
        {
            _incidence.ValidateDevice(Runtime::Device::Host());
            DNDS_check_throw_info(_owned >= 0 && _local >= _owned && _faces >= 0 &&
                                      _incidence.cellFaces.owned.RowCount() == _owned &&
                                      _incidence.faceCells.RowCount() == _faces && _incidence.faceInfo.RowCount() == _faces,
                                  "mesh facade requires complete owned incidence");
        }
        void CheckCell(index cell) const
        {
            DNDS_check_throw_info(cell >= 0 && cell < _local, "cell outside mesh");
        }
        void CheckFace(index face) const
        {
            DNDS_check_throw_info(face >= 0 && face < _faces, "face outside mesh");
        }

        static MeshPointMap Map(const UnstructuredMeshView &view, index row, bool face, const tPoint &reference)
        {
            const auto element = face ? view.GetFaceElement(row) : view.GetCellElement(row);
            tSmallCoords coordinates;
            if (face)
                view.GetCoordsOnFace(row, coordinates);
            else
                view.GetCoordsOnCell(row, coordinates);
            Elem::tD01Nj shape;
            element.GetD01Nj(reference, shape);
            MeshPointMap result;
            result.point = Elem::PPhysicsCoordD01Nj(coordinates, shape);
            result.derivative = Elem::ShapeJacobianCoordD01Nj(coordinates, shape);
            if (face)
            {
                result.normal = view.Dimension() == 2 ? FacialJacobianToNormVec<2>(result.derivative) : FacialJacobianToNormVec<3>(result.derivative);
                result.measure = result.normal.norm();
                DNDS_check_throw_info(result.measure > 0, "degenerate face differential");
                result.normal /= result.measure;
            }
            else
                result.measure = std::abs(view.Dimension() == 2 ? result.derivative.topLeftCorner<2, 2>().determinant() : result.derivative.determinant());
            return result;
        }
        template <int dim>
        static MeshPointMap Map(const Cartesian::CartesianMeshView<dim> &view, index row, bool face, const tPoint &reference)
        {
            MeshPointMap result;
            if (face)
            {
                Cartesian::Point<dim - 1> eta;
                std::copy_n(reference.data(), dim - 1, eta.begin());
                const auto point = view.FacePoint(row, eta);
                const auto geometry = view.FaceGeometry(row);
                const auto tangents = view.FaceTangents(row);
                const double half = .5 * view.FaceSide(row);
                for (int i = 0; i < dim; ++i)
                {
                    result.point[i] = point[i];
                    result.normal[i] = geometry.normal[i];
                    for (int j = 0; j < dim - 1; ++j)
                        result.derivative(i, j) = tangents[j][i] * half;
                }
                result.measure = view.FaceJacobian(row);
            }
            else
            {
                Cartesian::Point<dim> xi;
                std::copy_n(reference.data(), dim, xi.begin());
                const auto point = view.CellPoint(row, xi);
                const double half = .5 * view.CellSide(row);
                for (int i = 0; i < dim; ++i)
                {
                    result.point[i] = point[i];
                    for (int j = 0; j < dim; ++j)
                        result.derivative(i, j) = view.root.axes[i][j] * half;
                }
                result.measure = view.CellJacobian(row);
            }
            return result;
        }

    public:
        explicit MeshFacadeView(UnstructuredMeshView view)
            : _native(view), _incidence(view.CellFaceIncidences()), _dim(view.Dimension()),
              _owned(view.NumCell()), _local(view.NumCellProc()), _faces(view.NumFaceProc())
        {
            DNDS_check_throw_info(_dim == 2 || _dim == 3, "mesh facade requires 2D or 3D");
            DNDS_check_throw_info(view.HasRelation(MeshRelation::CellFaces) && view.HasRelation(MeshRelation::FaceCells) &&
                                      view.HasRelation(MeshRelation::FaceNodes),
                                  "mesh facade requires a face-enabled native read");
            CheckIncidence();
        }
        template <int dim>
        explicit MeshFacadeView(Cartesian::CartesianMeshView<dim> view)
            : _native(view), _dim(dim), _owned(view.ownedCells),
              _local(view.localCells), _faces(view.localFaces)
        {
            Runtime::ValidateViewDevices(Runtime::Device::Host(), view.cellKeys, view.faceKeys, view.normalSigns);
            DNDS_check_throw_info(view.publicationIdentity && view.ownedFaces >= 0 && view.ownedFaces <= _faces &&
                                      view.cellKeys.RowCount() == _local && view.normalSigns.RowCount() == _faces &&
                                      view.faceKeys.RowCount() == _faces && view.faceCells.RowCount() == _faces &&
                                      view.faceInfo.RowCount() == _faces,
                                  "mesh facade requires a complete Cartesian read");
            _incidence = view.Incidence();
            CheckIncidence();
        }

        int Dimension() const { return _dim; }
        index NumOwned() const { return _owned; }
        index NumLocal() const { return _local; }
        index NumFaces() const { return _faces; }
        auto CellFaces(index cell) const
        {
            DNDS_check_throw_info(cell >= 0 && cell < _owned, "cell incidence requires an owned row");
            return _incidence.CellFaces(cell);
        }
        auto FaceCells(index face) const
        {
            CheckFace(face);
            const auto parents = _incidence.FaceCells(face);
            DNDS_check_throw_info(parents[0] >= 0 && parents[0] < _local &&
                                      ((parents[1] >= 0 && parents[1] < _local) || parents[1] == UnInitIndex),
                                  "face parent outside requested closure");
            return parents;
        }
        index FaceAt(index cell, rowsize slot) const
        {
            const auto faces = CellFaces(cell);
            DNDS_check_throw_info(slot >= 0 && size_t(slot) < faces.size(), "invalid cell-face slot");
            CheckFace(faces[slot]);
            return faces[slot];
        }
        bool IsBack(index cell, rowsize slot) const { return _incidence.CellIsFaceBack(cell, FaceAt(cell, slot), slot); }
        index Neighbor(index cell, rowsize slot) const { return _incidence.CellFaceOther(cell, FaceAt(cell, slot), slot); }
        int Zone(index face) const
        {
            CheckFace(face);
            return _incidence.GetFaceZone(face);
        }
        Elem::ElemType CellType(index cell) const
        {
            CheckCell(cell);
            if (const auto *u = std::get_if<UnstructuredMeshView>(&_native))
                return u->GetCellElement(cell).type;
            return _dim == 2 ? Elem::Quad4 : Elem::Hex8;
        }
        Elem::ElemType FaceType(index face) const
        {
            CheckFace(face);
            return _incidence.faceInfo(face, 0).getElemType();
        }
        MeshPointMap CellMap(index cell, const tPoint &reference) const
        {
            CheckCell(cell);
            return std::visit([&](const auto &view)
                              { return Map(view, cell, false, reference); }, _native);
        }
        MeshPointMap FaceMap(index face, const tPoint &reference) const
        {
            FaceCells(face);
            return std::visit([&](const auto &view)
                              { return Map(view, face, true, reference); }, _native);
        }
        /// Differential in the incident cell image, with its outward normal.
        MeshPointMap IncidenceMap(index cell, rowsize slot, const tPoint &reference) const
        {
            const auto face = FaceAt(cell, slot);
            auto result = FaceMap(face, reference);
            const bool back = IsBack(cell, slot);
            std::visit([&](const auto &view)
                       {
                using View = std::decay_t<decltype(view)>;
                if constexpr (!std::is_same_v<View, UnstructuredMeshView>)
                {
                    constexpr int dim = int(std::tuple_size<decltype(view.root.origin)>::value);
                    Cartesian::Point<dim - 1> eta;
                    std::copy_n(reference.data(), dim - 1, eta.begin());
                    const auto point = view.FacePointInParent(face, back ? 0u : 1u, eta);
                    for (int axis = 0; axis < dim; ++axis) result.point[axis] = point[axis];
                } }, _native);
            if (back)
                return result;
            result.normal = -result.normal;
            const auto *u = std::get_if<UnstructuredMeshView>(&_native);
            const int zone = Zone(face);
            if (u && u->IsPeriodic() && FaceIDIsPeriodic(zone))
            {
                const auto &periodic = u->Periodic();
                if (FaceIDIsPeriodicMain(zone))
                {
                    result.point = periodic.TransCoord(result.point, zone);
                    result.derivative = periodic.TransVector(result.derivative, zone);
                    result.normal = periodic.TransVector(result.normal, zone);
                }
                else
                {
                    result.point = periodic.TransCoordBack(result.point, zone);
                    result.derivative = periodic.TransVectorBack(result.derivative, zone);
                    result.normal = periodic.TransVectorBack(result.normal, zone);
                }
            }
            return result;
        }
    };

    class MeshFacade
    {
        using Source = std::variant<std::shared_ptr<UnstructuredMesh>, Cartesian::CartesianCellSpace<2>, Cartesian::CartesianCellSpace<3>>;
        Source _source;

    public:
        explicit MeshFacade(std::shared_ptr<UnstructuredMesh> mesh) : _source(mesh)
        {
            DNDS_check_throw_info(mesh, "missing mesh facade source");
        }
        template <int dim>
        explicit MeshFacade(Cartesian::CartesianCellSpace<dim> space) : _source(std::move(space)) {}
        /// Setup dispatch retains the concrete owner. Numerical loops use the
        /// read visitor instead; no backend-erased geometry cache is created.
        template <class F>
        decltype(auto) VisitSource(F &&fn) const
        {
            return std::visit(std::forward<F>(fn), _source);
        }

        class Read
        {
            friend class MeshFacade;
            using Lease = std::variant<MeshReadAccess, Cartesian::CartesianTreeMesh<2>::Read, Cartesian::CartesianTreeMesh<3>::Read>;
            Lease _lease;
            EntitySpace _cells;
            EntitySpace::NumberingRead _numbering;
            Runtime::ExecutionContext _context;

            Read(const std::shared_ptr<UnstructuredMesh> &mesh, const MeshReadRequirements &requirements,
                 Runtime::ExecutionContext context)
                : _lease(mesh->AcquireRead(requirements, context)), _cells(mesh->Entities(EntityKind::Cell)),
                  _numbering(_cells.ReadNumbering()), _context(context) {}
            template <int dim>
            Read(const Cartesian::CartesianCellSpace<dim> &space, const MeshReadRequirements &requirements,
                 Runtime::ExecutionContext context)
                : _lease(space.Mesh().AcquireRead(context)), _cells(space.Cells()),
                  _numbering(_cells.ReadNumbering()), _context(context)
            {
                DNDS_check_throw_info(!requirements.edges && !requirements.inverse && !requirements.wallDistance &&
                                          !requirements.cellFaceNeighbors,
                                      "Cartesian facade cannot provide requested unstructured groups");
            }

        public:
            const EntitySpace &Cells() const { return _cells; }
            template <class F>
            decltype(auto) VisitTyped(F &&fn) const
            {
                return std::visit([&](const auto &lease) -> decltype(auto)
                                  { return fn(lease.HostView()); }, _lease);
            }
            /// Dispatch once on the host to a borrowed device-callable view.
            /// The visitor may submit a typed kernel; it must retain this read
            /// through completion. No placement or pointwise variant dispatch.
            template <class F>
            decltype(auto) VisitKernelTyped(F &&fn) const
            {
                return std::visit([&](const auto &lease) -> decltype(auto)
                                  {
                    if constexpr (std::is_same_v<std::decay_t<decltype(lease)>, MeshReadAccess>)
                        return fn(_context.device == Runtime::Device::Host() ? lease.HostView() : lease.DeviceView());
                    else
                        return fn(lease.View()); }, _lease);
            }
            void Complete(Runtime::Completion completion)
            {
                std::visit([&](auto &lease)
                           { lease.Complete(completion); }, _lease);
            }
            void Wait()
            {
                std::visit([](auto &lease)
                           { lease.Wait(); }, _lease);
            }
            MeshFacadeView HostView() const DNDS_LIFETIME_BOUND
            {
                return VisitTyped([](const auto &view)
                                  { return MeshFacadeView(view); });
            }
        };
        Read AcquireRead(MeshReadRequirements requirements = MeshReadRequirements::CellFlux(),
                         Runtime::ExecutionContext context = Runtime::ExecutionContext::Host()) const
        {
            requirements.faces = true;
            return std::visit([&](const auto &source)
                              { return Read(source, requirements, context); }, _source);
        }
    };
}
