#pragma once

#include "CFV/Plans/QuadratureLayout.hpp"
#include "CFV/Plans/CartesianNumericalTopology.hpp"
#include "CFV/Plans/CartesianPeriodicFrame.hpp"
#include "CFV/Plans/CartesianRadialGeometry.hpp"

namespace DNDS::CFV
{
    /// Arithmetic FV geometry over one retained Cartesian topology. The only
    /// numerical tables are shared reference rules, independent of mesh size.
    /// The enclosing FiniteVolumeRead owns all borrowed input through execution.
    template <int dim>
    struct CartesianFiniteVolumeView
    {
        static constexpr int Dimension = dim;
        Geom::Cartesian::CartesianMeshKernelView<dim> mesh;
        Geom::GeometryRows<real, 4, false> faceRule, cellRule;
        UniformQuadratureView<LocalIndex> facePoints, cellPoints;
        Geom::TreeOverset::ActiveCellFacesView activeFaces;
        bool hasFacePenaltyDistances = false;
        bool axisymmetric = false;

        DNDS_HD_INLINE CartesianNumericalTopologyView<dim> NumericalTopology() const { return {mesh, activeFaces, false}; }
        /// Only borrow from a live lvalue. NumericalTopology() remains the
        /// owning metadata snapshot for plan construction and placement.
        DNDS_HD_INLINE CartesianNumericalTopologyRef<dim> BorrowTopology() const & { return {mesh, activeFaces}; }
        CartesianNumericalTopologyRef<dim> BorrowTopology() const && = delete;
        DNDS_HD_INLINE bool IsActive(index cell) const { return BorrowTopology().IsActive(cell); }

        void ValidateDevice(Runtime::Device expected) const
        {
            NumericalTopology().ValidateDevice(expected);
            Runtime::ValidateViewDevices(expected, faceRule, cellRule);
            facePoints.ValidateDevice(expected);
            cellPoints.ValidateDevice(expected);
            DNDS_check_throw_info(facePoints.ParentCount() == mesh.localFaces && cellPoints.ParentCount() == mesh.localCells &&
                                      faceRule.RowCount() > 0 && cellRule.RowCount() > 0 &&
                                      facePoints.TotalSamples() == mesh.localFaces * faceRule.RowCount() &&
                                      cellPoints.TotalSamples() == mesh.localCells * cellRule.RowCount(),
                                  "Cartesian FV quadrature extent differs from geometry");
        }
        DNDS_HD_INLINE index NumCellProc() const { return mesh.localCells; }
        DNDS_HD_INLINE bool Axisymmetric() const { return dim == 2 && axisymmetric; }
        DNDS_HD_INLINE real GetCellVol(index cell) const
        {
            const real volume = mesh.CellVolume(cell);
            return Axisymmetric() ? volume * mesh.CellCenter(cell)[1] : volume;
        }
        DNDS_HD_INLINE Geom::tPoint GetCellCent(index cell) const
        {
            const auto point = mesh.CellCenter(cell);
            Geom::tPoint result = Geom::tPoint::Zero();
            for (int axis = 0; axis < dim; ++axis)
                result[axis] = point[axis];
            return result;
        }
        DNDS_HD_INLINE Geom::tPoint GetCellBary(index cell) const { return CartesianCellBarycenter<dim>(mesh, cell, Axisymmetric()); }
        DNDS_HD_INLINE Geom::tPoint GetRadialMoment(index cell) const
        {
            return Axisymmetric() ? Geom::tPoint((GetCellCent(cell) - GetCellBary(cell)) / GetCellCent(cell)[1]) : Geom::tPoint::Zero();
        }
        DNDS_HD_INLINE real GetCellScale(index cell) const { return .5 * mesh.CellSide(cell); }
        /// Root-frame maximum box extent. No principal-axis eigensolve is needed.
        DNDS_DEVICE_CALLABLE real GetCellMaxLenScale(index cell) const
        {
            if (!Axisymmetric())
                return mesh.CellSide(cell);
            const Geom::tPoint offset = GetCellBary(cell) - GetCellCent(cell);
            real half = 0;
            for (int d = 0; d < dim; ++d)
            {
                real extent = std::abs(offset[d]);
                for (int k = 0; k < dim; ++k)
                    extent += .5 * mesh.CellSide(cell) * std::abs(mesh.root.axes[d][k]);
                half = std::fmax(half, extent);
            }
            return 2 * half;
        }
        DNDS_HD_INLINE index FaceQuadratureBegin(index face) const { return facePoints.Begin(face); }
        DNDS_HD_INLINE index FaceQuadratureEnd(index face) const { return facePoints.End(face); }
        DNDS_HD_INLINE Geom::tPoint GetFacePoint(index point) const
        {
            return GetFacePoint(point / faceRule.RowCount(), point);
        }
        /// A face-rooted traversal already knows the parent patch. Retain
        /// global quadrature numbering for the boundary and basis tables.
        DNDS_HD_INLINE Geom::tPoint GetFacePoint(index face, index point) const
        {
            const index q = point - FaceQuadratureBegin(face);
            Geom::Cartesian::Point<dim - 1> reference;
            for (int axis = 0; axis < dim - 1; ++axis)
                reference[axis] = faceRule(q, axis);
            const auto coordinate = mesh.FacePointInParent(face, 0, reference);
            Geom::tPoint result = Geom::tPoint::Zero();
            for (int axis = 0; axis < dim; ++axis)
                result[axis] = coordinate[axis];
            return result;
        }
        DNDS_HD_INLINE Geom::tPoint GetFaceNorm(index point) const { return GetFaceMeanNorm(point / faceRule.RowCount()); }
        DNDS_HD_INLINE real GetFaceWeight(index point) const
        {
            return GetFaceWeight(point / faceRule.RowCount(), point);
        }
        DNDS_HD_INLINE real GetFaceWeight(index face, index point) const
        {
            const real weight = mesh.FaceJacobian(face) * faceRule(point - FaceQuadratureBegin(face), 3);
            return Axisymmetric() ? weight * GetFacePoint(face, point)[1] : weight;
        }
        DNDS_HD_INLINE Geom::tPoint GetFaceCent(index face) const
        {
            const auto point = mesh.FacePointInParent(face, 0, {});
            Geom::tPoint result = Geom::tPoint::Zero();
            for (int axis = 0; axis < dim; ++axis)
                result[axis] = point[axis];
            return result;
        }
        DNDS_HD_INLINE Geom::tPoint GetFaceMeanNorm(index face) const
        {
            const auto normal = mesh.FaceGeometry(face).normal;
            Geom::tPoint result = Geom::tPoint::Zero();
            for (int axis = 0; axis < dim; ++axis)
                result[axis] = normal[axis];
            return result;
        }
        DNDS_HD_INLINE real GetFaceArea(index face) const
        {
            const real area = mesh.FaceGeometry(face).measure;
            return Axisymmetric() ? area * GetFaceCent(face)[1] : area;
        }
        DNDS_HD_INLINE CartesianPeriodicFrame<dim> Periodic() const { return CartesianPeriodicFrame<dim>::From(mesh); }
        /// Same volume/patch-area clamp as the stored FV baseline. A physical
        /// solid boundary uses only its active cell, even for parent-one walls.
        DNDS_DEVICE_CALLABLE real GetFacePenaltyDistance(index face, index point) const
        {
            return GetFacePenaltyDistance(face, point, BorrowTopology().FaceCells(face));
        }
        DNDS_HD_INLINE real GetFacePenaltyDistance(index face, index point, const std::array<index, 2> &parents) const
        {
            DNDS_HD_assert(hasFacePenaltyDistances && face >= 0 && face < mesh.localFaces &&
                           point >= FaceQuadratureBegin(face) && point < FaceQuadratureEnd(face));
            // Use the first numerical parent even for a routed interface
            // whose evaluation side is overridden by the receiving domain.
            const int side = parents[0] != UnInitIndex ? 0 : 1;
            const index own = parents[side], rawOther = parents[1 - side];
            DNDS_HD_assert(own != UnInitIndex);
            const bool boundary = rawOther == UnInitIndex;
            const real ownVolume = GetCellVol(own);
            if (!Axisymmetric())
            {
                // Tangential offsets on split patches and periodic translations
                // do not affect normal separation in the orthonormal root frame.
                const real sideLength = mesh.CellSide(own);
                const real projection = boundary ? sideLength : .5 * (sideLength + mesh.CellSide(rawOther));
                const real scale = 2 * (boundary ? ownVolume : std::fmin(ownVolume, GetCellVol(rawOther))) / GetFaceArea(face);
                const real distance = std::fmax(.25 * scale, std::fmin(2 * scale, projection));
                return boundary ? .5 * distance : distance;
            }
            real area = 0;
            Geom::tPoint center = Geom::tPoint::Zero();
            for (index q = FaceQuadratureBegin(face); q < FaceQuadratureEnd(face); ++q)
            {
                const real weight = GetFaceWeight(face, q);
                area += weight;
                center += weight * GetFacePoint(face, q);
            }
            center = area > 0 ? Geom::tPoint(center / area) : GetFaceCent(face);
            const real scale = area > 0 ? 2 * (boundary ? ownVolume : std::fmin(ownVolume, GetCellVol(rawOther))) / area : GetCellScale(own);
            const auto periodic = Periodic();
            const Geom::tPoint delta = boundary ? Geom::tPoint(2 * (periodic.FacePoint(face, side, center) - GetCellBary(own)))
                                                : Geom::tPoint(periodic.OtherPoint(face, side, GetCellBary(rawOther)) - GetCellBary(own));
            const real projection = std::abs(delta.dot(GetFaceMeanNorm(face)));
            const real distance = std::fmax(.25 * scale, std::fmin(2 * scale, projection));
            return boundary ? .5 * distance : distance;
        }
        DNDS_HD_INLINE index CellQuadratureBegin(index cell) const { return cellPoints.Begin(cell); }
        DNDS_HD_INLINE index CellQuadratureEnd(index cell) const { return cellPoints.End(cell); }
        DNDS_HD_INLINE Geom::tPoint GetCellPoint(index point) const
        {
            const index count = cellRule.RowCount(), cell = point / count, q = point % count;
            Geom::Cartesian::Point<dim> reference;
            for (int axis = 0; axis < dim; ++axis)
                reference[axis] = cellRule(q, axis);
            const auto coordinate = mesh.CellPoint(cell, reference);
            Geom::tPoint result = Geom::tPoint::Zero();
            for (int axis = 0; axis < dim; ++axis)
                result[axis] = coordinate[axis];
            return result;
        }
        DNDS_HD_INLINE real GetCellWeight(index point) const
        {
            const index count = cellRule.RowCount();
            const real weight = mesh.CellJacobian(point / count) * cellRule(point % count, 3);
            return Axisymmetric() ? weight * GetCellPoint(point)[1] : weight;
        }
    };
}
