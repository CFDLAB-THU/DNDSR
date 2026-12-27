#pragma once

#include "CFV/Plans/FiniteVolumePlan.hpp"

namespace DNDS::Cauchy
{
    /// Arithmetic projection of physical-solid topology. Material parent slots
    /// remain stable; a solid parent is absent only in the numerical projection.
    template <int dim>
    struct CartesianStencilTopologyView
    {
        CFV::CartesianNumericalTopologyView<dim> numerical;
        void ValidateDevice(Runtime::Device device) const { numerical.ValidateDevice(device); }
        DNDS_HD_INLINE bool IsActive(index cell) const { return numerical.IsActive(cell); }
        DNDS_HD_INLINE auto CellFaces(index cell) const { return numerical.Faces(cell); }
        DNDS_HD_INLINE auto RawFaceCells(index face) const { return numerical.mesh.FaceCells(face); }
        DNDS_HD_INLINE std::array<index, 2> FaceCells(index face) const
        {
            return numerical.FaceCells(face);
        }
        DNDS_HD_INLINE auto Incidence(index cell, rowsize slot) const { return numerical.FaceInfo(cell, slot); }
        DNDS_HD_INLINE index CellFaceOther(index cell, index face, rowsize slot) const { return numerical.Other(cell, face, slot); }
        DNDS_HD_INLINE bool CellIsFaceBack(index cell, index face, rowsize slot) const { return numerical.Back(cell, face, slot); }
        DNDS_HD_INLINE int GetFaceZone(index face) const { return numerical.mesh.GetFaceZone(face); }
        DNDS_HD_INLINE bool IsPeriodic() const { return numerical.mesh.periodic.Mask() != 0; }
    };

    template <int dim>
    struct CartesianStencilMetricView
    {
        CFV::CartesianFiniteVolumeView<dim> geometry;
        CFV::CartesianPeriodicFrame<dim> periodic;
        real worldExtentFactor = 1;
        void ValidateDevice(Runtime::Device device) const { geometry.ValidateDevice(device); }
        DNDS_HD_INLINE const CFV::CartesianFiniteVolumeView<dim> &Geometry() const { return geometry; }
        DNDS_HD_INLINE auto NumericalTopology() const { return geometry.NumericalTopology(); }
        DNDS_HD_INLINE bool IsActive(index cell) const { return geometry.IsActive(cell); }
        DNDS_HD_INLINE index NumCellProc() const { return geometry.NumCellProc(); }
        DNDS_HD_INLINE real GetCellVol(index cell) const { return geometry.GetCellVol(cell); }
        DNDS_HD_INLINE Geom::tPoint GetCellCent(index cell) const { return geometry.GetCellCent(cell); }
        DNDS_HD_INLINE Geom::tPoint GetCellBary(index cell) const { return geometry.GetCellBary(cell); }
        DNDS_HD_INLINE real GetCellScale(index cell) const { return geometry.GetCellScale(cell); }
        DNDS_HD_INLINE real GetCellMaxLenScale(index cell) const { return worldExtentFactor * geometry.GetCellMaxLenScale(cell); }
        DNDS_HD_INLINE Geom::tPoint FaceDisplacement(index cell, index face, int side) const
        {
            return CFV::CartesianFaceDisplacement<dim>(geometry.mesh, cell, face, unsigned(side), geometry.Axisymmetric());
        }
        DNDS_HD_INLINE index FaceQuadratureBegin(index face) const { return geometry.FaceQuadratureBegin(face); }
        DNDS_HD_INLINE index FaceQuadratureEnd(index face) const { return geometry.FaceQuadratureEnd(face); }
        DNDS_HD_INLINE Geom::tPoint GetFacePoint(index face, index point) const { return geometry.GetFacePoint(face, point); }
        DNDS_HD_INLINE Geom::tPoint GetFaceNorm(index face, index) const { return geometry.GetFaceMeanNorm(face); }
        DNDS_HD_INLINE real GetFaceWeight(index face, index point) const { return geometry.GetFaceWeight(face, point); }
        DNDS_HD_INLINE Geom::tPoint GetFacePoint(index point) const { return geometry.GetFacePoint(point); }
        DNDS_HD_INLINE Geom::tPoint GetFaceNorm(index point) const { return geometry.GetFaceNorm(point); }
        DNDS_HD_INLINE real GetFaceWeight(index point) const { return geometry.GetFaceWeight(point); }
        DNDS_HD_INLINE Geom::tPoint GetFaceCent(index face) const { return geometry.GetFaceCent(face); }
        DNDS_HD_INLINE Geom::tPoint GetFaceMeanNorm(index face) const { return geometry.GetFaceMeanNorm(face); }
        DNDS_HD_INLINE real GetFaceArea(index face) const { return geometry.GetFaceArea(face); }
        DNDS_HD_INLINE real GetFacePenaltyDistance(index face, index point) const { return geometry.GetFacePenaltyDistance(face, point); }
        DNDS_HD_INLINE index CellQuadratureBegin(index cell) const { return geometry.CellQuadratureBegin(cell); }
        DNDS_HD_INLINE index CellQuadratureEnd(index cell) const { return geometry.CellQuadratureEnd(cell); }
        DNDS_HD_INLINE Geom::tPoint GetCellPoint(index point) const { return geometry.GetCellPoint(point); }
        DNDS_HD_INLINE real GetCellWeight(index point) const { return geometry.GetCellWeight(point); }
        static CartesianStencilMetricView From(const CFV::CartesianFiniteVolumeView<dim> &view)
        {
            CartesianStencilMetricView result;
            result.geometry = view;
            result.periodic = view.Periodic();
            result.worldExtentFactor = 0;
            for (int world = 0; world < dim; ++world)
            {
                real extent = 0;
                for (int axis = 0; axis < dim; ++axis)
                    extent += std::abs(view.mesh.root.axes[world][axis]);
                result.worldExtentFactor = std::max(result.worldExtentFactor, extent);
            }
            return result;
        }
    };
}
