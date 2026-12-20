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
        DNDS_DEVICE_CALLABLE bool IsActive(index cell) const { return numerical.IsActive(cell); }
        DNDS_DEVICE_CALLABLE auto CellFaces(index cell) const { return numerical.Faces(cell); }
        DNDS_DEVICE_CALLABLE auto RawFaceCells(index face) const { return numerical.mesh.FaceCells(face); }
        DNDS_DEVICE_CALLABLE std::array<index, 2> FaceCells(index face) const
        {
            const auto raw = RawFaceCells(face);
            return {raw[0] == UnInitIndex || !IsActive(raw[0]) ? UnInitIndex : raw[0],
                    raw[1] == UnInitIndex || !IsActive(raw[1]) ? UnInitIndex : raw[1]};
        }
        DNDS_DEVICE_CALLABLE auto Incidence(index cell, rowsize slot) const { return numerical.FaceInfo(cell, slot); }
        DNDS_DEVICE_CALLABLE index CellFaceOther(index cell, index face, rowsize slot) const { return numerical.Other(cell, face, slot); }
        DNDS_DEVICE_CALLABLE bool CellIsFaceBack(index cell, index face, rowsize slot) const { return numerical.Back(cell, face, slot); }
        DNDS_DEVICE_CALLABLE int GetFaceZone(index face) const { return numerical.mesh.Incidence().GetFaceZone(face); }
        DNDS_DEVICE_CALLABLE bool IsPeriodic() const { return numerical.mesh.periodic.Mask() != 0; }
    };

    template <int dim>
    struct CartesianStencilMetricView
    {
        CFV::CartesianFiniteVolumeView<dim> geometry;
        CFV::CartesianPeriodicFrame<dim> periodic;
        real worldExtentFactor = 1;
        void ValidateDevice(Runtime::Device device) const { geometry.ValidateDevice(device); }
        DNDS_DEVICE_CALLABLE const CFV::CartesianFiniteVolumeView<dim> &Geometry() const { return geometry; }
        DNDS_DEVICE_CALLABLE auto NumericalTopology() const { return geometry.NumericalTopology(); }
        DNDS_DEVICE_CALLABLE bool IsActive(index cell) const { return geometry.IsActive(cell); }
        DNDS_DEVICE_CALLABLE index NumCellProc() const { return geometry.NumCellProc(); }
        DNDS_DEVICE_CALLABLE real GetCellVol(index cell) const { return geometry.GetCellVol(cell); }
        DNDS_DEVICE_CALLABLE Geom::tPoint GetCellCent(index cell) const { return geometry.GetCellCent(cell); }
        DNDS_DEVICE_CALLABLE Geom::tPoint GetCellBary(index cell) const { return geometry.GetCellBary(cell); }
        DNDS_DEVICE_CALLABLE real GetCellScale(index cell) const { return geometry.GetCellScale(cell); }
        DNDS_DEVICE_CALLABLE real GetCellMaxLenScale(index cell) const { return worldExtentFactor * geometry.GetCellMaxLenScale(cell); }
        DNDS_DEVICE_CALLABLE index FaceQuadratureBegin(index face) const { return geometry.FaceQuadratureBegin(face); }
        DNDS_DEVICE_CALLABLE index FaceQuadratureEnd(index face) const { return geometry.FaceQuadratureEnd(face); }
        DNDS_DEVICE_CALLABLE Geom::tPoint GetFacePoint(index point) const { return geometry.GetFacePoint(point); }
        DNDS_DEVICE_CALLABLE Geom::tPoint GetFaceNorm(index point) const { return geometry.GetFaceNorm(point); }
        DNDS_DEVICE_CALLABLE real GetFaceWeight(index point) const { return geometry.GetFaceWeight(point); }
        DNDS_DEVICE_CALLABLE Geom::tPoint GetFaceCent(index face) const { return geometry.GetFaceCent(face); }
        DNDS_DEVICE_CALLABLE Geom::tPoint GetFaceMeanNorm(index face) const { return geometry.GetFaceMeanNorm(face); }
        DNDS_DEVICE_CALLABLE real GetFaceArea(index face) const { return geometry.GetFaceArea(face); }
        DNDS_DEVICE_CALLABLE real GetFacePenaltyDistance(index face, index point) const { return geometry.GetFacePenaltyDistance(face, point); }
        DNDS_DEVICE_CALLABLE index CellQuadratureBegin(index cell) const { return geometry.CellQuadratureBegin(cell); }
        DNDS_DEVICE_CALLABLE index CellQuadratureEnd(index cell) const { return geometry.CellQuadratureEnd(cell); }
        DNDS_DEVICE_CALLABLE Geom::tPoint GetCellPoint(index point) const { return geometry.GetCellPoint(point); }
        DNDS_DEVICE_CALLABLE real GetCellWeight(index point) const { return geometry.GetCellWeight(point); }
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
