#pragma once

#include "Cauchy/IO/BoundaryOutputGeometry.hpp"

#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "CFV/Plans/CartesianFiniteVolumeView.hpp"

namespace DNDS::Cauchy
{
    /// Minimal borrowed projection for optional boundary diagnostics. Its
    /// enclosing metric read retains the data through execution; these views
    /// own no arrays and never materialize Cartesian quadrature normals.
    struct StoredBoundaryNormalView
    {
        Runtime::ArrayView<const real, false, Runtime::FixedRows<7>> quadrature;
        void ValidateDevice(Runtime::Device device) const { quadrature.ValidateDevice(device); }
        DNDS_HD_INLINE Geom::tPoint Normal(index, index point) const
        {
            return {quadrature(point, 3), quadrature(point, 4), quadrature(point, 5)};
        }
    };
    template <int dim>
    struct CartesianBoundaryNormalView
    {
        Geom::GeometryRows<uint32_t, dim + 2> faceKeys;
        Geom::GeometryRows<int8_t, 1> normalSigns;
        Geom::Cartesian::CartesianRoot<dim> root;
        void ValidateDevice(Runtime::Device device) const
        {
            Runtime::ValidateViewDevices(device, faceKeys, normalSigns);
        }
        DNDS_HD_INLINE Geom::tPoint Normal(index face, index) const
        {
            const auto normal = Geom::Cartesian::CartesianMeshKernelView<dim>::OrientedNormal(
                root, faceKeys(face, dim + 1), normalSigns(face, 0));
            Geom::tPoint result = Geom::tPoint::Zero();
            for (int axis = 0; axis < dim; ++axis)
                result[axis] = normal[axis];
            return result;
        }
    };
    inline StoredBoundaryNormalView BoundaryNormals(const CFV::FiniteVolumeHostView &view)
    {
        return {view.quadrature};
    }
    template <int dim>
    CartesianBoundaryNormalView<dim> BoundaryNormals(const CFV::CartesianFiniteVolumeView<dim> &view)
    {
        return {view.mesh.faceKeys, view.mesh.normalSigns, view.mesh.root};
    }
    /// Outward flux convention, projected with each quadrature point's own
    /// normal. A zero-area axis face contributes nothing and needs no trace.
    template <class Normals>
    DNDS_DEVICE_CALLABLE Vector3 BoundaryTangentialForce(const BoundaryOutputRow &row,
                                                         BoundaryOutputDetail::Momentum momentum,
                                                         const Normals &normals)
    {
        Vector3 tangent{};
        if (row.area == 0)
            return tangent;
        for (index iPoint = 0; iPoint < row.count; ++iPoint)
        {
            Vector3 n = row.normal;
            if (!row.centerNormal)
            {
                const auto normal = normals.Normal(row.face, row.quadratureBegin + iPoint);
                for (int d = 0; d < 3; ++d)
                    n[d] = normal[d];
            }
            const auto weighted = momentum[row.boundaryBegin + iPoint];
            real normalMomentum = 0;
            for (int d = 0; d < 3; ++d)
                normalMomentum += weighted[d] * n[d];
            for (int d = 0; d < 3; ++d)
                tangent[d] -= weighted[d] - normalMomentum * n[d];
        }
        return tangent;
    }
}
