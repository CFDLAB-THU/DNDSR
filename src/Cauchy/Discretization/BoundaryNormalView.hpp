#pragma once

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
        DNDS_DEVICE_CALLABLE Geom::tPoint Normal(index, index point) const
        {
            return {quadrature(point, 3), quadrature(point, 4), quadrature(point, 5)};
        }
    };
    template <int dim>
    struct CartesianBoundaryNormalView
    {
        Runtime::ArrayView<const uint32_t> faceKeys;
        Runtime::ArrayView<const int8_t> normalSigns;
        Geom::Cartesian::CartesianRoot<dim> root;
        unsigned height = 0;
        void ValidateDevice(Runtime::Device device) const
        {
            Runtime::ValidateViewDevices(device, faceKeys, normalSigns);
        }
        DNDS_DEVICE_CALLABLE Geom::tPoint Normal(index face, index) const
        {
            Geom::Cartesian::CartesianMeshKernelView<dim> geometry;
            geometry.faceKeys = faceKeys;
            geometry.normalSigns = normalSigns;
            geometry.root = root;
            geometry.height = height;
            const auto normal = geometry.FaceGeometry(face).normal;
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
        return {view.mesh.faceKeys, view.mesh.normalSigns, view.mesh.root, view.mesh.height};
    }
}
