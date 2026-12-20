#pragma once

#include "Geom/Cartesian/CartesianMeshView.hpp"

namespace DNDS::CFV
{
    /// Borrowed root-translation adapter with the stored FV frame convention:
    /// face points start in parent zero; OtherPoint maps the opposite parent's
    /// material coordinate into the selected parent's image. No vector rotates.
    template <int dim>
    struct CartesianPeriodicFrame
    {
        Runtime::ArrayView<const uint32_t> faceKeys;
        std::array<std::array<real, 3>, dim> translations{};
        unsigned mask = 0;

        DNDS_DEVICE_CALLABLE static CartesianPeriodicFrame From(const Geom::Cartesian::CartesianMeshKernelView<dim> &mesh)
        {
            CartesianPeriodicFrame result;
            result.faceKeys = mesh.faceKeys;
            result.mask = mesh.periodic.Mask();
            for (int axis = 0; axis < dim; ++axis)
                for (int world = 0; world < dim; ++world)
                    result.translations[axis][world] = mesh.root.side * mesh.root.axes[world][axis];
            return result;
        }
        DNDS_DEVICE_CALLABLE Geom::tPoint Translation(index face) const
        {
            Geom::tPoint result = Geom::tPoint::Zero();
            if (!mask)
                return result;
            const unsigned axis = faceKeys(face, dim + 1);
            if ((mask & (1u << axis)) && faceKeys(face, axis) == 0)
                for (int world = 0; world < dim; ++world)
                    result[world] = translations[axis][world];
            return result;
        }
        DNDS_DEVICE_CALLABLE bool Rotates(index) const { return false; }
        DNDS_DEVICE_CALLABLE Geom::tGPoint OtherRotation(index, int) const { return Geom::tGPoint::Identity(); }
        DNDS_DEVICE_CALLABLE Geom::tPoint FacePoint(index face, int side, const Geom::tPoint &point) const
        {
            DNDS_HD_assert(side == 0 || side == 1);
            return side == 0 ? point : Geom::tPoint(point - Translation(face));
        }
        DNDS_DEVICE_CALLABLE Geom::tPoint OtherPoint(index face, int side, const Geom::tPoint &point) const
        {
            DNDS_HD_assert(side == 0 || side == 1);
            return point + (side == 0 ? real(1) : real(-1)) * Translation(face);
        }
    };
}
