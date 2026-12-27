#pragma once

#include "Geom/Cartesian/CartesianGeometry.hpp"

namespace DNDS::CFV
{
    /// Radius=y, without 2*pi. These arithmetic moments use an affine square
    /// and its orthonormal root frame; no radial metric is stored per cell.
    template <int dim, class Geometry>
    DNDS_DEVICE_CALLABLE Geom::tPoint CartesianCellBarycenter(const Geometry &geometry, index cell, bool radial)
    {
        const auto center = geometry.CellCenter(cell);
        Geom::tPoint result = Geom::tPoint::Zero();
        for (int d = 0; d < dim; ++d)
            result[d] = center[d];
        if (radial)
        {
            DNDS_HD_assert(dim == 2 && center[1] > 0);
            const real h = geometry.CellSide(cell);
            for (int d = 0; d < dim; ++d)
                for (int k = 0; k < dim; ++k)
                    result[d] += h * (h / center[1]) / 12 * geometry.root.axes[d][k] * geometry.root.axes[1][k];
        }
        return result;
    }

    /// Geometric patch center relative to the selected cell's barycenter.
    /// The canonical parent slot distinguishes the two periodic images of
    /// the same cell. A split side carries +/-h/4 tangential displacements.
    template <int dim, class Geometry>
    DNDS_HD_INLINE Geom::tPoint CartesianFaceDisplacement(const Geometry &mesh, index cell, index face,
                                                          unsigned parentSide, bool axisymmetric)
    {
        // Integer-local reference coordinates avoid subtracting translated
        // world positions near a small leaf.
        const auto reference = mesh.FaceReferenceInParent(face, parentSide, {});
        Geom::tPoint result = Geom::tPoint::Zero();
        const real half = .5 * mesh.CellSide(cell);
        for (int i = 0; i < dim; ++i)
            for (int j = 0; j < dim; ++j)
                result[i] += mesh.root.axes[i][j] * half * reference[j];
        if (axisymmetric)
        {
            const auto center = mesh.CellCenter(cell);
            const auto bary = CartesianCellBarycenter<dim>(mesh, cell, true);
            for (int d = 0; d < dim; ++d)
                result[d] -= bary[d] - center[d];
        }
        return result;
    }

    template <int dim, class Geometry>
    DNDS_DEVICE_CALLABLE std::array<real, 3> CartesianRadialDirection(const Geometry &geometry)
    {
        std::array<real, 3> direction{};
        for (int k = 0; k < dim; ++k)
            direction[k] = geometry.root.axes[1][k];
        return direction;
    }
}
