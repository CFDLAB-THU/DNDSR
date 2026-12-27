#pragma once

#include "Cauchy/Discretization/FiniteVolumeStencil.hpp"

namespace DNDS::Cauchy
{
    template <class Stencil>
    constexpr bool GradientDimensionMatches(int dimension)
    {
        if constexpr (std::is_same_v<Stencil, CartesianFiniteVolumeStencilView<2>>)
            return dimension == 2;
        else if constexpr (std::is_same_v<Stencil, CartesianFiniteVolumeStencilView<3>>)
            return dimension == 3;
        else
            return dimension == 2 || dimension == 3;
    }
    /// The Cartesian CSR holds a complete incidence in each slot. The
    /// unstructured mesh retains its index row and periodic slot lookup.
    template <class Stencil>
    DNDS_HD_INLINE auto GradientFaces(const Stencil &stencil, index cell)
    {
        if constexpr (std::is_same_v<Stencil, FiniteVolumeStencilView>)
            return stencil.topology.CellFaces(cell);
        else
            return stencil.topology.numerical.ActiveIncidences(cell);
    }

    template <class Stencil, class Faces, class Record>
    DNDS_HD_INLINE void LoadGradientIncidence(const Stencil &stencil, index cell, const Faces &faces, rowsize slot, Record &data)
    {
        if constexpr (std::is_same_v<Stencil, FiniteVolumeStencilView>)
        {
            data.face = faces[slot];
            data.neighbor = stencil.topology.CellFaceOther(cell, data.face, slot);
            data.side = stencil.topology.CellIsFaceBack(cell, data.face, slot) ? 0 : 1;
        }
        else
        {
            const auto &link = faces[slot];
            data.face = link.face;
            data.neighbor = link.neighbor;
            data.side = link.back ? 0 : 1;
        }
    }

    /// Borrowed adaptation of the numerical stencil to CFV's common WBAP row
    /// algebra. No topology, reflection matrix or metric is stored per cell.
    template <class Stencil>
    DNDS_DEVICE_CALLABLE Geom::tGPoint GradientBoundaryReflection(const Stencil &stencil, index face)
    {
        if constexpr (std::is_same_v<Stencil, FiniteVolumeStencilView>)
            return stencil.metric.boundaryFlags.Reflection(face);
        else
        {
            const auto normal = stencil.metric.GetFaceMeanNorm(face);
            return (Geom::tGPoint::Identity() - 2 * normal * normal.transpose()).eval();
        }
    }

    template <class Stencil>
    struct GradientStencilLimiterView
    {
        const Stencil &stencil;
        int dimension;
        const std::decay_t<decltype(Stencil{}.metric.periodic)> &periodic;
        DNDS_DEVICE_CALLABLE auto Faces(index cell) const { return stencil.topology.CellFaces(cell); }
        DNDS_DEVICE_CALLABLE index Other(index cell, index face, rowsize slot) const { return stencil.topology.CellFaceOther(cell, face, slot); }
        DNDS_DEVICE_CALLABLE bool Back(index cell, index face, rowsize slot) const { return stencil.topology.CellIsFaceBack(cell, face, slot); }
        DNDS_DEVICE_CALLABLE bool Mirror(index, index face, rowsize, index &) const { return stencil.MirrorsBoundary(face); }
        DNDS_DEVICE_CALLABLE Geom::tGPoint Reflection(index face) const { return GradientBoundaryReflection(stencil, face); }
    };

    /// Cartesian limiting consumes interior and explicitly mirrored physical
    /// faces only. The stored producer retains its historical routed-face API,
    /// including characteristic tables at unmirrored physical boundaries.
    template <class Stencil>
    DNDS_DEVICE_CALLABLE bool GradientCharacteristicFaceUsed(const Stencil &stencil, index face)
    {
        if (stencil.routing(face, 0).auxiliaryFace == FaceRouting::Absent)
            return false;
        if constexpr (std::is_same_v<Stencil, FiniteVolumeStencilView>)
            return true;
        const auto parents = stencil.topology.FaceCells(face);
        return (parents[0] != UnInitIndex && parents[1] != UnInitIndex) ||
               ((parents[0] != UnInitIndex || parents[1] != UnInitIndex) && stencil.MirrorsBoundary(face));
    }

    template <class Stencil>
    DNDS_DEVICE_CALLABLE bool GradientCharacteristicCountOwner(const Stencil &stencil, index face, index cell, index owned)
    {
        const auto parents = stencil.topology.FaceCells(face);
        const index first = parents[0] == UnInitIndex ? parents[1] : parents[0];
        return first == cell || first >= owned;
    }
}
