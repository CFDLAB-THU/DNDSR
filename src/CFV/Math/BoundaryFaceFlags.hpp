#pragma once

#include "DNDS/Core/Defines.hpp"
#include "DNDS/Config/IndexWidths.hpp"
#include "Geom/Geometry/Geometric.hpp"

namespace DNDS::CFV
{
    /// Independently composable hints on physical boundary faces in owned-cell, face-slot order.
    enum class BoundaryFaceFlag : std::uint8_t
    {
        WBAPMirror = 0x01
    };

    DNDS_DEVICE_CALLABLE constexpr bool HasBoundaryFlag(std::uint8_t bits, BoundaryFaceFlag flag)
    {
        return (bits & static_cast<std::uint8_t>(flag)) != 0;
    }
    constexpr std::uint8_t WithBoundaryFlag(std::uint8_t bits, BoundaryFaceFlag flag, bool enabled)
    {
        const auto mask = static_cast<std::uint8_t>(flag);
        return enabled ? std::uint8_t(bits | mask) : std::uint8_t(bits & ~mask);
    }

    /// Frozen dense arrays retained by the enclosing metric publication. The face normals
    /// alias its normalized, face-averaged normals, including when quadrature is higher order.
    struct BoundaryFaceFlagsView
    {
        const std::uint8_t *flags = nullptr;
        const LocalIndex *cellStarts = nullptr;
        const real *faceNormals = nullptr;

        DNDS_DEVICE_CALLABLE bool Has(index boundaryRow, BoundaryFaceFlag flag) const
        {
            return flags && HasBoundaryFlag(flags[boundaryRow], flag);
        }
        /// Called once for each physical boundary incidence in the cell's mesh face order.
        DNDS_DEVICE_CALLABLE bool MirrorsNext(index cell, index &boundaryOrdinal) const
        {
            return flags && HasBoundaryFlag(flags[index(cellStarts[cell]) + boundaryOrdinal++], BoundaryFaceFlag::WBAPMirror);
        }
        DNDS_DEVICE_CALLABLE real ReflectionEntry(index face, index row, index column) const
        {
            const auto *normal = faceNormals + 3 * face;
            return (row == column ? 1. : 0.) - 2 * normal[row] * normal[column];
        }
        DNDS_DEVICE_CALLABLE Geom::tGPoint Reflection(index face) const
        {
            const Eigen::Map<const Geom::tPoint> normal(faceNormals + 3 * face);
            return Geom::tGPoint::Identity() - 2 * normal * normal.transpose();
        }
    };
}
