#pragma once

#include <array>

namespace DNDS::Geom
{
    /// Mesh-independent closed coordinate box. It carries represented endpoints;
    /// callers performing coordinate arithmetic supply conservative enclosures.
    template <int dim>
    struct AxisAlignedBox
    {
        static_assert(dim >= 1 && dim <= 3);
        std::array<double, dim> lower{}, upper{};

        bool Intersects(const AxisAlignedBox &other) const
        {
            for (int axis = 0; axis < dim; ++axis)
                if (lower[axis] > other.upper[axis] || other.lower[axis] > upper[axis])
                    return false;
            return true;
        }
    };
}
