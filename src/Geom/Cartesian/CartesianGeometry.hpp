#pragma once

#include "DNDS/Core/Defines.hpp"
#include "Geom/DyadicTree/Node.hpp"
#include "Geom/Geometry/AxisAlignedBox.hpp"
#include <cmath>
#include <limits>

namespace DNDS::Geom::Cartesian
{
    template <int dim>
    using Point = std::array<double, dim>;

    template <int dim>
    using Box = AxisAlignedBox<dim>;

    template <int dim>
    struct CartesianRoot
    {
        Point<dim> origin{};
        /// axes[world component][root axis], orthonormal columns.
        std::array<Point<dim>, dim> axes{};
        double side = 1;

        DNDS_DEVICE_CALLABLE CartesianRoot()
        {
            for (int axis = 0; axis < dim; ++axis)
                axes[axis][axis] = 1;
        }
        void Validate() const
        {
            DNDS_check_throw_info(side > 0 && std::isfinite(side), "Cartesian root needs a positive finite side");
            for (int axis = 0; axis < dim; ++axis)
            {
                DNDS_check_throw_info(std::isfinite(origin[axis]), "nonfinite Cartesian origin");
                for (int other = 0; other < dim; ++other)
                {
                    double dot = 0;
                    for (int row = 0; row < dim; ++row)
                    {
                        DNDS_check_throw_info(std::isfinite(axes[row][axis]), "nonfinite Cartesian axis");
                        dot += axes[row][axis] * axes[row][other];
                    }
                    DNDS_check_throw_info(std::abs(dot - (axis == other ? 1. : 0.)) <= 1e-12,
                                          "Cartesian root axes must be orthonormal");
                }
            }
        }
        DNDS_DEVICE_CALLABLE Point<dim> World(const Point<dim> &normalized) const
        {
            auto result = origin;
            for (int row = 0; row < dim; ++row)
                for (int axis = 0; axis < dim; ++axis)
                    result[row] += side * axes[row][axis] * normalized[axis];
            return result;
        }
        DNDS_DEVICE_CALLABLE Point<dim> Normalized(const Point<dim> &world) const
        {
            Point<dim> result{};
            for (int axis = 0; axis < dim; ++axis)
                for (int row = 0; row < dim; ++row)
                    result[axis] += axes[row][axis] * (world[row] - origin[row]) / side;
            return result;
        }
        Box<dim> WorldBounds(const DyadicTree::DyadicNodeKey<dim> &key, unsigned height) const
        {
            const DyadicTree::DyadicTopology<dim> topology(height);
            const double scale = 1. / double(topology.LatticeSize());
            const auto width = topology.Side(key);
            Box<dim> result;
            result.lower.fill(std::numeric_limits<double>::infinity());
            result.upper.fill(-std::numeric_limits<double>::infinity());
            for (unsigned corner = 0; corner < (1u << dim); ++corner)
            {
                Point<dim> point;
                for (int axis = 0; axis < dim; ++axis)
                    point[axis] = (double(key.anchor[axis]) + ((corner >> axis) & 1u) * double(width)) * scale;
                const auto world = World(point);
                for (int axis = 0; axis < dim; ++axis)
                {
                    result.lower[axis] = std::min(result.lower[axis], world[axis]);
                    result.upper[axis] = std::max(result.upper[axis], world[axis]);
                }
            }
            return result;
        }
    };

    template <int dim>
    struct FaceKey
    {
        std::array<uint32_t, dim> anchor{};
        uint8_t level = 0, axis = 0;
        bool operator==(const FaceKey &other) const
        {
            return level == other.level && axis == other.axis && anchor == other.anchor;
        }
        bool operator<(const FaceKey &other) const
        {
            if (axis != other.axis)
                return axis < other.axis;
            if (level != other.level)
                return level < other.level;
            return anchor < other.anchor;
        }
    };

    template <int dim>
    struct ReferencePatch
    {
        Point<dim> center{};
        double half = 0;
        unsigned normal = 0;

        ReferencePatch(const FaceKey<dim> &key, unsigned height)
            : half(std::ldexp(.5, -int(key.level))), normal(key.axis)
        {
            DNDS_check_throw_info(normal < dim && key.level <= height, "invalid Cartesian reference patch");
            for (unsigned axis = 0; axis < dim; ++axis)
                center[axis] = std::ldexp(double(key.anchor[axis]), -int(height)) + (axis == normal ? 0 : half);
        }
        Point<dim> Map(const Point<dim - 1> &reference) const
        {
            auto result = center;
            int tangent = 0;
            for (unsigned axis = 0; axis < dim; ++axis)
                if (axis != normal)
                    result[axis] += half * reference[tangent++];
            return result;
        }
    };

    template <int dim>
    struct FaceMetric
    {
        Point<dim> center{}, normal{};
        double measure = 0;
    };

    /// Compact parent-reference transform. Subface zero is the complete side;
    /// 1..2^(d-1) name half-scale patches in geometric tangential-axis bit order.
    struct FaceParentMap
    {
        uint8_t boxSide = 0, subface = 0;
        int8_t orientation = 1;
    };
}
