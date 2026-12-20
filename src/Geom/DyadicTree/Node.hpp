#pragma once

#include "DNDS/Core/Errors.hpp"
#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace DNDS::Geom::DyadicTree
{
    /// Geometric identity on the configured finest lattice, independent of
    /// SFC orientation, partition and publication generation.
    template <int dim>
    struct DyadicNodeKey
    {
        static_assert(dim == 2 || dim == 3);
        std::array<uint32_t, dim> anchor{};
        uint8_t level = 0;

        bool operator==(const DyadicNodeKey &b) const { return level == b.level && anchor == b.anchor; }
        bool operator!=(const DyadicNodeKey &b) const { return !(*this == b); }
        bool operator<(const DyadicNodeKey &b) const
        {
            return level != b.level ? level < b.level : anchor < b.anchor;
        }
    };

    /// Checked pure node algebra. Neighbor direction is geometric axis order,
    /// never an SFC child ordinal or an Elements local-face number.
    template <int dim>
    class DyadicTopology
    {
        unsigned _height;

    public:
        using Key = DyadicNodeKey<dim>;
        static constexpr unsigned MaxHeight = 63 / dim;
        static constexpr unsigned ChildCount = 1u << dim;

        explicit DyadicTopology(unsigned height) : _height(height)
        {
            DNDS_check_throw_info(height <= MaxHeight, "dyadic tree depth exceeds 63-bit SFC capacity");
        }
        unsigned Height() const { return _height; }
        uint64_t LatticeSize() const { return uint64_t(1) << _height; }
        uint64_t RootEnd() const { return uint64_t(1) << (dim * _height); }
        Key Root() const { return {}; }

        bool Valid(const Key &key) const
        {
            if (key.level > _height)
                return false;
            const uint64_t side = uint64_t(1) << (_height - key.level);
            for (auto coordinate : key.anchor)
                if (coordinate >= LatticeSize() || (coordinate & (side - 1)))
                    return false;
            return true;
        }
        void Validate(const Key &key) const
        {
            DNDS_check_throw_info(Valid(key), "invalid dyadic level or unaligned/outside anchor");
        }
        uint64_t Side(const Key &key) const
        {
            Validate(key);
            return uint64_t(1) << (_height - key.level);
        }
        std::optional<Key> Parent(const Key &key) const
        {
            Validate(key);
            if (!key.level)
                return {};
            Key parent = key;
            --parent.level;
            const auto mask = ~uint32_t((uint64_t(1) << (_height - parent.level)) - 1);
            for (auto &coordinate : parent.anchor)
                coordinate &= mask;
            return parent;
        }
        Key Child(const Key &key, unsigned geometricOctant) const
        {
            Validate(key);
            DNDS_check_throw_info(key.level < _height && geometricOctant < ChildCount,
                                  "dyadic child outside depth or octant range");
            Key child = key;
            ++child.level;
            const uint32_t half = uint32_t(uint64_t(1) << (_height - child.level));
            for (int axis = 0; axis < dim; ++axis)
                if (geometricOctant & (1u << axis))
                    child.anchor[axis] += half;
            return child;
        }
        std::array<Key, ChildCount> Children(const Key &key) const
        {
            std::array<Key, ChildCount> children;
            for (unsigned octant = 0; octant < ChildCount; ++octant)
                children[octant] = Child(key, octant);
            return children;
        }
        unsigned GeometricOctant(const Key &child) const
        {
            Validate(child);
            DNDS_check_throw_info(child.level, "root has no parent octant");
            const auto side = Side(child);
            unsigned octant = 0;
            for (int axis = 0; axis < dim; ++axis)
                if (child.anchor[axis] & side)
                    octant |= 1u << axis;
            return octant;
        }
        Key Sibling(const Key &key, unsigned octant) const
        {
            const auto parent = Parent(key);
            DNDS_check_throw_info(parent, "root has no siblings");
            return Child(*parent, octant);
        }
        bool IsAncestor(const Key &ancestor, const Key &key) const
        {
            Validate(ancestor);
            Validate(key);
            if (ancestor.level > key.level)
                return false;
            const auto side = Side(ancestor);
            for (int axis = 0; axis < dim; ++axis)
                if (key.anchor[axis] < ancestor.anchor[axis] ||
                    uint64_t(key.anchor[axis]) >= uint64_t(ancestor.anchor[axis]) + side)
                    return false;
            return true;
        }
        Key CommonAncestor(Key a, const Key &b) const
        {
            Validate(a);
            Validate(b);
            while (!IsAncestor(a, b))
                a = *Parent(a);
            return a;
        }
        std::optional<Key> NeighborNode(const Key &key, const std::array<int, dim> &direction) const
        {
            const auto side = Side(key);
            Key neighbor = key;
            bool outside = false;
            for (int axis = 0; axis < dim; ++axis)
            {
                DNDS_check_throw_info(direction[axis] >= -1 && direction[axis] <= 1,
                                      "dyadic neighbor direction must be -1, 0 or 1");
                const int64_t value = int64_t(key.anchor[axis]) + int64_t(side) * direction[axis];
                outside = outside || value < 0 || value >= int64_t(LatticeSize());
                neighbor.anchor[axis] = uint32_t(value);
            }
            return outside ? std::optional<Key>{} : neighbor;
        }
        std::optional<Key> FaceNeighborNode(const Key &key, unsigned axis, bool upper) const
        {
            DNDS_check_throw_info(axis < unsigned(dim), "dyadic face axis outside dimension");
            std::array<int, dim> direction{};
            direction[axis] = upper ? 1 : -1;
            return NeighborNode(key, direction);
        }
        /// Codimension 1: faces, 2: corners in 2D/edges in 3D, 3: 3D corners.
        /// This is a bounded list of virtual same-level nodes, not leaf closure.
        std::vector<Key> NeighborNodes(const Key &key, unsigned codimension) const
        {
            Validate(key);
            DNDS_check_throw_info(codimension >= 1 && codimension <= unsigned(dim), "invalid neighbor codimension");
            unsigned count = 1;
            for (int axis = 0; axis < dim; ++axis)
                count *= 3;
            std::vector<Key> result;
            result.reserve(count - 1);
            for (unsigned code = 0; code < count; ++code)
            {
                auto digits = code;
                std::array<int, dim> direction;
                unsigned nonzero = 0;
                for (int axis = 0; axis < dim; ++axis)
                {
                    direction[axis] = int(digits % 3) - 1;
                    nonzero += direction[axis] != 0;
                    digits /= 3;
                }
                if (nonzero == codimension)
                    if (const auto neighbor = NeighborNode(key, direction))
                        result.push_back(*neighbor);
            }
            return result;
        }
    };
}
