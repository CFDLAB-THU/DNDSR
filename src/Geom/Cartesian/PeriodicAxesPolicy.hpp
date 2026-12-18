#pragma once

#include "CartesianGeometry.hpp"
#include <vector>

namespace DNDS::Geom::DyadicTree
{
    template <int dim>
    class DistributedDyadicTree;
    template <int dim>
    class LeafFaceContacts;
    enum class BalanceMode : uint8_t;
    struct TreeQueryCounters;
    struct BalanceCounters;
}

namespace DNDS::Geom::Cartesian
{
    /// Opposite root-side identification. The value is independent of mesh
    /// ownership, and is retained by every Cartesian mesh publication. Query
    /// definitions live in PeriodicAxes.hpp, without a CellSpace dependency.
    template <int dim>
    struct PeriodicAxes
    {
        using Key = DyadicTree::DyadicNodeKey<dim>;
        using Tree = DyadicTree::DistributedDyadicTree<dim>;
        using Image = std::array<int, dim>;
        std::array<bool, dim> enabled{};

        DNDS_DEVICE_CALLABLE unsigned Mask() const
        {
            unsigned mask = 0;
            for (int axis = 0; axis < dim; ++axis)
                if (enabled[axis])
                    mask |= 1u << axis;
            return mask;
        }
        DNDS_DEVICE_CALLABLE bool operator==(const PeriodicAxes &other) const { return Mask() == other.Mask(); }
        DNDS_DEVICE_CALLABLE bool operator!=(const PeriodicAxes &other) const { return !(*this == other); }
        DNDS_DEVICE_CALLABLE Point<dim> Translation(const CartesianRoot<dim> &root, const Image &image) const
        {
            Point<dim> offset{};
            for (int i = 0; i < dim; ++i)
                for (int j = 0; j < dim; ++j)
                    offset[i] += root.side * root.axes[i][j] * image[j];
            return offset;
        }
        template <class Emit>
        DyadicTree::TreeQueryCounters Contacts(const Tree &, const std::vector<Key> &,
                                               DyadicTree::BalanceMode, Emit) const;
        bool IsBalanced(const Tree &, DyadicTree::BalanceMode, DyadicTree::TreeQueryCounters * = nullptr) const;
        Tree Balance(Tree, DyadicTree::BalanceMode, unsigned rounds,
                     DyadicTree::BalanceCounters * = nullptr, bool redistributeRounds = false,
                     DyadicTree::LeafFaceContacts<dim> *faces = nullptr) const;
    };
}
