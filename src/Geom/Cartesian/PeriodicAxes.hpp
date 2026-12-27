#pragma once

#include "PeriodicAxesPolicy.hpp"
#include "Geom/DyadicTree/DistributedDyadicTree.hpp"

namespace DNDS::Geom::Cartesian
{

    /// Only nonzero images are returned. Limit queries to the opposite
    /// boundary slabs and intersect in the source's unwrapped frame.
    template <int dim>
    template <class Emit>
    DyadicTree::TreeQueryCounters PeriodicAxes<dim>::Contacts(const Tree &tree, const std::vector<Key> &nodes, DyadicTree::BalanceMode mode, Emit emit) const
    {
        const auto context = tree.Context();
        Setup::AgreeControl(context, std::array<uint64_t, 2>{Mask(), unsigned(mode)});
        context->Preflight(unsigned(mode) >= 1 && unsigned(mode) <= 3, "invalid periodic contact mode");
        if (!Mask())
            return {};
        using Box = DyadicTree::LatticeBox<dim>;
        const auto extent = tree.Topology().LatticeSize();
        std::vector<Box> boxes;
        std::vector<std::pair<size_t, Image>> requests;
        context->LocalStage([&]
                            {
                for (size_t q = 0; q < nodes.size(); ++q)
                {
                    const auto bounds = tree.Bounds(nodes[q]);
                    Image image{};
                    auto append = [&](auto &&self, int axis, unsigned codim, Box box) -> void
                    {
                        if (axis == dim)
                        {
                            if (codim)
                            {
                                boxes.push_back(box);
                                requests.emplace_back(q, image);
                            }
                            return;
                        }
                        image[axis] = 0;
                        self(self, axis + 1, codim, box);
                        if (!enabled[axis] || codim >= unsigned(mode)) return;
                        for (const int direction : {-1, 1})
                        {
                            if (direction < 0 ? bounds.lower[axis] != 0 : bounds.upper[axis] != extent) continue;
                            image[axis] = direction;
                            box.lower[axis] = box.upper[axis] = direction < 0 ? extent : 0;
                            self(self, axis + 1, codim + 1, box);
                        }
                    };
                    append(append, 0, 0, bounds);
                } });
        const auto candidates = tree.IntersectBoxes(boxes);
        context->LocalStage([&]
                            {
                const auto read = candidates.leaves.Read();
                const auto rows = ReadIncidenceRows(read);
                for (size_t row = 0; row < boxes.size(); ++row)
                    for (const auto &leaf : rows[row])
                    {
                        const auto bounds = tree.Bounds(leaf.key);
                        unsigned codim = 0;
                        for (int i = 0; i < dim; ++i)
                            codim += std::max(boxes[row].lower[i], bounds.lower[i]) == std::min(boxes[row].upper[i], bounds.upper[i]);
                        if (codim <= unsigned(mode))
                            emit(requests[row].first, leaf, requests[row].second, codim);
                    } });
        return candidates.counters;
    }

    template <int dim>
    bool PeriodicAxes<dim>::IsBalanced(const Tree &tree, DyadicTree::BalanceMode mode,
                                       DyadicTree::TreeQueryCounters *counters) const
    {
        return tree.IsBalanced(mode, counters, Mask());
    }

    template <int dim>
    typename PeriodicAxes<dim>::Tree PeriodicAxes<dim>::Balance(
        Tree tree, DyadicTree::BalanceMode mode, unsigned rounds, DyadicTree::BalanceCounters *counters,
        bool redistributeRounds, DyadicTree::LeafFaceContacts<dim> *faces) const
    {
        return tree.Balance(mode, rounds, counters, redistributeRounds, Mask(), faces);
    }
}
