#pragma once

#include "DistributedSizeField.hpp"
#include <optional>
#include <variant>

namespace DNDS::Geom::Cartesian
{
    /// Batched, stationary size queries. Slot order is shared by control ranks;
    /// absent slots denote ranks outside the tree communicator.
    class SizeContributionBatch
    {
    public:
        template <int dim>
        struct Input
        {
            const DyadicTree::DistributedDyadicTree<dim> &tree;
            const CartesianRoot<dim> &root;
            const std::vector<SizeContribution> &owned;
            real backgroundCap;
            bool requireContained;
            SizingRoute route;
            std::vector<real> &caps;
        };
        using Slot = std::optional<std::variant<Input<2>, Input<3>>>;
        static void Run(const std::shared_ptr<Runtime::CommunicationContext> &control,
                        const std::vector<Slot> &slots);
    };
}
