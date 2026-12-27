#pragma once

#include "BoundaryTreeContacts.hpp"
#include <functional>
#include <variant>

namespace DNDS::Geom::Cartesian
{
    /// Batched, bounded contact queries against current owned leaves. Inputs,
    /// callbacks and their backing geometry remain alive until Run returns.
    /// All slots are submitted together; emit is rank-local and synchronous.
    class WallContactBatch
    {
    public:
        template <int dim>
        struct Input
        {
            const DyadicTree::DistributedDyadicTree<dim> &tree;
            const CartesianRoot<dim> &root;
            const BoundaryGeometry &source;
            const std::vector<std::optional<ElementsGeometry::PreparedSimplex>> &facets;
            size_t budget;
            bool computeNominal;
            std::function<std::optional<real>(index, real)> padding;
            std::function<void(index, index, bool, real)> emit;
            WallDetail::ContactCounters &counters;
        };
        using Slot = std::optional<std::variant<Input<2>, Input<3>>>;
        static void Run(const std::shared_ptr<Runtime::CommunicationContext> &control, const std::vector<Slot> &slots);
    };
}
