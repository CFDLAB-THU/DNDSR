#pragma once

#include "Geom/DyadicTree/DistributedDyadicTree.hpp"
#include "DNDS/Core/OptionalRef.hpp"
#include <variant>

namespace DNDS::Geom::DyadicTree
{
    /// One balance scan over a set of immutable tree publications. All
    /// routing, credit and reply rounds run on the control communicator.
    /// Incidence owners and row indices retain the original tree numbering.
    class LeafContacts
    {
        struct Member;

    public:
        template <int dim>
        struct Input
        {
            static constexpr int dimension = dim;
            const DistributedDyadicTree<dim> &tree;
            BalanceMode mode;
            unsigned periodicMask;
            size_t budget;
            TreeQueryCounters &counters;
            std::vector<uint8_t> &refine;
            OptionalRef<LeafFaceContacts<dim>> faces{};
        };
        using Slot = std::optional<std::variant<Input<2>, Input<3>>>;

        /// Supply matching slots, nullopt on nonmembers and an input even
        /// on a member with zero owned leaves. Borrow trees and distinct
        /// output storage through return. Accumulate counters and replace
        /// owned refinement flags and optional face tables on success.
        /// Consume faces only after the caller verifies no refinement is
        /// required anywhere in that tree. A budget bounds both submitted
        /// and served contact counts per round for that member.
        static void Build(const std::shared_ptr<Runtime::CommunicationContext> &control,
                          const std::vector<Slot> &inputs);
    };
}
