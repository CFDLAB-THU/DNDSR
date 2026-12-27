#pragma once
#include "Geom/Cartesian/SizeField.hpp"
#include <variant>

namespace DNDS::Geom::Cartesian
{
    /// Internal construction phase on already admitted mesh slots. Each
    /// pass only refines an unpublished tree. Candidate-parent coarsening
    /// belongs to the separate incremental size update.
    class StaticTreeSizing
    {
    public:
        template <int dim>
        struct Input
        {
            static constexpr int dimension = dim;
            DyadicTree::DistributedDyadicTree<dim> &tree;
            const CartesianRoot<dim> &root;
            const SizeField<dim> &field;
            const SizeUpdateSettings &settings;
            PeriodicAxes<dim> periodic;
            const SizePreparation<dim> &preparation;
            DyadicTree::LeafFaceContacts<dim> &contacts;
            SizeUpdateCounters &counters;
        };
        using Slot = std::optional<std::variant<Input<2>, Input<3>>>;
        static void Run(const std::shared_ptr<Runtime::CommunicationContext> &control,
                        const std::vector<Slot> &slots);
    };
}
