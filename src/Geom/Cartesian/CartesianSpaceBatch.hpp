#pragma once

#include "Geom/Cartesian/CartesianCellSpace.hpp"
#include <variant>

namespace DNDS::Geom::Cartesian
{
    /// Follow a pure SFC recut with the existing oriented face incidences.
    /// AMR, reordering and changed periodicity require fresh contact discovery.
    /// Slots have the same order on control. Each member retains the source,
    /// the admitted leaf permutation and its destination tree through Build.
    class CartesianSpaceBatch
    {
        struct Common;
        struct Member;
        struct FreshMember;

    public:
        template <int dim>
        struct Input
        {
            static constexpr int dimension = dim;
            const CartesianCellSpace<dim> &source;
            const Runtime::RowTransferPlan &leaves;
            const DyadicTree::DistributedDyadicTree<dim> &tree;
        };
        template <int dim>
        struct Fresh
        {
            static constexpr int dimension = dim;
            const DyadicTree::DistributedDyadicTree<dim> &tree;
            CartesianRoot<dim> root;
            std::array<int32_t, 2 * dim> zones;
            PeriodicAxes<dim> periodic;
            const DyadicTree::LeafFaceContacts<dim> &contacts;
        };
        using FreshSlot = std::optional<std::variant<Fresh<2>, Fresh<3>>>;
        using Slot = std::optional<std::variant<Input<2>, Input<3>>>;
        using Result = std::optional<std::variant<CartesianCellSpace<2>, CartesianCellSpace<3>>>;

        /// Local projection of a prepared coupling tree onto its ordered
        /// prefix of owners. Discarded ranks must own no leaves and have no
        /// halo traffic. The caller admits the same destination group and
        /// epoch on all ranks and agrees failures on the coupling group.
        /// Returns full leaf geometry sharing the immutable Runtime arrays.
        template <int dim>
        static CartesianCellSpace<dim> OwnerPrefix(
            const CartesianCellSpace<dim> &source, const std::shared_ptr<Runtime::CommunicationContext> &destination);

        /// All fresh spaces share a ghost request round. Tree and contact
        /// inputs are consumed by Submit. The controller retains the detached
        /// candidate until Wait or drains posted traffic on rejection.
        class FreshRound
        {
            struct State;
            std::unique_ptr<State> _state;

        public:
            FreshRound();
            ~FreshRound();
            FreshRound(const FreshRound &) = delete;
            FreshRound &operator=(const FreshRound &) = delete;
            void Submit(const std::shared_ptr<Runtime::CommunicationContext> &control,
                        const std::vector<FreshSlot> &inputs);
            std::vector<Result> Wait();
        };

        /// Build from final balance contacts. Inputs and their publications stay
        /// alive through this collective; absent slots denote nonmembers.
        static std::vector<Result> BuildFresh(const std::shared_ptr<Runtime::CommunicationContext> &control,
                                              const std::vector<FreshSlot> &inputs);

        /// Exchange face neighbors in one round, then request the new ghost
        /// rows in another. Only local slots return a prepared publication.
        static std::vector<Result> Build(const MPIInfo &control, const std::vector<Slot> &inputs,
                                         std::shared_ptr<Runtime::CommunicationContext> context);
    };
}
