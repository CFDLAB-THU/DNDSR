#pragma once

#include "DNDS/Core/OptionalRef.hpp"
#include "Geom/Access/EntitySpace.hpp"

namespace DNDS::Geom::TreeOverset
{
    class ActiveCellFaces;
}

namespace DNDS::Geom::Cartesian
{
    /// Immutable ordering of numerical cells on a retained leaf closure.
    /// Moving stages may share support while exposing different equations.
    /// Only construction communicates. Conversions are local setup operations.
    class CartesianCellNumbering
    {
        struct State;
        struct Member;
        std::shared_ptr<const State> _state;
        explicit CartesianCellNumbering(std::shared_ptr<const State> state) : _state(std::move(state)) {}

    public:
        /// Supply owned material flags directly for a union of moving stages,
        /// or derive them from a settled active face publication. The caller
        /// retains the input through BuildBatch.
        class Input
        {
            friend struct Member;
            const EntitySpace &leaves;
            OptionalRef<const std::vector<uint8_t>> support = {};
            const TreeOverset::ActiveCellFaces *faces = nullptr;

        public:
            Input(const EntitySpace &leaves, const std::vector<uint8_t> &support) : leaves(leaves), support(support) {}
            explicit Input(const TreeOverset::ActiveCellFaces &faces);
        };

        /// All control ranks submit slots in the same order. A nonmember
        /// omits its input, while an empty member still supplies its space.
        /// Compact IDs follow material order within each member rank.
        static std::vector<std::optional<CartesianCellNumbering>> BuildBatch(
            const MPIInfo &control, const std::vector<std::optional<Input>> &slots,
            std::shared_ptr<Runtime::CommunicationContext> context = {});

        static CartesianCellNumbering Build(const EntitySpace &leaves, const std::vector<uint8_t> &ownedSupport);
        static CartesianCellNumbering Build(const TreeOverset::ActiveCellFaces &faces);
        const EntitySpace &Leaves() const;
        const EntitySpace &Cells() const;
        /// True only when all ranks have the original owner and ghost rows.
        bool IsIdentity() const;
        index CellToLeaf(index cell) const;
        /// An excluded material leaf returns UnInitIndex.
        index LeafToCell(index leaf) const;
        std::shared_ptr<const void> Publication() const { return _state; }
    };
}
