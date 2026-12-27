#pragma once

#include "CartesianSolid.hpp"
#include <optional>
#include <variant>

namespace DNDS::Geom::Cartesian
{
    /// Coordinated preparation of independent static solid masks. A missing
    /// slot denotes a nonmember; present zero-row members still participate.
    class CartesianSolidBatch
    {
    public:
        template <int dim>
        struct Input
        {
            static constexpr int dimension = dim;
            const CartesianCellSpace<dim> &space;
            std::vector<SolidBodyCertificate> bodies;
            SolidGuardSettings guards;
            /// Without records, evaluate body certificates. Supplied center
            /// rows may only mark fluid or hole. Whole-box records can also
            /// retain a forcing band. Borrow rows until Build returns.
            OptionalRef<const std::vector<SolidCellRecord>> records{};
            bool certifiedRows = false;
        };
        using Slot = std::optional<std::variant<Input<2>, Input<3>>>;
        using Mask = std::optional<std::variant<CartesianSolidMask<2>, CartesianSolidMask<3>>>;
        static std::vector<Mask> Build(const std::shared_ptr<Runtime::CommunicationContext> &control,
                                       std::vector<Slot> slots);

    private:
        struct Batch;
    };
}
