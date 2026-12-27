#pragma once

#include "Geom/Cartesian/CartesianCellNumbering.hpp"
#include "Geom/Cartesian/CartesianSolid.hpp"
#include <optional>
#include <variant>

namespace DNDS::Geom::Cartesian
{
    /// Pure ownership changes. Neither AMR nor a new wall pose can be
    /// admitted by comparing row counts or requested cuts.
    class CartesianRecut
    {
    public:
        using Numbering = std::shared_ptr<const CartesianCellNumbering>;

        /// Caller retains the cut or weight vector through PrepareBatch.
        struct Cuts
        {
            const std::vector<uint64_t> &values;
        };
        struct Weighted
        {
            const std::vector<double> &weights;
            DyadicTree::CutRule rule;
        };
        /// Standalone callers with a previously constructed destination
        /// must still prove exact keys, wall routes and compact support.
        template <int dim>
        struct Routed
        {
            CartesianCellSpace<dim> destination;
            Runtime::RowTransferPlan leaves;
        };
        template <int dim>
        struct Request
        {
            static constexpr int dimension = dim;
            CartesianCellSpace<dim> space;
            CartesianSolidMask<dim> solid;
            Numbering numbering;
            std::variant<Cuts, Weighted, Routed<dim>> selection;
        };
        using Input = std::variant<Request<2>, Request<3>>;

        template <int dim>
        struct Geometry
        {
            static constexpr int dimension = dim;
            CartesianCellSpace<dim> sourceSpace, destinationSpace;
            CartesianSolidMask<dim> sourceSolid, destinationSolid;
            Numbering sourceNumbering, destinationNumbering;
        };
        using State = std::variant<Geometry<2>, Geometry<3>>;
        struct Result
        {
            State geometry;
            Runtime::RowTransferPlan cells;
        };

        /// Stable control slots, including nonmembers. Rank totals are
        /// summed in member order. Identity cuts retain all publications.
        /// A supplied leaf route always goes through full key validation.
        static std::vector<std::optional<Result>> PrepareBatch(
            const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
            const std::vector<std::optional<Input>> &inputs);
        static Result Prepare(const Input &input);
    };
}
