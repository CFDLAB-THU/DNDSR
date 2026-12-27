#pragma once
#include "Geom/Cartesian/SizeField.hpp"
#include "Geom/Cartesian/DistributedSizeField.hpp"
#include "Geom/Cartesian/PreparedWallSizing.hpp"
#include "Geom/Cartesian/CartesianSolidTypes.hpp"
#include <variant>

namespace DNDS::Geom::Cartesian
{
    /// Internal construction phase on already admitted mesh slots. Each
    /// pass only refines an unpublished tree. Candidate-parent coarsening
    /// belongs to the separate incremental size update.
    class StaticTreeSizing
    {
    public:
        /// Stable imported support. Only row tables derived from it are
        /// rebuilt after a split. Certified intervals stay in seed SFC order.
        struct Imports
        {
            using Span = std::array<uint64_t, 2>;
            OptionalRef<const BoundaryGeometry> wall;
            std::map<index, WallSizeRule> rules;
            std::vector<std::optional<ElementsGeometry::PreparedSimplex>> facets;
            size_t budget = 0;
            real background = 0, contact = 0;
            bool seed = false, exclude = false, material = false;
            std::vector<Span> spans;
            std::vector<SizeContribution> contributions;
            bool Distributed() const { return wall || material; }
        };
        template <int dim>
        struct Input
        {
            static constexpr int dimension = dim;
            DyadicTree::DistributedDyadicTree<dim> &tree;
            const CartesianRoot<dim> &root;
            const SizeField<dim> &field;
            const SizeUpdateSettings &settings;
            PeriodicAxes<dim> periodic;
            const Imports &imports;
            const std::vector<SolidBodyCertificate> &analytical;
            DyadicTree::LeafFaceContacts<dim> &contacts;
            SizeUpdateCounters &counters;
        };
        using Slot = std::optional<std::variant<Input<2>, Input<3>>>;
        static void Run(const std::shared_ptr<Runtime::CommunicationContext> &control,
                        const std::vector<Slot> &slots);
    };
}
