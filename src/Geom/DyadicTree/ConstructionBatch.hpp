#pragma once

#include "Geom/DyadicTree/DistributedDyadicTree.hpp"
#include <variant>

namespace DNDS::Geom::DyadicTree
{
    /// One level of refinement on independent trees. Only rank metadata and
    /// SFC cuts are replicated. Parents move first if their local expansion
    /// would exceed the storage limit. Marks follow the exact parent route.
    class ConstructionBatch
    {
        struct Member;
        struct Import;

    public:
        using Tree = std::variant<DistributedDyadicTree<2>, DistributedDyadicTree<3>>;
        template <int dim>
        struct Request
        {
            static constexpr int dimension = dim;
            const DistributedDyadicTree<dim> &tree;
            const std::vector<uint8_t> &marks;
            ConstructionPolicy policy;
        };
        using Slot = std::optional<std::variant<Request<2>, Request<3>>>;
        struct Result
        {
            Tree tree;
            ConstructionRound report;
            Setup::ExchangeCounters migration;
        };

        /// Imported leaf keys occupy the supplied rank's contiguous SFC
        /// interval. Keep endpoints unsigned even when RootEnd is 2^63.
        struct Owned
        {
            std::shared_ptr<Runtime::CommunicationContext> context;
            int dimension;
            unsigned height;
            SfcOrdering ordering;
            uint64_t generation;
            Runtime::Array<uint32_t> keys;
        };
        using OwnedSlot = std::optional<Owned>;
        /// Validate local runs, post every directory gather and check the
        /// exact tiling before publishing any tree. No topology is inferred.
        static std::vector<std::optional<Tree>> Restore(const std::shared_ptr<Runtime::CommunicationContext> &control,
                                                        std::vector<OwnedSlot> inputs);

        /// Local root after group admission. Member rank zero owns the root.
        template <int dim>
        static DistributedDyadicTree<dim> Root(const std::shared_ptr<Runtime::CommunicationContext> &context,
                                               unsigned height, SfcOrdering ordering);

        /// All ranks supply the same slot count and retain inputs through
        /// return. Empty slots are nonmembers. An unchanged member retains
        /// the original publication and has report.splits == 0.
        static std::vector<std::optional<Result>> Split(const std::shared_ptr<Runtime::CommunicationContext> &control,
                                                        const std::vector<Slot> &inputs);
    };
}
