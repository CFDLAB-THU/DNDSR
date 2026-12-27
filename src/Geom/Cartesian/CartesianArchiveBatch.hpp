#pragma once
#include "CartesianSolidSnapshot.hpp"
#include "CartesianTreeArchiveData.hpp"
#include "CartesianSpaceBatch.hpp"

namespace DNDS::Geom::Cartesian
{
    /// A file provider reads only the selected rows and metadata. The serializer
    /// can close before any tree directory, contact, ghost or mask is built.
    /// Keep slot order identical on control, including absent memberships.
    class CartesianArchiveBatch
    {
    public:
        template <int dim>
        struct Image
        {
            static constexpr int dimension = dim;
            std::shared_ptr<Runtime::CommunicationContext> context;
            TreeArchiveDetail::Rows<dim> rows;
            CartesianSolidSnapshot<dim> solid;
            DyadicTree::BalanceMode minimum;
        };
        using Slot = std::optional<std::variant<Image<2>, Image<3>>>;
        struct Output
        {
            std::vector<CartesianSpaceBatch::Result> spaces;
            std::vector<CartesianSolidSnapshotBatch::Mask> masks;
        };

        /// Collective file access on a single admitted membership. Both
        /// groups use the same partition, including preserved writer cuts.
        static Slot Read(int dimension, const std::shared_ptr<Runtime::CommunicationContext> &context,
                         const Serializer::SerializerBaseSSP &serializer, Serializer::ArrayGlobalOffset partition,
                         DyadicTree::BalanceMode minimum = DyadicTree::BalanceMode::Face);

        /// No further file operations. Validate the stronger of the requested
        /// and recorded balance contracts without modifying the saved leaves.
        static Output Restore(const std::shared_ptr<Runtime::CommunicationContext> &control,
                              std::vector<Slot> inputs);
    };
}
