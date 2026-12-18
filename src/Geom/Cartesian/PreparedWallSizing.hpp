#pragma once

#include "SizeField.hpp"
#include "Geom/Boundary/BoundaryGeometry.hpp"

namespace DNDS::Geom::Cartesian
{
    struct WallSizeRule
    {
        index body = -1;
        real cap = 0;
        /// Euclidean physical wall-distance band. Conservative box expansion
        /// can also refine diagonal points outside that band. Zero is a pure
        /// surface-contact cap. Source representation discrepancy is added.
        real band = 0;
    };
    struct WallSizingSettings
    {
        size_t maximumFacetsPerRound = 256;
        uint64_t revision = 1;
        /// Positive only for the surface seed pass. Clear boxes use this background side.
        real clearSize = 0;
    };
    struct WallSizingCounters
    {
        uint64_t requestedKeys = 0, localLeavesScanned = 0, cappedKeys = 0;
        uint64_t routedFacets = 0, servedFacets = 0, rounds = 0;
        uint64_t peakPendingFacets = 0, peakReceivedFacets = 0, exactContactTests = 0;
        /// Gathered request-directory bytes including the local rank entry.
        uint64_t rankRequestMetadataBytes = 0;
        DyadicTree::TreePredicateQueryCounters tree;
        Setup::ExchangeCounters credits, facets;
    };

    /// Reusable owned exact boundary cache for cap-only collective refresh.
    /// No Cartesian face mesh, sign classification, wall mask, nearest queries
    /// or guard-probe lifecycle is constructed here. Those remain final wall
    /// preparation responsibilities after the existing adaptation loop finishes.
    template <int dim>
    class PreparedWallSizing
    {
        struct Data;
        std::shared_ptr<const Data> _data;
        explicit PreparedWallSizing(std::shared_ptr<const Data> data) : _data(std::move(data)) {}

    public:
        static PreparedWallSizing Prepare(BoundaryGeometry source,
                                          std::shared_ptr<Runtime::CommunicationContext> context,
                                          std::vector<WallSizeRule> rules, WallSizingSettings settings = {});
        /// Matching collective. Returned pure-local envelopes are the min of
        /// the base lower bound and every possible wall cap. The base upper
        /// bound remains a valid upper bound. Unknown boxes reject. Keys must
        /// be owned leaves or actual parents of owned leaves for the phase;
        /// FinalLeaves must cover every owned leaf. Output counters replace
        /// only after successful preparation, and no old support is mutated.
        SizeField<dim> Evaluate(const DyadicTree::DistributedDyadicTree<dim> &tree, const CartesianRoot<dim> &root,
                                SizeEvaluationPhase phase, const std::vector<DyadicTree::DyadicNodeKey<dim>> &keys,
                                const SizeField<dim> &base, uint64_t providerVersion,
                                WallSizingCounters *counters = nullptr) const;
        /// Adapter for the existing PrepareSizeUpdate/InitializeTree hook.
        SizePreparation<dim> Preparation() const;
        const BoundaryGeometry &Source() const;
        void ValidateFor(const BoundaryGeometry &source) const;
    };
    extern template class PreparedWallSizing<2>;
    extern template class PreparedWallSizing<3>;
}
