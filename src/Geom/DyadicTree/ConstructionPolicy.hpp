#pragma once
#include "DNDS/Core/OptionalRef.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <cmath>
#include <cstring>
#include <optional>

namespace DNDS::Geom::DyadicTree
{
    enum class ConstructionMode : uint8_t
    {
        Adaptive,
        Always,
        Never
    };
    struct ConstructionPolicy
    {
        ConstructionMode mode = ConstructionMode::Adaptive;
        double imbalanceTolerance = .40;
        int eligibleRanks = 0;           ///< Zero selects the whole communicator. Otherwise a BG-first prefix.
        uint64_t maximumLocalLeaves = 0; ///< Per-publication bound, zero for unrestricted.
        bool NeedsCut(uint64_t peak, uint64_t ceiling) const
        {
            if (mode != ConstructionMode::Adaptive)
                return mode == ConstructionMode::Always;
            if (peak <= ceiling)
                return false;
            const auto excess = peak - ceiling;
            if (imbalanceTolerance == .4)
                return excess > 2 * (ceiling / 5) + (2 * (ceiling % 5)) / 5;
            return double(excess) / double(ceiling) > imbalanceTolerance;
        }
        std::array<uint64_t, 4> Controls() const
        {
            uint64_t bits;
            static_assert(sizeof(bits) == sizeof(imbalanceTolerance));
            std::memcpy(&bits, &imbalanceTolerance, sizeof(bits));
            return {uint64_t(mode), bits, uint64_t(eligibleRanks), maximumLocalLeaves};
        }
        template <class Tree>
        int LocalOwners(const Tree &tree) const
        {
            const int owners = eligibleRanks ? eligibleRanks : tree.Size();
            DNDS_check_throw_info(owners > 0 && owners <= tree.Size() && (tree.Rank() < owners || !tree.OwnedCount()) &&
                                      mode <= ConstructionMode::Never && imbalanceTolerance >= 0 && std::isfinite(imbalanceTolerance) &&
                                      (!maximumLocalLeaves || uint64_t(tree.OwnedCount()) <= maximumLocalLeaves),
                                  "invalid construction policy, ineligible BG owner or initial storage limit exceeded");
            return owners;
        }
        template <class Tree>
        int Validate(const Tree &tree) const
        {
            Setup::AgreeControl(tree.Context(), Controls());
            int owners = 0;
            tree.Context()->LocalStage([&]
                                       { owners = LocalOwners(tree); });
            return owners;
        }
    };

    struct ConstructionRound
    {
        uint64_t input = 0, splits = 0, total = 0, peak = 0, ceiling = 0, postPeak = 0;
        int owners = 0;
        bool cut = false, precut = false;
        double migrationSeconds = 0;
        double PeakOverMean() const { return total ? double(peak) * owners / double(total) : 0; }
        double PeakOverCeiling() const { return ceiling ? double(peak) / double(ceiling) : 0; }
    };

    /// Standalone one-slot adapter for refinement and balance repair.
    template <class Tree>
    Tree ConstructionSplit(const Tree &input, const std::vector<uint8_t> &marks, const ConstructionPolicy &policy,
                           Setup::ExchangeCounters &migration, std::vector<ConstructionRound> &history);
}
