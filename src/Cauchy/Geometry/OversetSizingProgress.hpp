#pragma once

#include <array>
#include <cstdint>

namespace DNDS::Cauchy
{
    /// Accepted epoch measurements. Reduce only when writing history.
    /// Counts cover all sizing passes. Payload bytes exclude MPI metadata.
    struct OversetSizingProgress
    {
        static constexpr std::array totals{
            "bg_leaves", "bg_migrated", "bg_size_sources", "bg_size_queries", "bg_size_local",
            "bg_size_remote_owners", "bg_size_candidates", "bg_size_hits", "bg_size_local_hits",
            "bg_size_minima", "bg_size_query_bytes", "bg_size_reply_bytes", "bg_size_minima_bytes",
            "bg_size_tighter", "bg_size_extra_votes", "bg_size_scanned", "bg_size_route_visits",
            "bg_size_served", "bg_size_balance_bytes", "bg_size_coarsen_bytes", "bg_size_migration_bytes",
            "overset_rejected_samples"};
        static constexpr std::array maxima{
            "overset_forced", "overset_changed_cuts", "bg_size_passes", "bg_size_refine_rounds",
            "bg_size_merge_rounds", "bg_size_peak_leaves", "bg_size_peak_candidates", "bg_size_peak_targets",
            "overset_constant_fallback"};
        static constexpr std::array measures{
            "bg_size_max_side_over_cap", "bg_size_max_seconds", "overset_max_seconds"};
        std::array<uint64_t, totals.size()> sum{};
        std::array<uint64_t, maxima.size()> peak{};
        std::array<double, measures.size()> high{};
    };
}
