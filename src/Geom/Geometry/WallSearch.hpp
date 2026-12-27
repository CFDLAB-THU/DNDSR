#pragma once

#include "Geom/Geometry/Geometric.hpp"
#include "DNDS/Config/ConfigParam.hpp"
#include <memory>
#include <vector>

namespace DNDS::Runtime
{
    class CommunicationContext;
}

namespace DNDS::Geom
{
    /// Independent of representation, execution concurrency and wall selection.
    struct WallSearchOptions
    {
        std::string backend = "automatic";
        int prefixDepth = 2, replyDepth = 2;
        index requestBytes = 65536, replyBytes = 1048576, prefixBytes = 67108864;
        DNDS_DECLARE_CONFIG(WallSearchOptions)
        {
            DNDS_FIELD(backend, "Wall search transport", Config::enum_values({"automatic", "legacyReplicated", "pointQuery", "distributedBVH"}));
            DNDS_FIELD(prefixDepth, "Published BVH child levels after the root");
            DNDS_FIELD(replyDepth, "Additional child levels per subtree reply");
            DNDS_FIELD(requestBytes, "Maximum outgoing or incoming request payload per round");
            DNDS_FIELD(replyBytes, "Maximum outgoing or incoming reply payload per round");
            DNDS_FIELD(prefixBytes, "Maximum gathered BVH prefix payload per rank");
        }
    };
    struct WallSearchCounters
    {
        uint64_t prefixBytes = 0, requestedIds = 0, acquiredNodes = 0, acquiredFacets = 0, localTests = 0;
        uint64_t rounds = 0, requestBytes = 0, replyBytes = 0, controlBytes = 0, peakOwnerBytes = 0, peakCachedBytes = 0;
        /// In streamed mode track repeated IDs in bounded slots. Refetches
        /// give a lower bound when the tracking table has evicted entries.
        uint64_t refetchedFacets = 0, refetchTrackingEvictions = 0, peakRemoteFacets = 0;
    };
    struct WallPatch
    {
        index source = -1, piece = 0;
        Eigen::Matrix<real, 3, 3> xyz = Eigen::Matrix<real, 3, 3>::Zero();
    };
    struct WallSelection
    {
        std::string name;
        int vertices = 0;
        std::vector<WallPatch> patches;
    };
    struct NodalWallHit
    {
        static constexpr real unavailable = -1;
        index source = -1, piece = -1;
        tPoint displacement = tPoint::Zero();
        real distance = 0, absoluteError = unavailable;
        bool Available() const { return source >= 0; }
        bool Certified() const { return Available() && absoluteError >= 0 && std::isfinite(absoluteError); }
        void AddError(real extra);
    };
    struct NodalWallResult
    {
        std::string name;
        std::vector<NodalWallHit> owned;
        WallSearchCounters counters;
    };

    /// Collective search at arbitrary rank-local coordinates against owned P1
    /// pieces. Empty point and source lists are valid on individual ranks;
    /// every rank must participate in the same ordered selections. Distances
    /// and their error intervals describe the represented pieces only.
    /// Positive pointBatchSize streams the remote BVH and keeps at most
    /// replyBytes of serialized remote primitive records at a time across
    /// all selections. A reused selection keeps its own name and hits but
    /// incurs no additional traffic. Shared control traffic and round counts
    /// appear on the first distinct result for each spatial search.
    std::vector<NodalWallResult> SearchWallDistance(
        const std::shared_ptr<Runtime::CommunicationContext> &context,
        const std::vector<WallSelection> &selections, const std::vector<tPoint> &points,
        const WallSearchOptions &search = {}, int execution = 0, index pointBatchSize = 0);

    namespace WallSearchDetail
    {
        using Context = std::shared_ptr<Runtime::CommunicationContext>;
        NodalWallResult Replicated(const Context &, const WallSelection &, const std::vector<tPoint> &, int);
        NodalWallResult PointQuery(const Context &, const WallSelection &, const std::vector<tPoint> &, int);
        NodalWallResult Distributed(const Context &context, const WallSelection &source,
                                    const std::vector<tPoint> &points, const WallSearchOptions &options, int concurrency,
                                    index pointBatchSize = 0);
    }
}
