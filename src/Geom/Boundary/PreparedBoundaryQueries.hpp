#pragma once

#include "BoundaryGeometry.hpp"
#include "Geom/Elements/Geometry/P1BoundaryQueries.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <optional>

namespace DNDS::Geom
{
    struct BoundaryQuerySettings
    {
        /// Both outgoing pending packets and credited incoming packets are
        /// bounded by this count on every rank, including all-to-one fanout.
        size_t maximumRequestsPerRound = 256;
        size_t maximumPointBytes = 4096;
        BoundingBoxBackend localIndex = BoundingBoxBackend::CGAL;
    };
    struct BoundaryQueryCounters
    {
        uint64_t localQueries = 0, rounds = 0, candidateRankRequests = 0, servedRequests = 0;
        uint64_t localCandidates = 0, exactPrimitiveTests = 0, winnerReferences = 0, uniqueWinnerFetches = 0;
        uint64_t pointSentBytes = 0, pointReceivedBytes = 0, winnerSentBytes = 0, winnerReceivedBytes = 0;
        uint64_t peakPendingRequests = 0, peakReceivedRequests = 0, peakPointBytes = 0;
        uint64_t peakWinnerFetchRows = 0, peakServedWinnerRows = 0;
        Setup::ExchangeCounters controls, headers;
    };
    struct BoundaryPointQuery
    {
        index body;
        ElementsGeometry::GeometryPoint point;
        unsigned axis = 0;
        /// Direction along axis; -1 is needed for a half shell open at an upper root side.
        int direction = 1;
    };
    enum class BoundaryPointRelation : uint8_t
    {
        Outside,
        Inside,
        Boundary
    };
    struct BoundaryNearestQuery
    {
        index body;
        ElementsGeometry::GeometryPoint point;
        real maximumDistance;
    };
    struct BoundaryNearestWitness
    {
        BoundaryPrimitive primitive;
        int sourceRank;
        index sourceRow;
        ElementsGeometry::BoundaryClosestWitness closest;
        /// Source-to-represented discrepancy of the winning primitive. This
        /// does not adjust the represented distance or certify a union boundary.
        real representationError;
    };

    /// Mesh-independent, immutable local acceleration of distributed owned
    /// boundary rows. Queries are matching CPU setup collectives, including
    /// empty ranks. Serialize calls on one owner; callbacks never issue MPI.
    /// Only owned geometry, local queries/results, bounded per-round scratch
    /// and O(ranks * selected bodies) bounds are retained. No remote full
    /// surface replica, tree mask, adaptation or solver controller is built.
    class PreparedBoundaryQueries
    {
        friend class BoundaryQueryBatch;
        struct Data;
        std::shared_ptr<const Data> _data;
        explicit PreparedBoundaryQueries(std::shared_ptr<const Data> data) : _data(std::move(data)) {}

    public:
        struct Input
        {
            BoundaryGeometry source;
            std::shared_ptr<Runtime::CommunicationContext> context;
            BoundaryQuerySettings settings{};
        };

        /// Agree the source inventory across control before preparing one
        /// private protocol per member. Directory posts cover every present
        /// slot before a shared wait. Absent slots stay empty on return.
        static std::vector<std::optional<PreparedBoundaryQueries>> PrepareBatch(
            const std::shared_ptr<Runtime::CommunicationContext> &control,
            const std::vector<std::optional<Input>> &inputs);

        /// Explicit common context permits collective rejection of serial
        /// input before creating the service's isolated protocol namespace.
        /// All ranks select the same distributed source publication, as with
        /// other matching native geometry preparation operations.
        static PreparedBoundaryQueries Prepare(BoundaryGeometry source,
                                               std::shared_ptr<Runtime::CommunicationContext> context,
                                               BoundaryQuerySettings settings = {});
        const BoundaryGeometry &Source() const;
        const BoundaryQuerySettings &Settings() const;
        void ValidateFor(const BoundaryGeometry &source) const;
        /// Exact even-odd membership within each selected body, independent of
        /// component winding. Boundary contact takes precedence over parity.
        /// Valid closed, non-self-intersecting represented bodies are assumed.
        /// For an admitted open half wall the caller must use a ray directed
        /// inward from its logical symmetry plane.
        std::vector<BoundaryPointRelation> ClassifyPoints(const std::vector<BoundaryPointQuery> &queries,
                                                          BoundaryQueryCounters *counters = nullptr) const;
        /// Global nearest represented point of the selected body within the
        /// CLOSED radius, or nullopt when no such point exists. Equal exact
        /// distances use stable patch/primitive/piece identity, not rank order.
        /// This is selected-surface semantics, not the exposed boundary of a
        /// union of overlapping bodies. Representation errors remain separate.
        std::vector<std::optional<BoundaryNearestWitness>> NearestWithin(const std::vector<BoundaryNearestQuery> &queries,
                                                                         BoundaryQueryCounters *counters = nullptr) const;
    };

    /// Collective on the supplied control context. Each slot names one
    /// prepared source in its own rank order. Borrow all inputs and distinct
    /// output buffers through completion. Empty owners may still serve peers.
    class BoundaryQueryBatch
    {
        struct Lane;

    public:
        struct Input
        {
            const PreparedBoundaryQueries &boundary;
            const std::vector<BoundaryPointQuery> &points;
            const std::vector<BoundaryNearestQuery> &nearest;
            std::vector<BoundaryPointRelation> &relations;
            std::vector<std::optional<BoundaryNearestWitness>> &winners;
            BoundaryQueryCounters &parityCounters;
            BoundaryQueryCounters &nearestCounters;
        };
        using Slot = std::optional<Input>;
        static void Run(const std::shared_ptr<Runtime::CommunicationContext> &control, const std::vector<Slot> &slots);
    };
}
