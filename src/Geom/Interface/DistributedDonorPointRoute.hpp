#pragma once

#include "BoundaryInterface.hpp"
#include "DNDS/Runtime/Communication/SparseBatchExchange.hpp"
#include <functional>

namespace DNDS::Geom
{
    enum class DonorPointKind : uint8_t
    {
        SurfaceProjection,
        VolumeContainment
    };

    struct DonorRouteIdentity
    {
        uint64_t domain = 0, epoch = 0, time = 0, layout = 0;
        bool operator==(const DonorRouteIdentity &other) const
        {
            return domain == other.domain && epoch == other.epoch && time == other.time && layout == other.layout;
        }
    };

    struct DonorPointMatch
    {
        index queryId = -1;
        int donorRank = -1;
        index donorOwnedCell = -1, donorCellId = -1;
        tPoint receiverPoint = tPoint::Zero();
        /// Physical coordinates in the donor's retained reference geometry,
        /// not element parameters and not its posed world coordinates.
        tPoint donorPoint = tPoint::Zero();
        DonorPointKind kind = DonorPointKind::VolumeContainment;
        /// Bound on the approximate donorPoint coordinates when provided by a
        /// certified volume locator. Surface projection retains its historical
        /// numerical contract and uses nullopt rather than claiming zero error.
        std::optional<real> coordinateError;
    };

    /// One donor domain and one exact geometry/time/layout identity. Preparation
    /// routes chosen samples to actual owned donor cells and retains the return
    /// route. Geometry selection is a producer contract: this class verifies
    /// each supplied row's ranks, persistent cell IDs, frames and snapshot validity,
    /// but does not turn arbitrary coordinates into a containment certificate.
    /// An overset producer must supply its active-volume containment result
    /// for every required fluid receiver; omitted receivers cannot be inferred
    /// from the remaining matches and must be checked against its face layout.
    class DistributedDonorPointRoute
    {
        struct Data;
        std::shared_ptr<const Data> _data;
        explicit DistributedDonorPointRoute(std::shared_ptr<const Data> data) : _data(std::move(data)) {}

    public:
        /// Collective on coupling, including donor-domain nonmembers. Local
        /// validation callbacks must not communicate or mutate publications.
        /// originalCellId is queried only on actual donor owners. Retaining
        /// publication and validatePublication preserves geometry lifetimes;
        /// ValidateFor rejects reuse at a different epoch/time/layout.
        static DistributedDonorPointRoute Prepare(
            std::shared_ptr<Runtime::CommunicationContext> coupling,
            std::optional<EntitySpace> donorCells,
            std::vector<DonorPointMatch> matches,
            std::shared_ptr<const void> publication,
            std::function<void()> validatePublication,
            std::function<index(index)> originalCellId,
            DonorRouteIdentity identity, bool hostOnly = true);

        /// One independent directed lane. Callbacks inspect only the local
        /// publication. A nonmember supplies no donor space but can receive.
        struct Input
        {
            std::optional<EntitySpace> donorCells;
            std::vector<DonorPointMatch> matches;
            std::shared_ptr<const void> publication;
            std::function<void()> validatePublication;
            std::function<index(index)> originalCellId;
            DonorRouteIdentity identity;
            bool hostOnly = true;
        };
        /// Prepare all directed lanes in a common sparse exchange. Keep
        /// independent receiver order, sample numbers and version guards.
        static std::vector<DistributedDonorPointRoute> PrepareBatch(
            const std::shared_ptr<Runtime::CommunicationContext> &coupling, std::vector<Input> inputs);

        /// Preserve surface projection semantics and the historical public API.
        /// The retained map validates the patch/pose; receivers keep the original
        /// query point and donors evaluate at the projected reference point.
        static DistributedDonorPointRoute FromSurface(DistributedInterfacePointMap map);
        /// Match donor identities for an ordered set of independent patches
        /// with one sparse request route. Input maps share the coupling order.
        static std::vector<DistributedDonorPointRoute> FromSurfaces(
            const std::shared_ptr<Runtime::CommunicationContext> &context, std::vector<DistributedInterfacePointMap> maps);

        void Validate() const;
        void ValidateFor(const std::shared_ptr<const void> &publication, DonorRouteIdentity identity) const;
        index Size() const;
        bool HasLocalDonor() const;
        bool HostOnly() const;
        const EntitySpace &DonorCells() const;
        const DonorRouteIdentity &Identity() const;
        DonorPointMatch Get(index query) const;
        std::shared_ptr<Runtime::CommunicationContext> Context() const;
        /// Immutable host arrays in actual donor-query order. They are pinned
        /// for this route's lifetime; consumers may share handles or copy them.
        const Runtime::Array<index> &DonorQueryCells() const;
        const Runtime::Array<real> &DonorQueryPoints() const;
        const Runtime::RowTransferPlan &ReturnRoute() const;
        std::shared_ptr<const void> Publication() const { return _data; }
    };
}
