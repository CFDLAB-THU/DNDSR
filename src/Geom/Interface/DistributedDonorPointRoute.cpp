#include "DistributedDonorPointRoute.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <set>
#include <cmath>

namespace DNDS::Geom
{
    namespace R = Runtime;
    struct DistributedDonorPointRoute::Data
    {
        std::shared_ptr<R::CommunicationContext> context;
        std::optional<EntitySpace> donors;
        std::vector<DonorPointMatch> matches;
        std::shared_ptr<const void> geometry;
        std::function<void()> validate;
        DonorRouteIdentity identity;
        bool hostOnly;
        R::Array<index> cells;
        R::Array<real> points;
        R::RowTransferPlan resultRoute;
        R::Array<index>::ReadLease cellPin;
        R::Array<real>::ReadLease pointPin;
        Data(std::shared_ptr<R::CommunicationContext> communication, std::optional<EntitySpace> spaces,
             std::vector<DonorPointMatch> input, std::shared_ptr<const void> publication,
             std::function<void()> check, DonorRouteIdentity key, bool cpu,
             R::Array<index> rows, R::Array<real> locations, R::RowTransferPlan route)
            : context(std::move(communication)), donors(std::move(spaces)), matches(std::move(input)),
              geometry(std::move(publication)), validate(std::move(check)), identity(key), hostOnly(cpu),
              cells(std::move(rows)), points(std::move(locations)), resultRoute(std::move(route)),
              cellPin(cells.Read()), pointPin(points.Read()) {}
    };

    DistributedDonorPointRoute DistributedDonorPointRoute::Prepare(
        std::shared_ptr<R::CommunicationContext> context, std::optional<EntitySpace> donorCells,
        std::vector<DonorPointMatch> matches, std::shared_ptr<const void> publication,
        std::function<void()> validatePublication, std::function<index(index)> originalCellId,
        DonorRouteIdentity identity, bool hostOnly)
    {
        DNDS_check_throw_info(context, "donor route requires a coupling context");
        const MPIInfo mpi(context->Communicator());
        Setup::AgreeControl(context, std::array<uint64_t, 5>{identity.domain, identity.epoch, identity.time, identity.layout, hostOnly});
        std::vector<std::vector<index>> peers;
        R::Array<index> metadata;
        R::Array<real> points;
        context->LocalStage([&]
                            {
            DNDS_check_throw_info(publication && validatePublication, "donor route requires retained geometry and validation");
            validatePublication();
            if (donorCells)
            {
                donorCells->Validate();
                DNDS_check_throw_info(donorCells->Kind() == EntityKind::Cell && originalCellId, "local donor domain lacks cell identity validation");
            }
            peers.resize(size_t(mpi.size));
            metadata = R::Array<index>(R::RowLayout::Dense(matches.size(), 2));
            points = R::Array<real>(R::RowLayout::Dense(matches.size(), 3));
            auto ids = metadata.Write();
            auto locations = points.Write();
            std::set<index> unique;
            for (size_t row = 0; row < matches.size(); ++row)
            {
                const auto &match = matches[row];
                DNDS_check_throw_info(match.queryId >= 0 && unique.insert(match.queryId).second, "invalid or duplicated receiver query ID");
                DNDS_check_throw_info(match.donorRank >= 0 && match.donorRank < mpi.size && match.donorOwnedCell >= 0 && match.donorCellId >= 0,
                                      "incomplete selected donor ownership/identity");
                DNDS_check_throw_info(match.receiverPoint.allFinite() && match.donorPoint.allFinite(), "nonfinite donor/query coordinates");
                DNDS_check_throw_info(match.kind == DonorPointKind::SurfaceProjection || match.kind == DonorPointKind::VolumeContainment, "invalid donor match kind");
                DNDS_check_throw_info(match.kind != DonorPointKind::VolumeContainment || (hostOnly && match.coordinateError), "volume route requires CPU placement and a coordinate error bound");
                if (match.coordinateError)
                    DNDS_check_throw_info(std::isfinite(*match.coordinateError) && *match.coordinateError >= 0, "invalid donor coordinate error");
                peers[size_t(match.donorRank)].push_back(index(row));
                ids.View()(row, 0) = match.donorOwnedCell;
                ids.View()(row, 1) = match.donorCellId;
                for (int axis = 0; axis < 3; ++axis) locations.View()(row, axis) = match.donorPoint[axis];
            } });
        const auto route = R::SparseBatchExchange::Build(context, index(matches.size()), std::move(peers));
        metadata = route.Exchange(metadata);
        points = route.Exchange(points);
        std::shared_ptr<const Data> data;
        context->LocalStage([&]
                            {
            validatePublication();
            const auto ids = metadata.Read();
            R::Array<index> cells = R::BuildArrayRows<index>(size_t(metadata.RowCount()), [](size_t) { return size_t(1); },
                [&](size_t row, auto output)
                {
                    const auto cell = ids.View()(row, 0);
                    DNDS_check_throw_info(donorCells && cell >= 0 && cell < donorCells->NumOwned(), "selected donor is not owned by its destination domain");
                    DNDS_check_throw_info(originalCellId(cell) == ids.View()(row, 1), "selected donor cell identity changed or belongs to another domain");
                    output[0] = cell;
                }, 1);
            data = std::make_shared<const Data>(context, std::move(donorCells), std::move(matches),
                std::move(publication), std::move(validatePublication), identity, hostOnly,
                std::move(cells), std::move(points), route.Route().Reverse()); });
        return DistributedDonorPointRoute(std::move(data));
    }

    DistributedDonorPointRoute DistributedDonorPointRoute::FromSurface(DistributedInterfacePointMap map)
    {
        const auto context = map.Context();
        std::shared_ptr<const DistributedInterfacePointMap> retained;
        std::optional<EntitySpace> donors;
        std::vector<DonorPointMatch> matches;
        context->LocalStage([&]
                            {
            map.Validate();
            retained = std::make_shared<const DistributedInterfacePointMap>(std::move(map));
            if (retained->HasLocalDonor()) donors = retained->Donor().Cells();
            matches.reserve(size_t(retained->Size()));
            for (index row = 0; row < retained->Size(); ++row)
            {
                const auto match = retained->Get(row);
                matches.push_back({match.geometry.queryId, match.donorRank, match.donorOwnedCell, match.donorCellOriginalId,
                    match.geometry.queryPoint, match.geometry.donorPoint, DonorPointKind::SurfaceProjection, std::nullopt});
            } });
        return Prepare(context, std::move(donors), std::move(matches), retained->Publication(), [retained]
                       { retained->Validate(); }, [retained](index cell)
                       { return retained->Donor().OriginalCellId(cell); }, {}, false);
    }

    void DistributedDonorPointRoute::Validate() const
    {
        DNDS_check_throw_info(_data, "donor route is unprepared or moved");
        _data->validate();
        if (_data->donors)
            _data->donors->Validate();
    }
    void DistributedDonorPointRoute::ValidateFor(const std::shared_ptr<const void> &publication, DonorRouteIdentity identity) const
    {
        Validate();
        DNDS_check_throw_info(publication == _data->geometry && identity == _data->identity, "donor route geometry/time/layout identity mismatch");
    }
    index DistributedDonorPointRoute::Size() const
    {
        Validate();
        return index(_data->matches.size());
    }
    bool DistributedDonorPointRoute::HasLocalDonor() const
    {
        Validate();
        return bool(_data->donors);
    }
    bool DistributedDonorPointRoute::HostOnly() const
    {
        Validate();
        return _data->hostOnly;
    }
    const EntitySpace &DistributedDonorPointRoute::DonorCells() const
    {
        Validate();
        DNDS_check_throw_info(_data->donors, "this rank is not a donor-domain member");
        return *_data->donors;
    }
    const DonorRouteIdentity &DistributedDonorPointRoute::Identity() const
    {
        Validate();
        return _data->identity;
    }
    DonorPointMatch DistributedDonorPointRoute::Get(index query) const
    {
        Validate();
        DNDS_check_throw_info(query >= 0 && query < index(_data->matches.size()), "donor query row outside the retained layout");
        return _data->matches[size_t(query)];
    }
    std::shared_ptr<R::CommunicationContext> DistributedDonorPointRoute::Context() const
    {
        DNDS_check_throw_info(_data, "donor route is unprepared or moved");
        return _data->context;
    }
    const R::Array<index> &DistributedDonorPointRoute::DonorQueryCells() const
    {
        Validate();
        return _data->cells;
    }
    const R::Array<real> &DistributedDonorPointRoute::DonorQueryPoints() const
    {
        Validate();
        return _data->points;
    }
    const R::RowTransferPlan &DistributedDonorPointRoute::ReturnRoute() const
    {
        Validate();
        return _data->resultRoute;
    }
}
