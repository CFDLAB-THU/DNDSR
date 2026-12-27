#include "DistributedDonorPointRoute.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include <set>
#include <cmath>

namespace DNDS::Geom::DonorDetail
{
    struct Request
    {
        index slot, cell, persistent;
        real point[3];
    };
}

namespace DNDS::Runtime
{
    template <>
    struct ElementSchemaProvider<Geom::DonorDetail::Request>
    {
        static ElementSchema Get()
        {
            using T = Geom::DonorDetail::Request;
            using S = ElementScalar;
            return ElementSchema::Record("Geom.DonorPointRequest.v1", sizeof(T),
                                         {{"slot", offsetof(T, slot), S::I64},
                                          {"cell", offsetof(T, cell), S::I64},
                                          {"persistent", offsetof(T, persistent), S::I64},
                                          {"point", offsetof(T, point), S::F64, 3}},
                                         {}, alignof(T));
        }
    };
}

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
        std::vector<Input> inputs;
        inputs.push_back({std::move(donorCells), std::move(matches), std::move(publication),
                          std::move(validatePublication), std::move(originalCellId), identity, hostOnly});
        auto routes = PrepareBatch(context, std::move(inputs));
        return std::move(routes.front());
    }

    std::vector<DistributedDonorPointRoute> DistributedDonorPointRoute::PrepareBatch(
        const std::shared_ptr<R::CommunicationContext> &context, std::vector<Input> inputs)
    {
        DNDS_check_throw_info(context, "donor route requires a coupling context");
        const MPIInfo mpi(context->Communicator());
        std::string description;
        std::vector<R::RowTransferPlan::KnownRows> returns;
        std::vector<std::vector<index>> peers;
        R::Array<DonorDetail::Request> wire;
        context->LocalStage([&]
                            {
            peers.resize(size_t(mpi.size));
            returns.resize(inputs.size());
            size_t count = 0;
            for (const auto &input : inputs)
            {
                const auto &key = input.identity;
                for (uint64_t field : {key.domain, key.epoch, key.time, key.layout, uint64_t(input.hostOnly)})
                    description += std::to_string(field) + "/";
                DNDS_check_throw_info(input.matches.size() <= size_t(INT_MAX) - count, "donor query batch exceeds MPI range");
                count += input.matches.size();
            }
            wire = R::Array<DonorDetail::Request>(R::RowLayout::Dense(count, 1));
            auto out = wire.Write();
            index cursor = 0;
            for (size_t lane = 0; lane < inputs.size(); ++lane)
            {
                const auto &[donorCells, matches, publication, validatePublication, originalCellId, identity, hostOnly] = inputs[lane];
            DNDS_check_throw_info(publication && validatePublication, "donor route requires retained geometry and validation");
            validatePublication();
            if (donorCells)
            {
                donorCells->Validate();
                DNDS_check_throw_info(donorCells->Kind() == EntityKind::Cell && originalCellId, "local donor domain lacks cell identity validation");
            }
                auto &route = returns[lane];
                route.destinationRows = index(matches.size());
                route.send.resize(mpi.size);
                route.receive.resize(mpi.size);
                std::set<index> unique;
                for (size_t row = 0; row < matches.size(); ++row)
                {
                    const auto &match = matches[row];
                DNDS_check_throw_info(match.queryId >= 0 && unique.insert(match.queryId).second, "invalid or duplicated receiver query ID");
                DNDS_check_throw_info(match.donorRank >= 0 && match.donorRank < mpi.size && match.donorOwnedCell >= 0 && match.donorCellId >= 0,
                                      "incomplete selected donor ownership/identity");
                DNDS_check_throw_info(match.receiverPoint.allFinite() && match.donorPoint.allFinite(), "nonfinite donor/query coordinates");
                DNDS_check_throw_info(match.kind == DonorPointKind::SurfaceProjection || match.kind == DonorPointKind::VolumeContainment, "invalid donor match kind");
                DNDS_check_throw_info(match.kind != DonorPointKind::VolumeContainment || match.coordinateError, "volume route requires a coordinate error bound");
                    if (match.coordinateError)
                    {
                        DNDS_check_throw_info(std::isfinite(*match.coordinateError) && *match.coordinateError >= 0, "invalid donor coordinate error");
                    }
                    peers[match.donorRank].push_back(cursor);
                    route.receive[match.donorRank].push_back(index(row));
                    out.View()(cursor++, 0) = {index(lane), match.donorOwnedCell, match.donorCellId,
                                                 {match.donorPoint[0], match.donorPoint[1], match.donorPoint[2]}};
                }
            } });
        Setup::AgreeControl(context, description);
        if (inputs.empty())
            return {};
        const auto route = R::SparseBatchExchange::Build(context, wire.RowCount(), std::move(peers));
        const auto received = route.Exchange(wire);
        std::vector<R::Array<index>> cells;
        std::vector<R::Array<real>> points;
        context->LocalStage([&]
                            {
            for (const auto &input : inputs)
                input.validatePublication();
            // The receive layout is peer-major. Filtering that order by
            // lane recreates each independent route's original order.
            const auto payload = received.Read();
            const auto &offsets = route.ReceiveOffsets();
            std::vector<std::vector<index>> local(inputs.size());
            for (int peer = 0; peer < mpi.size; ++peer)
                for (index row = offsets[peer]; row < offsets[peer + 1]; ++row)
                {
                    const auto &request = payload.View()(row, 0);
                    const auto lane = size_t(request.slot);
                    const auto &input = inputs.at(lane);
                    DNDS_check_throw_info(input.donorCells && request.cell >= 0 && request.cell < input.donorCells->NumOwned(),
                                          "selected donor is not owned by its destination domain");
                    DNDS_check_throw_info(input.originalCellId(request.cell) == request.persistent,
                                          "selected donor cell identity changed or belongs to another domain");
                    returns[lane].send[peer].push_back(index(local[lane].size()));
                    local[lane].push_back(row);
                }
            for (size_t lane = 0; lane < inputs.size(); ++lane)
            {
                const auto n = index(local[lane].size());
                returns[lane].sourceRows = n;
                auto ids = cells.emplace_back(R::RowLayout::Dense(n, 1)).Write();
                auto xyz = points.emplace_back(R::RowLayout::Dense(n, 3)).Write();
                for (index row = 0; row < n; ++row)
                {
                    const auto &request = payload.View()(local[lane][row], 0);
                    ids.View()(row, 0) = request.cell;
                    for (int axis = 0; axis < 3; ++axis)
                        xyz.View()(row, axis) = request.point[axis];
                }
            } });
        auto plans = R::RowTransferPlan::KnownBatch(context, std::move(returns));
        std::vector<DistributedDonorPointRoute> result;
        context->LocalStage([&]
                            {
            for (size_t lane = 0; lane < inputs.size(); ++lane)
            {
                auto &input = inputs[lane];
                auto data = std::make_shared<const Data>(context, std::move(input.donorCells), std::move(input.matches),
                              std::move(input.publication), std::move(input.validatePublication), input.identity, input.hostOnly,
                              std::move(cells[lane]), std::move(points[lane]), std::move(plans[lane]));
                result.push_back(DistributedDonorPointRoute(std::move(data)));
            } });
        return result;
    }

    DistributedDonorPointRoute DistributedDonorPointRoute::FromSurface(DistributedInterfacePointMap map)
    {
        const auto context = map.Context();
        auto routes = FromSurfaces(context, {std::move(map)});
        return std::move(routes.front());
    }

    std::vector<DistributedDonorPointRoute> DistributedDonorPointRoute::FromSurfaces(
        const std::shared_ptr<R::CommunicationContext> &context, std::vector<DistributedInterfacePointMap> maps)
    {
        DNDS_check_throw_info(context, "surface donor routes require a coupling context");
        std::vector<Input> inputs;
        context->LocalStage([&]
                            {
            inputs.reserve(maps.size());
            for (auto &map:maps)
            {
            map.Validate();
            int order=MPI_UNEQUAL;
            MPI_Comm_compare(context->Communicator(),map.Context()->Communicator(),&order);
            DNDS_check_throw_info(order==MPI_IDENT || order==MPI_CONGRUENT,"surface donor map has a different peer order");
            auto retained = std::make_shared<const DistributedInterfacePointMap>(std::move(map));
            std::optional<EntitySpace> donors;
            std::vector<DonorPointMatch> matches;
            if (retained->HasLocalDonor()) donors = retained->Donor().Cells();
            matches.reserve(size_t(retained->Size()));
            for (index row = 0; row < retained->Size(); ++row)
            {
                const auto match = retained->Get(row);
                matches.push_back({match.geometry.queryId, match.donorRank, match.donorOwnedCell, match.donorCellOriginalId,
                    match.geometry.queryPoint, match.geometry.donorPoint, DonorPointKind::SurfaceProjection, std::nullopt});
            }
            inputs.push_back({std::move(donors), std::move(matches), retained->Publication(), [retained]
                       { retained->Validate(); }, [retained](index cell)
                       { return retained->Donor().OriginalCellId(cell); }, {}, false});
            } });
        return PrepareBatch(context, std::move(inputs));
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
