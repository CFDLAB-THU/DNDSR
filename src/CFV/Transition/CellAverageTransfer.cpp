#include "CellAverageTransfer.hpp"
#include "Geom/Quadratures/Quadrature.hpp"

namespace DNDS::CFV
{
    namespace
    {
        namespace O = Geom::TreeOverset;
        namespace E = Geom::Elem;
        namespace G = Geom::ElementsGeometry;
        namespace R = Runtime;

        struct WeightedSite
        {
            G::GeometryPoint point;
            real weight;
        };

        std::vector<WeightedSite> MaterialRule(const O::MaterialCell &cell, TransferQuadrature settings, real *measure = nullptr)
        {
            const E::Quadrature rule(E::Element{cell.type}, settings.order);
            const Geom::tSmallCoords coordinates = cell.Geometry().Coordinates();
            std::vector<WeightedSite> sites;
            real volume = 0;
            for (int q = 0; q < rule.GetNumPoints(); ++q)
            {
                const auto &shape = E::GetCachedShapeAtQuadrature(cell.type, settings.order, q);
                const real weight = E::CellJacobianDet(settings.dimension, coordinates, shape) * rule.GetWeight(q);
                DNDS_check_throw_info(std::isfinite(weight) && weight > 0, "transfer needs positive material quadrature");
                auto point = G::GeometryPoint::FromCoordinates(E::PPhysicsCoordD01Nj(coordinates, shape));
                DNDS_check_throw_info(cell.Geometry().PointCell(point).status == G::QueryStatus::Inside,
                                      "transfer site outside represented material cell");
                sites.push_back({std::move(point), weight});
                volume += weight;
            }
            DNDS_check_throw_info(std::isfinite(volume) && volume > 0, "invalid transfer volume");
            if (measure)
                *measure = volume;
            for (auto &site : sites)
                site.weight /= volume;
            return sites;
        }

        struct Contribution
        {
            size_t domain;
            index row, slot;
            real weight;
        };
        struct TransferDomain
        {
            R::RowTransferPlan route;
            std::optional<R::RowTransferPlan> numericRoute;
            std::vector<index> sourceRows;
            std::vector<uint8_t> source, active, unchanged;
            std::vector<Contribution> direct;
            std::vector<Geom::DonorPointMatch> matches;
            std::vector<Contribution> sampled;
            std::vector<std::pair<index, real>> materialVolumes;
            std::optional<Geom::DistributedDonorPointRoute> samples;

            explicit TransferDomain(const R::RowTransferPlan &map, index rows)
                : route(map), source(map.SourceRows()), active(rows), unchanged(rows) {}
        };

        template <class T>
        R::Array<T> Send(const R::RowTransferPlan &route, const R::Array<T> &input)
        {
            const R::PayloadPlan plan(route, input.Layout(), R::ElementSchema::Arithmetic<T>());
            R::Array<T> values(plan.DestinationLayout());
            auto binding = plan.Bind(input, values);
            binding.Begin().Wait();
            return values;
        }

        /// A batch has a common rank order, with independent row numberings.
        /// Concatenate matching peer lists in field order. There is one MPI
        /// payload binding and one admission even for mixed mode widths.
        /// Source/destination space scales with local rows and routed entries.
        template <class T>
        struct Lane
        {
            const R::RowTransferPlan &route;
            index width;
            R::Array<T> input;
        };

        template <class T>
        std::vector<R::Array<T>> Exchange(const std::shared_ptr<R::CommunicationContext> &context,
                                          const std::vector<Lane<T>> &lanes)
        {
            if (lanes.empty())
                return {};
            const auto peers = size_t(MPIInfo(context->Communicator()).size);
            std::vector<std::vector<index>> outgoing(peers), incoming(peers);
            std::vector<index> offsets;
            index sources = 0, destinations = 0;
            R::Array<T> input, output;
            context->LocalStage([&]
                                {
                std::vector<size_t> sourceWidths, destinationWidths;
                const auto width = lanes.front().width;
                const bool uniform = std::all_of(lanes.begin(), lanes.end(), [&](const auto &lane){ return lane.width == width; });
                for (const auto &lane : lanes)
                {
                    const auto &route = lane.route;
                    DNDS_check_throw_info(route.Valid() && !route.HasCollisions() && route.SendRows().size() == peers &&
                        route.ReceiveRows().size() == peers && lane.width > 0 && lane.input.RowCount() == route.SourceRows() &&
                        lane.input.Layout().Width() == lane.width && lane.input.GetDevice() == R::Device::Host(),
                        "invalid field in the cell transfer batch");
                    int comparison = MPI_UNEQUAL;
                    MPI_Comm_compare(context->Communicator(), route.Communicator(), &comparison);
                    DNDS_check_throw_info(comparison == MPI_IDENT || comparison == MPI_CONGRUENT, "cell transfer rank order differs");
                    DNDS_check_throw_info(route.SourceRows() <= std::numeric_limits<index>::max()-sources &&
                                          route.DestinationRows() <= std::numeric_limits<index>::max()-destinations, "cell transfer row count overflow");
                    for (size_t r=0; r<peers; ++r)
                    {
                        for (auto row : route.SendRows()[r])
                            outgoing[r].push_back(sources + row);
                        for (auto row : route.ReceiveRows()[r])
                            incoming[r].push_back(destinations + row);
                    }
                    offsets.push_back(destinations);
                    sources += route.SourceRows();
                    destinations += route.DestinationRows();
                    if (!uniform)
                    {
                        sourceWidths.insert(sourceWidths.end(), route.SourceRows(), lane.width);
                        destinationWidths.insert(destinationWidths.end(), route.DestinationRows(), lane.width);
                    }
                }
                input = R::Array<T>(uniform ? R::RowLayout::Dense(sources, width) : R::RowLayout::Ragged(sourceWidths));
                output = R::Array<T>(uniform ? R::RowLayout::Dense(destinations, width) : R::RowLayout::Ragged(destinationWidths));
                auto destination = input.Write();
                index cursor = 0;
                for (const auto &lane : lanes)
                {
                    const auto read = lane.input.Read();
                    for (index row = 0; row < lane.input.RowCount(); ++row, ++cursor)
                        for (index j = 0; j < lane.width; ++j)
                            destination.View()(cursor,j) = read.View()(row,j);
                } });
            auto route = R::RowTransferPlan::Known(context, sources, destinations, std::move(outgoing), std::move(incoming));
            const R::PayloadPlan plan(std::move(route), input.Layout(), output.Layout(), R::ElementSchema::Arithmetic<T>());
            auto binding = plan.Bind(input, output);
            binding.Begin().Wait();
            std::vector<R::Array<T>> result;
            context->LocalStage([&]
                                {
                for (size_t i=0; i<lanes.size(); ++i)
                {
                    const auto &lane=lanes[i];
                    const auto layout = R::RowLayout::Dense(lane.route.DestinationRows(), lane.width);
                    if (!lane.route.DestinationRows())
                        result.emplace_back(layout);
                    else
                        result.push_back(R::Array<T>::FromStorage(layout, output.Storage().Subspan(
                            size_t(output.Layout().Offset(offsets[i])) * sizeof(T), size_t(layout.Elements()) * sizeof(T))));
                } });
            return result;
        }

        template <class T>
        Lane<T> Masked(const TransferDomain &domain, const std::optional<R::Array<T>> &source, index width, T missing)
        {
            const auto &route = domain.numericRoute ? *domain.numericRoute : domain.route;
            R::Array<T> masked(R::RowLayout::Dense(route.SourceRows(), width));
            if (source)
            {
                const auto old = source->Read();
                auto write = masked.Write();
                for (index row = 0; row < masked.RowCount(); ++row)
                    for (index k = 0; k < width; ++k)
                        write.View()(row, k) = domain.source[row] ? old.View()(row, k) : missing;
            }
            return {route, width, std::move(masked)};
        }

        template <class T>
        R::Array<T> SampleMeans(const TransferDomain &domain, const Lane<T> &lane)
        {
            const auto &map = *domain.samples;
            R::Array<T> donors(R::RowLayout::Dense(map.DonorQueryCells().RowCount(), lane.width));
            const auto cells = map.DonorQueryCells().Read();
            const auto old = lane.input.Read();
            auto write = donors.Write();
            for (index i = 0; i < donors.RowCount(); ++i)
            {
                const auto leaf = cells.View()(i, 0);
                const auto row = domain.sourceRows.empty() ? leaf : domain.sourceRows.at(leaf);
                DNDS_check_throw_info(row >= 0 && row < lane.input.RowCount(), "transfer donor lacks a numeric row");
                DNDS_check_throw_info(domain.source.at(row), "inactive transfer donor");
                for (index k = 0; k < lane.width; ++k)
                    write.View()(i, k) = old.View()(row, k);
            }
            return donors;
        }
    }

    std::vector<G::GeometryPoint> TransferQuadrature::Sites(const O::MaterialCell &cell) const
    {
        std::vector<G::GeometryPoint> sites;
        for (auto &site : MaterialRule(cell, *this))
            sites.push_back(std::move(site.point));
        return sites;
    }

    template <int dim>
    struct CellAverageTransferPlan<dim>::Data
    {
        std::vector<TransferDomain> domains;
        MeanTransferCounters counters;
        bool sameSupports = false;
    };

    template <int dim>
    CellAverageTransferPlan<dim> CellAverageTransferPlan<dim>::Build(
        const Geom::Cartesian::CartesianTransition<dim> &change, const O::OversetTransition<dim> *overset,
        int order, const std::optional<Geom::EntitySpace> *background, bool compact,
        const Geom::Cartesian::CartesianCellNumbering *oldNumbering,
        const Geom::Cartesian::CartesianCellNumbering *newNumbering,
        const std::optional<Geom::EntitySpace> *nextBackground)
    {
        const auto &old = change.Source(), &next = change.Destination();
        const auto &mesh = next.Mesh();
        const auto &forward = change.Forward();
        const auto context = forward.Route().Context();
        const size_t bg = overset ? overset->Foreground().size() : 0;
        Geom::Setup::AgreeControl(context, std::array<uint64_t, 5>{bg, uint64_t(order), bool(background), bool(overset), compact});
        auto data = std::make_shared<Data>();
        auto &domains = data->domains;
        auto &counts = data->counters;
        std::vector<O::VolumeQuery> queries;
        std::vector<Contribution> pending;
        const auto query = [&](size_t target, index row, G::GeometryPoint point, real weight)
        {
            pending.push_back({target, row, -1, weight});
            queries.push_back({index(queries.size()), uint32_t(target), std::move(point)});
        };
        const auto sample = [&](size_t source, Geom::DonorPointMatch match, Contribution output)
        {
            auto &domain = domains.at(source);
            match.queryId = output.slot = index(domain.matches.size());
            domain.matches.push_back(match);
            domain.sampled.push_back(output);
            counts.samples++;
            counts.remoteSamples += match.donorRank != mesh.Topology().Rank();
            counts.coordinateError = std::max(counts.coordinateError, match.coordinateError.value_or(0));
        };
        context->LocalStage([&]
                            {
            DNDS_check_throw_info(order >= 1 && order <= E::INT_ORDER_MAX, "invalid mean transfer quadrature order");
            domains.reserve(bg + 1);
            for (size_t b = 0; b < bg; ++b)
            {
                const auto &move = overset->Foreground()[b];
                auto &out = domains.emplace_back(move.route, move.route.DestinationRows());
                const auto copyFlags = [](const std::optional<O::ActiveCellFaces> &faces, std::vector<uint8_t> &flags)
                {
                    if (faces)
                    {
                        const auto read = faces->AcquireRead();
                        const auto view = read.HostView();
                        DNDS_check_throw_info(index(flags.size()) == view.ownedCells, "material transfer row count changed");
                        for (index row = 0; row < view.ownedCells; ++row)
                            flags[row] = view.IsActive(row);
                    }
                    else
                        DNDS_check_throw_info(flags.empty(), "material rows on a nonmember");
                };
                copyFlags(overset->Source().Foreground()[b], out.source);
                copyFlags(overset->Candidate().Foreground()[b], out.active);
                counts.foregroundLosses += index(move.lost.size());
                out.unchanged = out.active;
                const auto &epoch = overset->Candidate().AssemblyEpoch();
                const auto &pose = epoch.Masks().Overlay().Poses()[b];
                for (index row : move.gained)
                {
                    out.unchanged.at(row) = 0;
                    ++counts.foregroundGains;
                    const auto &cell = epoch.Snapshots()[b]->cells.at(row);
                    real volume = 0;
                    for (auto &site : MaterialRule(cell, {dim, order}, &volume))
                        query(b, row, pose.Apply(site.point), site.weight);
                    out.materialVolumes.emplace_back(row, volume);
                }
                for (index row = 0; row < move.route.DestinationRows(); ++row)
                    if (out.unchanged[row])
                    {
                        out.direct.push_back({b, row, row, 1});
                        ++counts.copies;
                    }
            }
            auto &out = domains.emplace_back(forward.Route(), next.Cells().NumOwned());
            for (const auto &pair : change.Inverse().Pairs())
                out.source.at(pair.destination) = pair.destinationActive;
            const Geom::Cartesian::RootQueryGeometry<dim> root(mesh.Root(), mesh.Topology().Topology().Height());
            const E::Quadrature rule(E::Element{dim == 2 ? E::Quad4 : E::Hex8}, order);
            for (index row = 0; row < next.Cells().NumOwned(); ++row)
            {
                const auto begin = forward.Offsets()[row], end = forward.Offsets()[row + 1];
                DNDS_check_throw_info(end > begin, "Cartesian destination without an overlap");
                counts.overlapSlots += end - begin;
                if (!forward.Pairs()[begin].destinationActive)
                {
                    for (index slot = begin; slot < end; ++slot)
                        counts.backgroundLossPieces += forward.Pairs()[slot].sourceActive;
                    continue;
                }
                out.active[row] = 1;
                const auto key = mesh.Topology().OwnedNode(row);
                bool gained = false, inherited = false;
                for (index slot = begin; slot < end; ++slot)
                {
                    const auto &pair = forward.Pairs()[slot];
                    const real fraction = std::ldexp(1., dim * std::min(0, pair.levelChange));
                    if (pair.sourceActive && pair.levelChange <= 0)
                    {
                        inherited = true;
                        out.direct.push_back({bg, row, slot, fraction});
                        if (pair.SameKey())
                        {
                            out.unchanged[row] = 1;
                            ++counts.copies;
                        }
                        else
                            ++counts.restrictions;
                        continue;
                    }
                    if (pair.Gained())
                    {
                        DNDS_check_throw_info(overset, "new fluid volume requires an old active donor");
                        ++counts.backgroundGainPieces;
                        gained = true;
                    }
                    else
                        ++counts.prolongations;
                    const auto piece = pair.levelChange > 0 ? key : pair.source.key;
                    for (int q = 0; q < rule.GetNumPoints(); ++q)
                    {
                        const auto point = root.InteriorPoint(piece, std::get<0>(rule.GetQuadraturePointInfo(q)));
                        const real weight = std::ldexp(rule.GetWeight(q), -dim) * fraction;
                        if (pair.Gained())
                            query(bg, row, point, weight);
                        else
                        {
                            Geom::DonorPointMatch match;
                            match.donorRank = pair.source.owner;
                            match.donorOwnedCell = pair.source.local;
                            match.donorCellId = index(old.Mesh().Topology().Codec().Interval(pair.source.key).begin);
                            const auto p = point.Approximate();
                            match.receiverPoint = match.donorPoint = p.value;
                            match.coordinateError = p.errorUpper;
                            sample(bg, match, {bg, row, -1, weight});
                        }
                    }
                }
                counts.backgroundGains += gained;
                counts.mixedParents += gained && inherited;
            } });
        if (overset)
        {
            const auto support = overset->PrepareSupport(std::move(queries), uint64_t(order), false);
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(support.Locations().size() == pending.size(), "missing transfer query replies");
                for (size_t i = 0; i < pending.size(); ++i)
                {
                    const auto &location = support.Locations()[i];
                    DNDS_check_throw_info(!location.solid && location.match.queryId == index(i),
                                          "required transfer point lies in solid or has a mismatched identity");
                    sample(location.donorDomain, location.match, pending[i]);
                } });
        }
        int sameNumberedSupport = 1;
        if (compact)
        {
            auto &domain = domains[bg];
            R::Array<index> sourceMap;
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(bool(oldNumbering) == bool(newNumbering), "incomplete Cartesian transfer numberings");
                DNDS_check_throw_info(oldNumbering || (domain.route.SourceRows() == 0 && next.Cells().NumOwned() == 0),
                                      "missing Cartesian transfer numbering on a member");
                // Fitted domain numbering lives on the BG communicator. The
                // coupling tree has the same owned keys but a distinct halo.
                if (overset)
                    DNDS_check_throw_info(background && nextBackground && bool(*background) == bool(oldNumbering) &&
                                              bool(*nextBackground) == bool(newNumbering),
                                          "Cartesian transfer domain membership changed");
                if (oldNumbering)
                    DNDS_check_throw_info(oldNumbering->Leaves().SameOrder(overset ? **background : old.Cells()) &&
                                              newNumbering->Leaves().SameOrder(overset ? **nextBackground : next.Cells()) &&
                                              oldNumbering->Leaves().NumOwned() == domain.route.SourceRows() &&
                                              newNumbering->Leaves().NumOwned() == next.Cells().NumOwned(),
                                          "Cartesian transfer numbering does not match domain leaves");
                domain.sourceRows.resize(domain.route.SourceRows());
                std::vector<uint8_t> activeSource(oldNumbering ? oldNumbering->Cells().NumOwned() : 0);
                sourceMap = R::Array<index>(R::RowLayout::Dense(domain.route.SourceRows(), 1));
                auto write = sourceMap.Write();
                for (index leaf = 0; leaf < domain.route.SourceRows(); ++leaf)
                {
                    const auto row = oldNumbering->LeafToCell(leaf);
                    domain.sourceRows[leaf] = row;
                    DNDS_check_throw_info(!domain.source[leaf] || (row >= 0 && row < oldNumbering->Cells().NumOwned()),
                                          "active source leaf lacks a numeric row");
                    if (domain.source[leaf])
                        activeSource[row] = 1;
                    write.View()(leaf, 0) = row;
                }
                domain.source = std::move(activeSource); });
            const auto mapped = Send(domain.route, sourceMap);
            std::vector<R::RowRequest> requests;
            context->LocalStage([&]
                                {
                const auto read = mapped.Read();
                for (index slot = 0; slot < index(forward.Pairs().size()); ++slot)
                {
                    const auto &pair = forward.Pairs()[slot];
                    const bool sourcePresent = read.View()(slot, 0) >= 0;
                    const bool destinationPresent = newNumbering && newNumbering->LeafToCell(pair.destination) >= 0;
                    sameNumberedSupport &= sourcePresent == destinationPresent;
                    // A warm copy covers only transition-active rows.
                    sameNumberedSupport &= !destinationPresent || pair.destinationActive;
                }
                for (auto &item : domain.direct)
                {
                    const auto slot = item.slot;
                    const auto row = read.View()(slot, 0);
                    DNDS_check_throw_info(row >= 0, "active overlap lacks a numeric source row");
                    item.slot = index(requests.size());
                    requests.push_back({forward.Pairs()[slot].source.owner, row, item.slot});
                }
                const auto translate = [&](index leaf)
                {
                    DNDS_check_throw_info(newNumbering, "missing destination numbering");
                    const auto row = newNumbering->LeafToCell(leaf);
                    DNDS_check_throw_info(row >= 0 && row < newNumbering->Cells().NumOwned(),
                                          "active destination leaf lacks a numeric row");
                    return row;
                };
                std::vector<uint8_t> active(newNumbering ? newNumbering->Cells().NumOwned() : 0), unchanged(active.size());
                for (index leaf = 0; leaf < index(domain.active.size()); ++leaf)
                    if (domain.active[leaf])
                    {
                        const auto row = translate(leaf);
                        active[row] = 1;
                        unchanged[row] = domain.unchanged[leaf];
                    }
                domain.active = std::move(active);
                domain.unchanged = std::move(unchanged);
                for (auto &donor : domains)
                    for (const auto items : {std::ref(donor.direct), std::ref(donor.sampled)})
                        for (auto &item : items.get())
                            if (item.domain == bg)
                                item.row = translate(item.row); });
            domain.numericRoute.emplace(context, oldNumbering ? oldNumbering->Cells().NumOwned() : 0,
                                        index(requests.size()), requests);
        }
        context->LocalStage([&]
                            {
            std::vector<std::vector<real>> weights;
            for (const auto &domain : domains)
                weights.emplace_back(domain.active.size(), 0);
            for (const auto &domain : domains)
                for (const auto list : {std::cref(domain.direct), std::cref(domain.sampled)})
                    for (const auto &item : list.get())
                    {
                        DNDS_check_throw_info(item.weight > 0, "transfer requires a positive integration rule");
                        weights.at(item.domain).at(item.row) += item.weight;
                    }
            for (size_t d = 0; d < domains.size(); ++d)
                for (size_t row = 0; row < weights[d].size(); ++row)
                    counts.closureError = std::max(counts.closureError, std::abs(weights[d][row] - domains[d].active[row]));
            DNDS_check_throw_info(counts.closureError < 1e-11, "transfer contributions do not cover exactly the active rows"); });
        // Keep both publications alive even when their numeric epoch IDs
        // could repeat after a rejected trial. No queries touch a live manager.
        std::vector<Geom::DistributedDonorPointRoute::Input> inputs;
        context->LocalStage([&]
                            {
        for (size_t d = 0; d <= bg; ++d)
        {
            auto &domain = domains[d];
            std::optional<Geom::EntitySpace> cells;
            std::function<index(index)> id;
            std::function<void()> validate;
            std::shared_ptr<const void> pin;
            uint64_t epochId = 0, timeId = 0;
                if (d == bg)
                {
                    cells = background ? *background : std::optional<Geom::EntitySpace>{old.Cells()};
                    id = [old](index i) { return old.OwnedRouteCellId(i); };
                }
                if (overset)
                {
                    const auto from = overset->Source(), to = overset->Candidate();
                    const auto &epoch = from.AssemblyEpoch();
                    epochId = epoch.Id();
                    timeId = epoch.Motion().EndTimeId();
                    if (d != bg && epoch.Snapshots()[d])
                    {
                        cells = epoch.Snapshots()[d]->cellSpace;
                        id = [epoch, d](index i) { return epoch.Snapshots()[d]->cells.at(i).persistentId; };
                    }
                    pin = from.Publication();
                    validate = [from, to] { from.Validate(); to.Validate(); };
                }
                else
                {
                    pin = old.Publication();
                    validate = [old, next] { old.Cells().Validate(); next.Cells().Validate(); };
                }
                DNDS_check_throw_info((cells ? cells->NumOwned() : 0) == domain.route.SourceRows(),
                                      "projected transfer source has the wrong local extent");
            inputs.push_back({std::move(cells), std::move(domain.matches), std::move(pin), std::move(validate),
                std::move(id), {d, epochId, timeId, uint64_t(order)}});
        } });
        auto routes = Geom::DistributedDonorPointRoute::PrepareBatch(context, std::move(inputs));
        for (size_t d = 0; d < domains.size(); ++d)
            domains[d].samples.emplace(std::move(routes[d]));
        int unchanged = sameNumberedSupport;
        for (const auto &pair : forward.Pairs())
            unchanged &= pair.SameKey() && pair.sourceActive == pair.destinationActive;
        if (overset)
            for (const auto &body : overset->Foreground())
                unchanged &= body.gained.empty() && body.lost.empty();
        MPI_Allreduce(MPI_IN_PLACE, &unchanged, 1, MPI_INT, MPI_MIN, context->Communicator());
        data->sameSupports = unchanged;
        return CellAverageTransferPlan(std::move(data));
    }

    template <int dim>
    std::vector<Runtime::Array<real>> CellAverageTransferPlan<dim>::Apply(
        const std::vector<std::optional<Array>> &source, index width, const Evaluator &evaluate, const Transform &transform) const
    {
        return TryApply(source, width, evaluate, transform, {}).value();
    }

    template <int dim>
    std::optional<std::vector<Runtime::Array<real>>> CellAverageTransferPlan<dim>::TryApply(
        const std::vector<std::optional<Array>> &source, index width, const Evaluator &evaluate,
        const Transform &transform, const Admit &admit, SampleOrder order) const
    {
        const auto &domains = _data->domains;
        const auto context = domains.back().route.Context();
        Geom::Setup::AgreeControl(context, std::array<uint64_t, 5>{uint64_t(width), bool(evaluate), bool(transform), bool(admit), uint64_t(order)});
        int valid = 1;
        std::vector<Array> result;
        context->LocalStage([&]
                            {
            DNDS_check_throw_info(source.size() == domains.size() && width > 0, "invalid transfer field schema");
            for (size_t d = 0; d < domains.size(); ++d)
            {
                const auto &domain = domains[d];
                domain.samples->Validate();
                DNDS_check_throw_info((source[d] ? source[d]->RowCount() : 0) == (domain.numericRoute ? domain.numericRoute->SourceRows() : domain.route.SourceRows()) &&
                                      (!source[d] || (source[d]->GetDevice() == R::Device::Host() && source[d]->Layout().Width() == width)),
                                      "invalid transfer field ownership, device or width");
                auto &out = result.emplace_back(R::RowLayout::Dense(index(domain.active.size()), width));
                auto write = out.Write();
                for (index row = 0; row < out.RowCount(); ++row)
                    for (index k = 0; k < width; ++k)
                        write.View()(row, k) = 0;
            } });
        const auto reduce = [&](size_t donor, const Array &values, const std::vector<Contribution> &list)
        {
            DNDS_check_throw_info(values.Layout().Width() == width && values.GetDevice() == R::Device::Host(),
                                  "invalid transfer result layout");
            const auto read = values.Read();
            std::vector<Array::WriteLease> outputs;
            for (auto &out : result)
                outputs.push_back(out.Write());
            std::vector<real> components(width);
            for (const auto &item : list)
            {
                DNDS_check_throw_info(item.slot >= 0 && item.slot < values.RowCount(), "invalid transfer sample index");
                auto dest = outputs[item.domain].View();
                const bool convert = transform && donor != item.domain;
                if (convert || admit)
                {
                    for (index k = 0; k < width; ++k)
                        components[k] = read.View()(item.slot, k);
                    if (convert)
                        transform(donor, item.domain, components.data());
                    if (admit && !admit(item.domain, components.data()))
                    {
                        valid = 0;
                        continue;
                    }
                }
                for (index k = 0; k < width; ++k)
                {
                    const auto value = convert ? components[k] : read.View()(item.slot, k);
                    DNDS_check_throw_info(std::isfinite(value), "nonfinite transfer contribution");
                    if (item.weight == 1)
                        dest(item.row, k) = value;
                    else
                        dest(item.row, k) += item.weight * value;
                }
            }
        };
        const bool returnSamples = !evaluate || order == SampleOrder::Donor;
        std::vector<Lane<real>> lanes;
        std::vector<Array> analytic;
        context->LocalStage([&]
                            {
            for (size_t d=0; d<domains.size(); ++d)
            {
                const auto &domain = domains[d];
                const auto &map = *domain.samples;
                lanes.push_back(Masked(domain, source[d], width, real(0)));
                auto samples = evaluate ? evaluate(d, map) : SampleMeans(domain, lanes.back());
                if (returnSamples)
                    lanes.push_back({map.ReturnRoute(),width,std::move(samples)});
                else
                    analytic.push_back(std::move(samples));
            } });
        const auto received = Exchange(context, lanes);
        context->LocalStage([&]
                            {
            for (size_t d=0; d<domains.size(); ++d)
            {
                const auto &domain=domains[d];
                const auto &values = returnSamples ? received[2*d+1] : analytic[d];
                DNDS_check_throw_info(values.RowCount() == domain.samples->Size(), "incomplete transfer sampling");
                // Preserve direct-then-quadrature accumulation in donor order.
                reduce(d, received[returnSamples ? 2*d : d], domain.direct);
                reduce(d, values, domain.sampled);
            } });
        if (admit)
        {
            MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, context->Communicator());
            if (!valid)
                return std::nullopt;
        }
        return result;
    }

    template <int dim>
    const std::vector<std::pair<index, real>> &CellAverageTransferPlan<dim>::MaterialVolumes(size_t d) const
    {
        return _data->domains.at(d).materialVolumes;
    }

    template <int dim>
    std::vector<Runtime::Array<index>> CellAverageTransferPlan<dim>::TransferLabels(
        const std::vector<std::optional<R::Array<index>>> &source, index width) const
    {
        const auto &domains = _data->domains;
        const auto context = domains.back().route.Context();
        Geom::Setup::AgreeControl(context, std::array<uint64_t, 1>{uint64_t(width)});
        std::vector<R::Array<index>> result;
        std::vector<std::vector<uint8_t>> written;
        context->LocalStage([&]
                            {
            DNDS_check_throw_info(width>0 && source.size()==domains.size(),"invalid transfer labels");
            for (size_t d=0;d<domains.size();++d)
            {
                const auto &domain=domains[d];
                domain.samples->Validate();
                DNDS_check_throw_info((source[d]?source[d]->RowCount():0)==(domain.numericRoute ? domain.numericRoute->SourceRows() : domain.route.SourceRows()) &&
                                      (!source[d] || (source[d]->Layout().Width()==width && source[d]->GetDevice()==R::Device::Host())),
                                      "invalid transfer label source");
                auto &dst=result.emplace_back(R::RowLayout::Dense(domain.active.size(),width));
                written.emplace_back(domain.active.size());
                auto write=dst.Write();
                for (index row=0;row<dst.RowCount();++row)
                    for (index k=0;k<width;++k) write.View()(row,k)=-1;
            } });
        const auto assign = [&](const auto &values, const auto &items)
        {
            const auto read = values.Read();
            std::vector<R::Array<index>::WriteLease> outputs;
            for (auto &out : result)
                outputs.push_back(out.Write());
            for (const auto &item : items)
            {
                auto dest = outputs[item.domain].View();
                auto &present = written[item.domain][item.row];
                for (index k = 0; k < width; ++k)
                {
                    const auto value = read.View()(item.slot, k);
                    DNDS_check_throw_info(!present || value == dest(item.row, k), "inconsistent labels on overlapping supports");
                    dest(item.row, k) = value;
                }
                present = 1;
            }
        };
        std::vector<Lane<index>> lanes;
        context->LocalStage([&]
                            {
            for (size_t d=0;d<domains.size(); ++d)
            {
                const auto &domain=domains[d];
                lanes.push_back(Masked(domain, source[d], width, index(-1)));
                lanes.push_back({domain.samples->ReturnRoute(),width,SampleMeans(domain,lanes.back())});
            } });
        auto received = Exchange(context, lanes);
        context->LocalStage([&]
                            {
            for (size_t d=0; d<domains.size(); ++d)
            {
                assign(received[2*d],domains[d].direct);
                assign(received[2*d+1],domains[d].sampled);
            }
            for (size_t d=0;d<domains.size();++d)
                DNDS_check_throw_info(written[d]==domains[d].active,"incomplete transfer label coverage"); });
        return result;
    }

    template <int dim>
    bool CellAverageTransferPlan<dim>::SameSupports() const { return _data->sameSupports; }

    template <int dim>
    Runtime::Array<real> CellAverageTransferPlan<dim>::CopyCompatible(
        size_t d, const std::optional<Array> &source, index width) const
    {
        return CopyCompatibleBatch({{d, source, width}}).front();
    }

    template <int dim>
    std::vector<Runtime::Array<real>> CellAverageTransferPlan<dim>::CopyCompatibleBatch(
        const std::vector<WarmField> &fields) const
    {
        const auto context = _data->domains.back().route.Context();
        std::string descriptor;
        std::vector<Lane<real>> lanes;
        context->LocalStage([&]
                            {
            for (const auto &[d, source, width] : fields)
            {
                descriptor += std::to_string(d)+"/"+std::to_string(width)+";";
                const auto &domain = _data->domains.at(d);
                domain.samples->Validate();
                DNDS_check_throw_info(SameSupports() && width > 0 && (source ? source->RowCount() : 0) ==
                    (domain.numericRoute ? domain.numericRoute->SourceRows() : domain.route.SourceRows()) &&
                    (!source || (source->Layout().Width() == width && source->GetDevice() == R::Device::Host())),
                    "non-bijective or incompatible warm field transfer");
                lanes.push_back(Masked(domain, source, width, real(0)));
            } });
        Geom::Setup::AgreeControl(context, descriptor);
        auto received = Exchange(context, lanes);
        context->LocalStage([&]
                            {
            for (size_t i=0; i<fields.size(); ++i)
            {
                const auto &domain = _data->domains[fields[i].domain];
                if (!domain.numericRoute)
                    continue;
                const auto width = fields[i].width;
                Array result(R::RowLayout::Dense(domain.active.size(), width));
                const auto read = received[i].Read();
                auto write = result.Write();
                for (const auto &item : domain.direct)
                    for (index k=0; k<width; ++k)
                        write.View()(item.row,k) = read.View()(item.slot,k);
                received[i] = std::move(result);
            } });
        return received;
    }

    template <int dim>
    const MeanTransferCounters &CellAverageTransferPlan<dim>::Counters() const { return _data->counters; }

    template <int dim>
    const std::vector<uint8_t> &CellAverageTransferPlan<dim>::Active(size_t d) const { return _data->domains.at(d).active; }

    template <int dim>
    const std::vector<uint8_t> &CellAverageTransferPlan<dim>::Unchanged(size_t d) const { return _data->domains.at(d).unchanged; }

    template class CellAverageTransferPlan<2>;
    template class CellAverageTransferPlan<3>;
}
