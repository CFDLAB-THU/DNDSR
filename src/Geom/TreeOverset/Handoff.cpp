#include "Handoff.hpp"
#include "DNDS/Core/OptionalRef.hpp"
#include "PiecewiseQ1.hpp"
#include "DNDS/Runtime/Communication/SparseBatchExchange.hpp"
#include "Geom/Setup/RecordBatch.hpp"
#include "Geom/Setup/UniqueRowLookup.hpp"
#include <map>
#include <numeric>

namespace DNDS::Geom::TreeOverset
{
    void HandoffSettings::Validate() const
    {
        DNDS_check_throw_info(!Enabled() || mode == CompetitionMode::Observe || mode == CompetitionMode::Suppress,
                              "unknown overset competition mode");
        DNDS_check_throw_info(Enabled() || (!nextGapError && !additionalSites), "handoff options require an enabled mode");
        DNDS_check_throw_info(!nextGapError || (std::isfinite(*nextGapError) && *nextGapError >= 0),
                              "expected a finite nonnegative next selection error");
    }

    namespace
    {
        // Use the outward world AABB also for rotated roots. A looser
        // diagonal only retains extra BG. No exact-distance corner oracle.
        real DiameterUpper(const ElementsGeometry::QueryBox &box)
        {
            using namespace Q1Arithmetic;
            real squared = 0;
            for (int axis = 0; axis < 3; ++axis)
            {
                if (box.upper[axis] == box.lower[axis])
                    continue;
                const real length = Up(box.upper[axis] - box.lower[axis]);
                squared = AddUpper(squared, MultiplyUpper(length, length));
            }
            return Up(std::sqrt(squared));
        }

        template <int dim>
        std::optional<ElementsGeometry::ScalarInterval> Enclose(const BodyDistanceStack<dim> &field, real radius)
        {
            using namespace Q1Arithmetic;
            Interval result{0, std::numeric_limits<real>::infinity()};
            for (const auto &corner : field.samples)
                if (corner.tag == DistanceTag::Finite)
                {
                    if (!Finite(corner.value))
                        return {};
                    result.lower = std::max(result.lower, Down(corner.value.lower - radius));
                    result.upper = std::min(result.upper, Up(corner.value.upper + radius));
                }
            // Missing, inconsistent or overflowing bounds cannot prove a win.
            if (!Finite(result))
                return {};
            return result;
        }

        Runtime::Array<uint8_t> PullMask(const Runtime::RowTransferPlan &route, const Runtime::Array<uint8_t> &source)
        {
            return Setup::Transfer(route, source);
        }

        using Flags = Runtime::Array<uint8_t>;
        using Context = std::shared_ptr<Runtime::CommunicationContext>;
        using Plan = Runtime::RowTransferPlan;
        using Material = std::vector<MaterialCell>;
        using BodyRows = std::vector<std::vector<index>>;

        // A manager guarantees snapshot order within each body. Offsets of
        // the bodies may change as the number of represented solids changes.
        BodyRows Rows(const Material &owned, size_t bodies)
        {
            BodyRows rows(bodies);
            for (size_t i = 0; i < owned.size(); ++i)
                if (owned[i].role == MaterialRole::Foreground)
                    rows.at(owned[i].body).push_back(index(i));
            return rows;
        }

        // One directory for all bodies, including empty owners. Only the
        // exact pair is compared. Hashes select service ranks, never IDs.
        // With no target this performs just the initial uniqueness check.
        Flags Directory(const Context &context, const Material &from,
                        OptionalRef<const Flags> active = {}, OptionalRef<const Material> to = {})
        {
            const MPIInfo mpi(context->Communicator());
            Runtime::Array<index> records;
            std::vector<std::vector<index>> peers;
            context->LocalStage([&]
                                {
                peers.resize(mpi.size);
                const size_t targets = to ? to->size() : 0;
                records = Runtime::Array<index>(Runtime::RowLayout::Dense(CheckedSize::Add(targets, from.size()), 3));
                auto write = records.Write();
                const auto append = [&](const MaterialCell &cell, size_t row, index flag)
                {
                    if (cell.role != MaterialRole::Foreground) return;
                    DNDS_check_throw_info(cell.persistentId >= 0, "negative foreground persistent ID");
                    uint64_t hash = uint64_t(cell.persistentId) + 0x9e3779b97f4a7c15ULL * (uint64_t(cell.body) + 1);
                    hash = (hash ^ (hash >> 30)) * 0xbf58476d1ce4e5b9ULL;
                    hash = (hash ^ (hash >> 27)) * 0x94d049bb133111ebULL;
                    peers[(hash ^ (hash >> 31)) % uint64_t(mpi.size)].push_back(index(row));
                    write.View()(row, 0) = cell.body;
                    write.View()(row, 1) = cell.persistentId;
                    write.View()(row, 2) = flag;
                };
                std::optional<Flags::ReadLease> flags;
                if (active) flags.emplace(active->Read());
                for (size_t i = 0; i < from.size(); ++i)
                    append(from[i], targets + i, flags ? flags->View()(i, 0) : 0);
                for (size_t i = 0; i < targets; ++i)
                    append((*to)[i], i, -1); });
            const auto route = Runtime::SparseBatchExchange::Build(context, records.RowCount(), std::move(peers));
            const auto incoming = route.Exchange(records);
            Flags replies;
            context->LocalStage([&]
                                {
                const auto read = incoming.Read();
                const auto key = [&](size_t i)
                { return std::make_pair(read.View()(i, 0), read.View()(i, 1)); };
                std::map<std::pair<index, index>, uint8_t> directory;
                for (size_t i = 0; i < incoming.RowCount(); ++i)
                    if (const auto flag = read.View()(i, 2); flag >= 0)
                        DNDS_check_throw_info(directory.emplace(key(i), uint8_t(flag)).second,
                                              "duplicate foreground persistent ID");
                if (!to) return;
                replies = Flags(Runtime::RowLayout::Dense(incoming.RowCount(), 1));
                auto write = replies.Write();
                for (size_t i = 0; i < incoming.RowCount(); ++i)
                {
                    write.View()(i, 0) = 0;
                    if (read.View()(i, 2) >= 0) continue;
                    const auto match = directory.find(key(i));
                    DNDS_check_throw_info(match != directory.end(), "unknown or repeated foreground target");
                    write.View()(i, 0) = match->second;
                    directory.erase(match);
                }
                DNDS_check_throw_info(directory.empty(), "incomplete foreground target coverage"); });
            if (!to)
                return {};
            // Targets occupy the prefix in overlay order. The source suffix
            // is ignored. The reverse relation has no slots for solid rows.
            return Setup::Transfer(route.Route().Reverse(), replies);
        }

        // Join activity for all bodies in one byte payload. The first part
        // maps old activity into the candidate overlay. Numerical transitions
        // also return new activity in old order, for losses.
        Runtime::TransferOperation SubmitActivity(
            const Context &context, const std::vector<Plan> &routes,
            const BodyRows &source, const Flags::ReadLease &before, const BodyRows &target,
            size_t destinationRows, Flags &mapped, OptionalRef<const Flags::ReadLease> after = {})
        {
            const MPIInfo mpi(context->Communicator());
            const size_t sourceRows = before.View().RowCount();
            Flags values;
            std::vector<std::vector<index>> send, receive;
            index destinations = 0;
            context->LocalStage([&]
                                {
                DNDS_check_throw_info(routes.size() == source.size() && routes.size() == target.size(),
                                      "wrong number of native foreground routes");
                send.resize(mpi.size);
                receive.resize(mpi.size);
                destinations = index(CheckedSize::Add(destinationRows, after ? sourceRows : 0));
                values = Flags(Runtime::RowLayout::Dense(CheckedSize::Add(sourceRows, after ? destinationRows : 0), 1));
                auto write = values.Write();
                for (size_t row = 0; row < sourceRows; ++row)
                    write.View()(row, 0) = before.View()(row, 0);
                if (after)
                    for (size_t row = 0; row < destinationRows; ++row)
                        write.View()(sourceRows + row, 0) = after->View()(row, 0);
                for (size_t b = 0; b < routes.size(); ++b)
                {
                    const auto &route = routes[b];
                    DNDS_check_throw_info(route.Valid() && route.Context()->SharesResource(*context) &&
                                          route.SourceRows() == index(source[b].size()) &&
                                          route.DestinationRows() == index(target[b].size()) &&
                                          !route.HasCollisions() && !route.Reverse().HasCollisions(),
                                          "invalid native foreground migration");
                    size_t sent = 0, received = 0;
                    for (int peer = 0; peer < mpi.size; ++peer)
                    {
                        // Both peer lists follow body, then direction. Put
                        // forward rows before reverse rows even if a peer
                        // sends and receives different numbers of cells.
                        for (auto row : route.SendRows()[peer])
                        {
                            send[peer].push_back(source[b][row]);
                            ++sent;
                        }
                        for (auto row : route.ReceiveRows()[peer])
                        {
                            receive[peer].push_back(target[b][row]);
                            if (after) send[peer].push_back(index(sourceRows) + target[b][row]);
                            ++received;
                        }
                        if (after)
                            for (auto row : route.SendRows()[peer])
                                receive[peer].push_back(index(destinationRows) + source[b][row]);
                    }
                    DNDS_check_throw_info(sent == source[b].size() && received == target[b].size(),
                                          "incomplete native foreground permutation");
                } });
            const auto route = Plan::Known(context, values.RowCount(), destinations, std::move(send), std::move(receive));
            context->LocalStage([&]
                                { mapped = Flags(Runtime::RowLayout::Dense(destinations, 1)); });
            const Runtime::PayloadPlan payload(route, values.Layout(), mapped.Layout(), Runtime::ElementSchema::For<uint8_t>());
            Runtime::TransferOptions options;
            options.mode = Runtime::TransferMode::Transient;
            options.channel = "overset-foreground-activity";
            // Begin retains both buffers and the agreed tag until retirement.
            return payload.Bind(values, mapped, Runtime::TransferTransport::Direct, options).Begin();
        }

        Flags PreviousActivity(const Context &context, const Material &from, const Flags &active,
                               const Material &to, size_t bodies, const std::vector<Plan> &migration)
        {
            const bool same = std::equal(from.begin(), from.end(), to.begin(), to.end(),
                                         [](const MaterialCell &a, const MaterialCell &b)
                                         { return a.role == b.role && a.body == b.body && a.persistentId == b.persistentId; });
            const int routed = !migration.empty();
            std::array<int, 3> control{int(same), routed, -routed};
            MPI::AllreduceInPlace<MPI::Reduction::Min>(control, context->Communicator());
            DNDS_check_throw_info(control[1] == -control[2], "foreground migration participation differs");
            if (control[0])
                return active;
            if (migration.empty())
                return Directory(context, from, std::cref(active), std::cref(to));
            BodyRows source, target;
            std::optional<Flags::ReadLease> before;
            context->LocalStage([&]
                                {
                before.emplace(active.Read());
                source = Rows(from, bodies);
                target = Rows(to, bodies); });
            Flags mapped;
            SubmitActivity(context, migration, source, *before, target, to.size(), mapped).Wait();
            return mapped;
        }
    }

    void HandoffDetail::ValidateIdentities(const Context &context, const Material &owned)
    {
        Directory(context, owned);
    }

    HandoffDetail::ForegroundRound HandoffDetail::ForegroundRound::Submit(
        const Context &context, size_t bodies, const Material &from, Flags::ReadLease before,
        const Material &to, Flags::ReadLease after, const std::vector<Plan> &migration)
    {
        ForegroundRound round(context, std::move(before), std::move(after));
        if (!bodies)
            return round;
        const MPIInfo mpi(context->Communicator());
        std::vector<Plan::KnownRows> unchanged;
        context->LocalStage([&]
                            {
            DNDS_check_throw_info(round._before.View().RowCount() == from.size() && round._after.View().RowCount() == to.size(),
                                  "foreground mask extent mismatch");
            auto &source = round._source;
            auto &target = round._target;
            source = Rows(from, bodies);
            target = Rows(to, bodies);
            if (!migration.empty())
            {
                round._routes = migration;
                round._mapped.emplace();
                return;
            }
            unchanged.resize(bodies);
            for (size_t b = 0; b < bodies; ++b)
            {
                DNDS_check_throw_info(source[b].size() == target[b].size(), "retained foreground extent changed");
                for (size_t i = 0; i < source[b].size(); ++i)
                    DNDS_check_throw_info(from[source[b][i]].persistentId == to[target[b][i]].persistentId,
                                          "retained foreground order changed");
                auto &slot = unchanged[b];
                slot.sourceRows = slot.destinationRows = index(source[b].size());
                slot.send.resize(mpi.size);
                slot.receive.resize(mpi.size);
                auto &rows = slot.send[mpi.rank];
                rows.resize(source[b].size());
                std::iota(rows.begin(), rows.end(), index(0));
                slot.receive[mpi.rank] = rows;
            } });
        if (migration.empty())
            round._routes = Plan::KnownBatch(context, std::move(unchanged));
        else
            round._pending = SubmitActivity(context, round._routes, round._source, round._before, round._target,
                                            to.size(), *round._mapped, std::cref(round._after));
        return round;
    }

    HandoffDetail::ForegroundRound::~ForegroundRound()
    {
        // Only fully matched posts survive a checked rejection during
        // Cartesian preparation. Fatal solver failures must abort first.
        if (std::uncaught_exceptions())
            MPI::AbortIfSolverFailure("Cartesian transition failed during foreground handoff");
        _pending.Wait();
    }

    std::vector<ForegroundTransition> HandoffDetail::ForegroundRound::Wait()
    {
        _pending.Wait();
        std::vector<ForegroundTransition> result;
        if (_routes.empty())
            return result;
        _context->LocalStage([&]
                             {
            std::optional<Flags::ReadLease> remote;
            if (_mapped) remote.emplace(_mapped->Read());
            const auto before = _before.View(), after = _after.View();
            result.reserve(_routes.size());
            for (size_t b = 0; b < _routes.size(); ++b)
            {
                auto &change = result.emplace_back(ForegroundTransition{_routes[b], {}, {}});
                for (size_t i = 0; i < _target[b].size(); ++i)
                {
                    const auto previous = remote ? remote->View()(_target[b][i], 0) : before(_source[b][i], 0);
                    if (!previous && after(_target[b][i], 0)) change.gained.push_back(index(i));
                }
                for (size_t i = 0; i < _source[b].size(); ++i)
                {
                    const auto current = remote ? remote->View()(after.RowCount() + _source[b][i], 0) : after(_target[b][i], 0);
                    if (!current && before(_source[b][i], 0)) change.lost.push_back(index(i));
                }
            } });
        return result;
    }

    template <int dim>
    CompetitionRisk AssessCompetition(const std::vector<BodyDistanceStack<dim>> &stack,
                                      const ElementsGeometry::QueryBox &box, uint32_t witness,
                                      const std::vector<real> &displacement, std::optional<real> nextGapError)
    {
        using namespace Q1Arithmetic;
        if (std::none_of(stack.begin(), stack.end(), [&](const auto &field)
                         { return field.available && field.body != witness; }))
            return CompetitionRisk::None;
        if (!nextGapError)
            return CompetitionRisk::Unknown;
        const auto own = std::find_if(stack.begin(), stack.end(), [&](const auto &field)
                                      { return field.body == witness; });
        const real radius = DiameterUpper(box);
        if (own == stack.end() || !std::isfinite(radius))
            return CompetitionRisk::Unknown;
        const auto bound = Enclose(*own, radius);
        if (!bound)
            return CompetitionRisk::Unknown;
        for (const auto &field : stack)
            if (field.available && field.body != witness)
            {
                const auto other = Enclose(field, radius);
                if (!other)
                    return CompetitionRisk::Unknown;
                const auto drift = AddUpper(displacement.at(witness), displacement.at(field.body));
                if (!(Down(other->lower - bound->upper) > AddUpper(drift, *nextGapError)))
                    return CompetitionRisk::Near;
            }
        return CompetitionRisk::None;
    }

    std::vector<ElementsGeometry::GeometryPoint> GainSites(const MaterialCell &cell, const HandoffSettings &settings)
    {
        const auto geometry = cell.Geometry();
        const auto center = geometry.NodeAverage();
        std::vector<ElementsGeometry::GeometryPoint> sites{center};
        if (cell.type == Elem::Tri3 || cell.type == Elem::Tet4)
        {
            const auto vertices = geometry.Coordinates();
            for (index v = 0; v < vertices.cols(); ++v)
                sites.push_back(center.AffineImage(tGPoint::Identity(), vertices.col(v))
                                    .AffineImage(.5 * tGPoint::Identity(), tPoint::Zero()));
        }
        if (settings.additionalSites)
            for (auto &point : settings.additionalSites(cell))
            {
                DNDS_check_throw_info(geometry.PointCell(point).status == ElementsGeometry::QueryStatus::Inside,
                                      "additional FG gain site must be strictly inside its material cell");
                sites.push_back(std::move(point));
            }
        return sites;
    }

    template <int dim>
    std::vector<size_t> FilterForegroundGains(const SpatialOverlay<dim> &previous, const Runtime::Array<uint8_t> &previousFG,
                                              const Runtime::Array<uint8_t> &previousBG, const SpatialOverlay<dim> &next,
                                              Runtime::Array<uint8_t> &proposed, const HandoffSettings &settings, HandoffCounters &counters,
                                              std::optional<ForegroundDeferralHistory> history,
                                              const std::vector<Runtime::RowTransferPlan> &migration)
    {
        const auto &tree = previous.Tree();
        const auto context = next.Tree().Context();
        // Encode the previous deferral alongside the binary mask only on
        // ranks that have one. Both bits follow the same ID join. Fold
        // local packing into the existing validation collective even on
        // ranks with neither source rows nor any requested history.
        constexpr uint8_t activeFlag = 1, deferredFlag = 2;
        auto priorFlags = previousFG;
        context->LocalStage([&]
                            {
            DNDS_check_throw_info(tree.Context()->SharesResource(*context) && previous.Padding().size() == next.Padding().size() &&
                                  previous.Root().origin == next.Root().origin && previous.Root().axes == next.Root().axes &&
                                  previous.Root().side == next.Root().side && previousFG.RowCount() == previous.Owned().size() &&
                                  previousBG.RowCount() == size_t(tree.OwnedCount()) && proposed.RowCount() == next.Owned().size(),
                                  "FG handoff requires a common communicator, root, body set and matching masks");
            if (!history) return;
            DNDS_check_throw_info(&history->repeated != &history->previous, "aliased deferral history");
            history->repeated.clear();
            if (history->previous.empty()) return;
            const auto source = previousFG.Read();
            priorFlags = Runtime::BuildArrayRows<uint8_t>(previousFG.RowCount(), [](size_t) { return size_t(1); },
                [&](size_t row, auto out) { out[0] = source.View()(row, 0); }, 1);
            auto packed = priorFlags.Write();
            for (const size_t row : history->previous)
            {
                DNDS_check_throw_info(row < previous.Owned().size() && previous.Owned()[row].role == MaterialRole::Foreground &&
                                      packed.View()(row, 0) == 0, "invalid prior FG deferral");
                packed.View()(row, 0) = deferredFlag;
            } });
        const auto old = PreviousActivity(context, previous.Owned(), priorFlags, next.Owned(), next.Padding().size(), migration);
        const RootGeometry<dim> root(previous.Root(), tree.Topology().Height());
        std::vector<DyadicTree::LatticeBox<dim>> boxes;
        std::vector<ElementsGeometry::GeometryPoint> normalized;
        std::vector<size_t> gains;
        context->LocalStage([&]
                            {
            const auto active = proposed.Read(), prior = old.Read();
            for (size_t row = 0; row < next.Owned().size(); ++row)
            {
                const auto &cell = next.Owned()[row];
                if (cell.role != MaterialRole::Foreground || !active.View()(row, 0) || (prior.View()(row, 0) & activeFlag))
                    continue;
                ++counters.proposedForeground;
                for (const auto &site : GainSites(cell, settings))
                {
                    const auto point = next.Poses()[cell.body].Apply(site);
                    const auto search = root.LatticeEnclosure(point.Bounds());
                    DNDS_check_throw_info(search, "FG gain outside previous BG root");
                    boxes.push_back(*search);
                    normalized.push_back(root.NormalizedPoint(point));
                    gains.push_back(row);
                }
            }
            counters.gainSites = gains.size(); });
        if (!MPI::AllreduceValue<MPI::Reduction::Max>(int(!gains.empty()), context->Communicator()))
            return {};

        // Intersect the OLD tree, so no fine-grid raster or parent/child
        // convention enters the lookup. Keep all exact closed contacts and
        // fetch one byte per unique old leaf from its actual owner.
        const auto hits = tree.IntersectBoxes(boxes);
        Setup::UniqueRowLookup lookup;
        std::vector<size_t> offsets, slots;
        context->LocalStage([&]
                            {
            tree.ValidateFor(hits);
            const auto read = hits.leaves.Read();
            offsets.push_back(0);
            for (size_t q = 0; q < gains.size(); ++q)
            {
                for (const auto &hit : read.BorrowRow(q))
                    if (normalized[q].InBox(root.NormalizedCellBounds(hit.key)))
                    {
                        const auto [slot, inserted] = lookup.Add(hit.owner, hit.local);
                        if (inserted)
                        {
                            counters.remoteLeaves += hit.owner != tree.Rank();
                        }
                        slots.push_back(slot);
                    }
                DNDS_check_throw_info(slots.size() > offsets.back(), "incomplete old BG search for FG gain");
                offsets.push_back(slots.size());
            } });
        const auto route = lookup.Route(context, tree.OwnedCount());
        const auto flags = PullMask(route, previousBG);
        std::vector<size_t> deferred;
        context->LocalStage([&]
                            {
            const auto oldBG = flags.Read(), prior = old.Read();
            auto mask = proposed.Write();
            for (size_t q = 0; q < gains.size(); ++q)
            {
                bool supported = false;
                for (size_t k = offsets[q]; k < offsets[q + 1]; ++k)
                    supported |= oldBG.View()(slots[k], 0) != 0;
                if (supported)
                    continue;
                ++counters.unsupportedSites;
                auto &value = mask.BorrowElement(gains[q], 0);
                if (value)
                {
                    deferred.push_back(gains[q]);
                    if (history && (prior.View()(gains[q], 0) & deferredFlag))
                        history->repeated.push_back(gains[q]);
                }
                value = 0;
            }
            counters.deferredForeground = deferred.size(); });
        return deferred;
    }

    template CompetitionRisk AssessCompetition<2>(const std::vector<BodyDistanceStack<2>> &, const ElementsGeometry::QueryBox &, uint32_t, const std::vector<real> &, std::optional<real>);
    template CompetitionRisk AssessCompetition<3>(const std::vector<BodyDistanceStack<3>> &, const ElementsGeometry::QueryBox &, uint32_t, const std::vector<real> &, std::optional<real>);
    template std::vector<size_t> FilterForegroundGains<2>(const SpatialOverlay<2> &, const Runtime::Array<uint8_t> &, const Runtime::Array<uint8_t> &, const SpatialOverlay<2> &, Runtime::Array<uint8_t> &, const HandoffSettings &, HandoffCounters &, std::optional<ForegroundDeferralHistory>, const std::vector<Runtime::RowTransferPlan> &);
    template std::vector<size_t> FilterForegroundGains<3>(const SpatialOverlay<3> &, const Runtime::Array<uint8_t> &, const Runtime::Array<uint8_t> &, const SpatialOverlay<3> &, Runtime::Array<uint8_t> &, const HandoffSettings &, HandoffCounters &, std::optional<ForegroundDeferralHistory>, const std::vector<Runtime::RowTransferPlan> &);
}
