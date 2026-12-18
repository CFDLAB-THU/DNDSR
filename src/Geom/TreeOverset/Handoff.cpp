#include "Handoff.hpp"
#include "PiecewiseQ1.hpp"
#include "DNDS/Runtime/Communication/IdRowTransfer.hpp"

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
            Runtime::Array<uint8_t> mapped;
            route.Context()->LocalStage([&]
                                        { mapped = Runtime::Array<uint8_t>(Runtime::RowLayout::Dense(size_t(route.DestinationRows()), 1)); });
            const Runtime::PayloadPlan plan(route, source.Layout(), mapped.Layout(), Runtime::ElementSchema::Arithmetic<uint8_t>());
            auto binding = plan.Bind(source, mapped);
            binding.Begin().Wait();
            return mapped;
        }

        // Fast path for retained material order. Otherwise identities are
        // namespaced by body and matched on the common communicator, including
        // ranks with no rows on one side of the migration.
        Runtime::Array<uint8_t> PreviousActivity(const std::shared_ptr<Runtime::CommunicationContext> &context,
                                                 const std::vector<MaterialCell> &from, const Runtime::Array<uint8_t> &active,
                                                 const std::vector<MaterialCell> &to, size_t bodies)
        {
            const bool same = std::equal(from.begin(), from.end(), to.begin(), to.end(),
                                         [](const MaterialCell &a, const MaterialCell &b)
                                         { return a.role == b.role && a.body == b.body && a.persistentId == b.persistentId; });
            if (MPI::AllreduceValue<MPI::Reduction::Min>(int(same), context->Communicator()))
                return active;

            Runtime::Array<uint8_t> result;
            std::vector<std::vector<size_t>> sources, targets;
            context->LocalStage([&]
                                {
                result = Runtime::Array<uint8_t>(Runtime::RowLayout::Dense(to.size(), 1));
                sources.resize(bodies);
                targets.resize(bodies);
                for (size_t row = 0; row < from.size(); ++row)
                    if (from[row].role == MaterialRole::Foreground)
                        sources.at(from[row].body).push_back(row);
                for (size_t row = 0; row < to.size(); ++row)
                    if (to[row].role == MaterialRole::Foreground)
                        targets.at(to[row].body).push_back(row); });
            for (size_t body = 0; body < bodies; ++body)
            {
                Runtime::Array<index> oldIds, newIds;
                Runtime::Array<uint8_t> mask;
                context->LocalStage([&]
                                    {
                    const auto ids = [](const auto &material, const auto &rows)
                    {
                        return Runtime::BuildArrayRows<index>(rows.size(), [](size_t) { return size_t(1); },
                            [&](size_t row, auto out) { out[0] = material[rows[row]].persistentId; }, 1);
                    };
                    oldIds = ids(from, sources[body]);
                    newIds = ids(to, targets[body]);
                    const auto old = active.Read();
                    mask = Runtime::BuildArrayRows<uint8_t>(sources[body].size(), [](size_t) { return size_t(1); },
                        [&](size_t row, auto out) { out[0] = old.View()(sources[body][row], 0); }, 1); });
                const auto route = Runtime::BuildRowTransferById(context, oldIds, newIds, true);
                const auto mapped = PullMask(route, mask);
                context->LocalStage([&]
                                    {
                    const auto read = mapped.Read();
                    auto write = result.Write();
                    for (size_t row = 0; row < targets[body].size(); ++row)
                        write.View()(targets[body][row], 0) = read.View()(row, 0); });
            }
            return result;
        }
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
                                              std::optional<ForegroundDeferralHistory> history)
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
        const auto old = PreviousActivity(context, previous.Owned(), priorFlags, next.Owned(), next.Padding().size());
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
        std::vector<Runtime::RowRequest> requests;
        std::vector<size_t> offsets, slots;
        context->LocalStage([&]
                            {
            tree.ValidateFor(hits);
            const auto read = hits.leaves.Read();
            std::map<std::pair<int, index>, size_t> unique;
            offsets.push_back(0);
            for (size_t q = 0; q < gains.size(); ++q)
            {
                for (const auto &hit : read.BorrowRow(q))
                    if (normalized[q].InBox(root.NormalizedCellBounds(hit.key)))
                    {
                        const auto [it, inserted] = unique.try_emplace({hit.owner, hit.local}, requests.size());
                        if (inserted)
                        {
                            requests.push_back({hit.owner, hit.local, index(it->second)});
                            counters.remoteLeaves += hit.owner != tree.Rank();
                        }
                        slots.push_back(it->second);
                    }
                DNDS_check_throw_info(slots.size() > offsets.back(), "incomplete old BG search for FG gain");
                offsets.push_back(slots.size());
            } });
        const Runtime::RowTransferPlan route(context, tree.OwnedCount(), index(requests.size()), requests);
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
    template std::vector<size_t> FilterForegroundGains<2>(const SpatialOverlay<2> &, const Runtime::Array<uint8_t> &, const Runtime::Array<uint8_t> &, const SpatialOverlay<2> &, Runtime::Array<uint8_t> &, const HandoffSettings &, HandoffCounters &, std::optional<ForegroundDeferralHistory>);
    template std::vector<size_t> FilterForegroundGains<3>(const SpatialOverlay<3> &, const Runtime::Array<uint8_t> &, const Runtime::Array<uint8_t> &, const SpatialOverlay<3> &, Runtime::Array<uint8_t> &, const HandoffSettings &, HandoffCounters &, std::optional<ForegroundDeferralHistory>);
}
