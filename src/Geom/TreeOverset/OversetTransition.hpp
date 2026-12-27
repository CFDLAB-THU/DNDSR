#pragma once

#include "VolumeDonorPlan.hpp"
#include "Geom/Cartesian/CartesianTransition.hpp"
#include "Handoff.hpp"

namespace DNDS::Geom::TreeOverset
{
    /// Short-lived geometry handoff between two stationary assemblies.
    /// An accepted support plan certifies only its requested points.
    template <int dim>
    class OversetTransition
    {
        using Pending = typename TreeOversetManager<dim>::PreparedOversetUpdate;
        ActiveAssembly<dim> _source, _candidate;
        std::optional<Cartesian::CartesianTransition<dim>> _background;
        std::vector<ForegroundTransition> _foreground;
        std::optional<VolumeDonorPlan<dim>> _centers;

    public:
        /// A numerical transfer with its own integration sites can skip the
        /// diagnostic center search, including its extra collective routes.
        OversetTransition(const Pending &update, ActiveAssembly<dim> source, ActiveAssembly<dim> candidate,
                          bool prepareCenters = true)
            : _source(std::move(source)), _candidate(std::move(candidate))
        {
            const auto &old = _source.AssemblyEpoch(), &next = _candidate.AssemblyEpoch();
            const auto &mesh = next.Background();
            const auto context = mesh.Topology().Context();
            const auto bodies = next.Foreground().size();
            std::optional<Cartesian::CellActivity> prior, current;
            std::optional<Runtime::Array<uint8_t>::ReadLease> before, after;
            context->LocalStage([&]
                                {
                ValidateFor(update);
                DNDS_check_throw_info(old.Foreground().size() == bodies && old.Motion().EndTimeId() == next.Motion().BeginTimeId(),
                                      "incompatible overset transition");
                prior = _source.BackgroundActivity();
                current = _candidate.BackgroundActivity();
                before.emplace(old.Masks().ReadForegroundActive());
                after.emplace(next.Masks().ReadForegroundActive()); });
            // Both schedules depend only on the two frozen publications.
            // Release mask leases and transfer scratch before donor queries.
            {
                auto foreground = HandoffDetail::ForegroundRound::Submit(
                    context, bodies, old.Masks().Overlay().Owned(), std::move(*before),
                    next.Masks().Overlay().Owned(), std::move(*after), update.ForegroundMigration());
                _background.emplace(old.BackgroundCells(), next.BackgroundCells(), &*prior, &*current);
                _foreground = foreground.Wait();
            }

            Setup::AgreeControl(context, std::array<uint64_t, 1>{prepareCenters});
            if (!prepareCenters)
                return;
            // Sample every newly active FG cell and each previously inactive
            // BG overlap separately, including mixed coarsening destinations.
            std::vector<VolumeQuery> queries;
            context->LocalStage([&]
                                {
                const auto poses = next.Motion().Poses(0);
                for (size_t body = 0; body < bodies; ++body)
                    for (const auto row : _foreground[body].gained)
                    {
                        const auto &cell = next.Snapshots()[body]->cells.at(row);
                        queries.push_back({index(queries.size()), uint32_t(body), poses[body].Apply(cell.Geometry().NodeAverage())});
                    }
                const Cartesian::RootQueryGeometry<dim> root(mesh.Root(), mesh.Topology().Topology().Height());
                const auto &forward = _background->Forward();
                for (auto slot : forward.GainedSlots())
                {
                    const auto &pair = forward.Pairs()[slot];
                    const auto key = pair.levelChange > 0 ? mesh.Topology().OwnedNode(pair.destination) : pair.source.key;
                    queries.push_back({index(queries.size()), uint32_t(bodies), root.ExactSample(key, 1u << dim)});
                } });
            _centers = PrepareSupport(std::move(queries), next.Id());
        }
        void ValidateFor(const Pending &update) const
        {
            _source.Validate();
            _candidate.Validate();
            const auto source = update.Source();
            DNDS_check_throw_info(source && source->Publication() == _source.AssemblyEpoch().Publication() &&
                                      update.Candidate().Publication() == _candidate.AssemblyEpoch().Publication(),
                                  "stale overset transition");
        }
        /// Additional exact world queries use the previous committed masks
        /// and end pose, independent of the candidate's new motion interval.
        VolumeDonorPlan<dim> PrepareSupport(std::vector<VolumeQuery> queries, uint64_t layout, bool buildRoutes = true) const
        {
            return VolumeDonorPlan<dim>::Prepare(_source, std::move(queries), 1, _source.AssemblyEpoch().Motion().EndTimeId(), layout, 65536, buildRoutes);
        }
        const auto &Background() const { return *_background; }
        const auto &Foreground() const { return _foreground; }
        /// Query order is FG body then gained row, followed by BG gained slots.
        const auto &CenterSupport() const { return _centers.value(); }
        const auto &Source() const { return _source; }
        const auto &Candidate() const { return _candidate; }
    };
}
