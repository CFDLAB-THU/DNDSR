#pragma once

#include "VolumeDonorPlan.hpp"
#include "Geom/Cartesian/CartesianTransition.hpp"
#include "DNDS/Runtime/Communication/IdRowTransfer.hpp"

namespace DNDS::Geom::TreeOverset
{
    /// FG rows use native material ordering on each domain. The coupling
    /// communicator also includes ranks with zero rows in that domain.
    struct ForegroundTransition
    {
        Runtime::RowTransferPlan route;
        std::vector<index> gained; // candidate rows
        std::vector<index> lost;   // source rows
    };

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

        struct MaterialRows
        {
            Runtime::Array<index> ids;
            Runtime::Array<uint8_t> active;
        };
        static MaterialRows Capture(const ActiveAssembly<dim> &assembly, size_t body)
        {
            const auto &snapshot = assembly.AssemblyEpoch().Snapshots()[body];
            const auto count = snapshot ? snapshot->cells.size() : 0;
            MaterialRows result;
            result.ids = Runtime::BuildArrayRows<index>(count, [](size_t)
                                                        { return 1; }, [&](size_t row, auto out)
                                                        { out[0] = snapshot->cells[row].persistentId; }, 1);
            result.active = Runtime::Array<uint8_t>(Runtime::RowLayout::Dense(count, 1));
            if (snapshot)
            {
                const auto read = assembly.Foreground()[body]->AcquireRead();
                auto write = result.active.Write();
                const auto view = read.HostView();
                for (size_t row = 0; row < count; ++row)
                    write.View()(row, 0) = view.IsActive(index(row));
            }
            return result;
        }

        static std::vector<index> Gains(const Runtime::RowTransferPlan &route, const MaterialRows &from, const MaterialRows &to)
        {
            const auto context = route.Context();
            Runtime::Array<uint8_t> mapped;
            context->LocalStage([&]
                                { mapped = Runtime::Array<uint8_t>(to.active.Layout()); });
            const Runtime::PayloadPlan plan(route, from.active.Layout(), mapped.Layout(), Runtime::ElementSchema::Arithmetic<uint8_t>());
            auto binding = plan.Bind(from.active, mapped);
            binding.Begin().Wait();
            std::vector<index> result;
            context->LocalStage([&]
                                {
                const auto old = mapped.Read(), current = to.active.Read();
                for (index row = 0; row < route.DestinationRows(); ++row)
                    if (!old.View()(row, 0) && current.View()(row, 0)) result.push_back(row); });
            return result;
        }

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
            context->LocalStage([&]
                                {
                ValidateFor(update);
                DNDS_check_throw_info(old.Foreground().size() == bodies && old.Motion().EndTimeId() == next.Motion().BeginTimeId(),
                                      "incompatible overset transition");
                prior = _source.BackgroundActivity();
                current = _candidate.BackgroundActivity();
                _foreground.reserve(bodies); });
            _background.emplace(old.BackgroundCells(), next.BackgroundCells(), &*prior, &*current);
            for (size_t body = 0; body < bodies; ++body)
            {
                MaterialRows before, after;
                context->LocalStage([&]
                                    {
                    before = Capture(_source, body);
                    after = Capture(_candidate, body); });
                const auto route = Runtime::BuildRowTransferById(context, before.ids, after.ids, true);
                _foreground.push_back({route, Gains(route, before, after), Gains(route.Reverse(), after, before)});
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
