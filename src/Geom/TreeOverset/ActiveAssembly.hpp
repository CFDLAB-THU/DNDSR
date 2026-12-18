#pragma once

#include "ActiveCellFaces.hpp"
#include "TreeOversetManager.hpp"
#include <unordered_map>

namespace DNDS::Geom::TreeOverset
{
    /// Active operator incidence bound to one manager epoch. It retains the
    /// underlying material numbering and native/Cartesian EntitySpaces. Build
    /// this in the consumer's preparation phase, then attach it to the pending
    /// epoch with the rest of the numerical state. No live mesh is modified.
    template <int dim>
    class ActiveAssembly
    {
        using Epoch = typename TreeOversetManager<dim>::AssemblyEpoch;
        struct State
        {
            Epoch epoch;
            ActiveCellFaces background;
            Cartesian::CellActivity backgroundActivity;
            std::vector<std::optional<ActiveCellFaces>> foreground;
            Runtime::Array<index> supportNativeRows;
            State(Epoch source, ActiveCellFaces bg, Cartesian::CellActivity activity)
                : epoch(std::move(source)), background(std::move(bg)), backgroundActivity(std::move(activity)) {}
        };
        std::shared_ptr<const State> _state;
        explicit ActiveAssembly(std::shared_ptr<const State> state) : _state(std::move(state)) {}

    public:
        /// Every coupling rank supplies the same per-body far-zone sets.
        /// Nonmembers have no FG view and never enter that domain's halo. All
        /// active-hole faces and the active part of each far set are enumerated.
        static ActiveAssembly Build(Epoch epoch, std::vector<std::vector<int32_t>> farZones)
        {
            epoch = epoch.GeometryOnly();
            const auto context = epoch.Masks().Overlay().Tree().Context();
            epoch.AgreeActiveBuild(farZones.size());
            std::vector<std::unordered_map<index, uint8_t>> activity;
            std::vector<uint8_t> bgActive;
            std::optional<Cartesian::CellActivity> backgroundActivity;
            context->LocalStage([&]
                                {
                epoch.Validate();
                DNDS_check_throw_info(farZones.size() == epoch.Foreground().size(), "far-zone sets must name every FG body");
                activity.resize(farZones.size());
                const auto fg = epoch.Masks().ReadForegroundActive();
                const auto &owned = epoch.Masks().Overlay().Owned();
                for (size_t row=0; row<owned.size(); ++row)
                    if (owned[row].role == MaterialRole::Foreground)
                    {
                        DNDS_check_throw_info(owned[row].body < activity.size(), "unknown FG body in active overlay");
                        DNDS_check_throw_info(activity[owned[row].body].emplace(owned[row].persistentId,fg.View()(row,0)).second,
                                              "duplicate owned FG identity in active overlay");
                    }
                const auto bg = epoch.Masks().ReadBackgroundActive();
                bgActive.resize(size_t(epoch.BackgroundCells().Cells().NumOwned()));
                for (size_t row = 0; row < bgActive.size(); ++row)
                    bgActive[row] = bg.View()(row, 0);
                backgroundActivity.emplace(epoch.BackgroundCells().Cells(), bgActive);
                for (auto &zones : farZones)
                {
                    std::sort(zones.begin(), zones.end());
                    zones.erase(std::unique(zones.begin(), zones.end()), zones.end());
                } });
            for (const auto &zones : farZones)
            {
                Setup::AgreeControl(context, std::array<uint64_t, 1>{zones.size()});
                for (const auto zone : zones)
                    Setup::AgreeControl(context, std::array<uint64_t, 1>{uint64_t(int64_t(zone))});
            }
            const auto backgroundRead = epoch.Background().AcquireRead();
            auto background = ActiveCellFaces::Prepare(context, epoch.BackgroundCells().Cells(),
                                                       backgroundRead.HostView().Incidence(), std::move(bgActive), {}, epoch.Background().Publication(),
                                                       epoch.Masks().Publication(), [epoch]
                                                       { epoch.Validate(); });
            std::shared_ptr<State> result;
            context->LocalStage([&]
                                {
                result = std::make_shared<State>(epoch, std::move(background), std::move(*backgroundActivity));
                result->foreground.resize(farZones.size()); });
            for (size_t body = 0; body < farZones.size(); ++body)
            {
                const auto &fg = epoch.Foreground()[body];
                (void)NativeDomainRanks(context, body, fg.mesh);
                std::optional<MeshReadAccess> meshRead;
                std::vector<uint8_t> mask;
                std::shared_ptr<Runtime::CommunicationContext> domain;
                context->LocalStage([&]
                                    {
                    if (fg.mesh)
                    {
                        const auto &capture=epoch.Snapshots()[body];
                        DNDS_check_throw_info(capture && capture->source == fg.mesh->CurrentNativeState() &&
                                              capture->cellSpace.SameOrder(fg.mesh->Entities(EntityKind::Cell)),
                                              "active FG capture belongs to another mesh order");
                        DNDS_check_throw_info(activity[body].size() == capture->cells.size(), "active FG source set is incomplete");
                        mask.reserve(capture->cells.size());
                        for (const auto &cell : capture->cells)
                        {
                            const auto found=activity[body].find(cell.persistentId);
                            DNDS_check_throw_info(found != activity[body].end(), "native FG cell missing from active overlay");
                            mask.push_back(found->second);
                        }
                        meshRead.emplace(fg.mesh->AcquireRead(MeshReadRequirements::CellFlux()));
                        domain=capture->source->PreparationCommunication();
                    }
                    else DNDS_check_throw_info(activity[body].empty(), "absent native domain owns FG overlay cells"); });
                RunForegroundDomain(context, bool(fg.mesh), [&]
                                    {
                                        if (!domain)
                                            domain = Runtime::CommunicationContext::Duplicate(fg.mesh->mpi.comm);
                                        result->foreground[body] = ActiveCellFaces::Prepare(domain, epoch.Snapshots()[body]->cellSpace,
                                                                                            meshRead->HostView().CellFaceIncidences(), std::move(mask), farZones[body],
                                                                                            epoch.Snapshots()[body]->source, epoch.Masks().Publication(), [epoch]
                                                                                            { epoch.Validate(); }); }, "another FG domain failed active-face preparation");
            }
            Runtime::Array<index> nativeRows;
            context->LocalStage([&]
                                {
                std::vector<std::unordered_map<index,index>> native(activity.size());
                for (size_t body=0;body<native.size();++body)
                    if (const auto &capture=epoch.Snapshots()[body])
                        for (size_t row=0;row<capture->cells.size();++row)
                            DNDS_check_throw_info(native[body].emplace(capture->cells[row].persistentId,index(row)).second,
                                                  "duplicate native FG persistent identity");
                const auto &owned=epoch.Masks().Overlay().Owned();
                nativeRows=Runtime::BuildArrayRows<index>(owned.size(),[](size_t) { return size_t(1); },
                    [&](size_t row, auto out) { out[0]=owned[row].role==MaterialRole::Foreground ?
                        native[owned[row].body].at(owned[row].persistentId) : UnInitIndex; },1); });
            const auto &route = epoch.Masks().Overlay().SourceToSupport();
            const Runtime::PayloadPlan payload(route, nativeRows.Layout(), Runtime::ElementSchema::Arithmetic<index>());
            context->LocalStage([&]
                                { result->supportNativeRows = Runtime::Array<index>(payload.DestinationLayout()); });
            auto binding = payload.Bind(nativeRows, result->supportNativeRows);
            binding.Begin().Wait();
            return ActiveAssembly(std::move(result));
        }
        const Epoch &AssemblyEpoch() const { return _state->epoch; }
        const ActiveCellFaces &Background() const { return _state->background; }
        Cartesian::CellActivity BackgroundActivity() const
        {
            Validate();
            return _state->backgroundActivity;
        }
        const auto &Foreground() const { return _state->foreground; }
        /// Incidence-ordered native donor rows, resolved once per epoch from
        /// authoritative body/persistent IDs. Solid entries are explicitly absent.
        auto ReadSupportNativeRows() const { return _state->supportNativeRows.Read(); }
        void Validate() const
        {
            _state->epoch.Validate();
            _state->background.Validate();
            for (const auto &body : _state->foreground)
                if (body)
                    body->Validate();
        }
        std::shared_ptr<const void> Publication() const { return _state; }
    };
}
