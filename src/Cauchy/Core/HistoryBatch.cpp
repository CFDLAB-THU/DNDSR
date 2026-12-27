#include "Cauchy/Core/HistoryBatch.hpp"
#include "Cauchy/IO/PreparedVisualization.hpp"
#include "Cauchy/IO/PreparedImmersedWall.hpp"
#include "Cauchy/Core/Simulation.hpp"
#include "Cauchy/Discretization/FiniteVolumeWorkspaceInternal.hpp"
#include "Cauchy/Discretization/SpatialBatch.hpp"
#include "Cauchy/State/EquationDofAlgebra.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    struct HistoryBatch::Slot
    {
        OptionalRef<Domain> domain;
        OptionalRef<const DomainSettings> profile;
        OptionalRef<const std::vector<int>> fluxes;
        std::vector<int> fitted;
        std::vector<std::optional<index>> bodies;
        bool endpoint = false;
        bool captureWall = false;
        Slot() = default;
        explicit Slot(Domain &d) : domain(d), endpoint(true) {}
        Slot(Domain &d, const DomainSettings &s, const std::vector<int> &zones, OptionalRef<const std::vector<int>> integrals)
            : domain(d), fluxes(integrals)
        {
            const auto &wall = d.Discretization().PreparedGeometry().Immersed();
            for (int zone : zones)
                if ((!wall || !wall->HasZone(zone)) && s.boundaries.count(std::to_string(zone)))
                    fitted.push_back(zone);
            if (wall)
                for (const auto &body : wall->bodies)
                    if (std::find(zones.begin(), zones.end(), body.surface.Zone()) != zones.end())
                        bodies.emplace_back(body.surface.Body());
            endpoint = !d._stepClaim && (!fitted.empty() || (integrals && !integrals->empty() && d._execution.workspace->captureBoundaryFlux));
            const auto &eq = d._problem.equation;
            if (!eq.IsACM() && !eq.HasMixture() && !eq.HasRANS() && s.initialProfile.kind == "isentropicVortex")
                profile.Emplace(s);
        }
    };

    void HistoryBatch::Prepare(std::vector<Slot> &slots, const NumericalReductions &control, SpatialBatch &spatial)
    {
        // One member with a stale cache requires all owners of that slot to
        // refresh. Nonmembers leave both requests clear. The second flag
        // selects the warm-only restart path consistently across the group.
        // A single IBM slot can request site output, force history or both.
        // Agree presence here, even when no endpoint needs refreshing.
        // ImmersedLoadBatch checks the ordered body IDs on entry.
        const size_t request = 2 * slots.size();
        std::vector<int> flags(request + (slots.size() == 1 ? 2 : 0));
        if (slots.size() == 1)
        {
            flags[request] = int(slots.front().captureWall) + 2 * int(!slots.front().bodies.empty());
            flags[request + 1] = -flags[request];
        }
        control.LocalStage([&]
                           {
            bool joined = false;
            for (size_t i = 0; i < slots.size(); ++i)
            {
                if (!slots[i].endpoint)
                    continue;
                auto &d = *slots[i].domain;
                // All slots share one rank compute lane.
                if (!joined)
                {
                    d._execution.ComputeStream().Record().WaitHost();
                    joined = true;
                }
                const auto &work = *d._execution.workspace;
                const bool reusable = d.EndpointTraceCurrent() &&
                    (!work.captureBoundaryFlux || (d._acceptedFlux && work.boundaryFacialFluxCurrent &&
                     d._acceptedFlux->epoch.trial == d._state.epoch.trial && d._acceptedFlux->evaluationTime == d._state.time));
                flags[2*i] = !reusable;
                flags[2*i+1] = !d._state.reconstruction->FinalizedCurrent();
            } });
        control.Reduce<R::Reduction::Max>(SpanView<int>{flags.data(), index(flags.size())});
        if (slots.size() == 1)
            DNDS_check_throw_info(flags[request] == -flags[request + 1], "inconsistent immersed observation requests");
        bool refresh = false, prepareWarm = false;
        for (size_t i = 0; i < slots.size(); ++i)
        {
            refresh |= flags[2 * i] != 0;
            prepareWarm |= flags[2 * i] && flags[2 * i + 1];
        }
        if (!refresh)
            return;
        std::vector<R::SessionAccess::Lease> claims;
        std::vector<EndpointInput> requests;
        control.LocalStage([&]
                           {
            OptionalRef<Domain> producer;
            for (size_t i = 0; i < slots.size(); ++i)
            {
                if (!slots[i].domain || !flags[2*i])
                    continue;
                DNDS_check_throw_info(slots[i].endpoint, "inconsistent endpoint observation request");
                auto &d = *slots[i].domain;
                claims.push_back(d._trialSlot.Acquire());
                d._acceptedFlux.reset();
                auto &state = d._state;
                EquationDofOperations::Copy(d._execution.Engine(), d._execution.ComputeStream(), state.trial, state.accepted);
                producer.Emplace(d);
                requests.push_back({{d.Discretization(), state.trial, *state.reconstruction, *d._execution.workspace, state.time},
                                    state.initial, !flags[2*i+1], i});
            }
            if (producer)
                producer->_execution.ComputeStream().Record().WaitHost(); });
        spatial.ObserveBoundaries(requests, prepareWarm);
        for (size_t i = 0; i < slots.size(); ++i)
            if (slots[i].domain && flags[2 * i])
                slots[i].domain->PublishEndpointFlux();
    }

    void HistoryBatch::PrepareSingle(Domain &d)
    {
        std::vector<Slot> slots{Slot(d)};
        SpatialBatch spatial(*d._execution.Context().Rank(), d.Discretization());
        Prepare(slots, d.Discretization().Reductions(), spatial);
    }

    std::vector<real> HistoryBatch::BoundsSingle(Domain &domain, bool trial)
    {
        const auto &control = domain.Discretization().Reductions();
        std::vector<HistorySample> rows(1);
        rows.front().member = true;
        control.LocalStage([&]
                           { rows.front().bounds = domain.LocalStateBounds(trial); });
        Combine(rows, control, false);
        return std::move(rows.front().bounds);
    }

    std::vector<BoundaryFluxIntegral> HistoryBatch::FluxesSingle(Domain &domain, const std::vector<int> &zones)
    {
        if (zones.empty())
            return {};
        if (!domain._stepClaim)
            domain.EnsureEndpointFlux();
        const auto &control = domain.Discretization().Reductions();
        std::vector<HistorySample> rows(1);
        rows.front().member = true;
        control.LocalStage([&]
                           { rows.front().fluxes = domain.LocalBoundaryFluxes(zones); });
        Combine(rows, control, false);
        return std::move(rows.front().fluxes);
    }

    bool HistoryBatch::NeedsFlux(const Domain &d, real previous)
    {
        const auto &settings = d.Discretization().Settings().statistics;
        return settings.boundary && d._execution.workspace->captureBoundaryFlux &&
               std::min(d.Time(), settings.endTime.value_or(d.Time())) > std::max(previous, settings.startTime);
    }

    void HistoryBatch::RecordStatistics(Simulation &simulation, real previous)
    {
        const auto &control = simulation._controlReductions;
        const auto &policy = simulation._config.Output().statistics;
        // This time window is common to the whole simulation. Idle control
        // ranks participate even when they have no local volume or faces.
        if (policy.boundary && std::min(simulation.Time(), policy.endTime.value_or(simulation.Time())) > std::max(previous, policy.startTime))
        {
            std::vector<Slot> slots(simulation._domains.size());
            for (auto i : simulation._placement.LocalDomains())
            {
                auto &domain = *simulation._domains[i];
                slots[i] = Slot(domain);
                slots[i].endpoint = NeedsFlux(domain, previous);
            }
            Prepare(slots, control, *simulation._spatialBatch);
        }
        for (const auto &domain : simulation._domains)
            if (domain)
                domain->RecordStatistics(previous);
    }
    void HistoryBatch::RecordStatistics(Domain &domain, real previous)
    {
        if (NeedsFlux(domain, previous))
            PrepareSingle(domain);
        domain.Discretization().Reductions().LocalStage([&]
                                                        { domain.RecordStatistics(previous); });
    }

    void HistoryBatch::PrepareVisualization(Simulation &simulation)
    {
        std::vector<Slot> slots(simulation._domains.size());
        for (auto i : simulation._placement.LocalDomains())
        {
            auto &d = *simulation._domains[i];
            slots[i] = Slot(d);
            slots[i].endpoint = !d._stepClaim && d._execution.workspace->captureBoundaryFlux;
        }
        Prepare(slots, simulation._controlReductions, *simulation._spatialBatch);
    }

    std::vector<std::optional<PreparedVisualization>> HistoryBatch::Capture(
        const std::vector<Domain *> &domains, const NumericalReductions &control,
        int deflate, OutputStaging &staging, bool internal)
    {
        std::vector<int> available(domains.size(), 1);
        std::vector<std::optional<BoundaryFluxOrigin>> origins(domains.size());
        control.LocalStage([&]
                           {
            for(size_t i=0;i<domains.size();++i)
                if(auto *d=domains[i])
                {
                    const auto &s=d->_state;
                    if(internal)
                        DNDS_check_throw_info(d->_stepClaim && s.timeStepper && s.trialEpoch.trial &&
                                            (!d->Discretization().PolynomialReconstruction() || s.restoreReconstruction) &&
                                            std::isfinite(s.progressTime),"Cauchy internal visualization has no active implicit trial");
                    origins[i]=d->VisualizationFluxOrigin(internal);
                    available[i]=d->Discretization().HasVisualizationFlux(internal?s.trial:s.accepted,
                        *d->_execution.workspace,internal?s.progressTime:s.time,origins[i]);
                } });
        control.Reduce<R::Reduction::Min>(SpanView<int>{available.data(), index(available.size())});
        std::vector<std::optional<PreparedVisualization>> result(domains.size());
        control.LocalStage([&]
                           {
            for(size_t i=0;i<domains.size();++i)
                if(auto *d=domains[i])
                {
                    const auto &s=d->_state;
                    auto &e=d->_execution;
                    const auto &fv=d->Discretization();
                    result[i].emplace(fv.PackLocalVisualization(internal?s.trial:s.accepted,*s.reconstruction,
                        *e.workspace,internal?s.progressTime:s.time,deflate,e.ChemicalWorkers(),e.Engine(),e.ComputeStream(),
                        staging,available[i],available[i]?origins[i]:std::nullopt));
                    if(!internal && d->_statistics && fv.Settings().statistics.includeInVisualization)
                        result[i]->AttachStatistics(*d->ReadStatistics());
                } });
        return result;
    }

    std::vector<std::optional<PreparedVisualization>> HistoryBatch::CaptureVisualization(
        Simulation &simulation, int deflate, OutputStaging &staging, bool internal)
    {
        // File-order geometry is built once per support. Complete the
        // provider round across groups before capturing any local fields.
        const MPIInfo control(simulation._placement.Control());
        std::vector<Domain *> domains;
        std::vector<OptionalRef<const FiniteVolume>> fields;
        MPI::LocalStage(control, [&]
                        {
            domains.reserve(simulation._domains.size());
            fields.resize(simulation._domains.size());
            for (const auto &domain : simulation._domains)
            {
                if (domain) fields[domains.size()].Emplace(domain->Discretization());
                domains.push_back(domain.get());
            } });
        FiniteVolume::PrepareBoundaryObservations(simulation._placement.ControlContext(), fields);
        return Capture(domains, simulation._controlReductions, deflate, staging, internal);
    }

    PreparedVisualization HistoryBatch::CaptureSingle(Domain &domain, int deflate, OutputStaging &staging, bool internal)
    {
        domain.Discretization().PrepareBoundaryObservation();
        auto result = Capture({&domain}, domain.Discretization().Reductions(), deflate, staging, internal);
        return std::move(*result.front());
    }

    std::array<real, 14> HistoryBatch::Single(Domain &domain, const DomainSettings &settings, const std::vector<int> &forceZones)
    {
        std::vector<Slot> slots{Slot(domain, settings, forceZones, nullptr)};
        SpatialBatch spatial(*domain._execution.Context().Rank(), domain.Discretization());
        return Measure(slots, domain.Discretization().Reductions(), spatial, false).front().diagnostics;
    }

    std::vector<HistorySample> HistoryBatch::Accepted(Simulation &sim, const std::vector<int> &zones,
                                                      const std::vector<std::vector<int>> &fluxZones, bool record, bool bounds, OptionalRef<AcceptedObservation> observation)
    {
        std::vector<Slot> slots(sim._domains.size());
        const std::vector<int> none;
        for (auto i : sim._placement.LocalDomains())
        {
            auto &d = *sim._domains[i];
            slots[i] = Slot(d, sim._config.Domains()[i].settings, record ? zones : none, record ? OptionalRef<const std::vector<int>>(fluxZones.at(i)) : nullptr);
            if (observation)
            {
                slots[i].endpoint |= observation->visualization && d._execution.workspace->captureBoundaryFlux;
                if (observation->statisticsSince)
                    slots[i].endpoint |= NeedsFlux(d, *observation->statisticsSince);
            }
        }
        return Measure(slots, sim._controlReductions, *sim._spatialBatch, record && bounds, observation);
    }

    std::vector<HistorySample> HistoryBatch::Measure(std::vector<Slot> &slots, const NumericalReductions &control,
                                                     SpatialBatch &spatial, bool bounds, OptionalRef<AcceptedObservation> observation)
    {
        // Capture the residual before any flux-only refresh. It belongs to
        // the last spatial evaluation, even for an accepted explicit step.
        std::vector<HistorySample> rows(slots.size());
        control.LocalStage([&]
                           {
            if (observation && observation->wallSequence)
            {
                DNDS_check_throw_info(slots.size() == 1 && slots.front().domain &&
                                      slots.front().domain->Discretization().PreparedGeometry().Immersed(),
                                      "immersed output needs its owning domain");
                slots.front().captureWall = true;
            }
            for (size_t i = 0; i < slots.size(); ++i)
            {
                DNDS_check_throw_info(slots[i].bodies.empty() || (slots.size() == 1 && slots[i].domain),
                                      "immersed loads require a single owning domain");
                if (!slots[i].domain)
                    continue;
                const auto &slot = slots[i];
                slot.domain->SampleHistory(rows[i], bounds, slot.profile);
            } });
        Prepare(slots, control, spatial);
        // All endpoint consumers now see the same trace. Capture IBM sites
        // first so force history can reuse their integrated loads.
        if (observation && observation->wallSequence)
            observation->wall = std::make_shared<PreparedImmersedWall>(
                CaptureImmersedWall(*slots.front().domain, false, observation->wallSequence));
        control.LocalStage([&]
                           {
            for (size_t i = 0; i < slots.size(); ++i)
            {
                if (!slots[i].domain)
                    continue;
                auto &d = *slots[i].domain;
                auto &row = rows[i];
                if(observation && observation->statisticsSince)
                    d.RecordStatistics(*observation->statisticsSince);
                if (slots[i].fluxes)
                    row.fluxes = d.LocalBoundaryFluxes(*slots[i].fluxes);
                if (!slots[i].fitted.empty() && (!d._stepClaim || d._execution.workspace->boundaryMomentumCurrent))
                {
                    const auto force = d.Discretization().LocalBoundaryForce(*d._execution.workspace, slots[i].fitted, d._execution.ComputeStream());
                    for (int k = 0; k < 3; ++k)
                        row.diagnostics[5+k] = force[k];
                }
            } });
        Combine(rows, control, true);
        for (size_t i = 0; i < slots.size(); ++i)
        {
            if (!slots[i].domain)
                continue;
            auto &d = *slots[i].domain;
            auto &v = rows[i].diagnostics;
            v[4] = std::sqrt(v[4]);
            if (d._stepClaim && !rows[i].residualAvailable)
                v[5] = v[6] = v[7] = 0;
            if (d._problem.equation.IsACM())
            {
                v[10] = std::sqrt(v[10] / v[0]);
                v[11] /= v[0];
            }
            else if (slots[i].profile)
            {
                const real volume = rows[i].volume;
                DNDS_check_throw_info(std::isfinite(volume) && volume > 0, "flow error requires positive global active volume");
                v[10] /= volume;
                v[11] = std::sqrt(v[11] / volume);
            }
        }
        // The single-tree controller returns integrated physical loads.
        // Add them once, after combining the local fitted contributions.
        if (slots.size() == 1 && !slots.front().bodies.empty())
        {
            const auto &slot = slots.front();
            const auto loads = ObserveImmersed(*slot.domain, slot.bodies);
            for (const auto &body : loads)
                for (int k = 0; k < 3; ++k)
                    rows.front().diagnostics[5 + k] += body.pressureForce[k] + body.viscousForce[k];
        }
        return rows;
    }

    void HistoryBatch::Combine(std::vector<HistorySample> &rows, const NumericalReductions &control, bool accepted)
    {
        // A progress interval may be forced by terminal status independently
        // in each domain. Resolve widths together before building compact
        // packets. A stale boundary cache on one member suppresses its whole
        // integral. A nonmember contributes neither an observation nor a veto.
        constexpr size_t width = 6;
        std::vector<index> shape(rows.size() * width, std::numeric_limits<index>::lowest());
        std::vector<std::vector<real>> flux(rows.size());
        for (size_t i = 0; i < rows.size(); ++i)
        {
            const auto &row = rows[i];
            if (!row.member)
                continue;
            flux[i] = PackBoundaryIntegrals(row.fluxes);
            auto *s = shape.data() + i * width;
            s[0] = index(row.bounds.size());
            s[1] = -s[0];
            s[2] = index(flux[i].size());
            s[3] = -s[2];
            s[4] = !row.residualAvailable;
            s[5] = row.positivity.first != 0 || row.positivity.second != 1;
        }
        control.Reduce<R::Reduction::Max>(SpanView<index>{shape.data(), index(shape.size())});
        bool positivity = false;
        std::vector<index> counts(rows.size());
        std::vector<size_t> sumOffset(rows.size()), maxOffset(rows.size());
        size_t nsum = 0, nmax = 0;
        constexpr size_t sumsPerDomain = 9, maximaPerDomain = 4;
        for (size_t i = 0; i < rows.size(); ++i)
        {
            auto *s = shape.data() + i * width;
            DNDS_check_throw_info(s[0] >= 0 && s[0] == -s[1] && !(s[0] % 2), "incompatible state history slots");
            if (s[3] == 0)
            {
                s[2] = 0;
                rows[i].fluxes.clear();
            }
            DNDS_check_throw_info(s[2] == -s[3], "incompatible boundary history slots");
            positivity |= s[5] != 0;
            sumOffset[i] = nsum;
            maxOffset[i] = nmax;
            nsum += size_t(s[2]) + (accepted ? sumsPerDomain : 0);
            nmax += size_t(s[0]) + (accepted ? maximaPerDomain : 0);
        }
        const auto alpha = nmax;
        if (positivity)
            nmax += rows.size();
        std::vector<real> sums(nsum, 0);
        std::vector<real> maxima(nmax, std::numeric_limits<real>::lowest());
        for (size_t i = 0; i < rows.size(); ++i)
        {
            auto &row = rows[i];
            if (!row.member)
                continue;
            row.residualAvailable = shape[i * width + 4] == 0;
            if (positivity)
            {
                counts[i] = row.positivity.first;
                maxima[alpha + i] = -row.positivity.second;
            }
            auto a = sumOffset[i], b = maxOffset[i];
            if (accepted)
            {
                const auto &v = row.diagnostics;
                for (int k : {0, 1, 4, 5, 6, 7, 10, 11})
                    sums[a++] = v[k];
                sums[a++] = row.volume;
                for (int k : {2, 3, 13})
                    maxima[b++] = -v[k];
                maxima[b++] = v[12];
            }
            if (!row.fluxes.empty())
                std::copy(flux[i].begin(), flux[i].end(), sums.begin() + a);
            if (!row.bounds.empty())
                std::copy(row.bounds.begin(), row.bounds.end(), maxima.begin() + b);
        }
        if (nsum)
            control.Reduce<R::Reduction::Sum>(SpanView<real>{sums.data(), index(nsum)});
        if (nmax)
            control.Reduce<R::Reduction::Max>(SpanView<real>{maxima.data(), index(nmax)});
        if (positivity)
            control.Reduce<R::Reduction::Sum>(SpanView<index>{counts.data(), index(counts.size())});
        for (size_t i = 0; i < rows.size(); ++i)
        {
            auto &row = rows[i];
            if (!row.member)
                continue;
            if (positivity)
                row.positivity = {counts[i], -maxima[alpha + i]};
            auto a = sumOffset[i], b = maxOffset[i];
            if (accepted)
            {
                auto &v = row.diagnostics;
                for (int k : {0, 1, 4, 5, 6, 7, 10, 11})
                    v[k] = sums[a++];
                if (!row.residualAvailable)
                    v[4] = std::numeric_limits<real>::quiet_NaN();
                row.volume = sums[a++];
                for (int k : {2, 3, 13})
                    v[k] = -maxima[b++];
                v[12] = maxima[b++];
            }
            if (!row.fluxes.empty())
                UnpackBoundaryIntegrals(row.fluxes, sums.data() + a);
            for (size_t k = 0; k < row.bounds.size(); k += 2)
            {
                row.bounds[k] = -maxima[b + k];
                row.bounds[k + 1] = maxima[b + k + 1];
            }
        }
    }
}
