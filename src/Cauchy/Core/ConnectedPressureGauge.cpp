#include "ConnectedPressureGauge.hpp"
#include "PressureComponents.hpp"
#include "NumericalParticipants.hpp"
#ifdef DNDS_USE_CUDA
#    include "ResidentPressureProjection.hpp"
#endif
#include <set>
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/Runtime/Communication/SparseBatchExchange.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    namespace
    {
        using Key = std::pair<index, index>;
        /// Check a bijection between old and new components. Send only
        /// distinct local label pairs to a hash owner, including an entry
        /// for every old component so disappearance cannot be overlooked.
        void CheckCorrespondence(const DomainPlacement &placement, const std::set<std::array<index, 5>> &local)
        {
            const auto &context = placement.ControlContext();
            R::Array<index> keys(R::RowLayout::Dense(local.size(), 5));
            std::vector<std::vector<index>> targets(placement.Size());
            {
                auto write = keys.Write();
                index i = 0;
                for (const auto &row : local)
                {
                    const auto hash = uint64_t(row[1]) * 0x9e3779b97f4a7c15ULL + uint64_t(row[2]);
                    targets[hash % targets.size()].push_back(i);
                    for (int k = 0; k < 5; ++k)
                        write.View()(i, k) = row[k];
                    ++i;
                }
            }
            const auto batch = R::SparseBatchExchange::Build(context, keys.RowCount(), std::move(targets));
            const auto received = batch.Exchange(keys);
            context->LocalStage([&]
                                {
                std::map<std::array<index,3>,Key> links;
                const auto read=received.Read();
                for (index row=0;row<received.RowCount();++row)
                {
                    const auto v=read.View();
                    const std::array<index,3> id{v(row,0),v(row,1),v(row,2)};
                    const Key other{v(row,3),v(row,4)};
                    auto [it,added]=links.emplace(id,other);
                    if (!added && other.first>=0)
                    {
                        DNDS_check_throw_info(it->second.first<0 || it->second==other,"pressure component split or merge");
                        it->second=other;
                    }
                }
                for (const auto &entry:links)
                    DNDS_check_throw_info(entry.second.first>=0,"pressure component disappeared during reassembly"); });
        }

        struct Sum
        {
            real integral = 0, volume = 0;
            real lower = std::numeric_limits<real>::max(), upper = -std::numeric_limits<real>::max();
            void Add(real target)
            {
                lower = std::min(lower, target);
                upper = std::max(upper, target);
            }
        };

        // One request per local free component. A hash owner collects only
        // that component's contributing ranks. The reverse route sends the
        // reduction to the same participants, including non-anchor domains.
        class Reduction
        {
            std::shared_ptr<R::CommunicationContext> context;
            std::optional<R::RowTransferPlan> route;
            R::Array<real> local, incoming;
            std::optional<R::TransferBinding> gather, scatter;
            std::vector<index> slots;
            index count = 0, global = 0;

        public:
            Reduction(const DomainPlacement &placement, const std::vector<Key> &keys, const NumericalParticipants &participants,
                      bool checkTransfers)
                : context(placement.ControlContext())
            {
                const auto size = placement.Size();
                std::vector<std::vector<index>> targets(size);
                R::Array<index> ids(R::RowLayout::Dense(keys.size(), 2));
                {
                    auto write = ids.Write();
                    for (size_t i = 0; i < keys.size(); ++i)
                    {
                        const auto [d, cell] = keys[i];
                        uint64_t hash = (uint64_t(cell) ^ ((uint64_t(d) + 1) * 0x9e3779b97f4a7c15ULL));
                        hash = (hash ^ (hash >> 30)) * 0xbf58476d1ce4e5b9ULL;
                        hash = (hash ^ (hash >> 27)) * 0x94d049bb133111ebULL;
                        targets[participants.Owner(hash ^ (hash >> 31))].push_back(i);
                        write.View()(i, 0) = d;
                        write.View()(i, 1) = cell;
                    }
                }
                auto batch = R::SparseBatchExchange::Build(context, ids.RowCount(), std::move(targets));
                auto received = batch.Exchange(ids);
                auto read = received.Read();
                std::map<Key, index> owners;
                for (index i = 0; i < received.RowCount(); ++i)
                {
                    const Key key{read.View()(i, 0), read.View()(i, 1)};
                    slots.push_back(owners.emplace(key, index(owners.size())).first->second);
                }
                count = index(owners.size());
                global = MPI::AllreduceValue<MPI::Reduction::Sum>(count, placement.Control());
                if (global > 1 || (participants.UsesCUDA() && global))
                    route = batch.Route();
                if (global > 1)
                {
                    // The component map fixes both extents. Bind once for
                    // stage projection and setup/restart target checks.
                    context->LocalStage([&]
                                        {
                        local = R::Array<real>(R::RowLayout::Dense(keys.size(), 4));
                        incoming = R::Array<real>(R::RowLayout::Dense(slots.size(), 4)); });
                    R::TransferOptions options;
                    options.preflight = checkTransfers ? R::TransferPreflight::Collective : R::TransferPreflight::AbortOnFailure;
                    options.channel = "pressure-component-gather";
                    gather.emplace(R::PayloadPlan(*route, local.Layout(), incoming.Layout(), R::ElementSchema::For<real>())
                                       .Bind(local, incoming, R::TransferTransport::Direct, options));
                    options.channel = "pressure-component-scatter";
                    scatter.emplace(R::PayloadPlan(route->Reverse(), incoming.Layout(), local.Layout(), R::ElementSchema::For<real>())
                                        .Bind(incoming, local, R::TransferTransport::Direct, options));
                }
            }
            bool Empty() const { return global == 0; }
#ifdef DNDS_USE_CUDA
            std::shared_ptr<ResidentPressureProjection> Place(const NumericalParticipants &participants, R::Device device, std::shared_ptr<RankExecution> rank) const
            {
                if (!participants.UsesCUDA() || Empty())
                    return {};
                const auto payload = participants.Compact(*route);
                if (!payload)
                    return {};
                return std::make_shared<ResidentPressureProjection>(device, participants, *payload, slots, count, std::move(rank));
            }
#endif
            void Apply(std::vector<Sum> &values, bool checkTargets)
            {
                if (!global)
                    return;
                if (global == 1)
                {
                    Sum s = values.empty() ? Sum{} : values.front();
                    real pair[]{s.integral, s.volume};
                    MPI_Allreduce(MPI_IN_PLACE, pair, 2, MPI_DOUBLE, MPI_SUM, context->Communicator());
                    s.integral = pair[0];
                    s.volume = pair[1];
                    if (checkTargets)
                    {
                        real bounds[]{s.lower, -s.upper};
                        MPI_Allreduce(MPI_IN_PLACE, bounds, 2, MPI_DOUBLE, MPI_MIN, context->Communicator());
                        s.lower = bounds[0];
                        s.upper = -bounds[1];
                    }
                    if (!values.empty())
                        values.front() = s;
                    return;
                }
                DNDS_check_throw_info(index(values.size()) == local.RowCount(), "pressure component count changed");
                const auto pack = [](auto view, index i, const Sum &s)
                {
                    view(i, 0) = s.integral;
                    view(i, 1) = s.volume;
                    view(i, 2) = s.lower;
                    view(i, 3) = s.upper;
                };
                {
                    auto write = local.Write();
                    for (size_t i = 0; i < values.size(); ++i)
                        pack(write.View(), i, values[i]);
                }
                gather->Begin().Wait();
                std::vector<Sum> sums(count);
                {
                    auto read = incoming.Read();
                    const auto v = read.View();
                    for (size_t i = 0; i < slots.size(); ++i)
                    {
                        auto &s = sums[slots[i]];
                        s.integral += v(i, 0);
                        s.volume += v(i, 1);
                        s.lower = std::min(s.lower, v(i, 2));
                        s.upper = std::max(s.upper, v(i, 3));
                    }
                }
                {
                    auto write = incoming.Write();
                    for (size_t i = 0; i < slots.size(); ++i)
                        pack(write.View(), i, sums[slots[i]]);
                }
                scatter->Begin().Wait();
                auto read = local.Read();
                const auto v = read.View();
                for (size_t i = 0; i < values.size(); ++i)
                    values[i] = {v(i, 0), v(i, 1), v(i, 2), v(i, 3)};
            }
        };

        void Offset(EquationDofs &state, const std::vector<index> &slots, const std::vector<real> &delta)
        {
            if (slots.empty())
                return;
            const auto flow = state.LocateBlock("flow");
            auto write = state.PhysicalField(flow.physicalField).Owned().Write();
            const auto values = write.View<R::UniformTableRows>();
            DNDS_check_throw_info(values.RowCount() == index(slots.size()), "pressure publication changed row order");
            for (size_t row = 0; row < slots.size(); ++row)
                if (slots[row] >= 0)
                    values(row, flow.firstComponent + 3) += delta[slots[row]];
        }

        real Decode(index bits)
        {
            static_assert(sizeof(real) == sizeof(index));
            real result;
            std::memcpy(&result, &bits, sizeof(result));
            return result;
        }
    }

    struct ConnectedPressureGauge::Data
    {
        struct Local
        {
            OptionalRef<Domain> domain;
            std::vector<index> cells, centers, points;
#ifdef DNDS_USE_CUDA
            R::Array<index> cellKeys, centerKeys, pointKeys, referenceKeys;
#endif
        };
        DomainPlacement placement;
        std::vector<Local> local;
        std::vector<Key> keys;
        std::vector<std::optional<real>> configured;
        std::vector<real> targets;
        std::shared_ptr<Reduction> reduce;
        bool nccl, checkTransfers;
        bool cuda = false;
#ifdef DNDS_USE_CUDA
        std::shared_ptr<ResidentPressureProjection> resident;
        R::Array<real> deviceTargets;
#endif
        Data(const DomainPlacement &p, const std::vector<std::unique_ptr<Domain>> &domains,
             std::vector<std::optional<real>> requested, bool useNCCL, bool checked)
            : placement(p), local(domains.size()), configured(std::move(requested)), nccl(useNCCL), checkTransfers(checked)
        {
            std::optional<R::Device> device;
            std::map<Key, index> slots;
            for (auto d : placement.LocalDomains())
            {
                auto &domain = *domains[d];
                device = domain.Discretization().Device();
                if (!domain._state.pressureComponents)
                    continue;
                auto &map = local[d];
                map.domain.Emplace(domain);
                auto input = domain._state.pressureComponents->Read();
                const auto rows = input.View();
                map.cells.assign(rows.RowCount(), -1);
                for (index cell = 0; cell < rows.RowCount(); ++cell)
                {
                    if (rows(cell, 0) < 0 || rows(cell, 2))
                        continue;
                    const Key key{rows(cell, 0), rows(cell, 1)};
                    auto [slot, added] = slots.emplace(key, index(keys.size()));
                    if (added)
                    {
                        keys.push_back(key);
                        targets.push_back(Decode(rows(cell, 3)));
                    }
                    map.cells[cell] = slot->second;
                }
                const auto packet = [&](const auto &points, auto &indices)
                {
                    for (const auto &point : points)
                        indices.push_back(point.interface ? map.cells.at(point.cell) : -1);
                };
                if (domain.Discretization().HasInterfaces())
                {
                    packet(domain.Discretization().BoundaryFaces(), map.centers);
                    packet(domain.Discretization().BoundaryPoints(), map.points);
                }
            }
            NumericalParticipants participants(placement.ControlContext()->WithPreflight(checkTransfers), device, nccl);
            cuda = participants.UsesCUDA();
            reduce = std::make_shared<Reduction>(placement, keys, participants, checkTransfers);
#ifdef DNDS_USE_CUDA
            resident = reduce->Place(participants, device.value_or(R::Device::Host()), device ? domains.at(placement.LocalDomains().front())->_execution.Context().Rank() : nullptr);
            if (resident)
            {
                deviceTargets = resident->Upload(targets);
                for (auto d : placement.LocalDomains())
                {
                    auto &map = local[d];
                    if (!map.domain)
                        continue;
                    auto reference = map.cells;
                    for (auto &slot : reference)
                        if (slot >= 0 && keys[slot].first != d)
                            slot = -1;
                    map.cellKeys = resident->Upload(map.cells);
                    map.referenceKeys = resident->Upload(reference);
                    map.centerKeys = resident->Upload(map.centers);
                    map.pointKeys = resident->Upload(map.points);
                }
            }
#endif
        }
    };

    ConnectedPressureGauge::ConnectedPressureGauge(const SimulationConfig &config, const DomainPlacement &placement,
                                                   const std::vector<std::unique_ptr<Domain>> &domains, const std::vector<InterfaceDonorRow> &samples, OptionalRef<const ConnectedPressureGauge> previous)
    {
        std::vector<std::optional<real>> requested;
        bool enabled = false;
        for (const auto &domain : config.Domains())
        {
            enabled |= domain.settings.connectedPressure;
            requested.push_back(domain.settings.equation.acmPressureMean);
        }
        if (!enabled)
            return;
        const auto membership = Pressure::Resolve(config, placement, domains, samples);
        const bool transferred = previous && previous->Enabled();
        std::set<std::array<index, 5>> pairs;
        placement.ControlContext()->LocalStage([&]
                                               {
        for (auto d : placement.LocalDomains())
        {
            if (!config.Domains()[d].settings.connectedPressure)
                continue;
            const auto &rows = membership[d];
            auto incoming=std::move(domains[d]->_state.pressureComponents);
            std::optional<R::Array<index>::ReadLease> prior;
            if (transferred)
            {
                DNDS_check_throw_info(incoming && incoming->RowCount()==index(rows.size()),"missing old pressure labels");
                prior.emplace(incoming->Read());
                const auto originals=previous->_data->local[d].domain->_state.pressureComponents->Read();
                for (index i=0;i<originals.View().RowCount();++i)
                    if (originals.View()(i,0)>=0)
                        pairs.insert({0,originals.View()(i,0),originals.View()(i,1),-1,-1});
            }
            auto &table = domains[d]->_state.pressureComponents.emplace(R::RowLayout::Dense(rows.size(), 4));
            auto write = table.Write();
            for (size_t i = 0; i < rows.size(); ++i)
            {
                write.View()(i, 0) = rows[i].domain;
                write.View()(i, 1) = rows[i].cell;
                write.View()(i, 2) = rows[i].referenced;
                write.View()(i, 3) = 0;
                if (prior && rows[i].domain>=0)
                {
                    const auto old=prior->View();
                    DNDS_check_throw_info(old(i,0)>=0 && old(i,2)==index(rows[i].referenced),
                                          "lost pressure component or changed physical reference");
                    pairs.insert({0,old(i,0),old(i,1),rows[i].domain,rows[i].cell});
                    pairs.insert({1,rows[i].domain,rows[i].cell,old(i,0),old(i,1)});
                    write.View()(i,3)=old(i,3);
                }
            }
        } });
        if (transferred)
            CheckCorrespondence(placement, pairs);
        _data = std::make_shared<Data>(placement, domains, std::move(requested),
                                       config.Domains().front().settings.execution.communication == "nccl", config.CheckTransferBatches());
        Project(transferred ? Phase::Transferred : Phase::Initial, 0);
    }

    void ConnectedPressureGauge::ValidateStage(const SimulationConfig &config,
                                               const std::vector<std::unique_ptr<Domain>> &domains,
                                               const std::vector<InterfaceDonorRow> &rows) const
    {
        if (!_data)
            return;
        const auto &placement = _data->placement;
        const auto membership = Pressure::Resolve(config, placement, domains, rows);
        MPI::LocalStage(MPIInfo(placement.Control()), [&]
                        {
            for (auto d : placement.LocalDomains())
            {
                if (!domains[d]->_state.pressureComponents)
                    continue;
                const auto prior = domains[d]->_state.pressureComponents->Read();
                const auto &current = membership.at(d);
                DNDS_check_throw_info(prior.View().RowCount() == index(current.size()), "stage changed pressure row count");
                for (index row = 0; row < index(current.size()); ++row)
                    DNDS_check_throw_info(prior.View()(row, 0) == current[row].domain &&
                                          prior.View()(row, 1) == current[row].cell &&
                                          prior.View()(row, 2) == current[row].referenced,
                                          "stage donor switch changed the admitted pressure component");
            } });
    }

    std::unique_ptr<ConnectedPressureGauge> ConnectedPressureGauge::Rebound(const std::vector<std::unique_ptr<Domain>> &domains) const
    {
        auto next = std::unique_ptr<ConnectedPressureGauge>(new ConnectedPressureGauge());
        if (_data)
            next->_data = std::make_shared<Data>(_data->placement, domains, _data->configured, _data->nccl, _data->checkTransfers);
        return next;
    }

    std::unique_ptr<ConnectedPressureGauge> ConnectedPressureGauge::PrepareRestart(Candidates &candidates, bool resume) const
    {
        auto next = std::unique_ptr<ConnectedPressureGauge>(new ConnectedPressureGauge());
        if (_data)
        {
            next->_data = std::make_shared<Data>(*_data);
            next->Project(resume ? Phase::Resume : Phase::Means, 0, std::ref(candidates));
        }
        return next;
    }

    void ConnectedPressureGauge::Project(Phase phase, int stage, OptionalRef<Candidates> candidates)
    {
        if (!_data || _data->reduce->Empty())
            return;
        auto &data = *_data;
        const auto state = [&](Domain &domain) -> EquationDofs &
        {
            if (phase == Phase::Stage)
                return domain._state.timeStepper->GroupState(*domain._state.stageGroup, domain._state.trial, stage);
            return phase == Phase::Initial || phase == Phase::Transferred ? domain._state.accepted : domain._state.trial;
        };
        const auto records = [&](index d) -> R::Array<index> &
        {
            if (candidates)
                return (*candidates)[d]->PressureComponents();
            return *data.local[d].domain->_state.pressureComponents;
        };
        const bool restoreTarget = phase == Phase::Resume || phase == Phase::Transferred;
        const bool seed = phase != Phase::Stage && phase != Phase::Probe;
        std::vector<Sum> sums(!data.cuda || seed ? data.keys.size() : 0);
        std::vector<real> delta(sums.size());
#ifdef DNDS_USE_CUDA
        if (data.resident)
            data.resident->Clear();
#endif
        for (auto d : data.placement.LocalDomains())
        {
            const auto &map = data.local[d];
            if (!map.domain)
                continue;
            auto &domain = *map.domain;
#ifdef DNDS_USE_CUDA
            if (data.resident)
            {
                data.resident->Accumulate(domain.Discretization().Metrics(), state(domain), map.referenceKeys,
                                          domain._execution.ComputeStream());
                if (restoreTarget)
                {
                    const auto archive = records(d).Read();
                    for (size_t row = 0; row < map.cells.size(); ++row)
                        if (map.cells[row] >= 0)
                            sums[map.cells[row]].Add(Decode(archive.View()(row, 3)));
                }
                continue;
            }
#endif
            domain._execution.Synchronize();
            auto &field = state(domain);
            const auto flow = field.LocateBlock("flow");
            const auto values = field.PhysicalField(flow.physicalField).Owned().Read();
            const auto means = values.View<R::UniformTableRows>();
            const auto geometry = domain.Discretization().Metrics().AcquireRead();
            std::optional<R::Array<index>::ReadLease> archive;
            if (restoreTarget)
                archive.emplace(records(d).Read());
            geometry.VisitCells([&](auto cells)
                                {
                for (size_t row=0;row<map.cells.size();++row)
                {
                    const auto slot=map.cells[row];
                    if (slot<0) continue;
                    if (archive) sums[slot].Add(Decode(archive->View()(row,3)));
                    if (data.keys[slot].first!=d) continue;
                    const real volume=cells.GetCellVol(row);
                    sums[slot].integral+=volume*means(row,flow.firstComponent+3);
                    sums[slot].volume+=volume;
                } });
        }
        if (!data.cuda || seed)
        {
#ifdef DNDS_USE_CUDA
            if (data.resident)
            {
                const auto initial = data.resident->InitialSums();
                const auto read = initial.Read();
                for (size_t i = 0; i < sums.size(); ++i)
                {
                    sums[i].integral = read.View()(i, 0);
                    sums[i].volume = read.View()(i, 1);
                }
            }
#endif
            data.reduce->Apply(sums, restoreTarget);
            data.placement.ControlContext()->LocalStage([&]
                                                        {
            for (size_t i=0;i<sums.size();++i)
            {
                const auto &s=sums[i];
                DNDS_check_throw_info(s.volume>0 && std::isfinite(s.integral),"empty or invalid component pressure integral");
                const real mean=s.integral/s.volume;
                const auto requested=data.configured[data.keys[i].first];
                if (restoreTarget)
                {
                    DNDS_check_throw_info(s.lower==s.upper && std::isfinite(s.lower) && (!requested || *requested==s.lower),
                                          "inconsistent checkpoint pressure component target");
                    data.targets[i]=s.lower;
                }
                else if (phase!=Phase::Stage && phase!=Phase::Probe) data.targets[i]=requested.value_or(mean);
                delta[i]=data.targets[i]-mean;
                DNDS_check_throw_info(std::isfinite(delta[i]),"invalid component pressure shift");
            } });
#ifdef DNDS_USE_CUDA
            if (data.resident)
                data.deviceTargets = data.resident->Upload(data.targets);
#endif
        }
        if (phase == Phase::Resume)
            return;
#ifdef DNDS_USE_CUDA
        if (data.cuda)
        {
            std::exception_ptr failure;
            if (data.resident)
                try
                {
                    data.resident->Exchange();
                }
                catch (...)
                {
                    MPI::AbortIfSolverFailure("resident pressure exchange failed");
                    failure = std::current_exception();
                }
            // Rejoin control-only ranks after the two payload rounds.
            data.placement.ControlContext()->LocalStage([&]
                                                        {
                if (failure) std::rethrow_exception(failure);
                if (data.resident)
                    data.resident->Compute(data.deviceTargets); });
        }
#endif
        for (auto d : data.placement.LocalDomains())
        {
            const auto &map = data.local[d];
            if (!map.domain)
                continue;
            auto &domain = *map.domain;
            if (phase != Phase::Stage && phase != Phase::Probe)
            {
                auto write = records(d).Write();
                for (size_t row = 0; row < map.cells.size(); ++row)
                    if (map.cells[row] >= 0)
                    {
                        const real target = data.targets[map.cells[row]];
                        std::memcpy(&write.View()(row, 3), &target, sizeof(target));
                    }
            }
            // After the common pressure reduction, even an empty shard
            // must apply the local packet and update its publication epoch.
            auto &engine = domain._execution.Engine();
            const auto &lane = domain._execution.ComputeStream();
            const auto apply = [&](EquationDofs &field, const std::vector<index> Data::Local::*member)
            {
#ifdef DNDS_USE_CUDA
                if (data.resident)
                {
                    const auto &slots = member == &Data::Local::cells ? map.cellKeys : member == &Data::Local::centers ? map.centerKeys
                                                                                                                       : map.pointKeys;
                    return data.resident->Offset(field, slots, engine, lane);
                }
#endif
                Offset(field, map.*member, delta);
            };
            apply(state(domain), &Data::Local::cells);
            if (phase == Phase::Initial || phase == Phase::Transferred)
                apply(domain._state.trial, &Data::Local::cells);
            if (phase != Phase::Stage || !domain.Discretization().HasInterfaces())
                continue;
            const auto &fv = domain.Discretization();
            const auto &packets = *domain._execution.interfaces;
            const auto &old = domain._state.stageGroup->coupledStages == 2 ? packets.coupled.at(stage) : packets.active;
            DNDS_check_throw_info(old, "missing stage packet during pressure projection");
            auto next = fv.CopyBoundaryRows(*old, engine, lane);
            if (!data.cuda)
                lane.Record().WaitHost();
            apply(next.FaceCenterValues(), &Data::Local::centers);
            apply(next.QuadratureValues(), &Data::Local::points);
            fv.PublishBoundaryInputs(next, old->Time(), old->Epoch(), old->InterfaceSources(), lane);
            domain.BindInterfaceInputs(next, stage);
        }
    }
}
