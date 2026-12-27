#include "Cauchy/Core/DomainInitialization.hpp"
#include "Cauchy/IO/TemporalStatistics.hpp"
#include "Geom/Setup/MeshGroup.hpp"
#include "Geom/Setup/PartitionOrder.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include "Cauchy/Core/FieldMigration.hpp"
#include "Cauchy/Discretization/BoundaryMigration.hpp"
#include "Cauchy/Interface/InterfaceCoupling.hpp"

namespace DNDS::Cauchy
{
    Domain::Domain(MigrationTag, const Domain &source, FiniteVolume spatial,
                   Diagnostics::SetupProgress progress)
        : _problem(source._problem.name, source._problem.equation, std::move(spatial)),
          _state(FieldMigration(_problem.finiteVolume).Allocate(source._state.accepted),
                 FieldMigration(_problem.finiteVolume).Allocate(source._state.trial),
                 FieldMigration(_problem.finiteVolume).Allocate(source._state.residual),
                 FieldMigration(_problem.finiteVolume).Allocate(source._state.initial)),
          _execution(_problem, _state, source._problem.finiteVolume.Settings().execution,
                     source._execution.ChemicalWorkers(), progress, true, source._execution.Context().Rank()),
          _timeSettings(source._timeSettings)
    {
        const FieldMigration fields(_problem.finiteVolume);
        _fluxMeanEpochs.resize(_state.accepted.PhysicalFieldNumber());
        _lastImplicit = source._lastImplicit;
        _progressObserver = source._progressObserver;
        _stateBoundsHistoryInterval = source._stateBoundsHistoryInterval;
        _boundaryFluxHistoryInterval = source._boundaryFluxHistoryInterval;
        _boundaryFluxZones = source._boundaryFluxZones;
        _reportReconstructionPositivity = source._reportReconstructionPositivity;
        _quiescentObserver = source._quiescentObserver;
        _lastCoupledIterations = source._lastCoupledIterations;
        _lastCoupledTargetRatio = source._lastCoupledTargetRatio;
        _coupledAlgebraicRateRMS = source._coupledAlgebraicRateRMS;
        _timePP = source._timePP;
        _timeCompressionPower = source._timeCompressionPower;
        _lastFallbacks = source._lastFallbacks;
        _positivity = source._positivity;
        _sourceStrang = source._sourceStrang;
        _reactorControls = source._reactorControls;
        _lastAlpha = source._lastAlpha;
        _lastBeta = source._lastBeta;
        _lastAlphaCells = source._lastAlphaCells;
        _lastBetaCells = source._lastBetaCells;
        _lastCharacteristicFallbacks = source._lastCharacteristicFallbacks;
        _state.restoreReconstruction = source._state.restoreReconstruction;
        _state.exactReconstructionRollback = source._state.exactReconstructionRollback;
        _state.epoch = source._state.epoch;
        _state.trialEpoch = source._state.trialEpoch;
        _state.nextTrial = source._state.nextTrial;
        _state.time = source._state.time;
        _state.trialTime = source._state.trialTime;
        _state.trialDt = source._state.trialDt;
        _state.lastAcceptedDt = source._state.lastAcceptedDt;
        _state.progressTime = source._state.progressTime;
        _state.trialReady = source._state.trialReady;
        _state.separateInitial = source._state.separateInitial;
        if (source._stepClaim)
            _stepClaim = _trialSlot.Acquire();
        _state.coordinatedStage = source._state.coordinatedStage;
        _state.coordinatedPrepared = source._state.coordinatedPrepared;
        _state.internalResume = source._state.coordinatedPrepared || source._state.internalResume;
        if (source._state.pressureComponents)
            _state.pressureComponents.emplace(Runtime::RowLayout::Dense(_problem.finiteVolume.Metrics().NumCell(), 4));
        if (source._state.pressureGauge)
            _state.pressureGauge = std::make_shared<real>(*source._state.pressureGauge);
        *_state.coupledNonlinear = *source._state.coupledNonlinear;
        _problem.admissibility.emplace(_problem.finiteVolume.PrepareAdmissibility(_execution.ChemicalWorkers()));
        if (source._state.reconstructionBackup)
        {
            _state.reconstructionBackup.emplace(fields.Allocate(*source._state.reconstructionBackup));
            _state.reconstructionBackup->Fields().SetName(_problem.name + "/reconstructionBackup", DNDS_ALLOCATION_SITE());
        }
        if (source._state.limitedVRBackup)
        {
            const auto layout = source._state.limitedVRBackup->Layout().WithRowCount(_problem.finiteVolume.Metrics().NumCell());
            _state.limitedVRBackup.emplace(layout, _problem.finiteVolume.Device());
            _state.limitedVRBackup->SetName(_problem.name + "/limitedVRBackup", DNDS_ALLOCATION_SITE());
        }
        _state.accepted.Fields().SetName(_problem.name + "/accepted", DNDS_ALLOCATION_SITE());
        _state.trial.Fields().SetName(_problem.name + "/trial", DNDS_ALLOCATION_SITE());
        _state.initial.Fields().SetName(_problem.name + "/initial", DNDS_ALLOCATION_SITE());
        _state.residual.Fields().SetName(_problem.name + "/residual", DNDS_ALLOCATION_SITE());
    }

    namespace
    {
        struct StatisticsInput
        {
            const TemporalStatistics &source;
            TemporalStatistics &destination;
            const Runtime::RowTransferPlan &route;
        };

        /// One ragged record per owned parent. Reuse the cell permutation
        /// and preserve peer order even when the material boundary moved.
        struct StatisticsRows : Geom::Setup::MeshMember
        {
            const StatisticsInput &input;
            std::tuple<std::vector<Geom::Setup::PartitionColumn<real>>> payloads;
            Geom::Setup::PartitionOrder order;
            std::pair<Json, Runtime::Array<real>> archive;
            Runtime::Array<real> received;
            explicit StatisticsRows(const StatisticsInput &input)
                : MeshMember(MPIInfo(input.route.Communicator())), input(input), archive(input.source.Archive()) {}
            /// Normalization clocks and policy must travel with the same
            /// meaning on every member, even a rank gaining its first row.
            DNDS_LOCAL_OPERATOR std::string Describe() const { return "Cauchy/statistics/v1/" + archive.first.dump(); }
            DNDS_LOCAL_OPERATOR void Prepare()
            {
                order.Assign(input.route, true);
                std::get<0>(payloads).push_back(order.Column(archive.second, received));
            }
            DNDS_LOCAL_OPERATOR void Finish() { input.destination.RestoreLocal(archive.first, received); }
        };
    }

    void DomainInitialization::Migrate(const std::shared_ptr<Runtime::CommunicationContext> &control, RankExecution &rank,
                                       const std::vector<std::unique_ptr<Domain>> &sources,
                                       std::vector<std::unique_ptr<Domain>> &candidates,
                                       const std::vector<OptionalRef<CFV::DerivedDataTransfer>> &transfers,
                                       OptionalRef<const InterfaceCoupling> oldInterfaces, OptionalRef<InterfaceCoupling> newInterfaces)
    {
        const MPIInfo mpi(control->Communicator());
        const size_t count = sources.size();
        std::vector<Input> local;
        std::vector<std::optional<DomainSettings>> settings;
        std::optional<FieldMigrationBatch> fields;
        MPI::LocalStage(mpi, [&]
                        {
            DNDS_check_throw_info(candidates.size() == count && transfers.size() == count &&
                                  bool(oldInterfaces) == bool(newInterfaces),
                                  "inconsistent domain migration slots");
            settings.resize(count);
            fields.emplace(*control, rank, count);
            for (size_t slot = 0; slot < count; ++slot)
            {
                DNDS_check_throw_info(bool(sources[slot]) == bool(candidates[slot]) && bool(sources[slot]) == bool(transfers[slot]),
                                      "inconsistent domain migration membership");
                if (!sources[slot])
                    continue;
                const auto &source = *sources[slot];
                auto &domain = *candidates[slot];
                auto &transfer = *transfers[slot];
                const auto &fv = domain.Discretization();
                local.push_back({slot, domain, {}, nullptr});
                settings[slot].emplace(fv.Settings()).implicit = source._implicitControls;
                const auto &old = source._state;
                auto &state = domain._state;
                fields->Add(slot, fv, transfer, state.accepted, old.accepted);
                fields->Add(slot, fv, transfer, state.trial, old.trial);
                if (old.pressureComponents)
                    fields->Add(slot, fv, transfer, *state.pressureComponents, *old.pressureComponents,
                                domain._problem.name + "/pressureComponents");
                if (old.reconstructionBackup)
                    fields->Add(slot, fv, transfer, *state.reconstructionBackup, *old.reconstructionBackup);
                if (old.limitedVRBackup)
                    fields->Add(slot, fv, transfer, *state.limitedVRBackup, *old.limitedVRBackup,
                                domain._problem.name + "/limitedVRBackup");
                if (!old.timeStepper && old.coordinatedPrepared)
                    fields->Add(slot, fv, transfer, state.initial, old.initial);
            } }, "domain field migration preparation failed on another rank");
        fields->Execute();
        fields.reset();

        // Both spatial bindings and the implicit midpoint seed require a
        // valid trial on the destination, including its new ghost suffix.
        BindSpatial(mpi, local, count);
        BindImplicit(control, rank, local, count, std::cref(settings));
        settings.clear();

        std::vector<std::optional<EquationTimeStepper::PendingTransfer>> history;
        MPI::LocalStage(mpi, [&]
                        {
            // Retire queued DITR initialization before overwriting the same
            // midpoint storage with its live state from the previous mesh.
            rank.Engine().Synchronize();
            history.resize(count);
            fields.emplace(*control, rank, count);
            for (const auto &input : local)
            {
                const auto slot = input.slot;
                auto &domain = input.domain;
                const auto &source = *sources[slot];
                const auto &fv = domain.Discretization();
                auto &transfer = *transfers[slot];
                domain.PublishImplicitSettings(source._implicitControls);
                auto &state = domain._state;
                const auto &old = source._state;
                fv.CollectReconstructionTransfer(*fields, slot, *state.reconstruction, *old.reconstruction, transfer);
                DNDS_check_throw_info(bool(state.timeStepper) == bool(old.timeStepper), "migration changed the time method");
                if (state.timeStepper)
                {
                    const auto collect = [&](EquationDofs &target, const EquationDofs &prior)
                    { fields->Add(slot, fv, transfer, target, prior); };
                    history[slot].emplace(state.timeStepper->CollectTransfer(*old.timeStepper, state.trial, collect,
                                                                            source._execution.implicit->State().terminal));
                }
                for (size_t stage = 0; stage < source._execution.coupledSourceDerivative.size(); ++stage)
                {
                    const auto &prior = source._execution.coupledSourceDerivative[stage];
                    auto &target = domain._execution.coupledSourceDerivative[stage];
                    DNDS_check_throw_info(bool(target) == bool(prior), "migration changed paired stage source derivative storage");
                    if (prior)
                        fields->Add(slot, fv, transfer, *target, *prior, domain._problem.name + "/stageSourceDerivative" + std::to_string(stage));
                }
                if (source._coupledMiddle && old.stageGroup)
                {
                    DNDS_check_throw_info(domain._coupledMiddle, "migration lost its coupled midpoint");
                    fv.CollectReconstructionTransfer(*fields, slot, *domain._coupledMiddle->state, *source._coupledMiddle->state, transfer);
                }
            } }, "time history migration preparation failed on another rank");
        fields->Execute();
        fields.reset();

        MPI::LocalStage(mpi, [&]
                        {
            for (const auto &input : local)
            {
                const auto slot = input.slot;
                auto &domain = input.domain;
                const auto &source = *sources[slot];
                const auto &fv = domain.Discretization();
                auto &state = domain._state;
                fv.PublishReconstructionTransfer(*state.reconstruction, *source._state.reconstruction);
                if (history[slot])
                {
                    history[slot]->Publish();
                    if (source._state.stageGroup)
                        state.stageGroup.emplace(state.timeStepper->ActiveGroup());
                    const auto &cursor = source._execution.implicit->State();
                    if (cursor.iteration >= 0 && !cursor.residual.empty())
                        domain._execution.implicit->RestoreState(cursor);
                }
                if (source._coupledMiddle && state.stageGroup)
                {
                    CheckStage(domain);
                    fv.PublishReconstructionTransfer(*domain._coupledMiddle->state, *source._coupledMiddle->state);
                    domain._execution.coupledPreparedTrial = source._execution.coupledPreparedTrial;
                }
            } }, "migrated time group publication failed on another rank");

        // A packet can be retained by more than one consumer. Deduplicate
        // only aliases shared on every rank in this receiver group. A rank
        // without receiver rows still declares every logical publication.
        using Packet = std::optional<BoundaryInputs>;
        constexpr size_t roles = Detail::boundaryRoles;
        std::optional<InterfaceCoupling::MigrationHistory> retained;
        struct PacketGroup
        {
            std::array<OptionalRef<Packet>, roles> targets{};
            Detail::BoundaryPacketRoles indices{};
            std::vector<BoundaryInputs> unique;
        };
        std::vector<PacketGroup> packets;
        std::vector<int> flags;
        constexpr int absent = 1, present = 2;
        MPI::LocalStage(mpi, [&]
                        {
            if (oldInterfaces)
                retained.emplace(oldInterfaces->CaptureHistory());
            packets.resize(count);
            DNDS_check_throw_info(count <= size_t(std::numeric_limits<int>::max()) / roles, "too many boundary migration roles");
            flags.resize(count * roles);
            for (const auto &input : local)
            {
                const auto slot = input.slot;
                auto &next = *input.domain._execution.interfaces;
                next = *sources[slot]->_execution.interfaces;
                auto &rows = packets[slot].targets;
                rows[0].Emplace(next.active);
                rows[1].Emplace(next.coupled[0]);
                rows[2].Emplace(next.coupled[1]);
                if (retained)
                {
                    rows[3].Emplace(retained->incoming.at(slot));
                    rows[4].Emplace(retained->accepted.at(slot));
                }
                for (size_t i = 0; i < roles; ++i)
                {
                    auto &bits = flags[slot * roles + i];
                    if (!rows[i] || !*rows[i])
                    {
                        bits = absent;
                        continue;
                    }
                    DNDS_check_throw_info((*rows[i])->IsPublished(), "unpublished active interface packet");
                    bits = present;
                    for (size_t j = 0; j < i; ++j)
                        if (!rows[j] || !*rows[j] || !(**rows[i]).SamePublication(**rows[j]))
                            bits |= 1 << (2 + j);
                }
            } }, "invalid interface migration inventory on another rank");
        MPI::AllreduceInPlace<MPI::Reduction::BitOr>(MPI::ContiguousView<int>{flags.data(), flags.size()}, mpi.comm);
        for (const auto bits : flags)
            DNDS_check_throw_info((bits & (absent | present)) != (absent | present), "inconsistent receiver packet inventory");

        // flags is already global. Nonmembers must join the same agreement
        // even when no packet is retained anywhere on their own rank.
        std::vector<std::optional<Detail::BoundaryPacketGroup>> groups;
        MPI::LocalStage(mpi, [&]
                        {
            if (std::any_of(flags.begin(), flags.end(), [](int bits) { return bits & present; }))
                groups.resize(count);
            for (const auto &input : local)
            {
                auto &group = packets[input.slot];
                group.indices.fill(Detail::noPacket);
                for (size_t i = 0; i < roles; ++i)
                {
                    const auto bits = flags[input.slot * roles + i];
                    if (!(bits & present))
                        continue;
                    size_t j = 0;
                    while (j < i && (bits & (1 << (2 + j))))
                        ++j;
                    group.indices[i] = j < i ? group.indices[j] : group.unique.size();
                    if (j == i)
                        group.unique.push_back(**group.targets[i]);
                }
                if (!group.unique.empty())
                    groups[input.slot].emplace(Detail::BoundaryPacketGroup{
                        input.domain.Discretization(), sources[input.slot]->Discretization(), group.unique,
                        *transfers[input.slot], input.domain.ChemicalWorkers(), std::cref(group.indices), {}});
            } }, "interface migration allocation failed on another rank");
        if (!groups.empty())
            Detail::BoundaryPacketGroup::Transfer(control, groups);

        MPI::LocalStage(mpi, [&]
                        {
            for (size_t slot = 0; slot < groups.size(); ++slot)
                if (groups[slot])
                    for (size_t i = 0; i < roles; ++i)
                        if (flags[slot * roles + i] & present)
                            *packets[slot].targets[i] = groups[slot]->moved.at(packets[slot].indices[i]);
            if (newInterfaces)
                newInterfaces->PublishHistory(std::move(*retained));
            for (const auto &input : local)
            {
                auto &domain = input.domain;
                const auto &inputs = *domain._execution.interfaces;
                if (inputs.active)
                    domain.BindInterfaceInputs(*inputs.active, -1);
                if (domain._coupledMiddle && domain._coupledMiddle->bindBoundary && inputs.coupled[0])
                    domain._coupledMiddle->bindBoundary(*inputs.coupled[0]);
            } }, "migrated interface binding failed on another rank");
        // One common migration phase even when some ranks own no recorder.
        if (!BindStatistics(mpi, local))
            return;
        std::vector<std::optional<StatisticsInput>> statistics;
        MPI::LocalStage(mpi, [&]
                        {
            statistics.resize(count);
            for (const auto &input : local)
            {
                const auto &old = sources[input.slot]->_statistics;
                auto &next = input.domain._statistics;
                DNDS_check_throw_info(bool(old) == bool(next), "statistics policy changed during migration");
                if (old)
                    statistics[input.slot].emplace(StatisticsInput{*old, *next, transfers[input.slot]->Cells()});
            } });
        Geom::Setup::MeshGroup<StatisticsRows> batch(mpi, control, statistics);
        using Move = Geom::Setup::MeshPhase<&StatisticsRows::Prepare, Geom::Setup::PayloadRound<real>, &StatisticsRows::Finish>;
        Geom::Setup::RunMeshPhases<Move>(batch);
    }
}
