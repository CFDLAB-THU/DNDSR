#include "Cauchy/IO/TemporalStatistics.hpp"
#include "Cauchy/Core/Domain.hpp"
#include "Cauchy/Core/FieldMigration.hpp"

namespace DNDS::Cauchy
{
    std::unique_ptr<Domain> Domain::PrepareRedistribution(CFV::DerivedDataTransfer &transfer, BoundaryMigrationCache &packets, Diagnostics::SetupProgress progress) const
    {
        _execution.Synchronize();
        const auto context = _execution.ComputeStream().Context();
        auto spatial = _problem.finiteVolume.Redistribute(transfer,
                                                          _problem.finiteVolume.Settings().execution.redistributionSetup, context, progress);
        return std::unique_ptr<Domain>(new Domain(MigrationTag{}, *this, std::move(spatial), transfer, packets, std::move(progress)));
    }

    Domain::Domain(MigrationTag, const Domain &source, FiniteVolume spatial,
                   CFV::DerivedDataTransfer &transfer, BoundaryMigrationCache &packets, Diagnostics::SetupProgress progress)
        : _problem(source._problem.name, source._problem.equation, std::move(spatial)),
          _state(FieldMigration(_problem.finiteVolume, transfer).Move(source._state.accepted),
                 FieldMigration(_problem.finiteVolume, transfer).Move(source._state.trial),
                 FieldMigration(_problem.finiteVolume, transfer).Allocate(source._state.residual),
                 FieldMigration(_problem.finiteVolume, transfer).Allocate(source._state.initial)),
          _execution(_problem, _state, source._problem.finiteVolume.Settings().execution,
                     source._execution.ChemicalWorkers(), progress, true),
          _timeSettings(source._timeSettings)
    {
        const FieldMigration fields(_problem.finiteVolume, transfer);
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
        const auto movePacket = [&](const std::optional<BoundaryInputs> &input)
            -> std::optional<BoundaryInputs>
        {
            if (!input)
                return {};
            return _problem.finiteVolume.TransferBoundaryInputs(source._problem.finiteVolume,
                                                                *input, transfer, packets, _execution.ChemicalWorkers());
        };
        _execution.interfaces->active = movePacket(source._execution.interfaces->active);
        for (size_t i = 0; i < _execution.interfaces->coupled.size(); ++i)
            _execution.interfaces->coupled[i] = movePacket(source._execution.interfaces->coupled[i]);
        if (source._state.pressureComponents)
        {
            auto &rows = _state.pressureComponents.emplace(Runtime::RowLayout::Dense(_problem.finiteVolume.Metrics().NumCell(), 4));
            transfer.CopyCells(*source._state.pressureComponents, rows, 4, _problem.name + "/pressureComponents");
        }
        if (source._state.pressureGauge)
            _state.pressureGauge = std::make_shared<real>(*source._state.pressureGauge);
        *_state.coupledNonlinear = *source._state.coupledNonlinear;
        _problem.admissibility.emplace(_problem.finiteVolume.PrepareAdmissibility(_execution.ChemicalWorkers()));
        _state.reconstruction = _problem.finiteVolume.BuildReconstructionState(_state.trial);
        _problem.finiteVolume.TransferReconstruction(*_state.reconstruction, *source._state.reconstruction, transfer);
        if (source._state.reconstructionBackup)
            _state.reconstructionBackup.emplace(fields.Move(*source._state.reconstructionBackup));
        if (source._state.limitedVRBackup)
            _state.limitedVRBackup.emplace(fields.Move(*source._state.limitedVRBackup, _problem.name + "/limitedVRBackup"));
        auto settings = _problem.finiteVolume.Settings();
        settings.implicit = source._implicitControls;
        InitializeImplicit(settings, _timeSettings);
        UpdateImplicitSettings(source._implicitControls);
        if (_state.timeStepper)
        {
            _state.timeStepper->TransferFrom(*source._state.timeStepper, _state.trial, [&](auto &target, const auto &old)
                                             { fields.Copy(target, old); }, source._execution.implicit->State().terminal);
            if (source._state.stageGroup)
                _state.stageGroup.emplace(_state.timeStepper->ActiveGroup());
            if (source._execution.implicit->State().iteration >= 0 &&
                !source._execution.implicit->State().residual.empty())
                _execution.implicit->RestoreState(source._execution.implicit->State());
        }
        else if (source._state.coordinatedPrepared)
            fields.Copy(_state.initial, source._state.initial);
        for (size_t stage = 0; stage < source._execution.coupledSourceDerivative.size(); ++stage)
            if (source._execution.coupledSourceDerivative[stage])
            {
                DNDS_check_throw_info(_execution.coupledSourceDerivative[stage], "migration lost paired stage source derivative storage");
                transfer.CopyCells(*source._execution.coupledSourceDerivative[stage], *_execution.coupledSourceDerivative[stage],
                                   source._execution.coupledSourceDerivative[stage]->Layout().Width(), _problem.name + "/stageSourceDerivative" + std::to_string(stage));
            }
        if (source._coupledMiddle && _state.stageGroup)
        {
            PrepareGroupOperators(true);
            _problem.finiteVolume.TransferReconstruction(*_coupledMiddle->state, *source._coupledMiddle->state, transfer);
            _execution.coupledPreparedTrial = source._execution.coupledPreparedTrial;
        }
        // Retaining the packet owner is not enough: fresh numerical workspaces
        // and lower-pMG consumers must bind the frozen publication as well.
        if (_execution.interfaces->active)
            BindInterfaceInputs(*_execution.interfaces->active, -1);
        _state.accepted.Fields().SetName(_problem.name + "/accepted", DNDS_ALLOCATION_SITE());
        _state.trial.Fields().SetName(_problem.name + "/trial", DNDS_ALLOCATION_SITE());
        _state.initial.Fields().SetName(_problem.name + "/initial", DNDS_ALLOCATION_SITE());
        _state.residual.Fields().SetName(_problem.name + "/residual", DNDS_ALLOCATION_SITE());
        _execution.Synchronize();
        if (source._statistics)
        {
            InitializeStatistics();
            std::pair<Json, Runtime::Array<real>> packed;
            transfer.Cells().Context()->LocalStage([&]
                                                   { packed = source._statistics->Archive(); });
            _statistics->Restore(packed.first, packed.second, transfer.Cells());
        }
    }
}
