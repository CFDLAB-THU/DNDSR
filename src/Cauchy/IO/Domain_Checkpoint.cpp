#include "Cauchy/IO/TemporalStatistics.hpp"
#include "Cauchy/Core/Domain.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "Cauchy/IO/StateArchive.hpp"
#include "DNDS/Runtime/Array/ArrayIO.hpp"
#include "DNDS/Serializer/SerializerH5.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include "DNDS/Runtime/Communication/IdRowTransfer.hpp"
#include <limits>
#include <set>

#include "Cauchy/IO/CheckpointMetadata.hpp"

namespace DNDS::Cauchy
{
    using namespace CheckpointMetadata;
    void Domain::ReserveCheckpointRead(IO::DomainCheckpointRead &checkpoint, bool collectiveChecks)
    {
        bool started = false;
        const auto reserve = [&]
        {
            DNDS_check_throw_info(!checkpoint.committed && !checkpoint.destination, "checkpoint publication was already reserved or committed");
            _execution.Synchronize();
            started = true;
            checkpoint.source.emplace(_state.trial.ReadOwned(_execution.ComputeStream().Context()));
            checkpoint.destination.emplace(_state.accepted.WriteOwned(_execution.ComputeStream().Context()));
            if (!_problem.finiteVolume.PolynomialReconstruction())
                return;
            DNDS_check_throw_info(bool(checkpoint.equationGuess),
                                  "checkpoint lacks a unified equation reconstruction candidate");
            // The enclosing domain or Simulation preflight covers all local writers.
            checkpoint.reconstruction.emplace(_problem.finiteVolume.ReserveReconstructionRestore(
                _state.reconstruction, *checkpoint.equationGuess,
                checkpoint.limitedVRHistory
                    ? OptionalRef<const Runtime::Array<real>>(*checkpoint.limitedVRHistory)
                    : OptionalRef<const Runtime::Array<real>>{},
                false, _execution.ComputeStream()));
        };
        try
        {
            if (collectiveChecks)
                MPI::LocalStage(MPIInfo(_problem.finiteVolume.Metrics().Communicator()), reserve);
            else
                reserve();
        }
        catch (...)
        {
            // A peer can fail after this rank has acquired every lease. The
            // caller can retain the candidate for a retry on the same Domain.
            if (started)
            {
                checkpoint.reconstruction.reset();
                if (checkpoint.destination)
                    checkpoint.destination->CancelUnmodified();
                checkpoint.destination.reset();
                checkpoint.source.reset();
            }
            throw;
        }
    }
    void Domain::CommitCheckpointRead(IO::DomainCheckpointRead &checkpoint)
    {
        DNDS_check_throw_info(!checkpoint.committed && checkpoint.source && checkpoint.destination,
                              "checkpoint publication requires a successful reservation");
        // Every participating domain/rank has reserved before this point.
        // The retained scopes cover the copy on the ordinary engine lane. No
        // rank communication or host dereference of resident values occurs.
        if (checkpoint.reconstruction)
            checkpoint.reconstruction->Commit();
        EquationDofOperations::CopyReserved(_execution.Engine(), _execution.ComputeStream(),
                                            _state.accepted, _state.trial, *checkpoint.destination, *checkpoint.source);
        checkpoint.committed = true;
        checkpoint.source.reset();
        checkpoint.destination.reset();
        checkpoint.reconstruction.reset();
        _statistics.swap(checkpoint.statistics);
        _acceptedFlux.reset();
        _problem.finiteVolume.InvalidateSpatialObservation(*_execution.workspace);
        _state.time = checkpoint.time;
        _state.epoch = checkpoint.epoch;
        _state.trialReady = _state.restoreReconstruction = _state.coordinatedPrepared = false;
        _state.internalResume = false;
        _state.stageGroup.reset();
        if (checkpoint.stepper)
        {
            _state.timeStepper.swap(checkpoint.stepper);
            _coupledMiddle.swap(checkpoint.middle);
            _execution.coupledPreparedTrial = std::numeric_limits<uint64_t>::max();
        }
        _state.lastAcceptedDt = checkpoint.lastDt;
        if (checkpoint.pressureComponents)
            _state.pressureComponents.swap(checkpoint.pressureComponents);
        if (checkpoint.pressureGauge)
            *_state.pressureGauge = *checkpoint.pressureGauge;
        _state.nextTrial = 0;
        checkpoint.trialClaim.reset();
    }
    void Domain::CommitInternalCheckpointRead(IO::DomainInternalCheckpointRead &checkpoint)
    {
        auto claim = _trialSlot.Acquire();
        const bool polynomial = bool(_problem.finiteVolume.PolynomialReconstruction());
        DNDS_check_throw_info(_state.timeStepper &&
                                  (!polynomial || (checkpoint.endpointWarm && checkpoint.endpointFinal)) &&
                                  checkpoint.trialEpoch.acceptedStep == _state.epoch.acceptedStep,
                              "internal checkpoint cannot follow the restored accepted state");
        if (polynomial && _state.exactReconstructionRollback)
        {
            const auto &acceptedGuess = _problem.finiteVolume.ReconstructionGuess(*_state.reconstruction);
            if (!_state.reconstructionBackup)
            {
                _state.reconstructionBackup.emplace(EquationDofOperations::NewVector(acceptedGuess));
                _state.reconstructionBackup->Fields().SetName(_problem.name + "/reconstructionBackup", DNDS_ALLOCATION_SITE());
            }
            EquationDofOperations::Copy(_execution.Engine(), _execution.ComputeStream(), *_state.reconstructionBackup, acceptedGuess);
            _execution.Synchronize();
            if (const auto history = _problem.finiteVolume.LimitedVRHistory(*_state.reconstruction))
            {
                if (!_state.limitedVRBackup)
                {
                    _state.limitedVRBackup.emplace(history->Layout(), history->GetDevice());
                    _state.limitedVRBackup->SetName(_problem.name + "/limitedVRBackup", DNDS_ALLOCATION_SITE());
                }
                _state.limitedVRBackup->CopyFrom(*history, _execution.ComputeStream().Context()).Wait();
            }
            else
                _state.limitedVRBackup.reset();
        }
        else
        {
            _state.reconstructionBackup.reset();
            _state.limitedVRBackup.reset();
        }
        _state.timeStepper->RestoreActive(checkpoint.time, _state.trial);
        if (polynomial)
            _problem.finiteVolume.RestoreReconstructionState(*_state.reconstruction, *checkpoint.endpointWarm,
                                                             *checkpoint.endpointFinal,
                                                             checkpoint.endpointHistory
                                                                 ? OptionalRef<const Runtime::Array<real>>(*checkpoint.endpointHistory)
                                                                 : OptionalRef<const Runtime::Array<real>>{},
                                                             _execution.ComputeStream(), false);
        if (checkpoint.ditr)
        {
            _execution.coupledSourceDerivative = std::move(checkpoint.coupledSourceDerivative);
            DNDS_check_throw_info(!polynomial || (checkpoint.middleWarm && checkpoint.middleFinal),
                                  "DITR internal checkpoint lacks midpoint reconstruction");
            auto &middle = _state.timeStepper->GroupState(
                _state.timeStepper->ActiveGroup(), _state.trial, 0);
            DNDS_check_throw_info(_coupledMiddle && _coupledMiddle->owner == middle.PhysicalField(0).Owned().SharedStorage(),
                                  "checkpoint DITR storage differs from prepared solver");
            if (polynomial)
                _problem.finiteVolume.RestoreReconstructionState(*_coupledMiddle->state, *checkpoint.middleWarm,
                                                                 *checkpoint.middleFinal,
                                                                 checkpoint.middleHistory
                                                                     ? OptionalRef<const Runtime::Array<real>>(*checkpoint.middleHistory)
                                                                     : OptionalRef<const Runtime::Array<real>>{},
                                                                 _execution.ComputeStream(), false);
            *_state.coupledNonlinear = checkpoint.nonlinear;
        }
        else
            _execution.implicit->RestoreState(checkpoint.nonlinear);
        _state.trialEpoch = checkpoint.trialEpoch;
        _state.trialDt = checkpoint.trialDt;
        _state.progressTime = checkpoint.progressTime;
        _state.trialReady = false;
        _state.restoreReconstruction = polynomial;
        _state.internalResume = true;
        _state.separateInitial = checkpoint.separateInitial;
        _stepClaim = std::move(claim);
        _state.coordinatedPrepared = false;
        _state.stageGroup.reset();
        _state.nextTrial = std::max(_state.nextTrial, _state.trialEpoch.trial);
        _lastImplicit.clear();
        _lastCoupledIterations = 0;
        _lastCoupledTargetRatio = 0;
    }
}
