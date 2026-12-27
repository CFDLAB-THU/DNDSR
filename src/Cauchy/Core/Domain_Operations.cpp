#include "Cauchy/Discretization/SpatialBatch.hpp"
#include "Cauchy/Core/Domain.hpp"
#include "Cauchy/IO/CheckpointBatch.hpp"

namespace DNDS::Cauchy
{
    struct Domain::CandidateReservation::Data
    {
        std::reference_wrapper<Domain> domain;
        std::unique_ptr<EquationDofs::WriteScope> destination;
        std::unique_ptr<EquationDofs::ReadScope> source;
        bool committed = false;

        explicit Data(Domain &owner) : domain(owner) {}
        ~Data()
        {
            if (!committed && destination)
                destination->CancelUnmodified();
        }
    };

    struct Domain::CheckpointCandidate::Data
    {
        std::reference_wrapper<Domain> domain;
        std::unique_ptr<IO::DomainCheckpointRead> candidate;
        Data(Domain &owner, std::unique_ptr<IO::DomainCheckpointRead> value)
            : domain(owner), candidate(std::move(value)) {}
    };

    struct Domain::InternalCheckpointCandidate::Data
    {
        std::reference_wrapper<Domain> domain;
        std::unique_ptr<IO::DomainInternalCheckpointRead> candidate;
        Data(Domain &owner, std::unique_ptr<IO::DomainInternalCheckpointRead> value)
            : domain(owner), candidate(std::move(value)) {}
    };

    Domain::CandidateReservation::CandidateReservation(
        std::unique_ptr<Data> data)
        : _data(std::move(data)) {}
    Domain::CandidateReservation::CandidateReservation(CandidateReservation &&) noexcept = default;
    Domain::CandidateReservation &Domain::CandidateReservation::operator=(CandidateReservation &&) noexcept = default;
    Domain::CandidateReservation::~CandidateReservation() = default;
    Domain::CheckpointCandidate::CheckpointCandidate(
        std::unique_ptr<Data> data)
        : _data(std::move(data)) {}
    Domain::CheckpointCandidate::CheckpointCandidate(CheckpointCandidate &&) noexcept = default;
    Domain::CheckpointCandidate &Domain::CheckpointCandidate::operator=(CheckpointCandidate &&) noexcept = default;
    Domain::CheckpointCandidate::~CheckpointCandidate() = default;
    real Domain::CheckpointCandidate::Time() const
    {
        DNDS_check_throw_info(_data && _data->candidate,
                              "empty checkpoint candidate");
        return _data->candidate->time;
    }
    Runtime::Array<index> &Domain::CheckpointCandidate::PressureComponents()
    {
        DNDS_check_throw_info(_data && _data->candidate && _data->candidate->pressureComponents,
                              "checkpoint lacks pressure component membership");
        return *_data->candidate->pressureComponents;
    }
    StateEpoch Domain::CheckpointCandidate::Epoch() const
    {
        DNDS_check_throw_info(_data && _data->candidate,
                              "empty checkpoint candidate");
        return _data->candidate->epoch;
    }
    Domain::InternalCheckpointCandidate::InternalCheckpointCandidate(
        std::unique_ptr<Data> data)
        : _data(std::move(data)) {}
    Domain::InternalCheckpointCandidate::InternalCheckpointCandidate(
        InternalCheckpointCandidate &&) noexcept = default;
    Domain::InternalCheckpointCandidate &
    Domain::InternalCheckpointCandidate::operator=(
        InternalCheckpointCandidate &&) noexcept = default;
    Domain::InternalCheckpointCandidate::~InternalCheckpointCandidate() = default;
    StateEpoch Domain::InternalCheckpointCandidate::TrialEpoch() const
    {
        DNDS_check_throw_info(_data && _data->candidate,
                              "empty internal checkpoint candidate");
        return _data->candidate->trialEpoch;
    }
    real Domain::InternalCheckpointCandidate::TrialDt() const
    {
        DNDS_check_throw_info(_data && _data->candidate,
                              "empty internal checkpoint candidate");
        return _data->candidate->trialDt;
    }

    MPI_Comm Domain::Communicator() const
    {
        return _problem.finiteVolume.Metrics().Communicator();
    }
    std::shared_ptr<Runtime::CommunicationContext> Domain::PrepareReductionContext()
    {
        return _execution.Context().ReductionContext(_problem.finiteVolume.Metrics().Communication());
    }
    void Domain::RequireAcceptedClock(real time, uint64_t acceptedStep) const
    {
        DNDS_check_throw_info(
            _state.time == time && _state.epoch.acceptedStep == acceptedStep,
            "domain advanced outside its Simulation");
    }
    uint64_t Domain::TrialIdentifier() const
    {
        return _state.trialEpoch.trial;
    }
    SpatialInput Domain::InterfaceInput(int coupledStage, bool reconstructed, real time)
    {
        if (_state.stageGroup && _state.stageGroup->coupledStages == 2)
        {
            DNDS_check_throw_info((coupledStage == 0 || coupledStage == 1) && _coupledMiddle,
                                  "invalid coupled interface preparation");
            if (reconstructed)
                ActivateCoupledInterface(coupledStage);
            auto &state = _state.timeStepper->GroupState(*_state.stageGroup, _state.trial, coupledStage);
            auto &reconstruction = coupledStage == 0 ? *_coupledMiddle->state : *_state.reconstruction;
            return {_problem.finiteVolume, state, reconstruction, *_execution.workspace,
                    _state.stageGroup->times[size_t(coupledStage)]};
        }
        DNDS_check_throw_info(coupledStage == 0, "ordinary interface has only one stage slot");
        return {_problem.finiteVolume, _state.trial, *_state.reconstruction, *_execution.workspace, time};
    }
    InterfaceDonorPublication
    Domain::PublishInterfaceDonor(int coupledStage, bool prepared) const
    {
        if (_state.stageGroup && _state.stageGroup->coupledStages == 2)
            return PublishCoupledInterfaceDonor(coupledStage, prepared);
        DNDS_check_throw_info(coupledStage == 0, "ordinary interface has only one stage slot");
        return _problem.finiteVolume.PublishInterfaceDonor(
            _state.trial, *_state.reconstruction,
            *_execution.workspace, prepared);
    }
    void Domain::SetEvaluationDependency(
        QueuedEvaluationDependency dependency)
    {
        _execution.Context().SetEvaluationDependency(
            std::move(dependency));
    }
    std::function<void(const BoundaryInputs &)>
    Domain::PrepareInterfaceReceiver(int coupledStage)
    {
        const bool coupled = coupledStage >= 0 && _state.stageGroup &&
                             _state.stageGroup->coupledStages == 2;
        DNDS_check_throw_info(coupledStage >= -1 && coupledStage < (coupled ? 2 : 1),
                              "invalid interface receiver slot");
        auto coarse = _execution.multigrid
                          ? _execution.multigrid->PrepareBoundaryInputBinding()
                          : std::function<void(const BoundaryInputs &)>{};
        auto middle = coupled && coupledStage == 0 && _coupledMiddle
                          ? _coupledMiddle->bindBoundary
                          : std::function<void(const BoundaryInputs &)>{};
        return [discrete = _problem.finiteVolume,
                packets = _execution.interfaces, work = _execution.workspace,
                mean = _execution.timePPWorkspace, coarse = std::move(coarse),
                middle = std::move(middle), coupled, coupledStage](const BoundaryInputs &input)
        {
            const auto published = discrete.AliasBoundaryInputs(input);
            if (coupled)
                packets->coupled[size_t(coupledStage)] = published;
            discrete.SetBoundaryInputs(*work, published);
            if (mean)
                discrete.SetBoundaryInputs(*mean, published);
            packets->active = published;
            if (coarse)
                coarse(published);
            if (middle)
                middle(published);
        };
    }
    void Domain::DrainEvaluationDependency()
    {
        _execution.Context().DrainEvaluationDependency();
    }
    Domain::CandidateReservation Domain::ReserveCandidate()
    {
        DNDS_check_throw_info(
            _state.trialReady &&
                (!_state.timeStepper || _state.timeStepper->HasPendingTrial()),
            "domain has no complete candidate");
        auto data = std::make_unique<CandidateReservation::Data>(*this);
        // The stage controller retired the transfers. Only outstanding
        // compute leases can still prevent candidate reservation.
        _execution.ComputeStream().Record().WaitHost();
        try
        {
            data->destination =
                std::make_unique<EquationDofs::WriteScope>(_state.accepted.WriteOwned(_execution.ComputeStream().Context()));
            data->source =
                std::make_unique<EquationDofs::ReadScope>(_state.trial.ReadOwned(_execution.ComputeStream().Context()));
        }
        catch (...)
        {
            if (data->destination)
                data->destination->CancelUnmodified();
            data->destination.reset();
            throw;
        }
        return CandidateReservation(std::move(data));
    }
    void Domain::CommitCandidate(CandidateReservation &reservation)
    {
        DNDS_check_throw_info(
            _stepClaim && _state.trialReady && reservation._data &&
                &reservation._data->domain.get() == this &&
                !reservation._data->committed && reservation._data->destination &&
                reservation._data->source,
            "invalid or already committed domain candidate reservation");
        CommitReserved(*reservation._data->destination,
                       *reservation._data->source);
        reservation._data->committed = true;
    }
    void Domain::SnapAcceptedTime(real time)
    {
        _state.time = _state.trialTime = time;
    }
    Domain::CheckpointCandidate Domain::PrepareCheckpoint(
        const std::string &path, const Json &resolved, CheckpointLoadMode mode)
    {
        return CheckpointBatch::Wrap(*this, PrepareCheckpointRead(path, resolved, mode));
    }
    Domain::CheckpointCandidate CheckpointBatch::Wrap(
        Domain &domain, std::unique_ptr<IO::DomainCheckpointRead> input)
    {
        return Domain::CheckpointCandidate(std::make_unique<Domain::CheckpointCandidate::Data>(
            domain, std::move(input)));
    }
    Domain::InternalCheckpointCandidate
    Domain::PrepareInternalCheckpoint(const std::string &path,
                                      const Json &resolved)
    {
        return InternalCheckpointCandidate(
            std::make_unique<InternalCheckpointCandidate::Data>(
                *this,
                PrepareInternalCheckpointRead(path, resolved)));
    }
    IO::DomainCheckpointRead &Domain::CheckpointInput(CheckpointCandidate &candidate)
    {
        DNDS_check_throw_info(
            candidate._data &&
                &candidate._data->domain.get() == this &&
                candidate._data->candidate && candidate._data->candidate->trialClaim &&
                !candidate._data->candidate->source,
            "interface donor requires this domain's unreserved checkpoint candidate");
        return *candidate._data->candidate;
    }
    void Domain::ReserveCheckpoint(CheckpointCandidate &candidate,
                                   bool collectiveChecks)
    {
        DNDS_check_throw_info(candidate._data &&
                                  &candidate._data->domain.get() ==
                                      this &&
                                  candidate._data->candidate,
                              "checkpoint candidate belongs to another domain");
        ReserveCheckpointRead(*candidate._data->candidate,
                              collectiveChecks);
    }
    void Domain::CommitCheckpoint(CheckpointCandidate &candidate)
    {
        DNDS_check_throw_info(candidate._data &&
                                  &candidate._data->domain.get() ==
                                      this &&
                                  candidate._data->candidate,
                              "checkpoint candidate belongs to another domain");
        CommitCheckpointRead(*candidate._data->candidate);
    }
    void Domain::CommitInternalCheckpoint(
        InternalCheckpointCandidate &candidate)
    {
        DNDS_check_throw_info(candidate._data &&
                                  &candidate._data->domain.get() ==
                                      this &&
                                  candidate._data->candidate,
                              "internal checkpoint candidate belongs to another domain");
        CommitInternalCheckpointRead(*candidate._data->candidate);
    }
}
