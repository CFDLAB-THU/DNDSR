#include "ResidentPressureProjection.hpp"
#include "Cauchy/Core/CUDA/PressureProjection.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    ResidentPressureProjection::ResidentPressureProjection(R::Device device, const NumericalParticipants &participants,
                                                           const R::RowTransferPlan &route, const std::vector<index> &slots, index count, std::shared_ptr<RankExecution> rank)
        : _rank(std::move(rank)), _engine(_rank->Engine()), _stream(_rank->Compute()), _transfers(participants.Context()),
          _slots(Upload(slots)), _local(R::RowLayout::Dense(route.SourceRows(), 2), device),
          _inbox(R::RowLayout::Dense(slots.size(), 2), device), _sums(R::RowLayout::Dense(count, 2), device),
          _delta(R::RowLayout::Dense(route.SourceRows(), 1), device), _error(R::RowLayout::Dense(1, 1), device)
    {
        R::TransferOptions options;
        options.provider = participants.Provider();
        options.channel = "component-gather";
        _gather.emplace(R::PayloadPlan(route, _local.Layout(), _inbox.Layout(), R::ElementSchema::Arithmetic<real>()).Bind(_local, _inbox, R::TransferTransport::DevicePacked, options));
        options.channel = "component-scatter";
        _scatter.emplace(R::PayloadPlan(route.Reverse(), _inbox.Layout(), _local.Layout(), R::ElementSchema::Arithmetic<real>()).Bind(_inbox, _local, R::TransferTransport::DevicePacked, options));
    }
    void ResidentPressureProjection::Clear()
    {
        R::SubmitArrays(_engine, _stream, CUDA::Pressure::Clear, R::WriteAs<R::FixedRows<2>>(_local));
    }
    void ResidentPressureProjection::Accumulate(const CFV::FiniteVolumePlan &metrics, const EquationDofs &field,
                                                const R::Array<index> &keys, const R::ExecutionStream &producer)
    {
        _stream.WaitFor(producer.Record());
        const auto pin = std::make_shared<CFV::FiniteVolumeRead>(metrics.AcquireRead(_stream.Context()));
        R::SubmitArrays(_engine, _stream, [pin](R::ExecutionContext context, auto means, auto slots, auto sums)
                        { pin->VisitCells([&](auto geometry)
                                          { CUDA::Pressure::Accumulate(context, geometry, means, slots, sums); }); }, R::ReadAs<R::UniformTableRows>(field.CoupledField().Owned()), R::ReadAs<R::FixedRows<1>>(keys), R::ReadWriteAs<R::FixedRows<2>>(_local));
    }
    R::Array<real> ResidentPressureProjection::InitialSums() const
    {
        _stream.Record().WaitHost();
        return _local.To(R::Device::Host(), _stream.Context());
    }
    void ResidentPressureProjection::Exchange()
    {
        for (bool reply : {false, true})
        {
            R::StreamEvent ready;
            std::exception_ptr failure;
            std::vector<const R::TransferBinding *> fields;
            try
            {
                if (reply)
                    R::SubmitArrays(_engine, _stream, CUDA::Pressure::Reduce, R::ReadAs<R::FixedRows<1>>(_slots),
                                    R::ReadWriteAs<R::FixedRows<2>>(_inbox), R::WriteAs<R::FixedRows<2>>(_sums));
                fields.push_back(reply ? &*_scatter : &*_gather);
                ready = _stream.Record();
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("resident pressure preparation failed");
                failure = std::current_exception();
            }
            auto round = R::TransferBatch::SubmitAfter(*_transfers, _engine, _stream, std::move(ready), fields, failure);
            try
            {
                round.front().EnqueueWait(_stream);
            }
            catch (...)
            {
                MPI::AbortCaught(_transfers->Communicator(), "resident pressure exchange failed after posting");
            }
        }
    }
    void ResidentPressureProjection::Compute(const R::Array<real> &target)
    {
        R::SubmitArrays(_engine, _stream, CUDA::Pressure::Compute, R::ReadAs<R::FixedRows<2>>(_local),
                        R::ReadAs<R::FixedRows<1>>(target), R::WriteAs<R::FixedRows<1>>(_delta), R::WriteAs<R::FixedRows<1>>(_error));
        _stream.Record().WaitHost();
        const auto flag = _error.To(R::Device::Host(), _stream.Context());
        DNDS_check_throw_info(!flag.Read().View()(0, 0), "invalid pressure component integral");
    }
    void ResidentPressureProjection::Offset(EquationDofs &state, const R::Array<index> &keys, R::EagerEngine &engine,
                                            const R::ExecutionStream &lane)
    {
        R::SubmitArrays(engine, lane, CUDA::Pressure::Offset, R::ReadAs<R::FixedRows<1>>(keys),
                        R::ReadAs<R::FixedRows<1>>(_delta), R::ReadWriteAs<R::UniformTableRows>(state.CoupledField().Owned()));
        // The next projection cannot overwrite the shared offsets until
        // every domain and packet has consumed this stage's value.
        _stream.WaitFor(lane.Record());
    }
}
