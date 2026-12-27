#include "Cauchy/Implicit/NonlinearNormSum.hpp"
#include "DNDS/Runtime/Execution/EagerCopy.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    LocalNorm::LocalNorm(index count, R::Device computeDevice)
    {
        const auto layout = R::RowLayout::Dense(1, count);
        _partial = R::Array<real>(layout, computeDevice);
        _partial.SetName("nonlinear/norm/local", DNDS_ALLOCATION_SITE());
#ifdef DNDS_USE_CUDA
        if (computeDevice.space == R::MemorySpace::CUDA)
        {
            deviceSummary = R::Array<CUDA::NonlinearSummary>(R::RowLayout::Dense(1, 1), computeDevice);
            deviceSummary.SetName("nonlinear/norm/deviceSummary", DNDS_ALLOCATION_SITE());
        }
#endif
    }
    NonlinearNormSum::NonlinearNormSum(index count, const NumericalReductions &reductions, int ranks, const R::ExecutionStream &compute, const R::ExecutionStream &communication)
        : _part(std::make_shared<LocalNorm>(count, compute.Context().device)), _lane(communication)
    {
        _sum = _part->Local();
        if (ranks > 1)
        {
            _sum = R::Array<real>(_part->Local().Layout(), _part->Local().GetDevice());
            _sum.SetName("nonlinear/norm/global", DNDS_ALLOCATION_SITE());
            _binding = reductions.Bind(_part->Local(), _sum, R::Reduction::Sum);
        }
    }
    void NonlinearNormSum::Submit(R::EagerEngine &engine, const R::ExecutionStream &producer)
    {
        _resultLane = _binding ? _lane : producer;
        _completion = producer.Record();
        if (_binding)
        {
            if (!_lane.SameLane(producer))
                _lane.WaitFor(_completion);
            _completion = _binding->Submit(engine, _lane);
        }
    }
    const R::Array<real> &NonlinearNormSum::Consume(R::EagerEngine &engine, const R::ExecutionStream &consumer)
    {
        if (!consumer.SameLane(_resultLane))
            consumer.WaitFor(_completion);
        return _sum;
    }
    void NonlinearNormSum::Publish() const
    {
        _completion.WaitHost();
        const auto host = _sum.GetDevice() == R::Device::Host() ? _sum : _sum.To(R::Device::Host());
        const auto read = host.Read();
        const auto *row = read.BorrowData(0);
        _part->Publish({row, _sum.Layout().Width()});
    }
}
