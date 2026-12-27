#pragma once

#include "Cauchy/Core/NumericalReductions.hpp"

#ifdef DNDS_USE_CUDA
#    include "Cauchy/Implicit/CUDA/NonlinearKernels.hpp"
#endif

namespace DNDS::Cauchy
{
    /// Rank-local result of a norm kernel. Only the outer observation
    /// controller publishes the sum. An operator cannot submit communication
    /// through this type. Preserve the compact status until the reader retires.
    class LocalNorm
    {
        Runtime::Array<real> _partial;
        std::vector<real> _observed;

    public:
        LocalNorm(index width, Runtime::Device device);
        Runtime::Array<real> &Local() { return _partial; }
        void Publish(SpanView<const real> sums)
        {
            DNDS_check_throw_info(_observed.empty() && sums.size() == _partial.Layout().Width(), "invalid norm publication");
            _observed.assign(sums.data(), sums.data() + sums.size());
        }
        std::vector<real> Read()
        {
            DNDS_check_throw_info(!_observed.empty(), "missing norm publication");
            return std::exchange(_observed, {});
        }
#ifdef DNDS_USE_CUDA
        Runtime::Array<CUDA::NonlinearSummary> deviceSummary;
#endif
    };
    /// The four independent rows are the stopping residual, both ACM
    /// continuity rates and the optional immersed midpoint defect.
    using LocalNormSlots = std::array<std::shared_ptr<LocalNorm>, 4>;

    /// Persistent collective slot for one residual observation. Submission
    /// order is collective. Complete the observation before reusing the slot.
    class NonlinearNormSum
    {
        std::shared_ptr<LocalNorm> _part;
        Runtime::Array<real> _sum;
        Runtime::ExecutionStream _lane, _resultLane;
        std::shared_ptr<const Runtime::GlobalReductionBinding> _binding;
        Runtime::StreamEvent _completion;

    public:
        const auto &Partial() const { return _part; }
        Runtime::Array<real> &Local() { return _part->Local(); }
        NonlinearNormSum(index count, const NumericalReductions &reductions, int ranks, const Runtime::ExecutionStream &compute, const Runtime::ExecutionStream &communication);
        /// The local producer has already written Local() on the compute lane.
        /// Ordinary MPI consumes staged host memory through controller progress.
        void Submit(Runtime::EagerEngine &, const Runtime::ExecutionStream &producer);
        void Publish() const;
        /// Standalone controller convenience. Local producers receive only
        /// Partial() and cannot trigger this wait.
        std::vector<real> Observe() const
        {
            Publish();
            return _part->Read();
        }
        /// Order a device/worker consumer after the reduction. Ordinary MPI is
        /// progressed and retired on the controller before transferring back.
        const Runtime::Array<real> &Consume(Runtime::EagerEngine &, const Runtime::ExecutionStream &);
    };
}
