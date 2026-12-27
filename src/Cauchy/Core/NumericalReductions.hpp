#pragma once

#include "DNDS/Core/Span.hpp"

#include "DNDS/Runtime/Communication/NCCLTransfer.hpp"
#include "DNDS/Runtime/Communication/MPIGlobalReduction.hpp"

namespace DNDS::Cauchy
{
    class RankExecution;

    /// Domain-scoped numerical collectives. Resident CUDA operators bind their
    /// output Arrays once. Host-side decisions use a separate, reusable slot.
    /// All calls on a communicator must have matching order across ranks.
    class NumericalReductions
    {
        friend class FiniteVolume;
        friend class FiniteVolumePreparation;
        struct DeviceState;
        MPI_Comm _comm;
        std::shared_ptr<Runtime::CommunicationContext> _context;
        std::shared_ptr<DeviceState> _device;
        std::shared_ptr<RankExecution> _rank;
        /// Detached tables for the candidate epoch. Only the NCCL
        /// communicator may survive redistribution, never the scratch.
        void DescribeNCCL(Runtime::Device device, Runtime::NCCLTransferProvider::Setup &request,
                          OptionalRef<const NumericalReductions> source = {});
        void AdoptNCCL(std::shared_ptr<Runtime::NCCLTransferProvider> provider);
        void AttachRank(Runtime::Device device, std::shared_ptr<RankExecution> rank);
        void ReduceHost(SpanView<int>, Runtime::Reduction) const;
        void ReduceHost(SpanView<int64_t>, Runtime::Reduction) const;
        void ReduceHost(SpanView<double>, Runtime::Reduction) const;

    public:
        explicit NumericalReductions(MPI_Comm comm) : _comm(comm) {}
        NumericalReductions(const std::shared_ptr<Runtime::CommunicationContext> &, Runtime::Device, std::shared_ptr<RankExecution> rank = {});
        explicit NumericalReductions(std::shared_ptr<Runtime::CommunicationContext> comm)
            : _comm(comm->Communicator()), _context(std::move(comm)) {}
        /// Collective setup on matching compact arrays. Submit on the producer's
        /// stream. CUDA-aware MPI exchanges packed partials and reduces them
        /// on device. NCCL uses its native device collective.
        template <class T>
        std::shared_ptr<const Runtime::GlobalReductionBinding> Bind(
            const Runtime::Array<T> &source, Runtime::Array<T> &destination, Runtime::Reduction op) const;
        /// CUDA-aware MPI only. Both positivity statistics are ready together.
        /// Keep integer counts exact and reduce the minimum in its native type.
        static std::shared_ptr<const Runtime::GlobalReductionBinding> BindDeviceStatistics(
            const std::shared_ptr<Runtime::CommunicationContext> &context,
            const Runtime::Array<index> &counts, Runtime::Array<index> &limited,
            const Runtime::Array<real> &minima, Runtime::Array<real> &alpha);
        /// Bind a compact scalar range in an operator's resident POD summary.
        /// The binding retains the underlying storage. All ranks use the same layout.
        template <class T>
        std::shared_ptr<const Runtime::GlobalReductionBinding> BindInPlace(
            Runtime::Buffer buffer, size_t byteOffset, index count, Runtime::Reduction op) const
        {
            auto view = Runtime::Array<T>::FromStorage(Runtime::RowLayout::Dense(1, count),
                                                       buffer.Subspan(byteOffset, size_t(count) * sizeof(T)));
            return Bind(view, view, op);
        }
        bool UsesNCCL() const { return bool(_device); }

        /// Validate a local action collectively before a dependent operation.
        /// Preserve the originating exception on that rank and fail its peers.
        template <class F>
        void LocalStage(F &&action, const char *message = "local numerical preparation failed on a peer") const
        {
            std::exception_ptr failure;
            try
            {
                std::forward<F>(action)();
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure(message);
                failure = std::current_exception();
            }
            const int valid = Value<Runtime::Reduction::Min>(int(!failure));
            if (failure)
                std::rethrow_exception(failure);
            DNDS_check_throw_info(valid, message);
        }
        template <Runtime::Reduction Op, typename T>
        void Reduce(SpanView<T> values) const
        {
            static_assert(Op == Runtime::Reduction::Sum || Op == Runtime::Reduction::Min || Op == Runtime::Reduction::Max);
            if (_device)
                return ReduceHost(values, Op);
            constexpr auto mpiOp = Op == Runtime::Reduction::Sum ? MPI::Reduction::Sum : Op == Runtime::Reduction::Min ? MPI::Reduction::Min
                                                                                                                       : MPI::Reduction::Max;
            MPI::AllreduceInPlace<mpiOp>(MPI::ContiguousView<T>{values.data(), size_t(values.size())}, _comm);
        }
        template <Runtime::Reduction Op, typename T>
        T Value(T value) const
        {
            Reduce<Op>(SpanView<T>{&value, 1});
            return value;
        }
    };
}
