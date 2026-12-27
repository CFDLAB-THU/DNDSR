#pragma once

#include "DNDS/Runtime/Communication/GlobalReduction.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include "DNDS/Core/OptionalRef.hpp"

namespace DNDS::Runtime
{
    /// One rank per CUDA device. MPI bootstraps only; prepared payload operations
    /// are stream ordered. Managed Enqueue retains the provider on the runtime's
    /// controller through completion; manual Begin remains caller-managed.
    /// Shared-communicator submissions must have matching per-peer call order
    /// across ranks. Use separate providers for independent communication lanes.
    /// Direct requires contiguous described fields; DevicePacked handles general
    /// supported layouts. Unsupported reducers fail at binding, never silently
    /// fall back to MPI. No global CUDA synchronization is implied.
    class NCCLTransferProvider final : public TransferProvider
    {
        struct State;
        std::shared_ptr<State> _state;
        explicit NCCLTransferProvider(std::shared_ptr<State>);
        std::shared_ptr<const GlobalReductionBinding> BindAllreduceBuffers(
            Buffer, Buffer, const RowLayout &, const RowLayout &, ElementScalar, Reduction, OptionalRef<std::string> description = {}) const;

    public:
        /// Build capability only; Create validates runtime device availability.
        static bool Available();
        /// Collective setup on comm, outside hot execution/capture. Device
        /// ordinal is rank-local; each rank must select a distinct physical GPU.
        static std::shared_ptr<NCCLTransferProvider> Create(MPI_Comm comm, Runtime::Device device);
        /// Share the actual bootstrap/control owner without duplicating MPI.
        /// Raw-communicator Create is the compatibility isolated-namespace path.
        static std::shared_ptr<NCCLTransferProvider> Create(std::shared_ptr<CommunicationContext> context, Runtime::Device device);
        /// One entry per independent communication lane, in the same order
        /// on every control rank. A null context means nonmembership. A
        /// retained provider is valid only with the same device, membership,
        /// peer order and controller. Each new entry gets a distinct NCCL ID.
        struct Setup
        {
            std::shared_ptr<CommunicationContext> context;
            std::shared_ptr<NCCLTransferProvider> reuse;
            /// Fixed in-place collectives can be admitted with their provider.
            /// Keep output handles alive and stationary through CreateBatch.
            struct InPlace
            {
                ArrayStorage::Shared table;
                ElementScalar scalar;
                Reduction op;
                std::shared_ptr<const GlobalReductionBinding> &binding;
                template <class T>
                InPlace(Array<T> &array, Reduction op, std::shared_ptr<const GlobalReductionBinding> &binding)
                    : table(array.SharedStorage()), scalar(ElementSchema::Arithmetic<T>().Fields().front().scalar), op(op), binding(binding) {}
            };
            std::vector<InPlace> reductions;
        };
        /// Prepare all buffers and admit every group before creating any
        /// communicator. Control-only ranks need no CUDA device. The group
        /// join precedes publication of all providers and reduction bindings.
        static std::vector<std::shared_ptr<NCCLTransferProvider>> CreateBatch(
            const MPIInfo &control, Runtime::Device device, const std::vector<Setup> &requests);
        std::shared_ptr<const CommunicationContext> ControlContext() const;
        /// Nonblocking error observation for manual progress. Managed runtime
        /// progress polls this too and aborts on asynchronous transport failure;
        /// collaborative solver paths never recover from exceptions.
        void CheckAsyncError() const;
        /// Explicit cancellation of this communicator and all its bindings.
        /// Drain engine work before releasing arrays or their native streams.
        void Abort() const noexcept;
        /// Prepare an elementwise sum, minimum or maximum for two equally shaped
        /// compact tables. Exact in-place reduction is supported. All ranks must
        /// participate in binding; repeated submissions perform no MPI preflight.
        template <class T>
        std::shared_ptr<const GlobalReductionBinding> BindAllreduce(
            const Array<T> &source, Array<T> &destination, Reduction operation) const
        {
            static_assert(std::is_same_v<T, float> || std::is_same_v<T, double> ||
                          std::is_same_v<T, int32_t> || std::is_same_v<T, int64_t>);
            Buffer input, output;
            RowLayout inputShape, outputShape;
            try
            {
                const auto src = source.SharedStorage(), dst = destination.SharedStorage();
                DNDS_check_throw_info(src && dst, "allreduce binding needs live Array handles");
                inputShape = src->Layout();
                outputShape = dst->Layout();
                input = src->Values();
                output = dst->Values();
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("NCCL collective Array validation failed");
                // A coordinated caller must reach the same binding preflight on
                // every rank, including one with an unpublished or empty handle.
                input = {};
            }
            return BindAllreduceBuffers(input, output, inputShape, outputShape,
                                        ElementSchema::Arithmetic<T>().Fields().front().scalar, operation);
        }
        const char *Name() const override { return "nccl"; }

    private:
        std::string BatchIdentity() const override;
        std::shared_ptr<Detail::TransferProviderBinding> BindLocal(
            const TransferPayload &, Buffer, Buffer, TransferTransport, const TransferOptions &) const override;

    public:
        std::shared_ptr<Detail::TransferProviderBinding> Bind(
            const TransferPayload &, Buffer, Buffer, std::shared_ptr<const Reducer>,
            TransferTransport, const TransferOptions &, bool layoutsValid) const override;
    };
}
