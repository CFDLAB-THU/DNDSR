#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "DNDS/Diagnostics/CommunicationAudit.hpp"
#include "DNDS/Device/CUDADeviceScope.hpp"
#include "DNDS/Runtime/Storage/BufferAlias.hpp"
#include "DNDS/Runtime/Communication/NCCLTransfer.hpp"
#include "DNDS/Runtime/Communication/DevicePacking.hpp"
#include "DNDS/Runtime/Communication/TransferAccess.hpp"
#include "DNDS/Runtime/Execution/EagerEngine.hpp"
#include "DNDS/MPI/ControlRanks.hpp"
#include "DNDS/MPI/GroupDescriptions.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>

#ifdef DNDS_USE_NCCL
#    include <cuda_runtime.h>
#    include <nccl.h>
#endif

namespace DNDS::Runtime
{
#ifdef DNDS_USE_NCCL
    namespace
    {
#    ifdef DNDS_COMMUNICATION_AUDIT
        namespace Audit = Diagnostics::CommunicationAudit;
        // Keep the origin visible to nested diagnostics. The distinct submission
        // ID pairs post and retirement even for several calls in one scope.
        struct NCCLPhase
        {
            Audit::Scope scope;
            TimelineScope timeline;
            NCCLPhase(const Audit::NCCLSubmission &submission, Audit::Activity activity, const char *name) noexcept
                : scope(submission.origin, activity), timeline(name, submission.id) {}
        };
#    endif
        void CheckNCCL(ncclResult_t error)
        {
            DNDS_check_throw_info(error == ncclSuccess, ncclGetErrorString(error));
        }
        template <class T>
        Buffer Upload(const std::vector<T> &values, Device device)
        {
            auto host = Buffer::Allocate(CheckedSize::Multiply(values.size(), sizeof(T)));
            {
                auto write = host.Write();
                std::copy(values.begin(), values.end(), write.template View<T>().data);
            }
            auto result = Buffer::Allocate(host.Bytes(), device);
            Copy(host, result, {device, nullptr}).Wait();
            return result;
        }
    }
    struct NCCLTransferProvider::State
    {
        struct Binding;
        struct Allreduce;
        struct Pending final : ExecutionProgress
        {
            std::shared_ptr<State> owner;
            std::shared_ptr<const void> binding;
            std::atomic<bool> retired{false};
            std::exception_ptr failure;

            Pending(std::shared_ptr<State> state, std::shared_ptr<const void> resource)
                : owner(std::move(state)), binding(std::move(resource)) {}
            bool Poll() override
            {
                // Only the controller polls and releases the communicator. The
                // event observer publishes the failure before setting retired.
                const bool done = retired.load(std::memory_order_acquire);
                try
                {
                    owner->Check();
                }
                catch (...)
                {
                    MPI::Abort(owner->control, "managed NCCL asynchronous failure");
                }
                if (!done)
                    return false;
                if (failure)
                    MPI::Abort(owner->control, "managed NCCL retirement failed");
                binding.reset();
                owner.reset();
                return true;
            }
        };
        Device device;
        std::shared_ptr<CommunicationContext> controlOwner;
        MPI_Comm control = MPI_COMM_NULL;
        const std::thread::id controller = std::this_thread::get_id();
        ncclComm_t comm = nullptr;
        ncclUniqueId identity;
        std::mutex submission;
        std::atomic<bool> aborted{false};
        void Abort() noexcept
        {
            if (comm && !aborted.exchange(true))
                ncclCommAbort(comm);
        }
        void Check() const
        {
            DNDS_check_throw_info(!aborted.load(), "NCCL communicator was aborted");
            ncclResult_t error;
            CheckNCCL(ncclCommGetAsyncError(comm, &error));
            CheckNCCL(error);
        }
        ~State()
        {
            // NCCL/MPI disposal is controller work, even when a CPU worker
            // observes the device event that retires the numerical accesses.
            if (std::this_thread::get_id() != controller)
                std::terminate();
            if (comm && !aborted.load())
                ncclCommDestroy(comm);
        }
    };
    struct NCCLTransferProvider::State::Binding final : Detail::TransferProviderBinding,
                                                        std::enable_shared_from_this<Binding>
    {
        struct Peer
        {
            size_t sendOffset = 0, receiveOffset = 0, sendBytes = 0, receiveBytes = 0;
        };
        std::shared_ptr<State> owner;
        TransferPayload payload;
        Buffer source, destination, send, receive, packRows, unpackRows, fields;
        std::vector<Peer> peers;
        index packCount = 0, unpackCount = 0, fieldCount = 0;
        bool packed;
        mutable std::atomic<bool> manualActive{false};
        Binding(std::shared_ptr<State> state, const TransferPayload &description, Buffer src, Buffer dst, bool packing)
            : owner(std::move(state)), payload(description), source(std::move(src)), destination(std::move(dst)), packed(packing) {}

        void Prepare(const std::string &channel)
        {
            const auto extent = payload.schema.Extent();
            peers.resize(payload.route.SendRows().size());
            std::vector<Detail::DevicePackRow> gather, scatter;
            index sendElements = 0, receiveElements = 0;
            auto compile = [&](const auto &rows, const RowLayout &layout, std::vector<Detail::DevicePackRow> &metadata,
                               index &elements, size_t &offset, size_t &bytes)
            {
                const index begin = elements;
                index first = -1;
                for (auto iRow : rows)
                {
                    const auto width = index(layout.RowSize(iRow));
                    DNDS_check_throw_info(width <= INT64_MAX - elements, "NCCL packed extent overflow");
                    const auto base = width ? layout.ElementOffset(iRow, 0) : 0;
                    if (width)
                    {
                        if (first < 0)
                            first = base;
                        DNDS_check_throw_info(packed || ((width == 1 || layout.ComponentStride() == 1) && base == first + elements - begin),
                                              "NCCL Direct requires contiguous rows; select DevicePacked");
                    }
                    metadata.push_back({base, layout.ComponentStride(), elements, width});
                    elements += width;
                }
                offset = CheckedSize::Multiply(size_t(packed ? begin : std::max(index(0), first)), extent);
                bytes = CheckedSize::Multiply(size_t(elements - begin), extent);
            };
            for (index peer = 0; peer < index(peers.size()); ++peer)
            {
                auto &p = peers[peer];
                compile(payload.route.SendRows()[peer], payload.source, gather, sendElements, p.sendOffset, p.sendBytes);
                compile(payload.route.ReceiveRows()[peer], payload.destination, scatter, receiveElements, p.receiveOffset, p.receiveBytes);
            }
            if (!packed)
            {
                size_t next = 0;
                for (const auto &field : payload.schema.Fields())
                {
                    DNDS_check_throw_info(field.offset == next, "NCCL Direct requires a fully described contiguous schema");
                    next = CheckedSize::Add(next, CheckedSize::Multiply(field.count, ElementSchema::ScalarBytes(field.scalar)));
                }
                DNDS_check_throw_info(next == extent, "NCCL Direct cannot transmit omitted POD fields; select DevicePacked");
                return;
            }
            std::vector<Detail::DevicePackField> wordFields;
            for (const auto &field : payload.schema.Fields())
                wordFields.push_back({index(field.offset), index(CheckedSize::Multiply(field.count, ElementSchema::ScalarBytes(field.scalar)))});
            packCount = index(gather.size());
            unpackCount = index(scatter.size());
            fieldCount = index(wordFields.size());
            packRows = Upload(gather, owner->device);
            unpackRows = Upload(scatter, owner->device);
            fields = Upload(wordFields, owner->device);
            const auto sendBytes = CheckedSize::Multiply(size_t(sendElements), extent);
            const auto receiveBytes = CheckedSize::Multiply(size_t(receiveElements), extent);
            DNDS_check_throw_info(sendBytes <= size_t(INT64_MAX) && receiveBytes <= size_t(INT64_MAX), "NCCL packed byte extent exceeds signed indexing");
            send = Buffer::Allocate(sendBytes, owner->device);
            receive = Buffer::Allocate(receiveBytes, owner->device);
            const auto name = "Runtime/NCCL/" + channel;
            packRows.SetDiagnosticName(name + "/packRows", DNDS_ALLOCATION_SITE());
            unpackRows.SetDiagnosticName(name + "/unpackRows", DNDS_ALLOCATION_SITE());
            fields.SetDiagnosticName(name + "/packedFields", DNDS_ALLOCATION_SITE());
            send.SetDiagnosticName(name + "/send", DNDS_ALLOCATION_SITE());
            receive.SetDiagnosticName(name + "/receive", DNDS_ALLOCATION_SITE());
        }
        void Launch(ExecutionContext context, const void *input, void *output) const
        {
            DNDS_check_throw_info(payload.route.Valid(), "NCCL row mapping is stale");
            DNDS_check_throw_info(context.device == owner->device, "NCCL execution placement mismatch");
            ::DNDS::Device::CUDADeviceScope deviceScope(owner->device.ordinal);
            std::lock_guard<std::mutex> lock(owner->submission);
            owner->Check();
            try
            {
                if (packed)
                    Detail::LaunchDevicePacking(context, input, send.LegacyPointer(),
                                                static_cast<const Detail::DevicePackRow *>(packRows.LegacyPointer()), packCount,
                                                static_cast<const Detail::DevicePackField *>(fields.LegacyPointer()), fieldCount, index(payload.schema.Extent()), false);
                const auto *src = static_cast<const uint8_t *>(packed ? send.LegacyPointer() : input);
                auto *dst = static_cast<uint8_t *>(packed ? receive.LegacyPointer() : output);
                CheckNCCL(ncclGroupStart());
                ncclResult_t error = ncclSuccess;
                auto remember = [&](ncclResult_t result)
                { if (error == ncclSuccess) error = result; };
                for (index peer = 0; peer < index(peers.size()); ++peer)
                {
                    const auto &p = peers[peer];
                    if (p.receiveBytes)
                        remember(ncclRecv(dst + p.receiveOffset, p.receiveBytes, ncclUint8, int(peer), owner->comm, ::DNDS::Runtime::CUDAStream(context)));
                    if (p.sendBytes)
                        remember(ncclSend(src + p.sendOffset, p.sendBytes, ncclUint8, int(peer), owner->comm, ::DNDS::Runtime::CUDAStream(context)));
                }
                remember(ncclGroupEnd());
                CheckNCCL(error);
                if (packed)
                    Detail::LaunchDevicePacking(context, receive.LegacyPointer(), output,
                                                static_cast<const Detail::DevicePackRow *>(unpackRows.LegacyPointer()), unpackCount,
                                                static_cast<const Detail::DevicePackField *>(fields.LegacyPointer()), fieldCount, index(payload.schema.Extent()), true);
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("solver NCCL launch failed");
                owner->Abort();
                throw;
            }
        }
        struct Operation final : Detail::TransferProviderOperation
        {
            std::shared_ptr<const Binding> binding;
            Detail::TransferAccess source, destination, send, receive;
            Completion completion;
            std::exception_ptr error;
            bool finished = false, manual = false;
#    ifdef DNDS_COMMUNICATION_AUDIT
            const Audit::NCCLSubmission audit;
#    endif
            Operation(std::shared_ptr<const Binding> b, ExecutionContext context, bool scheduled, bool exclusive, bool checked = false)
                : binding(std::move(b)), manual(exclusive)
            {
                DNDS_check_throw_info(context.device == binding->owner->device && binding->payload.route.Valid(), "NCCL execution placement or row mapping mismatch");
                if (manual)
                    DNDS_check_throw_info(!binding->manualActive.exchange(true), "NCCL binding has an active manual operation");
                else
                    DNDS_check_throw_info(!binding->manualActive.load(), "NCCL binding has an active manual operation");
                try
                {
                    auto src = binding->source, dst = binding->destination;
                    source.Acquire(src, context, false, scheduled, checked);
                    destination.Acquire(dst, context, true, scheduled, checked);
                    if (binding->packed)
                    {
                        auto packedSend = binding->send, packedReceive = binding->receive;
                        send.Acquire(packedSend, context, true, scheduled, checked);
                        receive.Acquire(packedReceive, context, true, scheduled, checked);
                    }
                }
                catch (...)
                {
                    source.CancelUnmodified();
                    destination.CancelUnmodified();
                    send.CancelUnmodified();
                    receive.CancelUnmodified();
                    if (manual)
                        binding->manualActive = false;
                    throw;
                }
            }
            void SubmitRows(const ExecutionContext &context)
            {
#    ifdef DNDS_COMMUNICATION_AUDIT
                const NCCLPhase post(audit, Audit::Activity::Callback, "Communication/NCCL/GroupPost");
#    endif
                binding->Launch(context, source.View<uint8_t>().data, destination.View<uint8_t>().data);
            }
            void Retire(std::exception_ptr failure) noexcept
            {
#    ifdef DNDS_COMMUNICATION_AUDIT
                const NCCLPhase retire(audit, Audit::Activity::Progress, "Communication/NCCL/GroupRetire");
#    endif
                error = failure;
                if (!error)
                    try
                    {
                        binding->owner->Check();
                    }
                    catch (...)
                    {
                        error = std::current_exception();
                        // Managed progress reports this terminal failure on
                        // the controller; an event observer may be a worker.
                    }
                source.pending.Complete(!error);
                destination.pending.Complete(!error);
                send.pending.Complete(!error);
                receive.pending.Complete(!error);
                finished = true;
            }
            bool Finished() const noexcept override { return finished; }
            void FailAndRetire(std::exception_ptr failure) noexcept
            {
#    ifdef DNDS_COMMUNICATION_AUDIT
                const NCCLPhase retire(audit, Audit::Activity::Progress, "Communication/NCCL/GroupFailure");
#    endif
                MPI::AbortIfSolverFailure("solver NCCL completion failed");
                if (!error)
                    error = std::move(failure);
                binding->owner->Abort();
                try
                {
                    source.Fail();
                }
                catch (...)
                {
                }
                try
                {
                    destination.Fail();
                }
                catch (...)
                {
                }
                try
                {
                    send.Fail();
                }
                catch (...)
                {
                }
                try
                {
                    receive.Fail();
                }
                catch (...)
                {
                }
                finished = true;
                if (manual)
                    binding->manualActive = false;
            }
            void WaitDestinationReady() override { Wait(); }
            void Wait() override
            {
                if (error)
                    std::rethrow_exception(error);
                if (finished)
                    return;
                try
                {
                    while (!completion.Ready())
                    {
                        binding->owner->Check();
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                    }
                    binding->owner->Check();
#    ifdef DNDS_COMMUNICATION_AUDIT
                    const NCCLPhase retire(audit, Audit::Activity::Progress, "Communication/NCCL/GroupRetire");
#    endif
                    source.Wait();
                    destination.Wait();
                    send.Wait();
                    receive.Wait();
                }
                catch (...)
                {
                    FailAndRetire(std::current_exception());
                    std::rethrow_exception(error);
                }
                finished = true;
                if (manual)
                    binding->manualActive = false;
            }
            bool Test() override
            {
                if (error)
                    std::rethrow_exception(error);
                try
                {
                    binding->owner->Check();
                    if (!finished && !completion.Ready())
                        return false;
                }
                catch (...)
                {
                    FailAndRetire(std::current_exception());
                    std::rethrow_exception(error);
                }
                Wait();
                return true;
            }
        };
        std::unique_ptr<Detail::TransferProviderOperation> Begin(ExecutionContext context, bool scheduled) const override
        {
            auto op = std::make_unique<Operation>(shared_from_this(), context, scheduled, true);
            try
            {
                op->SubmitRows(context);
                op->completion = Completion::Record(context);
                op->source.Complete(op->completion);
                op->destination.Complete(op->completion);
                if (packed)
                {
                    op->send.Complete(op->completion);
                    op->receive.Complete(op->completion);
                }
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("solver NCCL operation failed before completion");
                auto error = std::current_exception();
                // A failed immediate launch may have submitted packing before
                // producing its completion event. Drain that prefix too before
                // releasing immediate read/write access. Scheduled Fail also
                // retains this rule through its supplied context.
                try
                {
                    Completion::Record(context).Wait();
                }
                catch (...)
                {
                }
                try
                {
                    op->source.Fail();
                }
                catch (...)
                {
                }
                try
                {
                    op->destination.Fail();
                }
                catch (...)
                {
                }
                try
                {
                    op->send.Fail();
                }
                catch (...)
                {
                }
                try
                {
                    op->receive.Fail();
                }
                catch (...)
                {
                }
                manualActive = false;
                std::rethrow_exception(error);
            }
            return op;
        }
        void Enqueue(EagerEngine &engine, const ExecutionStream &stream) const override
        {
            auto pending = std::make_shared<State::Pending>(owner, shared_from_this());
            engine.RegisterProgress(pending); // Before issuing any native work.
            try
            {
                auto op = std::make_shared<Operation>(shared_from_this(), stream.Context(), true, false, engine.ChecksAccess());
                engine.SubmitOperation(stream, [op](ExecutionContext context)
                                       {
                                       op->source.pending.Validate();
                                       op->destination.pending.Validate();
                                       op->SubmitRows(context); }, [op, pending](std::exception_ptr error) noexcept
                                       {
                                       op->Retire(error);
                                       pending->failure = op->error;
                                       op->binding.reset(); // pending is the controller-side anchor.
                                       pending->retired.store(true, std::memory_order_release); }, packed ? std::vector<ScheduledBufferAccess>{{source, AccessMode::Read}, {destination, AccessMode::Write}, {send, AccessMode::Write}, {receive, AccessMode::Write}} : std::vector<ScheduledBufferAccess>{{source, AccessMode::Read}, {destination, AccessMode::Write}});
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("managed NCCL submission rejected");
                pending->retired.store(true, std::memory_order_release); // No accepted command.
                throw;
            }
        }
    };

    struct NCCLTransferProvider::State::Allreduce final : GlobalReductionBinding, std::enable_shared_from_this<Allreduce>
    {
        std::shared_ptr<State> owner;
        Buffer source, destination;
        size_t count = 0, scalarBytes = 0;
        ncclDataType_t type{};
        ncclRedOp_t operation{};

        StreamEvent Submit(EagerEngine &engine, const ExecutionStream &stream) const override
        {
            const auto context = stream.Context();
            DNDS_check_throw_info(engine.Owns(stream) && context.device == owner->device &&
                                      std::this_thread::get_id() == owner->controller,
                                  "NCCL collective stream or controller differs");
            const bool inPlace = Detail::SameBufferOperand(source, destination);
            struct Operands
            {
                ScheduledAccess source, destination;
#    ifdef DNDS_COMMUNICATION_AUDIT
                const Audit::NCCLSubmission audit;
#    endif
            };
            auto operands = std::make_shared<Operands>();
            auto pending = std::make_shared<Pending>(owner, shared_from_this());
            engine.RegisterProgress(pending);
            try
            {
                std::vector<ScheduledBufferAccess> accesses;
                if (!inPlace)
                {
                    operands->source = source.Reserve(AccessMode::Read, context.device, engine.ChecksAccess());
                    accesses.emplace_back(source, AccessMode::Read);
                }
                const auto mode = inPlace ? AccessMode::ReadWrite : AccessMode::Write;
                operands->destination = destination.Reserve(mode, context.device, engine.ChecksAccess());
                accesses.emplace_back(destination, mode);
                // The pending record pins this binding until controller retirement.
                engine.SubmitOperation(stream, [this, operands, inPlace](ExecutionContext ctx)
                                       {
                    if (!inPlace) operands->source.Validate();
                    operands->destination.Validate();
                    if (!count) return;
#    ifdef DNDS_COMMUNICATION_AUDIT
                    const NCCLPhase post(operands->audit, Audit::Activity::Callback, "Communication/NCCL/AllreducePost");
#    endif
                    auto *out = operands->destination.Pointer(scalarBytes, scalarBytes);
                    const auto *in = inPlace ? out : operands->source.Pointer(scalarBytes, scalarBytes);
                    ::DNDS::Device::CUDADeviceScope deviceScope(ctx.device.ordinal);
                    std::lock_guard<std::mutex> lock(owner->submission);
                    owner->Check();
                    CheckNCCL(ncclAllReduce(in, out, count, type, operation, owner->comm, CUDAStream(ctx))); }, [operands, pending](std::exception_ptr error) noexcept
                                       {
#    ifdef DNDS_COMMUNICATION_AUDIT
                    const NCCLPhase retire(operands->audit, Audit::Activity::Progress, "Communication/NCCL/AllreduceRetire");
#    endif
                    operands->source.Complete(!error);
                    operands->destination.Complete(!error);
                    pending->failure = error;
                    pending->retired.store(true, std::memory_order_release); }, std::move(accesses));
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("solver NCCL allreduce submission rejected");
                pending->retired.store(true, std::memory_order_release);
                throw;
            }
            return stream.Record();
        }
    };

    std::shared_ptr<const GlobalReductionBinding> NCCLTransferProvider::BindAllreduceBuffers(
        Buffer src, Buffer dst, const RowLayout &in, const RowLayout &out, ElementScalar scalar, Reduction op,
        OptionalRef<std::string> description) const
    {
        auto result = std::make_shared<State::Allreduce>();
        result->owner = _state;
        const auto comm = _state->control;
        const size_t scalarBytes = scalar == ElementScalar::F32   ? 4
                                   : scalar == ElementScalar::F64 ? 8
                                   : scalar == ElementScalar::I32 ? 4
                                   : scalar == ElementScalar::I64 ? 8
                                                                  : 0;
        const bool bytesMatch = scalarBytes != 0 && in.Elements() <= SIZE_MAX / scalarBytes &&
                                src.Bytes() == in.Elements() * scalarBytes &&
                                dst.Bytes() == out.Elements() * scalarBytes;
        const bool valid = src.Identity() && dst.Identity() &&
                           src.GetDevice() == _state->device && dst.GetDevice() == _state->device &&
                           in.Kind() == RowLayoutKind::Table && out.Kind() == RowLayoutKind::Table &&
                           in.Width() == in.Stride() && out.Width() == out.Stride() &&
                           in.Width() == out.Width() && in.Rows() == out.Rows() && bytesMatch &&
                           (Detail::IndependentBuffers(src, dst) || Detail::SameBufferOperand(src, dst)) &&
                           (op == Reduction::Sum || op == Reduction::Min || op == Reduction::Max);
        std::array<uint64_t, 4> descriptor{uint64_t(scalar), uint64_t(op), uint64_t(in.Rows()), uint64_t(in.Width())};
        if (description)
        {
            // CreateBatch agrees all slots, including retained communicator
            // identities, together before publishing any bindings.
            DNDS_check_throw_info(valid, "invalid compact NCCL reduction table");
            for (auto value : descriptor)
                *description += std::to_string(value) + ",";
        }
        else
        {
            auto reference = descriptor;
            auto identity = _state->identity;
            MPI_Bcast(reference.data(), int(reference.size()), MPI_UINT64_T, 0, comm);
            MPI_Bcast(&identity, sizeof(identity), MPI_BYTE, 0, comm);
            CommunicationDetail::RequireAll(valid && reference == descriptor && !std::memcmp(&identity, &_state->identity, sizeof(identity)),
                                            comm, "NCCL allreduce requires matching scalar, operation, compact table shapes and provider");
        }
        result->source = std::move(src);
        result->destination = std::move(dst);
        result->count = in.Elements();
        result->scalarBytes = ElementSchema::ScalarBytes(scalar);
        switch (scalar)
        {
        case ElementScalar::I32:
            result->type = ncclInt32;
            break;
        case ElementScalar::I64:
            result->type = ncclInt64;
            break;
        case ElementScalar::F32:
            result->type = ncclFloat32;
            break;
        case ElementScalar::F64:
            result->type = ncclFloat64;
            break;
        default:
            DNDS_check_throw_info(false, "unsupported NCCL allreduce scalar");
        }
        result->operation = op == Reduction::Sum ? ncclSum : op == Reduction::Max ? ncclMax
                                                                                  : ncclMin;
        return result;
    }

    bool NCCLTransferProvider::Available() { return true; }
    void NCCLTransferProvider::CheckAsyncError() const { _state->Check(); }
    void NCCLTransferProvider::Abort() const noexcept { _state->Abort(); }
    std::shared_ptr<NCCLTransferProvider> NCCLTransferProvider::Create(MPI_Comm comm, Runtime::Device device)
    {
        return Create(CommunicationContext::Duplicate(comm), device);
    }
    std::shared_ptr<const CommunicationContext> NCCLTransferProvider::ControlContext() const { return _state->controlOwner; }
    std::shared_ptr<NCCLTransferProvider> NCCLTransferProvider::Create(std::shared_ptr<CommunicationContext> context, Runtime::Device device)
    {
        DNDS_check_throw_info(context, "NCCL setup needs a communication context");
        const MPIInfo control(context->Communicator());
        return CreateBatch(control, device, {{std::move(context), {}, {}}}).front();
    }
    std::vector<std::shared_ptr<NCCLTransferProvider>> NCCLTransferProvider::CreateBatch(
        const MPIInfo &control, Runtime::Device device, const std::vector<Setup> &requests)
    {
        const auto n = requests.size();
        const int count = n <= INT_MAX / sizeof(ncclUniqueId) ? int(n) : -1;
        const bool initialize = std::any_of(requests.begin(), requests.end(), [](const Setup &r)
                                            { return r.context && !r.reuse; });
        std::array<int, 3> range{count, -count, !initialize};
        MPI::AllreduceInPlace<MPI::Reduction::Min>(range, control.comm);
        DNDS_check_throw_info(range[0] >= 0 && range[0] == -range[1], "inconsistent NCCL setup slot count");
        std::vector<std::shared_ptr<NCCLTransferProvider>> providers;
        std::vector<std::shared_ptr<const GlobalReductionBinding>> bindings;
        std::vector<MPI::GroupDescription> descriptions;
        std::vector<MPIInfo> members;
        std::vector<unsigned char> ids;
        std::optional<::DNDS::Device::CUDADeviceScope> active;
        MPI::LocalStage(control, [&]
                        {
            providers.resize(n);
            members.resize(n);
            descriptions.resize(n);
            if (!range[2])
                ids.resize(n * sizeof(ncclUniqueId));
            for (size_t i = 0; i < n; ++i)
            {
                const auto &r = requests[i];
                if (!r.context)
                {
                    DNDS_check_throw_info(!r.reuse && r.reductions.empty(), "nonmember supplied NCCL resources");
                    continue;
                }
                if (!active)
                {
                    int devices = 0;
                    DNDS_check_throw_info(device.space == MemorySpace::CUDA && device.ordinal >= 0 &&
                                              cudaGetDeviceCount(&devices) == cudaSuccess && device.ordinal < devices,
                                          "NCCL setup needs a valid rank-local CUDA device");
                    active.emplace(device.ordinal);
                }
                const auto comm = r.context->Communicator();
                int inter = 0;
                DNDS_check_throw_info(comm != MPI_COMM_NULL && MPI_Comm_test_inter(comm, &inter) == MPI_SUCCESS && !inter,
                                      "NCCL setup needs an intracommunicator");
                const auto &group = members[i] = MPIInfo(comm);
                auto &d = descriptions[i];
                d.members = group.size;
                d.leader = group.rank == 0;
                for (int rank : MPI::ControlRanks(comm, group.size, control.comm))
                    d.bytes += std::to_string(rank) + ",";
                if (r.reuse)
                {
                    const auto &state = *r.reuse->_state;
                    int relation = MPI_UNEQUAL;
                    DNDS_check_throw_info(state.device == device && state.controller == std::this_thread::get_id() &&
                                              MPI_Comm_compare(state.control, comm, &relation) == MPI_SUCCESS &&
                                              (relation == MPI_IDENT || relation == MPI_CONGRUENT),
                                          "retained NCCL provider has a different device, controller or rank order");
                    state.Check();
                    providers[i] = r.reuse;
                    d.bytes += "retained," + r.reuse->BatchIdentity();
                }
                else
                {
                    auto state = std::make_shared<State>();
                    state->controlOwner = r.context;
                    state->control = comm;
                    state->device = device;
                    providers[i].reset(new NCCLTransferProvider(std::move(state)));
                    d.bytes += "new,";
                }
                for (const auto &field : r.reductions)
                {
                    DNDS_check_throw_info(field.table && field.table->IsValid(), "missing NCCL reduction table");
                    const auto &layout = field.table->Layout();
                    const auto data = field.table->Values();
                    bindings.push_back(providers[i]->BindAllreduceBuffers(data, data, layout, layout,
                                                                          field.scalar, field.op, std::ref(d.bytes)));
                }
            } }, "invalid NCCL setup request on another rank");
        MPI::AgreeGroupDescriptions(control, descriptions);
        if (!ids.empty())
        {
            // Each lane has exactly one leader. Publish their binary IDs in
            // one control round, including for disjoint and permuted groups.
            MPI::LocalStage(control, [&]
                            {
                for (size_t i = 0; i < n; ++i)
                    if (descriptions[i].leader && !requests[i].reuse)
                    {
                        auto &id = providers[i]->_state->identity;
                        CheckNCCL(ncclGetUniqueId(&id));
                        std::memcpy(ids.data() + i * sizeof(id), &id, sizeof(id));
                    } }, "NCCL communicator identifier failed on another rank");
            MPI::AllreduceInPlace<MPI::Reduction::Max>(MPI::ContiguousView<unsigned char>{ids.data(), ids.size()}, control.comm);
        }
        if (initialize)
        {
            // InitRank can synchronize peers. Queue every independent lane
            // before the external join. No allocation, MPI or binding occurs
            // inside the group. A failed post can strand a peer in GroupEnd.
            if (const auto status = ncclGroupStart(); status != ncclSuccess)
                MPI::Abort(control.comm, "NCCL setup group failed", ncclGetErrorString(status));
            for (size_t i = 0; i < n; ++i)
                if (providers[i] && !requests[i].reuse)
                {
                    auto &s = *providers[i]->_state;
                    std::memcpy(&s.identity, ids.data() + i * sizeof(s.identity), sizeof(s.identity));
                    const auto status = ncclCommInitRank(&s.comm, members[i].size, s.identity, members[i].rank);
                    if (status != ncclSuccess)
                        MPI::Abort(control.comm, "NCCL communicator setup failed", ncclGetErrorString(status));
                }
            if (const auto status = ncclGroupEnd(); status != ncclSuccess)
                MPI::Abort(control.comm, "NCCL setup join failed", ncclGetErrorString(status));
        }
        size_t next = 0;
        for (const auto &r : requests)
            for (const auto &field : r.reductions)
                field.binding = std::move(bindings[next++]);
        return providers;
    }
    std::string NCCLTransferProvider::BatchIdentity() const
    {
        return {reinterpret_cast<const char *>(&_state->identity), sizeof(_state->identity)};
    }
    std::shared_ptr<Detail::TransferProviderBinding> NCCLTransferProvider::BindLocal(
        const TransferPayload &payload, Buffer source, Buffer destination,
        TransferTransport transport, const TransferOptions &options) const
    {
        int comparison = MPI_UNEQUAL;
        MPI_Comm_compare(payload.route.Communicator(), _state->control, &comparison);
        const auto extent = payload.schema.Extent();
        const bool valid = !_state->aborted.load() && (comparison == MPI_IDENT || comparison == MPI_CONGRUENT) && !options.context && options.tag == 0 &&
                           !payload.route.HasCollisions() && payload.route.Valid() &&
                           (transport == TransferTransport::Direct || transport == TransferTransport::DevicePacked) &&
                           Detail::IndependentBuffers(source, destination) &&
                           source.GetDevice() == _state->device && destination.GetDevice() == _state->device &&
                           extent && extent <= size_t(INT64_MAX) && !payload.schema.Fields().empty() &&
                           source.Bytes() <= size_t(INT64_MAX) && destination.Bytes() <= size_t(INT64_MAX) &&
                           source.Bytes() / extent == payload.source.Elements() && source.Bytes() % extent == 0 &&
                           destination.Bytes() / extent == payload.destination.Elements() && destination.Bytes() % extent == 0;
        DNDS_check_throw_info(valid, "invalid NCCL binding: context/tag, collision, schema, layout, placement or communicator");
        auto binding = std::make_shared<State::Binding>(_state, payload, std::move(source), std::move(destination), transport == TransferTransport::DevicePacked);
        binding->Prepare(options.channel);
        return binding;
    }
    std::shared_ptr<Detail::TransferProviderBinding> NCCLTransferProvider::Bind(
        const TransferPayload &payload, Buffer source, Buffer destination, std::shared_ptr<const Reducer> reducer,
        TransferTransport transport, const TransferOptions &options, bool layoutsValid) const
    {
        // Congruent MPI groups do not establish NCCL communicator identity.
        auto identity = _state->identity;
        MPI_Bcast(&identity, sizeof(identity), MPI_BYTE, 0, payload.route.Communicator());
        std::shared_ptr<Detail::TransferProviderBinding> binding;
        CommunicationDetail::LocalStage(payload.route.Communicator(), true, [&]
                                        {
            DNDS_check_throw_info(layoutsValid && !reducer && std::memcmp(&identity, &_state->identity, sizeof(identity)) == 0,
                                  "invalid NCCL binding: layout, reducer or provider identity");
            binding = BindLocal(payload, std::move(source), std::move(destination), transport, options); }, "invalid NCCL binding or workspace on another rank");
        return binding;
    }
#else
    struct NCCLTransferProvider::State
    {
    };
    std::shared_ptr<const GlobalReductionBinding> NCCLTransferProvider::BindAllreduceBuffers(
        Buffer, Buffer, const RowLayout &, const RowLayout &, ElementScalar, Reduction, OptionalRef<std::string>) const
    {
        DNDS_check_throw_info(false, "NCCL provider is unavailable");
        return {};
    }
    bool NCCLTransferProvider::Available() { return false; }
    std::vector<std::shared_ptr<NCCLTransferProvider>> NCCLTransferProvider::CreateBatch(
        const MPIInfo &, Runtime::Device, const std::vector<Setup> &)
    {
        DNDS_check_throw_info(false, "NCCL provider is unavailable; configure DNDS_USE_CUDA and DNDS_USE_NCCL");
        return {};
    }
    void NCCLTransferProvider::CheckAsyncError() const { DNDS_check_throw_info(false, "NCCL provider is unavailable"); }
    void NCCLTransferProvider::Abort() const noexcept {}
    std::shared_ptr<NCCLTransferProvider> NCCLTransferProvider::Create(MPI_Comm, Runtime::Device)
    {
        DNDS_check_throw_info(false, "NCCL provider is unavailable; configure DNDS_USE_CUDA and DNDS_USE_NCCL");
        return {};
    }
    std::shared_ptr<NCCLTransferProvider> NCCLTransferProvider::Create(std::shared_ptr<CommunicationContext>, Runtime::Device)
    {
        DNDS_check_throw_info(false, "NCCL provider is unavailable; configure DNDS_USE_CUDA and DNDS_USE_NCCL");
        return {};
    }
    std::shared_ptr<const CommunicationContext> NCCLTransferProvider::ControlContext() const { return {}; }
    std::string NCCLTransferProvider::BatchIdentity() const { return {}; }
    std::shared_ptr<Detail::TransferProviderBinding> NCCLTransferProvider::BindLocal(
        const TransferPayload &, Buffer, Buffer, TransferTransport, const TransferOptions &) const
    {
        DNDS_check_throw_info(false, "NCCL provider is unavailable");
        return {};
    }
    std::shared_ptr<Detail::TransferProviderBinding> NCCLTransferProvider::Bind(
        const TransferPayload &, Buffer, Buffer, std::shared_ptr<const Reducer>, TransferTransport, const TransferOptions &, bool) const
    {
        DNDS_check_throw_info(false, "NCCL provider is unavailable");
        return {};
    }
#endif
    NCCLTransferProvider::NCCLTransferProvider(std::shared_ptr<State> state) : _state(std::move(state)) {}
}
