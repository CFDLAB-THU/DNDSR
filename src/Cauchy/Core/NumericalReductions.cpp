#include "Cauchy/Core/RankExecution.hpp"
#include "Cauchy/Core/NumericalReductions.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"
#include "DNDS/Runtime/Execution/EagerCopy.hpp"
#include "DNDS/Runtime/Storage/BufferAlias.hpp"
#include "DNDS/Runtime/Communication/CollectiveValidation.hpp"
#include "DNDS/Runtime/Communication/MPIProgress.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    namespace
    {
        // A compact resident reduce-scatter followed by the reverse route.
        // Each scalar has one owner. Both phases exchange contiguous CUDA
        // buffers via the same MPI progress path used for numerical halos.
        // The rank-ordered fold runs in the device unpack kernel. No MPI
        // implementation-specific host reduction of device pointers is needed.
        class DeviceMPIReduction final : public R::GlobalReductionBinding
        {
            std::shared_ptr<R::CommunicationContext> _context;
            std::vector<R::TransferBinding> _fold, _publish;
            std::vector<std::pair<R::Buffer, R::Buffer>> _copies;

            // Every portable send must progress before the first receive
            // wait. Only the completed device buffers cross to the next round.
            void Exchange(R::EagerEngine &engine, const R::ExecutionStream &stream,
                          const std::vector<R::TransferBinding> &fields) const
            {
                std::vector<const R::TransferBinding *> bindings;
                R::StreamEvent ready;
                std::exception_ptr failure;
                try
                {
                    for (const auto &field : fields)
                        bindings.push_back(&field);
                    ready = stream.Record();
                }
                catch (...)
                {
                    MPI::AbortIfSolverFailure("device reduction preparation failed");
                    failure = std::current_exception();
                }
                auto pending = R::TransferBatch::SubmitAfter(*_context, engine, stream, std::move(ready), bindings, failure);
                try
                {
                    R::MPIProgress::EnqueueWait(stream, pending);
                }
                catch (...)
                {
                    MPI::AbortCaught(_context->Communicator(), "device reduction failed after posting");
                }
            }

        public:
            explicit DeviceMPIReduction(std::shared_ptr<R::CommunicationContext> context)
                : _context(std::move(context)) {}
            template <typename T>
            void Add(const R::Array<T> &source, const R::Array<T> &destination, R::Reduction op)
            {
                const MPIInfo mpi(_context->Communicator());
                const auto src = source.Storage(), dst = destination.Storage();
                const auto &a = source.Layout(), &b = destination.Layout();
                const auto device = source.GetDevice();
                const bool valid = a.Kind() == R::RowLayoutKind::Table && b.Kind() == a.Kind() &&
                                   a.Rows() == b.Rows() && a.Stride() == a.Width() && b.Stride() == b.Width() && b.Width() == a.Width() &&
                                   destination.GetDevice() == device && device.space == R::MemorySpace::CUDA &&
                                   (R::Detail::IndependentBuffers(src, dst) || R::Detail::SameBufferOperand(src, dst)) &&
                                   (op == R::Reduction::Sum || op == R::Reduction::Min || op == R::Reduction::Max);
                std::array<uint64_t, 4> signature{uint64_t(a.Rows()), uint64_t(a.Width()), sizeof(T), uint64_t(op)};
                auto reference = signature;
                MPI_Bcast(reference.data(), int(reference.size()), MPI_UINT64_T, 0, mpi.comm);
                R::CommunicationDetail::RequireAll(valid && reference == signature, mpi.comm, "resident MPI reduction requires matching compact CUDA tables");
                const index count = index(a.Elements());
                if (mpi.size == 1 || !count)
                {
                    if (count && !R::Detail::SameBufferOperand(src, dst))
                        _copies.emplace_back(src, dst);
                    return;
                }
                const index own = count / mpi.size + (mpi.rank < count % mpi.size);
                std::vector<std::vector<index>> sends(mpi.size), receives(mpi.size);
                for (index j = 0; j < count; ++j)
                    sends[j % mpi.size].push_back(j);
                for (auto &peer : receives)
                    for (index j = 0; j < own; ++j)
                        peer.push_back(j);
                const auto route = R::RowTransferPlan::Known(_context, count, own, std::move(sends), std::move(receives));
                const auto flat = R::RowLayout::Dense(count, 1);
                const R::Array<T> partial(R::RowLayout::Dense(own, 1), device);
                const auto schema = R::ElementSchema::Arithmetic<T>();
                const auto reducer = R::Reducer::Builtin<T>(op, R::DestinationInit::Identity);
                _fold.push_back(R::PayloadPlan(route, flat, partial.Layout(), schema).Bind(src, partial.Storage(), reducer, R::TransferTransport::DevicePacked));
                _publish.push_back(R::PayloadPlan(route.Reverse(), partial.Layout(), flat, schema).Bind(partial.Storage(), dst, R::TransferTransport::DevicePacked));
            }
            R::StreamEvent Submit(R::EagerEngine &engine, const R::ExecutionStream &stream) const override
            {
                for (const auto &copy : _copies)
                {
                    auto output = copy.second;
                    R::CopyAsync(engine, stream, copy.first, output);
                }
                if (!_fold.empty())
                {
                    Exchange(engine, stream, _fold);
                    Exchange(engine, stream, _publish);
                }
                return stream.Record();
            }
        };
        // Controller agreements are small. A fixed prepared extent also handles
        // longer diagnostics in chunks without binding a new collective mid-step.
        template <class T>
        struct ObservedSlot
        {
            static constexpr size_t width = 16;
            R::Array<T> host, device;
            std::array<std::shared_ptr<const R::GlobalReductionBinding>, 3> bindings;
            ObservedSlot(R::Device where, R::NCCLTransferProvider::Setup &request)
                : host(R::RowLayout::Dense(1, width)), device(host.Layout(), where)
            {
                size_t i = 0;
                for (auto op : {R::Reduction::Sum, R::Reduction::Min, R::Reduction::Max})
                    request.reductions.emplace_back(device, op, bindings[i++]);
            }
            void Reduce(SpanView<T> values, R::Reduction op, R::EagerEngine &engine, const R::ExecutionStream &stream)
            {
                const auto &binding = bindings[op == R::Reduction::Sum ? 0 : op == R::Reduction::Min ? 1
                                                                                                     : 2];
                while (!values.empty())
                {
                    const index n = std::min<index>(values.size(), width);
                    {
                        auto out = host.Write();
                        auto *dst = out.BorrowData();
                        std::copy_n(values.begin(), n, dst);
                        std::fill(dst + n, dst + width, T{});
                    }
                    device.CopyFrom(host, stream.Context()).Wait();
                    binding->Submit(engine, stream).WaitHost();
                    host.CopyFrom(device, stream.Context()).Wait();
                    auto read = host.Read();
                    std::copy_n(read.View().data, n, values.begin());
                    values = values.Subspan(n, values.size() - n);
                }
            }
        };
    }
    struct NumericalReductions::DeviceState
    {
        std::shared_ptr<R::NCCLTransferProvider> provider;
        ObservedSlot<int> integers;
        ObservedSlot<int64_t> indices;
        ObservedSlot<double> reals;
        DeviceState(R::Device where, R::NCCLTransferProvider::Setup &request)
            : integers(where, request), indices(where, request), reals(where, request) {}
    };
    void NumericalReductions::DescribeNCCL(R::Device device, R::NCCLTransferProvider::Setup &request, OptionalRef<const NumericalReductions> source)
    {
        request.context = _context;
        if (source && source->_device)
            request.reuse = source->_device->provider;
        _device = std::make_shared<DeviceState>(device, request);
    }
    void NumericalReductions::AdoptNCCL(std::shared_ptr<R::NCCLTransferProvider> provider)
    {
        _device->provider = std::move(provider);
    }
    void NumericalReductions::AttachRank(R::Device device, std::shared_ptr<RankExecution> rank)
    {
        DNDS_check_throw_info(_device && _device->provider && _device->integers.device.GetDevice() == device &&
                                  (!rank || rank->Device() == device),
                              "NCCL reduction placement differs from preparation");
        _rank = rank ? std::move(rank) : std::make_shared<RankExecution>(device, 0, false);
    }
    NumericalReductions::NumericalReductions(const std::shared_ptr<R::CommunicationContext> &comm, R::Device device, std::shared_ptr<RankExecution> rank)
        : NumericalReductions(comm)
    {
        const MPIInfo control(_comm);
        std::vector<R::NCCLTransferProvider::Setup> requests;
        MPI::LocalStage(control, [&]
                        { DescribeNCCL(device, requests.emplace_back()); });
        AdoptNCCL(R::NCCLTransferProvider::CreateBatch(control, device, requests).front());
        AttachRank(device, std::move(rank));
    }
    template <class T>
    std::shared_ptr<const R::GlobalReductionBinding> NumericalReductions::Bind(const R::Array<T> &source, R::Array<T> &destination, R::Reduction op) const
    {
        if (_device)
            return _device->provider->BindAllreduce(source, destination, op);
        if (source.GetDevice() == R::Device::Host())
        {
            // A CPU producer may become ready at different times on different
            // ranks. Isolate its deferred MPI_Iallreduce from controller
            // agreements and other independently scheduled reductions.
            return R::BindMPIAllreduce(R::CommunicationContext::Duplicate(_comm), source, destination, op);
        }
        const auto context = _context ? _context : R::CommunicationContext::Duplicate(_comm);
        auto result = std::make_shared<DeviceMPIReduction>(context);
        result->Add(source, destination, op);
        return result;
    }
    std::shared_ptr<const R::GlobalReductionBinding> NumericalReductions::BindDeviceStatistics(
        const std::shared_ptr<R::CommunicationContext> &context,
        const R::Array<index> &counts, R::Array<index> &limited,
        const R::Array<real> &minima, R::Array<real> &alpha)
    {
        auto result = std::make_shared<DeviceMPIReduction>(context);
        result->Add(counts, limited, R::Reduction::Sum);
        result->Add(minima, alpha, R::Reduction::Min);
        return result;
    }
    template std::shared_ptr<const R::GlobalReductionBinding> NumericalReductions::Bind(const R::Array<real> &, R::Array<real> &, R::Reduction) const;
    template std::shared_ptr<const R::GlobalReductionBinding> NumericalReductions::Bind(const R::Array<index> &, R::Array<index> &, R::Reduction) const;
    template std::shared_ptr<const R::GlobalReductionBinding> NumericalReductions::Bind(const R::Array<int> &, R::Array<int> &, R::Reduction) const;
    void NumericalReductions::ReduceHost(SpanView<int> values, R::Reduction op) const { _device->integers.Reduce(values, op, _rank->Engine(), _rank->Communication()); }
    void NumericalReductions::ReduceHost(SpanView<int64_t> values, R::Reduction op) const { _device->indices.Reduce(values, op, _rank->Engine(), _rank->Communication()); }
    void NumericalReductions::ReduceHost(SpanView<double> values, R::Reduction op) const { _device->reals.Reduce(values, op, _rank->Engine(), _rank->Communication()); }
}
