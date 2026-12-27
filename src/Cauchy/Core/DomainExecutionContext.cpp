#include "Cauchy/Core/DomainPlacement.hpp"
#include "Cauchy/Core/DomainExecutionContext.hpp"

#include "Cauchy/Config/SimulationConfig.hpp"
#include "Cauchy/Implicit/IterationChecks.hpp"
#include "DNDS/MPI/Failure.hpp"
#include "DNDS/Runtime/Execution/CUDAExecution.hpp"

#include "DNDS/Runtime/Communication/NCCLTransfer.hpp"
#include "DNDS/Runtime/Communication/CommunicationWorker.hpp"
#include <mutex>

namespace DNDS::Cauchy
{
    namespace
    {
        class EvaluationPublication
        {
            QueuedEvaluationDependency _request;
            mutable std::mutex _mutex;
            bool _published = false;

        public:
            explicit EvaluationPublication(QueuedEvaluationDependency request)
                : _request(std::move(request)) {}
            Runtime::StreamEvent Completion() const { return _request.completion; }
            std::shared_ptr<const BoundaryInputs> Incoming() const { return _request.incoming; }
            bool Published() const
            {
                std::lock_guard<std::mutex> lock(_mutex);
                return _published;
            }
            void Publish()
            {
                std::lock_guard<std::mutex> lock(_mutex);
                if (_published)
                    return;
                DNDS_check_throw_info(_request.completion.Ready(),
                                      "interface publication preceded its event");
                _request.publish();
                _published = true;
            }
        };
        /// Progress an imported runtime on this runtime's controller thread.
        /// A compute worker may observe the event but cannot poll FUNNELED MPI.
        /// Retaining the operation also pins the foreign engine and buffers.
        class ImportedEvaluationProgress final : public Runtime::ExecutionProgress
        {
            Runtime::StreamEvent _completion;
            std::shared_ptr<void> _owner;

        public:
            explicit ImportedEvaluationProgress(const QueuedEvaluationDependency &dependency)
                : _completion(dependency.completion), _owner(dependency.owner) {}
            bool Poll() override { return _completion.Ready(); }
        };
        size_t ResolveHostThreads(const ExecutionSettings &settings)
        {
            DNDS_check_throw_info(settings.device == "cpu" || settings.device == "cuda",
                                  "domain execution context has no resolved backend for " + settings.device);
            DNDS_check_throw_info(settings.hostThreads >= 0 && settings.hostThreads <= 1024,
                                  "invalid domain host worker count");
            DNDS_check_throw_info(settings.device != "cuda" || settings.deviceOrdinal >= 0,
                                  "invalid domain CUDA device ordinal");
            return size_t(settings.hostThreads);
        }
        Runtime::Device ExecutionDevice(const ExecutionSettings &settings)
        {
            return settings.device == "cpu" ? Runtime::Device::Host() : Runtime::Device::CUDA(settings.deviceOrdinal);
        }

        Runtime::ExecutionStream CreateRankStream(Runtime::EagerEngine &engine, Runtime::Device device)
        {
            if (device == Runtime::Device::Host())
                return engine.CreateCPUStream();
            DNDS_check_throw_info(device.space == Runtime::MemorySpace::CUDA, "unsupported rank execution device");
            return engine.CreateStream(std::make_shared<Runtime::CUDALauncher>(device.ordinal));
        }
    }

    RankExecution::RankExecution(Runtime::Device device, size_t workers, bool checked)
        : _engine(workers, checked ? std::make_shared<Runtime::AccessTrackingContext>() : nullptr),
          _compute(CreateRankStream(_engine, device)), _communication(CreateRankStream(_engine, device)) {}

    RankExecution::RankExecution(const ExecutionSettings &settings)
        : RankExecution(ExecutionDevice(settings), ResolveHostThreads(settings), settings.checkAccess) {}

    std::shared_ptr<Runtime::CommunicationWorker> RankExecution::PayloadWorker(const ExecutionSettings &settings)
    {
        if (settings.communicationExecution != "worker")
            return {};
        DNDS_check_throw_info(Device() == Runtime::Device::Host(), "MPI communication worker requires CPU execution");
        if (!_payloadWorker)
            _payloadWorker = std::make_shared<Runtime::CommunicationWorker>();
        return _payloadWorker;
    }

    std::shared_ptr<RankExecution> RankExecution::Create(const SimulationConfig &config, const DomainPlacement &placement)
    {
        std::optional<Runtime::Device> device;
        size_t workers = 0;
        bool checked = false;
        // Control-only ranks never create CUDA resources. Match the strictest
        // access policy on both ends of every connection, even on split ranks.
        for (const auto &domain : config.Domains())
            checked |= domain.settings.execution.checkAccess;
        for (const auto id : placement.LocalDomains())
        {
            const auto &settings = config.Domains()[id].settings.execution;
            workers = std::max(workers, ResolveHostThreads(settings));
            const auto selected = ExecutionDevice(settings);
            DNDS_check_throw_info(!device || *device == selected, "local domains require one execution device per rank");
            device = selected;
        }
        return std::make_shared<RankExecution>(device.value_or(Runtime::Device::Host()), workers, checked);
    }

    struct DomainExecutionContext::Data
    {
        std::optional<Physics::Chemistry::ChemicalWorkerPool> workers;
        std::shared_ptr<RankExecution> rank;
        Runtime::ExecutionStream reduction;
        bool ncclReduction;
        std::shared_ptr<IterationChecks> checks;
        std::shared_ptr<Runtime::CommunicationContext> reductionContext;
        std::shared_ptr<Runtime::NCCLTransferProvider> reductionProvider;
        std::mutex dependencyMutex;
        std::shared_ptr<EvaluationPublication> publication;

        Data(const ExecutionSettings &settings,
             std::optional<Physics::Chemistry::ChemicalWorkerPool> workerCapacity,
             std::shared_ptr<RankExecution> execution)
            : workers(std::move(workerCapacity)),
              rank(execution ? std::move(execution) : std::make_shared<RankExecution>(settings)),
              reduction(settings.device == "cuda" && settings.nonlinearReduction == "mpi" ? rank->Engine().CreateCPUStream() : rank->Communication()),
              ncclReduction(settings.nonlinearReduction == "nccl")
        {
            DNDS_check_throw_info(rank->Device() == ExecutionDevice(settings) && (!settings.checkAccess || rank->Engine().ChecksAccess()),
                                  "domain and rank execution resources disagree");
            DNDS_check_throw_info(settings.device == "cpu" || !workers,
                                  "CUDA perfect-gas context cannot retain CPU chemistry workers");
        }
        ~Data()
        {
            // A posted interface dependency is accepted work even when no
            // spatial evaluation consumed it. Finish it before dropping its
            // packet/resource owners; never recover during distributed teardown.
            try
            {
                // Drain earlier compute work before a controller-side fallback
                // binds packet metadata. Registered event progress prevents a
                // worker wait from starving the foreign MPI operation.
                // An explicit controller Close has already drained all lanes.
                // It forbids new stream events, but publication is still owed.
                if (!rank->Engine().IsClosed())
                    rank->Compute().Record().WaitHost();
                if (publication)
                {
                    publication->Completion().WaitHost();
                    publication->Publish();
                    publication.reset();
                }
            }
            catch (...)
            {
                MPI::AbortCaught(MPI_COMM_WORLD, "domain execution shutdown failed");
            }
        }
    };

    DomainExecutionContext::DomainExecutionContext(
        const ExecutionSettings &settings,
        std::optional<Physics::Chemistry::ChemicalWorkerPool> workers, std::shared_ptr<RankExecution> rank)
        : _data(std::make_shared<Data>(settings, std::move(workers), std::move(rank)))
    {
    }

    std::shared_ptr<Runtime::CommunicationContext> DomainExecutionContext::ReductionContext(const std::shared_ptr<Runtime::CommunicationContext> &parent) const
    {
        if (!_data->reductionContext)
        {
            _data->reductionContext = Runtime::CommunicationContext::Duplicate(parent->Communicator(), parent->ChecksCollectivePreflight());
            if (_data->ncclReduction)
                _data->reductionProvider = Runtime::NCCLTransferProvider::Create(_data->reductionContext, _data->rank->Device());
        }
        return _data->reductionContext;
    }
    const Runtime::ExecutionStream &DomainExecutionContext::ReductionStream() const { return _data->reduction; }
    std::shared_ptr<Runtime::NCCLTransferProvider> DomainExecutionContext::ReductionProvider() const { return _data->reductionProvider; }
    std::shared_ptr<IterationChecks> DomainExecutionContext::NonlinearChecks() const
    {
        if (!_data->checks)
            _data->checks = std::make_shared<IterationChecks>(_data->rank->Compute());
        return _data->checks;
    }

    const std::shared_ptr<RankExecution> &DomainExecutionContext::Rank() const
    {
        DNDS_check_throw_info(_data, "empty domain execution context");
        return _data->rank;
    }
    Runtime::EagerEngine &DomainExecutionContext::Engine() const
    {
        DNDS_check_throw_info(_data, "empty domain execution context");
        return _data->rank->Engine();
    }
    const Runtime::ExecutionStream &DomainExecutionContext::ComputeStream() const
    {
        return Rank()->Compute();
    }
    const Runtime::ExecutionStream &DomainExecutionContext::CommunicationStream() const
    {
        return Rank()->Communication();
    }

    const std::optional<Physics::Chemistry::ChemicalWorkerPool> &
    DomainExecutionContext::ChemicalWorkers() const
    {
        DNDS_check_throw_info(_data, "empty domain execution context");
        return _data->workers;
    }

    void DomainExecutionContext::Synchronize() const
    {
        Engine().Synchronize();
    }
    void DomainExecutionContext::SetEvaluationDependency(
        QueuedEvaluationDependency dependency) const
    {
        DNDS_check_throw_info(_data && dependency.publish,
                              "invalid queued evaluation dependency");
        std::lock_guard<std::mutex> lock(_data->dependencyMutex);
        DNDS_check_throw_info(!_data->publication || _data->publication->Published(),
                              "previous interface publication has not completed");
        Engine().RegisterProgress(
            std::make_shared<ImportedEvaluationProgress>(dependency));
        _data->publication = std::make_shared<EvaluationPublication>(std::move(dependency));
    }
    std::optional<QueuedEvaluationDependency>
    DomainExecutionContext::AcquireEvaluationDependency() const
    {
        DNDS_check_throw_info(_data, "empty domain execution context");
        std::lock_guard<std::mutex> lock(_data->dependencyMutex);
        const auto publication = _data->publication;
        if (!publication)
            return {};
        return QueuedEvaluationDependency{
            publication->Completion(),
            [publication]
            { publication->Publish(); }, publication,
            !publication->Published(), publication->Incoming()};
    }
    void DomainExecutionContext::DrainEvaluationDependency() const
    {
        auto dependency = AcquireEvaluationDependency();
        if (!dependency)
            return;
        dependency->completion.WaitHost();
        dependency->publish();
    }
    void DomainExecutionContext::ClearEvaluationDependency() const
    {
        DrainEvaluationDependency();
        std::lock_guard<std::mutex> lock(_data->dependencyMutex);
        _data->publication.reset();
    }
}
