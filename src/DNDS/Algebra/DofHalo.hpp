#pragma once

#include "DNDS/Algebra/DofField.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include "DNDS/Runtime/Execution/EagerEngine.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#include <optional>

namespace DNDS::Algebra
{
    /// Backend-selected halo transport with a completed-publication record.
    /// Epoch is a caller-defined, equality-comparable source context (for example
    /// a step/trial/stage/iteration tuple). All ranks must use a coherent epoch
    /// and exchange order. This facility never infers remote freshness from a
    /// local version and never skips an exchange. It adds no payload staging.
    ///
    /// The bound route is the exact owned-to-ghost mapping; its dependency
    /// stamps must cover mesh/order changes. Field aliases share publication
    /// state through this handle. Serialize Begin/Wait/RequireCurrent on the MPI
    /// controller; retained operations keep the binding and allocations alive.
    /// Queued publications retire after device execution, not at kernel launch.
    /// Portable MPI retains its explicit, non-capturable controller bridge.
    template <class T = real, class Epoch = uint64_t>
    class DofHalo
    {
        using Field = DofField<T>;
        struct Data
        {
            Field field;
            Runtime::RowTransferPlan route;
            Runtime::TransferBinding binding;
            uint64_t ownedShape, ghostShape, ownedIdentity, ghostIdentity;
            struct Publication
            {
                Epoch epoch;
                uint64_t ownedVersion, ghostVersion;
            };
            std::optional<Publication> publication;
            std::exception_ptr publicationFailure;
            bool active = false;
            Data(Field field, Runtime::RowTransferPlan route, Runtime::TransferBinding binding)
                : field(std::move(field)), route(std::move(route)), binding(std::move(binding)),
                  ownedShape(this->field.Owned().ShapeVersion()), ghostShape(this->field.Ghost().ShapeVersion()),
                  ownedIdentity(this->field.Owned().Identity()), ghostIdentity(this->field.Ghost().Identity()) {}
            bool Matches(const Field &other) const
            {
                return route.Valid() && field.Space().Same(other.Space()) &&
                       field.Owned().SharedStorage() == other.Owned().SharedStorage() &&
                       field.Ghost().SharedStorage() == other.Ghost().SharedStorage() &&
                       other.Owned().ShapeVersion() == ownedShape && other.Ghost().ShapeVersion() == ghostShape &&
                       other.Owned().Identity() == ownedIdentity && other.Ghost().Identity() == ghostIdentity &&
                       other.Owned().IsValid() && other.Ghost().IsValid();
            }
        };
        std::shared_ptr<Data> _data;
        static void ValidateHalo(const Field &field, const Runtime::RowTransferPlan &route)
        {
            field.Validate();
            DNDS_check_throw_info(!route.HasCollisions() &&
                                      route.SourceRows() == index(field.Space().OwnedRows()) && route.DestinationRows() == index(field.Space().GhostRows()),
                                  "halo requires a collision-free owned-to-ghost route");
        }
        explicit DofHalo(std::shared_ptr<Data> data) : _data(std::move(data)) {}

    public:
        class Prepared;
        class Operation
        {
            std::shared_ptr<Data> _data;
            Runtime::TransferOperation _operation;
            Epoch _epoch;
            struct SourceStamp
            {
                std::optional<uint64_t> version;
                std::exception_ptr failure;
            };
            std::shared_ptr<SourceStamp> _source;
            bool _observed = false;
            friend class DofHalo;
            friend class Prepared;
            Operation(std::shared_ptr<Data> data, Runtime::TransferOperation operation, Epoch epoch,
                      std::shared_ptr<SourceStamp> source = {})
                : _data(std::move(data)), _operation(std::move(operation)), _epoch(std::move(epoch)),
                  _source(std::move(source))
            {
                if (!_source)
                    _source = std::make_shared<SourceStamp>(SourceStamp{_data->field.Owned().Version(), {}});
            }
            void Publish()
            {
                if (_source->failure)
                    std::rethrow_exception(_source->failure);
                DNDS_check_throw_info(_source->version && _data->Matches(_data->field) &&
                                          _data->field.Owned().Version() == *_source->version,
                                      "halo binding/source changed during transfer");
                _data->publication = typename Data::Publication{_epoch, *_source->version, _data->field.Ghost().Version()};
                _data->active = false;
                _observed = true;
            }

        public:
            Operation(const Operation &) = delete;
            Operation &operator=(const Operation &) = delete;
            Operation(Operation &&) noexcept = default;
            Operation &operator=(Operation &&) = delete;
            ~Operation()
            {
                if (_data && !_observed)
                {
                    // Drain for lifetime safety, but unobserved/failed work must
                    // not silently certify freshness. Explicit Wait/Test reports errors.
                    if (!std::uncaught_exceptions())
                    {
                        try
                        {
                            _operation.Wait();
                        }
                        catch (...)
                        {
                            MPI::AbortIfSolverFailure("tracked halo retirement failed");
                        }
                    }
                    _data->publication.reset();
                    _data->active = false;
                }
            }
            void Wait()
            {
                if (_observed)
                    return;
                _operation.Wait();
                Publish();
            }
            bool Test()
            {
                if (_observed)
                    return true;
                if (!_operation.Test())
                    return false;
                Publish();
                return true;
            }
            Runtime::StreamEvent CompletionEvent() const
            {
                DNDS_check_throw_info(_data && !_observed,
                                      "halo operation is empty or already published");
                return _operation.CompletionEvent();
            }
            void EnqueueWait(const Runtime::ExecutionStream &consumer) const
            {
                _operation.EnqueueWait(consumer);
            }
            /// Retain this publication until the dependent prefix retires.
            /// The owner must refer to this Operation. CUDA launch callbacks
            /// cannot publish CPU-visible generation/freshness information.
            void EnqueuePublication(Runtime::EagerEngine &engine, const Runtime::ExecutionStream &consumer,
                                    std::shared_ptr<Operation> owner)
            {
                DNDS_check_throw_info(owner.get() == this, "halo publication owner mismatch");
                EnqueueWait(consumer);
                engine.SubmitOperation(consumer, [](Runtime::ExecutionContext) {}, [owner](std::exception_ptr error) noexcept
                                       {
                    try
                    {
                        if (error)
                            std::rethrow_exception(error);
                        owner->PublishCompleted();
                    }
                    catch (...)
                    {
                        MPI::AbortIfSolverFailure("queued halo publication failed");
                        owner->_data->publicationFailure = std::current_exception();
                        owner->_data->publication.reset();
                        owner->_data->active = false;
                        owner->_observed = true;
                    } });
            }
            /// Called on a dependent execution lane after CompletionEvent.
            /// No MPI routine is entered here; the managed runtime already
            /// retired transport ownership on its controller.
            void PublishCompleted()
            {
                DNDS_check_throw_info(_data && !_observed &&
                                          _operation.CompletionEvent().Ready(),
                                      "halo publication precedes transfer completion");
                Publish();
            }
        };

    private:
        /// Record the owned version at producer retirement. Taking Version()
        /// at submission would capture the previous write on worker and GPU lanes.
        auto CaptureSource(Runtime::EagerEngine &engine, const Runtime::ExecutionStream &stream) const
        {
            auto source = std::make_shared<typename Operation::SourceStamp>();
            engine.SubmitOperation(stream, [](Runtime::ExecutionContext) {}, [source, field = _data->field](std::exception_ptr error) noexcept
                                   {
                source->failure = error;
                if (!error)
                {
                    try { source->version = field.Owned().Version(); }
                    catch (...) { source->failure = std::current_exception(); }
                } });
            return source;
        }

    public:
        /// A controller-owned publication ticket for a transfer batch. The
        /// ticket records local source metadata only. Dropping a rejected
        /// ticket leaves the previous publication and active flag untouched.
        class Prepared
        {
            friend class DofHalo;
            std::shared_ptr<Data> _data;
            Epoch _epoch;
            std::shared_ptr<typename Operation::SourceStamp> _source;
            Prepared(std::shared_ptr<Data> data, Epoch epoch, std::shared_ptr<typename Operation::SourceStamp> source)
                : _data(std::move(data)), _epoch(std::move(epoch)), _source(std::move(source)) {}

        public:
            Prepared(const Prepared &) = delete;
            Prepared &operator=(const Prepared &) = delete;
            Prepared(Prepared &&) = default;
            const Runtime::TransferBinding &Binding() const { return _data->binding; }
            /// Supply the operation at this ticket's batch offset exactly once.
            /// Retire through Operation to publish the new ghost epoch.
            Operation Accept(Runtime::TransferOperation operation) &&
            {
                DNDS_check_throw_info(_data && !_data->active, "invalid halo publication ticket");
                _data->publication.reset();
                _data->publicationFailure = {};
                _data->active = true;
                return Operation(std::move(_data), std::move(operation), std::move(_epoch), std::move(_source));
            }
        };
        /// Call on the controller before admitting the complete transfer batch.
        /// No posting or agreement occurs here. Serialize with Begin and Wait.
        Prepared Prepare(Epoch epoch, Runtime::EagerEngine &engine, const Runtime::ExecutionStream &producer)
        {
            DNDS_check_throw_info(!_data->active && _data->Matches(_data->field) &&
                                      producer.Context().device == _data->field.Device(),
                                  "halo binding is stale, busy or has mismatched placement");
            return Prepared(_data, std::move(epoch), CaptureSource(engine, producer));
        }

        /// Adopt a controller-prepared transfer without any new communication.
        /// Require both the precise route and the original storage aliases.
        static DofHalo FromPrepared(Field &field, const Runtime::RowTransferPlan &route, Runtime::TransferBinding binding)
        {
            ValidateHalo(field, route);
            DNDS_check_throw_info(binding.Matches(route, field.Owned(), field.Ghost()), "halo binding belongs to a different field or route");
            return DofHalo(std::make_shared<Data>(field, route, std::move(binding)));
        }

        /// Collective construction. Layouts remain AoS/SoA/AoSoA as bound;
        /// ordinary direct h-indexed transfer is the default transport.
        DofHalo(Field &field, Runtime::RowTransferPlan route, Runtime::TransferOptions options = {},
                Runtime::TransferTransport transport = Runtime::TransferTransport::Direct)
        {
            // This only validates local field/route compatibility. The route
            // still owns the required collective payload/binding protocols.
            route.Context()->LocalStage([&]
                                        { ValidateHalo(field, route); });
            auto binding = Runtime::PayloadPlan(route, field.Owned().Layout(), field.Ghost().Layout(), Runtime::ElementSchema::Arithmetic<T>())
                               .Bind(field.Owned(), field.Ghost(), transport, std::move(options));
            _data = std::make_shared<Data>(field, std::move(route), std::move(binding));
        }
        /// Conservatively exchange every call. Binding validity joins the
        /// transport's existing preflight. checks adds a separate diagnostic
        /// collective and defaults off. Checked streams
        /// observe the supplied producer prefix. Native device producers stay
        /// queued; MPI uses its explicit controller-readiness bridge. Core
        /// readers may overlap the ghost writer.
        Operation Begin(Epoch epoch, Runtime::EagerEngine &engine, const Runtime::ExecutionStream &stream, bool checks = false)
        {
            bool valid = false;
            try
            {
                valid = !_data->active && _data->Matches(_data->field) && stream.Context().device == _data->field.Device();
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("tracked halo preparation failed");
            } // Carry local failure into the existing MPI preflight.
            const auto validate = [&]
            {
                DNDS_check_throw_info(valid,
                                      "halo binding is stale, busy or has mismatched placement");
            };
            if (checks)
                MPI::LocalStage(MPIInfo(_data->route.Communicator()), validate);
            _data->publication.reset();
            _data->publicationFailure = {};
            std::shared_ptr<typename Operation::SourceStamp> source;
            Runtime::StreamEvent frontier;
            try
            {
                source = CaptureSource(engine, stream);
                frontier = stream.Record();
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("halo frontier recording failed");
                valid = false;
            }
            auto operation = _data->binding.SubmitAfter(engine, stream, std::move(frontier), valid);
            _data->active = true;
            return Operation(_data, std::move(operation), std::move(epoch), std::move(source));
        }
        /// Import the producer prefix before starting the halo on another lane.
        /// Native providers keep this dependency queued; portable MPI observes
        /// that prefix through Begin's provider-specific readiness bridge.
        Operation BeginAfter(Epoch epoch, Runtime::EagerEngine &engine,
                             const Runtime::ExecutionStream &communication,
                             Runtime::StreamEvent producer, bool checks = false)
        {
            if (!_data->binding.SupportsStreamEnqueue() &&
                communication.Context().device.space == Runtime::MemorySpace::CUDA && !producer.Ready())
                producer.WaitHost();
            communication.WaitFor(std::move(producer));
            return Begin(std::move(epoch), engine, communication, checks);
        }
        /// Begin on a dedicated communication lane after the owned payload is
        /// CPU-visible (MPI), or already ordered on that lane (native provider).
        /// Use EnqueueWait/EnqueuePublication before ghost consumers; native
        /// publication is CPU-visible only after actual completion/retirement.
        Operation BeginReady(Epoch epoch, Runtime::EagerEngine &engine,
                             const Runtime::ExecutionStream &stream,
                             bool checks = false)
        {
            if (_data->binding.SupportsStreamEnqueue())
                return Begin(std::move(epoch), engine, stream, checks);
            bool valid = false;
            try
            {
                valid = !_data->active && _data->Matches(_data->field) &&
                        stream.Context().device == _data->field.Device();
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("tracked halo preparation failed");
            }
            const auto validate = [&]
            {
                DNDS_check_throw_info(valid,
                                      "halo binding is stale, busy or has mismatched placement");
            };
            if (checks)
                MPI::LocalStage(MPIInfo(_data->route.Communicator()), validate);
            _data->publication.reset();
            _data->publicationFailure = {};
            auto operation = _data->binding.SubmitReady(engine, stream, valid);
            _data->active = true;
            return Operation(_data, std::move(operation), std::move(epoch));
        }
        /// Local prologue check only. Epoch equality is necessary: unchanged
        /// local owned bytes cannot reveal a remote-only producer update.
        /// Read leases separately guarantee access safety, not source freshness.
        void RequireCurrent(const Field &field, const Epoch &epoch) const
        {
            if (_data->publicationFailure)
                std::rethrow_exception(_data->publicationFailure);
            DNDS_check_throw_info(!_data->active && _data->publication && _data->Matches(field) &&
                                      _data->publication->epoch == epoch && _data->publication->ownedVersion == field.Owned().Version() &&
                                      _data->publication->ghostVersion == field.Ghost().Version(),
                                  "halo has no completed publication for this field/source epoch");
        }
    };
}
