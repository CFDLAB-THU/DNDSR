#pragma once

#include "DNDS/Runtime/Execution/EagerArrayBatch.hpp"
#include "DNDS/Runtime/Execution/EagerCopy.hpp"

namespace DNDS::Runtime
{
    /// Borrow one compute lane for the lifetime of the enclosing phase.
    /// Operators may declare local Array work and acquire views in this
    /// execution context. The controller must admit every incoming transfer
    /// before a synchronous observation of this lane. Only the controller can
    /// install dependencies, invoke a provider or retire the enclosing engine.
    class LocalCompute
    {
        EagerEngine &_engine;
        ExecutionStream _stream;

    public:
        LocalCompute(EagerEngine &engine, const ExecutionStream &stream)
            : _engine(engine), _stream(stream)
        {
            DNDS_check_throw_info(engine.Owns(stream), "compute lane belongs to another engine");
        }
        ExecutionContext Context() const { return _stream.Context(); }

        /// A local producer fence cannot be constructed from a transfer event
        /// or used to enqueue a wait on another stream.
        class Prefix final
        {
            friend class LocalCompute;
            StreamEvent _event;
            explicit Prefix(StreamEvent event) : _event(std::move(event)) {}

        public:
            void WaitHost() const { _event.WaitHost(); }
        };
        Prefix Record() const { return Prefix(_stream.Record()); }

        void Copy(const Buffer &source, Buffer &destination) const
        {
            Runtime::CopyAsync(_engine, _stream, source, destination);
        }

        template <class Kernel, class... Operands>
        void SubmitArrayBatch(Kernel kernel, Operands... operands) const
        {
            Runtime::SubmitArrayBatch(_engine, _stream, std::move(kernel), std::move(operands)...);
        }

        /// The ordinary queued Array contract applies to every operand.
        /// Retain any additional numerical views through the submitted body.
        template <class Kernel, class... Operands>
        void SubmitArrays(Kernel kernel, Operands... operands) const
        {
            Runtime::SubmitArrays(_engine, _stream, std::move(kernel), std::move(operands)...);
        }
    };
}
