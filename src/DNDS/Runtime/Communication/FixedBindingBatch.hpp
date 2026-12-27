#pragma once

#include "DNDS/Runtime/Communication/RowTransfer.hpp"

namespace DNDS::Runtime
{
    /// Setup for independent, non-reducing fixed-width arithmetic transfers.
    /// Logical width is common across each field, physical pitch and layout
    /// may vary by rank and endpoint (including column and tiled layouts).
    /// All control ranks supply the same slots. An empty slot means nonmember.
    /// Members with no rows still supply every field in protocol order.
    /// All requests in a slot use one route namespace. Slots may share it.
    /// The caller supplies corresponding, already prepared routes and holds
    /// all contexts quiescent against competing tag reservations during setup.
    /// Each rank uses the exact communicator for the corresponding route,
    /// as for standalone bindings. Group membership/order and namespace
    /// sharing are checked. Callers must supply the same logical route at
    /// each position, including when two routes have identical schemas.
    class FixedBindingBatch
    {
        struct TagSet;

    public:
        class Request
        {
            friend class FixedBindingBatch;
            RowTransferPlan _route;
            ArrayStorage::Shared _source, _destination;
            ElementSchema _schema;
            TransferTransport _transport;
            TransferOptions _options;

        public:
            /// Capture current storage, without a transfer or a vote. All
            /// controls except explicit MPI namespace and tag are supported
            /// with MPI. A native provider must support local compilation.
            template <class T>
            Request(RowTransferPlan route, const Array<T> &source, const Array<T> &destination,
                    TransferTransport transport = TransferTransport::Direct, TransferOptions options = {})
                : _route(std::move(route)), _schema(ElementSchema::Arithmetic<T>()), _transport(transport), _options(std::move(options))
            {
                try
                {
                    _source = source.SharedStorage();
                    _destination = destination.SharedStorage();
                }
                catch (...)
                {
                    MPI::AbortIfSolverFailure("fixed transfer Array capture failed");
                    // Include an unpublished shape in the batch rejection.
                    _source.reset();
                }
            }
        };
        using Requests = std::vector<std::vector<Request>>;
        using Bindings = std::vector<std::vector<TransferBinding>>;

        /// One control-group schedule, with exact ordered field and membership
        /// agreement. Assign free tags in slot then field order on each shared
        /// namespace. Destroying failed candidates releases all reservations.
        /// No field data is sent and no request is started during preparation.
        static Bindings Prepare(const MPIInfo &control, const Requests &requests);
    };
}
