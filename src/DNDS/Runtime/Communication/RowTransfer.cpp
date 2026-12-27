#include "DNDS/Runtime/Communication/RowTransfer_Route.hpp"
#include "DNDS/Runtime/Communication/FixedBindingBatch.hpp"
#include "DNDS/MPI/ControlRanks.hpp"
#include "DNDS/MPI/GroupDescriptions.hpp"
#include "DNDS/Core/IndexBounds.hpp"
#include "DNDS/Runtime/Storage/BufferAlias.hpp"
#include "DNDS/Runtime/Communication/DevicePacking.hpp"
#include "DNDS/Runtime/Communication/TransferAccess.hpp"
#include "DNDS/Runtime/Communication/CommunicationWorker.hpp"
#include "DNDS/Runtime/Execution/EagerEngine.hpp"
#include "DNDS/MPI/Failure.hpp"
#include <algorithm>
#include <array>
#include <map>
#include <climits>
#include <optional>
#include <mutex>
#include <atomic>
#include <thread>
#include <unordered_set>

namespace DNDS::Runtime
{
    namespace
    {
        void Agree(const std::string &value, MPI_Comm comm, bool valid = true, index *uniformWidth = nullptr)
        {
            int rank = 0;
            MPI_Comm_rank(comm, &rank);
            // Root publishes an error sentinel instead of narrowing an invalid
            // length. Non-root oversized values fail the final exact comparison.
            int size = rank == 0 ? (value.size() <= INT_MAX ? int(value.size()) : -1) : 0;
            MPI_Bcast(&size, 1, MPI_INT, 0, comm);
            DNDS_check_throw_info(size >= 0, "transfer schema identifier too long");
            std::string reference(size, '\0');
            if (rank == 0)
                reference = value;
            MPI_Bcast(reference.data(), size, MPI_CHAR, 0, comm);
            // Payload construction can prove a common table width in this
            // existing agreement. Unknown/mixed shapes use -1 and retain the
            // ordinary per-edge width exchange; no new collective is added.
            int64_t controls[]{valid && value == reference, uniformWidth ? *uniformWidth : -1,
                               uniformWidth ? -*uniformWidth : 1};
            MPI_Allreduce(MPI_IN_PLACE, controls, uniformWidth ? 3 : 1, MPI_INT64_T, MPI_MIN, comm);
            MPI::CheckPreflight(controls[0], "transfer schema/policy or source layout/epoch differs between ranks");
            if (uniformWidth)
                *uniformWidth = controls[1] >= 0 && controls[1] == -controls[2] ? controls[1] : -1;
        }
        bool MPIAlive()
        {
            int final = 0;
            MPI_Finalized(&final);
            return !final;
        }
        struct Datatype
        {
            MPI_Datatype value = MPI_DATATYPE_NULL;
            ~Datatype()
            {
                if (value != MPI_DATATYPE_NULL && MPIAlive())
                    MPI_Type_free(&value);
            }
        };
        using Type = std::shared_ptr<Datatype>;

        Type MakeType(const std::vector<index> &rows, const RowLayout &layout, const ElementSchema &schema, size_t &segments, Type &emptyType)
        {
            std::vector<int> lengths;
            std::vector<MPI_Aint> displacements;
            const auto extent = schema.Extent();
            // Row-major logical wire order is independent of either endpoint's
            // physical format. Non-unit component stride contributes individual
            // elements; adjacent blocks are merged before committing MPI types.
            // No payload staging is introduced for ordinary copies.
            auto append = [&](index offset, index count)
            {
                // Bound the selected byte range, including the end used for merging.
                if (count)
                    IndexBounds::Multiply<MPI_Aint>(IndexBounds::Add<index>(offset, count, "MPI transfer segment end"),
                                                    extent, "MPI transfer byte extent");
                while (count)
                {
                    const auto n = int(std::min(count, index(INT_MAX)));
                    const auto displacement = MPI_Aint(size_t(offset) * extent);
                    if (!lengths.empty() && n <= INT_MAX - lengths.back() &&
                        displacement - displacements.back() == MPI_Aint(lengths.back()) * MPI_Aint(extent))
                        lengths.back() += n;
                    else
                    {
                        lengths.push_back(n);
                        displacements.push_back(displacement);
                    }
                    offset += n;
                    count -= n;
                }
            };
            for (auto iRow : rows)
                if (layout.IsContiguousRows())
                    append(layout.Offset(iRow), layout.RowSize(iRow));
                else
                    for (index iComp = 0; iComp < layout.RowSize(iRow); ++iComp)
                        append(layout.ElementOffset(iRow, iComp), 1);
            const int blockCount = IndexBounds::Cast<int>(lengths.size(), "MPI hindexed block count");
            segments += lengths.size();
            // Empty peers share one committed zero-payload type per plan. A
            // sparse halo must not compile three identical types per idle rank.
            if (lengths.empty() && emptyType)
                return emptyType;
            auto type = std::make_shared<Datatype>();
            MPI_Type_create_hindexed(blockCount, lengths.data(), displacements.data(), schema.Type(), &type->value);
            MPI_Type_commit(&type->value);
            if (lengths.empty())
                emptyType = type;
            return type;
        }
    }

    struct PayloadPlan::State
    {
        RowTransferPlan route;
        RowLayout source, destination;
        ElementSchema schema;
        std::vector<Type> sendTypes, receiveTypes;
        size_t sendSegments = 0, receiveSegments = 0;
        State(RowTransferPlan r, RowLayout s, RowLayout d, ElementSchema e)
            : route(std::move(r)), source(std::move(s)), destination(std::move(d)), schema(std::move(e)) {}

        void CompileTypes()
        {
            Type emptyType;
            for (size_t peer = 0; peer < route.SendRows().size(); ++peer)
            {
                sendTypes.push_back(MakeType(route.SendRows()[peer], source, schema, sendSegments, emptyType));
                // Colliding final destinations are never used as receive types.
                if (!route.HasCollisions())
                    receiveTypes.push_back(MakeType(route.ReceiveRows()[peer], destination, schema, receiveSegments, emptyType));
            }
        }
        struct ReductionLayout
        {
            RowLayout contributions;
            std::vector<Type> receiveTypes;
            std::vector<Contribution> groups;
        };
        /// Reduction-only packing is a local derivation from the checked edge
        /// widths. Ordinary halo/migration copies must not allocate a second
        /// CSR, sort contribution groups or commit unused reduction datatypes.
        ReductionLayout CompileReduction() const
        {
            ReductionLayout result;
            std::vector<size_t> widths;
            for (const auto &peer : route.ReceiveRows())
                for (auto iRow : peer)
                    widths.push_back(size_t(destination.RowSize(iRow)));
            result.contributions = RowLayout::Ragged(widths);
            index edge = 0;
            Type emptyType;
            for (const auto &peer : route.ReceiveRows())
            {
                std::vector<index> slots;
                slots.reserve(peer.size());
                for (auto iRow : peer)
                {
                    slots.push_back(edge);
                    if (widths[edge] && destination.IsContiguousRows())
                        result.groups.push_back({size_t(result.contributions.Offset(edge)),
                                                 size_t(destination.Offset(iRow)), widths[edge]});
                    else
                        // Custom reducers keep their contiguous contribution
                        // contract. A strided destination is split into scalar
                        // contributions, sorted/grouped by actual destination.
                        for (index iComp = 0; iComp < index(widths[edge]); ++iComp)
                            result.groups.push_back({size_t(result.contributions.Offset(edge) + iComp),
                                                     size_t(destination.ElementOffset(iRow, iComp)), 1});
                    ++edge;
                }
                size_t segments = 0;
                result.receiveTypes.push_back(MakeType(slots, result.contributions, schema, segments, emptyType));
            }
            std::stable_sort(result.groups.begin(), result.groups.end(), [](auto a, auto b)
                             { return a.destinationElement < b.destinationElement; });
            return result;
        }
    };
    PayloadPlan::PayloadPlan(RowTransferPlan route, RowLayout source, RowLayout destination, ElementSchema schema)
        : PayloadPlan(std::move(route), std::move(source), std::optional<RowLayout>(std::move(destination)), std::move(schema), {}) {}
    PayloadPlan::PayloadPlan(RowTransferPlan route, RowLayout source, ElementSchema schema, TransferLayout layout)
        : PayloadPlan(std::move(route), std::move(source), std::nullopt, std::move(schema), layout) {}
    PayloadPlan::PayloadPlan(RowTransferPlan route, RowLayout source, std::optional<RowLayout> destination, ElementSchema schema, TransferLayout layout)
    {
        auto state = std::make_shared<State>(std::move(route), std::move(source), destination.value_or(RowLayout{}), std::move(schema));
        const auto comm = state->route.Communicator();
        // Both checks precede the same width exchange. Carry source validity in
        // exact schema agreement instead of a second consecutive Allreduce.
        index uniformWidth = state->source.Kind() == RowLayoutKind::Table ? state->source.Width() : -1;
        Agree(state->schema.Identity() + ":" + state->schema.Definition(), comm,
              state->source.RowCount() == state->route.SourceRows() && state->route.Valid(), &uniformWidth);
        std::vector<uint64_t> lengths;
        if (uniformWidth >= 0)
        {
            size_t count = 0;
            for (const auto &peer : state->route.ReceiveRows())
                count = CheckedSize::Add(count, peer.size());
            lengths.assign(count, uint64_t(uniformWidth));
        }
        else
            lengths = Detail::ExchangeLengths(state->route, state->source, true);
        bool valid = true;
        try
        {
            if (!destination)
                state->destination = Detail::InferredLayout(state->route, state->source, lengths, layout);
            valid = state->destination.RowCount() == state->route.DestinationRows();
        }
        catch (...)
        {
            MPI::AbortIfSolverFailure("MPI row transfer preparation failed");
            valid = false;
        }
        // Everything below is local (MPI datatype constructors are not
        // collective). Accumulate failures and agree once before publication,
        // instead of three collective barriers around the same local work.
        try
        {
            if (valid)
            {
                size_t edge = 0;
                for (const auto &peer : state->route.ReceiveRows())
                    for (auto row : peer)
                        valid = (state->destination.RowSize(row) == lengths[edge++]) && valid;
            }
            if (valid)
            {
                state->CompileTypes();
            }
        }
        catch (...)
        {
            MPI::AbortIfSolverFailure("MPI row transfer preparation failed");
            valid = false;
        }
        state->route.Context()->Preflight(valid, "row payload destination/edge width mismatch or MPI layout compilation failure");
        _state = std::move(state);
    }
    RowLayout PayloadPlan::DestinationLayout() const { return _state->destination; }
    size_t PayloadPlan::SendSegments() const { return _state->sendSegments; }
    size_t PayloadPlan::ReceiveSegments() const { return _state->receiveSegments; }
    bool PayloadPlan::Compatible(const std::string &type) const { return _state->schema.Compatible(type); }
    void PayloadPlan::CheckLayouts(const RowLayout &source, const RowLayout &destination, size_t bytes, bool elementCompatible) const
    {
        _state->route.Context()->Preflight(LayoutsMatch(source, destination, bytes, elementCompatible), "Array layout differs from compiled payload");
    }
    bool PayloadPlan::LayoutsMatch(const RowLayout &source, const RowLayout &destination, size_t bytes, bool elementCompatible) const
    {
        return elementCompatible && source == _state->source && destination == _state->destination && bytes == _state->schema.Extent();
    }

    struct TransferBinding::State
    {
        std::shared_ptr<const PayloadPlan::State> plan;
        std::optional<PayloadPlan::State::ReductionLayout> reductionLayout;
        Buffer source, destination, workspace, deviceGroups;
        Buffer hostSource, hostDestination;
        // Private fixed-capacity staging and numeric metadata. One active
        // operation owns these; no host payload mirror or MPI_Pack is used.
        Buffer deviceSend, deviceReceive, packRows, unpackRows, packFields;
        std::vector<index> sendElements, receiveElements;
        index packRowCount = 0, unpackRowCount = 0, fieldCount = 0;
        // Only DevicePacked on an intracommunicator reserves a local
        // peer. All other bindings retain their full MPI request lists.
        int devicePeer = -1;
        bool localPackedOnly = false;
        void RouteLocalPacket(ExecutionContext context) const
        {
            if (devicePeer < 0 || localPackedOnly)
                return;
            const int n = PackedCount(false, devicePeer);
            if (n)
                Detail::EnqueueCopyBytes(PackedPointer(false, devicePeer), context.device, PackedPointer(true, devicePeer), context.device,
                                         size_t(n) * plan->schema.Extent(), context);
        }
        void *PackedPointer(bool receive, int peer) const
        {
            auto *base = static_cast<uint8_t *>((receive ? deviceReceive : deviceSend).LegacyPointer());
            const auto offset = (receive ? receiveElements : sendElements)[peer];
            return base ? base + size_t(offset) * plan->schema.Extent() : nullptr;
        }
        int PackedCount(bool receive, int peer) const
        {
            const auto &offsets = receive ? receiveElements : sendElements;
            return int(offsets[peer + 1] - offsets[peer]);
        }
        TransferTransport transport = TransferTransport::Direct;
        TransferOptions options;
        std::shared_ptr<const int> tag;
        std::vector<std::vector<uint8_t>> packedSend, packedReceive;
        std::vector<int> packedSendSizes;
        std::shared_ptr<const Reducer> reducer;
        MPI_Comm comm = MPI_COMM_NULL;
        std::vector<MPI_Request> sends, receives;
        bool active = false;
        bool emptyDirectPayload = false;
        bool collectivePreflight = true;
        std::mutex mutex;
        std::shared_ptr<AccessTrackingContext> tracking;
        uint64_t lane = 0;
        void Preflight(bool valid, const char *message, Posting posting = Posting::Immediate) const
        {
            if (posting == Posting::Reserve)
            {
                // The controller will agree on every reservation together.
                DNDS_check_throw_info(valid, message);
                return;
            }
            CommunicationDetail::Preflight(valid, comm, collectivePreflight, message);
        }
        State(std::shared_ptr<const PayloadPlan::State>, Buffer, Buffer, std::shared_ptr<const Reducer>, TransferTransport, TransferOptions);
        /// Wire controls shared by standalone and multi-namespace admission.
        std::array<int64_t, 12> Controls() const
        {
            return {int(options.mode), bool(options.context), options.tag,
                    bool(reducer), int(transport), reducer ? int(reducer->initialization) : 0,
                    bool(options.provider), options.allowStreamOrderedDeviceMemory, collectivePreflight,
                    int(options.preflight), bool(options.communicationWorker), options.isolatedNamespace};
        }
        bool SupportsWorker() const
        {
            return !options.provider && source.GetDevice() == Device::Host() && destination.GetDevice() == Device::Host() &&
                   (transport == TransferTransport::Direct || transport == TransferTransport::HostPacked);
        }
        bool ValidPreflight() const
        {
            return options.preflight == TransferPreflight::Inherit || options.preflight == TransferPreflight::Collective ||
                   options.preflight == TransferPreflight::AbortOnFailure;
        }
        bool SupportsDirectMemory() const
        {
            return transport != TransferTransport::Direct || options.allowStreamOrderedDeviceMemory ||
                   (!source.StreamOrderedMemory() && !destination.StreamOrderedMemory());
        }
        bool ValidMPI() const;
        void CompileWorkspace();
        void InitializeRequests();
        ~State()
        {
            if (tracking)
                tracking->RetireLane(lane);
            if (MPIAlive())
            {
                for (auto &r : sends)
                    if (r != MPI_REQUEST_NULL)
                        MPI_Request_free(&r);
                for (auto &r : receives)
                    if (r != MPI_REQUEST_NULL)
                        MPI_Request_free(&r);
                if (comm != MPI_COMM_NULL && !options.context)
                    MPI_Comm_free(&comm);
            }
        }
    };
    TransferBinding::State::State(std::shared_ptr<const PayloadPlan::State> payload, Buffer input, Buffer output,
                                  std::shared_ptr<const Reducer> reduction, TransferTransport method, TransferOptions controls)
        : plan(std::move(payload)), source(std::move(input)), destination(std::move(output)), transport(method),
          options(std::move(controls)), reducer(std::move(reduction))
    {
        const auto emptyRows = [](const auto &rows)
        { return std::all_of(rows.begin(), rows.end(), [](const auto &row)
                             { return row.empty(); }); };
        emptyDirectPayload = transport == TransferTransport::Direct && !reducer &&
                             emptyRows(plan->route.SendRows()) && emptyRows(plan->route.ReceiveRows());
        collectivePreflight = (options.context ? options.context : plan->route.Context())->ChecksCollectivePreflight();
        if (options.preflight != TransferPreflight::Inherit)
            collectivePreflight = options.preflight == TransferPreflight::Collective;
    }

    bool TransferBinding::State::ValidMPI() const
    {
        const auto &p = *plan;
        bool valid = Detail::IndependentBuffers(source, destination);
        valid = valid && source.Bytes() / p.schema.Extent() == p.source.Elements() && source.Bytes() % p.schema.Extent() == 0;
        valid = valid && destination.Bytes() / p.schema.Extent() == p.destination.Elements() && destination.Bytes() % p.schema.Extent() == 0;
        valid = valid && (!p.route.HasCollisions() || reducer);
        const bool gpu = source.GetDevice().space == MemorySpace::CUDA || destination.GetDevice().space == MemorySpace::CUDA;
        valid = valid && (transport == TransferTransport::Direct || transport == TransferTransport::HostPacked || transport == TransferTransport::DevicePacked);
        valid = valid && (transport == TransferTransport::HostPacked || !gpu || MPI::isCudaAware());
        if (transport == TransferTransport::DevicePacked)
        {
#ifndef DNDS_USE_CUDA
            valid = false;
#endif
            valid = valid && source.GetDevice().space == MemorySpace::CUDA && source.GetDevice() == destination.GetDevice() &&
                    !p.schema.Fields().empty() && p.schema.Extent() <= size_t(INT64_MAX) &&
                    source.Bytes() <= size_t(INT64_MAX) && destination.Bytes() <= size_t(INT64_MAX);
        }
        if (reducer)
            valid = valid && reducer->schema == p.schema.Identity() && reducer->elementBytes == p.schema.Extent() &&
                    (transport == TransferTransport::HostPacked || destination.GetDevice().space == MemorySpace::Host ? bool(reducer->host) : bool(reducer->device));
        return valid;
    }

    TransferBinding PayloadPlan::Bind(Buffer source, Buffer destination, TransferTransport transport, TransferOptions options) const
    {
        return TransferBinding(_state, std::move(source), std::move(destination), {}, transport, std::move(options));
    }
    TransferBinding PayloadPlan::Bind(Buffer source, Buffer destination, Reducer reducer, TransferTransport transport, TransferOptions options) const
    {
        return TransferBinding(_state, std::move(source), std::move(destination), std::make_shared<const Reducer>(std::move(reducer)), transport, std::move(options));
    }
    TransferBinding::TransferBinding(std::shared_ptr<const PayloadPlan::State> plan, Buffer source, Buffer destination,
                                     std::shared_ptr<const Reducer> reducer, TransferTransport transport, TransferOptions options,
                                     bool layoutsValid)
    {
        auto state = std::make_shared<State>(std::move(plan), std::move(source), std::move(destination),
                                             std::move(reducer), transport, std::move(options));
        const auto routeComm = state->plan->route.Communicator();
        // Fixed control fields need no string broadcast. Min(x,-x) proves
        // exact agreement in one collective; widen before negating INT_MIN.
        const auto controls = state->Controls();
        constexpr size_t controlNumber = std::tuple_size_v<decltype(controls)>;
        int64_t agreed[2 * controlNumber + 2];
        for (index i = 0; i < controlNumber; ++i)
        {
            agreed[2 * i] = controls[i];
            agreed[2 * i + 1] = -controls[i];
        }
        agreed[2 * controlNumber] = layoutsValid;
        agreed[2 * controlNumber + 1] = state->source.GetDevice().space != MemorySpace::SYCL &&
                                        state->destination.GetDevice().space != MemorySpace::SYCL;
        MPI_Allreduce(MPI_IN_PLACE, agreed, int(2 * controlNumber + 2), MPI_INT64_T, MPI_MIN, routeComm);
        bool controlsAgree = true;
        for (index i = 0; i < controlNumber; ++i)
            controlsAgree = controlsAgree && agreed[2 * i] == -agreed[2 * i + 1];
        MPI::CheckPreflight(controlsAgree, "transfer binding policy differs between ranks");
        MPI::CheckPreflight(agreed[2 * controlNumber], "Array layout differs from compiled payload");
        MPI::CheckPreflight(agreed[2 * controlNumber + 1], "SYCL device halo transfer is unsupported");
        if (state->options.communicationWorker)
            CommunicationDetail::Preflight(state->SupportsWorker(), routeComm, true,
                                           "communication worker supports CPU MPI Direct/HostPacked only");
        DNDS_check_throw_info(state->ValidPreflight(), "invalid MPI transfer preflight policy");
        if (state->options.provider)
        {
            Agree(state->options.provider->Name(), routeComm);
            const auto &p = *state->plan;
            _provider = state->options.provider->Bind({p.route, p.source, p.destination, p.schema}, state->source,
                                                      state->destination, state->reducer, transport, state->options, layoutsValid);
            DNDS_check_throw_info(_provider, "transfer provider returned no binding");
            return;
        }
        if (state->reducer)
            Agree(state->reducer->identity, routeComm);
        CommunicationDetail::Preflight(state->SupportsDirectMemory(), routeComm, state->collectivePreflight,
                                       "Direct MPI pool/VMM memory requires verified allowStreamOrderedDeviceMemory; CUDA awareness alone is insufficient. Select explicit packing or ordinary preallocated device storage.");
        bool valid = true;
        const bool inherited = !state->options.context && !state->options.isolatedNamespace;
        if (inherited)
        {
            CommunicationDetail::Preflight(state->options.tag == 0 && !state->options.channel.empty(), routeComm,
                                           state->collectivePreflight, "inherited transfer needs a named channel and no explicit tag");
            Agree(state->options.channel, routeComm);
            state->options.context = state->plan->route.Context();
            state->tag = state->options.context->ReserveAgreed();
            state->options.tag = *state->tag;
        }
        CommunicationDetail::Preflight(!state->options.isolatedNamespace || !state->options.context, routeComm,
                                       state->collectivePreflight, "isolated transfer cannot also share a context");
        if (state->options.context)
        {
            int comparison = MPI_UNEQUAL;
            MPI_Comm_compare(routeComm, state->options.context->Communicator(), &comparison);
            valid = comparison == MPI_IDENT || comparison == MPI_CONGRUENT;
            state->comm = state->options.context->Communicator();
            try
            {
                if (valid && !inherited)
                    state->tag = state->options.context->Reserve(state->options.tag);
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("MPI row transfer preparation failed");
                valid = false;
            }
        }
        else
        {
            CommunicationDetail::Preflight(state->options.tag == 0, routeComm, state->collectivePreflight, "isolated transfer binding uses tag zero");
            MPI_Comm_dup(routeComm, &state->comm);
        }
        valid = valid && state->ValidMPI();
        // A rejected context can have a different group/order. Validate on the
        // route communicator; disabled safety agreement fails fast there too.
        CommunicationDetail::Preflight(valid, routeComm, state->collectivePreflight, transport == TransferTransport::DevicePacked ? "DevicePacked requires CUDA-aware MPI, one CUDA placement, a described schema, valid extents and collision resolution" : "invalid transfer binding: context/tag, collision, schema, placement, size or alias");
        try
        {
            state->CompileWorkspace();
        }
        catch (...)
        {
            MPI::AbortIfSolverFailure("MPI row transfer preparation failed");
            valid = false;
        }
        // Copy/direct bindings do not allocate a workspace. Reducer/transport
        // policy was agreed above, so all ranks take the same branch here.
        if (state->reducer || transport != TransferTransport::Direct)
            state->Preflight(valid, "cannot allocate/compile transfer workspace");
        state->InitializeRequests();
        _state = std::move(state);
    }

    void TransferBinding::State::CompileWorkspace()
    {
        const auto &p = *plan;
        if (reducer)
        {
            reductionLayout.emplace(p.CompileReduction());
            const auto &reduction = *reductionLayout;
            workspace = Buffer::Allocate(CheckedSize::Multiply(reduction.contributions.Elements(), p.schema.Extent()),
                                         transport == TransferTransport::HostPacked ? Device::Host() : destination.GetDevice(), AllocationOptions{p.schema.Alignment()});
            if (transport != TransferTransport::HostPacked && destination.GetDevice().space == MemorySpace::CUDA)
            {
                auto host = Buffer::Allocate(CheckedSize::Multiply(reduction.groups.size(), sizeof(Contribution)));
                {
                    auto w = host.Write();
                    std::copy(reduction.groups.begin(), reduction.groups.end(), w.View<Contribution>().data);
                }
                deviceGroups = Buffer::Allocate(host.Bytes(), destination.GetDevice());
                Copy(host, deviceGroups, {destination.GetDevice(), nullptr}).Wait();
            }
        }
        if (transport == TransferTransport::DevicePacked)
        {
            const auto device = source.GetDevice();
            auto upload = [device](const auto &values)
            {
                using T = typename std::decay_t<decltype(values)>::value_type;
                auto host = Buffer::Allocate(CheckedSize::Multiply(values.size(), sizeof(T)));
                {
                    auto write = host.Write();
                    std::copy(values.begin(), values.end(), write.template View<T>().data);
                }
                auto result = Buffer::Allocate(host.Bytes(), device);
                Copy(host, result, {device, nullptr}).Wait();
                return result;
            };
            std::vector<Detail::DevicePackField> fields;
            for (const auto &field : p.schema.Fields())
                fields.push_back({index(field.offset), index(CheckedSize::Multiply(field.count, ElementSchema::ScalarBytes(field.scalar)))});
            fieldCount = index(fields.size());
            packFields = upload(fields);
            auto compileRows = [&](const auto &peers, const RowLayout &layout, Buffer &metadata, index &rowCount, std::vector<index> &offsets, bool allocate = true)
            {
                std::vector<Detail::DevicePackRow> rows;
                offsets.push_back(0);
                for (const auto &peer : peers)
                {
                    index next = offsets.back();
                    for (auto iRow : peer)
                    {
                        const auto width = layout.RowSize(iRow);
                        DNDS_check_throw_info(width <= INT_MAX && next <= INT64_MAX - width, "device-packed logical extent overflow");
                        rows.push_back({width ? layout.ElementOffset(iRow, 0) : 0, layout.ComponentStride(), next, width});
                        next += width;
                    }
                    DNDS_check_throw_info(next - offsets.back() <= INT_MAX, "device-packed peer exceeds MPI element count");
                    offsets.push_back(next);
                }
                rowCount = index(rows.size());
                metadata = upload(rows);
                const auto bytes = CheckedSize::Multiply(size_t(offsets.back()), p.schema.Extent());
                DNDS_check_throw_info(bytes <= size_t(INT64_MAX), "device-packed byte extent exceeds signed indexing");
                return allocate ? Buffer::Allocate(bytes, device, AllocationOptions{p.schema.Alignment()}) : Buffer{};
            };
            // Sending to ourselves through an otherwise CUDA-aware MPI
            // may stage every chunk on the host. Keep the same row and
            // reduction ordering and reserve the self slice on device.
            int inter = 0;
            MPI_Comm_test_inter(comm, &inter);
            if (!inter)
            {
                MPI_Comm_rank(comm, &devicePeer);
                localPackedOnly = true;
                for (int peer = 0; peer < int(p.route.SendRows().size()); ++peer)
                    if (peer != devicePeer && (!p.route.SendRows()[peer].empty() || !p.route.ReceiveRows()[peer].empty()))
                        localPackedOnly = false;
            }
            deviceSend = compileRows(p.route.SendRows(), p.source, packRows, packRowCount, sendElements, !localPackedOnly);
            // Reduction contributions already use peer-major contiguous rows;
            // retain their order and combine only after receive completion.
            deviceReceive = compileRows(p.route.ReceiveRows(), p.destination, unpackRows, unpackRowCount, receiveElements, !reducer);
            if (reducer)
                deviceReceive = workspace;
            if (devicePeer >= 0)
                DNDS_check_throw_info(PackedCount(false, devicePeer) == PackedCount(true, devicePeer),
                                      "local packed transfer extent mismatch");
            if (localPackedOnly)
                deviceSend = deviceReceive;
        }
        if (transport == TransferTransport::HostPacked)
        {
            hostSource = Buffer::Allocate(source.Bytes());
            hostDestination = Buffer::Allocate(destination.Bytes());
            const size_t peers = p.route.SendRows().size();
            packedSend.resize(peers);
            packedReceive.resize(peers);
            packedSendSizes.resize(peers);
            for (size_t peer = 0; peer < peers; ++peer)
            {
                auto receiveType = reducer ? reductionLayout->receiveTypes[peer] : p.receiveTypes[peer];
                MPI_Count sendBytes = 0, receiveBytes = 0;
                MPI_Type_size_x(p.sendTypes[peer]->value, &sendBytes);
                MPI_Type_size_x(receiveType->value, &receiveBytes);
                DNDS_check_throw_info(sendBytes < INT_MAX && receiveBytes < INT_MAX, "host-packed peer payload exceeds MPI int count");
                int sendSize = 0, receiveSize = 0;
                MPI_Pack_size(1, p.sendTypes[peer]->value, comm, &sendSize);
                MPI_Pack_size(1, receiveType->value, comm, &receiveSize);
                packedSend[peer].resize(std::max(sendSize, 1));
                packedReceive[peer].resize(std::max(receiveSize, 1));
                int position = 0;
                if (sendBytes)
                    MPI_Pack(hostSource.LegacyPointer(), 1, p.sendTypes[peer]->value,
                             packedSend[peer].data(), int(packedSend[peer].size()), &position, comm);
                packedSendSizes[peer] = position;
            }
        }
    }

    void TransferBinding::State::InitializeRequests()
    {
        const auto &p = *plan;
        receives.reserve(p.route.ReceiveRows().size());
        sends.reserve(p.route.SendRows().size());
        auto *receiveBase = reducer ? workspace.LegacyPointer() : destination.LegacyPointer();
        if (options.mode == TransferMode::Persistent)
            for (int peer = 0; peer < int(p.route.SendRows().size()); ++peer)
            {
                if (peer == devicePeer)
                    continue;
                if (!p.route.ReceiveRows()[peer].empty())
                {
                    receives.push_back(MPI_REQUEST_NULL);
                    auto type = reducer ? reductionLayout->receiveTypes[peer] : p.receiveTypes[peer];
                    if (transport == TransferTransport::Direct)
                        MPI_Recv_init(receiveBase, 1, type->value, peer, options.tag, comm, &receives.back());
                    else if (transport == TransferTransport::DevicePacked)
                        MPI_Recv_init(PackedPointer(true, peer), PackedCount(true, peer), p.schema.Type(), peer, options.tag, comm, &receives.back());
                    else
                        MPI_Recv_init(packedReceive[peer].data(), int(packedReceive[peer].size()), MPI_PACKED,
                                      peer, options.tag, comm, &receives.back());
                }
                if (!p.route.SendRows()[peer].empty())
                {
                    sends.push_back(MPI_REQUEST_NULL);
                    if (transport == TransferTransport::Direct)
                        MPI_Send_init(source.LegacyPointer(), 1, p.sendTypes[peer]->value, peer, options.tag, comm, &sends.back());
                    else if (transport == TransferTransport::DevicePacked)
                        MPI_Send_init(PackedPointer(false, peer), PackedCount(false, peer), p.schema.Type(), peer, options.tag, comm, &sends.back());
                    else
                        MPI_Send_init(packedSend[peer].data(), packedSendSizes[peer], MPI_PACKED,
                                      peer, options.tag, comm, &sends.back());
                }
            }
    }

    bool TransferBinding::MatchesStorage(const RowTransferPlan &route, const ArrayStorage::Shared &source,
                                         const ArrayStorage::Shared &destination, const ElementSchema &schema) const
    {
        if (!_state || _state->reducer || !route._state || !route.Valid() || !source || !destination)
            return false;
        const auto &p = *_state->plan;
        return p.route._state == route._state && p.route._reverse == route._reverse &&
               p.source == source->Layout() && p.destination == destination->Layout() &&
               p.schema.Identity() == schema.Identity() && p.schema.Definition() == schema.Definition() &&
               Detail::SameBufferOperand(_state->source, source->Values()) &&
               Detail::SameBufferOperand(_state->destination, destination->Values());
    }

    /// One entry per shared namespace at the position of its first slot.
    /// Bound scratch by slot count, never by MPI_TAG_UB. All control ranks
    /// decide together whether another tag window is necessary.
    struct FixedBindingBatch::TagSet
    {
        static constexpr size_t words = 16, stride = 2 + words;
        std::shared_ptr<CommunicationContext> context;
        size_t needed = 0, next = 0;
        std::vector<int> selected;

        static void Select(const MPIInfo &control, std::vector<TagSet> &tags, std::vector<uint64_t> &occupancy)
        {
            for (int64_t first = 1;; first += 64 * words)
            {
                std::fill(occupancy.begin(), occupancy.end(), 0);
                for (size_t i = 0; i < tags.size(); ++i)
                {
                    auto *row = occupancy.data() + i * stride;
                    const auto &set = tags[i];
                    row[0] = set.needed - set.selected.size();
                    if (row[0])
                        row[1] = set.context->OccupiedTags<words>(first, row + 2);
                }
                // Identical remaining counts on members, zero off group. Any
                // rank's live reservation excludes that tag on the entire group.
                MPI::AllreduceInPlace<MPI::Reduction::BitOr>(
                    MPI::ContiguousView<uint64_t>{occupancy.data(), occupancy.size()}, control.comm);
                bool more = false;
                for (size_t i = 0; i < tags.size(); ++i)
                {
                    const auto *row = occupancy.data() + i * stride;
                    auto remaining = row[0];
                    for (size_t j = 0; remaining && j < words * 64; ++j)
                        if (!(row[2 + j / 64] & (uint64_t(1) << (j % 64))))
                        {
                            if (tags[i].context)
                                tags[i].selected.push_back(int(first + j));
                            --remaining;
                        }
                    DNDS_check_throw_info(!remaining || !row[1], "fixed binding communication tag namespace exhausted");
                    more = more || remaining;
                }
                if (!more)
                    break;
            }
        }
    };

    FixedBindingBatch::Bindings FixedBindingBatch::Prepare(const MPIInfo &control, const Requests &requests)
    {
        int inter = 0;
        DNDS_check_throw_info(control.comm != MPI_COMM_NULL &&
                                  MPI_Comm_test_inter(control.comm, &inter) == MPI_SUCCESS && !inter,
                              "fixed binding batch needs a control intracommunicator");
        const int count = requests.size() <= size_t(INT_MAX) / TagSet::stride ? int(requests.size()) : -1;
        // Validate control metadata and the need for tags in the existing
        // extent vote, including on ranks without any local slots.
        std::array<int, 4> range{count, -count, 1, MPIInfo(control.comm) == control};
        for (const auto &slot : requests)
            for (const auto &field : slot)
                if (!field._options.provider)
                    range[2] = 0;
        MPI::AllreduceInPlace<MPI::Reduction::Min>(range, control.comm);
        DNDS_check_throw_info(range[3], "invalid fixed binding control metadata");
        DNDS_check_throw_info(count >= 0 && range[0] == -range[1], "invalid or inconsistent fixed binding slot count");
        if (!count)
            return {};
        const bool needsTags = !range[2];

        Bindings result;
        std::vector<MPI::GroupDescription> descriptions;
        std::vector<TagSet> tags;
        std::vector<size_t> firstSlot;
        std::vector<uint64_t> occupancy;
        MPI::LocalStage(control, [&]
                        {
            result.resize(count);
            descriptions.resize(count);
            tags.resize(count);
            firstSlot.resize(count);
            if (needsTags)
                occupancy.resize(TagSet::stride * requests.size());
            std::map<const CommunicationContext::State *, size_t> namespaces;
            for (size_t i = 0; i < requests.size(); ++i)
            {
                if (requests[i].empty())
                    continue;
                const auto &route = requests[i].front()._route;
                DNDS_check_throw_info(route._state && route.Valid(), "invalid or stale fixed binding route");
                const auto context = route.Context();
                DNDS_check_throw_info(context && context->Communicator() != MPI_COMM_NULL &&
                                          MPI_Comm_test_inter(context->Communicator(), &inter) == MPI_SUCCESS && !inter,
                                      "fixed binding group needs an intracommunicator");
                const MPIInfo group(context->Communicator());
                firstSlot[i] = namespaces.emplace(context->_state.get(), i).first->second;
                auto &set = tags[firstSlot[i]];
                set.context = context;
                auto &g = descriptions[i];
                g.members = group.size;
                g.leader = group.rank == 0;
                // Include the namespace sharing pattern and exact rank order.
                // Length prefixes make arbitrary channels and binary provider
                // identifiers unambiguous, including embedded NULs.
                const auto number = [&](auto value) { g.bytes += std::to_string(value) + ","; };
                const auto text = [&](const std::string &value) { number(value.size()); g.bytes += value; };
                for (int rank : MPI::ControlRanks(group.comm, group.size, control.comm))
                    number(rank);
                number(firstSlot[i]);
                number(requests[i].size());
                result[i].reserve(requests[i].size());
                for (const auto &r : requests[i])
                {
                    const auto &o = r._options;
                    DNDS_check_throw_info(r._route._state && r._route.Valid() && context->SharesResource(*r._route.Context()) &&
                                              r._source && r._destination && r._source->IsValid() && r._destination->IsValid(),
                                          "fixed binding needs live routes, one namespace per slot and published arrays");
                    const auto &src = r._source->Layout();
                    const auto &dst = r._destination->Layout();
                    DNDS_check_throw_info(!src.IsVariable() && !dst.IsVariable() && src.Width() == dst.Width() &&
                                              src.RowCount() == r._route.SourceRows() && dst.RowCount() == r._route.DestinationRows(),
                                          "fixed binding needs matching logical widths and route extents");
                    DNDS_check_throw_info(!o.context && !o.isolatedNamespace && !o.tag && !o.channel.empty(),
                                          "fixed binding needs a named inherited channel");
                    auto p = std::make_shared<PayloadPlan::State>(r._route, src, dst, r._schema);
                    auto state = std::make_shared<TransferBinding::State>(p, r._source->Values(), r._destination->Values(),
                                                                          nullptr, r._transport, o);
                    DNDS_check_throw_info((o.mode == TransferMode::Persistent || o.mode == TransferMode::Transient) &&
                                              state->ValidPreflight() && (!o.communicationWorker || state->SupportsWorker()) &&
                                              state->source.GetDevice().space != MemorySpace::SYCL &&
                                              state->destination.GetDevice().space != MemorySpace::SYCL,
                                          "unsupported fixed binding policy, worker or device");
                    number(r._route._reverse);
                    number(src.Width());
                    text(r._schema.Identity());
                    text(r._schema.Definition());
                    text(o.channel);
                    for (auto value : state->Controls())
                        number(value);
                    if (o.provider)
                    {
                        const auto identity = o.provider->BatchIdentity();
                        DNDS_check_throw_info(!identity.empty(), "transfer provider cannot prepare rank-local bindings");
                        text(o.provider->Name());
                        text(identity);
                    }
                    else
                    {
                        p->CompileTypes();
                        ++set.needed;
                    }
                    result[i].push_back(TransferBinding(std::move(state)));
                }
            }
            for (auto &set : tags)
                set.selected.reserve(set.needed); }, "fixed binding description failed on another rank");
        MPI::AgreeGroupDescriptions(control, descriptions);

        if (needsTags)
            TagSet::Select(control, tags, occupancy);

        // MPI persistent initialization and provider compilation are local.
        // On any rejection all candidates retire before the caller can retry.
        MPI::LocalStage(control, [&]
                        {
            for (size_t i = 0; i < result.size(); ++i)
                for (auto &binding : result[i])
                {
                    auto &s = *binding._state;
                    auto &o = s.options;
                    const auto &p = *s.plan;
                    if (o.provider)
                    {
                        binding._provider = o.provider->BindLocal({p.route, p.source, p.destination, p.schema},
                                                                 s.source, s.destination, s.transport, o);
                        DNDS_check_throw_info(binding._provider, "transfer provider returned no binding");
                        continue;
                    }
                    auto &set = tags[firstSlot[i]];
                    o.context = p.route.Context();
                    s.comm = o.context->Communicator();
                    s.tag = o.context->Reserve(set.selected.at(set.next++));
                    o.tag = *s.tag;
                    DNDS_check_throw_info(s.ValidMPI() && s.SupportsDirectMemory(),
                                          "invalid fixed binding buffers, placement, collision or Direct MPI memory policy");
                    s.CompileWorkspace();
                    s.InitializeRequests();
                } }, "fixed binding compilation failed on another rank");
        return result;
    }

    using Detail::TransferAccess;
    struct TransferOperation::State
    {
        std::shared_ptr<TransferBinding::State> binding;
        TransferAccess source, destination, workspace;
        ExecutionContext context;
        bool started = false, destinationReady = false;
        bool sendsStarted = false, unpackStarted = false, packingSubmitted = false;
        Completion packedReady, unpackReady;
        AccessTrackingContext::Submission checked;
        std::shared_ptr<const AccessOrder> order;
        bool Prepare(bool scheduled, bool checkedAccess, bool callerValid);
        void CancelPrepared();
        void Post();
        void PackHost();
        ~State() { checked.Complete(); }
    };
    struct TransferOperation::WorkerState
    {
        // Controller retains the operation (including MPI resources). The task
        // only borrows it, and publishes completion under this mutex before its
        // final access. Wait/destruction never free MPI owners on the worker.
        std::unique_ptr<TransferOperation> operation;
        mutable std::mutex mutex;
        std::condition_variable ready;
        bool destinationReady = false, done = false;

        /// Reserve the binding on the controller. Only the committed
        /// worker task may touch its MPI requests until completion.
        static WorkerState *Attach(TransferOperation &owner)
        {
            auto pending = std::make_unique<WorkerState>();
            pending->operation = std::make_unique<TransferOperation>(std::move(owner));
            auto &binding = *pending->operation->_state->binding;
            {
                std::lock_guard<std::mutex> lock(binding.mutex);
                binding.active = true;
            }
            owner._worker = std::move(pending);
            return owner._worker.get();
        }
        void Complete()
        {
            operation->WaitDestinationReady();
            {
                std::lock_guard<std::mutex> lock(mutex);
                destinationReady = true;
                ready.notify_all();
            }
            operation->Wait();
            std::lock_guard<std::mutex> lock(mutex);
            done = true;
            ready.notify_all();
        }
        void Wait(bool destinationOnly)
        {
            std::unique_lock<std::mutex> lock(mutex);
            ready.wait(lock, [&]
                       { return destinationOnly ? destinationReady : done; });
        }
        bool Test() const
        {
            std::lock_guard<std::mutex> lock(mutex);
            return done;
        }
    };
    struct TransferOperation::ManagedState final : ExecutionProgress, StreamEvent::State
    {
        TransferOperation operation;
        std::shared_ptr<const AccessOrder> order;
        const std::thread::id controller = std::this_thread::get_id();
        std::atomic<bool> done{false};
        bool armed = false;
        void CheckController() const
        {
            DNDS_check_throw_info(std::this_thread::get_id() == controller, "managed MPI transfer needs its controller thread");
        }
        void Retire()
        {
            operation = {}; // MPI/provider owners are dropped only here.
            done.store(true, std::memory_order_release);
            NotifyCompletion();
        }
        bool Poll() override
        {
            CheckController();
            if (done.load(std::memory_order_acquire))
                return true;
            if (!armed)
                return false;
            if (!operation.Test())
                return false;
            Retire();
            return true;
        }
        bool Ready() const override
        {
            if (std::this_thread::get_id() == controller)
                return const_cast<ManagedState *>(this)->Poll();
            return done.load(std::memory_order_acquire);
        }
        void Wait() const override
        {
            if (done.load(std::memory_order_acquire))
                return;
            CheckController();
            auto &self = *const_cast<ManagedState *>(this);
            DNDS_check_throw_info(armed, "managed MPI operation was not submitted");
            self.operation.Wait();
            self.Retire();
        }
    };

    bool TransferOperation::State::Prepare(bool scheduled, bool checkedAccess, bool callerValid)
    {
        auto &_state = binding;
        auto *op = this;
        const auto context = this->context;
        bool valid = callerValid && _state->plan->route.Valid();
        {
            std::lock_guard<std::mutex> lock(_state->mutex);
            valid = valid && !_state->active;
        }
        try
        {
            DNDS_check_throw_info(valid, "transfer binding is active or routing is stale");
            auto ctx = [context](const Buffer &b)
            { return b.GetDevice() == Device::Host() ? ExecutionContext::Host() : context; };
            op->source.Acquire(_state->source, ctx(_state->source), false, scheduled, checkedAccess);
            op->destination.Acquire(_state->destination, ctx(_state->destination), true, scheduled, checkedAccess);
            if (_state->reducer)
                op->workspace.Acquire(_state->workspace, ctx(_state->workspace), true, scheduled, checkedAccess);
            // Producers must have released their write leases. This event also
            // orders prior work on the caller's stream before portable MPI.
            if (_state->transport == TransferTransport::DevicePacked)
            {
                op->packingSubmitted = true;
                Detail::LaunchDevicePacking(context, op->source.View<uint8_t>().data, _state->deviceSend.LegacyPointer(),
                                            static_cast<const Detail::DevicePackRow *>(_state->packRows.LegacyPointer()), _state->packRowCount,
                                            static_cast<const Detail::DevicePackField *>(_state->packFields.LegacyPointer()), _state->fieldCount, index(_state->plan->schema.Extent()), false);
                // Mixed routes copy between disjoint peer-major slices.
                // The pack event covers this copy as well as the source read.
                _state->RouteLocalPacket(context);
                op->packedReady = Completion::Record(context);
            }
            else
                Completion::Record(context).Wait();
            if (!_state->options.communicationWorker)
                PackHost();
        }
        catch (...)
        {
            MPI::AbortIfSolverFailure("MPI row transfer preparation failed");
            valid = false;
        }

        return valid;
    }
    void TransferOperation::State::CancelPrepared()
    {
        auto *op = this;
        // Some peers may have queued packing before collective rejection.
        // Drain that read-only prefix before releasing the source lease.
        if (op->packingSubmitted)
            Completion::Record(context).Wait();
        op->source.CancelUnmodified();
        op->destination.CancelUnmodified();
        op->workspace.CancelUnmodified();
    }
    void TransferOperation::State::PackHost()
    {
        auto &_state = binding;
        auto *op = this;
        const auto context = this->context;
        if (_state->transport == TransferTransport::HostPacked)
        {
            auto stage = [context](const void *src, Device sd, void *dst, size_t bytes)
            { Detail::CopyBytes(src, sd, dst, Device::Host(), bytes, sd == Device::Host() ? ExecutionContext::Host() : context).Wait(); };
            stage(op->source.View<uint8_t>().data, _state->source.GetDevice(), _state->hostSource.LegacyPointer(), _state->source.Bytes());
            stage(op->destination.View<uint8_t>().data, _state->destination.GetDevice(), _state->hostDestination.LegacyPointer(), _state->destination.Bytes());
            for (size_t peer = 0; peer < _state->packedSend.size(); ++peer)
            {
                if (!_state->packedSendSizes[peer])
                    continue;
                int position = 0;
                MPI_Pack(_state->hostSource.LegacyPointer(), 1, _state->plan->sendTypes[peer]->value,
                         _state->packedSend[peer].data(), int(_state->packedSend[peer].size()), &position, _state->comm);
                DNDS_check_throw_info(position == _state->packedSendSizes[peer], "MPI packed payload size changed");
            }
        }
    }
    void TransferOperation::State::Post()
    {
        auto &_state = binding;
        auto *op = this;
        if (_state->options.communicationWorker)
            PackHost();
        if (_state->transport == TransferTransport::DevicePacked)
            op->source.Complete(op->packedReady);
        {
            std::lock_guard<std::mutex> lock(_state->mutex);
            _state->active = true;
        }
        if (_state->options.mode == TransferMode::Persistent)
        {
            if (!_state->receives.empty())
                MPI_Startall(int(_state->receives.size()), _state->receives.data());
            if (_state->transport != TransferTransport::DevicePacked && !_state->sends.empty())
                MPI_Startall(int(_state->sends.size()), _state->sends.data());
        }
        else
        {
            auto &b = *_state;
            const auto &p = *b.plan;
            b.receives.clear();
            b.sends.clear();
            for (int peer = 0; peer < int(p.route.SendRows().size()); ++peer)
            {
                if (peer == b.devicePeer)
                    continue;
                if (!p.route.ReceiveRows()[peer].empty())
                {
                    b.receives.push_back(MPI_REQUEST_NULL);
                    auto type = b.reducer ? b.reductionLayout->receiveTypes[peer] : p.receiveTypes[peer];
                    if (b.transport == TransferTransport::Direct)
                        MPI_Irecv(b.reducer ? op->workspace.View<uint8_t>().data : op->destination.View<uint8_t>().data, 1,
                                  type->value, peer, b.options.tag, b.comm, &b.receives.back());
                    else if (b.transport == TransferTransport::DevicePacked)
                        MPI_Irecv(b.PackedPointer(true, peer), b.PackedCount(true, peer), p.schema.Type(), peer, b.options.tag, b.comm, &b.receives.back());
                    else
                        MPI_Irecv(b.packedReceive[peer].data(), int(b.packedReceive[peer].size()), MPI_PACKED,
                                  peer, b.options.tag, b.comm, &b.receives.back());
                }
                if (b.transport != TransferTransport::DevicePacked && !p.route.SendRows()[peer].empty())
                {
                    b.sends.push_back(MPI_REQUEST_NULL);
                    if (b.transport == TransferTransport::Direct)
                        MPI_Isend(op->source.View<uint8_t>().data, 1, p.sendTypes[peer]->value,
                                  peer, b.options.tag, b.comm, &b.sends.back());
                    else
                        MPI_Isend(b.packedSend[peer].data(), b.packedSendSizes[peer], MPI_PACKED,
                                  peer, b.options.tag, b.comm, &b.sends.back());
                }
            }
        }
        op->sendsStarted = _state->transport != TransferTransport::DevicePacked;
        op->started = true;
    }
    TransferOperation TransferBinding::Begin(ExecutionContext context) const
    {
        return Start(context, false);
    }
    TransferOperation TransferBinding::BeginScheduled(ExecutionContext context, bool callerValid) const
    {
        return Start(context, true, {}, 0, callerValid);
    }
    TransferOperation TransferBinding::BeginScheduled(const ExecutionStream &stream, bool callerValid) const
    {
        return StartManaged(stream, false, callerValid, true);
    }
    TransferOperation TransferBinding::BeginChecked(const ExecutionStream &stream, bool callerValid) const
    {
        return StartManaged(stream, true, callerValid, true);
    }
    TransferOperation TransferBinding::BeginReadyScheduled(const ExecutionStream &stream, bool callerValid) const
    {
        return StartManaged(stream, false, callerValid, false);
    }
    TransferOperation TransferBinding::BeginReadyChecked(const ExecutionStream &stream, bool callerValid) const
    {
        return StartManaged(stream, true, callerValid, false);
    }
    TransferOperation TransferBinding::StartManaged(const ExecutionStream &stream, bool checked,
                                                    bool callerValid, bool observeProducer,
                                                    EagerEngine *emptyEngine, Posting posting) const
    {
        // A batch retains the route and buffers for Matches even for native
        // providers, but that description owns no MPI launch communicator.
        DNDS_check_throw_info(_state && !_provider, "managed MPI begin requires an MPI binding; native providers use Enqueue");
        const bool emptyDirect = emptyEngine && HasEmptyDirectPayload();
        auto managed = emptyDirect ? std::shared_ptr<TransferOperation::ManagedState>{}
                                   : std::make_shared<TransferOperation::ManagedState>();
        bool valid = callerValid;
        bool idle = true;
        ExecutionContext context;
        try
        {
            if (!emptyDirect)
                stream.RegisterProgress(managed); // Before preparing/packing/posting.
            context = stream.Context();
            if (emptyDirect)
            {
                std::lock_guard<std::mutex> lock(_state->mutex);
                idle = !_state->active;
            }
            else if (observeProducer && !checked && context.device == Device::Host())
                stream.Record().WaitHost();
        }
        catch (...)
        {
            MPI::AbortIfSolverFailure("managed MPI registration failed");
            valid = false; // Fold into the existing launch preflight, no new allreduce.
        }
        if (emptyDirect)
        {
            // A locally empty participant still enters the exact preflight
            // sequence of its nonempty peers without reserving buffers or
            // requiring a CPU-visible producer prefix.
            if (checked)
            {
                _state->Preflight(valid && idle && bool(stream._tracking),
                                  "checked MPI stream preflight failed on a rank", posting);
                _state->Preflight(true, "unordered checked MPI access on a rank", posting);
            }
            const auto placed = [&](const Buffer &buffer)
            { return buffer.GetDevice() == Device::Host() || buffer.GetDevice() == context.device; };
            _state->Preflight(valid && idle && _state->plan->route.Valid() &&
                                  placed(_state->source) && placed(_state->destination),
                              "transfer access/stream preflight failed on a rank", posting);
            try
            {
                // An empty transfer needs only a stream marker. Capturing the
                // MPI binding could retire the last request and tag from a
                // compute worker if a later batch member rejects admission.
                emptyEngine->Submit(stream, [](ExecutionContext) {});
                TransferOperation result;
                result._nativeCompletion = std::make_shared<StreamEvent>(stream.Record());
                return result;
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("empty MPI transfer submission failed");
                throw;
            }
        }
        try
        {
            managed->operation = checked ? StartChecked(stream, valid, observeProducer, posting)
                                         : Start(context, true, {}, 0, valid, posting);
            managed->order = managed->operation.CheckedOrder();
            managed->armed = posting == Posting::Immediate;
        }
        catch (...)
        {
            MPI::AbortIfSolverFailure("managed MPI submission failed");
            managed->done = true; // Rejected before posting; registry can retire it.
            throw;
        }
        TransferOperation result;
        result._managed = std::move(managed);
        return result;
    }
    TransferOperation TransferBinding::StartChecked(const ExecutionStream &stream,
                                                    bool callerValid, bool observeProducer, Posting posting) const
    {
        DNDS_check_throw_info(_state && !_provider, "BeginChecked is an MPI bridge; native providers use Enqueue");
        auto tracking = stream._tracking;
        uint64_t lane = 0;
        bool valid = callerValid;
        try
        {
            DNDS_check_throw_info(tracking, "BeginChecked needs a checked execution stream");
            StreamEvent ready;
            if (observeProducer)
            {
                ready = stream.Record();
                if (stream.Context().device == Device::Host())
                    ready.WaitHost();
            }
            {
                std::lock_guard<std::mutex> lock(_state->mutex);
                DNDS_check_throw_info(!_state->active, "checked transfer binding is active");
                if (_state->tracking != tracking)
                {
                    if (_state->tracking)
                        _state->tracking->RetireLane(_state->lane);
                    _state->tracking = tracking;
                    _state->lane = tracking->NewLane();
                }
                lane = _state->lane;
            }
            if (observeProducer)
                tracking->WaitFor(lane, ready._order, [] {});
        }
        catch (...)
        {
            MPI::AbortIfSolverFailure("MPI row transfer preparation failed");
            valid = false;
        }
        _state->Preflight(valid, "checked MPI stream preflight failed on a rank", posting);
        return Start(stream.Context(), true, std::move(tracking), lane, true, posting);
    }
    void TransferBinding::Enqueue(EagerEngine &engine, const ExecutionStream &stream) const
    {
        DNDS_check_throw_info(_provider, "MPI transfer requires explicit host progress; Enqueue needs a stream-native provider");
        _provider->Enqueue(engine, stream);
    }
    TransferOperation TransferBinding::Start(ExecutionContext context, bool scheduled, std::shared_ptr<AccessTrackingContext> tracking, uint64_t lane, bool callerValid, Posting posting) const
    {
        if (_provider)
        {
            DNDS_check_throw_info(callerValid, "native transfer provider requires caller-coordinated preflight");
            return TransferOperation(_provider->Begin(context, scheduled));
        }
        auto op = std::make_unique<TransferOperation::State>();
        op->binding = _state;
        op->context = context;
        auto begin = [&]
        {
            const bool valid = op->Prepare(scheduled, bool(tracking), callerValid);
            try
            {
                _state->Preflight(valid, "transfer access/stream preflight failed on a rank", posting);
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("MPI row transfer preparation failed");
                op->CancelPrepared();
                throw;
            }
            if (posting == Posting::Immediate && !_state->options.communicationWorker)
                op->Post();
        };
        if (tracking)
        {
            std::vector<ScheduledBufferAccess> accesses{{_state->source, AccessMode::Read}, {_state->destination, AccessMode::Write}};
            // Private workspaces are retained by the binding and only one
            // operation may be active. Declare them as well for release proof.
            for (const auto *buffer : {&_state->workspace, &_state->deviceSend, &_state->deviceReceive, &_state->hostSource, &_state->hostDestination})
                if (buffer->Identity())
                    accesses.push_back({*buffer, AccessMode::Write});
            tracking->Submit(lane, accesses, [&](auto submission)
                             { op->checked = submission; begin(); }, [&](bool valid)
                             { _state->Preflight(valid, "unordered checked MPI access on a rank", posting); });
        }
        else
            begin();
        TransferOperation result(std::move(op));
        if (tracking)
            result._state->order = tracking->Record(lane, [] {});
        if (_state->options.communicationWorker && posting == Posting::Immediate)
        {
            try
            {
                auto *pending = TransferOperation::WorkerState::Attach(result);
                _state->options.communicationWorker->Submit([pending]
                                                            {
                    pending->operation->_state->Post();
                    pending->Complete(); });
            }
            catch (...)
            {
                MPI::Abort(_state->comm, "communication worker submission failed");
            }
        }
        return result;
    }
    std::vector<TransferOperation> TransferBatch::SubmitAfter(
        const CommunicationContext &control, EagerEngine &engine,
        const ExecutionStream &communication, StreamEvent producer,
        const std::vector<const TransferBinding *> &members, std::exception_ptr failure)
    {
        std::vector<TransferOperation> operations;
        if (!failure)
            try
            {
                DNDS_check_throw_info(engine.Owns(communication), "batch communication stream belongs to another engine");
                operations.resize(members.size());
                std::unordered_set<const void *> unique;
                bool observeOnHost = false;
                for (const auto *member : members)
                {
                    DNDS_check_throw_info(member, "null transfer in batch");
                    const auto &state = member->_state;
                    const void *identity = state ? static_cast<const void *>(state.get()) : member->_provider.get();
                    DNDS_check_throw_info(identity && unique.insert(identity).second,
                                          "empty or repeated binding in transfer batch");
                    if (!state || member->_provider)
                        continue;
                    observeOnHost |= state->transport != TransferTransport::DevicePacked && !member->HasEmptyDirectPayload();
                }
                if (observeOnHost)
                    producer.WaitHost();
                communication.WaitFor(std::move(producer));
                for (size_t i = 0; i < members.size(); ++i)
                {
                    const auto &binding = *members[i];
                    if (binding._provider)
                        continue;
                    const bool importOrder = engine.ChecksAccess() && binding._state->transport == TransferTransport::DevicePacked;
                    operations[i] = binding.StartManaged(communication, engine.ChecksAccess(), true, importOrder,
                                                         &engine, TransferBinding::Posting::Reserve);
                }
            }
            catch (...)
            {
                MPI::AbortIfSolverFailure("transfer batch preparation failed");
                failure = std::current_exception();
            }

        // All CPU reservations and device pack launches precede this point.
        // Device packs may run during the vote. No field has posted yet.
        int valid = !failure;
        if (control.ChecksCollectivePreflight())
        {
            MPI_Request agreement = MPI_REQUEST_NULL;
            if (MPI_Iallreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, control.Communicator(), &agreement) != MPI_SUCCESS ||
                MPI_Wait(&agreement, MPI_STATUS_IGNORE) != MPI_SUCCESS)
                MPI::Abort(control.Communicator(), "transfer batch agreement failed");
        }
        else if (!valid)
            MPI::Abort(control.Communicator(), "unchecked transfer batch preparation failed");
        if (!valid)
        {
            for (auto &operation : operations)
                if (auto &pending = operation._managed)
                {
                    pending->operation._state->CancelPrepared();
                    pending->Retire();
                }
            if (failure)
                std::rethrow_exception(failure);
            MPI::CheckPreflight(false, "a peer rejected the transfer batch");
        }
        // Reservations stay on the controller until the batch is admitted.
        // Queue every post before any blocking completion on each FIFO.
        // Peer order can differ, even for two fields sharing one worker.
        try
        {
            for (size_t i = 0; i < members.size(); ++i)
            {
                if (members[i]->_provider)
                    operations[i] = members[i]->SubmitReady(engine, communication);
                else if (auto &pending = operations[i]._managed)
                {
                    if (auto &worker = members[i]->_state->options.communicationWorker)
                    {
                        auto *entry = TransferOperation::WorkerState::Attach(pending->operation);
                        worker->Submit([entry]
                                       { entry->operation->_state->Post(); });
                    }
                    else
                        pending->operation._state->Post();
                    pending->armed = true;
                }
                // An empty direct binding already has a no-op stream event.
            }
            for (size_t i = 0; i < members.size(); ++i)
                if (auto &pending = operations[i]._managed)
                    if (auto *entry = pending->operation._worker.get())
                        members[i]->_state->options.communicationWorker->Submit([entry]
                                                                                { entry->Complete(); });
        }
        catch (...)
        {
            MPI::AbortCaught(control.Communicator(), "transfer batch failed after commit");
        }
        return operations;
    }

    TransferGroup::TransferGroup(std::shared_ptr<CommunicationContext> context, std::vector<TransferBinding> bindings)
        : _context(std::move(context)), _bindings(std::move(bindings))
    {
        DNDS_check_throw_info(_context, "transfer group needs a live coordinated communication context");
        bool valid = true;
        std::string signature;
        std::vector<const void *> owners;
        for (const auto &binding : _bindings)
        {
            const auto &state = binding._state;
            if (!state || binding._provider)
            {
                valid = false;
                continue;
            }
            valid = valid && !state->options.communicationWorker && state->options.context == _context &&
                    bool(_bindings.front()._state) &&
                    state->collectivePreflight == _bindings.front()._state->collectivePreflight &&
                    state->options.mode == TransferMode::Persistent &&
                    state->source.GetDevice() == Device::Host() && state->destination.GetDevice() == Device::Host() &&
                    (state->transport == TransferTransport::Direct || state->transport == TransferTransport::HostPacked) &&
                    std::find(owners.begin(), owners.end(), state.get()) == owners.end();
            owners.push_back(state.get());
            signature += std::to_string(state->options.tag) + ":";
        }
        // Ordered tags identify the exact member set in this shared namespace.
        // This required setup agreement is never a per-Begin policy handshake.
        Agree(signature, _context->Communicator(), valid);
    }
    std::vector<TransferOperation> TransferGroup::Begin() const
    {
        DNDS_check_throw_info(_context, "transfer group was moved");
        std::vector<TransferOperation> operations;
        if (_bindings.empty())
            return operations;
        bool valid = true;
        try
        {
            operations.reserve(_bindings.size());
            for (const auto &binding : _bindings)
            {
                auto state = std::make_unique<TransferOperation::State>();
                state->binding = binding._state;
                state->context = ExecutionContext::Host();
                operations.push_back(TransferOperation(std::move(state)));
                // Do not short circuit: all successfully acquired fields must
                // be present in the rollback set before agreement/posting.
                const bool prepared = operations.back()._state->Prepare(false, false, true);
                valid = prepared && valid;
            }
        }
        catch (...)
        {
            MPI::AbortIfSolverFailure("MPI row transfer preparation failed");
            valid = false;
        }
        try
        {
            _bindings.front()._state->Preflight(valid, "transfer group reservation failed on a rank");
        }
        catch (...)
        {
            MPI::AbortIfSolverFailure("MPI row transfer preparation failed");
            for (auto &operation : operations)
                operation._state->CancelPrepared();
            throw;
        }
        // Persistent requests and all payload/lease owners are already ready.
        // Keep field messages/tags separate; no coalescing or packing is added.
        for (auto &operation : operations)
            operation._state->Post();
        return operations;
    }
    TransferOperation::TransferOperation() = default;
    bool TransferBinding::HasEmptyDirectPayload() const
    {
        return _state && !_provider && _state->emptyDirectPayload;
    }
    TransferOperation TransferBinding::SubmitReady(EagerEngine &engine, const ExecutionStream &communication,
                                                   bool callerValid) const
    {
        DNDS_check_throw_info(engine.Owns(communication), "transfer stream belongs to another runtime");
        if (HasEmptyDirectPayload())
            return StartManaged(communication, engine.ChecksAccess(), callerValid, false, &engine);
        if (!_provider)
        {
            // A device pack is enqueued on the supplied stream. Its private
            // tracking lane must import the producer event even though no
            // host observation of the source is needed before posting receives.
            if (engine.ChecksAccess() && _state && _state->transport == TransferTransport::DevicePacked)
                return BeginChecked(communication, callerValid);
            return engine.ChecksAccess() ? BeginReadyChecked(communication, callerValid)
                                         : BeginReadyScheduled(communication, callerValid);
        }
        DNDS_check_throw_info(callerValid, "native transfer caller validation failed");
        Enqueue(engine, communication);
        TransferOperation operation;
        operation._nativeCompletion = std::make_shared<StreamEvent>(communication.Record());
        return operation;
    }
    TransferOperation TransferBinding::SubmitAfter(EagerEngine &engine, const ExecutionStream &communication,
                                                   StreamEvent producer, bool callerValid) const
    {
        DNDS_check_throw_info(engine.Owns(communication), "transfer stream belongs to another runtime");
        try
        {
            if (!_provider && (!_state || _state->transport != TransferTransport::DevicePacked))
            {
                // Portable MPI posting (and empty-payload CUDA communication
                // lanes waiting on non-CUDA producers) needs the producer
                // visible on the host before WaitFor / collective Preflight.
                if (!HasEmptyDirectPayload() ||
                    (communication.Context().device.space == MemorySpace::CUDA && !producer.Ready()))
                {
                    producer.WaitHost();
                }
            }
            communication.WaitFor(std::move(producer));
        }
        catch (...)
        {
            MPI::AbortIfSolverFailure("transfer producer wait failed");
            if (_provider)
                throw;
            callerValid = false;
        }
        return SubmitReady(engine, communication, callerValid);
    }
    void TransferOperation::EnqueueWait(const ExecutionStream &consumer) const
    {
        auto completion = CompletionEvent();
        if (!_nativeCompletion && consumer.Context().device.space == MemorySpace::CUDA)
        {
            // Portable MPI has no native CUDA stream completion. Progress its
            // requests and any device unpack on the permitted controller, then
            // import the completed ordering record. This bridge is explicitly
            // non-capturable; ordinary Stream::WaitFor remains strict.
            completion.WaitHost();
        }
        consumer.WaitFor(std::move(completion));
    }
    StreamEvent TransferOperation::ManagedCompletion() const
    {
        if (_nativeCompletion)
            return *_nativeCompletion;
        if (!_managed)
            return {};
        StreamEvent result(_managed);
        result._order = _managed->order;
        return result;
    }
    StreamEvent TransferOperation::CompletionEvent() const
    {
        if (_nativeCompletion)
            return *_nativeCompletion;
        DNDS_check_throw_info(_managed,
                              "completion event requires a managed transfer");
        return ManagedCompletion();
    }
    std::shared_ptr<const AccessOrder> TransferOperation::CheckedOrder() const
    {
        if (_nativeCompletion)
            return _nativeCompletion->_order;
        if (_managed)
            return _managed->order;
        if (_worker)
            return _worker->operation->CheckedOrder();
        return _state ? _state->order : nullptr;
    }
    TransferOperation::TransferOperation(std::unique_ptr<State> state) : _state(std::move(state)) {}
    TransferOperation::TransferOperation(std::unique_ptr<Detail::TransferProviderOperation> provider) : _provider(std::move(provider)) {}
    TransferOperation::TransferOperation(TransferOperation &&) noexcept = default;
    TransferOperation &TransferOperation::operator=(TransferOperation &&other) noexcept
    {
        if (this != &other)
        {
            try
            {
                if (!_managed && !_nativeCompletion && (!_provider || !_provider->Finished()))
                    Wait();
            }
            catch (...)
            {
                MPI::Abort(_state ? _state->binding->comm : MPI_COMM_WORLD, "transfer replacement completion failed");
            }
            _managed = std::move(other._managed);
            _nativeCompletion = std::move(other._nativeCompletion);
            _state = std::move(other._state);
            _provider = std::move(other._provider);
            _worker = std::move(other._worker);
        }
        return *this;
    }
    TransferOperation::~TransferOperation()
    {
        if (_managed || _nativeCompletion || (_provider && _provider->Finished()))
            return; // Runtime inventory, not handle scope, owns retirement.
        // Waiting while unwinding a rank-local exception can strand this rank
        // before the application reaches its fatal handler: a peer may never
        // post the matching operation. Normal RAII retirement still drains;
        // exceptional retirement of active MPI work is unconditionally fatal.
        if (((_state && _state->started) || (_worker && !_worker->Test())) && std::uncaught_exceptions())
            DNDS::assert_false_info("no exception while an MPI transfer is active", __FILE__, __LINE__,
                                    "cannot drain an active MPI transfer during exception unwinding; aborting instead of risking unmatched MPI waits");
        try
        {
            Wait();
        }
        catch (...)
        {
            MPI::Abort(_state ? _state->binding->comm : MPI_COMM_WORLD, "transfer destruction completion failed");
        }
    }
    bool TransferOperation::PostPackedSends(bool wait)
    {
        auto &s = *_state;
        auto &b = *s.binding;
        if (s.sendsStarted)
            return true;
        try
        {
            if (wait)
                s.packedReady.Wait();
            else if (!s.packedReady.Ready())
                return false;
            if (b.options.mode == TransferMode::Persistent)
            {
                if (!b.sends.empty())
                    MPI_Startall(int(b.sends.size()), b.sends.data());
            }
            else
            {
                b.sends.clear();
                for (int peer = 0; peer < int(b.plan->route.SendRows().size()); ++peer)
                    if (peer != b.devicePeer && !b.plan->route.SendRows()[peer].empty())
                    {
                        b.sends.push_back(MPI_REQUEST_NULL);
                        MPI_Isend(b.PackedPointer(false, peer), b.PackedCount(false, peer), b.plan->schema.Type(), peer, b.options.tag, b.comm, &b.sends.back());
                    }
            }
        }
        catch (const std::exception &error)
        {
            // Receives are posted but sends may be missing. Neither a retry,
            // a destructor drain nor an error Allreduce can be matched safely.
            MPI::Abort(b.comm, std::string("packed MPI send preparation failed after receives were posted: ") + error.what());
        }
        catch (...)
        {
            MPI::Abort(b.comm, "packed MPI send preparation failed after receives were posted");
        }
        s.sendsStarted = true;
        return true;
    }
    void TransferOperation::WaitDestinationReady()
    {
        if (_nativeCompletion)
        {
            _nativeCompletion->WaitHost();
            return;
        }
        if (_managed)
        {
            if (_managed->done.load(std::memory_order_acquire))
                return;
            _managed->CheckController();
            _managed->operation.WaitDestinationReady();
            return;
        }
        if (_worker)
        {
            _worker->Wait(true);
            return;
        }
        if (_provider)
            _provider->WaitDestinationReady();
        else
            CompleteDestination(true);
    }
    bool TransferOperation::CompleteDestination(bool wait)
    {
        if (!_state || !_state->started || _state->destinationReady)
            return true;
        if (!PostPackedSends(wait))
            return false;
        auto &s = *_state;
        auto &b = *s.binding;
        const auto finish = [&]
        {
            if (!wait && !s.unpackReady.Ready())
                return false;
            s.unpackReady.Wait();
            s.workspace.Wait();
            s.destination.Wait();
            s.destinationReady = true;
            return true;
        };
        try
        {
            if (s.unpackStarted)
                return finish();
            if (wait)
                MPI_Waitall(int(b.receives.size()), b.receives.data(), MPI_STATUSES_IGNORE);
            else
            {
                int received = 0;
                MPI_Testall(int(b.receives.size()), b.receives.data(), &received, MPI_STATUSES_IGNORE);
                if (!received)
                    return false;
            }
            s.unpackReady = Completion::FromExternalCompletion(s.destination.context);
            if (b.transport == TransferTransport::DevicePacked)
            {
                if (b.reducer)
                    b.reducer->device(b.deviceReceive.LegacyPointer(), s.destination.View<std::byte>().data,
                                      static_cast<const Contribution *>(b.deviceGroups.LegacyPointer()), b.reductionLayout->groups.size(), s.context);
                else
                    Detail::LaunchDevicePacking(s.context, b.deviceReceive.LegacyPointer(), s.destination.View<uint8_t>().data,
                                                static_cast<const Detail::DevicePackRow *>(b.unpackRows.LegacyPointer()), b.unpackRowCount,
                                                static_cast<const Detail::DevicePackField *>(b.packFields.LegacyPointer()), b.fieldCount, index(b.plan->schema.Extent()), true);
                s.unpackReady = Completion::Record(s.context);
            }
            else
            {
                const bool packed = b.transport == TransferTransport::HostPacked;
                if (packed)
                    for (size_t peer = 0; peer < b.packedReceive.size(); ++peer)
                    {
                        if (b.plan->route.ReceiveRows()[peer].empty())
                            continue;
                        int position = 0;
                        auto type = b.reducer ? b.reductionLayout->receiveTypes[peer] : b.plan->receiveTypes[peer];
                        MPI_Count bytes = 0;
                        MPI_Type_size_x(type->value, &bytes);
                        if (!bytes)
                            continue;
                        MPI_Unpack(b.packedReceive[peer].data(), int(b.packedReceive[peer].size()), &position,
                                   b.reducer ? s.workspace.View<uint8_t>().data : b.hostDestination.LegacyPointer(), 1, type->value, b.comm);
                    }
                if (b.reducer)
                {
                    if (packed || b.destination.GetDevice() == Device::Host())
                        b.reducer->host(s.workspace.View<std::byte>().data, packed ? b.hostDestination.LegacyPointer() : s.destination.View<std::byte>().data,
                                        b.reductionLayout->groups, ExecutionContext::Host());
                    else
                        b.reducer->device(s.workspace.View<std::byte>().data, s.destination.View<std::byte>().data,
                                          static_cast<const Contribution *>(b.deviceGroups.LegacyPointer()), b.reductionLayout->groups.size(), s.context);
                    if (!packed && b.destination.GetDevice().space == MemorySpace::CUDA)
                        s.unpackReady = Completion::Record(s.context);
                }
                if (packed)
                    s.unpackReady = Detail::CopyBytes(b.hostDestination.LegacyPointer(), Device::Host(), s.destination.View<uint8_t>().data,
                                                      b.destination.GetDevice(), b.destination.Bytes(), b.destination.GetDevice() == Device::Host() ? ExecutionContext::Host() : s.context);
            }
            // MPI completion itself makes direct destinations ready. For device
            // unpack/copy, retain its exact event instead of fencing the later
            // stream tail. Test must leave unrelated controller work runnable.
            s.destination.Complete(s.unpackReady);
            if (b.reducer)
                s.workspace.Complete(s.unpackReady);
            s.unpackStarted = true;
            return finish();
        }
        catch (...)
        {
            MPI::Abort(b.comm, "MPI destination completion/reduction failed");
        }
    }
    void TransferOperation::Wait()
    {
        if (_nativeCompletion)
        {
            _nativeCompletion->WaitHost();
            return;
        }
        if (_managed)
        {
            _managed->Wait();
            return;
        }
        if (_worker)
        {
            _worker->Wait(false);
            return;
        }
        if (_provider)
        {
            _provider->Wait();
            return;
        }
        if (!_state || !_state->started)
            return;
        WaitDestinationReady();
        auto &s = *_state;
        auto &b = *s.binding;
        MPI_Waitall(int(b.sends.size()), b.sends.data(), MPI_STATUSES_IGNORE);
        try
        {
            if (b.transport != TransferTransport::DevicePacked)
                s.source.Complete(Completion::FromExternalCompletion(s.source.context));
            // DevicePacked already attached packedReady when posting; sends
            // cannot complete before that producer. Do not submit it twice.
            s.source.Wait();
        }
        catch (...)
        {
            MPI::Abort(b.comm, "MPI source completion failed");
        }
        s.started = false;
        s.checked.Complete();
        {
            std::lock_guard<std::mutex> lock(b.mutex);
            b.active = false;
        }
    }
    bool TransferOperation::Test()
    {
        if (_nativeCompletion)
            return _nativeCompletion->Ready();
        if (_managed)
            return _managed->Ready();
        if (_worker)
            return _worker->Test();
        if (_provider)
            return _provider->Test();
        if (!_state || !_state->started)
            return true;
        auto &b = *_state->binding;
        if (!CompleteDestination(false))
            return false;
        int send = 0;
        MPI_Testall(int(b.sends.size()), b.sends.data(), &send, MPI_STATUSES_IGNORE);
        if (send)
        {
            Wait();
            return true;
        }
        return false;
    }
#ifndef DNDS_USE_CUDA
    void Detail::LaunchDevicePacking(ExecutionContext, const void *, void *, const DevicePackRow *, index, const DevicePackField *, index, index, bool)
    {
        DNDS_check_throw_info(false, "device packing requires CUDA support");
    }
#endif
}
