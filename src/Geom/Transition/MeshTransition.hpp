#pragma once

#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "Geom/IO/NativeMeshOutput.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include <map>
#include <mutex>
#include <optional>

namespace DNDS::Geom
{
    enum class TransitionCachePolicy
    {
        Invalidate,
        RebuildOutput
    };
    enum class CurrentMeshCheckpointPolicy
    {
        RequireNoAuxiliaryValues,
        DropAuxiliary
    };
    /// One serialized publication point for a mesh and its registered fields.
    /// Access to external field handles must use the same caller serialization.
    /// Old shared mesh owners and retained read scopes remain valid after swap.
    class MeshTransitionHandle
    {
        friend class PreparedMeshTransition;
        struct Slot
        {
            mutable std::mutex mutex;
            std::shared_ptr<UnstructuredMesh> mesh;
            explicit Slot(std::shared_ptr<UnstructuredMesh> value) : mesh(std::move(value)) {}
        };
        std::shared_ptr<Slot> _slot;

    public:
        explicit MeshTransitionHandle(std::shared_ptr<UnstructuredMesh> mesh);
        MeshTransitionHandle(const MeshTransitionHandle &) = delete;
        MeshTransitionHandle &operator=(const MeshTransitionHandle &) = delete;
        MeshTransitionHandle(MeshTransitionHandle &&) noexcept = default;
        MeshTransitionHandle &operator=(MeshTransitionHandle &&) noexcept = default;
        std::shared_ptr<UnstructuredMesh> Get() const;
    };

    /// Prepared host transition, collectively constructed and published.
    /// Native primary, inverse, facial and optional face-neighbor relations are
    /// assembled on detached storage. Faces may be preserved or explicitly destroyed
    /// and reconstructed. Native owned fields use the exact mesh reorder plan.
    /// Wall vectors move as Node companions. Edges and their registered fields
    /// preserve exact row slots; destroyKinds{Edge} explicitly reconstructs them
    /// and prohibits attached Edge fields/maps. Derived caches are explicitly invalidated
    /// or native output-only buffers reconstructed. Persistent identity and
    /// durable ancestry follow native row transfers. Setup-only parent/extraction
    /// row caches are invalidated on the new facade; the source is unchanged.
    ///
    /// Publication targets a weak stable slot, not the handle's address. An
    /// expired destination rejects collectively before any publication. Caller
    /// orchestration and field writes remain serialized through Publish.
    class PreparedMeshTransition
    {
        std::weak_ptr<MeshTransitionHandle::Slot> _destination;
        std::shared_ptr<UnstructuredMesh> _source, _next;
        std::unique_ptr<MeshReadAccess> _sourceRead;
        Runtime::VersionStamp _sourceStamp;
        std::vector<EntitySpace> _sourceSpaces;
        PreparedCompanionBundle _fields;
        std::vector<CompanionEntry> _attachments;
        std::vector<CompanionAttachment> _attachmentStamps;
        std::vector<std::pair<EntityKind, PreparedCompanion *>> _bindings;
        std::vector<bool> _bindingPrepared;
        bool _published = false;
        std::shared_ptr<const NativeMeshOutput> _output;
        std::unordered_map<EntityKind, PermutationTransfer> _parentTransfers;
        std::map<EntityKind, std::vector<index>> _incoming;
        std::optional<Runtime::RowTransferPlan> _cellRows, _boundaryRows;
        std::unordered_set<EntityKind> _recreated;

        void CheckPublication(const std::shared_ptr<MeshTransitionHandle::Slot> &) const;
        void CommitPublication(MeshTransitionHandle::Slot &) noexcept;
        explicit PreparedMeshTransition(MeshTransitionHandle &handle) : _destination(handle._slot) {}

    public:
        PreparedMeshTransition(const PreparedMeshTransition &) = delete;
        PreparedMeshTransition &operator=(const PreparedMeshTransition &) = delete;
        PreparedMeshTransition(PreparedMeshTransition &&) noexcept = default;
        PreparedMeshTransition &operator=(PreparedMeshTransition &&) = delete;

        /// Local failures at named checkpoints are agreed before subsequent MPI.
        /// The optional hook is for bounded preparation checks/fault injection;
        /// it must not initiate communication or mutate source mesh/field handles.
        static PreparedMeshTransition Prepare(
            MeshTransitionHandle &handle, const ReorderInput &input,
            const std::vector<CompanionEntry> &fields = {},
            const std::function<void(const char *)> &checkpoint = {}, int ghostLayers = 1,
            TransitionCachePolicy caches = TransitionCachePolicy::Invalidate);

        struct Request
        {
            MeshTransitionHandle &handle;
            const ReorderInput &input;
            const std::vector<CompanionEntry> &fields;
            int ghostLayers;
            TransitionCachePolicy caches = TransitionCachePolicy::Invalidate;
        };
        class Batch;
        /// Ordered slots have the same meaning on every control rank. Supply
        /// a request exactly on the members of its established mesh group.
        /// All handles and field destinations must be distinct. Sources must
        /// remain serialized against unrelated writers through publication.
        /// Face and edge recreation shares the topology round. Native host
        /// scalar attachments may follow surviving families only. Standalone
        /// Prepare also supports custom callbacks and device fields.
        static Batch PrepareBatch(const MPIInfo &control, const std::vector<std::optional<Request>> &requests,
                                  const std::function<void(const char *)> &checkpoint = {});
        /// Reuse an existing matching namespace for the combined setup routes.
        static Batch PrepareBatch(const std::shared_ptr<Runtime::CommunicationContext> &control,
                                  const std::vector<std::optional<Request>> &requests,
                                  const std::function<void(const char *)> &checkpoint = {});

    private:
        static Batch PrepareBatchImpl(const MPIInfo &control,
                                      const std::shared_ptr<Runtime::CommunicationContext> &context,
                                      const std::vector<std::optional<Request>> &requests,
                                      const std::function<void(const char *)> &checkpoint);

    public:
        /// Reserve every local target and validate all attachments before
        /// publishing any part of the batch. Includes control-only ranks.
        static void PublishBatch(const MPIInfo &control, Batch &prepared);

        /// All validation and MPI agreement precede nonthrowing publication.
        /// A failed validation leaves the handle and every field unpublished.
        void Publish();
        /// Borrow the staged facade and exact parent correspondences while
        /// preparing independently owned solver data. These borrows are valid
        /// only before publication; the source publication stays unchanged.
        const std::shared_ptr<UnstructuredMesh> &SourceMesh() const;
        const std::shared_ptr<UnstructuredMesh> &DestinationMesh() const;
        /// Selected/reordered families only: an unchanged family can be absent.
        /// Internal topology and ghost assembly still handle every family.
        const std::unordered_map<EntityKind, PermutationTransfer> &ParentTransfers() const;
        /// Local sender and receiver lists in domain peer order. For a joint
        /// plan, translate both lists to the common communicator before
        /// KnownBatch. Obtain these while the transition is still pending.
        Runtime::RowTransferPlan::KnownRows DescribeParentRows(EntityKind kind) const;
        /// Authoritative owned-row route, including identity correspondence for
        /// an untouched family. Returns an admitted batch route locally, or
        /// prepares the requested family collectively. Recreated families have
        /// no correspondence and are rejected. Ghost suffixes remain separate.
        Runtime::RowTransferPlan ParentRows(EntityKind kind) const;
        /// Recreated topology has new identities; an absent transfer alone can
        /// also mean an unchanged family and must not imply reconstruction.
        bool Recreated(EntityKind kind) const { return _recreated.count(kind) != 0; }
        /// Prepared output-only native payload, or null for Invalidate. It
        /// retains its own buffers after transition/source destruction.
        const std::shared_ptr<const NativeMeshOutput> &PreparedOutput() const { return _output; }
    };

    /// An indivisible set of private targets. The submitting controller
    /// cannot remove individual slots between preparation and publication.
    class PreparedMeshTransition::Batch
    {
        friend class PreparedMeshTransition;
        std::vector<std::optional<PreparedMeshTransition>> _slots;
        Batch() = default;

    public:
        Batch(const Batch &) = delete;
        Batch(Batch &&) noexcept = default;
        /// Borrow a retained parent correspondence for downstream numerical
        /// preparation. A consumer cannot publish or remove a single slot.
        const PreparedMeshTransition &At(size_t slot) const { return _slots.at(slot).value(); }
        /// Admit Cell and Bnd together using the sender buckets from placement.
        /// Supply one domain context per local mesh and null for other slots.
        /// Membership and peer order must match the source mesh communicator.
        void PrepareParentRows(const MPIInfo &control,
                               const std::vector<std::shared_ptr<Runtime::CommunicationContext>> &domains);
        /// Admit additional routes in the unused slots of this batch.
        /// Keep the original slot indices and return the additional plans
        /// there. Every member route posts before the first count wait.
        std::vector<std::vector<Runtime::RowTransferPlan>> PrepareParentRows(
            const MPIInfo &control, const std::vector<std::shared_ptr<Runtime::CommunicationContext>> &domains,
            std::vector<Runtime::RowTransferPlan::KnownGroup> additional);
        /// Local-only access for the numerical setup phase. No fallback to
        /// per-mesh communication if admission has not occurred.
        const Runtime::RowTransferPlan &CellRows(size_t slot) const;
    };

    /// Collective primary-only checkpoint, including per-rank JSON. Preserves
    /// primary topology/geometry/original IDs/PBI; optional topology rebuilds.
    /// Wall values require explicit DropAuxiliary authorization. This does not
    /// checkpoint registered fields or preserve face/edge numbering.
    /// The legacy file schema is encoded one payload at a time from a retained
    /// read scope; no complete legacy mesh workspace is created. ghostLayers is
    /// retained for source compatibility; existing source closure is serialized.
    void WriteCurrentPrimaryMeshSnapshot(UnstructuredMesh &source, Serializer::SerializerBaseSSP serializer,
                                         const std::string &name, int ghostLayers = 1,
                                         CurrentMeshCheckpointPolicy policy = CurrentMeshCheckpointPolicy::RequireNoAuxiliaryValues);

    /// Compatibility spelling; same strict primary-only policy. Prefer the
    /// explicit primary name. All ranks agree on authority and serializer mode.
    void WriteCurrentMeshSnapshot(UnstructuredMesh &source, Serializer::SerializerBaseSSP serializer,
                                  const std::string &name, int ghostLayers = 1,
                                  CurrentMeshCheckpointPolicy policy = CurrentMeshCheckpointPolicy::RequireNoAuxiliaryValues);
}
