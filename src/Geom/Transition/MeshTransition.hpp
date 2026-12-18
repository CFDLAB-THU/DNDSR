#pragma once

#include "Geom/Unstructured/UnstructuredMesh.hpp"
#include "Geom/IO/NativeMeshOutput.hpp"
#include <mutex>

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
        std::unordered_set<EntityKind> _recreated;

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
        /// Authoritative owned-row route, including identity correspondence for
        /// an untouched family. Collective setup; recreated families have no
        /// correspondence and are rejected. The new ghost suffix is separate.
        Runtime::RowTransferPlan ParentRows(EntityKind kind) const;
        /// Recreated topology has new identities; an absent transfer alone can
        /// also mean an unchanged family and must not imply reconstruction.
        bool Recreated(EntityKind kind) const { return _recreated.count(kind) != 0; }
        /// Prepared output-only native payload, or null for Invalidate. It
        /// retains its own buffers after transition/source destruction.
        const std::shared_ptr<const NativeMeshOutput> &PreparedOutput() const { return _output; }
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
