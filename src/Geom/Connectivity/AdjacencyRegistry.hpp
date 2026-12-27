#pragma once

#include "DNDS/Core/OptionalRef.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include "Geom/Access/RelationAccess.hpp"
#include "Geom/Connectivity/MeshTopologyTypes.hpp"

namespace DNDS::Geom
{
    namespace Setup
    {
        struct GhostRows;
    }

    /// Node-parallel periodic metadata, bound to one ordered cone. Bits are
    /// values in the parent's frame, never target indices. Native values and
    /// layouts remain protected by the same retained lease boundary.
    class RelationPeriodicBits
    {
        EntitySpace _source, _target;
        AdjacencyDescriptor _kind;
        Runtime::Array<NodePeriodicBits> _owned;
        std::optional<Runtime::Array<NodePeriodicBits>> _ghost;
        std::optional<Runtime::Array<NodePeriodicBits>::ReadLease> _ownedRead;
        std::optional<Runtime::Array<NodePeriodicBits>::ReadLease> _ghostRead;
        Runtime::PairReadView<NodePeriodicBits> _view;
        std::shared_ptr<MeshReadAccess> _meshRead;

    public:
        RelationPeriodicBits(const MeshAdjacencyRead &relation, Runtime::Array<NodePeriodicBits> owned,
                             std::optional<Runtime::Array<NodePeriodicBits>> ghost = {});
        explicit RelationPeriodicBits(const MeshAdjacencyRead &relation);
        void Validate(const MeshAdjacencyRead &relation) const;
        NodePeriodicBits operator()(index row, size_t slot) const { return _view(size_t(row), slot); }
    };

    struct NativeInterpolation
    {
        EntitySpace entities;
        MeshAdjacency parent2entity, entity2node, entity2parent;
        /// Both parent arrays retain the input parent's owned/appended order.
        /// Empty optionals mean nonperiodic, rather than a zero-width PBI row.
        std::optional<Runtime::Array<NodePeriodicBits>> parent2entityPbi, parent2entityGhostPbi, entity2nodePbi;
        Runtime::Array<ElemInfo> entityElemInfo;
    };

    struct AdjacencyGhostPublication
    {
        std::unordered_map<EntityKind, EntitySpace> spaces;
        std::unordered_map<AdjacencyDescriptor, MeshAdjacency, AdjacencyDescriptorHash> relations;
        /// Copies share each entity family's single owned-to-ghost mapping.
        std::unordered_map<EntityKind, EntityGhostMapping> routes;
    };

    using NativeGhostPublication = AdjacencyGhostPublication; // compatibility name

    /// CPU setup DSL. Registration retains source/target identities and read
    /// scopes; no compute-kernel dispatch or silent legacy-storage fallback.
    /// Collective operations must be called in the same order on every rank.
    /// Serialize registry operations; immutable global payloads and one-time
    /// local-to-global conversions are cached for repeated traversal hops.
    class AdjacencyRegistry
    {
        MPIInfo _mpi;
        std::shared_ptr<Runtime::CommunicationContext> _communication;
        mutable bool _policyAgreed = false;
        std::unordered_map<AdjacencyDescriptor, std::shared_ptr<MeshAdjacencyRead>, AdjacencyDescriptorHash> _relations;
        std::unordered_map<EntityKind, EntitySpace> _spaces;
        struct Inversion;
        struct Traversal;
        struct Publication;
        struct FetchedRows
        {
            std::vector<index> globals;
            std::optional<Runtime::Array<index>> values;
            uint64_t version = 0;
        };
        // Only the last remote frontier per descriptor is retained. A final
        // canonical ghost set may reuse it after exact ID/version agreement;
        // a union or another branch is never assumed to be the same frontier.
        mutable std::unordered_map<AdjacencyDescriptor, FetchedRows, AdjacencyDescriptorHash> _fetchedRows;
        void ValidateCollectively(const std::function<void()> &validate) const;
        static Runtime::Array<index> GlobalValues(const MeshAdjacencyRead &relation);
        struct Interpolation;

    public:
        explicit AdjacencyRegistry(MPIInfo mpi, std::shared_ptr<Runtime::CommunicationContext> communication = {})
            : _mpi(mpi), _communication(std::move(communication)) {}
        /// Native setup mathematics; composition requires the intermediate
        /// support rows to be present. Legacy DSL entry points forward here.
        static MeshAdjacency Inverse(const MeshAdjacencyRead &cone, const MPIInfo &mpi);
        /// Entries are indexed by a common logical slot. Null denotes a
        /// nonmember, never an empty participating owner. The caller retains
        /// the immutable input reads and all group communicators.
        struct InverseInput
        {
            const MeshAdjacencyRead &cone;
            MPIInfo mpi;
        };
        static std::vector<std::optional<MeshAdjacency>> InverseBatch(
            const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
            const std::vector<std::optional<InverseInput>> &inputs);
        static MeshAdjacency Compose(const MeshAdjacencyRead &AB, const MeshAdjacencyRead &BC, bool removeSelf = false);
        static MeshAdjacency ComposeAll(const MeshAdjacencyRead &AB, const MeshAdjacencyRead &BC, bool removeSelf = false);
        static MeshAdjacency ComposeFiltered(const MeshAdjacencyRead &AB, const MeshAdjacencyRead &BC,
                                             const AdjacencyDescriptor &resultKind,
                                             const std::function<bool(index, index, int)> &predicate,
                                             const std::function<bool(index, index, const std::vector<index> &)> &matchExtra = {});
        void Register(MeshAdjacencyRead relation);
        /// Rank-local lookup by full semantic definition; null means absent.
        /// The returned immutable read owns its leases and remains valid after
        /// registry destruction. Serialize lookup with registry modifications.
        std::shared_ptr<const MeshAdjacencyRead> Find(const AdjacencyDescriptor &kind) const;
        size_t RegisteredCount() const { return _relations.size(); }
        /// The caller selects required relation groups at acquisition.
        void RegisterMesh(UnstructuredMesh &mesh, MeshReadRequirements requirements);
        /// Traversal discovers arbitrary remote rows through native direct
        /// transient routes. Existing target ghosts are not required.
        GhostResult Evaluate(const CompiledGhostTree &tree) const;
        struct TraversalInput
        {
            const AdjacencyRegistry &registry;
            const CompiledGhostTree &tree;
        };
        /// Different meshes may have different depths. Each level is a
        /// single request and reply round across all ready frontiers.
        static std::vector<GhostResult> EvaluateBatch(
            const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
            const std::vector<std::optional<TraversalInput>> &inputs);
        /// Collective detached publication: resolve all requested entity maps
        /// before compiling one shared native payload route per source family.
        AdjacencyGhostPublication BuildGhosted(const GhostResult &discovery) const;
        /// Publish only these adjacency payloads, while retaining all discovered
        /// entity maps. Traversal-only supports stay registered and validated.
        /// All ranks must select the same descriptors; duplicates/unknown keys
        /// are rejected collectively. An empty selection publishes maps only.
        AdjacencyGhostPublication BuildGhosted(const GhostResult &discovery,
                                               const std::vector<AdjacencyDescriptor> &payloads) const;
        struct PublicationInput
        {
            const AdjacencyRegistry &registry;
            const GhostResult &discovery;
            OptionalRef<const std::vector<AdjacencyDescriptor>> selection = {};
            /// Optional detached push lists for the next payload phase,
            /// indexed by EntityKind. The caller owns this setup scratch.
            OptionalRef<std::vector<Setup::GhostRows>> pushLists = {};
        };
        /// Materialize spaces and relation values jointly. The standalone
        /// wrapper additionally exports reusable per-mesh Runtime routes.
        /// The assembler uses the resolved space maps to batch its companions.
        static std::vector<AdjacencyGhostPublication> PublishBatch(
            const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
            const std::vector<std::optional<PublicationInput>> &inputs);
        struct InterpolationInput
        {
            const MeshAdjacencyRead &cone;
            EntityKind kind;
            const SubEntityQueryPbi &query;
            const OwnershipResolverMulti &resolver;
            const RelationPeriodicBits *periodic = nullptr;
        };
        /// Parent ghost rows are complete before enumeration. Queries and
        /// ownership policies are rank-local and live through the call.
        /// Slots can mix faces, edges, periodic and nonperiodic parents.
        static std::vector<std::optional<NativeInterpolation>> InterpolateBatch(
            const MPIInfo &control, const std::shared_ptr<Runtime::CommunicationContext> &context,
            const std::vector<std::optional<InterpolationInput>> &inputs);
        static NativeInterpolation Interpolate(const MeshAdjacencyRead &parent2node, EntityKind entityKind,
                                               const SubEntityQueryPbi &query, const OwnershipResolverMulti &resolver,
                                               const RelationPeriodicBits *periodic = nullptr);
    };

    using NativeConnectivity = AdjacencyRegistry; // compatibility name
}
