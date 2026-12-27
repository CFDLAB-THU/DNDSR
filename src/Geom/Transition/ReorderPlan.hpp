#pragma once
/// @file ReorderPlan.hpp
/// @brief Distributed entity reordering framework: ReorderRegistry, ReorderPlan, ReorderInput.
///
/// Two-layer architecture:
/// - ReorderRegistry: dynamic set of callbacks (adj remap/relocate + companion relocate)
/// - ReorderPlan: standalone computed transfers + lookups, applies via callbacks
///
/// UnstructuredMesh provides buildReorderRegistry() and ReorderEntities() convenience methods.

#include "DNDS/Legacy/PermutationTransfer.hpp"
#include "Geom/Connectivity/MeshRelationTypes.hpp"
#include "Geom/Transition/MeshReorderTypes.hpp"

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace DNDS::Geom
{
    class EntitySpace;
    // =================================================================
    // Adjacency action classification
    // =================================================================

    /// Action to take on an adjacency during reorder.
    enum class AdjAction
    {
        SKIP,           ///< Neither source nor target reordered.
        RELOCATE,       ///< Source reordered, target not: move rows.
        REMAP,          ///< Target reordered, source not: update entries.
        RELOCATE_REMAP, ///< Both reordered: update entries then move rows.
        SELF,           ///< Intra-level (A==A): update entries then move rows.
    };

    /// Classify an adjacency given the set of reordered entity kinds.
    inline AdjAction classifyAdj(AdjacencyDescriptor adj, const std::unordered_set<EntityKind> &reorderedKinds)
    {
        if (adj.isIntraLevel())
            return reorderedKinds.count(adj.from) ? AdjAction::SELF : AdjAction::SKIP;

        bool fromReordered = reorderedKinds.count(adj.from) > 0;
        bool toReordered = reorderedKinds.count(adj.to) > 0;

        if (!fromReordered && !toReordered)
            return AdjAction::SKIP;
        if (fromReordered && !toReordered)
            return AdjAction::RELOCATE;
        if (!fromReordered && toReordered)
            return AdjAction::REMAP;
        return AdjAction::RELOCATE_REMAP;
    }

    // =================================================================
    // ReorderRegistry: dynamic set of arrays participating in reorder
    // =================================================================

    /// Callback invoked during REMAP phase for an adjacency array.
    using AdjRemapFn = std::function<void(const PermutationTransfer::LookupResult &lookup)>;

    /// Callback invoked during RELOCATE phase for an adjacency or companion array.
    using AdjRelocateFn = std::function<void(const PermutationTransfer &transfer, const MPIInfo &mpi)>;

    /// Prepared field values remain private until every preparation succeeds.
    /// Publication only replaces retained handles and must not allocate/throw.
    struct PreparedCompanion
    {
        virtual ~PreparedCompanion() = default;
        virtual void BindEntitySpace(const EntitySpace &) {}
        virtual void Publish() noexcept = 0;
    };
    enum class CompanionDisposition
    {
        TransferIfReordered,
        RetainUnchanged,
        ProhibitReorder
    };
    struct CompanionAttachment
    {
        std::string schema;
        std::string association;
        bool hasDistribution = false;
        uint64_t domain = 0, epoch = 0;
        /// Process-local destination handle identity, never serialized or
        /// compared between ranks. Distinct handles may share old storage.
        const void *destination = nullptr;
        /// Delayed publication guards, local to this process. Allocation IDs,
        /// value/shape versions and local row extents must not enter the
        /// cross-rank schema signature.
        uint64_t allocation = 0, valuesVersion = 0, shapeVersion = 0;
        size_t rows = 0, owned = 0, ghosts = 0;
    };

    /// One registered adjacency entry.
    struct AdjEntry
    {
        AdjacencyDescriptor kind;
        AdjRemapFn remapFn;       ///< Remap entries (null if not needed).
        AdjRelocateFn relocateFn; ///< Relocate rows (null if not needed).
        std::string name;
    };

    /// One registered companion entry.
    struct CompanionEntry
    {
        EntityKind kind;  ///< Entity kind this array is parallel to.
        AdjRelocateFn fn; ///< Callback to relocate the array.
        std::string name;
        /// Legacy fn callbacks retain their consuming failure semantics.
        /// Native field adapters additionally provide a staged preparation.
        /// This preflight must be rank-local and must not initiate MPI.
        std::function<void(const PermutationTransfer &)> preflight;
        /// A collective adapter coordinates local preparation before each
        /// internal transfer. The bundle agrees only on returned readiness;
        /// exceptions propagate directly to a fail-fast application boundary.
        /// It cannot recover divergent MPI inside an arbitrary callback.
        std::function<std::unique_ptr<PreparedCompanion>(const PermutationTransfer &, const MPIInfo &)> prepare;
        std::function<CompanionAttachment()> attachment;
        CompanionDisposition disposition = CompanionDisposition::TransferIfReordered;
        bool requiresEntityBinding = false;
        std::function<void(const EntitySpace &)> validateSourceSpace;
        std::function<std::unique_ptr<PreparedCompanion>()> prepareUnchanged;
    };

    struct PreparedCompanionBundle
    {
        std::vector<std::unique_ptr<PreparedCompanion>> fields;
        void Publish() noexcept
        {
            for (auto &field : fields)
                field->Publish();
            fields.clear();
        }
    };

    /// Dynamic set of arrays that participate in a reorder operation.
    /// Built by UnstructuredMesh::buildReorderRegistry() for mesh members,
    /// extended by external code (solver, evaluator) before plan application.
    struct ReorderRegistry
    {
        /// All adjacency entries (mesh members + external).
        std::vector<AdjEntry> adjs;

        /// All companion entries (mesh members + external).
        std::vector<CompanionEntry> companions;

        /// Global offsets mappings per entity kind (for PermutationTransfer).
        std::unordered_map<EntityKind, ssp<GlobalOffsetsMapping>> globalMappings;

        /// Pre-collected pull sets per entity kind: off-rank globals that adj
        /// entries reference as targets. Populated by buildReorderRegistry or
        /// by the caller before ReorderPlan::build.
        std::unordered_map<EntityKind, std::vector<index>> pullSets;

        /// Register an adjacency with type-erased callbacks.
        void registerAdj(AdjacencyDescriptor kind, AdjRemapFn remap, AdjRelocateFn relocate,
                         std::string name = {})
        {
            adjs.push_back(AdjEntry{kind, std::move(remap), std::move(relocate), std::move(name)});
        }

        /// Register a companion with a type-erased relocate callback.
        void registerCompanion(EntityKind kind, AdjRelocateFn fn, std::string name = {})
        {
            companions.push_back(CompanionEntry{kind, std::move(fn), std::move(name)});
        }

        /// Register a GlobalOffsetsMapping for an entity kind.
        void registerGlobalMapping(EntityKind kind, ssp<GlobalOffsetsMapping> gm)
        {
            globalMappings[kind] = std::move(gm);
        }

        /// Get a registered global mapping (nullptr if not registered).
        ssp<GlobalOffsetsMapping> getGlobalMapping(EntityKind kind) const
        {
            auto it = globalMappings.find(kind);
            return (it != globalMappings.end()) ? it->second : nullptr;
        }
    };

    // =================================================================
    // ReorderPlan: computed transfers + lookups, applies via callbacks
    // =================================================================

    /// Standalone plan object containing all computed PermutationTransfers
    /// and LookupResults for a set of entity kinds.
    ///
    /// After construction (via `build`), this object has no dependency on
    /// UnstructuredMesh. It can apply to any ReorderRegistry.
    struct ReorderPlan
    {
    private:
        friend class PreparedMeshTransition;
        /// Local schema, distribution and source-space validation. Publication
        /// is gated by exact agreement on the returned ordered description.
        std::string CompanionDescription(const std::vector<CompanionEntry> &, bool detached) const;

    public:
        /// Per reordered entity kind: the computed transfer.
        std::unordered_map<EntityKind, PermutationTransfer> transfers;

        /// Per reordered entity kind: the old->new global lookup.
        std::unordered_map<EntityKind, PermutationTransfer::LookupResult> lookups;

        /// Set of entity kinds being reordered.
        std::unordered_set<EntityKind> reorderedKinds;

        /// Whether all transfers are local-only (collective agreement).
        bool isLocalOnly{false};

        // -------------------------------------------------------------
        // Factory
        // -------------------------------------------------------------

        /// Build a ReorderPlan from input + registry + MPI.
        ///
        /// Steps:
        /// 1. Compute follow maps (ghost-pull leader targetRanks, min-rank rule).
        /// 2. Build PermutationTransfer per entity kind.
        /// 3. Collect pull sets per entity kind from registry adj entries.
        /// 4. Build lookups (ghost-pullable old->new global).
        ///
        /// @warning Collective.
        static ReorderPlan build(
            const ReorderInput &input,
            const ReorderRegistry &registry,
            const MPIInfo &mpi);

        // -------------------------------------------------------------
        // Application
        // -------------------------------------------------------------

        /// Apply the plan to all entries in a registry.
        ///
        /// Phase 1: REMAP all adj entries (target kind's lookup).
        /// Phase 2: RELOCATE all adj rows (source kind's transfer).
        /// Phase 3: RELOCATE all companions of reordered kinds.
        ///
        /// @warning Collective when !isLocalOnly or staged fields/policies are
        /// registered. Staged registration mode/order must match on all ranks;
        /// use prepareCompanions directly for an explicit collective preflight.
        void apply(ReorderRegistry &registry, const MPIInfo &mpi) const;

        /// Collective field-only staging. Legacy callbacks are not executed.
        /// Failure preserves every staged source, including fields prepared
        /// before a later field failed. This does not stage mesh topology.
        PreparedCompanionBundle prepareCompanions(const ReorderRegistry &registry, const MPIInfo &mpi) const;

        // -------------------------------------------------------------
        // Standalone operations for external arrays
        // -------------------------------------------------------------

        /// Remap entries of an adjacency array whose target kind is `targetKind`.
        template <class TPair>
        void remapEntries(TPair &pair, EntityKind targetKind) const
        {
            auto it = lookups.find(targetKind);
            DNDS_assert_info(it != lookups.end(),
                             "remapEntries: no lookup for target kind");
            const auto &lookup = it->second;
            for (index i = 0; i < pair.father->Size(); i++)
                for (rowsize j = 0; j < pair.RowSize(i); j++)
                {
                    index &v = pair(i, j);
                    if (v == UnInitIndex)
                        continue;
                    v = lookup.resolve(v);
                }
        }

        /// Relocate rows of an array pair whose source kind is `sourceKind`.
        template <class TPair>
        void relocateRows(TPair &pair, EntityKind sourceKind, const MPIInfo &mpi) const
        {
            auto it = transfers.find(sourceKind);
            DNDS_assert_info(it != transfers.end(),
                             "relocateRows: no transfer for source kind");
            it->second.transferRows(pair, mpi);
        }
    };

} // namespace DNDS::Geom
