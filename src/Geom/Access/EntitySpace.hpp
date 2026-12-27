#pragma once

#include "Geom/Connectivity/MeshRelationTypes.hpp"
#include "DNDS/MPI/IndexMapping.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include <optional>

namespace DNDS::Geom
{
    namespace Cartesian
    {
        class CartesianCellNumbering;
        class CartesianSpaceBatch;
    }
    struct UnstructuredMesh;
    class LegacyFieldBridge;
    class MeshAdjacencyRead;
    template <class T>
    class EntityField;

    /// Immutable snapshot of one entity family's numbering and distribution.
    /// No topology, Array or transformer is exposed. Global IDs here are the
    /// current rank-offset numbering, not persistent entity IDs across reorder.
    /// The identity token is process-local. Native sibling families share the
    /// logical mesh domain; numbering changes publish new descriptors and epochs.
    /// Exported field maps cannot mutate the retained canonical numbering.
    /// WithCommunication retains the communicator and directs subsequent
    /// collectives to it. Raw descriptors require caller-managed MPI lifetime.
    class EntitySpace
    {
        friend struct UnstructuredMesh;
        friend struct BoundaryExtractionBatch;
        friend class NativeMeshExtraction;
        friend class LegacyFieldBridge;
        friend class MeshAdjacencyRead;
        template <class T>
        friend class EntityField;
        friend class UnstructuredMeshState;
        friend class NativeMeshTransition;
        friend class NativeMeshAssembler;
        friend struct SerialMeshIngress;
        friend struct OwnedSpaces;
        friend struct NativeMeshOutput;
        friend struct NativeMeshSerialOutput;
        friend class AdjacencyRegistry;
        friend class Cartesian::CartesianCellNumbering;
        friend class Cartesian::CartesianSpaceBatch;
        friend class RelationPeriodicBits;

        EntityKind _kind{};
        MPIInfo _mpi;
        index _owned = 0, _ghost = 0, _globalCount = 0;
        std::shared_ptr<const uint8_t> _identity;
        Runtime::VersionStamp _stamp;
        Runtime::VersionTracker _versions;
        std::shared_ptr<GlobalOffsetsMapping> _global;
        std::shared_ptr<OffsetAscendIndexMapping> _ghostMap;
        bool _publishedMaps = false;
        std::shared_ptr<Runtime::CommunicationContext> _communication;

        EntitySpace(EntityKind kind, MPIInfo mpi, index owned, index ghost,
                    std::shared_ptr<const uint8_t> identity, Runtime::VersionStamp stamp,
                    std::shared_ptr<GlobalOffsetsMapping> global,
                    std::shared_ptr<OffsetAscendIndexMapping> ghostMap,
                    Runtime::VersionTracker versions);
        static void CheckCommunicator(MPI_Comm actual, MPI_Comm expected);
        // Construct maps only after the public entry has collectively validated
        // kind/count/source. Sibling creation must not agree the inputs twice.
        static EntitySpace CreateOwnedMaps(EntityKind kind, MPIInfo mpi, index owned);
        /// Used when every group member detaches its ghost rows.
        EntitySpace WithoutGhosts() const;
        EntitySpace WithGhostMap(std::shared_ptr<OffsetAscendIndexMapping> ghost) const;
        // MeshAdjacencyRead owns read leases for both numbering epochs, so
        // these private map operations need no generation mutex per incidence.
        // Public descriptor queries still validate on every call.
        index LocalToGlobalPinned(index local) const;
        std::optional<index> GlobalToLocalPinned(index global) const;

    public:
        class NumberingRead;

        EntitySpace(const EntitySpace &) = default;
        EntitySpace(EntitySpace &&) noexcept = default;
        /// Replacing a descriptor handle never mutates the retained mesh epoch.
        /// VersionTracker assignment is an owner operation; descriptors only
        /// share its controller and therefore explicitly rebind it here.
        EntitySpace &operator=(EntitySpace other)
        {
            _kind = other._kind;
            _mpi = other._mpi;
            _owned = other._owned;
            _ghost = other._ghost;
            _globalCount = other._globalCount;
            _identity = std::move(other._identity);
            _stamp = std::move(other._stamp);
            _versions.RebindPrepared(other._versions);
            _global = std::move(other._global);
            _ghostMap = std::move(other._ghostMap);
            _publishedMaps = other._publishedMaps;
            _communication = std::move(other._communication);
            return *this;
        }
        /// Collective native construction, with no legacy mesh/Array storage.
        /// Each rank supplies its owned count; only O(nRanks) offsets and local
        /// ghost/request metadata are stored. The caller retains mpi.comm.
        static EntitySpace CreateOwned(EntityKind kind, MPIInfo mpi, index owned);
        /// Construct another entity family in this logical mesh domain. All
        /// ranks name the same kind; the new order has its own canonical maps.
        EntitySpace CreateSibling(EntityKind kind, index owned) const;
        /// Collective detached ghost-map replacement. globals names only the
        /// required remote rows, in current rank-offset numbering. Existing
        /// descriptors and plans continue referring to the previous order.
        EntitySpace WithGhosts(std::vector<index> globals) const;
        /// Execution policy is independent of entity numbering. Return a new
        /// descriptor sharing the exact maps/epochs and an agreed congruent
        /// context; retained descriptors are unchanged. Use only at a drained,
        /// coordinated setup boundary. Siblings/ghost replacements inherit it.
        EntitySpace WithCommunication(std::shared_ptr<Runtime::CommunicationContext> context) const;
        const std::shared_ptr<Runtime::CommunicationContext> &Communication() const { return _communication; }
        bool ChecksCollectivePreflight() const { return !_communication || _communication->ChecksCollectivePreflight(); }
        void Preflight(bool valid, const char *message) const
        {
            Runtime::CommunicationDetail::Preflight(valid, _mpi.comm, ChecksCollectivePreflight(), message);
        }
        template <class F>
        void LocalStage(F &&run, const char *message = "mesh preparation failed on a rank") const
        {
            Runtime::CommunicationDetail::LocalStage(_mpi.comm, ChecksCollectivePreflight(), std::forward<F>(run), message);
        }
        EntityKind Kind() const { return _kind; }
        /// Opaque process-local identity; never serialize this value.
        uint64_t MeshIdentity() const { return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(_identity.get())); }
        index NumOwned() const { return _owned; }
        index NumGhost() const { return _ghost; }
        index NumLocal() const { return _owned + _ghost; }
        index NumGlobal() const { return _globalCount; }
        Runtime::VersionStamp Stamp() const { return _stamp; }
        bool Valid() const { return _identity && _global && _ghostMap && _stamp.Valid(); }
        void Validate() const { DNDS_check_throw_info(Valid(), "stale or invalid entity-space descriptor"); }
        bool SameDomain(const EntitySpace &other) const { return _identity == other._identity && _kind == other._kind; }
        /// Map identity plus current stamps describe the current row ordering. Values
        /// are deliberately not compared as a substitute for semantic identity.
        bool SameOrder(const EntitySpace &other) const
        {
            return Valid() && other.Valid() && SameDomain(other) &&
                   _global == other._global && _ghostMap == other._ghostMap;
        }

        index LocalToGlobal(index local) const;
        /// Missing entries stay explicit; unavailable globals are not confused
        /// with boundary sentinels or converted to a dereferenceable local row.
        std::optional<index> GlobalToLocal(index global) const;
        MPI_int Owner(index global) const;
        index OwnerLocalRow(index global) const;

        /// Pin the validated numbering for a batch of lookups, including an
        /// OpenMP loop. Keep the returned lease alive until the workers join.
        NumberingRead ReadNumbering() const;

        /// Collective on the mesh communicator, including empty ranks. Builds
        /// an owned-to-ghost route every call. Retain/share the returned plan to
        /// reuse its immutable route; descriptor lookup never initiates MPI.
        Runtime::RowTransferPlan BuildRowTransferPlan() const;
        /// Use an explicit congruent context and its immutable safety policy.
        /// Mapping/epoch and peer order are retained, not rediscovered.
        Runtime::RowTransferPlan BuildRowTransferPlan(std::shared_ptr<Runtime::CommunicationContext> context) const;
        /// Local description for grouped setup. The caller must enforce one
        /// entity kind per slot and admit the result through KnownGroups.
        /// Peer IDs are ranks in the congruent entity-space communicator.
        Runtime::RowTransferPlan::KnownRows DescribeRowTransfer(const Runtime::CommunicationContext &context) const;
    };

    class EntitySpace::NumberingRead
    {
        friend class EntitySpace;
        EntitySpace _space;
        Runtime::VersionTracker::ReadLease _lease;

        explicit NumberingRead(const EntitySpace &space)
            : _space(space), _lease(_space._versions.Read())
        {
            _space.Validate();
        }

    public:
        NumberingRead(const NumberingRead &) = delete;
        NumberingRead &operator=(const NumberingRead &) = delete;
        /// Transfer the existing numbering pin without acquiring another lease.
        /// Lookups require a non-moved read.
        NumberingRead(NumberingRead &&) noexcept = default;

        index LocalToGlobal(index local) const { return _space.LocalToGlobalPinned(local); }
        std::optional<index> GlobalToLocal(index global) const { return _space.GlobalToLocalPinned(global); }
        std::pair<MPI_int, index> OwnerRow(index global) const
        {
            MPI_int rank = -1;
            index local = -1;
            DNDS_check_throw_info(_space._global->search(global, rank, local), "global entity index outside entity space");
            return {rank, local};
        }
    };

    inline EntitySpace::NumberingRead EntitySpace::ReadNumbering() const { return NumberingRead(*this); }

}
