#pragma once

#include "Geom/Access/MeshView.hpp"
#include "Geom/Unstructured/UnstructuredMeshFwd.hpp"
#include "DNDS/Runtime/Storage/Version.hpp"
#include <functional>
#include <memory>
#include <optional>

namespace DNDS::Geom
{
    namespace TreeOverset
    {
        class ActiveCellFaces;
    }
    class CellFaceIncidenceStorage;

    /** @brief Read scope for canonical cell/face incidence on one backend.
     * @details The scope shares its immutable value/shape allocations and pins
     * the source mesh generation. A copied view is borrowed: retain this scope
     * through CPU worker or device completion, including every using stream.
     * Acquisition performs no placement, upload or device fence. Mutation of
     * the facade while a scope is live follows the ordinary mesh-read contract.
     */
    class CellFaceIncidenceRead
    {
        struct Data;
        struct Scope;
        std::shared_ptr<const Data> _data;
        Runtime::VersionTracker::ReadLease _generation;
        std::unique_ptr<Scope> _scope;
        explicit CellFaceIncidenceRead(std::shared_ptr<const Data> data, Runtime::ExecutionContext context);
        friend class CellFaceIncidenceStorage;

    public:
        CellFaceIncidenceRead(const CellFaceIncidenceRead &) = delete;
        CellFaceIncidenceRead &operator=(const CellFaceIncidenceRead &) = delete;
        CellFaceIncidenceRead(CellFaceIncidenceRead &&) noexcept;
        CellFaceIncidenceRead &operator=(CellFaceIncidenceRead &&) = delete;
        ~CellFaceIncidenceRead();
        CellFaceIncidenceView View() const DNDS_LIFETIME_BOUND;
    };

    /** @brief Minimal immutable placement of existing canonical mesh arrays.
     * @details Shares CellFaces, FaceCells, ordered CellFaceCells (when
     * published), face ElemInfo and, for periodic meshes, CellFaces image bits.
     * Cached neighbors avoid a second face-parent lookup without changing
     * numbering or adding a communication pass. Uncached views use FaceCells.
     * Host capture shares native storage; explicit
     * placement preserves its owned/ghost layouts and numbering. No coordinates,
     * node cones, primary metadata or inverse adjacency are copied to a device.
     * Copies share the same publication; rebuilding topology/order requires a
     * new capture. Geometry-only edits do not invalidate this topological cache.
     */
    class CellFaceIncidenceStorage
    {
        std::shared_ptr<const CellFaceIncidenceRead::Data> _data;
        explicit CellFaceIncidenceStorage(std::shared_ptr<const CellFaceIncidenceRead::Data> data) : _data(std::move(data)) {}

    public:
        static CellFaceIncidenceStorage Capture(std::shared_ptr<UnstructuredMesh> source);
        /// Project the current active domain without mutating material connectivity.
        CellFaceIncidenceStorage ActiveProjection(const TreeOverset::ActiveCellFaces &activity, int interfaceZone) const;
        CellFaceIncidenceStorage Placed(Runtime::Device device, Runtime::ExecutionContext context) const;
        CellFaceIncidenceRead AcquireRead() const;
        CellFaceIncidenceRead AcquireRead(Runtime::ExecutionContext context) const;
        Runtime::Device GetDevice() const;
        /// Flat owned incidence values alias the cached neighbor allocation.
        /// No copy is made. Absent/non-packed layouts return no flat view.
        std::optional<Runtime::Array<index>> SharedOwnedNeighbors() const;
        /// Packed face-slot adjacency for operators requiring linear incidence order.
        /// An absent or strided native neighbor table is materialized once per placement.
        Runtime::Array<index> PackedOwnedNeighbors(index incidences) const;
        /// Allocation identities include shared row metadata. Deduplicate IDs
        /// when combining this view's attribution with another mesh owner.
        void VisitAllocations(const std::function<void(uint64_t, size_t, Runtime::Device)> &visitor) const;
    };
}
