#pragma once

#include "Geom/Spatial/SurfacePointMap.hpp"
#include "Geom/Connectivity/AdjacencyRegistry.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"

namespace DNDS::Geom
{
    /// Explicit stencil preparation uses the ordinary DSL and ghost mapping;
    /// it does not mutate or assume the mesh's default compute halo.
    class BoundaryStencilPlan
    {
        std::shared_ptr<const AdjacencyGhostPublication> _publication;

    public:
        static BoundaryStencilPlan Prepare(UnstructuredMesh &mesh, const GhostSpec &spec,
                                           MeshReadRequirements requirements);
        MeshAdjacencyRead Read(const AdjacencyDescriptor &descriptor) const;
    };
    struct BoundaryElementRecord
    {
        index boundary, face, cell, cellFaceSlot, originalId;
        Elem::ElemType type;
    };
    namespace Detail
    {
        struct BoundaryPatchData;
        struct InterfacePointMapData;
    }
    /// Selected owned boundary elements, their adjacent-volume records, and a
    /// geometry placement. Preparation reads the volume mesh directly; only
    /// selected surface coordinates enter the index. No full-volume copy.
    class BoundaryPatch
    {
        std::shared_ptr<const Detail::BoundaryPatchData> _data;
        explicit BoundaryPatch(std::shared_ptr<const Detail::BoundaryPatchData> data) : _data(std::move(data)) {}
        friend class InterfacePointMap;
        friend class DistributedInterfacePointMap;

    public:
        static BoundaryPatch Create(ssp<UnstructuredMesh> mesh, const std::vector<index> &boundaries, RigidPose pose = {},
                                    BoundingBoxBackend backend = BoundingBoxBackend::CGAL);
        BoundaryPatch WithPose(RigidPose pose) const;
        BoundaryPatch WithBackend(BoundingBoxBackend backend) const;
        BoundingBoxBackend Backend() const;
        void Validate() const;
        index Size() const;
        BoundaryElementRecord Element(index iElement) const;
        const EntitySpace &Cells() const;
        index OriginalCellId(index localCell) const;
        RigidPose Pose() const;
        /// Detached immutable reference-geometry snapshot. Generic geometric
        /// clients need no mesh/cell API. Validate this boundary adapter before
        /// coupling its rows to a live mesh; the snapshot itself stays alive.
        SurfacePatch SurfaceGeometry() const;
    };
    using InterfaceSearchSettings = SurfaceSearchSettings;
    struct InterfacePointMatch
    {
        index queryId, donorElement, donorBoundary, donorCell, donorOriginalId;
        tPoint reference, projectedPoint, donorPoint;
        real distance;
        /// Original receiver query before optional surface projection.
        tPoint queryPoint = tPoint::Zero();
    };
    /// Immutable single-rank point correspondence. Query order is preserved;
    /// ties use persistent boundary ID, independent of patch ordering. A new
    /// pose requires a new map. Match performs no numerical interpolation.
    class InterfacePointMap
    {
        std::shared_ptr<const Detail::InterfacePointMapData> _data;
        explicit InterfacePointMap(std::shared_ptr<const Detail::InterfacePointMapData> data) : _data(std::move(data)) {}

    public:
        static InterfacePointMap Match(BoundaryPatch donor, const Runtime::Array<real> &points,
                                       const Runtime::Array<index> &queryIds, InterfaceSearchSettings settings = {});
        void Validate() const;
        index Size() const;
        InterfacePointMatch Get(index iQuery) const;
        const BoundaryPatch &Donor() const;
    };

    enum class InterfaceRoutingMode
    {
        CoarseBoxes,
        AllGatherBoundary
    };
    struct DistributedInterfaceMatch
    {
        InterfacePointMatch geometry;
        int geometryRank = 0, donorRank = 0;
        index donorOwnedCell = 0;
        index donorCellOriginalId = -1;
    };
    namespace Detail
    {
        struct DistributedInterfaceMapData;
    }

    /// Collective distributed boundary point matching. Coarse boxes only route
    /// candidates; exact proposals return to the query origin for arbitration.
    /// AllGatherBoundary replicates selected surface geometry as an independent
    /// routing baseline. Mesh coordinates always remain in their reference frame.
    /// Query IDs are unique per origin rank. Every rank calls with the same mode
    /// and settings, including empty query/patch ranks. Retain MPI until disposal.
    /// The simple overload inherits mesh preparation policy; the coupling
    /// overload follows the explicit context. Required geometry/metadata routing
    /// is retained; unchecked local validation failure aborts the communicator.
    class DistributedInterfacePointMap
    {
        std::shared_ptr<const Detail::DistributedInterfaceMapData> _data;
        explicit DistributedInterfacePointMap(std::shared_ptr<const Detail::DistributedInterfaceMapData> data)
            : _data(std::move(data)) {}

    public:
        static DistributedInterfacePointMap Match(BoundaryPatch donor, const Runtime::Array<real> &points,
                                                  const Runtime::Array<index> &queryIds, InterfaceRoutingMode mode = InterfaceRoutingMode::CoarseBoxes,
                                                  InterfaceSearchSettings settings = {});
        /// Coupling-communicator variant: only donor-domain members provide a
        /// patch; other participants supply nullopt, never a dummy volume mesh.
        /// Mesh-communicator owner ranks are translated into coupling ranks.
        /// All donor-domain members must belong to this context; empty patch
        /// and query ranks still participate in every collective phase.
        static DistributedInterfacePointMap Match(std::shared_ptr<Runtime::CommunicationContext> coupling,
                                                  std::optional<BoundaryPatch> donor, const Runtime::Array<real> &points,
                                                  const Runtime::Array<index> &queryIds, InterfaceRoutingMode mode = InterfaceRoutingMode::CoarseBoxes,
                                                  InterfaceSearchSettings settings = {});
        struct Input
        {
            std::optional<BoundaryPatch> donor;
            Runtime::Array<real> points;
            Runtime::Array<index> queryIds;
            InterfaceRoutingMode mode = InterfaceRoutingMode::CoarseBoxes;
            InterfaceSearchSettings settings = {};
        };
        /// All coupling ranks supply the same ordered slots. Query IDs are
        /// local to a slot and origin. Nonmembers supply no donor and empty
        /// query arrays. Retain input order in the maps and within each map.
        static std::vector<DistributedInterfacePointMap> MatchBatch(
            const std::shared_ptr<Runtime::CommunicationContext> &coupling, std::vector<Input> inputs);
        void Validate() const;
        index Size() const;
        DistributedInterfaceMatch Get(index iQuery) const;
        /// Explicitly reject a retained map when the active immutable pose or
        /// patch selection has been replaced. Version validity alone describes
        /// the old patch, which can still be internally valid.
        void ValidateFor(const BoundaryPatch &active) const;
        const BoundaryPatch &Donor() const;
        bool HasLocalDonor() const;
        std::shared_ptr<Runtime::CommunicationContext> Context() const;
        std::shared_ptr<const void> Publication() const { return _data; }
    };
}
