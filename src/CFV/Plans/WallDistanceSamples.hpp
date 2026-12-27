#pragma once

#include "Geom/Geometry/WallDistanceSampling.hpp"
#include "Geom/Geometry/WallSearch.hpp"

#include "DNDS/Core/OptionalRef.hpp"
#include "DNDS/Config/IndexWidths.hpp"
#include "Geom/Access/MeshAccess.hpp"
#include "CFV/Plans/QuadratureLayout.hpp"

namespace DNDS::Runtime
{
    class CommunicationContext;
}

namespace DNDS::CFV
{
    class FiniteVolumePlan;
    class DerivedDataTransfer;
    namespace Detail
    {
        class ParentColumns;
        class CartesianMetricPreparation;
        struct WallDistanceData;
    }

    /// Borrowed resident views, indexed by local cell/face and quadrature ordinal.
    /// Retain WallDistanceRead through every use. cellMean uses the arithmetic
    /// quadrature mean, or the chosen first-layer distance on selected cells.
    /// Fitted coverage can change across one box. There the mean uses the
    /// center sample, and the sentinel retains the uncovered state per site.
    struct WallDistanceView
    {
        DNDS_HD_INLINE static bool Covered(real value) { return value < veryLargeReal; }
        SampledScalarRows<const real> cells, faces;
        Runtime::ArrayView<const real, false, Runtime::FixedRows<1>> cellMean;
        void ValidateDevice(Runtime::Device device) const
        {
            Runtime::ValidateViewDevices(device, cells, faces, cellMean);
        }
    };

    /// Pins the mesh generation, nodal source and immutable sampled buffers.
    /// All dependency checks occur at acquisition, outside numerical loops.
    class WallDistanceRead
    {
        std::shared_ptr<const Detail::WallDistanceData> _data;
        std::optional<Geom::MeshReadAccess> _mesh;
        Runtime::Array<real>::ReadLease _cells, _faces, _mean;
        std::optional<Runtime::Array<LocalIndex>::ReadLease> _cellOffsets, _faceOffsets;
        explicit WallDistanceRead(std::shared_ptr<const Detail::WallDistanceData> data, Runtime::ExecutionContext context);
        friend class WallDistanceSamples;

    public:
        WallDistanceView HostView() const DNDS_LIFETIME_BOUND;
        /// Residency-tagged numerical views. Retain this access scope through
        /// asynchronous completion, or include its arrays in tracked operands.
        WallDistanceView View() const DNDS_LIFETIME_BOUND;
    };

    struct WallCellDistance
    {
        LocalIndex cell;
        real distance;
    };
    using WallCellRows = Runtime::ArrayView<const WallCellDistance, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;

    enum class FirstLayerWallDistance
    {
        CellCenter,
        HalfMaxNodal,
    };

    /// Frozen physical IBM source and rank-local side predicate. The predicate
    /// is called concurrently for points in owned material leaves. It must
    /// be read-only and use no MPI.
    struct ImmersedWallDistanceSource
    {
        struct Sphere
        {
            Geom::tPoint center = Geom::tPoint::Zero();
            real radius = 0;
        };
        Geom::WallSelection imported;
        std::vector<Sphere> spheres;
        Geom::WallSearchOptions search;
        int symmetrySide = -1;
        bool requirePhysicalSurface = false;
        real localRepresentationError = 0;
        std::function<bool(index, const Geom::tPoint &, real)> fluid;
    };

    /// Geometry-only sampling request. Zone IDs are resolved by the caller.
    /// An absent request retains no wall samples or first-layer mask.
    struct WallDistanceOptions
    {
        int integrationOrder = 1;
        real minimumDistance = 0;
        std::vector<int> wallZones;
        FirstLayerWallDistance firstLayerMethod = FirstLayerWallDistance::CellCenter;
        bool retainFirstLayer = false;
        bool replaceFirstLayerSamples = false;
        bool centerQuadratureSamples = false;
        /// Optional fitted distance sampled directly at each Cartesian site.
        std::shared_ptr<const Geom::WallDistanceSampling> externalSampling;
        /// Physical stationary IBM source; mutually exclusive with fitted sampling.
        std::shared_ptr<const ImmersedWallDistanceSource> immersedSampling;
    };

    namespace Detail
    {
        struct CartesianWallInput
        {
            const FiniteVolumePlan &plan;
            const WallDistanceOptions &options;
        };
    }

    /// Optional cache of a Geom-owned nodal wall-distance field. This does
    /// not search walls or create another wall-distance provider. Scalar nodal
    /// distances (norms of Geom's wall vectors) are interpolated by the mesh's
    /// P1/P2 shape functions, including mid-edge/face/interior nodes. Periodic
    /// vector rotations do not change their norms. Negative higher-order
    /// overshoot is clipped to the explicit nonnegative minimumDistance.
    ///
    /// Required nodal ghosts must already be published by Geom. Construction
    /// participates in the requested first-layer flag exchange and, when
    /// migrating, the owned-sample transfer. AcquireRead is rank-local. Copies share
    /// the immutable publication. Rebuild after wall, geometry, topology or
    /// distribution edits; acquisition rejects a stale publication.
    class WallDistanceSamples
    {
        std::shared_ptr<const Detail::WallDistanceData> _data;
        explicit WallDistanceSamples(std::shared_ptr<const Detail::WallDistanceData> data)
            : _data(std::move(data)) {}

        friend class Detail::CartesianMetricPreparation;
        /// All control ranks supply the same ordered slots. Each participating
        /// rank retains its input through the last search and halo round.
        static std::vector<std::optional<WallDistanceSamples>> ConstructCartesianBatch(
            const MPIInfo &control, const std::vector<std::optional<Detail::CartesianWallInput>> &inputs,
            std::shared_ptr<Runtime::CommunicationContext> context);

    public:
        /// Distance to selected represented Cartesian staircase patches.
        /// Deduplicate local corners, use bounded distributed nearest search,
        /// then P1 interpolation and the ordinary first-layer policy. No full
        /// wall replica or stored Cartesian metric/basis table is created.
        static WallDistanceSamples ConstructCartesian(const FiniteVolumePlan &geometry, const WallDistanceOptions &options);
        /// Mark cells incident to a selected wall zone and transfer the flags
        /// to their ghost copies. The predicate is evaluated during host setup.
        static Runtime::ArrayPair<uint8_t> BuildFirstLayerMask(
            Geom::UnstructuredMesh &mesh, std::shared_ptr<Runtime::CommunicationContext> communication,
            const std::function<bool(int)> &isWallZone);
        /// Center-based sampling broadcasts the floored center value over a cell
        /// and the average of adjacent floored centers over a face. A first-layer
        /// mean-distance override still serves mean consumers such as wall omega.
        /// When columns are supplied, owned values are staged. The caller
        /// keeps this plan unpublished until the shared exchange completes.
        static WallDistanceSamples Construct(ssp<Geom::UnstructuredMesh> mesh, int intOrder,
                                             real minimumDistance = 0,
                                             OptionalRef<const Runtime::ArrayPair<uint8_t>> firstLayer = {},
                                             FirstLayerWallDistance method = FirstLayerWallDistance::CellCenter,
                                             bool retainFirstLayer = false, bool replaceSamples = true,
                                             bool centerQuadratureSamples = false,
                                             const QuadratureLayout *cellLayout = nullptr, const QuadratureLayout *faceLayout = nullptr,
                                             OptionalRef<const WallDistanceSamples> source = {}, OptionalRef<DerivedDataTransfer> transfer = {},
                                             OptionalRef<Detail::ParentColumns> columns = {});
        const Runtime::Array<WallCellDistance> &FirstLayerCells() const;
        /// Minimum interpolated center sample over owned cells, before the floor.
        real LocalMinimumCellCenterDistance() const;
        /// Minimum applied distance of selected owned cells, or infinity if empty.
        real LocalMinimumFirstLayerDistance() const;
        WallDistanceRead AcquireRead(Runtime::ExecutionContext context = Runtime::ExecutionContext::Host()) const;
        Runtime::Device Device() const;
        /// Immutable sampled operands for queued readers. Retain the mesh wall
        /// generation and declare these arrays with Runtime::ReadAs; returning
        /// a const handle does not grant access or readiness.
        const Runtime::Array<real> &CellValues() const;
        const Runtime::Array<real> &FaceValues() const;
        const Runtime::Array<real> &CellMeans() const;
        /// Synchronous placement of immutable quadrature buffers only. The
        /// placed cache preserves mesh generation identity but retains no host
        /// source arrays; replacing the source handle releases its payloads.
        WallDistanceSamples Placed(Runtime::Device device, Runtime::ExecutionContext context,
                                   const QuadratureLayout *cellLayout = nullptr, const QuadratureLayout *faceLayout = nullptr) const;
        const Runtime::Array<LocalIndex> &CellOffsets() const;
        const Runtime::Array<LocalIndex> &FaceOffsets() const;
        int IntegrationOrder() const;
        /// Rank-local setup counters by selected surface and maximum-rank
        /// collective query time. Empty/zero for other sampling paths.
        const std::vector<Geom::WallSearchCounters> &SearchCounters() const;
        real MaximumSearchSeconds() const;
        /// Global upper bounds for P1 nearest-query arithmetic and physical
        /// source-to-represented geometry discrepancy, respectively. The
        /// analytical radial formula is not included in the first bound.
        real MaximumSearchError() const;
        real MaximumRepresentationError() const;
    };
}
