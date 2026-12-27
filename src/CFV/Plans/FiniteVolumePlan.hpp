#pragma once
#include "DNDS/Runtime/Array/RowSelection.hpp"
#include "CFV/Plans/ReconstructionSweepLaunch.hpp"
#include "CFV/Math/BoundaryFaceFlags.hpp"
#include "CFV/Plans/WallDistanceSamples.hpp"
#include "CFV/Plans/ImmersedConstraints.hpp"
#include "CFV/Plans/CellQuadrature.hpp"
#include "CFV/Plans/CellQuadratureRead.hpp"
#include "CFV/Plans/CartesianFiniteVolumeView.hpp"
#include "CFV/Plans/CartesianPointBasisView.hpp"
#include "CFV/Plans/FiniteVolumeCellView.hpp"

#include "DNDS/Algebra/DofField.hpp"
#include "DNDS/Config/ConfigParam.hpp"
#include "DNDS/Core/OptionalRef.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"
#include "DNDS/Runtime/Execution/EagerEngine.hpp"
#include "Geom/Access/EntitySpace.hpp"
#include "Geom/Access/EntityWorkPartition.hpp"
#include "Geom/Access/MeshView.hpp"
#include "Geom/Geometry/Geometric.hpp"
#include "Geom/Unstructured/UnstructuredMeshFwd.hpp"
#include "DNDS/Math/HardEigen.hpp"
#include "DNDS/Diagnostics/SetupProgress.hpp"
#include "CFV/Math/ReconstructionFunctional.hpp"
#include "CFV/Math/TaylorBasis.hpp"
#include "CFV/Math/FaceGeometry.hpp"
#include "CFV/Plans/ReconstructionCapabilities.hpp"
#include "CFV/Plans/ReconstructionStorage.hpp"
#include <functional>
#include <map>
#include <optional>
#include <variant>

namespace DNDS::Geom
{
    namespace TreeOverset
    {
        class ActiveCellFaces;
    }
    class MeshReadAccess;
    class CellFaceIncidenceRead;
    class UnstructuredMeshSnapshot;
    class MeshFacade;
    namespace Cartesian
    {
        class CartesianCellNumbering;
        template <int dim>
        class CartesianCellSpace;
        template <int dim>
        class CartesianSolidMask;
        struct SolidCellRecord;
    }
}
namespace DNDS::Algebra
{
    template <class T, class Epoch>
    class DofHalo;
}

namespace DNDS::CFV
{
    enum class ReconstructionRegion
    {
        All,
        Core,
        HaloDependent
    };
    /// CPU preparation settings. Degree is polynomial degree (degree 1 is O2).
    /// Initial functional is the isotropic legacy VFV family; unsupported
    /// anisotropic/GG penalties are not silently translated to this method.
    struct ReconstructionSettings
    {
        int maxOrder = 2, intOrder = 5;
        real jacobiRelax = 1., WBAP_nStd = 10.;
        bool SORInstead = false, HQMWeights = false;
        bool coreFirst = false;
        /// Positive values fix SOR block membership in original owned-row
        /// chunks, independent of thread/block concurrency. Zero keeps legacy
        /// unstructured workers and selects one rank-local Cartesian block.
        index sorBlockCells = 0;
        bool cacheDiffBase = false;
        int cacheDiffBaseOrder = 1;
        ReconstructionFunctionalSettings functional;
        ReconstructionStorageSettings storage;
        ReconstructionSweepLaunch cudaSweep;
        real bcWeight = 1., svdTolerance = 1e-13, svdAbsoluteTolerance = 0;
        std::array<real, 4> boundaryDerivativeWeights{1, 1, 1, 1};
        /// Optional zone-specific replacement for the unsquared per-order
        /// boundary weights. Higher orders impose homogeneous derivative data.
        std::map<int, std::array<real, 4>> boundaryZoneWeights;
        DNDS_DECLARE_CONFIG(ReconstructionSettings)
        {
            DNDS_FIELD(maxOrder, "Polynomial degree, 1..3");
            DNDS_FIELD(intOrder, "Supported integration degree, independent of polynomial degree; lower rules deliberately change the discrete functional");
            DNDS_FIELD(jacobiRelax, "Jacobi/SOR relaxation");
            DNDS_FIELD(SORInstead, "Use ordered two-buffer SOR with completed local predecessors from the output");
            DNDS_FIELD(coreFirst, "Use the prepared dependency core before dependent cells for ordered SOR");
            DNDS_FIELD(sorBlockCells, "SOR cells per logical original-row block; zero preserves legacy unstructured workers or one rank-local Cartesian block");
            DNDS_FIELD(HQMWeights, "Legacy HQM_OPT derivative and HQM_SD geometry weights");
            config.field_section(&T::functional, "functional", "Independent isotropic functional weights and length policy");
            config.field_section(&T::storage, "storage", "Independent sweep representation and matrix payload layouts");
            config.field_section(&T::cudaSweep, "cudaSweep", "Stage-once CUDA VR scan launch policy");
            DNDS_FIELD(cacheDiffBase, "Retain basis values and derivatives on face quadrature points");
            DNDS_FIELD(cacheDiffBaseOrder, "Highest cached derivative order, 0..3; default value and first derivatives; capped by polynomial degree");
            DNDS_FIELD(bcWeight, "Dirichlet boundary value weight");
            DNDS_FIELD(boundaryDerivativeWeights, "Boundary weights by derivative order; nonzero derivatives impose homogeneous derivative targets");
            // Integer-key maps use nlohmann's pair-array wire representation,
            // not an object with string keys. Declare that shape explicitly.
            config.field_schema(&T::boundaryZoneWeights, "boundaryZoneWeights", "Optional [zone, weights] pairs",
                                []() -> nlohmann::ordered_json
                                {
                                    using J = nlohmann::ordered_json;
                                    const J weights{{"type", "array"}, {"minItems", 4}, {"maxItems", 4}, {"items", {{"type", "number"}}}};
                                    const J pair{{"type", "array"}, {"minItems", 2}, {"maxItems", 2}, {"items", J::array({J{{"type", "integer"}}, weights})}};
                                    return {{"type", "array"}, {"items", pair}};
                                });
            DNDS_FIELD(svdTolerance, "Relative small-mode SVD cutoff against sigma_max");
            DNDS_FIELD(svdAbsoluteTolerance, "Absolute SVD cutoff, zero by default");
            DNDS_FIELD(WBAP_nStd, "WBAP center weight");
        }
        void Validate() const;
    };

    namespace Detail
    {
        class ParentColumns;
        class CellSmoothScalePreparation;
        class ReconstructionPreparation;
        class CartesianMetricPreparation;
        class CartesianOperatorPreparation;
        struct FiniteVolumeData;
        struct FiniteVolumeReadData;
        struct FiniteVolumeTopologyReadData;
        struct ReconstructionMigration;
        struct ReconstructionIdentity;
        struct ReconstructionData;
        struct ReconstructionPlacementData;
        struct ReconstructionDeviceView;
        struct ReconstructionBasisReadData;
    }
    class DerivedDataTransfer;
    enum class DerivedDataPolicy;
    using FVField = Algebra::DofField<real>;

    /// MPI-global owned-cell setup diagnostics; no ghost double counting.
    struct ReconstructionInverseDiagnostics
    {
        index cells = 0, filteredCells = 0, discardedModes = 0, rankZeroCells = 0;
        real maxCondition = 0;
        index maxConditionCell = UnInitIndex;
        std::array<index, 20> rankCounts{}; // Degree-three 3D has at most 19 modes.
    };

    /// Plain metric spans for numerical loops. FiniteVolumeRead supplies host
    /// pointers; ReconstructionDeviceRead supplies CUDA pointers. Retain the
    /// corresponding scope through every use and execute on its declared device.
    /// The historical HostView type name is retained for source compatibility.
    struct FiniteVolumeHostView
    {
        Runtime::ArrayView<const real, false, Runtime::FixedRows<1>> cellVolume;
        Runtime::ArrayView<const real, false, Runtime::FixedRows<3>> cellCent;
        Runtime::ArrayView<const real, false, Runtime::FixedRows<3>> cellBary;
        Runtime::ArrayView<const real, false, Runtime::FixedRows<1>> cellScale;
        Runtime::ArrayView<const real, false, Runtime::FixedRows<1>> cellMaxLenScale;
        Runtime::ArrayView<const LocalIndex, false, Runtime::FixedRows<1>> faceOffsets;
        Runtime::ArrayView<const real, false, Runtime::FixedRows<7>> quadrature;
        Runtime::ArrayView<const real, false, Runtime::FixedRows<3>> radialMoment;
        Runtime::ArrayView<const real, false, Runtime::FixedRows<3>> faceCent;
        Runtime::ArrayView<const real, false, Runtime::FixedRows<3>> faceMeanNorm;
        Runtime::ArrayView<const real, false, Runtime::FixedRows<1>> faceArea;
        FacePeriodicView periodic{};
        BoundaryFaceFlagsView boundaryFlags;
        Runtime::ArrayView<const real, false, Runtime::FixedRows<1>> facePenaltyDistances;
        bool hasFacePenaltyDistances = false;
        const uint8_t *active = nullptr;
        /// Host launcher validation, once before the numerical loop/launch.
        void ValidateDevice(Runtime::Device device) const
        {
            Runtime::ValidateViewDevices(device, cellVolume, cellCent, cellBary, cellScale, cellMaxLenScale,
                                         faceOffsets, quadrature, radialMoment, faceCent, faceMeanNorm, faceArea, facePenaltyDistances);
            if (periodic.parameters.RowCount())
                Runtime::ValidateViewDevices(device, periodic);
        }
        DNDS_HD_INLINE index NumCellProc() const { return cellVolume.RowCount(); }
        DNDS_HD_INLINE bool IsActive(index cell) const
        {
            DNDS_HD_assert(cell >= 0 && cell < NumCellProc());
            return !active || active[cell] != 0;
        }
        DNDS_HD_INLINE real GetCellVol(index iCell) const { return cellVolume(iCell, 0); }
        DNDS_HD_INLINE Geom::tPoint GetCellCent(index iCell) const
        {
            return {cellCent(iCell, 0), cellCent(iCell, 1), cellCent(iCell, 2)};
        }
        DNDS_HD_INLINE Geom::tPoint GetCellBary(index iCell) const
        {
            return {cellBary(iCell, 0), cellBary(iCell, 1), cellBary(iCell, 2)};
        }
        DNDS_HD_INLINE real GetCellScale(index iCell) const { return cellScale(iCell, 0); }
        DNDS_HD_INLINE real GetCellMaxLenScale(index iCell) const { return cellMaxLenScale(iCell, 0); }
        DNDS_HD_INLINE index FaceQuadratureBegin(index iFace) const { return faceOffsets(iFace, 0); }
        DNDS_HD_INLINE index FaceQuadratureEnd(index iFace) const { return faceOffsets(iFace + 1, 0); }
        /// In a face-rooted loop the point is still the global quadrature
        /// row. Only procedural metrics need the parent to locate the rule.
        DNDS_HD_INLINE Geom::tPoint GetFacePoint(index, index point) const { return GetFacePoint(point); }
        DNDS_HD_INLINE Geom::tPoint GetFaceNorm(index, index point) const { return GetFaceNorm(point); }
        DNDS_HD_INLINE real GetFaceWeight(index, index point) const { return GetFaceWeight(point); }
        DNDS_HD_INLINE Geom::tPoint GetFacePoint(index iPoint) const
        {
            return {quadrature(iPoint, 0), quadrature(iPoint, 1), quadrature(iPoint, 2)};
        }
        DNDS_HD_INLINE Geom::tPoint GetFaceNorm(index iPoint) const
        {
            return {quadrature(iPoint, 3), quadrature(iPoint, 4), quadrature(iPoint, 5)};
        }
        DNDS_HD_INLINE real GetFaceWeight(index iPoint) const { return quadrature(iPoint, 6); }
        /// Reference-center position, normalized integral(n dS), scalar area.
        /// Geometry is integrated at setup; approximate face operators use one
        /// record regardless of reconstruction/RHS integration degree.
        DNDS_HD_INLINE Geom::tPoint GetFaceCent(index iFace) const { return {faceCent(iFace, 0), faceCent(iFace, 1), faceCent(iFace, 2)}; }
        DNDS_HD_INLINE Geom::tPoint GetFaceMeanNorm(index iFace) const { return {faceMeanNorm(iFace, 0), faceMeanNorm(iFace, 1), faceMeanNorm(iFace, 2)}; }
        DNDS_HD_INLINE real GetFaceArea(index iFace) const { return faceArea(iFace, 0); }
        DNDS_HD_INLINE real GetFacePenaltyDistance(index face, index point) const
        {
            DNDS_HD_assert(hasFacePenaltyDistances && face >= 0 && face + 1 < faceOffsets.RowCount() &&
                           point >= FaceQuadratureBegin(face) && point < FaceQuadratureEnd(face));
            return facePenaltyDistances(point, 0);
        }
    };
    /** @brief Retain canonical topology without acquiring unrelated metric data.
     * @details Device topology is prepared once during placement. Acquisition
     * never uploads mesh arrays or waits for a solution producer. The borrowed
     * incidence view is valid only while this scope or its queued owner lives.
     */
    class FiniteVolumeTopologyRead
    {
        std::shared_ptr<const Detail::FiniteVolumeData> _data;
        std::shared_ptr<Detail::FiniteVolumeTopologyReadData> _source;
        explicit FiniteVolumeTopologyRead(std::shared_ptr<const Detail::FiniteVolumeData> data);
        friend class FiniteVolumePlan;

    public:
        Geom::CellFaceIncidenceView View() const DNDS_LIFETIME_BOUND;
    };
    /// Read scope pins metadata, values and the mesh generation. Construction
    /// validates once; HostView() copies only borrowed pointers/scalars.
    class FiniteVolumeRead
    {
        std::shared_ptr<Detail::FiniteVolumeReadData> _source;
        std::variant<FiniteVolumeHostView, CartesianFiniteVolumeView<2>, CartesianFiniteVolumeView<3>> _view;
        index _ownedCells = 0;
        explicit FiniteVolumeRead(std::shared_ptr<const Detail::FiniteVolumeData> data, Runtime::ExecutionContext context);
        void CheckReadable() const;
        friend class FiniteVolumePlan;
        friend class CellQuadratureRead;

    public:
        FiniteVolumeRead(const FiniteVolumeRead &) = delete;
        FiniteVolumeRead &operator=(const FiniteVolumeRead &) = delete;
        FiniteVolumeRead(FiniteVolumeRead &&) noexcept = default;
        FiniteVolumeRead &operator=(FiniteVolumeRead &&) noexcept = default;
        /// Borrowed numeric view in this scope's declared address space. The
        /// retained scope owns metric leases and protects the mesh generation.
        FiniteVolumeHostView View() const DNDS_LIFETIME_BOUND;
        FiniteVolumeHostView HostView() const DNDS_LIFETIME_BOUND;
        /// Borrow the existing Cartesian solid classification in this read's
        /// address space. Empty for unstructured geometry. These records are
        /// separate from numerical metric descriptors and owned by Geom.
        Geom::GeometryRows<Geom::Cartesian::SolidCellRecord, 1> SolidRecords() const DNDS_LIFETIME_BOUND;
        /// Select a concrete CPU/CUDA metric provider once before submitting
        /// the operator. The borrowed view and retained scope have one lifetime.
        template <class F>
        decltype(auto) VisitTyped(F &&fn) const
        {
            CheckReadable();
            return std::visit(std::forward<F>(fn), _view);
        }
        /// Project only cell measure and activity from this retained read.
        /// No extra leases, allocations, transfers or per-cell metrics are
        /// created. Complete/Wait seals this projection with all other views.
        /// The callback receives a temporary descriptor; copy it when needed,
        /// and retain this read through every use of its borrowed values.
        template <class F>
        decltype(auto) VisitCells(F &&fn) const
        {
            CheckReadable();
            return std::visit([&](const auto &view) -> decltype(auto)
                              {
                using View = std::decay_t<decltype(view)>;
                if constexpr (std::is_same_v<View, FiniteVolumeHostView>)
                    return std::forward<F>(fn)(StoredFiniteVolumeCellView{view.cellVolume, _ownedCells, view.active});
                else if constexpr (std::is_same_v<View, CartesianFiniteVolumeView<2>>)
                    return std::forward<F>(fn)(CartesianFiniteVolumeCellView<2>{CartesianCellGeometryView<2>::From(view.mesh, view.axisymmetric), view.activeFaces.active});
                else
                    return std::forward<F>(fn)(CartesianFiniteVolumeCellView<3>{CartesianCellGeometryView<3>::From(view.mesh, view.axisymmetric), view.activeFaces.active}); }, _view);
        }
        void Complete(Runtime::Completion completion);
        void Wait();
    };

    /// Setup-only metric options; frozen into the resulting publication.
    /// Face order zero follows integrationOrder, one uses reference centers and
    /// integrated mean normals/areas. geometryOrder zero uses INT_ORDER_MAX.
    /// Axisymmetry weights by radius=y (no 2*pi).
    /// collectivePreflight is the caller-resolved optional validation policy;
    /// it never removes routing/numerical protocols or local access checks.
    struct FiniteVolumeMetricOptions
    {
        int integrationOrder = 5;
        int faceIntegrationOrder = 0;
        int geometryOrder = 0;
        bool axisymmetric = false;
        bool collectivePreflight = true;
        Diagnostics::SetupProgress progress;
        /// Geometry-only pseudo-time smoothing passes, collectively the same on every rank.
        /// Zero skips smoothing and publishes an empty factor array.
        int nIterCellSmoothScale = 0;
        /// Physical zone IDs whose tangent-plane images participate in WBAP.
        std::vector<int> wbapMirrorZones;
        std::optional<WallDistanceOptions> wallDistance;
        std::shared_ptr<const ImmersedConstraints> immersed;
        /// Quadrature-normal separation with the boundary half-length convention.
        bool facePenaltyDistances = false;
        /// Requests of the same order are merged, retaining only requested
        /// columns and the largest parent range. No request allocates no rule.
        std::vector<CellQuadratureRequest> cellQuadratures;
        /// Settled CPU activity preserves all material rows and original face slots.
        std::shared_ptr<const Geom::TreeOverset::ActiveCellFaces> activity;
        /// Optional prebuilt support shared by all operators of a moving step.
        std::shared_ptr<const Geom::Cartesian::CartesianCellNumbering> cartesianNumbering;
        int interfaceZone = 0;
    };

    /// Active numerical rows in material order. Keep the full work partition
    /// for storage, permutations, and zero publication on inactive rows.
    struct OversetCellRows
    {
        std::vector<index> all, core, dependent, inactive;
        Runtime::RowSelectionShape allShape;
    };

    /// Immutable metric publication; copies share Runtime buffers and mesh/order
    /// identity. Mesh edits invalidate it. No solution or time-loop ownership.
    class FiniteVolumePlan
    {
        std::shared_ptr<const Detail::FiniteVolumeData> _data;
        explicit FiniteVolumePlan(std::shared_ptr<const Detail::FiniteVolumeData> data) : _data(std::move(data)) {}
        friend class VariationalReconstructionPlan;
        friend class LimitedVRPlan;
        friend class GradientPlan;
        friend class ReconstructionBasisRead;
        friend class PolynomialSamplingPlan;
        friend class Detail::CellSmoothScalePreparation;
        friend class Detail::ReconstructionPreparation;
        friend class Detail::CartesianOperatorPreparation;
        friend class Detail::CartesianMetricPreparation;
        static void PrepareCellQuadratures(Detail::FiniteVolumeData &, const std::vector<CellQuadratureRequest> &, index firstCell = 0);
        static FiniteVolumePlan ConstructMetricsImpl(ssp<Geom::UnstructuredMesh>, FiniteVolumeMetricOptions,
                                                     OptionalRef<const FiniteVolumePlan>, OptionalRef<DerivedDataTransfer>);
        static std::shared_ptr<Detail::FiniteVolumeData> ConstructMetricsData(
            ssp<Geom::UnstructuredMesh>, FiniteVolumeMetricOptions, OptionalRef<const FiniteVolumePlan>, OptionalRef<DerivedDataTransfer>,
            std::shared_ptr<Runtime::CommunicationContext> admitted, OptionalRef<Detail::ParentColumns> columns = {});
        FiniteVolumePlan PlacedReconstructionGeometry(Runtime::Device, Runtime::ExecutionContext,
                                                      bool full, bool centers, bool facePrefix, bool mirror) const;

    public:
        /// axisymmetric uses radius=y>=0 and measures r*dA/r*ds, without 2*pi.
        /// Equation source terms and cylindrical component connections remain
        /// with the equation adapter; this option changes integration only.
        /// Named options avoid confusing face quadrature with validation policy.
        static FiniteVolumePlan ConstructMetrics(ssp<Geom::UnstructuredMesh> mesh, FiniteVolumeMetricOptions options);
        static FiniteVolumePlan ConstructMetrics(const Geom::MeshFacade &mesh, FiniteVolumeMetricOptions options = {});
        /// Project solid activity onto compact cell rows or the supplied interval support.
        /// The MeshFacade overload prepares an explicit all-active tree mask.
        template <int dim>
        static FiniteVolumePlan ConstructMetrics(const Geom::Cartesian::CartesianCellSpace<dim> &space,
                                                 const Geom::Cartesian::CartesianSolidMask<dim> &solid,
                                                 FiniteVolumeMetricOptions options = {});
        /// Replace center activity on the identical host tree. Share field
        /// bindings and geometric rules, invalidate numerical face partitions.
        /// No simultaneous overset or activity-dependent wall distance.
        template <int dim>
        FiniteVolumePlan WithCartesianSolid(const Geom::Cartesian::CartesianSolidMask<dim> &solid) const;
        FiniteVolumePlan Redistribute(DerivedDataTransfer &, DerivedDataPolicy) const;
        const ssp<Geom::UnstructuredMesh> &MeshOwner() const;
        /// Cartesian material geometry remains on the host. Use the FV
        /// read for the numerical topology on the execution device.
        Geom::MeshFacade MeshOwnerFacade() const;
        bool IsCartesian() const;
        /// Same field order and numerical activity publication. Placement does
        /// not change this identity; another mask over the same rows does.
        bool SameNumericalDomain(const FiniteVolumePlan &other) const;
        /// Compatibility for the unambiguous historical three-argument API.
        static FiniteVolumePlan ConstructMetrics(ssp<Geom::UnstructuredMesh> mesh, int intOrder = 5, bool axisymmetric = false)
        {
            FiniteVolumeMetricOptions options;
            options.integrationOrder = intOrder;
            options.axisymmetric = axisymmetric;
            return ConstructMetrics(std::move(mesh), options);
        }
        void Validate() const;
        FiniteVolumeRead AcquireRead(Runtime::ExecutionContext context = Runtime::ExecutionContext::Host()) const;
        FiniteVolumeTopologyRead AcquireTopologyRead() const;
        /// Generation-only guard for queued operators whose metric arrays are
        /// declared as scheduled operands. Does not acquire metric payloads.
        Geom::MeshReadAccess AcquireMeshRead(bool wallDistance = false) const;
        /// Immutable metric operands for queued execution. Declare the required
        /// arrays with Runtime::ReadAs; keep a mesh-generation guard through
        /// operation completion. A returned handle is not an access grant.
        const Runtime::Array<real> &CellVolumes() const;
        const Runtime::Array<real> &CellCenters() const;
        const Runtime::Array<real> &CellBarycenters() const;
        const Runtime::Array<real> &CellScales() const;
        const Runtime::Array<real> &CellMaxLenScale() const;
        /// Owned-cell ratios of smoothed to initial V/sum(face areas), or zero rows for unity.
        const Runtime::Array<real> &CellSmoothScaleFactors() const;
        /// Requested pseudo-time min-filter passes. Cartesian consumers own
        /// the resulting numerical auxiliary; the FV metric plan stores none.
        int CellSmoothScaleIterations() const;
        /// Canonical owned-cell incidence prefix, in mesh cell-face slot order.
        /// Prepared lazily on this placement; callers borrow it from this owner.
        /// A standalone consumer that does not need incidences allocates none.
        const Runtime::Array<LocalIndex> &CellFaceOffsets() const;
        const std::optional<WallDistanceSamples> &WallDistance() const;
        const Runtime::Array<real> &FacePenaltyDistances() const;
        const CellQuadrature &VolumeQuadrature(int order) const;
        CellQuadratureRead AcquireVolumeQuadratureRead(int order, Runtime::ExecutionContext context = {}) const;
        /// Setup-only optional extension. Existing attributes retain their
        /// buffers; the returned publication owns missing rule columns. The
        /// caller rebinds its consumer at a quiescent boundary.
        FiniteVolumePlan WithCellQuadratures(const std::vector<CellQuadratureRequest> &,
                                             Runtime::ExecutionContext = Runtime::ExecutionContext::Host()) const;
        const Runtime::Array<real> &FaceQuadrature() const;
        const Runtime::Array<real> &FaceCenters() const;
        const Runtime::Array<real> &FaceMeanNormals() const;
        BoundaryFaceFlagsView BoundaryFlags() const;
        bool SameBoundaryFlags(const FiniteVolumePlan &other) const;
        const Runtime::Array<real> &FaceAreas() const;
        const Runtime::Array<real> &RadialMoments() const;
        const Runtime::Array<LocalIndex> &FaceOffsets() const;
        const Runtime::Array<uint8_t> &FacePeriodicCodes() const;
        /// Immutable flat owned cell-face neighbors, when the topology cache is
        /// packed. Shares the same allocation used by gradient/PP topology views.
        std::optional<Runtime::Array<index>> SharedFaceNeighbors() const;
        Runtime::Array<index> PackedFaceNeighbors(index incidences) const;
        const Runtime::Array<FacePeriodicParameters> &PeriodicParameters() const;
        /// Explicit setup copy of immutable metrics, independent of VR buffers.
        /// Row-space/halo/mesh identities are shared, but payload arrays belong
        /// only to the returned placement. Release the original host plan when
        /// it is no longer needed; the placed plan does not retain those arrays.
        /// Copy completion precedes return. Serialize this setup operation with
        /// lazy work-partition preparation and mesh mutation.
        FiniteVolumePlan Placed(Runtime::Device device, Runtime::ExecutionContext context) const;
        Runtime::Device Device() const;
        index NumCell() const;
        index NumCellProc() const;
        index NumFaceProc() const;
        int Dimension() const;
        /// Effective immutable quadrature orders after resolving setup defaults.
        int IntegrationOrder() const;
        int FaceIntegrationOrder() const;
        bool Axisymmetric() const;
        const Geom::EntitySpace &Cells() const;
        const Geom::Cartesian::CartesianCellNumbering &CartesianNumbering() const;
        const Algebra::DofSpace &Space() const;
        /// Preparation/transfer policy shared by this immutable plan's halos.
        /// Does not change mesh numbering, numerical collectives or access checks.
        std::shared_ptr<Runtime::CommunicationContext> Communication() const;
        /// Cached split from the backend's explicit dependency closure:
        /// unstructured uses cell-node-cell; Cartesian currently uses face
        /// neighbors only. Wider Cartesian VR/gradient stencils must publish
        /// their actual dependency partition. No MPI is posted here; device
        /// placement shares a partition prepared on the host.
        Geom::EntityWorkPartition CellWorkPartition() const;
        const OversetCellRows *OversetRows() const;
        FVField BuildField(index width) const;
        /// Uniform physical prototype on this plan's device; derive owned/ghost
        /// pitches independently. Like the width overload, placement follows
        /// the plan, including when allocating coarse-level solver fields.
        FVField BuildField(Runtime::RowLayout prototype) const;
        /// Explicit placement override for setup/migration staging only.
        FVField BuildField(Runtime::RowLayout prototype, Runtime::Device device) const;
        /// Borrow the immutable owned-to-ghost route for coordinated field
        /// preparation. This accessor neither reserves a channel nor starts MPI.
        const Runtime::RowTransferPlan &HaloRoute() const;
        /// Collective binding, retained by caller for persistent repeated pulls.
        Runtime::TransferBinding BindHalo(FVField &field, Runtime::TransferOptions options = {}) const;
        /// CPU direct transfer with completed-publication provenance. Callers
        /// provide coherent exchange epochs; no remote freshness is inferred.
        Algebra::DofHalo<real, uint64_t> BindTrackedHalo(FVField &field, Runtime::TransferOptions options = {}) const;
        void ValidateField(const FVField &field, index width) const;
        MPI_Comm Communicator() const;
        real GetCellVol(index iCell) const;
        Geom::tPoint GetCellCent(index iCell) const;
        Geom::tPoint GetCellBary(index iCell) const;
        real GetCellScale(index iCell) const;
        real GetCellMaxLenScale(index iCell) const;
        /// Compatibility helper returning a host copy of the cached principal-axis
        /// maximum cell extents computed once during ConstructMetrics.
        Runtime::Array<real> BuildCellMaxLenScale() const;
    };

    /// Explicit targets for boundary reconstruction equations at prepared
    /// quadrature points. The caller selects their physical convention (e.g.
    /// Euler's reflected exterior target at a wall, or a prescribed trace).
    /// Refresh after changing a state-dependent BC. No callback is invoked by
    /// reconstruction. Each object belongs to exactly one reconstruction plan.
    struct ReconstructionBoundaryValues
    {
        Runtime::Array<real> values;
        std::shared_ptr<const Detail::ReconstructionIdentity> plan;
    };
    struct BoundaryQuadraturePoint
    {
        LocalIndex cell, face;
        int quadrature;
        Geom::tPoint point, normal;
    };
    /// Matrices act on column vectors in [first,first+count); all other fields
    /// are limited componentwise. count==0 is an explicit disabled descriptor:
    /// no matrix arrays are allocated or validated. Fill nonempty
    /// forward/inverse from CELL MEANS once per
    /// field stage. Geometry periodic transforms and characteristic transforms
    /// are different operations. Declare vector triples in BuildWorkspace so
    /// the periodic component map precedes characteristic limiting.
    /// Frozen transforms are finalized on CPU and guarded by completed-write
    /// versions. Queued transforms are produced on CPU or device. Caller orders
    /// producer -> limiter on one stream (or supplies
    /// cross-stream events). Completed host versions are not readiness proofs
    /// for queued writers. Optional numerical diagnostics are separate from
    /// this ordering contract and are off by default.
    enum class CharacteristicValidation
    {
        Frozen,
        Queued
    };
    struct FaceCharacteristicTransform
    {
        index first = 0, count = 0;
        Runtime::Array<real> forward, inverse;
        std::shared_ptr<const Detail::ReconstructionIdentity> plan;
        uint64_t forwardVersion = 0, inverseVersion = 0;
        uint64_t forwardIdentity = 0, inverseIdentity = 0;
        CharacteristicValidation validation = CharacteristicValidation::Frozen;
    };
    using FaceCharacteristicTransformRef = std::optional<std::reference_wrapper<const FaceCharacteristicTransform>>;
    using LimiterIndicatorRef = std::optional<std::reference_wrapper<const Runtime::Array<real>>>;

    enum class ReconstructionMatrixPrecision
    {
        FP64,
        FP32
    };
    struct ReconstructionResidencyOptions
    {
        bool mesh = false, metrics = false, basis = false;
        /// Alternative reconstruction solvers may retain sampling/WBAP without
        /// uploading ordinary sweep matrices. Such placements reject sweeps.
        /// Cartesian placement narrows execution support while sharing its
        /// prepared class tables; other capabilities remain available and the
        /// storage report continues reporting every retained table.
        bool sweeps = true;
        /// Keep the CPU preparation publication reachable from the placed
        /// handle. Disable only when all later setup/debug queries use the host
        /// plan separately; device operators retain their own immutable arrays,
        /// row space, halo route and scalar metadata.
        bool retainHostPayloads = true;
        /// Retain cell moments for later arbitrary-point sampling (e.g. moving
        /// interfaces). This is independent of face-quadrature basis caching.
        /// Disabled placements keep no otherwise-unused moment allocation.
        bool arbitraryPointSampling = false;
        /// Highest derivative needed by placed point evaluation, 0..3.
        /// Uncached requests retain moments/cell geometry; cached-only requests
        /// do not. Ignored when basis=false. Full metric publication is an
        /// independent request and must be enabled explicitly with metrics.
        int basisDerivativeOrder = 1;
        /// Quantize only the already-inverted sweep maps during placement.
        /// Means, coefficients, relaxation and WBAP maps stay in FP64 storage.
        /// Sweep arithmetic is selected independently by the device kernel.
        ReconstructionMatrixPrecision matrixPrecision = ReconstructionMatrixPrecision::FP64;
    };
    /// Explicit CUDA numerical kernel selection. Backend resolution occurs
    /// once per submitted CFV operation. Full accumulation policies require
    /// resident FP32 sweep maps and fail rather than falling back on the CPU.
    enum class ReconstructionDeviceKernel
    {
        FP64,
        FP64TensorCoreAsync,
        /// FP32 matrix/coefficient products accumulated in FP32, then added to
        /// FP64 coefficients. SIMT FMA reference for quantized MMA experiments;
        /// this selection does not claim to use tensor cores or TF32 arithmetic.
        FP32,
        /// Experimental 16x16x8 TF32 tensor products on FP32 sweep maps.
        /// Explicitly rounds operands to TF32, accumulates in FP32, promotes
        /// the correction to FP64. This is not the FP32 reference arithmetic.
        TF32TensorCore,
        /// Fixed modal sizes and shared staging of each neighbor matrix and
        /// coefficient row. Static 5/6/7 and dynamic components; FP64 arithmetic.
        FP64MatrixShared,
        /// FP32 sweep maps and the entire local update in FP32, including
        /// relaxation, periodic rotation, means and boundary contributions.
        /// Only the final result is promoted to durable FP64 storage.
        FP32FullAccumulation,
        /// Same FP32 maps, with the entire local update in float-float.
        /// FP64 inputs are converted directly to the high/low pair; this does
        /// not restore precision lost in the maps. Requires CCCL compute.
        FP32FloatFloatAccumulation,
        /// Stage-once block-team SIMT with neighbor cp.async buffering.
        FP64Pipelined,
        /// Same SIMT sweep with ALL numerical arithmetic in CCCL fp32mp2.
        /// FP64 maps/states are converted directly at loads and final stores;
        /// this is distinct from quantized-map FP32FloatFloatAccumulation.
        FloatFloatPipelined,
        /// FP32-quantized maps and full FP32 neighbor-buffered SIMT update.
        FP32Pipelined,
        /// FP32 maps, TF32-rounded tensor products and FP32 update arithmetic.
        TF32Pipelined,
        FP64V2,
        FP64V2SIMT,
        FP64V2MMA
    };
    inline bool IsV2Sweep(ReconstructionDeviceKernel kernel)
    {
        return kernel == ReconstructionDeviceKernel::FP64V2 || kernel == ReconstructionDeviceKernel::FP64V2SIMT ||
               kernel == ReconstructionDeviceKernel::FP64V2MMA;
    }
    struct ResidentBufferInfo
    {
        std::string name;
        size_t bytes = 0;
        Runtime::Device device = Runtime::Device::Host();
    };

    /// Own iteration scratch once; kernels never grow per-cell vectors.
    struct ReconstructionWorkspace
    {
        /// Scratch output for one reconstruction/limiter pass. Durable
        /// coefficients are caller-owned orchestration state and are supplied
        /// explicitly to every operation.
        FVField temporary;
        Runtime::Array<real> scratch;
        index components;
        std::shared_ptr<const Detail::ReconstructionData> plan;
        /// Non-overlapping triples of polar-vector components. Other components
        /// are scalars. Periodic rotations act on these triples, independently
        /// of the geometric dimension (three-component flow on 2D geometry).
        std::vector<index> periodicVectorStarts;
        /// CUDA-only execution resources. They remain empty for host plans;
        /// Cauchy and other callers still own one public workspace type.
        Runtime::Array<index> devicePeriodicVectorStarts;
        Runtime::Array<int> deviceStatus;
        index deviceBlocks = 0;
        uint64_t devicePeriodicIdentity = 0, devicePeriodicVersion = 0;
        std::shared_ptr<const Detail::ReconstructionPlacementData> devicePlan;
    };

    /// Borrowed cache pointers for owned-cell face stencils. All derivatives
    /// are in the selected parent's reference frame. Retain the read scope.
    struct ReconstructionBasisHostView
    {
        Runtime::ArrayView<const real, false, Runtime::TableRows> face;
        Runtime::ArrayView<const LocalIndex, false, Runtime::FixedRows<1>> faceOffsets;
        int modes, derivatives;
        /// Column-major derivatives-by-modes view, borrowing this scope's cache.
        /// Rows retain their component stride; no Eigen or host-only owner is
        /// carried into a kernel. The parent stencil validates iPoint and side.
        DNDS_HD_INLINE auto FaceMatrix(index iPoint, int side) const
        {
            return Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::ColMajorTable>{
                face[2 * iPoint + side].data(), nullptr, derivatives, modes, derivatives, nullptr, Runtime::RowLayoutKind::ColMajorTable, face.device};
        }
        /// Column-major derivatives-by-modes matrix; derivative includes order0.
        DNDS_HD_INLINE real FaceDerivative(index iPoint, int side, int derivative, int mode) const
        {
            return FaceMatrix(iPoint, side)(derivative, mode);
        }
    };
    /// Frozen operands for cached or on-demand Taylor evaluation. The enclosing
    /// ReconstructionBasisRead retains mesh, metric, moment and cache leases.
    struct ReconstructionBasisEvaluationView
    {
        Runtime::ArrayView<const real, Runtime::AccessBoundsChecks,
                           Runtime::TableRows>
            cached, moments;
        FiniteVolumeHostView geometry;
        Geom::UnstructuredMeshView mesh;
        int dimension = 0, degree = 0, modes = 0, cachedDerivatives = 0;
    };
    /// Compact resident point basis for a prepared face incidence. The caller
    /// supplies its physical point in the selected parent cell's frame, so no
    /// mesh owner, periodic lookup or host geometry service enters evaluation.
    /// Cached matrices already use that same parent frame. mode omits the
    /// constant term; derivative uses the canonical Taylor ordinal.
    struct ReconstructionPointBasisView
    {
        Runtime::ArrayView<const real, false, Runtime::TableRows> cached, moments;
        Runtime::ArrayView<const real, false, Runtime::FixedRows<3>> cellCent;
        Runtime::ArrayView<const real, false, Runtime::FixedRows<1>> cellScale;
        Math::TaylorBasisParameters polynomial;
        int cachedDerivatives = 0, availableDerivatives = 0;
        void ValidateDevice(Runtime::Device device) const
        {
            Runtime::ValidateViewDevices(device, cached, moments, cellCent, cellScale);
        }
        /// Prepare only when requested derivatives exceed cachedDerivatives.
        /// Fully cached placements need no cell-geometry allocation at all.
        template <class Scalar = real>
        DNDS_HD_INLINE Math::TaylorPointEvaluationT<Scalar> PreparePoint(
            index iCell, const std::array<real, 3> &point) const noexcept
        {
            return Math::TaylorPointEvaluationT<Scalar>::FromPoint(
                point, {cellCent(iCell, 0), cellCent(iCell, 1), cellCent(iCell, 2)}, cellScale(iCell, 0));
        }
        /// Reuse this point context across all modes and field components;
        /// cached derivative rows still take precedence over direct evaluation.
        template <class Scalar>
        DNDS_HD_INLINE Scalar Evaluate(index iCell, index iPoint, int side, const Math::TaylorPointEvaluationT<Scalar> &point,
                                       int derivative, int mode) const noexcept
        {
            DNDS_HD_assert(derivative >= 0 && derivative < availableDerivatives && mode >= 0 && mode < polynomial.size - 1);
            if (derivative < cachedDerivatives)
                return DNDS::Math::ScalarCast<Scalar>(cached(2 * iPoint + side, mode * cachedDerivatives + derivative));
            return polynomial.ReconstructionDerivative(derivative, mode, point, moments, iCell);
        }
        DNDS_HD_INLINE real Evaluate(index iCell, index iPoint, int side, const std::array<real, 3> &point,
                                     int derivative, int mode) const noexcept
        {
            DNDS_HD_assert(derivative >= 0 && derivative < availableDerivatives && mode >= 0 && mode < polynomial.size - 1);
            if (derivative < cachedDerivatives)
                return cached(2 * iPoint + side, mode * cachedDerivatives + derivative);
            return Evaluate(iCell, iPoint, side, PreparePoint(iCell, point), derivative, mode);
        }
        /// An arbitrary point (including the independently requested center)
        /// cannot index a face-quadrature cache. Reuse one prepared Taylor
        /// context across all modes/components and retain its central moments.
        template <class Scalar>
        DNDS_HD_INLINE Scalar EvaluateAtPoint(index iCell, const Math::TaylorPointEvaluationT<Scalar> &point,
                                              int derivative, int mode) const noexcept
        {
            return polynomial.ReconstructionDerivative(derivative, mode, point, moments, iCell);
        }
    };
    /// Pins the geometry generation and Runtime cache allocations once outside
    /// a hot loop. Face queries must be in an owned-cell stencil and select a
    /// real parent. Generic/debug access can use checked GetCachedFaceBasis.
    class VariationalReconstructionPlan;
    class ReconstructionBasisRead
    {
        std::shared_ptr<Detail::ReconstructionBasisReadData> _source;
        std::variant<ReconstructionPointBasisView, CartesianPointBasisView<2>, CartesianPointBasisView<3>> _view;
        explicit ReconstructionBasisRead(const VariationalReconstructionPlan &, Runtime::ExecutionContext);
        void CheckReadable() const;
        friend class VariationalReconstructionPlan;

    public:
        ReconstructionBasisRead(const ReconstructionBasisRead &) = delete;
        ReconstructionBasisRead &operator=(const ReconstructionBasisRead &) = delete;
        ReconstructionBasisRead(ReconstructionBasisRead &&) noexcept = default;
        ReconstructionBasisRead &operator=(ReconstructionBasisRead &&) noexcept = default;
        /// Select stored or arithmetic basis once outside CPU loops or device
        /// launches. The read pins every borrowed input through completion.
        template <class F>
        decltype(auto) VisitTyped(F &&fn) const
        {
            CheckReadable();
            return std::visit(std::forward<F>(fn), _view);
        }
        void Complete(Runtime::Completion);
        void Wait();
        ReconstructionBasisHostView HostView() const DNDS_LIFETIME_BOUND;
        /// Frozen cached/on-demand operands; retains no owner or lease itself.
        const ReconstructionBasisEvaluationView &EvaluationView() const DNDS_LIFETIME_BOUND;
        /// Global quadrature ordinal, real parent in an owned-cell stencil.
        /// Uses cached rows when available; otherwise evaluates into scratch.
        Math::ReconstructionBasisView FaceBasis(index face, int side, index point,
                                                int derivativeOrder, Math::SmallMatrix &scratch) const;
    };

    /// Retained view of a placed reconstruction publication. This is a scoped
    /// low-level view, not a second plan/workspace hierarchy. Its plain views
    /// may be passed to backend kernels only while this owner remains alive.
    class ReconstructionResidentRead
    {
        std::shared_ptr<const Detail::ReconstructionPlacementData> _data;
        explicit ReconstructionResidentRead(std::shared_ptr<const Detail::ReconstructionPlacementData> data)
            : _data(std::move(data)) {}
        friend class VariationalReconstructionPlan;

    public:
        Detail::ReconstructionDeviceView DeviceView() const DNDS_LIFETIME_BOUND;
        FiniteVolumeHostView MetricView() const DNDS_LIFETIME_BOUND;
        ReconstructionBasisHostView BasisView() const DNDS_LIFETIME_BOUND;
        /// Cached or on-demand point evaluation up to the placed derivative
        /// order. Unlike BasisView(), this also supports cacheDiffBase=false.
        ReconstructionPointBasisView PointBasisView() const DNDS_LIFETIME_BOUND;
    };

    /// Composition of metrics, basis/moments and factored VR systems on Runtime
    /// storage. CPU kernels consume explicit arrays; no legacy VR owner exists.
    class VariationalReconstructionPlan
    {
        friend class Detail::ReconstructionPreparation;
        friend class Detail::CartesianOperatorPreparation;
        friend class PolynomialSamplingPlan;
        friend class CellPolynomialSampling;
        friend class ReconstructionAMGPlan;
        friend class ReconstructionBasisRead;
        friend class GradientPlan;
        std::shared_ptr<const Detail::ReconstructionData> _data;
        std::shared_ptr<const Detail::ReconstructionPlacementData> _device;
        std::shared_ptr<const Detail::ReconstructionIdentity> _identity;
        explicit VariationalReconstructionPlan(std::shared_ptr<const Detail::ReconstructionData> data,
                                               std::shared_ptr<const Detail::ReconstructionPlacementData> device = {});
        void DoReconstructionIterImpl(const FVField &mean, const FVField &input, ReconstructionWorkspace &work,
                                      const ReconstructionBoundaryValues &boundary, ReconstructionRegion region,
                                      OptionalRef<const FVField> target, OptionalRef<const Runtime::Array<real>> alpha) const;
        ReconstructionWorkspace BuildDeviceWorkspace(index components, Runtime::RowLayout coefficientPrototype,
                                                     std::vector<index> periodicVectorStarts) const;
        void SubmitDeviceReconstructionIterTo(Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                              const FVField &, const FVField &, ReconstructionWorkspace &,
                                              const ReconstructionBoundaryValues &, ReconstructionRegion,
                                              ReconstructionDeviceKernel) const;
        void SubmitDeviceReconstructionIterLimitedTo(Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                                     const FVField &, const FVField &, ReconstructionWorkspace &,
                                                     const ReconstructionBoundaryValues &, const FVField &,
                                                     const Runtime::Array<real> &, ReconstructionRegion, ReconstructionDeviceKernel) const;
        void SubmitDeviceCommitReconstruction(Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                              FVField &, ReconstructionWorkspace &) const;
        void SubmitDeviceLimiterWBAP_3OrderTo(Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                              const FVField &, ReconstructionWorkspace &, int, FaceCharacteristicTransformRef,
                                              ReconstructionRegion, OptionalRef<const Runtime::Array<real>>, real) const;
        const ReconstructionSettings &PlacementSettings() const;
        ReconstructionCapabilities PlacementCapabilities() const;
        ReconstructionStorageReport PlacementStorageReport() const;
        ReconstructionInverseDiagnostics PlacementInverseDiagnostics() const;
        int PlacementNRecDOF() const;
        index PlacementOwnedRows() const;
        index PlacementBoundaryPoints() const;
        FVField BuildDeviceField(Runtime::RowLayout) const;
        void ValidatePlacement() const;
        bool CanExportMigrationTables() const;
        const FiniteVolumePlan &MigrationMetrics() const;
        void VisitMigrationTables(const std::function<void(const Runtime::Array<real> &, const std::string &)> &,
                                  const std::function<void(const Runtime::Array<float> &, const std::string &)> &) const;
        static VariationalReconstructionPlan ConstructRecCoeffImpl(FiniteVolumePlan, ReconstructionSettings,
                                                                   ReconstructionCapabilities, Diagnostics::SetupProgress, bool, std::unique_ptr<Detail::ReconstructionMigration>);
        static VariationalReconstructionPlan ConstructCartesianRecCoeff(FiniteVolumePlan, ReconstructionSettings,
                                                                        ReconstructionCapabilities, Diagnostics::SetupProgress, bool);

    public:
        /// Collective CPU setup. The immutable capabilities must agree on all
        /// ranks. Default support preserves the standalone API; reduced profiles
        /// omit unused tables and fail explicitly on unprepared operations.
        /// CPU relaxation can retain requested FP32 matrices directly without an
        /// FP64 copy. The default leaves quantization to device placement.
        static VariationalReconstructionPlan ConstructRecCoeff(FiniteVolumePlan metrics, ReconstructionSettings settings = {},
                                                               ReconstructionCapabilities capabilities = {},
                                                               Diagnostics::SetupProgress progress = {},
                                                               bool packRawMatricesOnHost = false);
        VariationalReconstructionPlan Redistribute(FiniteVolumePlan metrics, DerivedDataTransfer &, DerivedDataPolicy,
                                                   Diagnostics::SetupProgress = {}, bool packRawMatricesOnHost = false) const;
        /// Return the same public CFV plan placed on one backend. CUDA setup is
        /// synchronous; hot submissions are stream ordered. Set
        /// retainHostPayloads=false after preparing host geometry queries;
        /// the returned frozen placement can allocate device boundary/workspace
        /// operands directly, but rejects host-only geometry setup queries.
        /// No device-specific plan or workspace type is exposed to callers.
        /// Optional sharedMetrics reuses its immutable neighbor allocation;
        /// the placement retains an owning handle, never the argument pointer.
        VariationalReconstructionPlan Place(Runtime::Device, Runtime::ExecutionContext,
                                            ReconstructionResidencyOptions = {}, const FiniteVolumePlan *sharedMetrics = nullptr) const;
        Runtime::Device Device() const;
        bool RetainsHostPayloads() const;
        /// Immutable shared face sampling allocation on this plan's backend.
        /// Rows are 2*globalQuadratureOrdinal+side, columns are mode-major
        /// derivative values. Empty when caching is disabled. A device plan
        /// with caching enabled must have requested basis residency at placement.
        /// Copy the handle to retain the allocation beyond this plan's lifetime.
        const Runtime::Array<real> &SamplingFaceBasis() const;
        /// Immutable normalization moments and cell geometry used by on-site
        /// evaluation. On a placed plan these are available when direct basis
        /// evaluation or arbitraryPointSampling was requested. Copies retain
        /// the same allocations used by RHS point evaluation, without matrices.
        const Runtime::Array<real> &SamplingMoments() const;
        const Runtime::Array<real> &SamplingCellCenters() const;
        const Runtime::Array<real> &SamplingCellScales() const;
        /// Stable field row identity, also available after CPU payload release.
        const Algebra::DofSpace &Space() const;
        bool SupportsKernel(ReconstructionDeviceKernel) const;
        std::vector<ResidentBufferInfo> ResidentBuffers() const;
        ReconstructionResidentRead AcquireResidentRead() const;
        const Geom::UnstructuredMeshSnapshot &MeshSnapshot() const;
        const FiniteVolumePlan &Metrics() const;
        const ReconstructionSettings &Settings() const;
        ReconstructionCapabilities Capabilities() const;
        /// Validate requested support at operator entry, before output mutation
        /// or communication. This checks capabilities only; operators still
        /// pin geometry and validate its generation before using prepared data.
        void Require(ReconstructionOperation operation) const;
        ReconstructionStorageReport StorageReport() const;
        int NRecDOF() const;
        ReconstructionInverseDiagnostics GetInverseDiagnostics() const;
        /// Owned-cell spectrum diagnostics from setup, without refactorization.
        HardEigen::SVDInverseDiagnostics GetCellInverseDiagnostics(index iCell) const;
        void Validate() const;
        ReconstructionWorkspace BuildWorkspace(index components, std::vector<index> periodicVectorStarts = {}) const;
        ReconstructionWorkspace BuildWorkspace(index components, Runtime::RowLayout coefficientPrototype,
                                               std::vector<index> periodicVectorStarts = {}) const;
        /// Allocate durable coefficient storage independently of scratch.
        /// Solver orchestration owns the returned field and may reuse a
        /// compatible scratch workspace across serialized states.
        FVField BuildCoefficients(index components) const;
        FVField BuildCoefficients(index components, Runtime::RowLayout coefficientPrototype) const;
        ReconstructionBoundaryValues BuildBoundaryValues(index components) const;
        ReconstructionBoundaryValues PlaceBoundaryValues(const ReconstructionBoundaryValues &) const;
        index NumBoundaryQuadrature() const;
        BoundaryQuadraturePoint GetBoundaryQuadrature(index iPoint) const;
        FaceCharacteristicTransform BuildFaceTransform(index first, index count) const;
        /// Backend-owned mutable transform buffers. CPU seeds unused faces
        /// with identity; device contents are unspecified until produced.
        /// A queued producer must supply finite inverse matrices
        /// before first use. All WBAP orders may reuse them until mutation.
        /// count=0 requires no producer or matrix allocation. Numerical inverse
        /// checking is an explicit diagnostic, never an automatic launch.
        FaceCharacteristicTransform BuildQueuedFaceTransform(index first, index count) const;
        /// Opt-in numerical diagnostic, normally queued once after a producer.
        /// Not needed for stream ordering and not called by limiter operators.
        /// Failure sets workspace status; observe CheckStatus after draining.
        /// Caller supplies valid matrices even when diagnostics are disabled.
        void SubmitValidateFaceTransform(Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                         const FaceCharacteristicTransform &, ReconstructionWorkspace &) const;
        FaceCharacteristicTransform PlaceFaceTransform(const FaceCharacteristicTransform &) const;
        /// Publish identity/version after filling. Shape checks always apply;
        /// finite/inverse scans are opt-in diagnostics. Later writes invalidate
        /// the frozen publication. No payload read/copy is needed by default.
        void FinalizeFaceTransform(FaceCharacteristicTransform &transform, bool checkInverses = false) const;
        /// One local sweep. Caller refreshes mean/coefficient halos first.
        /// Both methods write temporary then publish owned output. SOR follows
        /// logical cell order using new local predecessors and old other values.
        /// Positive sorBlockCells fixes contiguous original-row block membership
        /// independently of executor concurrency. Other blocks use frozen input.
        /// At zero, Cartesian uses one rank-local block; unstructured preserves
        /// legacy mesh subpartitions with a whole-rank sweep when OMP=1.
        /// No implicit MPI, allocation in the cell loop, or callbacks.
        void DoReconstructionIter(const FVField &mean, FVField &coefficients, ReconstructionWorkspace &work,
                                  const ReconstructionBoundaryValues &boundary,
                                  ReconstructionDeviceKernel kernel = ReconstructionDeviceKernel::FP64) const;
        /// Writes selected rows of temporary only; input is immutable for both
        /// methods. SOR reads already produced local predecessors from temporary.
        /// Split SOR automatically uses core-first logical ordering; All uses
        /// that same ordering when settings.coreFirst is enabled.
        /// Execution workers never consume another logical block's changing
        /// output. Core acquires no input ghost leases. For split SOR the caller
        /// must finish or queue Core before HaloDependent on the same workspace,
        /// with unchanged owned input and refreshed ghosts. No phase-completion
        /// tracker infers or repairs a missing Core call. Finish both phases
        /// before CommitReconstruction; never update a live direct MPI send buffer.
        void DoReconstructionIterTo(const FVField &mean, const FVField &input, ReconstructionWorkspace &work,
                                    const ReconstructionBoundaryValues &boundary,
                                    ReconstructionRegion region = ReconstructionRegion::All) const;
        /// A-weighted LVR penalty: blend the unrelaxed VR row toward target by
        /// alpha, then apply the configured Jacobi/SOR relaxation. Alpha is an
        /// owned scalar table in [0,1]; target has the same coefficient schema.
        /// Freeze both through the reconstruction solve. Alpha0 is unlimited
        /// VR; alpha1 skips neighbor terms. Inputs/target/alpha never alias the
        /// output. Target values must be finite. Only owned target rows are read.
        /// Core/Dependent and Commit have the same contract as the ordinary
        /// two-buffer sweep. Physical sensing and target preparation are external.
        void DoReconstructionIterLimitedTo(const FVField &mean, const FVField &input, ReconstructionWorkspace &work,
                                           const ReconstructionBoundaryValues &boundary, const FVField &target,
                                           const Runtime::Array<real> &alpha,
                                           ReconstructionRegion region = ReconstructionRegion::All) const;
        /// Managed backend submission variants. Each operation record retains its
        /// shallow field/workspace owners and declares mutable and immutable
        /// Array operands to the eager access graph before queueing. Numerical
        /// semantics are identical to the synchronous kernels above.
        void SubmitReconstructionIterTo(Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                        const FVField &mean, const FVField &input, ReconstructionWorkspace &work,
                                        const ReconstructionBoundaryValues &boundary,
                                        ReconstructionRegion region = ReconstructionRegion::All,
                                        ReconstructionDeviceKernel kernel = ReconstructionDeviceKernel::FP64) const;
        void SubmitReconstructionIterLimitedTo(Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                               const FVField &mean, const FVField &input, ReconstructionWorkspace &work,
                                               const ReconstructionBoundaryValues &boundary, const FVField &target,
                                               const Runtime::Array<real> &alpha,
                                               ReconstructionRegion region = ReconstructionRegion::All,
                                               ReconstructionDeviceKernel kernel = ReconstructionDeviceKernel::FP64) const;
        /// Copy the completed temporary into owned coefficients. The caller
        /// certifies every owned row was produced and all old sends completed.
        void CommitReconstruction(FVField &coefficients, ReconstructionWorkspace &work) const;
        void SubmitCommitReconstruction(Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                        FVField &coefficients, ReconstructionWorkspace &work) const;
        /// One descending-order 3WBAP pass. Call degree..1 and exchange the
        /// coefficient halo after EACH pass, matching the legacy schedule.
        void DoLimiterWBAP_3Order(FVField &coefficients, ReconstructionWorkspace &work, int order,
                                  FaceCharacteristicTransformRef transform = std::nullopt) const;
        /// Out-of-place selected-row pass. Call Core and HaloDependent against
        /// the same immutable coefficients, then commit/exchange before the
        /// next descending order. Inactive rows copy input unchanged.
        void DoLimiterWBAP_3OrderTo(const FVField &coefficients, ReconstructionWorkspace &work, int order,
                                    FaceCharacteristicTransformRef transform = std::nullopt,
                                    ReconstructionRegion region = ReconstructionRegion::All,
                                    LimiterIndicatorRef indicator = std::nullopt, real threshold = 0) const;
        void SubmitLimiterWBAP_3OrderTo(Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                        const FVField &coefficients, ReconstructionWorkspace &work, int order,
                                        FaceCharacteristicTransformRef transform = std::nullopt,
                                        ReconstructionRegion region = ReconstructionRegion::All,
                                        LimiterIndicatorRef indicator = std::nullopt, real threshold = 0) const;
        Runtime::TransferBinding BindHalo(FVField &, Runtime::TransferTransport transport = Runtime::TransferTransport::Direct,
                                          Runtime::TransferOptions options = {}) const;
        /// Observe device validation status after the producing stream prefix
        /// has completed. Host plans have no deferred device status.
        void CheckStatus(const ReconstructionWorkspace &) const;
        /// Arbitrary physical point sampling from cell means plus zero-mean
        /// coefficients. Cell IDs are current local IDs, including ready ghosts.
        void Evaluate(const FVField &mean, const FVField &coefficients,
                      const Runtime::Array<index> &cells, const Runtime::Array<real> &points,
                      Runtime::Array<real> &values) const;
        /// Spatial derivative along physical Cartesian axes. Cartesian tree
        /// coefficients use the root frame; this call applies its derivative
        /// transform. The unstructured periodic parent-frame convention is unchanged.
        /// derivative is a central Taylor multi-index ordinal (0 means value).
        /// For derivative>0 the cell mean contributes zero.
        void EvaluateDerivative(const FVField &mean, const FVField &coefficients,
                                const Runtime::Array<index> &cells, const Runtime::Array<real> &points,
                                Runtime::Array<real> &values, int derivative) const;
        /// Diagnostic copy of one cached basis matrix, rows=retained derivative modes,
        /// columns=nonconstant polynomial modes, in that parent's own frame.
        /// Throws when caching was disabled, the parent is exterior, or the
        /// face lies outside every owned cell stencil.
        Eigen::MatrixXd GetCachedFaceBasis(index iFace, int side, int iQuadrature) const;
        ReconstructionBasisRead AcquireBasisRead(Runtime::ExecutionContext context = {}) const;
        /// Unscaled assembled linear system A*x - sum(B*x_neighbor). Callers
        /// refresh coefficient ghosts explicitly. Distinct output is required.
        /// Geometry/BC weights are frozen with this plan; no relaxation enters
        /// these operators. General GMRES is valid; symmetry/SPD and nullspace
        /// conditions for PCG must be established by the caller.
        /// Cartesian CPU/CUDA implementations are synchronous and validate
        /// finite computed results. On numerical failure discard the output;
        /// these direct operations do not use the guarded sweep commit protocol.
        void ApplyLinearOperator(const FVField &coefficients, FVField &output,
                                 const std::vector<index> &periodicVectorStarts = {}) const;
        /// Affine mean/Dirichlet forcing in unscaled coordinates. Homogeneous
        /// perturbations use ApplyLinearOperator without injecting BC values.
        void BuildRightHandSide(const FVField &mean, const ReconstructionBoundaryValues &boundary, FVField &output,
                                const std::vector<index> &periodicVectorStarts = {}) const;
        void ComputeResidual(const FVField &rhs, const FVField &coefficients, FVField &output,
                             const std::vector<index> &periodicVectorStarts = {}) const;
        /// Cell-diagonal truncated SVD inverse, including its minimum-norm
        /// projection when the local matrix has a null space. Owned rows only.
        void ApplyLocalPreconditioner(const FVField &input, FVField &output) const;
    };
}
