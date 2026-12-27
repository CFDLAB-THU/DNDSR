#pragma once

#include "Cauchy/IO/BoundaryOutputGeometry.hpp"
#include "DNDS/Core/CommunicationAnnotations.hpp"
#include <string_view>

#include "Cauchy/Boundary/BoundaryPointOperator.hpp"
#include "Cauchy/Discretization/RANSWallProjection.hpp"
#include "Cauchy/Boundary/ACMBoundary.hpp"
#include "Cauchy/Discretization/ACMKernelPoint.hpp"
#include "Cauchy/Discretization/FiniteVolumeStencil.hpp"
#include "Cauchy/Discretization/ImmersedWall.hpp"
#include "Cauchy/Discretization/ImmersedObservations.hpp"
#include "Cauchy/Discretization/FiniteVolumeKernelPolicy.hpp"
#include "Cauchy/Discretization/CPU/FiniteVolumeSampleKernels.hpp"
// Private shared preparation data. Public callers use FiniteVolume and explicit
// Workspace/AuxiliaryValues owners; this header is not a mesh or solver API.
#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Cauchy/Geometry/PreparedDomainGeometry.hpp"
#include "CFV/Plans/ReconstructionAMGPlan.hpp"
#include "Cauchy/Discretization/FiniteVolumeQuadrature.hpp"
#include "Cauchy/Discretization/WallDistanceSamples.hpp"
#include "Cauchy/Physics/ThermalAdmissibility.hpp"
#include "Cauchy/State/RANSState.hpp"
#include "Cauchy/Boundary/PerfectGasBoundary.hpp"
#include "Cauchy/Discretization/PerfectGasKernelPoint.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeBoundaryKernels.hpp"
#include "DNDS/Algebra/DofHalo.hpp"
#include "DNDS/Runtime/Communication/CommunicationWorker.hpp"
#include "Geom/Unstructured/UnstructuredMesh.hpp"

namespace DNDS::Cauchy::FiniteVolumeDetail
{
    /// Immutable point-flux dispatch resolved with the FV plan. Flow5 and the
    /// extensible equation adapter consume the same policy; numerical kernels
    /// retain their specialized storage and arithmetic.
    inline FluxKernelPolicy ResolveFluxKernelPolicy(const DomainSettings &settings, const Riemann::RiemannFlux &flux)
    {
        const auto kernel = settings.numerics.riemann.KernelSettings(flux.Kind());
        const auto secondary = Riemann::RiemannFlux(kernel.rotation.secondary);
        auto required = flux.RequiredInputs();
        required.meanStates = required.meanStates || kernel.rotation.Enabled();
        return {required, kernel, flux.Kind() == Riemann::Solver::Rusanov,
                flux.UsesTransverseSignal() || (kernel.rotation.Enabled() && secondary.UsesTransverseSignal()),
                flux.UsesPressureStencil() || (kernel.rotation.Enabled() && secondary.UsesPressureStencil()),
                settings.numerics.noRsOnWall, settings.numerics.noGRPOnWall, settings.numerics.isothermalWallInviscidMirror,
                settings.numerics.riemann.pressureBlendFlux, settings.numerics.riemann.pressureRatioStart,
                settings.numerics.riemann.pressureRatioFull,
                settings.numerics.riemann.dissipationMode == Riemann::DissipationMode::FullUpwind ? 1 : settings.numerics.riemann.dissipationCoefficient,
                settings.numerics.riemann.dissipationMode};
    }
    inline Runtime::RowLayout FieldLayout(const Runtime::RowLayout &prototype, index rows, index width)
    {
        if (prototype.Kind() == Runtime::RowLayoutKind::ColMajorTable)
            return Runtime::RowLayout::ColMajor(rows, width, prototype.PaddingOptions());
        if (prototype.Kind() == Runtime::RowLayoutKind::TiledColMajorTable)
            return Runtime::RowLayout::TiledColMajor(rows, width, prototype.Stride());
        return Runtime::RowLayout::Dense(rows, width);
    }

}

namespace DNDS::Cauchy
{
    namespace Detail
    {
        struct BoundaryPointLayout
        {
            std::optional<PreparedDomainGeometry> geometry;
            Runtime::Array<BoundaryFaceRange> faces{Runtime::RowLayout::Dense(0, 1)};
            std::optional<Runtime::Array<BoundaryFaceRange>> deviceFaces;
            // Frozen packets and pressure-projected copies have independent
            // values and scratch, but all use the same immutable row masks.
            std::optional<Runtime::Array<uint8_t>> deviceInterfaceFaces, deviceInterfaceQuadrature;
            void PlaceInterfaceRows(Runtime::ExecutionContext context);
            index quadratureRows = 0;
            int integrationOrder = 1;
            int meanIntegrationOrder = 5;
            bool axisymmetric = false;
        };
    }
    namespace WallModel
    {
        struct WallTables;
    }
    struct BoundaryOutputGeometry;
    class JacobianGeometryStorage;
    struct FiniteVolume::Data
    {
        PreparedDomainGeometry geometry;
        DomainSettings settings;
        std::shared_ptr<Runtime::CommunicationWorker> communicationWorker;
        std::shared_ptr<Runtime::NCCLTransferProvider> haloProvider;
        /// Prepared together across domains. Host initialization must still
        /// use the original MPI routes until device placement consumes this.
        struct DeviceProviders
        {
            Runtime::Device device;
            std::shared_ptr<Runtime::NCCLTransferProvider> halo;
            std::optional<NumericalReductions> reductions;
        };
        std::optional<DeviceProviders> preparedProviders;
        EquationSystem equation;
        BoundaryPointOperator boundaryPoint;
        RigidMotion motion;
        Riemann::RiemannFlux flux;
        FiniteVolumeDetail::FluxKernelPolicy fluxPolicy;
        BoundarySystem boundary;
        CFV::FiniteVolumePlan metrics;
        mutable Runtime::Array<FiniteVolumeDetail::RANSWallProjectionRow> preparedRANSWallTargets{Runtime::RowLayout::Dense(0, 1)};
        mutable Runtime::MetadataBuffer<uint8_t> wallFunctionConstraintMasks;
        mutable bool hasModeledWallFunction = false;
        mutable uint8_t wallProjectionColumns = 0;
        std::shared_ptr<const WallModel::WallTables> wallTables;
        void PlaceWallColumns(Runtime::ExecutionContext context);
        NumericalReductions reductions{metrics.Communication()};
        /// Present only for the variational family. Constant/P0 and explicit
        /// physical-gradient P1 own no Taylor basis, VR matrices or modal plan.
        std::optional<CFV::VariationalReconstructionPlan> reconstruction;
        /// Optional projected operator; shares the finest native matrix with
        /// its provider. Durable coefficients still belong to solver state.
        std::optional<CFV::ReconstructionAMGPlan> reconstructionAMG;
        /// Frozen operator dispatch, resolved at placement. The schedule has
        /// no device branch and CFV owns all numerical kernel selection.
        CFV::ReconstructionDeviceKernel reconstructionKernel = CFV::ReconstructionDeviceKernel::FP64;
        CFV::GradientPlan gradient;
        std::optional<Runtime::Array<real>> shiftedWallSites;
        /// Center-site physical normals for the frozen implicit wall closure.
        std::optional<Runtime::Array<real>> shiftedWallCenters;
        std::shared_ptr<const ImmersedObservations> immersedObservations;
        std::shared_ptr<const struct ImmersedColumnPlan> immersedColumns;
        Geom::EntityWorkPartition partition;
        FiniteVolumeStencilStorage stencil;
        // Coarse exact dispatch avoids growing the frequently traversed Sample
        // structure. One rotated image retains the general Jacobian path for
        // the whole plan; ordinary/translated meshes skip identity products.
        bool hasRotatedFrames = false;
        /// Uniform face point count for launch tuning, or zero for mixed/empty
        /// worksets. Captured from the host prefix before placement.
        int rhsUniformFacePoints = 0;
        bool rhsPeriodic = false;
        /// One oriented mean-geometry face per cell incidence. Approximate
        /// Jacobians never traverse the RHS quadrature samples above.
        std::shared_ptr<const LinearPatternStorage> jacobianColumns;
        std::shared_ptr<const JacobianGeometryStorage> placedJacobian;
        std::vector<int> boundaryZones;
        std::vector<BoundaryOutputRow> boundaryOutputRows;
        struct CopyableMutex
        {
            mutable std::mutex mutex;
            CopyableMutex() = default;
            CopyableMutex(const CopyableMutex &) {}
            CopyableMutex &operator=(const CopyableMutex &) { return *this; }
            CopyableMutex(CopyableMutex &&) noexcept {}
            CopyableMutex &operator=(CopyableMutex &&) noexcept { return *this; }
        };
        CopyableMutex boundaryOutputMutex;
        mutable std::shared_ptr<const BoundaryOutputGeometry> boundaryOutputGeometry;
        bool hasPressureBoundary = false;
        std::vector<int> zoneIds;
        std::map<int, std::int32_t> zoneSlots;
        std::shared_ptr<Detail::BoundaryPointLayout> boundaryLayout;
        /// Mesh-sized inputs declared by the boundary operator; independent of
        /// the host setup vectors used by the still-pending RHS extraction.
        const Runtime::Array<BoundaryFaceRange> &BoundaryFaces() const
        {
            return metrics.Device() == Runtime::Device::Host() ? boundaryLayout->faces : *boundaryLayout->deviceFaces;
        }
        /// Required RHS/VR packet section. Direct midpoint consumers share
        /// center values; no unused quadrature payload is allocated for them.
        index BoundaryValueRows() const
        {
            return stencil.quadratureBoundaryValues ? boundaryLayout->quadratureRows : BoundaryFaces().RowCount();
        }
        std::vector<BoundaryCondition> boundaryConditions;
        /// Small immutable backend metadata. Numeric boundary kernels consume
        /// these resolved records, never the host condition owners/callbacks.
        /// Empty on the CPU plan; CUDA placement resolves and uploads it once.
        Runtime::MetadataBuffer<PerfectGasBoundaryParameters> deviceBoundaryConditions;
        Runtime::MetadataBuffer<ACM::BoundaryParameters> deviceACMBoundaryConditions;
        Runtime::MetadataBuffer<ACM::SpatialParameters> deviceACMPhysics;
        Runtime::MetadataBuffer<PerfectGasSpatialParameters> devicePhysics;
        Runtime::MetadataBuffer<BoundaryKind> deviceBoundaryKinds;
        Runtime::MetadataBuffer<CUDA::BoundaryKernelParameters> deviceBoundaryPolicy;
        /// Resident zero-row operand for absent optional fields. It is never
        /// a fallback host pointer or a hidden allocation during submission.
        Runtime::Array<real> deviceEmpty;
        /// Domain-wide coupling participation. Every rank uses this to retain
        /// the collective interface publication protocol, including ranks
        /// with no locally owned interface quadrature.
        bool hasInterfaces = false;
        /// Whether this rank's RHS actually consumes an incoming interface
        /// row. A published zero-row packet is valid and must not be mistaken
        /// for a missing numeric payload on interior-only partitions.
        bool hasLocalInterfaceRows = false;
        // Unique faces required by each cell-output region. A face shared
        // across the regions may occur in both; each region remains callable
        // independently, without a hidden prior-core publication contract.
        Detail::FiniteVolumeQuadrature quadrature;
        /// Setup extent for CPU row-local PP scratch; no device readback is
        /// needed when constructing a placed workspace.
        index maximumPositivityPoints = 0;
        index maximumGradientPoints = 0;
        std::shared_ptr<const LimitedVRGeometry> limitedVRGeometry;
        /// Small fixed-flow leaves retain their five-component affine bounds;
        /// orchestration and complete equation checks use defaultAdmissibility.
        std::optional<ThermalBounds> fixedFlowThermalBounds;
        std::optional<AdmissibilityPolicy> defaultAdmissibility;
        /// CPU-only immutable preparation; called before a spatial placement.
        void BuildSourceQuadrature();
        /// Build compact canonical face routing and incidence matrix slots.
        /// No expanded sample/rotation/BC geometry is retained or published.
        DNDS_LOCAL_OPERATOR void BuildStencil(int rank);
        /// Allocate/fill PP query maps, borrowing face/source caches without
        /// changing the canonical per-cell point order or sampling rules.
        void BuildPositivityQuadrature(bool limitedVR);
        Runtime::TransferBinding BindHalo(CFV::FVField &field, std::string_view channel = "cauchy-field") const
        {
            return metrics.BindHalo(field, HaloTransferOptions(channel));
        }
        Algebra::DofHalo<> BindTrackedHalo(CFV::FVField &field, std::string_view channel = "cauchy-mean") const
        {
            return metrics.BindTrackedHalo(field, HaloTransferOptions(channel));
        }
        Runtime::TransferOptions HaloTransferOptions(std::string_view channel) const
        {
            Runtime::TransferOptions options;
            options.provider = haloProvider;
            options.communicationWorker = communicationWorker;
            options.channel = channel;
            DNDS_check_throw_info(settings.execution.transferPreflight == "collective" || settings.execution.transferPreflight == "abortOnFailure", "invalid Cauchy transfer preflight policy");
            if (!settings.implicit.collectiveChecks || settings.execution.transferPreflight == "abortOnFailure")
                options.preflight = Runtime::TransferPreflight::AbortOnFailure;
            return options;
        }
        static CFV::FiniteVolumeMetricOptions MetricOptions(const DomainSettings &settings, const EquationSystem &equation, bool cartesian,
                                                            Diagnostics::SetupProgress progress)
        {
            CFV::FiniteVolumeMetricOptions options;
            options.integrationOrder = settings.numerics.cfv.intOrder;
            options.faceIntegrationOrder = settings.numerics.RHSIntegrationOrder();
            options.geometryOrder = settings.numerics.metricOrder;
            options.collectivePreflight = settings.implicit.collectiveChecks;
            options.nIterCellSmoothScale = settings.implicit.nIterCellSmoothScale;
            options.facePenaltyDistances = true;
            const bool source = equation.HasRANS() ||
                                (settings.equation.source == "chemical" && equation.Mixture().SpeciesNumber() > 1);
            const bool modal = settings.numerics.reconstruction == "variational";
            const bool cachedVolume = cartesian || (settings.numerics.cfv.cacheDiffBase &&
                                                    settings.numerics.cfv.cacheDiffBaseOrder >= (equation.HasRANS() ? 1 : 0));
            if (source || (modal && settings.numerics.positivity && !equation.IsACM()))
                options.cellQuadratures.push_back({settings.numerics.RHSIntegrationOrder(), false, modal && !cachedVolume, source});
            if (equation.HasRANS())
            {
                auto &wall = options.wallDistance.emplace();
                wall.integrationOrder = settings.numerics.RHSIntegrationOrder();
                wall.minimumDistance = settings.numerics.EffectiveWallDistanceFloor();
                wall.firstLayerMethod = settings.numerics.firstLayerWallDistanceMethod == "halfMaxNodal"
                                            ? CFV::FirstLayerWallDistance::HalfMaxNodal
                                            : CFV::FirstLayerWallDistance::CellCenter;
                wall.retainFirstLayer = settings.numerics.resolvedCellOmega;
                wall.replaceFirstLayerSamples = settings.numerics.firstLayerCenterWallDistance;
                wall.centerQuadratureSamples = settings.numerics.cellCenterWallDistanceForQuadrature;
                for (const auto &[zone, condition] : settings.boundaries)
                    if ((condition.kind == "noSlipWall" || (settings.mesh.includeSlipWallDistance && condition.kind == "slipWall")) &&
                        !(settings.immersedWall.Reconstructed() && settings.mesh.cartesian.wall.symmetrySide >= 0 &&
                          std::stoi(zone) == settings.mesh.cartesian.boundaryZones.at(size_t(settings.mesh.cartesian.wall.symmetrySide))))
                        wall.wallZones.push_back(std::stoi(zone));
            }
            for (const auto &[zone, condition] : settings.boundaries)
                if (settings.numerics.wbapMirrorBoundaries.Selected(zone, condition.kind))
                    options.wbapMirrorZones.push_back(std::stoi(zone));
            options.progress = std::move(progress);
            return options;
        }
        static CFV::FiniteVolumeMetricOptions PrepareMetricOptions(const PreparedDomainGeometry &geometry,
                                                                   const DomainSettings &settings, const EquationSystem &equation,
                                                                   Diagnostics::SetupProgress progress,
                                                                   std::shared_ptr<const CFV::ImmersedConstraints> immersed)
        {
            auto options = MetricOptions(settings, equation, geometry.IsCartesian(), progress);
            options.immersed = std::move(immersed);
            if (options.wallDistance)
            {
                options.wallDistance->externalSampling = geometry.ExternalWallSampling();
                if (settings.immersedWall.Reconstructed() && settings.immersedWall.Stationary())
                {
                    // Pack only owned wall primitives here. The controller
                    // admits these local inputs before distributed sampling.
                    auto physical = std::make_shared<CFV::ImmersedWallDistanceSource>();
                    physical->imported.name = "immersed physical wall";
                    physical->imported.vertices = settings.mesh.dimension;
                    physical->search = settings.mesh.wallSearch;
                    physical->search.backend = "distributedBVH";
                    physical->symmetrySide = settings.mesh.cartesian.wall.symmetrySide;
                    const auto wall = geometry.Immersed();
                    DNDS_check_throw_info(wall && !options.wallDistance->externalSampling, "stationary IBM needs its own physical wall source");
                    std::vector<CFV::ImmersedWallDistanceSource::Sphere> solids;
                    for (const auto &body : wall->bodies)
                    {
                        const auto &zones = options.wallDistance->wallZones;
                        const bool selected = std::find(zones.begin(), zones.end(), body.surface.Zone()) != zones.end();
                        physical->requirePhysicalSurface |= selected;
                        if (!wall->stationary)
                        {
                            const auto [center, radius] = body.surface.BoundingBall({});
                            solids.push_back({center, radius});
                            if (selected)
                                physical->spheres.push_back({center, radius});
                        }
                        else if (selected)
                        {
                            DNDS_check_throw_info(geometry.ImportedWall(), "imported IBM lacks its owned physical surface");
                            const auto &source = geometry.ImportedWall()->Source();
                            for (index row = 0; row < source.Size(); ++row)
                            {
                                const auto id = source.Primitive(row);
                                if (id.bodyId != body.surface.Body())
                                    continue;
                                Geom::WallPatch patch;
                                patch.source = id.sourceElement;
                                patch.piece = id.piece;
                                const auto coordinates = source.Geometry(row).Coordinates();
                                patch.xyz.leftCols(settings.mesh.dimension) = coordinates;
                                physical->localRepresentationError = std::max(physical->localRepresentationError, source.RepresentationError(row));
                                physical->imported.patches.push_back(std::move(patch));
                            }
                        }
                    }
                    physical->fluid = [wall, solids = std::move(solids)](index leaf, const Geom::tPoint &point, real h)
                    {
                        if (wall->stationary)
                        {
                            const auto certificate = wall->stationary->CertificateKind(leaf);
                            if (certificate == Geom::Cartesian::SolidCellKind::Fluid)
                                return true;
                            if (certificate == Geom::Cartesian::SolidCellKind::Hole)
                                return false;
                            return wall->stationary->IsFluid(point, 2 * h);
                        }
                        for (const auto &sphere : solids)
                            if ((point - sphere.center).norm() <= sphere.radius)
                                return false;
                        return true;
                    };
                    options.wallDistance->immersedSampling = std::move(physical);
                }
            }
            options.activity = geometry.Activity();
            options.interfaceZone = geometry.InterfaceZone();
            return options;
        }
        static CFV::GradientMethod GradientMethodFor(const DomainSettings &settings)
        {
            return settings.numerics.gradient == "greenGauss" ? CFV::GradientMethod::GreenGauss : settings.numerics.gradient == "ggmp" ? CFV::GradientMethod::GGMP
                                                                                                                                       : CFV::GradientMethod::LeastSquares;
        }
        static std::vector<int> GradientExtrapolatedZones(const DomainSettings &settings)
        {
            std::vector<int> zones;
            if (settings.numerics.gradient == "leastSquares")
                for (const auto &[zone, condition] : settings.boundaries)
                    if (condition.kind == "extrapolate")
                        zones.push_back(std::stoi(zone));
            return zones;
        }
        const ThermalBounds &FixedFlowThermalBounds() const
        {
            DNDS_check_throw_info(
                fixedFlowThermalBounds,
                "fixed-flow thermal policy is unavailable for this equation");
            return *fixedFlowThermalBounds;
        }
        /// Resolve all point operators during local admission. A bad
        /// boundary or flux on one member must fail before any other member
        /// can enter collective metric construction.
        struct PointOperators
        {
            BoundaryPointOperator boundaryPoint;
            RigidMotion motion;
            Riemann::RiemannFlux flux;
            FiniteVolumeDetail::FluxKernelPolicy fluxPolicy;
            BoundarySystem boundary;

            PointOperators(const DomainSettings &settings, const EquationSystem &equation)
                : boundaryPoint(equation), motion(settings.motion, settings.mesh.dimension),
                  flux(Riemann::RiemannFlux::Resolve(settings.numerics.flux)),
                  fluxPolicy(FiniteVolumeDetail::ResolveFluxKernelPolicy(settings, flux)),
                  boundary(settings.boundaries, equation) {}
        };
        static CFV::ReconstructionCapabilities SweepCapabilities(const DomainSettings &settings)
        {
            // LVR's P1 WBAP uses GradientPlan. Only modal WBAP reads the secondary matrices.
            return CFV::ReconstructionCapabilities::ForSweeps(settings.numerics.limiter == "WBAP");
        }
        static bool PackSweepMatrices(const DomainSettings &settings)
        {
            const auto &storage = settings.numerics.cfv.storage;
            return settings.execution.device == "cpu" && (storage.PackedRawB() || storage.PackedInverse());
        }
        /// Adopt completed publications only. Contact and halo discovery,
        /// matrix construction and global summaries belong to the batch.
        Data(PreparedDomainGeometry source, DomainSettings controls, EquationSystem physics, PointOperators &&operators,
             CFV::FiniteVolumePlan preparedMetrics, std::optional<CFV::VariationalReconstructionPlan> preparedReconstruction,
             CFV::GradientPlan preparedGradient)
            : geometry(std::move(source)), settings(std::move(controls)), equation(std::move(physics)),
              boundaryPoint(std::move(operators.boundaryPoint)), motion(std::move(operators.motion)),
              flux(std::move(operators.flux)), fluxPolicy(std::move(operators.fluxPolicy)), boundary(std::move(operators.boundary)),
              metrics(std::move(preparedMetrics)), reconstruction(std::move(preparedReconstruction)), gradient(std::move(preparedGradient)),
              partition(metrics.CellWorkPartition())
        {
            if (!equation.HasMixture())
            {
                if (!equation.IsACM())
                    fixedFlowThermalBounds = equation.PrepareThermalBounds(
                        settings.numerics.densityFloor,
                        settings.numerics.temperatureFloor,
                        settings.numerics.pressureFloor);
                defaultAdmissibility.emplace(
                    equation, settings.numerics.densityFloor,
                    settings.numerics.temperatureFloor,
                    settings.numerics.sensibleEnergyFloor,
                    settings.numerics.pressureFloor,
                    equation.HasRANS()
                        ? RANSStateView{equation.RANS().Kind(),
                                        equation.RANS().ComponentNumber()}
                        : RANSStateView{});
            }
        }
    };
    /// Private owned-quadrature PP composition. Physical coefficient fields
    /// keep their layouts; numeric policy, samples and scratch are independent
    /// of nonlinear/time ownership. No communication is hidden in Apply.
    struct FiniteVolume::PositivityWorkspace
    {
        struct State;
        std::shared_ptr<State> state;
        PositivityWorkspace(std::shared_ptr<const Data> owner, const EquationDofs &prototype,
                            std::optional<Physics::Chemistry::ChemicalWorkerPool> workers, bool bindGlobalStatistics = true);
        void Apply(const EquationDofs &input, const EquationDofs &unlimited, EquationDofs &flux, bool refresh);
        /// Common queued CPU/CUDA producer. Sampling, degree selection and
        /// bounded recovery stay cell-local. No controller drain or global
        /// retry decision occurs here; LocalStatistics observes the compact
        /// status/count/minimum only after the enclosing reporting drain.
        void Apply(Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                   const EquationDofs &input, const EquationDofs &unlimited, EquationDofs &flux, bool refresh);
        std::pair<index, real> LocalStatistics() const;
        std::pair<index, real> GlobalStatistics() const;
    };
}
