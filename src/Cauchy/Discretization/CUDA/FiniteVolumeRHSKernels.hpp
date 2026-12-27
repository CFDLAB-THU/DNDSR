#pragma once
#include "CFV/Plans/QuadratureLayout.hpp"
#include "Cauchy/Config/LocalRows.hpp"
#include "Cauchy/Discretization/EquationPhysicsProfile.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSFacePackages.hpp"

#include "Cauchy/Discretization/PerfectGasKernelPoint.hpp"
#include "Cauchy/Discretization/ACMKernelPoint.hpp"
#include "Cauchy/Discretization/CellCenterViscosityView.hpp"
#include "Cauchy/Boundary/ACMBoundary.hpp"
#include "Cauchy/Discretization/FiniteVolumeStencil.hpp"
#include "Cauchy/Discretization/FiniteVolumeKernelPolicy.hpp"
#include "Cauchy/Boundary/PerfectGasBoundary.hpp"
#include "Cauchy/Physics/ThermalAdmissibility.hpp"
#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "DNDS/Math/ComputeScalar.hpp"
#include "Cauchy/Discretization/StencilBasisTraits.hpp"

namespace DNDS::Cauchy::CUDA
{
    using RHSInput = Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::TableRows>;
    using RHSOutput = Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::TableRows>;
    using RHSField = Runtime::PairReadView<real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>;
    using RHSIndices = LocalRowSelection;
    using RHSStatus = Runtime::ArrayView<NumericalStatus, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;

    /// Immutable borrowed numerical geometry; no field values, physics workers
    /// or callback registry. Optional basis/wall views are absent when unused.
    /// The publishing operator retains the underlying metric, stencil and
    /// cache read scopes through every launch using this descriptor.
    template <class Stencil>
    struct RHSGeometryT
    {
        Stencil stencil;
        Runtime::ArrayView<const CFV::LocalIndex, false, Runtime::FixedRows<1>> faceOffsets;
        Runtime::ArrayView<const real, false, Runtime::FixedRows<3>> cellCent;
        Runtime::ArrayView<const real, false, Runtime::FixedRows<3>> cellBary;
        Runtime::ArrayView<const real, false, Runtime::FixedRows<7>> quadrature;
        typename StencilBasisTraits<Stencil>::PointBasis basis;
        Runtime::ArrayView<const PerfectGasBoundaryParameters, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> conditions;
        Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> wallMean;
        CFV::SampledScalarRows<const real> wallFaces;
        bool hasBasis = false, hasWall = false;
        Runtime::ArrayView<const ACM::SpatialParameters, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> acm;
        Runtime::ArrayView<const ACM::BoundaryParameters, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> acmBC;
        void ValidateDevice(Runtime::Device device) const;
        DNDS_HD_INLINE index FaceBegin(index face) const { return stencil.metric.FaceQuadratureBegin(face); }
        DNDS_HD_INLINE index FaceEnd(index face) const { return stencil.metric.FaceQuadratureEnd(face); }
        DNDS_HD_INLINE real FaceWeight(index face, index point) const { return stencil.metric.GetFaceWeight(face, point); }
        DNDS_HD_INLINE index FaceIndex(index auxiliary) const { return stencil.stencilFaces(auxiliary, 0); }
        DNDS_HD_INLINE Geom::tPoint CellCenter(index cell) const { return stencil.metric.GetCellCent(cell); }
        DNDS_HD_INLINE Geom::tPoint CellBarycenter(index cell) const { return stencil.metric.GetCellBary(cell); }
        DNDS_HD_INLINE index LocalCells() const { return stencil.metric.NumCellProc(); }
        DNDS_HD_INLINE FiniteVolumeDetail::SampleRecord FaceSample(index iAux, index iPoint, bool internalCoordinates = true) const
        {
            const index face = FaceIndex(iAux);
            if constexpr (std::is_same_v<Stencil, FiniteVolumeStencilView>)
                return stencil.RHSFaceSample(face, stencil.EvaluationSide(face), iPoint, stencil.PenaltyDistance(face, iPoint), internalCoordinates);
            else
                return ResolvedFaceSample(face, stencil.topology.FaceCells(face), iPoint, internalCoordinates);
        }
        /// Keep the stencil's routing and quadrature rules when the face and
        /// both parents have already been resolved by the caller.
        template <class Parents>
        DNDS_HD_INLINE FiniteVolumeDetail::SampleRecord ResolvedFaceSample(index face, const Parents &parents, index iPoint,
                                                                           bool internalCoordinates) const
        {
            const int side = stencil.EvaluationSide(face, parents);
            DNDS_HD_assert(side >= 0);
            const auto location = stencil.quadratureBoundaryValues ? FaceEvaluationLocation::Quadrature : FaceEvaluationLocation::Center;
            auto sample = stencil.FaceSampleWithParents(face, side, iPoint, parents, location, false, internalCoordinates);
            if constexpr (std::is_same_v<Stencil, FiniteVolumeStencilView>)
                sample.viscousDistance = stencil.PenaltyDistance(face, iPoint);
            else
                sample.viscousDistance = stencil.metric.geometry.GetFacePenaltyDistance(face, iPoint, parents);
            return sample;
        }
        DNDS_HD_INLINE FiniteVolumeDetail::SampleRecord FaceAnchor(index iAux) const
        {
            const index face = FaceIndex(iAux);
            return FaceSample(iAux, FaceBegin(face));
        }
    };
    using RHSGeometry = RHSGeometryT<FiniteVolumeStencilView>;
    template <int dim>
    using CartesianRHSGeometry = RHSGeometryT<CartesianFiniteVolumeStencilView<dim>>;

    /** Small immutable device publication of a large borrowed descriptor.
     * Construct during workspace setup, after all referenced arrays are placed.
     * This owns descriptor bytes only; it does NOT extend nested array lifetimes
     * or grant access. The operator retains their owners/read scopes, declares
     * changing field operands separately, and retains this publication through
     * device completion. No upload/allocation occurs in an RHS launch.
     */
    class RHSGeometryPublication
    {
        struct Data;
        std::shared_ptr<const Data> _data;

    public:
        RHSGeometryPublication(RHSGeometry geometry, Runtime::ExecutionContext context);
        template <int dim>
        RHSGeometryPublication(CartesianRHSGeometry<dim> geometry, Runtime::ExecutionContext context);
        const RHSGeometry &HostDescriptor() const;
        Runtime::ArrayView<const RHSGeometry, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> View() const;
        Runtime::Device Device() const;
        int MultiprocessorCount() const;
        int CartesianDimension() const;
        template <int dim>
        const CartesianRHSGeometry<dim> &CartesianHostDescriptor() const;
        template <int dim>
        Geom::GeometryRows<CartesianRHSGeometry<dim>, 1> CartesianView() const;
        /// Dispatch once at the launch boundary. Stored and arithmetic meshes
        /// share the same physics kernels, staging, reductions and selectors.
        template <class F>
        decltype(auto) VisitView(F &&visitor) const
        {
            if (CartesianDimension() == 2)
                return std::forward<F>(visitor)(CartesianView<2>());
            if (CartesianDimension() == 3)
                return std::forward<F>(visitor)(CartesianView<3>());
            return std::forward<F>(visitor)(View());
        }
        template <int dimension, class F>
        decltype(auto) VisitDimensionView(F &&visitor) const
        {
            static_assert(dimension == 2 || dimension == 3);
            if (CartesianDimension())
            {
                DNDS_check_throw_info(CartesianDimension() == dimension, "RHS static shape and Cartesian publication dimension differ");
                return std::forward<F>(visitor)(CartesianView<dimension>());
            }
            return std::forward<F>(visitor)(View());
        }
        template <class F>
        decltype(auto) VisitHostDescriptor(F &&visitor) const
        {
            if (CartesianDimension() == 2)
                return std::forward<F>(visitor)(CartesianHostDescriptor<2>());
            if (CartesianDimension() == 3)
                return std::forward<F>(visitor)(CartesianHostDescriptor<3>());
            return std::forward<F>(visitor)(HostDescriptor());
        }
    };

    struct RHSKernelParameters
    {
        PerfectGasSpatialParameters physics;
        ThermalView thermal{};
        void Validate(int components) const;
    };
    static_assert(std::is_trivially_copyable_v<RHSKernelParameters>);
    /// Small launch controls travel by value, so host shape validation and
    /// device indexing use the same flags. Immutable physics records live in
    /// resident metadata; per-call time/frame travel by value without uploads.
    struct RHSKernelControls
    {
        FiniteVolumeDetail::FluxKernelPolicy fluxPolicy;
        RigidFrameParameters frame;
        real time = 0;
        Riemann::Solver solver = Riemann::Solver::Rusanov;
        int components = 5, modes = 0, dimension = 3;
        /// Operator-local arithmetic only; persistent inputs, output sums and
        /// PP checks remain FP64. Host dispatch resolves these before launch.
        DNDS::Math::ComputePrecision polynomialPrecision = DNDS::Math::ComputePrecision::FP64;
        DNDS::Math::ComputePrecision dissipationPrecision = DNDS::Math::ComputePrecision::FP64;
        DNDS::Math::ComputePrecision fluxPrecision = DNDS::Math::ComputePrecision::FP64;
        bool direct = false, linear = false, firstOrder = false;
        bool viscous = false, primitiveGradient = false, distinctViscous = false;
        bool positivity = false, faceFallback = false, useStencil = false, produceLow = false;
        RHSFaceMapping mapping = RHSFaceMapping::CTASegments;
        RHSFaceReduction reduction = RHSFaceReduction::Serial;
        int gridBlocks = 0;
        int blockSize = 128;
        bool doubleBuffer = false, hoistFaceRows = false;
        bool mechanical = false, captureBoundaryFlux = false;
        bool ransMeanFaceValues = false;
        void Validate() const;
    };
    static_assert(std::is_trivially_copyable_v<RHSKernelControls>);

    /// Changing operands; geometry/physics publications are separate. Only
    /// combined uniform-row fields are supported. viscousData denotes primitive
    /// gradients when primitiveGradient is selected, otherwise optional
    /// conservative gradients/Taylor coefficients with the reconstruction shape.
    template <class MeanPolicy = Runtime::UniformTableRows, class CoefficientPolicy = Runtime::UniformTableRows,
              class ViscousPolicy = CoefficientPolicy, int Modes = 0>
    struct RHSFieldsT
    {
        static constexpr int static_modes = Modes;
        static constexpr int static_dimension = 0;
        static constexpr bool separate_roles = false;
        using IncomingPolicy = std::conditional_t<MeanPolicy::row_width == Runtime::DynamicExtent, Runtime::TableRows,
                                                  Runtime::FixedWidthRows<Runtime::TableRows, MeanPolicy::row_width>>;
        Runtime::PairReadView<real, Runtime::AccessBoundsChecks, MeanPolicy> mean;
        Runtime::PairReadView<real, Runtime::AccessBoundsChecks, CoefficientPolicy> reconstruction;
        Runtime::PairReadView<real, Runtime::AccessBoundsChecks, ViscousPolicy> viscousData;
        RHSField waveJump, pressureMinimum;
        RHSInput preparedMean;
        /// Per boundary point. Scalar DES shield or full stationary wall site.
        RHSInput boundaryData;
        Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, IncomingPolicy> incoming;
        bool hasPreparedMean = false, hasIncoming = false, hasWave = false, hasPressure = false;
        CellCenterViscosityView centerViscosity;
        void ValidateDevice(Runtime::Device device) const
        {
            Runtime::ValidateViewDevices(device, mean, reconstruction, viscousData);
            if (centerViscosity.values.RowCount())
                centerViscosity.values.ValidateDevice(device);
            if (hasPreparedMean)
                preparedMean.ValidateDevice(device);
            if (hasIncoming)
                incoming.ValidateDevice(device);
            if (boundaryData.RowCount())
                boundaryData.ValidateDevice(device);
            if (hasWave)
                waveJump.ValidateDevice(device);
            if (hasPressure)
                pressureMinimum.ValidateDevice(device);
        }
    };
    using RHSFields = RHSFieldsT<>;
    template <class Policy = Runtime::TableRows>
    struct RHSFaceOutputsT
    {
        Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Policy> high, low;
        Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::FixedRows<3>> wallForce;
        RHSStatus status;
        /// One count per face for compressible fallback; optional for ACM,
        /// which publishes zeros if the caller requests this output.
        Runtime::ArrayView<index, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> fallbackCounts;
    };
    using RHSFaceOutputs = RHSFaceOutputsT<>;
    /** @brief Launch the selected mechanical or perfect-gas face mapping with validated views.
     * @details ACM flow4/SA/2EQ uses FP64 thread-per-face integration and the
     * immutable mechanical parameters in geometry. The compressible path
     * supports calorically perfect-gas flow5/SA/2EQ. This is
     * not a species, chemistry or arbitrary-EOS entry: validate the immutable
     * RHSKernelParameters before publishing them to the device. Combined AoS
     * fields use fixed-width 5/6/7 row views and static P1/P2/P3 modal extents;
     * the existing uniform-layout path retains runtime access. No field data
     * is copied to obtain a static view. Caller uses mesh-classified face
     * subsets, declares ghosts only for dependent work and retains all owners
     * through stream completion. No MPI or floating-point atomic sums occur.
     */
    void EvaluateFluxFaces(Runtime::ExecutionContext context, const RHSGeometryPublication &geometry,
                           Runtime::ArrayView<const RHSKernelParameters, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> parameters,
                           RHSKernelControls controls, RHSFields fields, RHSFaceOutputs output, RHSIndices faces, bool requireGhost = true, RHSFacePackageView packages = {});
    /// Gather face contributions in canonical cell order. Opposite periodic
    /// faces rotate momentum only, including self-periodic neighbors. Outputs
    /// are integrated residuals (no division by volume). Failed face status
    /// propagates to a cell status before the cell output is published.
    void GatherFluxCells(Runtime::ExecutionContext context, const RHSGeometryPublication &geometry,
                         RHSInput highFaces, RHSInput lowFaces,
                         Runtime::ArrayView<const NumericalStatus, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> faceStatus,
                         RHSOutput high, RHSOutput low, RHSStatus status, RHSIndices cells, bool produceLow);
}
