#pragma once
#include "Cauchy/Config/LocalRows.hpp"
#include "Cauchy/Discretization/VolumeSourceBasis.hpp"
#include "Cauchy/Discretization/VolumeSourceGeometry.hpp"
#include "Cauchy/Physics/BodyForcing.hpp"
#include "Cauchy/Discretization/FiniteVolumeViews.hpp"
#include "Cauchy/Motion/RigidMotion.hpp"
#include "Cauchy/Discretization/WallDistanceSamples.hpp"
#include "Cauchy/Discretization/CPU/FiniteVolumePointKernels.hpp"
#include "CFV/Plans/FiniteVolumePlan.hpp"

namespace DNDS::Cauchy::CPU
{
    struct SourceGradientView
    {
        RHSScalarView values;
        int componentStride = 1, direction = 0;
        real operator()(index iPoint, index component) const
        {
            return values(iPoint, component * componentStride + direction);
        }
    };
    struct SourceKernelRequest
    {
        CFV::FiniteVolumeHostView metric;
        Runtime::ArrayView<const CFV::LocalIndex, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> offsets;
        Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> weights, lengths;
        SpanView<const EquationBlockReadView> blocks;
        SpanView<const EquationBlockLocation> locations;
        SpanView<const index> logicalFirst;
        SpanView<const RHSScalarView> samples, coefficients;
        VolumeSourceBasis basis;
        SpanView<const std::array<SourceGradientView, 3>> gradients;
        WallDistanceView walls;
        EquationBlockReadView ransMean;
        EquationBlockArrayView<real> speciesOutput, ransOutput;
        Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows> matrix;
        /// Optional owned-cell, unscaled matrix-ready contribution. Full records
        /// use logical row-major order, independent of the linear solver.
        RHSOutputView preparedDerivative;
        std::optional<EquationFVDetail::MeanLinearizationOutput> linearization;
        LocalRowSelection rows;
        index components = 0, flowFirst = -1, speciesFirst = -1, ransFirst = -1;
        int dimension = 0, independentSpecies = 0;
        bool chemical = false, fullBlock = false;
        bool cellInputs = false; ///< Direct FV takes its mean and physical gradient from the parent cell.
        real scale = 1;
        bool rowMajorBlocks = false;
    };
    template <class Geometry>
    struct SourceKernelRequestT : SourceKernelRequest
    {
        Geometry geometry;
        BodyForcingParameters forcing;
        bool constitutive = true;
        EquationBlockReadView flowMean;
        EquationBlockArrayView<real> flowOutput, lowFlowOutput;
        real CellLength(index cell) const { return VolumeSourceCellLength(geometry, lengths, cell); }
    };
    /// Scratch is private to a worker. No partial row is published on point failure.
    struct SourceRowScratch
    {
        EquationFVDetail::PointScratch point;
        std::vector<real> rowRHS, rowDerivative;
        explicit SourceRowScratch(index n) : point(n), rowRHS(n) {}
    };
    /// Exclusive physics worker and point scratch retained by the operator.
    /// Construct before submission with the same property request as the serial
    /// source path; no chemistry state is shared between worker slots.
    struct SourceWorkerScratch : SourceRowScratch
    {
        PointEvaluator evaluator;
        NumericalStatus status;
        SourceWorkerScratch(PointEvaluator value, index components)
            : SourceRowScratch(components), evaluator(std::move(value)) {}
    };
    NumericalStatus AssembleCenterSourceJacobian(const SourceKernelRequest &, const EquationSystem &, SpanView<SourceWorkerScratch>) noexcept;
    NumericalStatus AddQuadratureSourceJacobian(const SourceKernelRequest &, const EquationSystem &, SpanView<SourceWorkerScratch>) noexcept;
    /// Integrate each owned cell in quadrature order. When a derivative output
    /// is bound, differentiate at the same repaired point state and publish
    /// the unscaled -dS/dU approximation alongside the spatial rate. Future
    /// CUDA tuning may assign one lane to each quadrature point within a CTA.
    NumericalStatus EvaluateVolumeSource(const SourceKernelRequest &, const EquationSystem &, SpanView<SourceWorkerScratch>) noexcept;
    NumericalStatus AssembleCenterSourceJacobian(const SourceKernelRequest &, const EquationSystem &, PointEvaluator &) noexcept;
    NumericalStatus AddQuadratureSourceJacobian(const SourceKernelRequest &, const EquationSystem &, PointEvaluator &) noexcept;
    NumericalStatus EvaluateVolumeSource(const SourceKernelRequest &, const EquationSystem &, PointEvaluator &) noexcept;
    template <class Geometry>
    NumericalStatus AssembleCenterSourceJacobian(const SourceKernelRequestT<Geometry> &, const EquationSystem &, SpanView<SourceWorkerScratch>) noexcept;
    template <class Geometry>
    NumericalStatus AssembleCenterSourceJacobian(const SourceKernelRequestT<Geometry> &, const EquationSystem &, PointEvaluator &) noexcept;
    template <class Geometry>
    NumericalStatus AddQuadratureSourceJacobian(const SourceKernelRequestT<Geometry> &, const EquationSystem &, SpanView<SourceWorkerScratch>) noexcept;
    template <class Geometry>
    NumericalStatus AddQuadratureSourceJacobian(const SourceKernelRequestT<Geometry> &, const EquationSystem &, PointEvaluator &) noexcept;
    template <class Geometry>
    NumericalStatus EvaluateVolumeSource(const SourceKernelRequestT<Geometry> &, const EquationSystem &, SpanView<SourceWorkerScratch>) noexcept;
    template <class Geometry>
    NumericalStatus EvaluateVolumeSource(const SourceKernelRequestT<Geometry> &, const EquationSystem &, PointEvaluator &) noexcept;
    /// Accumulate a canonical row-major source record in the selected diagonal layout.
    void ApplyVolumeSourceDerivative(Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::TableRows> source, RHSOutputView diagonal,
                                     index components, bool fullBlock, bool rowMajor, real scale);
    template <class Cells>
    void ApplyVolumeSourceDerivative(Cells, Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::TableRows>, RHSOutputView,
                                     index components, bool fullBlock, bool rowMajor, real scale);
    void AddEquationRotationSource(CFV::FiniteVolumeHostView metric, const RigidFrame &frame,
                                   EquationBlockReadView flow, EquationBlockArrayView<real> output,
                                   std::optional<EquationBlockArrayView<real>> lowOutput, int firstMomentum, LocalRowSelection rows);
}
