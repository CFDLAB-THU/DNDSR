#pragma once
#include "CFV/Plans/QuadratureLayout.hpp"
#include "Cauchy/Discretization/VolumeSourceBasis.hpp"

#include "Cauchy/Discretization/PerfectGasKernelPoint.hpp"
#include "Cauchy/Discretization/ACMKernelPoint.hpp"
#include "Cauchy/Motion/RigidFrameParameters.hpp"
#include "DNDS/Runtime/Array/Array.hpp"
#include "Cauchy/Config/LocalRows.hpp"
#include "Cauchy/Discretization/CellKernelViews.hpp"
#include "Cauchy/Discretization/VolumeSourceGeometry.hpp"
#include "Cauchy/Physics/BodyForcing.hpp"

namespace DNDS::Cauchy::CUDA
{
    using SourceInput = Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::TableRows>;
    using SourceOutput = Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::TableRows>;
    // Volume quadrature offsets are owned by CFV, independently of Cauchy row IDs.
    using SourceIndices = Runtime::ArrayView<const CFV::LocalIndex, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    using SourceScalar = Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    using SourceStatus = Runtime::ArrayView<NumericalStatus, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;

    /// Either an interleaved cell-gradient field or one directional quadrature
    /// sample table. A complete whole-array view preserves residency and pitch.
    struct SourceGradient
    {
        SourceInput values;
        int componentStride = 1, direction = 0;
        DNDS_DEVICE_CALLABLE real operator()(index iPoint, int j) const
        {
            return values(iPoint, j * componentStride + direction);
        }
    };
    enum class SourceEvaluation
    {
        QuadratureResidual,
        MeanDestruction,
        QuadratureDestruction
    };
    /** Frozen operands for a single owned-cell source pass. Direct evaluation
     * borrows means and physical gradients. Modal evaluation reconstructs
     * from finalized coefficients and the immutable quadrature basis.
     * The optional output stores the positive RANS destruction approximation.
     * Standalone comparison fixtures can supply already sampled point views.
     */
    struct SourceRequest
    {
        Runtime::ArrayView<const PerfectGasSpatialParameters, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> parameters;
        Runtime::ArrayView<const ACM::SpatialParameters, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> acm;
        SourceInput means, samples, coefficients;
        VolumeSourceBasis basis;
        std::array<SourceGradient, 3> gradients;
        SourceIndices offsets;
        SourceScalar weights, lengths, wallMean;
        CFV::SampledScalarRows<const real> wallPoints;
        Runtime::ArrayView<const real, false, Runtime::FixedRows<1>> cells;
        Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows> output;
        /// Optional canonical row-major dense (or diagonal-only) integrated
        /// contribution for the RHS evaluation. No temporal weight is applied.
        decltype(output) preparedDerivative;
        /// The low-order positivity residual receives the same cell-mean force.
        decltype(output) lowOutput;
        BodyForcingParameters forcing;
        SourceStatus status;
        int components = 0, dimension = 0;
        SourceEvaluation evaluation = SourceEvaluation::QuadratureResidual;
        bool fullBlock = false, cellInputs = false, rowMajorBlocks = false;
        bool constitutive = true;
        real scale = 1;
        DNDS_DEVICE_CALLABLE real CellLength(index cell) const { return lengths(cell, 0); }
    };
    template <class Geometry>
    struct SourceRequestT : SourceRequest
    {
        Geometry geometry;
        DNDS_DEVICE_CALLABLE real CellLength(index cell) const { return VolumeSourceCellLength(geometry, this->lengths, cell); }
    };
    namespace Detail
    {
        /// Source kernel projection excludes stored-mesh prefix, weights,
        /// and modal caches: the arithmetic provider already contains them.
        /// Passed by value without an allocation/upload for each source pass.
        template <int dim>
        struct CartesianSourceRequest
        {
            decltype(SourceRequest::parameters) parameters;
            decltype(SourceRequest::acm) acm;
            SourceInput means, samples, coefficients;
            std::array<SourceGradient, 3> gradients;
            SourceScalar wallMean;
            CFV::SampledScalarRows<const real> wallPoints;
            decltype(SourceRequest::output) output, preparedDerivative, lowOutput;
            BodyForcingParameters forcing;
            SourceStatus status;
            SourceEvaluation evaluation = SourceEvaluation::QuadratureResidual;
            bool fullBlock = false, cellInputs = false, rowMajorBlocks = false, constitutive = true;
            real scale = 1;
            CartesianVolumeSourceGeometry<dim> geometry;
            static CartesianSourceRequest From(const SourceRequestT<CartesianVolumeSourceGeometry<dim>> &source)
            {
                return {source.parameters, source.acm, source.means, source.samples, source.coefficients,
                        source.gradients, source.wallMean, source.wallPoints, source.output, source.preparedDerivative,
                        source.lowOutput, source.forcing, source.status, source.evaluation, source.fullBlock,
                        source.cellInputs, source.rowMajorBlocks, source.constitutive, source.scale, source.geometry};
            }
            DNDS_DEVICE_CALLABLE real CellLength(index cell) const
            {
                return VolumeSourceCellLength(geometry, SourceScalar{}, cell);
            }
        };
        template <int dim>
        DNDS_DEVICE_CALLABLE const CartesianVolumeSourceGeometry<dim> &SourceGeometry(const CartesianSourceRequest<dim> &request)
        {
            return request.geometry;
        }
        DNDS_DEVICE_CALLABLE inline LegacyVolumeSourceGeometry SourceGeometry(const SourceRequest &request)
        {
            return {request.cells, request.offsets, request.weights, request.basis};
        }
        template <class Geometry>
        DNDS_DEVICE_CALLABLE const Geometry &SourceGeometry(const SourceRequestT<Geometry> &request) { return request.geometry; }
    }
    /// Arithmetic geometry and solid records are borrowed from retained reads;
    /// neither quadrature nor forcing creates per-cell metric arrays.
    template <class Geometry>
    void AddVolumeSources(Runtime::ExecutionContext context, SourceRequestT<Geometry> request, LocalRowSelection selected);
    /// One independent thread per selected owned cell, quadrature in CPU order.
    /// The numerical source is committed only after all its points succeed.
    /// TODO: benchmark one CTA per modal cell with one thread per point and
    /// in-block reductions into the same RHS and optional derivative rows.
    void AddRANSSources(Runtime::ExecutionContext context, SourceRequest request, LocalRowSelection selected);

    void ApplyVolumeSourceDerivative(Runtime::ExecutionContext context, SourceInput source, decltype(SourceRequest::output) diagonal,
                                     index components, bool fullBlock, bool rowMajor, real scale);
    template <class Cells>
    void ApplyVolumeSourceDerivative(Runtime::ExecutionContext context, Cells cells, SourceInput source, decltype(SourceRequest::output) diagonal,
                                     index components, bool fullBlock, bool rowMajor, real scale);
    /// Add the absolute-velocity component-axis rotation source to flow5 only.
    /// Optional low-order output receives the same source. RANS components are
    /// unchanged. No field transform or geometry mutation is performed.
    void AddRotationSource(Runtime::ExecutionContext context,
                           Runtime::ArrayView<const real, false, Runtime::FixedRows<1>> cells,
                           RigidFrameParameters frame, SourceInput means, SourceOutput output,
                           SourceOutput lowOutput, bool produceLow, LocalRowSelection selected, int firstMomentum = 1);
}
