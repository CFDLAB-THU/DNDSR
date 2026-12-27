#pragma once
#include "CFV/Plans/FiniteVolumePlan.hpp"
#include "CFV/Math/TaylorBasis.hpp"

namespace DNDS::CFV
{
    namespace Detail
    {
        struct CellPolynomialSamplingReadData;
    }
    struct StoredCellPolynomialSamplingView
    {
        StoredCellQuadratureView quadrature;
        ReconstructionPointBasisView basis;
        Runtime::ArrayView<const real, false, Runtime::TableRows> cached;
        int cachedDerivatives = 0, modes = 0, derivatives = 0;
        DNDS_HD_INLINE bool IsActive(index cell) const { return quadrature.IsActive(cell); }
        DNDS_HD_INLINE Math::TaylorPointEvaluation PreparePoint(index cell, index q) const
        {
            DNDS_HD_assert(IsActive(cell) && q >= quadrature.Begin(cell) && q < quadrature.End(cell));
            if (cachedDerivatives)
                return {};
            const auto point = quadrature.GetPoint(q);
            return basis.PreparePoint(cell, {point[0], point[1], point[2]});
        }
        DNDS_HD_INLINE real EvaluateAtPoint(index cell, index q, const Math::TaylorPointEvaluation &point,
                                            int derivative, int mode) const
        {
            DNDS_HD_assert(IsActive(cell) && q >= quadrature.Begin(cell) && q < quadrature.End(cell) &&
                           derivative >= 0 && derivative < derivatives && mode >= 0 && mode < modes);
            return cachedDerivatives ? cached(q, mode * cachedDerivatives + derivative) : basis.EvaluateAtPoint(cell, point, derivative, mode);
        }
        void ValidateDevice(Runtime::Device device) const
        {
            quadrature.ValidateDevice(device);
            Runtime::ValidateViewDevices(device, cached);
            if (!cachedDerivatives)
                basis.ValidateDevice(device);
            DNDS_check_throw_info(modes > 0 && derivatives > 0 &&
                                      (cachedDerivatives ? cachedDerivatives >= derivatives && cached.Width() == modes * cachedDerivatives
                                                         : quadrature.HasCoordinates() && basis.availableDerivatives >= derivatives),
                                  "invalid stored cell polynomial sampling views");
        }
    };
    template <int dim>
    struct CartesianCellPolynomialSamplingView
    {
        CartesianCellQuadratureView<dim> quadrature;
        Runtime::ArrayView<const Math::CartesianTaylorBasisParameters> parameters;
        Runtime::ArrayView<const real, false, Runtime::TableRows> referenceBasis;
        int modes = 0, derivatives = 0;
        DNDS_HD_INLINE bool IsActive(index cell) const { return quadrature.IsActive(cell); }
        DNDS_HD_INLINE Math::CartesianBasisRow<dim> PreparePoint(index cell, index q) const
        {
            DNDS_HD_assert(IsActive(cell) && q >= quadrature.Begin(cell) && q < quadrature.End(cell));
            const auto ordinal = q - quadrature.Begin(cell);
            return {referenceBasis[ordinal].data(), modes, derivatives > 1 ? 2 / quadrature.geometry.CellSide(cell) : 1};
        }
        DNDS_DEVICE_CALLABLE real EvaluateAtPoint(index cell, index /*q*/, const Math::CartesianBasisRow<dim> &point,
                                                  int derivative, int mode) const
        {
            DNDS_HD_assert(derivative >= 0 && derivative < derivatives && point.modes == modes);
            real value = point(derivative, mode);
            if (derivative == 0 && quadrature.geometry.axisymmetric)
            {
                const auto &parameter = parameters(0, 0);
                value += parameter.Moment(mode + 1) - parameter.RadialMoment(mode + 1,
                                                                             quadrature.geometry.CellCenter(cell)[1], .5 * quadrature.geometry.CellSide(cell),
                                                                             CartesianRadialDirection<dim>(quadrature.geometry));
            }
            return value;
        }
        void ValidateDevice(Runtime::Device device) const
        {
            quadrature.ValidateDevice(device);
            Runtime::ValidateViewDevices(device, parameters, referenceBasis);
            DNDS_check_throw_info(parameters.RowCount() == 1 && parameters.Width() == 1 && modes > 0 &&
                                      derivatives > 0 && derivatives <= modes + 1 &&
                                      referenceBasis.RowCount() == quadrature.rule.RowCount() &&
                                      referenceBasis.Width() == modes * (modes + 1),
                                  "invalid Cartesian reference volume basis");
        }
    };
    class CellPolynomialSampling;
    class CellPolynomialSamplingRead
    {
        std::shared_ptr<Detail::CellPolynomialSamplingReadData> _source;
        std::variant<StoredCellPolynomialSamplingView, CartesianCellPolynomialSamplingView<2>, CartesianCellPolynomialSamplingView<3>> _view;
        CellPolynomialSamplingRead(const CellPolynomialSampling &, Runtime::ExecutionContext);
        void CheckReadable() const;
        friend class CellPolynomialSampling;

    public:
        CellPolynomialSamplingRead(const CellPolynomialSamplingRead &) = delete;
        CellPolynomialSamplingRead &operator=(const CellPolynomialSamplingRead &) = delete;
        CellPolynomialSamplingRead(CellPolynomialSamplingRead &&) noexcept = default;
        CellPolynomialSamplingRead &operator=(CellPolynomialSamplingRead &&) noexcept = default;
        template <class F>
        decltype(auto) VisitTyped(F &&fn) const
        {
            CheckReadable();
            return std::visit(std::forward<F>(fn), _view);
        }
        void Complete(Runtime::Completion);
        void Wait();
    };
    /// Cell-major volume sampling. Cached unstructured reads expose only the
    /// owned prefix; uncached/arithmetic reads expose the requested parent range.
    /// Geometry stays in FV and normalization in VR. This owner stores one
    /// Cartesian reference rule table or the optional unstructured cache. No repeated
    /// cell IDs, output scatter, or second named geometry handles are stored.
    class CellPolynomialSampling
    {
        FiniteVolumePlan _metrics;
        VariationalReconstructionPlan _reconstruction;
        int _order, _cachedDerivatives, _derivatives = 0;
        Runtime::Array<real> _basis{Runtime::RowLayout::Dense(0, 0)};
        Runtime::Array<real> _empty{Runtime::RowLayout::Dense(0, 3)};
        friend class CellPolynomialSamplingRead;
        void RequireStored() const
        {
            DNDS_check_throw_info(!_metrics.IsCartesian(), "arithmetic volume sampling has no stored point/basis/metric arrays; use the typed read");
        }

    public:
        /// A staged import must remain private until its parent columns arrive.
        CellPolynomialSampling(FiniteVolumePlan metrics, VariationalReconstructionPlan reconstruction, int order, int derivativeOrder,
                               OptionalRef<const CellPolynomialSampling> source = {}, OptionalRef<DerivedDataTransfer> transfer = {},
                               OptionalRef<Detail::ParentColumns> columns = {});
        CellPolynomialSampling Placed(FiniteVolumePlan metrics, VariationalReconstructionPlan reconstruction,
                                      Runtime::ExecutionContext context) const;
        void Validate() const
        {
            _metrics.Validate();
            _reconstruction.Validate();
            // A complete stored cache uses reconstruction only as metadata;
            // its original CPU owner need not follow the cache to the device.
            const bool cachedStored = !_metrics.IsCartesian() && _cachedDerivatives > 0;
            DNDS_check_throw_info(_metrics.SameNumericalDomain(_reconstruction.MigrationMetrics()) &&
                                      (!_cachedDerivatives || _basis.GetDevice() == _metrics.Device()) &&
                                      (cachedStored || _metrics.Device() == _reconstruction.Device()),
                                  "volume sampling geometry/activity or placement differs from reconstruction");
        }
        /// Admit a borrowed source sampler only against its original numerical
        /// domain, placed rule request and integration order.
        void ValidateFor(const FiniteVolumePlan &metrics, int order) const
        {
            Validate();
            metrics.Validate();
            DNDS_check_throw_info(order == _order && metrics.Device() == _metrics.Device() &&
                                      metrics.SameNumericalDomain(_metrics),
                                  "volume sampling differs from the requested numerical domain, order or placement");
            const auto &before = _metrics.VolumeQuadrature(_order), &after = metrics.VolumeQuadrature(order);
            DNDS_check_throw_info(before.FullLocal() == after.FullLocal() && before.HasCoordinates() == after.HasCoordinates() &&
                                      before.HasWeights() == after.HasWeights(),
                                  "volume sampling differs from the requested point layout");
        }
        int CachedDerivativeNumber() const { return _cachedDerivatives; }
        CellPolynomialSamplingRead AcquireRead(Runtime::ExecutionContext context = {}) const;
        Math::TaylorBasisParameters BasisParameters() const
        {
            return Math::TaylorBasis(_metrics.Dimension(), _reconstruction.Settings().maxOrder).KernelParameters();
        }
        const Runtime::Array<real> &PointStorage() const
        {
            RequireStored();
            return _cachedDerivatives ? _empty : _metrics.VolumeQuadrature(_order).Points();
        }
        const Runtime::Array<real> &BasisStorage() const
        {
            RequireStored();
            return _basis;
        }
        const Runtime::Array<real> &MomentStorage() const
        {
            RequireStored();
            return _cachedDerivatives ? _empty : _reconstruction.SamplingMoments();
        }
        const Runtime::Array<real> &CellCenterStorage() const
        {
            RequireStored();
            return _cachedDerivatives ? _empty : _metrics.CellCenters();
        }
        const Runtime::Array<real> &CellScaleStorage() const
        {
            RequireStored();
            return _cachedDerivatives ? _empty : _metrics.CellScales();
        }
    };
}
