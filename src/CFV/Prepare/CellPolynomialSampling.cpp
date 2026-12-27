#include "CFV/Plans/CellPolynomialSampling.hpp"
#include "DNDS/Core/OMP.hpp"
#include "CFV/Transition/DerivedDataTransfer.hpp"
#include "CFV/Detail/ParentColumns.hpp"
#include "Geom/Quadratures/Quadrature.hpp"

namespace DNDS::CFV
{
    CellPolynomialSampling::CellPolynomialSampling(FiniteVolumePlan metrics, VariationalReconstructionPlan reconstruction, int order, int derivativeOrder,
                                                   OptionalRef<const CellPolynomialSampling> source, OptionalRef<DerivedDataTransfer> transfer, OptionalRef<Detail::ParentColumns> columns)
        : _metrics(std::move(metrics)), _reconstruction(std::move(reconstruction)), _order(order), _cachedDerivatives(0)
    {
        namespace R = Runtime;
        Validate();
        DNDS_check_throw_info(_metrics.Device() == R::Device::Host(), "prepare cell polynomial sampling on the host, then place it");
        const auto &settings = _reconstruction.Settings();
        DNDS_check_throw_info(order >= 1 && order <= Geom::Elem::INT_ORDER_MAX &&
                                  derivativeOrder >= 0 && derivativeOrder <= settings.maxOrder,
                              "invalid cell sampling quadrature or derivative order");
        const Math::TaylorBasis polynomial(_metrics.Dimension(), settings.maxOrder);
        _derivatives = polynomial.DerivativeNumber(derivativeOrder);
        const auto &rule = _metrics.VolumeQuadrature(order);
        if (_metrics.IsCartesian())
        {
            DNDS_check_throw_info(rule.IsArithmetic(), "Cartesian volume sampling requires an arithmetic rule");
            // Read the rule directly, even on a rank with no local cells.
            // A sampler may request a different order from the face rule.
            _cachedDerivatives = polynomial.Size();
            const auto quadrature = _metrics.AcquireVolumeQuadratureRead(order);
            const auto basis = _reconstruction.AcquireBasisRead();
            quadrature.VisitTyped([&](const auto &volume)
                                  {
                using Volume = std::decay_t<decltype(volume)>;
                if constexpr (!std::is_same_v<Volume, StoredCellQuadratureView>)
                {
                    constexpr int dim = std::is_same_v<Volume, CartesianCellQuadratureView<2>> ? 2 : 3;
                    const auto &points = volume.rule;
                    _basis = R::Array<real>(R::RowLayout::Dense(points.RowCount(), polynomial.Size() * (polynomial.Size() - 1)));
                    auto write = _basis.Write();
                    const auto rows = write.View<R::TableRows>();
                    basis.VisitTyped([&](const auto &view)
                    {
                        if constexpr (std::is_same_v<std::decay_t<decltype(view)>, CartesianPointBasisView<dim>>)
                            for (index q = 0; q < points.RowCount(); ++q)
                                view.parameters(0, 0).FillReferenceRow(rows[q].data(), {points(q, 0), points(q, 1), points(q, 2)});
                        else DNDS_check_throw_info(false, "Cartesian volume rule and basis dimension differ");
                    });
                } });
            _basis.SetName("CFV/Cartesian/referenceVolumeBasis", DNDS_ALLOCATION_SITE());
            return;
        }
        // A partial cache would require direct geometry as well. Volume source
        // and PP consume a fixed derivative order: either retain that complete
        // cache or evaluate all requested derivatives directly.
        if (!settings.cacheDiffBase || settings.cacheDiffBaseOrder < derivativeOrder)
        {
            DNDS_check_throw_info(rule.HasCoordinates(), "uncached stored volume sampling requires requested coordinates");
            return;
        }
        _cachedDerivatives = polynomial.DerivativeNumber(derivativeOrder);
        const auto offsetRead = rule.Offsets().Read();
        const auto pointRead = rule.Points().Read();
        const auto offsets = offsetRead.View<R::FixedRows<1>>();
        const auto points = pointRead.View<R::FixedRows<3>>();
        const auto geometry = _metrics.AcquireRead();
        const auto metric = geometry.HostView();
        const auto momentRead = _reconstruction.SamplingMoments().Read();
        const auto moments = momentRead.View<R::TableRows>();
        _basis = R::Array<real>(R::RowLayout::Dense(offsets(_metrics.NumCell(), 0),
                                                    index(_reconstruction.NRecDOF()) * _cachedDerivatives));
        _basis.SetName("CFV/sampling/volumeQ" + std::to_string(order) + "/basis", DNDS_ALLOCATION_SITE());
        if (source)
        {
            DNDS_check_throw_info(transfer && source->_order == order && source->_cachedDerivatives == _cachedDerivatives &&
                                      source->_reconstruction.NRecDOF() == _reconstruction.NRecDOF(),
                                  "volume basis migration changed its polynomial or quadrature rule");
            const auto &offsetsBefore = source->_metrics.VolumeQuadrature(order).Offsets();
            if (columns)
                columns->AddChildren(source->_basis, _basis, _basis.Layout().Width(), offsetsBefore, rule.Offsets());
            else
            {
                const auto old = offsetsBefore.To(R::Device::Host());
                const auto read = old.Read();
                std::vector<index> prefix(size_t(source->_metrics.NumCell()) + 1);
                for (index i = 0; i < index(prefix.size()); ++i)
                    prefix[i] = read.View()(i, 0);
                const auto &route = transfer->CellChildren("FV/volumeQ" + std::to_string(order), std::move(prefix));
                route.Copy(source->_basis, _basis, _basis.Layout().Width());
            }
            transfer->Record("CFV/sampling/volumeBasis", IndexBounds::Multiply<uint64_t>(_basis.RowCount(), IndexBounds::Multiply<uint64_t>(_basis.Layout().Width(), sizeof(real), "volume basis row bytes"), "volume basis bytes"), true);
            return;
        }
        const auto meshRead = _metrics.AcquireMeshRead();
        const auto mesh = meshRead.HostView();
        auto write = _basis.Write();
        const auto values = write.View<R::TableRows>();
        OMP::ForSetupRows(0, _metrics.NumCell(), [&](index cell)
                          {
            Math::SmallMatrix basis;
            Geom::tSmallCoords coordinates;
            if (!points.RowCount()) mesh.GetCoordsOnCell(cell, coordinates);
            const auto element = mesh.GetCellElement(cell);
            for (index q = offsets(cell, 0); q < offsets(cell + 1, 0); ++q)
            {
                const Geom::tPoint point = points.RowCount() ? Geom::tPoint{points(q, 0), points(q, 1), points(q, 2)} :
                    Geom::Elem::PPhysicsCoordD01Nj(coordinates, Geom::Elem::GetCachedShapeAtQuadrature(element.type, order, int(q - offsets(cell, 0))));
                polynomial.Reconstruction(basis, point,
                                          metric.GetCellCent(cell), metric.GetCellScale(cell), moments[cell], derivativeOrder);
                for (int mode = 0; mode < _reconstruction.NRecDOF(); ++mode)
                    for (int d = 0; d < _cachedDerivatives; ++d)
                        values(q, mode * _cachedDerivatives + d) = basis(d, mode);
            } });
        _basis.SetName("CFV/sampling/volumeQ" + std::to_string(order) + "/basis", DNDS_ALLOCATION_SITE());
    }
    CellPolynomialSampling CellPolynomialSampling::Placed(FiniteVolumePlan metrics, VariationalReconstructionPlan reconstruction, Runtime::ExecutionContext context) const
    {
        Validate();
        const bool cachedStored = !_metrics.IsCartesian() && _cachedDerivatives > 0;
        DNDS_check_throw_info(metrics.SameNumericalDomain(_metrics) &&
                                  metrics.SameNumericalDomain(reconstruction.MigrationMetrics()) &&
                                  (cachedStored || metrics.Device() == reconstruction.Device()) &&
                                  context.device == (metrics.Device() == Runtime::Device::Host() ? _metrics.Device() : metrics.Device()) &&
                                  reconstruction.NRecDOF() == _reconstruction.NRecDOF() &&
                                  reconstruction.Settings().maxOrder == _reconstruction.Settings().maxOrder,
                              "volume sampling placement changed numerical domain, degree or execution context");
        const auto &before = _metrics.VolumeQuadrature(_order), &after = metrics.VolumeQuadrature(_order);
        DNDS_check_throw_info(before.FullLocal() == after.FullLocal() && before.HasCoordinates() == after.HasCoordinates() &&
                                  before.HasWeights() == after.HasWeights(),
                              "volume sampling placement changed its rule request");
        auto result = *this;
        result._metrics = std::move(metrics);
        result._reconstruction = std::move(reconstruction);
        result._basis = _basis.To(result._metrics.Device(), context);
        result._empty = _empty.To(result._metrics.Device(), context);
        result._basis.SetName(result._metrics.IsCartesian() ? "CFV/Cartesian/referenceVolumeBasis" : "CFV/sampling/volumeQ" + std::to_string(_order) + "/basis", DNDS_ALLOCATION_SITE());
        result.Validate();
        return result;
    }

    namespace Detail
    {
        struct CellPolynomialSamplingReadData
        {
            CellQuadratureRead quadrature;
            std::optional<ReconstructionBasisRead> basis;
            Runtime::Array<real>::ReadLease cached;
            Runtime::ExecutionContext context;
            Runtime::Completion completion;
            bool completed = false;
            CellPolynomialSamplingReadData(CellQuadratureRead rule, Runtime::Array<real>::ReadLease cache, Runtime::ExecutionContext execution)
                : quadrature(std::move(rule)), cached(std::move(cache)), context(execution) {}
            void Complete(Runtime::Completion ready)
            {
                DNDS_check_throw_info(!completed && ready.Matches(context), "cell sampling completion context mismatch or already attached");
                completion = std::move(ready);
                completed = true;
                quadrature.Complete(completion);
                if (basis)
                    basis->Complete(completion);
                cached.Complete(completion);
            }
            void Wait()
            {
                if (!completed)
                    Complete(Runtime::Completion::Record(context));
                completion.Wait();
            }
            ~CellPolynomialSamplingReadData()
            {
                try
                {
                    Wait();
                }
                catch (...)
                {
                }
            }
        };
    }
    CellPolynomialSamplingRead::CellPolynomialSamplingRead(const CellPolynomialSampling &source, Runtime::ExecutionContext context)
        : _source(std::make_shared<Detail::CellPolynomialSamplingReadData>(
              source._metrics.AcquireVolumeQuadratureRead(source._order, context), source._basis.Read(context), context))
    {
        if (source._metrics.IsCartesian() || !source._cachedDerivatives)
            _source->basis.emplace(source._reconstruction.AcquireBasisRead(context));
        _source->quadrature.VisitTyped([&](const auto &quadrature)
                                       {
            using Quadrature = std::decay_t<decltype(quadrature)>;
            if constexpr (std::is_same_v<Quadrature, StoredCellQuadratureView>)
            {
                StoredCellPolynomialSamplingView view;
                view.quadrature = quadrature;
                if (source._cachedDerivatives)
                    view.quadrature.layout = StoredPrefixQuadratureView<>::Create(quadrature.layout.Offsets(),
                        source._metrics.NumCell() + 1, context.device);
                view.cached = _source->cached.View<Runtime::TableRows, false>();
                view.cachedDerivatives = source._cachedDerivatives;
                view.modes = source._reconstruction.NRecDOF();
                view.derivatives = source._derivatives;
                if (_source->basis)
                    _source->basis->VisitTyped([&](const auto &basis)
                    {
                        if constexpr (std::is_same_v<std::decay_t<decltype(basis)>, ReconstructionPointBasisView>) view.basis = basis;
                        else DNDS_check_throw_info(false, "stored volume sampling has a Cartesian basis");
                    });
                view.ValidateDevice(context.device);
                _view = view;
            }
            else
            {
                constexpr int dim = std::is_same_v<Quadrature, CartesianCellQuadratureView<2>> ? 2 : 3;
                _source->basis->VisitTyped([&](const auto &basis)
                {
                    if constexpr (std::is_same_v<std::decay_t<decltype(basis)>, CartesianPointBasisView<dim>>)
                    {
                        CartesianCellPolynomialSamplingView<dim> view{quadrature, basis.parameters,
                            _source->cached.View<Runtime::TableRows, false>(), source._reconstruction.NRecDOF(), source._derivatives};
                        view.ValidateDevice(context.device);
                        _view = view;
                    }
                    else DNDS_check_throw_info(false, "arithmetic volume sampling basis dimension differs");
                });
            } });
    }
    void CellPolynomialSamplingRead::CheckReadable() const
    {
        DNDS_check_throw_info(_source && !_source->completed, "cell polynomial sampling read was moved or sealed");
    }
    void CellPolynomialSamplingRead::Complete(Runtime::Completion completion)
    {
        CheckReadable();
        _source->Complete(std::move(completion));
    }
    void CellPolynomialSamplingRead::Wait()
    {
        if (_source)
            _source->Wait();
    }
    CellPolynomialSamplingRead CellPolynomialSampling::AcquireRead(Runtime::ExecutionContext context) const
    {
        Validate();
        DNDS_check_throw_info(context.device == _metrics.Device(), "cell sampling read requires its existing placement");
        return CellPolynomialSamplingRead(*this, context);
    }
}
