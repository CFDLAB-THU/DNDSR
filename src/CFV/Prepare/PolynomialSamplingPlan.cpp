#include "CFV/Plans/PolynomialSamplingPlan.hpp"
#include "CFV/Detail/ReconstructionData.hpp"
#include "CFV/Detail/CartesianBasisRead.hpp"
#include "DNDS/Core/OMP.hpp"

namespace DNDS::CFV
{
    namespace R = Runtime;
    std::shared_ptr<const Detail::CartesianBasisPublication> SamplingPlacementMemo::Place(const CartesianPublication &source)
    {
        source->Validate();
        for (const auto &entry : _cartesian)
            if (entry.first == source)
                return entry.second;
        auto placed = source->Placed(_device, _context);
        _cartesian.emplace_back(source, placed);
        return placed;
    }
    PolynomialSamplingPlan::PolynomialSamplingPlan(VariationalReconstructionPlan reconstruction,
                                                   const R::Array<index> &cells, const R::Array<real> &points, bool cacheDerivatives,
                                                   R::ExecutionContext sourceContext)
        : PolynomialSamplingPlan(reconstruction.Metrics(), reconstruction, cells, points, cacheDerivatives, sourceContext) {}
    PolynomialSamplingPlan::PolynomialSamplingPlan(FiniteVolumePlan metrics, VariationalReconstructionPlan reconstruction,
                                                   const R::Array<index> &cells, const R::Array<real> &points, bool cacheDerivatives,
                                                   R::ExecutionContext sourceContext)
        : PolynomialSamplingPlan(metrics, reconstruction, cells, points, cacheDerivatives, sourceContext, std::nullopt) {}
#if DNDS_CFV_LOCAL_IDX_WIDTH == 32
    PolynomialSamplingPlan::PolynomialSamplingPlan(FiniteVolumePlan metrics, VariationalReconstructionPlan reconstruction,
                                                   const R::Array<LocalIndex> &cells, const R::Array<real> &points, bool cacheDerivatives,
                                                   R::ExecutionContext sourceContext)
        : PolynomialSamplingPlan(metrics, reconstruction, cells, points, cacheDerivatives, sourceContext, std::nullopt) {}
#endif
    template <class CellIndex>
    PolynomialSamplingPlan::PolynomialSamplingPlan(FiniteVolumePlan metrics, VariationalReconstructionPlan reconstruction,
                                                   const R::Array<CellIndex> &cells, const R::Array<real> &points, bool cacheDerivatives,
                                                   R::ExecutionContext sourceContext, std::optional<SharedBasisInput> sharedBasis)
        : _cellSpace(metrics.Cells()), _space(metrics.Space()),
          _basisRows(R::RowLayout::Dense(0, 1)), _outputRows(R::RowLayout::Dense(0, 1)),
          _points(R::RowLayout::Dense(0, 3)), _empty(R::RowLayout::Dense(0, 0)),
          _dimension(metrics.Dimension()), _degree(reconstruction.Settings().maxOrder),
          _modes(reconstruction.NRecDOF()), _maximumDerivative(cacheDerivatives ? _modes : 0)
    {
        DNDS_check_throw_info(reconstruction.Space().Same(metrics.Space()) &&
                                  (reconstruction.Device() == R::Device::Host() || sourceContext.device == reconstruction.Device()) &&
                                  (metrics.Device() == R::Device::Host() || sourceContext.device == metrics.Device()),
                              "sampling setup needs matching metric space and source context");
        auto geometry = metrics.AcquireRead(metrics.Device() == R::Device::Host() ? R::ExecutionContext::Host() : sourceContext);
        DNDS_check_throw_info(cells.GetDevice() == R::Device::Host() && points.GetDevice() == R::Device::Host() &&
                                  cells.Layout().Kind() == R::RowLayoutKind::Table && cells.Layout().Width() == 1 &&
                                  points.Layout().Kind() == R::RowLayoutKind::Table && points.Layout().Width() == 3 &&
                                  cells.RowCount() == points.RowCount(),
                              "polynomial sampling input shape/placement mismatch");
        if (metrics.IsCartesian())
        {
            DNDS_check_throw_info(!sharedBasis, "Cartesian sampling uses arithmetic point evaluation, not a shared face-basis table");
            _backend = Detail::CaptureCartesianBasis(metrics, reconstruction._data, sourceContext);
            // Query IDs are copied at setup and cannot change afterward. The
            // captured publication has host geometry even for resident input
            // plans, so reject solid donors before publishing any sampler.
            auto hostBasis = std::get<CartesianPublication>(_backend)->AcquireRead(R::ExecutionContext::Host());
            Geom::GeometryRows<uint8_t, 1> active;
            hostBasis.VisitTyped([&](const auto &basis)
                                 { active = basis.active; });
            IndexBounds::Add<LocalIndex>(_cellSpace.NumOwned(), _cellSpace.NumGhost(), "CFV sampling cells");
            _cells = R::Array<LocalIndex>(R::RowLayout::Dense(cells.RowCount(), 1));
            _points = R::Array<real>(R::RowLayout::Dense(points.RowCount(), 3));
            const auto cellRead = cells.Read();
            const auto pointRead = points.Read();
            const auto ids = cellRead.template View<R::FixedRows<1>>();
            const auto positions = pointRead.View<R::FixedRows<3>>();
            for (index query = 0; query < cells.RowCount() && !_needsGhost; ++query)
                _needsGhost = ids(query, 0) >= _cellSpace.NumOwned();
            {
                auto cellWrite = _cells.Write();
                auto pointWrite = _points.Write();
                const auto cellsOut = cellWrite.View<R::FixedRows<1, 1>>();
                const auto pointsOut = pointWrite.View<R::FixedRows<3, 3>>();
                OMP::ForSetupRows(0, cells.RowCount(), [&](index query)
                                  {
                    const index cell = ids(query, 0);
                    DNDS_check_throw_info(cell >= 0 && cell < _cellSpace.NumLocal(), "sampling cell outside local Cartesian cells");
                    DNDS_check_throw_info(active(cell, 0) != 0, "polynomial sampling donor is a Cartesian solid hole");
                    cellsOut(query, 0) = cell;
                    for (int d = 0; d < 3; ++d)
                    {
                        DNDS_check_throw_info(std::isfinite(positions(query, d)), "non-finite Cartesian sampling point");
                        pointsOut(query, d) = positions(query, d);
                    } });
            }
            NameOwnedBuffers();
            FreezeBasis();
            Validate();
            return;
        }
        Unstructured().mesh = metrics._data->Unstructured().mesh;
        Unstructured().stamp = metrics._data->Unstructured().stamp;
        Validate();
        const Math::TaylorBasis polynomial(_dimension, _degree);
        const int cacheOrder = cacheDerivatives ? reconstruction.Settings().cacheDiffBaseOrder : 0;
        _cachedDerivatives = sharedBasis ? sharedBasis->derivatives : reconstruction.Settings().cacheDiffBase ? polynomial.DerivativeNumber(cacheOrder)
                                                                                                              : 0;
        Unstructured().ownsBasis = !sharedBasis;
        DNDS_check_throw_info(_cachedDerivatives >= 0 && _cachedDerivatives <= _modes + 1,
                              "sampling cache derivative count outside polynomial space");
        const bool direct = _cachedDerivatives <= _maximumDerivative;
        const bool needsGeometry = direct || (_cachedDerivatives && Unstructured().ownsBasis);
        std::optional<R::Array<real>> hostMoments, hostCent, hostScale;
        if (needsGeometry)
        {
            const auto &sourceMoments = reconstruction.SamplingMoments();
            hostMoments.emplace(sourceMoments.GetDevice() == R::Device::Host() ? sourceMoments : sourceMoments.To(R::Device::Host(), sourceContext));
            hostCent.emplace(metrics.Device() == R::Device::Host() ? metrics._data->Unstructured().cellCent : metrics._data->Unstructured().cellCent.To(R::Device::Host(), sourceContext));
            hostScale.emplace(metrics.Device() == R::Device::Host() ? metrics._data->Unstructured().cellScale : metrics._data->Unstructured().cellScale.To(R::Device::Host(), sourceContext));
        }
        IndexBounds::Add<LocalIndex>(_cellSpace.NumOwned(), _cellSpace.NumGhost(), "CFV sampling cells");
        _cells = R::Array<LocalIndex>(R::RowLayout::Dense(cells.RowCount(), 1));
        if (sharedBasis)
        {
            const auto &source = sharedBasis->basis;
            const auto &rows = sharedBasis->rows;
            DNDS_check_throw_info(source.GetDevice() == R::Device::Host() && source.Layout().Kind() == R::RowLayoutKind::Table &&
                                      rows.GetDevice() == R::Device::Host() && rows.Layout().Kind() == R::RowLayoutKind::Table &&
                                      rows.Layout().Width() == 1 && (rows.RowCount() == 0 || rows.RowCount() == cells.RowCount()) &&
                                      (!_cachedDerivatives || source.Layout().Width() == _modes * _cachedDerivatives),
                                  "shared sampling basis/map shape or placement mismatch");
            if (_cachedDerivatives)
            {
                IndexBounds::Cast<LocalIndex>(source.RowCount(), "CFV sampling basis rows");
                Unstructured().basis = source;
                const auto read = rows.Read();
                const auto map = read.View<R::FixedRows<1>>();
                OMP::ForSetupRows(0, cells.RowCount(), [&](index iPoint)
                                  {
                    const index row = rows.RowCount() ? map(iPoint, 0) : iPoint;
                    DNDS_check_throw_info(row >= 0 && row < source.RowCount(), "shared sampling basis row outside cache"); });
                if (rows.RowCount())
                {
                    _basisRows = R::Array<LocalIndex>(R::RowLayout::Dense(rows.RowCount(), 1));
                    auto write = _basisRows.Write();
                    const auto snapshot = write.View<R::FixedRows<1>>();
                    OMP::ForRows(0, rows.RowCount(), [&](index iPoint)
                                 { snapshot(iPoint, 0) = map(iPoint, 0); });
                }
            }
        }
        else if (_cachedDerivatives)
            Unstructured().basis = R::Array<real>(R::RowLayout::Dense(cells.RowCount(), _modes * _cachedDerivatives));
        if (direct)
        {
            _points = R::Array<real>(R::RowLayout::Dense(cells.RowCount(), 3));
            Unstructured().moments = *hostMoments;
            Unstructured().cellCent = *hostCent;
            Unstructured().cellScale = *hostScale;
        }
        const auto cellRead = cells.Read();
        const auto pointRead = points.Read();
        const auto ids = cellRead.template View<R::FixedRows<1>>();
        const auto inputPoints = pointRead.View<R::FixedRows<3>>();
        // The boolean publication is controller work; all validation and
        // polynomial fill runs in independent rows below. No shared OR race.
        for (index iPoint = 0; iPoint < ids.RowCount() && !_needsGhost; ++iPoint)
            _needsGhost = ids(iPoint, 0) >= _cellSpace.NumOwned();
        {
            auto cellWrite = _cells.Write();
            auto pointWrite = _points.Write();
            std::optional<R::Array<real>::WriteLease> basisWrite;
            if (Unstructured().ownsBasis)
                basisWrite.emplace(Unstructured().basis.Write());
            const auto snapshot = cellWrite.View<R::FixedRows<1>>();
            const auto positions = pointWrite.View<R::FixedRows<3>>();
            const auto cached = basisWrite ? basisWrite->View<R::TableRows>() : R::ArrayView<real, R::AccessBoundsChecks, R::TableRows>{};
            std::optional<R::Array<real>::ReadLease> momentRead, centReadGeometry, scaleReadGeometry;
            R::ArrayView<const real, R::AccessBoundsChecks, R::TableRows> moments{};
            FiniteVolumeHostView geom;
            if (_cachedDerivatives && Unstructured().ownsBasis)
            {
                momentRead.emplace(hostMoments->Read());
                moments = momentRead->View<R::TableRows>();
                centReadGeometry.emplace(hostCent->Read());
                scaleReadGeometry.emplace(hostScale->Read());
                geom.cellCent = centReadGeometry->View<R::FixedRows<3>, false>();
                geom.cellScale = scaleReadGeometry->View<R::FixedRows<1>, false>();
            }
            OMP::ForSetupRows(0, ids.RowCount(), [&](index iPoint)
                              {
            const index iCell = ids(iPoint, 0);
            DNDS_check_throw_info(iCell >= 0 && iCell < _cellSpace.NumLocal() &&
                                      std::isfinite(inputPoints(iPoint, 0)) && std::isfinite(inputPoints(iPoint, 1)) && std::isfinite(inputPoints(iPoint, 2)),
                                  "invalid sampling cell or point");
            snapshot(iPoint, 0) = iCell;
            const Geom::tPoint point{inputPoints(iPoint, 0), inputPoints(iPoint, 1), inputPoints(iPoint, 2)};
            if (direct)
                for (int d = 0; d < 3; ++d)
                    positions(iPoint, d) = point[d];
            if (_cachedDerivatives && Unstructured().ownsBasis)
            {
                Math::SmallMatrix full;
                polynomial.Reconstruction(full, point, geom.GetCellCent(iCell), geom.GetCellScale(iCell), moments[iCell], cacheOrder);
                Eigen::Map<Eigen::MatrixXd>(cached[iPoint].data(), _cachedDerivatives, _modes) = full;
            } });
        }
        NameOwnedBuffers();
        FreezeBasis();
    }
    PolynomialSamplingPlan PolynomialSamplingPlan::FromSharedBasis(
        FiniteVolumePlan metrics, VariationalReconstructionPlan reconstruction,
        const R::Array<index> &cells, const R::Array<real> &points,
        const R::Array<real> &basis, const R::Array<index> &rows,
        int derivatives, bool cacheDerivatives, R::ExecutionContext sourceContext)
    {
        return PolynomialSamplingPlan(metrics, reconstruction, cells, points, cacheDerivatives,
                                      sourceContext, SharedBasisInput{basis, rows, derivatives});
    }

    void PolynomialSamplingPlan::Validate() const
    {
        _cellSpace.Validate();
        if (IsCartesian())
        {
            const auto &publication = std::get<CartesianPublication>(_backend);
            DNDS_check_throw_info(publication && publication->metrics.Space().Same(_space) &&
                                      publication->Device() == Device(),
                                  "Cartesian sampling publication identity or placement mismatch");
            DNDS_check_throw_info(_cartesianPointsState.Matches(_points),
                                  "immutable Cartesian sampling points were mutated through an alias; rebuild the publication");
            publication->Validate();
            return;
        }
        DNDS_check_throw_info(Unstructured().mesh && Unstructured().stamp.Valid(), "polynomial sampling geometry or numbering changed");
        if (Unstructured().frozen)
            DNDS_check_throw_info(Unstructured().basisState.Matches(Unstructured().basis) && Unstructured().momentsState.Matches(Unstructured().moments) &&
                                      Unstructured().cellCentState.Matches(Unstructured().cellCent) && Unstructured().cellScaleState.Matches(Unstructured().cellScale),
                                  "immutable sampling basis or normalization was mutated through an alias; rebuild the publication");
    }
    void PolynomialSamplingPlan::FreezeBasis()
    {
        if (IsCartesian())
        {
            _cartesianPointsState.Capture(_points);
            return;
        }
        Unstructured().basisState.Capture(Unstructured().basis);
        Unstructured().momentsState.Capture(Unstructured().moments);
        Unstructured().cellCentState.Capture(Unstructured().cellCent);
        Unstructured().cellScaleState.Capture(Unstructured().cellScale);
        Unstructured().frozen = true;
    }
    void PolynomialSamplingPlan::ValidateField(const FVField &field, index width) const
    {
        Validate();
        field.Validate();
        DNDS_check_throw_info(field.Space().Same(_space) && index(field.Width()) == width && field.Device() == Device(),
                              "sampling field shape, row space or placement mismatch");
    }
    PolynomialSamplingPlan PolynomialSamplingPlan::Placed(R::Device device, R::ExecutionContext context) const
    {
        SamplingPlacementMemo memo(device, context);
        return Placed(memo);
    }
    PolynomialSamplingPlan PolynomialSamplingPlan::Placed(SamplingPlacementMemo &memo) const
    {
        Validate();
        auto result = *this;
        result._cells = memo.Place(_cells);
        result._basisRows = memo.Place(_basisRows);
        result._outputRows = memo.Place(_outputRows);
        result._points = memo.Place(_points);
        if (IsCartesian())
            result._backend = memo.Place(std::get<CartesianPublication>(_backend));
        else
        {
            result.Unstructured().basis = memo.Place(Unstructured().basis);
            result.Unstructured().moments = memo.Place(Unstructured().moments);
            result.Unstructured().cellCent = memo.Place(Unstructured().cellCent);
            result.Unstructured().cellScale = memo.Place(Unstructured().cellScale);
        }
        result._empty = memo.Place(_empty);
        result.NameOwnedBuffers();
        result.FreezeBasis();
        result.Validate();
        return result;
    }
}
