#include "Cauchy/Discretization/CPU/FiniteVolumeStateKernels.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "DNDS/Core/OMP.hpp"
namespace DNDS::Cauchy::CPU
{
    namespace
    {
        NumericalResult<FlowState> CellAverage(const Geom::UnstructuredMeshView &mesh, index iCell, const FlowProfileSettings &profile,
                                               const FlowState &primitive, const PerfectGas &gas, real time, const RigidFrame &frame) noexcept
        {
            if (profile.kind == "constant")
                return frame.LocalState(gas.Conservative(primitive));
            Geom::tSmallCoords coords;
            mesh.GetCoordsOnCell(iCell, coords);
            const auto element = mesh.GetCellElement(iCell);
            constexpr int order = Geom::Elem::INT_ORDER_MAX;
            Geom::Elem::Quadrature quadrature(element, order);
            FlowState average{};
            real volume = 0;
            for (int iQ = 0; iQ < quadrature.GetNumPoints(); ++iQ)
            {
                const auto &shape = Geom::Elem::GetCachedShapeAtQuadrature(element.type, order, iQ);
                const Geom::tPoint point = Geom::Elem::PPhysicsCoordD01Nj(coords, shape);
                const real weight = Geom::Elem::CellJacobianDet(mesh.Dimension(), coords, shape) * quadrature.GetWeight(iQ);
                const auto valueResult = TryProfileValue(profile, primitive, gas, frame.WorldPoint({point[0], point[1], point[2]}), time);
                if (!valueResult)
                    return valueResult.status.At(iCell, iQ);
                const auto value = frame.LocalState(valueResult.value);
                for (int j = 0; j < 5; ++j)
                    average[j] += weight * value[j];
                volume += weight;
            }
            for (auto &value : average)
                value /= volume;
            return average;
        }
        template <class Quadrature>
        NumericalResult<FlowState> CellAverage(const Quadrature &quadrature, index cell, const FlowProfileSettings &profile,
                                               const FlowState &primitive, const PerfectGas &gas, real time, const RigidFrame &frame) noexcept
        {
            if (profile.kind == "constant")
                return frame.LocalState(gas.Conservative(primitive));
            FlowState average{};
            real volume = 0;
            for (index q = quadrature.Begin(cell); q < quadrature.End(cell); ++q)
            {
                const auto point = quadrature.GetPoint(q);
                const real weight = quadrature.GetWeight(q);
                if (!(std::isfinite(weight) && weight > 0))
                    return NumericalStatus{NumericalError::InvalidState, 4, cell, q};
                const auto value = TryProfileValue(profile, primitive, gas, frame.WorldPoint({point[0], point[1], point[2]}), time);
                if (!value)
                    return value.status.At(cell, q);
                const auto local = frame.LocalState(value.value);
                for (int j = 0; j < 5; ++j)
                    average[j] += weight * local[j];
                volume += weight;
            }
            if (!(std::isfinite(volume) && volume > 0))
                return NumericalStatus{NumericalError::InvalidState, 5, cell};
            for (auto &value : average)
                value /= volume;
            return average;
        }
    }

    NumericalStatus InitializeFlowProfile(Geom::UnstructuredMeshView mesh, EquationBlockArrayView<real> flow,
                                          const FlowProfileSettings &profile, const FlowState &primitive, const PerfectGas &gas, const RigidFrame &frame) noexcept
    {
        return OMP::ForRowsStatus(0, flow.RowCount(), [&](index iCell) -> NumericalStatus
                                  {
            const auto average = CellAverage(mesh, iCell, profile, primitive, gas, 0, frame);
            if (!average)
                return average.status;
            for (int j = 0; j < 5; ++j)
                flow(iCell, j) = average.value[j];
            return {}; });
    }
    template <class Quadrature>
    NumericalStatus InitializeFlowProfile(Quadrature quadrature, EquationBlockArrayView<real> flow,
                                          const FlowProfileSettings &profile, const FlowState &primitive, const PerfectGas &gas, const RigidFrame &frame) noexcept
    {
        const auto baseline = frame.LocalState(gas.Conservative(primitive));
        if (!gas.Admissible(baseline))
            return {NumericalError::InvalidState, 1, -1};
        return OMP::ForRowsStatus(0, flow.RowCount(), [&](index cell) -> NumericalStatus
                                  {
            auto value = baseline;
            if (quadrature.IsActive(cell))
            {
                const auto average = CellAverage(quadrature, cell, profile, primitive, gas, 0, frame);
                if (!average) return average.status;
                value = average.value;
            }
            for (int j = 0; j < 5; ++j) flow(cell, j) = value[j];
            return {}; });
    }
    template <class Quadrature, class Cells>
    NumericalResult<FlowErrorStatistics> MeasureFlowError(Quadrature mesh, Cells metric,
                                                          EquationBlockArrayView<const real> flow, const FlowProfileSettings &profile,
                                                          const FlowState &primitive, const PerfectGas &gas, real time, const RigidFrame &frame,
                                                          SpanView<NumericalResult<FlowErrorStatistics>> workers) noexcept
    {
        const auto accumulate = [&](index first, index end) -> NumericalResult<FlowErrorStatistics>
        {
            FlowErrorStatistics result;
            auto &errors = result.errors;
            auto &volume = result.volume;
            for (index iCell = first; iCell < end; ++iCell)
            {
                if (!metric.IsActive(iCell))
                    continue;
                const auto exact = CellAverage(mesh, iCell, profile, primitive, gas, time, frame);
                if (!exact)
                    return exact.status;
                const real weight = metric.GetCellVol(iCell);
                volume += weight;
                for (int j = 0; j < 5; ++j)
                {
                    const real error = std::abs(flow(iCell, j) - exact.value[j]);
                    if (!std::isfinite(error))
                        return NumericalStatus{NumericalError::InvalidState, 2, iCell};
                    errors[0][j] += weight * error;
                    errors[1][j] += weight * error * error;
                    errors[2][j] = std::max(errors[2][j], error);
                }
            }
            return result;
        };
        if (workers.empty())
            return accumulate(0, flow.RowCount());
        const index quotient = flow.RowCount() / workers.size(), remainder = flow.RowCount() % workers.size();
        OMP::ForRows(0, workers.size(), [&](index iWorker)
                     {
            const index first = iWorker * quotient + std::min(iWorker, remainder);
            workers[iWorker] = accumulate(first, first + quotient + (iWorker < remainder)); });
        if (!workers[0])
            return workers[0].status;
        auto result = workers[0].value;
        for (index iWorker = 1; iWorker < workers.size(); ++iWorker)
        {
            if (!workers[iWorker])
                return workers[iWorker].status;
            const auto &part = workers[iWorker].value;
            result.volume += part.volume;
            for (int j = 0; j < 5; ++j)
            {
                result.errors[0][j] += part.errors[0][j];
                result.errors[1][j] += part.errors[1][j];
                result.errors[2][j] = std::max(result.errors[2][j], part.errors[2][j]);
            }
        }
        return result;
    }
    NumericalResult<FlowErrorStatistics> MeasureFlowError(Geom::UnstructuredMeshView mesh, CFV::FiniteVolumeHostView metric,
                                                          EquationBlockArrayView<const real> flow, const FlowProfileSettings &profile,
                                                          const FlowState &primitive, const PerfectGas &gas, real time, const RigidFrame &frame,
                                                          SpanView<NumericalResult<FlowErrorStatistics>> workers) noexcept
    {
        return MeasureFlowError<Geom::UnstructuredMeshView, CFV::FiniteVolumeHostView>(mesh, metric, flow, profile, primitive, gas, time, frame, workers);
    }
    bool AdmissibleMeans(Algebra::DofComponentView<const real> values, AdmissibilityView bounds)
    {
        bool valid = true;
        const int threads = OMP::DistributedThreads();
#if defined(DNDS_USE_OMP) && defined(DNDS_DIST_MT_USE_OMP)
#    pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1) reduction(&& : valid)
#endif
        for (index iCell = 0; iCell < values.RowCount(); ++iCell)
            valid &= bounds.Admissible(ThermalAdmissibilityDetail::PointRow<decltype(values)>{values, iCell});
        return valid;
    }
    template <class Cells>
    NumericalResult<real> MinimumStableStep(Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows> sums,
                                            Cells metric, real cfl) noexcept
    {
        real dt = std::numeric_limits<real>::max();
        index firstInvalid = sums.RowCount();
        const int threads = OMP::DistributedThreads();
        // Minima and the first failing row are order-independent. Unlike an
        // FP sum this reduction introduces no scheduling-dependent rounding.
#if defined(DNDS_USE_OMP) && defined(DNDS_DIST_MT_USE_OMP)
#    pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1) reduction(min : dt, firstInvalid)
#endif
        for (index iCell = 0; iCell < sums.RowCount(); ++iCell)
        {
            if (!metric.IsActive(iCell))
                continue;
            const real radius = sums(iCell, 0);
            if (!(std::isfinite(radius) && radius > 0))
                firstInvalid = std::min(firstInvalid, iCell);
            else
                dt = std::min(dt, cfl * metric.GetCellVol(iCell) / radius);
        }
        if (firstInvalid != sums.RowCount())
            return NumericalStatus{NumericalError::InvalidState, 1, firstInvalid};
        return dt;
    }
    NumericalResult<real> MinimumStableStep(Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows> sums,
                                            CFV::FiniteVolumeHostView metric, real cfl) noexcept
    {
        return MinimumStableStep<CFV::FiniteVolumeHostView>(sums, metric, cfl);
    }
#define DNDS_INSTANTIATE_CELL_STATE(Cells) \
    template NumericalResult<real> MinimumStableStep(Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>, Cells, real) noexcept;
    DNDS_INSTANTIATE_CELL_STATE(CFV::StoredFiniteVolumeCellView)
    DNDS_INSTANTIATE_CELL_STATE(CFV::CartesianFiniteVolumeCellView<2>)
    DNDS_INSTANTIATE_CELL_STATE(CFV::CartesianFiniteVolumeCellView<3>)
#undef DNDS_INSTANTIATE_CELL_STATE
#define DNDS_INSTANTIATE_PROFILE(Quadrature, Cells)                                                                                                                                            \
    template NumericalStatus InitializeFlowProfile(Quadrature, EquationBlockArrayView<real>, const FlowProfileSettings &, const FlowState &, const PerfectGas &, const RigidFrame &) noexcept; \
    template NumericalResult<FlowErrorStatistics> MeasureFlowError(Quadrature, Cells, EquationBlockArrayView<const real>, const FlowProfileSettings &, const FlowState &, const PerfectGas &, real, const RigidFrame &, SpanView<NumericalResult<FlowErrorStatistics>>) noexcept;
    DNDS_INSTANTIATE_PROFILE(CFV::StoredCellQuadratureView, CFV::StoredFiniteVolumeCellView)
    DNDS_INSTANTIATE_PROFILE(CFV::CartesianCellQuadratureView<2>, CFV::CartesianFiniteVolumeCellView<2>)
    DNDS_INSTANTIATE_PROFILE(CFV::CartesianCellQuadratureView<3>, CFV::CartesianFiniteVolumeCellView<3>)
#undef DNDS_INSTANTIATE_PROFILE
}
