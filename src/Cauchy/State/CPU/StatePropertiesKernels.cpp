#include "Cauchy/State/CPU/StatePropertiesKernels.hpp"
#include "Cauchy/Discretization/CellKernelViews.hpp"
#include "DNDS/Core/OMP.hpp"
namespace DNDS::Cauchy::CPU
{
    template <class Cells>
    void MeasureStateBounds(Algebra::DofComponentView<const real> mean, Cells cells, SpanView<real> result, SpanView<real> scratch) noexcept
    {
        const index width = result.size(), rows = mean.RowCount();
        const index workers = scratch.size() / width;
        const real missing = -std::numeric_limits<real>::infinity();
        OMP::ForRows(0, workers, [&](index worker)
                     {
            const index start = worker * (rows / workers) + std::min(worker, rows % workers);
            const index end = start + rows / workers + (worker < rows % workers);
            auto bounds = scratch.Subspan(worker * width, width);
            std::fill(bounds.begin(), bounds.end(), missing);
            for (index iCell = start; iCell < end; ++iCell)
            {
                if (!cells.IsActive(iCell)) continue;
                for (index j = 0; j < width / 2; ++j)
                {
                    const auto value = mean(iCell, j);
                    bounds[2 * j] = std::fmax(bounds[2 * j], -value);
                    bounds[2 * j + 1] = std::fmax(bounds[2 * j + 1], value);
                }
            } });
        std::fill(result.begin(), result.end(), missing);
        for (index worker = 0; worker < workers; ++worker)
            for (index j = 0; j < width; ++j)
                result[j] = std::fmax(result[j], scratch[worker * width + j]);
    }

    void MeasureStateBounds(Algebra::DofComponentView<const real> mean, SpanView<real> result, SpanView<real> scratch) noexcept
    {
        MeasureStateBounds(mean, CellKernelDetail::SelectedRows{{}, mean.RowCount()}, result, scratch);
    }

    template <class Cells>
    NumericalStatus ValidateMeanState(EquationLayoutView<const real> layout, AdmissibilityView bounds, Cells cells) noexcept
    {
        return DispatchCPUEquationLayouts([&](auto values) -> NumericalStatus
                                          { return OMP::ForRowsStatus(0, values.RowCount(), [&](index iCell) -> NumericalStatus
                                                                      {
                if (!cells.IsActive(iCell)) return {};
                if (!bounds.Admissible(ThermalAdmissibilityDetail::PointRow<decltype(values)>{values, iCell}))
                    return {NumericalError::InvalidState, 1, iCell};
                return {}; }); }, layout);
    }
    NumericalStatus ValidateMeanState(EquationLayoutView<const real> layout, AdmissibilityView bounds,
                                      Runtime::ArrayView<const uint8_t, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> activeRows) noexcept
    {
        return ValidateMeanState(layout, bounds, CellKernelDetail::SelectedRows{activeRows, layout.View().RowCount()});
    }
    template <class Cells>
    NumericalStatus RefreshDerivedRows(EquationBlockArrayView<const real> rows, EquationBlockArrayView<const real> species,
                                       Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows> values,
                                       std::array<int, DerivedQuantityNumber> columns, bool useTemperatureGuess, PointEvaluator &evaluator,
                                       Cells cells, index firstCell, index begin, index end) noexcept
    {
        auto rhoY = evaluator.SpeciesInput();
        if (end < 0)
            end = values.RowCount();
        for (index iRow = begin; iRow < end; ++iRow)
        {
            if (!cells.IsActive(firstCell + iRow))
            {
                for (index j = 0; j < values.Width(); ++j)
                    values(iRow, j) = 0;
                continue;
            }
            FlowState point;
            for (int component = 0; component < 5; ++component)
                point[component] = rows(iRow, component);
            for (int k = 0; k < rhoY.nSpecies; ++k)
                rhoY[k] = species(iRow, k);
            const real temperatureGuess = useTemperatureGuess ? values(iRow, columns[int(DerivedQuantity::Temperature)]) : 0;
            const auto properties = TryEvaluateDerivedPoint(evaluator, point, rhoY, temperatureGuess);
            if (!properties)
                return properties.status.At(iRow);
            for (int quantity = 0; quantity < DerivedQuantityNumber; ++quantity)
                if (columns[quantity] >= 0)
                    values(iRow, columns[quantity]) = properties.value[quantity];
        }
        return {};
    }
    template <class Cells>
    NumericalStatus RefreshDerivedRows(EquationBlockArrayView<const real> flow, EquationBlockArrayView<const real> species,
                                       Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows> output,
                                       std::array<int, DerivedQuantityNumber> columns, bool guess, SpanView<StatePropertiesWorker> workers,
                                       Cells cells, index firstCell) noexcept
    {
        if (workers.empty())
            return {NumericalError::InvalidInput, 1, -1};
        return OMP::ForRowsStatus(0, workers.size(), [&](index part) -> NumericalStatus
                                  {
            const index begin = part * (output.RowCount() / workers.size()) + std::min(part, output.RowCount() % workers.size());
            const index end = begin + output.RowCount() / workers.size() + (part < output.RowCount() % workers.size());
            return RefreshDerivedRows(flow, species, output, columns, guess, workers[part].evaluator, cells, firstCell, begin, end); });
    }
    NumericalStatus RefreshDerivedRows(EquationBlockArrayView<const real> flow, EquationBlockArrayView<const real> species,
                                       Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows> output,
                                       std::array<int, DerivedQuantityNumber> columns, bool guess, PointEvaluator &worker,
                                       index begin, index end) noexcept
    {
        return RefreshDerivedRows(flow, species, output, columns, guess, worker,
                                  CellKernelDetail::SelectedRows{{}, output.RowCount()}, 0, begin, end);
    }
    NumericalStatus RefreshDerivedRows(EquationBlockArrayView<const real> flow, EquationBlockArrayView<const real> species,
                                       Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows> output,
                                       std::array<int, DerivedQuantityNumber> columns, bool guess, SpanView<StatePropertiesWorker> workers) noexcept
    {
        return RefreshDerivedRows(flow, species, output, columns, guess, workers,
                                  CellKernelDetail::SelectedRows{{}, output.RowCount()}, 0);
    }
#define DNDS_INSTANTIATE_DERIVED_ROWS(Cells)                                                                                                                                                                                                                                                                    \
    template NumericalStatus RefreshDerivedRows(EquationBlockArrayView<const real>, EquationBlockArrayView<const real>, Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>, std::array<int, DerivedQuantityNumber>, bool, PointEvaluator &, Cells, index, index, index) noexcept; \
    template NumericalStatus RefreshDerivedRows(EquationBlockArrayView<const real>, EquationBlockArrayView<const real>, Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>, std::array<int, DerivedQuantityNumber>, bool, SpanView<StatePropertiesWorker>, Cells, index) noexcept;
    DNDS_INSTANTIATE_DERIVED_ROWS(CFV::StoredFiniteVolumeCellView)
    DNDS_INSTANTIATE_DERIVED_ROWS(CFV::CartesianFiniteVolumeCellView<2>)
    DNDS_INSTANTIATE_DERIVED_ROWS(CFV::CartesianFiniteVolumeCellView<3>)
#undef DNDS_INSTANTIATE_DERIVED_ROWS
    template <class Cells>
    NumericalStatus AccumulateStateDiagnostics(EquationBlockReadView flow, std::optional<EquationBlockReadView> species,
                                               Algebra::DofComponentView<const real> rhs, Cells metric,
                                               PointEvaluator &evaluator, SpanView<real> result, index begin, index end) noexcept
    {
        const index width = rhs.ComponentNumber();
        const int independent = species ? int(species->ComponentNumber()) : 0;
        auto rhoY = evaluator.SpeciesInput();
        if (end < 0)
            end = rhs.RowCount();
        if (flow.ComponentNumber() == 4)
        {
            for (index iCell = begin; iCell < end; ++iCell)
            {
                if (!metric.IsActive(iCell))
                    continue;
                const real volume = metric.GetCellVol(iCell);
                result[0] += volume;
                result[2] = 1;
                result[3] = std::min(result[3], flow(iCell, 3));
                result[10] += rhs(iCell, 3) * rhs(iCell, 3) / volume;
                result[11] += volume * flow(iCell, 3);
                for (int d = 0; d < 3; ++d)
                    result[1] += 0.5 * volume * flow(iCell, d) * flow(iCell, d);
                for (index j = 0; j < width; ++j)
                    result[4] += rhs(iCell, j) * rhs(iCell, j) / volume;
            }
            result[13] = std::numeric_limits<real>::quiet_NaN();
            return {};
        }
        for (index iCell = begin; iCell < end; ++iCell)
        {
            if (!metric.IsActive(iCell))
                continue;
            FlowState value;
            for (int j = 0; j < 5; ++j)
                value[j] = flow(iCell, j);
            if (independent)
            {
                for (int k = 0; k < independent; ++k)
                    rhoY[k] = (*species)(iCell, k);
            }
            PointProperties point;
            if (const auto status = evaluator.TryEvaluate(value, rhoY, 0, point); !status)
                return status.At(iCell);
            const real volume = metric.GetCellVol(iCell);
            result[0] += volume * value[0];
            result[1] += volume * value[4];
            result[2] = std::min(result[2], value[0]);
            result[3] = std::min(result[3], point.thermo.pressure);
            result[13] = std::min(result[13], point.thermo.temperature);
            for (index j = 0; j < width; ++j)
                result[4] += rhs(iCell, j) * rhs(iCell, j) / volume;
        }
        return {};
    }
    template <class Cells>
    NumericalStatus AccumulateStateDiagnostics(EquationBlockReadView flow, std::optional<EquationBlockReadView> species,
                                               Algebra::DofComponentView<const real> rhs, Cells metric,
                                               SpanView<StatePropertiesWorker> workers, SpanView<real> result) noexcept
    {
        if (workers.empty())
            return {NumericalError::InvalidInput, 1, -1};
        if (workers.size() == 1)
            return AccumulateStateDiagnostics(flow, species, rhs, metric, workers[0].evaluator, result);
        const auto status = OMP::ForRowsStatus(0, workers.size(), [&](index part) -> NumericalStatus
                                               {
            auto &values = workers[part].diagnostics;
            values.fill(0);
            values[2] = values[3] = values[13] = std::numeric_limits<real>::max();
            const index begin = part * (rhs.RowCount() / workers.size()) + std::min(part, rhs.RowCount() % workers.size());
            const index end = begin + rhs.RowCount() / workers.size() + (part < rhs.RowCount() % workers.size());
            return AccumulateStateDiagnostics(flow, species, rhs, metric, workers[part].evaluator,
                                              {values.data(), index(values.size())}, begin, end); });
        if (!status)
            return status;
        for (index part = 0; part < workers.size(); ++part)
            for (index j = 0; j < result.size(); ++j)
                if (j == 2 || j == 3 || j == 13)
                    result[j] = std::min(result[j], workers[part].diagnostics[j]);
                else
                    result[j] += workers[part].diagnostics[j];
        return {};
    }
    NumericalStatus AccumulateStateDiagnostics(EquationBlockReadView flow, std::optional<EquationBlockReadView> species,
                                               Algebra::DofComponentView<const real> rhs, CFV::FiniteVolumeHostView metric,
                                               PointEvaluator &evaluator, SpanView<real> result, index begin, index end) noexcept
    {
        return AccumulateStateDiagnostics<CFV::FiniteVolumeHostView>(flow, species, rhs, metric, evaluator, result, begin, end);
    }
    NumericalStatus AccumulateStateDiagnostics(EquationBlockReadView flow, std::optional<EquationBlockReadView> species,
                                               Algebra::DofComponentView<const real> rhs, CFV::FiniteVolumeHostView metric,
                                               SpanView<StatePropertiesWorker> workers, SpanView<real> result) noexcept
    {
        return AccumulateStateDiagnostics<CFV::FiniteVolumeHostView>(flow, species, rhs, metric, workers, result);
    }
#define DNDS_INSTANTIATE_CELL_PROPERTIES(Cells)                                                                                                                                                                              \
    template void MeasureStateBounds(Algebra::DofComponentView<const real>, Cells, SpanView<real>, SpanView<real>) noexcept;                                                                                                 \
    template NumericalStatus ValidateMeanState(EquationLayoutView<const real>, AdmissibilityView, Cells) noexcept;                                                                                                           \
    template NumericalStatus AccumulateStateDiagnostics(EquationBlockReadView, std::optional<EquationBlockReadView>, Algebra::DofComponentView<const real>, Cells, PointEvaluator &, SpanView<real>, index, index) noexcept; \
    template NumericalStatus AccumulateStateDiagnostics(EquationBlockReadView, std::optional<EquationBlockReadView>, Algebra::DofComponentView<const real>, Cells, SpanView<StatePropertiesWorker>, SpanView<real>) noexcept;
    DNDS_INSTANTIATE_CELL_PROPERTIES(CFV::StoredFiniteVolumeCellView)
    DNDS_INSTANTIATE_CELL_PROPERTIES(CFV::CartesianFiniteVolumeCellView<2>)
    DNDS_INSTANTIATE_CELL_PROPERTIES(CFV::CartesianFiniteVolumeCellView<3>)
#undef DNDS_INSTANTIATE_CELL_PROPERTIES
}
