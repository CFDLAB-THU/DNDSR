#pragma once

#include "CFV/Detail/PolynomialSamplingKernels.hpp"
#include "CFV/Plans/CartesianPointBasisView.hpp"

namespace DNDS::CFV::Detail
{
    /// Query-local addressing and one arithmetic basis descriptor. No cell
    /// moments, cell metrics, or point-basis table are materialized.
    template <int dim>
    struct CartesianPolynomialSamplingView
    {
        CartesianPointBasisView<dim> basis;
        Geom::GeometryRows<LocalIndex, 1> cells, outputRows;
        Geom::GeometryRows<real, 3> points;

        void ValidateDevice(Runtime::Device expected) const
        {
            basis.ValidateDevice(expected);
            Runtime::ValidateViewDevices(expected, cells, outputRows, points);
            DNDS_check_throw_info(basis.modes <= 19 && points.RowCount() == cells.RowCount() &&
                                      (!outputRows.RowCount() || outputRows.RowCount() == cells.RowCount()),
                                  "invalid Cartesian sampling query extent");
        }

        template <bool IdentityFrame>
        DNDS_DEVICE_CALLABLE void Evaluate(index query, const SamplingField &mean, const SamplingField &coefficients,
                                           const SamplingOutput &output, int derivative) const
        {
            const index cell = cells(query, 0);
            const index destination = outputRows.RowCount() ? outputRows(query, 0) : query;
            const auto point = basis.template PreparePointInFrame<IdentityFrame, real>(
                cell, {points(query, 0), points(query, 1), points(query, 2)});
            real values[19];
            for (int mode = 0; mode < basis.modes; ++mode)
                values[mode] = basis.template EvaluateAtPointInFrame<IdentityFrame>(cell, point, derivative, mode);
            const auto meanRow = mean[cell], coefficientRow = coefficients[cell];
            const auto result = output[destination];
            for (index component = 0; component < result.size(); ++component)
            {
                real value = derivative == 0 ? meanRow[component] : 0;
                for (int mode = 0; mode < basis.modes; ++mode)
                    value += values[mode] * coefficientRow[component * basis.modes + mode];
                result[component] = value;
            }
        }
    };

    template <int dim>
    CartesianPolynomialSamplingView<dim> MakeCartesianPolynomialSamplingView(
        CartesianPointBasisView<dim> basis, Geom::GeometryRows<LocalIndex, 1> cells, Geom::GeometryRows<LocalIndex, 1> outputRows, Geom::GeometryRows<real, 3> points)
    {
        return {basis, cells, outputRows, points};
    }

    void EvaluateCartesianPolynomialSamples(CartesianPolynomialSamplingView<2>, SamplingField, SamplingField, SamplingOutput, int);
    void EvaluateCartesianPolynomialSamples(CartesianPolynomialSamplingView<3>, SamplingField, SamplingField, SamplingOutput, int);
    void LaunchCartesianPolynomialSamples(Runtime::ExecutionContext, CartesianPolynomialSamplingView<2>, SamplingField, SamplingField, SamplingOutput, int);
    void LaunchCartesianPolynomialSamples(Runtime::ExecutionContext, CartesianPolynomialSamplingView<3>, SamplingField, SamplingField, SamplingOutput, int);
}
