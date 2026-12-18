#pragma once

#include "CFV/Detail/CartesianReconstructionKernels.hpp"

namespace DNDS::CFV::Detail
{
    /// Compact borrowed operands for a certified, precomputed, interior
    /// Jacobi sweep. Incidences and halo rows remain in their native order.
    struct CartesianRegularJacobi
    {
        const real *mean, *ghostMean, *input, *ghostInput;
        real *output;
        const real *matrix[6], *source[6];
        Runtime::ArrayView<const Geom::TreeOverset::ActiveFaceIncidence> faces;
        const index *selection;
        index owned, count;
        real relaxation;

        template <int dim>
        static bool Supports(const CartesianReconstructionKernelView<dim> &v)
        {
            const auto compact = [](const auto &rows)
            {
                return !rows.rows || (rows.kind == Runtime::RowLayoutKind::Table &&
                                      rows.stride == rows.width && !rows.offsets && !rows.sizes);
            };
            return v.regular.enabled && !v.sor && !v.limited && !v.sweep.raw &&
                   !v.sweep.matrices32.data && !v.sweep.sources32.data &&
                   compact(v.sweep.matrices) && compact(v.sweep.sources) &&
                   compact(v.mean.owned) && compact(v.mean.ghost) && compact(v.coefficients.owned) &&
                   compact(v.coefficients.ghost) && compact(v.output) && (v.all || compact(v.selected));
        }

        template <int dim>
        explicit CartesianRegularJacobi(const CartesianReconstructionKernelView<dim> &v)
            : mean(v.mean.owned.data), ghostMean(v.mean.ghost.data), input(v.coefficients.owned.data),
              ghostInput(v.coefficients.ghost.data), output(v.output.data), matrix{}, source{},
              faces(v.geometry.activeFaces.faces), selection(v.all ? nullptr : v.selected.data),
              owned(v.mean.owned.rows), count(v.count), relaxation(v.relaxation)
        {
            for (int slot = 0; slot < 2 * dim; ++slot)
            {
                const auto row = v.regular.row[slot];
                matrix[slot] = v.sweep.matrices.data + row * v.sweep.matrices.stride;
                source[slot] = v.sweep.sources.data + row * v.sweep.sources.stride;
            }
        }

        template <int width>
        DNDS_DEVICE_CALLABLE const real *Row(const real *local, const real *ghost, index cell) const
        {
            return cell < owned ? local + width * cell : ghost + width * (cell - owned);
        }
    };
}
