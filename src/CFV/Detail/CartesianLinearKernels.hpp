#pragma once

#include "CFV/Detail/CartesianReconstructionBank.hpp"
#include "CFV/Detail/CartesianRadialReconstructionKernels.hpp"
#include "CFV/Detail/CartesianReconstructionLaunchView.hpp"

namespace DNDS::CFV::Detail
{
    enum class CartesianLinearOperation
    {
        Apply,
        RightHandSide,
        Residual,
        Inverse
    };

    /// Borrow fixed plan data and current launch fields for the duration of an operation.
    template <int dim>
    struct CartesianLinearOperands
    {
        const CartesianFiniteVolumeView<dim> &geometry;
        const CartesianReconstructionBankView<dim> &bank;
        const Geom::GeometryRows<CartesianRadialReconstructionParameters, 1> &radialParameters;
        const Geom::GeometryRows<real, 4> &radialBoundaryWeights;
        const Geom::GeometryRows<LocalIndex, 1> &boundaryFaces;
        const Runtime::PairReadView<real> &input;
        const Runtime::ArrayView<const real> &rhs, &boundary;
        const Runtime::ArrayView<real> &output;
        index components, nq;

        template <class Fixed, class Fields>
        DNDS_HD_INLINE CartesianLinearOperands(const Fixed &fixed, const Fields &fields)
            : geometry(fixed.geometry), bank(fixed.bank), radialParameters(fixed.radialParameters),
              radialBoundaryWeights(fixed.radialBoundaryWeights), boundaryFaces(fixed.boundaryFaces),
              input(fields.input), rhs(fields.rhs), boundary(fields.boundary), output(fields.output),
              components(fields.components), nq(fields.nq) {}

        template <CartesianLinearOperation operation>
        DNDS_DEVICE_CALLABLE bool EvaluateRadial(index cell) const
        {
            if (radialParameters.RowCount() != 1)
                return false;
            // Public raw actions remain FP64 physical operators irrespective
            // of the sweep's optional packed-storage precision.
            const auto &recipe = radialParameters(0, 0);
            CartesianRadialReconstructionRow<dim> row;
            if (!row.PrepareCell(geometry, bank, recipe, radialBoundaryWeights, cell,
                                 operation == CartesianLinearOperation::Inverse, CartesianRadialStorage::PhysicalFP64))
                return false;
            const auto topology = geometry.BorrowTopology();
            const auto faces = topology.ActiveIncidences(cell);
            for (index component = 0; component < components; ++component)
            {
                real values[CartesianRadialReconstructionRow<dim>::MaxModes]{};
                if constexpr (operation == CartesianLinearOperation::Inverse)
                    for (int i = 0; i < row.modes; ++i)
                        for (int j = 0; j < row.modes; ++j)
                            values[i] += row.inverse[i + row.modes * j] * input(cell, component * row.modes + j);
                else
                {
                    if constexpr (operation != CartesianLinearOperation::RightHandSide)
                        for (int i = 0; i < row.modes; ++i)
                            for (int j = 0; j < row.modes; ++j)
                                values[i] += row.matrix[i + row.modes * j] * input(cell, component * row.modes + j);
                    for (rowsize slot = 0; slot < faces.size(); ++slot)
                    {
                        const index face = faces[slot].face, other = faces[slot].neighbor;
                        if (other == cell)
                            continue;
                        if constexpr (operation != CartesianLinearOperation::RightHandSide)
                            if (other == UnInitIndex)
                                continue;
                        if (!row.PrepareFace(faces[slot]))
                            return false;
                        if constexpr (operation != CartesianLinearOperation::RightHandSide)
                            for (int i = 0; i < row.modes; ++i)
                                for (int j = 0; j < row.modes; ++j)
                                    values[i] -= row.coupling[i + row.modes * j] * input(other, component * row.modes + j);
                        else if (other != UnInitIndex)
                            for (int i = 0; i < row.modes; ++i)
                                values[i] += row.mean[i] * (input(other, component) - input(cell, component));
                        else
                        {
                            index begin = 0, end = boundaryFaces.RowCount();
                            while (begin < end)
                            {
                                const index middle = begin + (end - begin) / 2;
                                if (boundaryFaces(middle, 0) < face)
                                    begin = middle + 1;
                                else
                                    end = middle;
                            }
                            if (begin == boundaryFaces.RowCount() || boundaryFaces(begin, 0) != face)
                                return false;
                            for (int q = 0; q < row.nq; ++q)
                                for (int i = 0; i < row.modes; ++i)
                                    values[i] += row.injection[i + row.modes * q] * (boundary(begin * row.nq + q, component) - input(cell, component));
                        }
                    }
                }
                for (int i = 0; i < row.modes; ++i)
                {
                    real value = values[i];
                    if constexpr (operation == CartesianLinearOperation::Residual)
                        value = rhs(cell, component * row.modes + i) - value;
                    if (!std::isfinite(value))
                        return false;
                    output(cell, component * row.modes + i) = value;
                }
            }
            return true;
        }

        template <CartesianLinearOperation operation>
        DNDS_DEVICE_CALLABLE bool Evaluate(index cell) const
        {
            // Borrow the published topology across components and faces.
            const auto topology = geometry.BorrowTopology();
            if (!topology.IsActive(cell))
                return true;
            if (geometry.axisymmetric)
                return EvaluateRadial<operation>(cell);
            const auto selected = bank.Select(topology, cell);
            const index modes = bank.modes;
            const auto faces = topology.ActiveIncidences(cell);
            bool finite = true;
            for (index component = 0; component < components; ++component)
            {
                real values[19]{};
                if constexpr (operation == CartesianLinearOperation::Inverse)
                {
                    for (index row = 0; row < modes; ++row)
                        for (index column = 0; column < modes; ++column)
                            values[row] += bank.Inverse(selected, row, column) * input(cell, component * modes + column);
                }
                else
                {
                    if constexpr (operation != CartesianLinearOperation::RightHandSide)
                        for (index row = 0; row < modes; ++row)
                            for (index column = 0; column < modes; ++column)
                                values[row] += bank.Matrix(selected, row, column) * input(cell, component * modes + column);
                    for (index slot = 0; slot < faces.size(); ++slot)
                    {
                        const index face = faces[slot].face, other = faces[slot].neighbor;
                        // Matrix stores A minus the self-image B blocks. The
                        // corresponding material mean difference is zero.
                        if (other == cell)
                            continue;
                        if constexpr (operation != CartesianLinearOperation::RightHandSide)
                        {
                            if (other == UnInitIndex)
                                continue;
                            const index ordinal = bank.RawFaceOrdinal(selected, topology.mesh, cell, faces[slot]);
                            const real faceMeasure = bank.FaceMeasure(selected, ordinal);
                            for (index row = 0; row < modes; ++row)
                                for (index column = 0; column < modes; ++column)
                                    values[row] -= bank.Coupling(selected, ordinal, row, column, faceMeasure) * input(other, component * modes + column);
                        }
                        else
                        {
                            const index ordinal = bank.RawFaceOrdinal(selected, topology.mesh, cell, faces[slot]);
                            const real faceMeasure = bank.FaceMeasure(selected, ordinal);
                            if (other != UnInitIndex)
                                for (index row = 0; row < modes; ++row)
                                    values[row] += bank.Mean(selected, ordinal, row, faceMeasure) * (input(other, component) - input(cell, component));
                            else
                            {
                                index first = 0, end = boundaryFaces.RowCount();
                                while (first < end)
                                {
                                    const index middle = first + (end - first) / 2;
                                    if (boundaryFaces(middle, 0) < face)
                                        first = middle + 1;
                                    else
                                        end = middle;
                                }
                                if (first == boundaryFaces.RowCount() || boundaryFaces(first, 0) != face)
                                    return false;
                                for (index q = 0; q < nq; ++q)
                                    for (index row = 0; row < modes; ++row)
                                        values[row] += bank.Injection(selected, ordinal, q, row, faceMeasure) * (boundary(first * nq + q, component) - input(cell, component));
                            }
                        }
                    }
                }
                for (index row = 0; row < modes; ++row)
                {
                    real value = values[row];
                    if constexpr (operation == CartesianLinearOperation::Residual)
                        value = rhs(cell, component * modes + row) - value;
                    finite = finite && std::isfinite(value);
                    output(cell, component * modes + row) = value;
                }
            }
            return finite;
        }
    };
    /// Original physical-scale operators. No inverse or relaxation enters
    /// Apply/RHS/Residual; truncated inverses remain a separate operation.
    template <int dim>
    struct CartesianLinearView
    {
        CartesianFiniteVolumeView<dim> geometry;
        Geom::GeometryRows<CartesianReconstructionLaunchView<dim>, 1> launchDescriptor;
        CartesianReconstructionBankView<dim> bank;
        Geom::GeometryRows<CartesianRadialReconstructionParameters, 1> radialParameters;
        Geom::GeometryRows<real, 4> radialBoundaryWeights;
        Geom::GeometryRows<LocalIndex, 1> boundaryFaces;
        Runtime::PairReadView<real> input;
        Runtime::ArrayView<const real> rhs, boundary;
        Runtime::ArrayView<real> output;
        index components = 0, nq = 0;

        template <CartesianLinearOperation operation>
        DNDS_HD_INLINE bool Evaluate(index cell) const
        {
            return CartesianLinearOperands<dim>(*this, *this).template Evaluate<operation>(cell);
        }
    };
    void LaunchCartesianLinear(Runtime::ExecutionContext, CartesianLinearView<2>, CartesianLinearOperation, Runtime::ArrayView<int>);
    void LaunchCartesianLinear(Runtime::ExecutionContext, CartesianLinearView<3>, CartesianLinearOperation, Runtime::ArrayView<int>);
}
