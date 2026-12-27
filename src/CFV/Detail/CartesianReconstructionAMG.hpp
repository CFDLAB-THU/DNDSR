#pragma once

#include "CFV/Detail/CartesianReconstructionBank.hpp"
#include "CFV/Detail/CartesianRadialReconstructionKernels.hpp"

namespace DNDS::CFV::Detail
{
    /// Borrowed projected fixed-point arithmetic. Retained metric/bank reads
    /// own every view. No cell matrix, basis, ID or injection table is added.
    template <int dim>
    struct CartesianReconstructionAMGGeometry
    {
        CartesianNumericalTopologyView<dim> topology;
        CartesianReconstructionBankView<dim> bank;
        Geom::GeometryRows<LocalIndex, 1> boundaryFaces;
        CartesianFiniteVolumeView<dim> metric;
        Geom::GeometryRows<CartesianRadialReconstructionParameters, 1> radialParameters;
        Geom::GeometryRows<real, 4> radialBoundaryWeights;

        void ValidateDevice(Runtime::Device device) const
        {
            topology.ValidateDevice(device);
            bank.ValidateDevice(device);
            Runtime::ValidateViewDevices(device, boundaryFaces);
            if (metric.axisymmetric)
            {
                metric.ValidateDevice(device);
                Runtime::ValidateViewDevices(device, radialParameters, radialBoundaryWeights);
                DNDS_check_throw_info(radialParameters.RowCount() == 1 && radialParameters.Width() == 1 &&
                                          metric.mesh.publicationIdentity == topology.mesh.publicationIdentity &&
                                          metric.activeFaces.publicationIdentity == topology.activeFaces.publicationIdentity,
                                      "radial Cartesian AMG recipe or metric publication differs");
            }
            DNDS_check_throw_info(bank.hasInverse && bank.hasCoupling && bank.modes > 0 && bank.modes <= 19 &&
                                      bank.publicationIdentity == topology.mesh.publicationIdentity &&
                                      bank.activityIdentity == (topology.implicitAllActive ? nullptr : topology.activeFaces.publicationIdentity) &&
                                      boundaryFaces.Width() == 1 && bank.rule.RowCount() > 0,
                                  "Cartesian AMG requires matching geometry/activity, inverse, coupling and boundary rule");
        }
        DNDS_DEVICE_CALLABLE index BoundaryOrdinal(index face) const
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
            return first < boundaryFaces.RowCount() && boundaryFaces(first, 0) == face ? first : UnInitIndex;
        }
        /// Host setup validates complete routes before any numeric output or
        /// provider publication. A single-rank hierarchy cannot omit donors.
        void ValidateHost() const
        {
            ValidateDevice(Runtime::Device::Host());
            for (index row = 0; row < boundaryFaces.RowCount(); ++row)
                DNDS_check_throw_info(boundaryFaces(row, 0) >= 0 && boundaryFaces(row, 0) < topology.mesh.localFaces &&
                                          (row == 0 || boundaryFaces(row - 1, 0) < boundaryFaces(row, 0)),
                                      "Cartesian AMG physical boundary faces must be sorted unique local IDs");
            for (index cell = 0; cell < topology.mesh.ownedCells; ++cell)
            {
                if (!topology.IsActive(cell))
                    continue;
                if (metric.axisymmetric)
                {
                    const auto &recipe = radialParameters(0, 0);
                    CartesianRadialReconstructionRow<dim> row;
                    DNDS_check_throw_info(row.PrepareCell(metric, bank, recipe, radialBoundaryWeights, cell, true, CartesianRadialStorage::PhysicalFP64),
                                          "radial Cartesian AMG row is invalid or its local inverse did not converge");
                }
                const auto faces = topology.ActiveIncidences(cell);
                for (index slot = 0; slot < faces.size(); ++slot)
                {
                    const index face = faces[slot].face, other = faces[slot].neighbor;
                    if (other == UnInitIndex)
                        DNDS_check_throw_info(BoundaryOrdinal(face) != UnInitIndex, "Cartesian AMG physical boundary packet is missing");
                    else
                        DNDS_check_throw_info(other >= 0 && other < topology.mesh.ownedCells && topology.IsActive(other),
                                              "Cartesian AMG requires truly local active donor columns");
                }
            }
        }

        /// The exact unit-relaxation defect D*(B*x+rhs)-x. Applying D after
        /// assembling the local raw right-hand side preserves the established
        /// filtered-inverse fixed point, including null modes. Self images
        /// have already entered the bank's effective diagonal before its SVD.
        template <bool AllowRadial = true, class Read, class Write>
        DNDS_DEVICE_CALLABLE void Defect(index cell, index component, const Read &mean, const Read &input, const Read &boundary, const Write &output) const
        {
            const int modes = bank.modes;
            if (!topology.IsActive(cell))
            {
                for (int mode = 0; mode < modes; ++mode)
                    output(cell, component * modes + mode) = 0;
                return;
            }
            if (AllowRadial && metric.axisymmetric)
            {
                const auto &recipe = radialParameters(0, 0);
                CartesianRadialReconstructionRow<dim> row;
                bool valid = row.template PrepareCell<true>(metric, bank, recipe, radialBoundaryWeights, cell, true, CartesianRadialStorage::PhysicalFP64);
                DNDS_HD_assert(valid);
                if (!valid)
                    return;
                real rhs[CartesianRadialReconstructionRow<dim>::MaxModes]{};
                const auto faces = topology.ActiveIncidences(cell);
                for (rowsize slot = 0; slot < faces.size(); ++slot)
                {
                    const index face = faces[slot].face, other = faces[slot].neighbor;
                    if (other == cell)
                        continue;
                    valid = row.PrepareFace(faces[slot]) && row.ProjectFace(false);
                    DNDS_HD_assert(valid);
                    if (!valid)
                        return;
                    if (other != UnInitIndex)
                        for (int i = 0; i < modes; ++i)
                        {
                            rhs[i] += row.mean[i] * (mean(other, component) - mean(cell, component));
                            for (int j = 0; j < modes; ++j)
                                rhs[i] += row.coupling[i + modes * j] * input(other, component * modes + j);
                        }
                    else
                    {
                        const index ordinal = BoundaryOrdinal(face);
                        DNDS_HD_assert(ordinal != UnInitIndex);
                        for (int q = 0; q < row.nq; ++q)
                            for (int i = 0; i < modes; ++i)
                                rhs[i] += row.injection[i + modes * q] *
                                          (boundary(ordinal * row.nq + q, component) - mean(cell, component));
                    }
                }
                for (int i = 0; i < modes; ++i)
                    output(cell, component * modes + i) = rhs[i] - input(cell, component * modes + i);
                return;
            }
            const auto selected = bank.Select(topology, cell);
            real rhs[19]{};
            const auto faces = topology.ActiveIncidences(cell);
            for (index slot = 0; slot < faces.size(); ++slot)
            {
                const index face = faces[slot].face, other = faces[slot].neighbor;
                if (other == cell)
                    continue;
                const index ordinal = bank.RawFaceOrdinal(selected, topology.mesh, cell, faces[slot]);
                const real measure = bank.FaceMeasure(selected, ordinal);
                if (other != UnInitIndex)
                {
                    for (int row = 0; row < modes; ++row)
                    {
                        rhs[row] += bank.Mean(selected, ordinal, row, measure) * (mean(other, component) - mean(cell, component));
                        for (int column = 0; column < modes; ++column)
                            rhs[row] += bank.Coupling(selected, ordinal, row, column, measure) * input(other, component * modes + column);
                    }
                }
                else
                {
                    const index boundaryRow = BoundaryOrdinal(face), nq = bank.rule.RowCount();
                    DNDS_HD_assert(boundaryRow != UnInitIndex);
                    for (index q = 0; q < nq; ++q)
                        for (int row = 0; row < modes; ++row)
                            rhs[row] += bank.Injection(selected, ordinal, q, row, measure) *
                                        (boundary(boundaryRow * nq + q, component) - mean(cell, component));
                }
            }
            for (int row = 0; row < modes; ++row)
            {
                real value = 0;
                for (int column = 0; column < modes; ++column)
                    value += bank.Inverse(selected, row, column) * rhs[column];
                output(cell, component * modes + row) = value - input(cell, component * modes + row);
            }
        }
    };
}

namespace DNDS::CFV::CPU
{
    /// Setup-only export into allocated, sorted int32 CSR rows. Columns contain
    /// the diagonal plus unique numerical donors; values include a sentinel.
    template <int dim>
    struct CartesianReconstructionAMGSetup
    {
        Detail::CartesianReconstructionAMGGeometry<dim> geometry;
        Runtime::ArrayView<const int> rowOffsets, columns;
        Runtime::ArrayView<real> values;
    };
    template <int dim>
    void AssembleCartesianReconstructionAMG(const CartesianReconstructionAMGSetup<dim> &);
    /// Maintained CPU reference/leaf over retained reads. All route, extent,
    /// residency and alias checks precede writes; holes produce zero defect.
    template <int dim>
    void BuildCartesianReconstructionAMGDefect(const Detail::CartesianReconstructionAMGGeometry<dim> &,
                                               Runtime::ArrayView<const real> mean, Runtime::ArrayView<const real> input,
                                               Runtime::ArrayView<const real> boundary, Runtime::ArrayView<real> output);
}
