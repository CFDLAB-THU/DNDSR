#include "CFV/CPU/ReconstructionAMGKernels.hpp"
#include "CFV/Detail/CartesianReconstructionAMG.hpp"
#include "CFV/Math/ReconstructionMatrixAccess.hpp"
#include "DNDS/Core/Algorithm.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/Core/Span.hpp"
#include "DNDS/Core/CheckedSize.hpp"
#include <algorithm>

namespace DNDS::CFV::CPU
{
    namespace
    {
        template <class T>
        size_t CartesianOperandBytes(R::ArrayView<T> view)
        {
            DNDS_check_throw_info(view.kind == R::RowLayoutKind::Table && !view.offsets && !view.sizes &&
                                      view.Width() >= 0 && view.stride >= view.Width() && (!view.RowCount() || view.data),
                                  "Cartesian AMG requires ordinary table operands");
            if (!view.RowCount() || !view.Width())
                return 0;
            const auto count = CheckedSize::Add(CheckedSize::Multiply(size_t(view.RowCount() - 1), size_t(view.stride)), size_t(view.Width()));
            return CheckedSize::Multiply(count, sizeof(T));
        }
        template <class T, class U>
        bool CartesianOperandsOverlap(R::ArrayView<T> a, R::ArrayView<U> b)
        {
            const size_t an = CartesianOperandBytes(a), bn = CartesianOperandBytes(b);
            const auto ap = reinterpret_cast<uintptr_t>(a.data), bp = reinterpret_cast<uintptr_t>(b.data);
            return an && bn && (ap <= bp ? bp - ap < an : ap - bp < bn);
        }
    }

    template <int dim>
    void AssembleCartesianReconstructionAMG(const CartesianReconstructionAMGSetup<dim> &request)
    {
        const auto &g = request.geometry;
        g.ValidateHost();
        const auto ptr = request.rowOffsets, col = request.columns;
        const auto values = request.values;
        R::ValidateViewDevices(R::Device::Host(), ptr, col, values);
        const index rows = g.topology.mesh.ownedCells, modes = g.bank.modes;
        CartesianOperandBytes(ptr);
        CartesianOperandBytes(col);
        CartesianOperandBytes(values);
        DNDS_check_throw_info(ptr.RowCount() == rows + 1 && ptr.Width() == 1 && col.Width() == 1 &&
                                  ptr.stride == 1 && col.stride == 1 && values.Width() == 1 &&
                                  values.RowCount() == CheckedSize::Multiply(CheckedSize::Add(col.RowCount(), index(1)), modes * modes) &&
                                  ptr(0, 0) == 0 && ptr(rows, 0) == col.RowCount() &&
                                  !CartesianOperandsOverlap(values, ptr) && !CartesianOperandsOverlap(values, col),
                              "Cartesian AMG projected CSR extent or alias differs");
        for (index cell = 0; cell < rows; ++cell)
        {
            const index first = ptr(cell, 0), end = ptr(cell + 1, 0);
            DNDS_check_throw_info(first >= 0 && first < end && end <= col.RowCount(), "Cartesian AMG CSR row is invalid");
            bool diagonal = false;
            for (index entry = first; entry < end; ++entry)
            {
                const index other = col(entry, 0);
                DNDS_check_throw_info(other >= 0 && other < rows && (entry == first || col(entry - 1, 0) < other) &&
                                          (other == cell || (g.topology.IsActive(cell) && g.topology.IsActive(other))),
                                      "Cartesian AMG columns must be unique local active donors or the diagonal");
                diagonal |= other == cell;
            }
            DNDS_check_throw_info(diagonal, "Cartesian AMG diagonal is missing");
            const SpanView<const int> columns{col.data + first, end - first};
            const auto faces = g.topology.Faces(cell);
            for (index slot = 0; slot < faces.size(); ++slot)
                if (const index other = g.topology.Other(cell, faces[slot], slot); other != UnInitIndex)
                    DNDS::CheckedLowerBoundRow(columns, int(other), "Cartesian AMG donor column is missing");
        }
        OMP::ForSetupRows(0, rows, [&](index cell)
                          {
            const index first = ptr(cell, 0), end = ptr(cell + 1, 0);
            for (index entry = first; entry < end; ++entry)
                for (index coefficient = 0; coefficient < modes * modes; ++coefficient)
                    values(entry * modes * modes + coefficient, 0) = 0;
            const SpanView<const int> columns{col.data + first, end - first};
            const auto ordinal = [&](index other)
            { return first + DNDS::CheckedLowerBoundRow(columns, int(other), "Cartesian AMG donor column is missing"); };
            const index diagonal = ordinal(cell);
            for (index mode = 0; mode < modes; ++mode)
                values(diagonal * modes * modes + mode * modes + mode, 0) = 1;
            if (!g.topology.IsActive(cell)) return;
            if (g.metric.axisymmetric)
            {
                auto recipe = g.radialParameters(0, 0);
                recipe.raw = false;
                Detail::CartesianRadialReconstructionRow<dim> physical;
                bool valid = physical.PrepareCell(g.metric, g.bank, recipe, g.radialBoundaryWeights, cell, true);
                DNDS_assert(valid); // ValidateHost completed before any CSR writes.
                if (!valid) return;
                const auto faces = g.topology.Faces(cell);
                for (rowsize slot = 0; slot < faces.size(); ++slot)
                {
                    const index other = g.topology.Other(cell, faces[slot], slot);
                    if (other == UnInitIndex || other == cell) continue;
                    valid = physical.PrepareFace(slot) && physical.ProjectFace(false);
                    DNDS_assert(valid);
                    if (!valid) return;
                    const index target = ordinal(other);
                    for (index row = 0; row < modes; ++row)
                        for (index column = 0; column < modes; ++column)
                            values(target * modes * modes + row * modes + column, 0) -= physical.coupling[row + modes * column];
                }
                return;
            }
            const auto selected = g.bank.Select(g.topology, cell);
            const auto faces = g.topology.Faces(cell);
            for (index slot = 0; slot < faces.size(); ++slot)
            {
                const index face = faces[slot], other = g.topology.Other(cell, face, slot);
                if (other == UnInitIndex || other == cell) continue;
                const index target = ordinal(other), localFace = g.bank.RawFaceOrdinal(selected, g.topology, cell, face, rowsize(slot));
                const real measure = g.bank.FaceMeasure(selected, localFace);
                for (index row = 0; row < modes; ++row)
                    for (index column = 0; column < modes; ++column)
                    {
                        real value = 0;
                        for (index k = 0; k < modes; ++k)
                            value += g.bank.Inverse(selected, int(row), int(k)) *
                                     g.bank.Coupling(selected, localFace, int(k), int(column), measure);
                        values(target * modes * modes + row * modes + column, 0) -= value;
                    }
            } });
        for (index entry = col.RowCount() * modes * modes; entry < values.RowCount(); ++entry)
            values(entry, 0) = 0;
    }

    template <int dim>
    void BuildCartesianReconstructionAMGDefect(const Detail::CartesianReconstructionAMGGeometry<dim> &geometry,
                                               R::ArrayView<const real> mean, R::ArrayView<const real> input,
                                               R::ArrayView<const real> boundary, R::ArrayView<real> output)
    {
        geometry.ValidateHost();
        R::ValidateViewDevices(R::Device::Host(), mean, input, boundary, output);
        CartesianOperandBytes(mean);
        CartesianOperandBytes(input);
        CartesianOperandBytes(boundary);
        CartesianOperandBytes(output);
        const index rows = geometry.topology.mesh.ownedCells;
        DNDS_check_throw_info(mean.RowCount() == rows && input.RowCount() == rows && output.RowCount() == rows &&
                                  mean.Width() > 0 && input.Width() == CheckedSize::Multiply(mean.Width(), index(geometry.bank.modes)) &&
                                  output.Width() == input.Width() &&
                                  boundary.RowCount() == CheckedSize::Multiply(geometry.boundaryFaces.RowCount(), geometry.bank.rule.RowCount()) &&
                                  (!boundary.RowCount() || boundary.Width() == mean.Width()) &&
                                  !CartesianOperandsOverlap(output, mean) && !CartesianOperandsOverlap(output, input) &&
                                  !CartesianOperandsOverlap(output, boundary),
                              "Cartesian AMG defect extent or alias differs");
        OMP::ForSetupRows(0, rows, [&](index cell)
                          { for (index component = 0; component < mean.Width(); ++component)
                                geometry.Defect(cell, component, mean, input, boundary, output); });
    }

    template void AssembleCartesianReconstructionAMG(const CartesianReconstructionAMGSetup<2> &);
    template void AssembleCartesianReconstructionAMG(const CartesianReconstructionAMGSetup<3> &);
    template void BuildCartesianReconstructionAMGDefect(const Detail::CartesianReconstructionAMGGeometry<2> &,
                                                        R::ArrayView<const real>, R::ArrayView<const real>, R::ArrayView<const real>, R::ArrayView<real>);
    template void BuildCartesianReconstructionAMGDefect(const Detail::CartesianReconstructionAMGGeometry<3> &,
                                                        R::ArrayView<const real>, R::ArrayView<const real>, R::ArrayView<const real>, R::ArrayView<real>);

    void AssembleReconstructionAMG(const ReconstructionAMGSetup &request)
    {
        const auto ptr = request.rowOffsets, col = request.columns;
        const auto offsets = request.offsets;
        const auto neighbors = request.neighbors;
        const auto faces = request.faces;
        const auto boundary = request.boundaryOffsets;
        const auto matrices = request.matrices, vector = request.vectors, injection = request.injection, inverse = request.inverse;
        const auto sides = request.faceSides;
        const auto a = request.output, v = request.normalizedVectors, b = request.normalizedInjection;
        const index n = request.modes, rows = ptr.RowCount() - 1;
        OMP::ForSetupRows(0, rows, [&](index iCell)
                          {
            const index first = ptr(iCell, 0), end = ptr(iCell + 1, 0);
            for (index entry = first; entry < end; ++entry)
            {
                for (index k = 0; k < n * n; ++k) a(entry * n * n + k, 0) = 0;
            }
            const SpanView<const int> rowCols{col.data + first, end - first};
            const auto ordinal = [&](index other)
            {
                return first + DNDS::CheckedLowerBoundRow(rowCols, int(other), "AMG neighbor column missing from sorted CSR row");
            };
            const index diagonal = ordinal(iCell);
            for (index i = 0; i < n; ++i) a(diagonal * n * n + i * n + i, 0) = 1;
            const auto inv = [&](index i, index j)
            { return Math::ReconstructionInverseEntry(inverse, iCell, i, j, n, request.triangle); };
            for (index entry = offsets(iCell, 0); entry < offsets(iCell + 1, 0); ++entry)
            {
                const index other = neighbors(entry, 0);
                if (other != UnInitIndex && (!request.raw || other != iCell))
                {
                    const index target = ordinal(other);
                    for (index i = 0; i < n; ++i)
                        for (index j = 0; j < n; ++j)
                        {
                            real value = 0;
                            if (request.raw)
                                for (index k = 0; k < n; ++k)
                                    value += inv(i, k) * Math::ReconstructionCouplingEntry(matrices, faces, sides, entry, k, j, n, request.faceCoupling);
                            else
                                value = matrices(entry, i + n * j);
                            a(target * n * n + i * n + j, 0) -= value;
                        }
                }
                for (index i = 0; i < n; ++i)
                {
                    real value = vector(entry, i);
                    if (request.raw)
                    {
                        value = 0;
                        for (index k = 0; k < n; ++k) value += inv(i, k) * vector(entry, k);
                    }
                    v(entry, i) = value;
                }
                for (index iPoint = boundary(entry, 0); iPoint < boundary(entry + 1, 0); ++iPoint)
                    for (index i = 0; i < n; ++i)
                    {
                        real value = injection(iPoint, i);
                        if (request.raw)
                        {
                            value = 0;
                            for (index k = 0; k < n; ++k) value += inv(i, k) * injection(iPoint, k);
                        }
                        b(iPoint, i) = value;
                    }
            } });
    }
}
