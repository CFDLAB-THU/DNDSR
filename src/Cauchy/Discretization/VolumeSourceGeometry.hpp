#pragma once

#include "Cauchy/Discretization/VolumeSourceBasis.hpp"
#include "CFV/Plans/CellPolynomialSampling.hpp"
#include "CFV/Plans/FiniteVolumeCellView.hpp"
#include "Geom/Cartesian/CartesianSolidTypes.hpp"
#include <type_traits>

namespace DNDS::Cauchy
{
    /// Source-only borrowed geometry. Numerical placement retains one existing
    /// rule and activity publication; no cell-sized metric or basis cache is made.
    template <class Cells, class Sampling>
    struct VolumeSourceGeometryT
    {
        Cells cells;
        Sampling sampling;
        Geom::GeometryRows<Geom::Cartesian::SolidCellRecord, 1> solid;
        bool quadrature = false, reconstructed = false;
        DNDS_DEVICE_CALLABLE bool IsActive(index cell) const { return cells.IsActive(cell); }
        DNDS_DEVICE_CALLABLE real CellVolume(index cell) const { return cells.GetCellVol(cell); }
        DNDS_DEVICE_CALLABLE real BodyForcingWeight(index cell) const
        {
            return solid.RowCount() ? solid(cell, 0).Chi() : 0;
        }
        DNDS_DEVICE_CALLABLE int ModeCount() const { return reconstructed ? sampling.modes : 0; }
        DNDS_DEVICE_CALLABLE index Begin(index cell) const { return sampling.quadrature.Begin(cell); }
        DNDS_DEVICE_CALLABLE index End(index cell) const { return sampling.quadrature.End(cell); }
        DNDS_DEVICE_CALLABLE real Weight(index point) const { return sampling.quadrature.GetWeight(point); }
        DNDS_DEVICE_CALLABLE void Fill(index cell, index point, int derivatives, real (&values)[4][19]) const noexcept
        {
            DNDS_HD_assert(reconstructed && derivatives >= 1 && derivatives <= 4 && derivatives <= sampling.derivatives &&
                           ModeCount() > 0 && ModeCount() <= 19);
            const auto prepared = sampling.PreparePoint(cell, point);
            for (int d = 0; d < derivatives; ++d)
                for (int m = 0; m < ModeCount(); ++m)
                    values[d][m] = sampling.EvaluateAtPoint(cell, point, prepared, d, m);
        }
        void ValidateDevice(Runtime::Device device) const
        {
            Runtime::ValidateViewDevices(device, cells, solid);
            DNDS_check_throw_info(!solid.RowCount() || (solid.RowCount() == cells.NumCellProc() && solid.Width() == 1), "source solid record extent differs");
            if (reconstructed)
                sampling.ValidateDevice(device);
            else if (quadrature)
                sampling.quadrature.ValidateDevice(device);
            DNDS_check_throw_info(!reconstructed || quadrature, "source basis requires its volume rule");
            DNDS_check_throw_info(!reconstructed || sampling.modes <= 19, "volume source sampling exceeds P3");
            DNDS_check_throw_info(!quadrature || (sampling.quadrature.HasWeights() && sampling.quadrature.ParentCount() >= cells.NumCell()),
                                  "source quadrature requires owned weighted rows");
        }
    };
    using StoredVolumeSourceGeometry = VolumeSourceGeometryT<CFV::StoredFiniteVolumeCellView, CFV::StoredCellPolynomialSamplingView>;
    template <int dim>
    using CartesianVolumeSourceGeometry = VolumeSourceGeometryT<CFV::CartesianFiniteVolumeCellView<dim>, CFV::CartesianCellPolynomialSamplingView<dim>>;

    /// Compatibility for existing stored source leaf fixtures and sampled rows.
    /// A reduced kernel request already contains these fields. Bind them
    /// where they live instead of copying the basis and array descriptors.
    template <bool Borrowed>
    struct LegacyVolumeSourceGeometryT
    {
        template <class T>
        using Field = std::conditional_t<Borrowed, const T &, T>;
        Field<Runtime::ArrayView<const real, false, Runtime::FixedRows<1>>> cells;
        Field<Runtime::ArrayView<const CFV::LocalIndex, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>> offsets;
        Field<Runtime::ArrayView<const real, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>> weights;
        Field<VolumeSourceBasis> basis;
        DNDS_DEVICE_CALLABLE bool IsActive(index) const { return true; }
        DNDS_DEVICE_CALLABLE real CellVolume(index cell) const { return cells(cell, 0); }
        DNDS_DEVICE_CALLABLE real BodyForcingWeight(index) const { return 0; }
        DNDS_DEVICE_CALLABLE int ModeCount() const { return basis.polynomial.size > 0 ? basis.polynomial.size - 1 : 0; }
        DNDS_DEVICE_CALLABLE index Begin(index cell) const { return offsets(cell, 0); }
        DNDS_DEVICE_CALLABLE index End(index cell) const { return offsets(cell + 1, 0); }
        DNDS_DEVICE_CALLABLE real Weight(index point) const { return weights(point, 0); }
        DNDS_DEVICE_CALLABLE void Fill(index cell, index point, int derivatives, real (&values)[4][19]) const noexcept
        {
            basis.Fill(cell, point, derivatives, values);
        }
    };

    using LegacyVolumeSourceGeometry = LegacyVolumeSourceGeometryT<false>;
    using LegacyVolumeSourceGeometryRef = LegacyVolumeSourceGeometryT<true>;

    /// RANS length is a physics input, computed from the existing tree key on
    /// Cartesian meshes. Stored plans retain the baseline max-extent field.
    template <class Geometry, class StoredLengths>
    DNDS_DEVICE_CALLABLE real VolumeSourceCellLength(const Geometry &geometry, const StoredLengths &stored, index cell)
    {
        if constexpr (std::is_same_v<Geometry, LegacyVolumeSourceGeometry> || std::is_same_v<Geometry, LegacyVolumeSourceGeometryRef> || std::is_same_v<Geometry, StoredVolumeSourceGeometry>)
            return stored(cell, 0);
        else
        {
            const auto &root = geometry.cells.geometry.root;
            real factor = 0;
            for (size_t world = 0; world < root.axes.size(); ++world)
            {
                real extent = 0;
                for (const auto axis : root.axes[world])
                    extent += std::abs(axis);
                factor = std::max(factor, extent);
            }
            return factor * geometry.cells.geometry.CellSide(cell);
        }
    }

    class VolumeSourceGeometryRead
    {
        CFV::FiniteVolumeRead _metrics;
        std::optional<CFV::CellPolynomialSamplingRead> _sampling;
        std::optional<CFV::CellQuadratureRead> _quadrature;
        std::variant<StoredVolumeSourceGeometry, CartesianVolumeSourceGeometry<2>, CartesianVolumeSourceGeometry<3>> _view;

    public:
        VolumeSourceGeometryRead(const CFV::FiniteVolumePlan &, const CFV::CellPolynomialSampling *, int order,
                                 bool needQuadrature, Runtime::ExecutionContext);
        template <class F>
        decltype(auto) VisitTyped(F &&fn) const
        {
            // Reuse the retained scope's moved/sealed-read validation without
            // materializing or transferring any geometry.
            _metrics.VisitCells([](const auto &) {});
            return std::visit(std::forward<F>(fn), _view);
        }
        /// Seal only after the last submitted consumer. The scope must remain
        /// alive until this completion, including CUDA descriptor consumers.
        void Complete(Runtime::Completion);
    };
}
