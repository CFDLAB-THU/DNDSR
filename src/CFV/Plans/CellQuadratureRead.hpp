#pragma once

#include "CFV/Plans/QuadratureLayout.hpp"
#include "CFV/Plans/CartesianCellGeometryView.hpp"
#include <variant>

namespace DNDS::CFV
{
    namespace Detail
    {
        struct FiniteVolumeData;
        struct CellQuadratureReadData;
    }
    struct StoredCellQuadratureView
    {
        StoredPrefixQuadratureView<> layout;
        Runtime::ArrayView<const real, false, Runtime::FixedRows<3>> points;
        Runtime::ArrayView<const real, false, Runtime::FixedRows<1>> weights;
        bool coordinates = false, weighted = false;
        const uint8_t *active = nullptr;
        DNDS_DEVICE_CALLABLE index ParentCount() const { return layout.ParentCount(); }
        DNDS_DEVICE_CALLABLE index TotalSamples() const { return layout.TotalSamples(); }
        DNDS_DEVICE_CALLABLE index Begin(index cell) const
        {
            DNDS_HD_assert(cell >= 0 && cell < ParentCount());
            return layout.Begin(cell);
        }
        DNDS_DEVICE_CALLABLE index End(index cell) const
        {
            DNDS_HD_assert(cell >= 0 && cell < ParentCount());
            return layout.End(cell);
        }
        DNDS_DEVICE_CALLABLE bool HasCoordinates() const { return coordinates; }
        DNDS_DEVICE_CALLABLE bool HasWeights() const { return weighted; }
        DNDS_DEVICE_CALLABLE bool IsActive(index cell) const
        {
            DNDS_HD_assert(cell >= 0 && cell < ParentCount());
            return !active || active[cell] != 0;
        }
        DNDS_DEVICE_CALLABLE Geom::tPoint GetPoint(index q) const
        {
            DNDS_HD_assert(coordinates && q >= 0 && q < TotalSamples());
            return {points(q, 0), points(q, 1), points(q, 2)};
        }
        DNDS_DEVICE_CALLABLE real GetWeight(index q) const
        {
            DNDS_HD_assert(weighted && q >= 0 && q < TotalSamples());
            return weights(q, 0);
        }
        void ValidateDevice(Runtime::Device device) const
        {
            layout.ValidateDevice(device);
            Runtime::ValidateViewDevices(device, points, weights);
            DNDS_check_throw_info(points.Width() == 3 && weights.Width() == 1 &&
                                      (!coordinates || points.RowCount() > 0 || !ParentCount()) &&
                                      (!weighted || weights.RowCount() > 0 || !ParentCount()),
                                  "invalid stored volume quadrature views");
        }
    };
    template <int dim>
    struct CartesianCellQuadratureView
    {
        CartesianCellGeometryView<dim> geometry;
        Runtime::ArrayView<const real, false, Runtime::FixedRows<4>> rule;
        Runtime::ArrayView<const uint8_t> active;
        UniformQuadratureView<> layout;
        bool coordinates = false, weighted = false;
        DNDS_DEVICE_CALLABLE index ParentCount() const { return layout.ParentCount(); }
        DNDS_DEVICE_CALLABLE index TotalSamples() const { return layout.TotalSamples(); }
        DNDS_DEVICE_CALLABLE index Begin(index cell) const
        {
            DNDS_HD_assert(cell >= 0 && cell < ParentCount());
            return layout.Begin(cell);
        }
        DNDS_DEVICE_CALLABLE index End(index cell) const
        {
            DNDS_HD_assert(cell >= 0 && cell < ParentCount());
            return layout.End(cell);
        }
        DNDS_DEVICE_CALLABLE bool HasCoordinates() const { return coordinates; }
        DNDS_DEVICE_CALLABLE bool HasWeights() const { return weighted; }
        DNDS_DEVICE_CALLABLE bool IsActive(index cell) const
        {
            DNDS_HD_assert(cell >= 0 && cell < ParentCount());
            return active(cell, 0) != 0;
        }
        DNDS_DEVICE_CALLABLE std::array<real, 3> ReferencePoint(index q) const
        {
            DNDS_HD_assert(q >= 0 && q < TotalSamples());
            const auto ordinal = q % rule.RowCount();
            return {rule(ordinal, 0), rule(ordinal, 1), rule(ordinal, 2)};
        }
        DNDS_DEVICE_CALLABLE Geom::tPoint GetPoint(index q) const
        {
            DNDS_HD_assert(coordinates);
            const auto reference = ReferencePoint(q);
            Geom::Cartesian::Point<dim> local;
            for (int axis = 0; axis < dim; ++axis)
                local[axis] = reference[axis];
            const auto point = geometry.CellPoint(q / rule.RowCount(), local);
            Geom::tPoint result = Geom::tPoint::Zero();
            for (int axis = 0; axis < dim; ++axis)
                result[axis] = point[axis];
            return result;
        }
        DNDS_DEVICE_CALLABLE real GetWeight(index q) const
        {
            DNDS_HD_assert(weighted && q >= 0 && q < TotalSamples());
            const real weight = geometry.CellJacobian(q / rule.RowCount()) * rule(q % rule.RowCount(), 3);
            if (!geometry.axisymmetric)
                return weight;
            const auto reference = ReferencePoint(q);
            Geom::Cartesian::Point<dim> local;
            for (int axis = 0; axis < dim; ++axis)
                local[axis] = reference[axis];
            return weight * geometry.CellPoint(q / rule.RowCount(), local)[1];
        }
        void ValidateDevice(Runtime::Device device) const
        {
            geometry.ValidateDevice(device);
            layout.ValidateDevice(device);
            Runtime::ValidateViewDevices(device, rule, active);
            DNDS_check_throw_info(rule.RowCount() > 0 && rule.Width() == 4 &&
                                      active.RowCount() == geometry.localCells && active.Width() == 1 &&
                                      ParentCount() <= geometry.localCells && layout.RowSize(0) == rule.RowCount(),
                                  "invalid arithmetic volume quadrature views");
        }
    };

    /// Retains the existing FV publication and the requested rule. Optional
    /// rules never own a second tree or a back-reference to their FV owner.
    class CellQuadratureRead
    {
        std::shared_ptr<Detail::CellQuadratureReadData> _source;
        std::variant<StoredCellQuadratureView, CartesianCellQuadratureView<2>, CartesianCellQuadratureView<3>> _view;
        CellQuadratureRead(std::shared_ptr<const Detail::FiniteVolumeData>, int, Runtime::ExecutionContext);
        void CheckReadable() const;
        friend class FiniteVolumePlan;

    public:
        CellQuadratureRead(const CellQuadratureRead &) = delete;
        CellQuadratureRead &operator=(const CellQuadratureRead &) = delete;
        CellQuadratureRead(CellQuadratureRead &&) noexcept = default;
        CellQuadratureRead &operator=(CellQuadratureRead &&) noexcept = default;
        template <class F>
        decltype(auto) VisitTyped(F &&fn) const
        {
            CheckReadable();
            return std::visit(std::forward<F>(fn), _view);
        }
        void Complete(Runtime::Completion);
        void Wait();
    };
}
