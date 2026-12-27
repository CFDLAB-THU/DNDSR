#pragma once

#include "CFV/Plans/ImmersedConstraints.hpp"
#include "DNDS/Runtime/Array/Array.hpp"
#include "Geom/Access/GeometryRows.hpp"

namespace DNDS::CFV::Detail
{
    /// Offsets refer to a single immutable row of the variable-width array.
    /// Free and constrained scalar maps are shared across components, except
    /// for different slip normals, which require a joint momentum block.
    struct ImmersedRow
    {
        index cell = -1;
        uint32_t wallSlots = 0;
        ImmersedLaw law = ImmersedLaw::NoSlip;
        int constrained = 0, coupling = 0, sites = 0, count = 0;
        int freeRank = 0, constrainedRank = 0;
        real gamma = 0, rt = 0;
        DNDS_HD_INLINE bool OnWall(int slot) const { return (wallSlots & (1u << slot)) != 0; }
    };

    struct ImmersedRowView
    {
        Geom::GeometryRows<ImmersedRow, 1> rows;
        Geom::IncidenceRows<real> maps;
        DNDS_HD_INLINE index Find(index cell) const
        {
            if (!rows.data)
                return -1;
            index lo = 0, hi = rows.RowCount();
            while (lo < hi)
            {
                const auto mid = lo + (hi - lo) / 2;
                if (rows(mid, 0).cell < cell)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            return lo < rows.RowCount() && rows(lo, 0).cell == cell ? lo : -1;
        }
    };

    struct ImmersedRows
    {
        Runtime::Array<ImmersedRow> rows;
        Runtime::Array<real> maps;
        ImmersedRows Placed(Runtime::Device device, Runtime::ExecutionContext context) const
        {
            return {rows.To(device, context), maps.To(device, context)};
        }
        struct Read
        {
            Runtime::Array<ImmersedRow>::ReadLease rows;
            Runtime::Array<real>::ReadLease maps;
            Read(const ImmersedRows &owner, Runtime::ExecutionContext context)
                : rows(owner.rows.Read(context)), maps(owner.maps.Read(context)) {}
            ImmersedRowView View() const DNDS_LIFETIME_BOUND { return {Geom::ReadGeometryRows<1>(rows), Geom::ReadIncidenceRows(maps)}; }
            void Complete(const Runtime::Completion &done)
            {
                rows.Complete(done);
                maps.Complete(done);
            }
        };
    };

    struct ImmersedObservation
    {
        Eigen::VectorXd basis;
        Geom::tPoint normal = Geom::tPoint::Zero();
        real weight = 1;
        bool wall = false;
    };

    class ImmersedRowBuilder
    {
        std::vector<ImmersedRow> _rows;
        std::vector<std::vector<real>> _maps;

    public:
        // Direct maps multiply the differences in incidence order. Modal
        // maps multiply the raw uncontracted right hand side in physical units.
        void Direct(ImmersedRow row, const std::vector<ImmersedObservation> &observations,
                    real h, real relative, real absolute);
        void Modal(ImmersedRow row, const std::vector<ImmersedObservation> &observations,
                   const Eigen::MatrixXd &diagonal, real penalty, real relative, real absolute);
        void AppendBlock(ImmersedRowBuilder &&block);
        ImmersedRows Finish() const;
    };
}
