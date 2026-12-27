#pragma once

#include "DNDS/Runtime/Array/ArrayView.hpp"

namespace DNDS::Geom
{
    /// Geometry records have a native contiguous pitch, independent of
    /// solution layout. The owning read retains both data and row metadata.
    template <class T, size_t Width, bool Checked = Runtime::AccessBoundsChecks>
    using GeometryRows = Runtime::ArrayView<const T, Checked, Runtime::FixedRows<Width, Width>>;

    template <class T>
    using IncidenceRows = Runtime::ArrayView<const T, Runtime::AccessBoundsChecks, Runtime::CSRRows>;

    /// Validate the physical shape even on empty ranks. A generic Runtime
    /// projection can also accept equivalent uniform CSR rows, which would
    /// hide an invalid publication and require a host scan on every read.
    template <size_t Width, bool Checked = Runtime::AccessBoundsChecks, class Lease>
    auto ReadGeometryRows(const Lease &lease DNDS_LIFETIME_BOUND)
    {
        using Rows = Runtime::FixedRows<Width, Width>;
        Rows::Validate(lease.Layout());
        return lease.template View<Rows, Checked>();
    }

    template <class Lease>
    auto ReadIncidenceRows(const Lease &lease DNDS_LIFETIME_BOUND)
    {
        Runtime::CSRRows::Validate(lease.Layout());
        return lease.template View<Runtime::CSRRows>();
    }
}
