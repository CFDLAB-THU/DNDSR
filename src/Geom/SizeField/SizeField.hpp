#pragma once

#include "Geom/Geometry/AxisAlignedBox.hpp"
#include "Geom/Geometry/AnalyticRegion.hpp"
#include <functional>
#include <optional>
#include <vector>

namespace DNDS::Geom::Sizing
{
    struct SizeEnvelope
    {
        double lower = 0, upper = 0;
        uint64_t version = 0;
    };

    /// Pure local query. Bounds enclose requested size over the WHOLE box.
    /// The producer prepares any distributed support before calling the field.
    /// A callback cannot enter MPI. The factory captures an immutable snapshot.
    template <int dim>
    using SizeField = std::function<SizeEnvelope(const AxisAlignedBox<dim> &)>;

    // Definitions and validation live in a strict-arithmetic translation unit,
    // so caller-selected numerical fast-math cannot erase NaN admission checks.
    template <int dim>
    SizeField<dim> ConstantSize(double size, uint64_t version = 1);
    /// Present only for factory-certified, spatially constant fields.
    template <int dim>
    std::optional<SizeEnvelope> ConstantEnvelope(const SizeField<dim> &field);
    template <int dim>
    SizeField<dim> BoxSize(AxisAlignedBox<dim> region, double inside, double outside, uint64_t version = 1);
    template <int dim>
    SizeField<dim> RegionSize(AnalyticRegion region, double inside, double outside, uint64_t version = 1);
    template <int dim>
    SizeField<dim> MinimumSizeField(std::vector<SizeField<dim>> providers, uint64_t version);
}
