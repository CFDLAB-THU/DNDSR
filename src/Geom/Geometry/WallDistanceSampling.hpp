#pragma once

#include "Geom/Geometry/Geometric.hpp"
#include <functional>
#include <optional>

namespace DNDS::Geom
{
    /// Local query on an owned Cartesian leaf in a frozen assembly.
    /// Empty is a certified absence of material support. An unresolved
    /// location is an error, never an empty result.
    struct WallDistanceSampling
    {
        struct Coverage
        {
            // Owned active centers, volume points and face points.
            std::array<index, 3> total{}, uncovered{};
        };
        std::function<std::optional<real>(index, const tPoint &)> sample;
        std::function<void(const Coverage &)> report;
    };
}
