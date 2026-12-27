#pragma once
#include "Geom/Elements/Geometry/P1Queries.hpp"
#include <functional>

namespace DNDS::Geom::Cartesian
{
    class PreparedMeshSizing;
    struct SourcePose
    {
        ElementsGeometry::RigidPose pose;
        real travel = 0;
    };
    /// The callback is invoked per named binding. The radius encloses the
    /// entire material source about the origin, including points beyond walls.
    using SourceMotion = std::function<SourcePose(const std::string &, real)>;

}
