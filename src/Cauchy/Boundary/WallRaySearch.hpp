#pragma once

#include "Cauchy/Boundary/WallModelExchange.hpp"
#include "Cauchy/Config/WallRaySearchSettings.hpp"

namespace DNDS::CFV
{
    class FiniteVolumePlan;
}
namespace DNDS::Geom
{
    struct UnstructuredMesh;
}
namespace DNDS::Cauchy
{
    class BoundarySystem;
}

namespace DNDS::Cauchy::WallModel
{
    /// Collective setup using the host geometry on its final partition.
    /// Only the resulting station and donor tables survive this call.
    WallTables BuildWallRayTables(Geom::UnstructuredMesh &mesh, const CFV::FiniteVolumePlan &metrics,
                                  const BoundarySystem &boundary, const WallRaySearchSettings &search,
                                  real length, Runtime::ExecutionContext placement = {});
}
