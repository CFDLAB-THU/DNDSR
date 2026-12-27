#pragma once

#include "Cauchy/Boundary/WallModelExchange.hpp"
#include "Cauchy/Config/WallRaySearchSettings.hpp"
#include <filesystem>
#include <optional>
#include <vector>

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
    /// Borrowed inputs for one stationary mesh on its final partition.
    /// A nonempty archive supplies the local tables instead of tracing rays.
    struct WallRayInput
    {
        Geom::UnstructuredMesh &mesh;
        const CFV::FiniteVolumePlan &metrics;
        const BoundarySystem &boundary;
        const WallRaySearchSettings &search;
        real length;
        Runtime::ExecutionContext placement = {};
        std::filesystem::path archive = {};
    };

    /// Read this member's archive and describe its donor route locally.
    /// Route admission belongs to BuildWallRayBatch.
    WallTables ReadWallArchive(const WallRayInput &input, Runtime::RowTransferPlan::KnownRows &route);

    /// All control ranks supply the same slot order. Leave a nonmember
    /// empty, but supply the input for a mesh member with no owned cells.
    /// Only the resulting station tables and mesh-local donor routes survive.
    std::vector<std::optional<WallTables>> BuildWallRayBatch(
        const MPIInfo &control, const std::vector<std::optional<WallRayInput>> &slots);

    /// Single-mesh convenience wrapper over the same setup phases.
    WallTables BuildWallRayTables(Geom::UnstructuredMesh &mesh, const CFV::FiniteVolumePlan &metrics,
                                  const BoundarySystem &boundary, const WallRaySearchSettings &search,
                                  real length, Runtime::ExecutionContext placement = {});
}
