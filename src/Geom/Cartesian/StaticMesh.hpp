#pragma once

#include "CartesianMeshSettings.hpp"
#include "CartesianSolid.hpp"
#include "Geom/Boundary/PreparedBoundaryQueries.hpp"
#include "DNDS/Diagnostics/SetupProgress.hpp"

namespace DNDS::Geom::Cartesian
{
    /// Read one immutable material surface with the same labels and query
    /// budgets for Cartesian sizing, static masks and immersed geometry.
    PreparedBoundaryQueries ReadCartesianWall(int dim, const CartesianInput::CartesianWallSettings &settings,
                                              const std::shared_ptr<Runtime::CommunicationContext> &context);

    DyadicTree::BalanceMode StaticBalance(const CartesianInput::CartesianMeshSettings &settings);

    template <int dim>
    struct StaticMesh
    {
        CartesianCellSpace<dim> space;
        CartesianSolidMask<dim> solid;
    };

    /// Collective static construction with optional solid-aware refinement.
    template <int dim>
    StaticMesh<dim> BuildStaticMesh(const CartesianInput::CartesianMeshSettings &settings,
                                    const std::shared_ptr<Runtime::CommunicationContext> &context,
                                    Diagnostics::SetupProgress progress = {}, bool profile = false);
}
