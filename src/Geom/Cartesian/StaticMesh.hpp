#pragma once

#include "CartesianMeshSettings.hpp"
#include "Geom/SizeField/SizeField.hpp"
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

    /// Regional caps and whole-box exclusions, independent of solid masks.
    template <int dim>
    Sizing::SizeField<dim> RegionalSizing(const CartesianInput::CartesianMeshSettings &settings, uint64_t version);

    template <int dim>
    struct StaticMesh
    {
        CartesianCellSpace<dim> space;
        CartesianSolidMask<dim> solid;
    };

    /// Reapply analytic region, contact and interior sizing to the current
    /// distributed leaves. Preserve the frame, ordering and outer boundaries.
    /// Return the original space when the local cuts and keys are unchanged.
    template <int dim>
    CartesianCellSpace<dim> UpdateAnalyticalSizing(const CartesianCellSpace<dim> &current,
                                                   const CartesianInput::CartesianMeshSettings &settings);

    /// Collective static construction with optional solid-aware refinement.
    template <int dim>
    StaticMesh<dim> BuildStaticMesh(const CartesianInput::CartesianMeshSettings &settings,
                                    const std::shared_ptr<Runtime::CommunicationContext> &context,
                                    Diagnostics::SetupProgress progress = {}, bool profile = false);
}
