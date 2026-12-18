#pragma once

#include "CartesianSolid.hpp"

namespace DNDS::Geom::Cartesian
{
    struct ActiveComponentSummary
    {
        uint64_t components = 0, anchoredComponents = 0;
        uint64_t globalLocalComponents = 0, rounds = 0;
        uint64_t localComponents = 0, localBoundaryIncidences = 0, localRemoteComponents = 0;
    };

    namespace ComponentDetail
    {
        ActiveComponentSummary Analyze(const TreeOverset::ActiveCellFaces &faces,
                                       const std::vector<uint8_t> &ownedAnchors, uint64_t maximumRounds);
    }

    /// Collective CPU setup on the mesh domain. Face-connected active cells
    /// include periodic self/repeated incidences. Optional binary owned flags
    /// mark anchors; flags on holes have no effect. This helper has no pressure
    /// or boundary-condition policy and retains no per-cell component cache.
    ///
    /// Owned union-find collapses local components. One ordinary cell halo
    /// discovers their remote IDs; subsequent ordinary halos exchange only
    /// component labels and anchor bits. At most globalLocalComponents rounds
    /// (including the final unchanged round) are required. A nonzero caller
    /// cap may reject earlier, collectively, without publishing partial counts.
    template <int dim>
    ActiveComponentSummary FindActiveComponents(const CartesianCellSpace<dim> &space,
                                                const CartesianSolidMask<dim> &mask,
                                                const std::vector<uint8_t> &ownedAnchors = {},
                                                uint64_t maximumRounds = 0)
    {
        const auto context = space.Mesh().Topology().Context();
        context->LocalStage([&]
                            {
            mask.ValidateFor(space);
            DNDS_check_throw_info(mask.GetDevice() == Runtime::Device::Host(),
                                  "active-component setup requires host solid metadata"); });
        return ComponentDetail::Analyze(mask.Faces(), ownedAnchors, maximumRounds);
    }
}
