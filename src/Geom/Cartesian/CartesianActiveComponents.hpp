#pragma once

#include "CartesianSolid.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"

namespace DNDS::Geom::Cartesian
{
    struct ActiveComponentSummary
    {
        uint64_t components = 0, anchoredComponents = 0;
        uint64_t globalLocalComponents = 0, rounds = 0;
        uint64_t localComponents = 0, localBoundaryIncidences = 0, localRemoteComponents = 0;
    };

    struct ActiveComponentInput
    {
        const TreeOverset::ActiveCellFaces &faces;
        std::vector<uint8_t> ownedAnchors{};
        uint64_t maximumRounds = 0;
    };

    /// Independent face graphs in agreed slot order. Borrow the immutable
    /// host projections until return. Nonmembers supply nullopt, including on
    /// a control-only rank. A member with no rows still supplies its faces.
    /// One cell halo discovers remote fragments for every mesh. A second,
    /// compressed route serves all label rounds. The controller owns both
    /// buffers until each round completes. Convergence, caps and totals are
    /// independent per slot. A rejected member rejects the entire batch.
    std::vector<std::optional<ActiveComponentSummary>> FindActiveComponentsBatch(
        const std::shared_ptr<Runtime::CommunicationContext> &control,
        const std::vector<std::optional<ActiveComponentInput>> &inputs);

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
        std::vector<std::optional<ActiveComponentInput>> inputs;
        MPI::LocalStage(MPIInfo(context->Communicator()), [&]
                        {
            mask.ValidateFor(space);
            DNDS_check_throw_info(mask.GetDevice() == Runtime::Device::Host(),
                                  "active-component setup requires host solid metadata");
            inputs.emplace_back(ActiveComponentInput{mask.Faces(), ownedAnchors, maximumRounds}); });
        return FindActiveComponentsBatch(context, inputs).front().value();
    }
}
