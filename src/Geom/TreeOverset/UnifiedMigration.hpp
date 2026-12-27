#pragma once

#include "Geom/TreeOverset/NativeMigration.hpp"
#include "Geom/TreeOverset/UnifiedPartition.hpp"
#include <string_view>

namespace DNDS::Geom::TreeOverset
{
    /// Detached placement for one admitted overset proposal. Solid rows
    /// move even if the BG cuts do not change. In that case tree retains
    /// its publication and leaves is empty. Cell routes are in FG slot order
    /// on the coupling communicator, including slots absent on this rank.
    template <int dim>
    struct UnifiedMigration
    {
        using Tree = DyadicTree::DistributedDyadicTree<dim>;
        Tree tree;
        std::vector<MaterialCell> solid;
        std::vector<NativeMigrationResult> foreground;
        std::optional<Runtime::RowTransferPlan> leaves;
        std::vector<Runtime::RowTransferPlan> cells;
        Setup::ExchangeCounters solidMigration, backgroundMigration;

        /// Supply the same ordered body table on all ranks with placement
        /// targets from NativeForegroundTargets for this proposal. A missing
        /// mesh has no targets. The checkpoint is the same local
        /// validation hook as in PrepareNativeMigrations. It never submits
        /// communication. Sources and field slots stay unchanged on rejection.
        static UnifiedMigration Prepare(
            const std::shared_ptr<Runtime::CommunicationContext> &coupling,
            const UnifiedPartition<dim> &proposal, const std::vector<NativeMigrationInput> &inputs,
            int ghostLayers, bool keepCellRoutes, const std::function<void(std::string_view)> &checkpoint = {});
    };
}
