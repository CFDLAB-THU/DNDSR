#pragma once

#include "DNDS/Core/OptionalRef.hpp"

namespace DNDS::Cauchy
{
    struct DomainState;
    struct DomainExecution;
    struct ImmersedStage;
    struct SpatialLease;
    class NonlinearSolver;

    /// Borrowed DITR operands. The session owns the spatial lease through
    /// publication. Returning the descriptor neither advances the method
    /// nor starts an exchange. The stage controller owns both operations.
    struct CoupledStageRate
    {
        int stage;
        DomainState &state;
        DomainExecution &execution;
        NonlinearSolver &solver;
        SpatialLease &lease;
        OptionalRef<const ImmersedStage> extension;

        void PublishLocal() const;
        /// Only the single moving IBM domain can submit this provider.
        /// Every member participates, including holders of no target rows.
        void PublishExtended() const;
    };
}
