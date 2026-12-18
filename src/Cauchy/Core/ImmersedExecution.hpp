#pragma once

#include "Cauchy/Discretization/ImmersedWall.hpp"
#include "Cauchy/Implicit/NonlinearSolver.hpp"

namespace DNDS::Cauchy
{
    /// Transient storage for one trial. The endpoint uses the normal
    /// Domain solver. DIRK needs at most one distinct current stage.
    /// DITR retains the distinct middle operator across coupled sweeps.
    struct ImmersedExecution
    {
        struct Operator
        {
            int stage;
            FiniteVolume volume;
            std::shared_ptr<FiniteVolume::Workspace> workspace;
            std::shared_ptr<FiniteVolume::ReconstructionState> reconstruction;
            std::shared_ptr<NonlinearSolver> solver;
        };

        Runtime::Array<real> initialRate;
        std::vector<ImmersedStage> stages;
        std::optional<Operator> alternate;
        std::optional<EquationDofs> middleResidual;
    };
}
