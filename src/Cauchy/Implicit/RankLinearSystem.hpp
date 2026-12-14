#pragma once

#include "Cauchy/Implicit/NonlinearSolver.hpp"
#include "Cauchy/Interface/InterfaceDiagnostics.hpp"

namespace DNDS::Cauchy
{
    /// One immutable linearization, valid through the group correction.
    /// Held domains still provide the physical means for remote donor rows.
    struct DomainLinearRows
    {
        const FiniteVolume &fv;
        const EquationDofs &state, &defect;
        const AuxiliaryValues &auxiliary;
        const ImplicitSettings &settings;
        real residualScale;
        std::function<void(LinearProblemContext &, JacobianAssemblyMap)> assemble;
        std::function<void(const EquationDofs &, const Linear::LinearIterationReport &)> apply;
    };

    /// Static row permutation, interface incidence and persistent increment halo.
    /// The standard LinearSolver owns all provider-specific setup and iteration.
    class RankLinearSystem
    {
        struct Data;
        std::unique_ptr<Data> _data;

    public:
        RankLinearSystem(const SimulationConfig &, const DomainPlacement &, std::vector<InterfaceDonorRow>, real stageTime = 0);
        ~RankLinearSystem();
        void UpdateTolerances(const ImplicitLinearSettings &);
        LinearWork Work() const;
        void Correct(const std::vector<DomainLinearRows> &);
    };
}
