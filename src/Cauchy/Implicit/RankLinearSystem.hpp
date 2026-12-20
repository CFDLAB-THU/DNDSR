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
        std::optional<Physics::Chemistry::ChemicalWorkerPool> workers = {};
    };

    /// Static row permutation, interface incidence and persistent increment halo.
    /// The standard LinearSolver owns all provider-specific setup and iteration.
    class RankLinearSystem
    {
        struct Data;
        std::unique_ptr<Data> _data;
        std::unique_ptr<Data> _endpoint;

    public:
        RankLinearSystem(const SimulationConfig &, const DomainPlacement &, std::vector<InterfaceDonorRow>, real stageTime = 0);
        ~RankLinearSystem();
        /// Prepare an independent graph with the current collective solve controls.
        /// The old graph remains usable until the caller publishes the replacement.
        std::unique_ptr<RankLinearSystem> WithDonors(const SimulationConfig &, std::vector<InterfaceDonorRow>, real time) const;
        /// A moving DITR endpoint can change both donor addresses and frames.
        void SetEndpoint(const SimulationConfig &, std::vector<InterfaceDonorRow>, real time);
        void UpdateTolerances(const ImplicitLinearSettings &);
        LinearWork Work() const;
        void Correct(const std::vector<DomainLinearRows> &, int coupledStage = 0);
    };
}
