#pragma once

#include "Cauchy/Implicit/NonlinearSolver.hpp"
#include "Cauchy/Core/DomainExecutionContext.hpp"

namespace DNDS::Cauchy
{
    class PolynomialMultigrid;
    /// Set up endpoint and midpoint operators in stable domain slots.
    /// Every participating stage already owns its means and reconstruction.
    /// No candidate is published until all local allocations, pressure
    /// prerequisites and independent solver providers have succeeded.
    class NonlinearPreparation final
    {
    public:
        struct Input
        {
            const FiniteVolume &plan;
            EquationDofs &state;
            std::shared_ptr<FiniteVolume::ReconstructionState> reconstruction;
            std::shared_ptr<FiniteVolume::Workspace> workspace;
            DomainExecutionContext context;
            const DomainSettings &settings;
            Algebra::ComponentSelection residual;
            std::shared_ptr<const real> pressureGauge;
        };
        static std::vector<std::unique_ptr<NonlinearSolver>> Build(
            const std::shared_ptr<Runtime::CommunicationContext> &control, RankExecution &rank,
            const std::vector<std::optional<Input>> &inputs);
        /// Use the same slots and unpublished solvers returned by Build.
        /// Coarse operators share one preparation schedule across all
        /// temporal slots and depths. Empty control ranks join every round.
        static std::vector<std::unique_ptr<PolynomialMultigrid>> BuildHierarchies(
            const std::shared_ptr<Runtime::CommunicationContext> &control, RankExecution &rank,
            const std::vector<std::optional<Input>> &inputs, const std::vector<std::unique_ptr<NonlinearSolver>> &fine);
    };
}
