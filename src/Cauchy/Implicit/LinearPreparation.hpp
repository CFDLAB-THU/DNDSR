#pragma once

#include "Cauchy/Implicit/LinearSolver.hpp"

namespace DNDS::Cauchy
{
    class FiniteVolume;

    /// Prepare independent operators in the controller's domain/stage order.
    /// Absent groups and combined rank-local operators leave empty slots.
    /// Every member supplies its slot even when its local partition is empty.
    class LinearPreparation final
    {
    public:
        struct Input
        {
            const FiniteVolume &plan;
            std::shared_ptr<LinearProblemContext> problem;
            const EquationDofs &prototype;
            LinearSolveSettings settings;
            LinearExecution execution;
            /// IndependentLinearSystems owns the global products and
            /// finite admission. Such slots must not be solved standalone.
            bool coordinated = false;
        };

        static std::vector<std::unique_ptr<DofLinearSolver>> Build(
            const MPIInfo &control, std::vector<std::optional<Input>> inputs);
    };
}
