#pragma once
#include "Cauchy/Implicit/NonlinearNormSum.hpp"
#include "Cauchy/Implicit/NonlinearOperators.hpp"

namespace DNDS::Cauchy
{
    class FiniteVolume;
    /// Explicit controller for one standalone scalar pressure datum.
    /// Repeated multidomain corrections use CorrectionBatch. The controller
    /// owns the admission and transport slots. Numerical operators see only
    /// the local partial and the ordered result, never a reduction capability.
    class ScalarPressureControl
    {
        CFV::FiniteVolumePlan geometry;
        NumericalReductions reductions;
        std::shared_ptr<NonlinearNormSum> pressureSlot;
        std::optional<index> globalActiveCells;
        void RequirePressureDomain(const Runtime::ExecutionStream &);

    public:
        explicit ScalarPressureControl(const FiniteVolume &);
        real Mean(const NonlinearOperators &, Runtime::EagerEngine &, const Runtime::ExecutionStream &, const EquationDofs &);
        void Project(const NonlinearOperators &, Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                     EquationDofs &, real target, std::shared_ptr<NonlinearNormSum> queued = {});
    };
}
