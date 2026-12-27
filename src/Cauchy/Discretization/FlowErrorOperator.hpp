#pragma once
#include "Cauchy/State/EquationDofs.hpp"
#include "Cauchy/Config/SimulationConfig.hpp"
#include "DNDS/Runtime/Execution/EagerEngine.hpp"

namespace DNDS::Cauchy
{
    class FiniteVolume;
    /// Analytic flow-five cell-average error over the active owned partition.
    /// Unstructured CPU retains its existing oracle; Cartesian and CUDA borrow
    /// retained high-order quadrature (shared reference rules on Cartesian) and
    /// evaluates the same quadrature/order and rigid-frame transformations.
    /// The plan pins geometry generations through its metric facade. No full
    /// field is downloaded. Evaluate drains, aggregates on the domain comm and
    /// normalizes L1/L2/Linf at this explicit reporting boundary.
    /// A zero global active volume is rejected instead of dividing by zero.
    class FlowErrorOperator
    {
        struct Data;
        std::shared_ptr<Data> _data;

    public:
        FlowErrorOperator(FiniteVolume, Runtime::ExecutionContext);
        struct Partial
        {
            std::array<FlowState, 3> errors{};
            real volume = 0;
        };
        /// Raw L1, squared L2, Linf and active volume before any reduction.
        Partial Local(Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                      const EquationDofs &, const FlowProfileSettings &, const FlowState &, real time);
        std::array<FlowState, 3> Evaluate(Runtime::EagerEngine &, const Runtime::ExecutionStream &,
                                          const EquationDofs &, const FlowProfileSettings &, const FlowState &primitive, real time);
    };
}
