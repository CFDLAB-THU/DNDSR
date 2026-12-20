#pragma once
#include "Cauchy/Core/Domain.hpp"
#include "Cauchy/Interface/InterfaceDiagnostics.hpp"

namespace DNDS::Cauchy::Pressure
{
    /// One stable weak-component representative. A negative domain denotes
    /// inactive storage. The key uses the canonical cell ID inside the anchor.
    struct Label
    {
        index domain = -1, cell = -1;
        bool referenced = false;
    };
    using Membership = std::vector<std::vector<Label>>;
    Membership Resolve(const SimulationConfig &, const DomainPlacement &,
                       const std::vector<std::unique_ptr<Domain>> &, const std::vector<InterfaceDonorRow> &);
}
