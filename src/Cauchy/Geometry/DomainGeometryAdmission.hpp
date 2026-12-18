#pragma once

namespace DNDS::Cauchy
{
    class FiniteVolume;
    class EquationSystem;

    /// Domain-level admission, before numerical state allocation. Standalone
    /// CFV plans may represent an empty active set; an evolving domain may not.
    /// Cartesian ACM components must either all have pressure anchors or form
    /// one closed component served by the existing scalar pressure gauge.
    void ValidateDomainGeometry(const FiniteVolume &finiteVolume, const EquationSystem &equation);
}
