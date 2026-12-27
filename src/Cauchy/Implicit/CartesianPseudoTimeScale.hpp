#pragma once

#include "CFV/Plans/FiniteVolumePlan.hpp"
#include <functional>
#include <optional>
#include <vector>

namespace DNDS::Cauchy
{
    class FiniteVolume;
    class RankExecution;
    struct PseudoTimeInput
    {
        const FiniteVolume &plan;
    };
    /// All control ranks pass the same ordered slots. Only nonmembers omit
    /// an input. A Cartesian member with no owned cells still exchanges its
    /// halo. Absent, unstructured and zero-pass slots return no field.
    std::vector<std::optional<Runtime::Array<real>>> PreparePseudoTimeScales(
        const Runtime::CommunicationContext &control, RankExecution &rank,
        const std::vector<std::optional<PseudoTimeInput>> &slots);

    /// Setup controller for an implicit numerical level. Only a Cartesian
    /// level with a positive pass count needs a separate field.
    std::optional<Runtime::Array<real>> PreparePseudoTimeScale(const FiniteVolume &, Runtime::ExecutionContext);
    /// Static-geometry setup of the ordinary Euler pseudo-time min filter.
    /// Storage is a solver auxiliary, independent of reconstruction coordinates.
    /// Matching collectives use only the existing cell halo; holes are identity
    /// rows and are excluded from fluid-neighbor averages. Domain solvers
    /// provide their configured halo binder, including both DITR stages.
    /// A standalone metrics plan uses its own default transport.
    Runtime::Array<real> BuildCartesianPseudoTimeScale(
        const CFV::FiniteVolumePlan &geometry, Runtime::ExecutionContext context,
        const std::function<Runtime::TransferBinding(CFV::FVField &)> &bindHalo = {});
}
