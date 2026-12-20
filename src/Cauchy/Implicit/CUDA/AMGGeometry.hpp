#pragma once

#include "Cauchy/Discretization/FiniteVolumeStencil.hpp"
#include "Cauchy/Implicit/LinearPattern.hpp"

namespace DNDS::Cauchy::CUDA
{
    /// Copy the selected full-CSR rows into the compact rank-local upload buffer.
    void GatherAMGSlots(Runtime::ExecutionContext context, const Runtime::Array<int> &slots,
                        const Runtime::Array<real> &source, Runtime::Array<real> &destination);
    /** @brief Build the local geometric aggregation graph for flow AmgX.
     * @details Weights share the supplied CSR slot order. Each face contributes
     * area divided by center-to-center distance in its common periodic image.
     * Physical boundaries, solid neighbors and self-neighbors produce no edge.
     * Cartesian patch areas and centers are arithmetic stencil queries; no
     * per-cell metric arrays or alternative graph schedule are constructed. This completed
     * setup operation checks reciprocal strengths before returning the field.
     */
    Runtime::Array<real> BuildAMGGeometricWeights(Runtime::ExecutionContext context,
                                                  const FiniteVolumeStencilStorage::ReadAccess &stencil,
                                                  const LinearPatternStorage &pattern);
}
