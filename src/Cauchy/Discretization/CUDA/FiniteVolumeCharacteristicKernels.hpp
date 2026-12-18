#pragma once

#include "Cauchy/Discretization/FiniteVolumeStencil.hpp"
#include "Cauchy/Physics/PerfectGasCharacteristics.hpp"

namespace DNDS::Cauchy::CUDA
{
    using CharacteristicOutput = Runtime::ArrayView<real, Runtime::AccessBoundsChecks, Runtime::TableRows>;
    /// Immutable shared stencil descriptor, uploaded once during placement.
    /// The first numerical parent defines the evaluation frame, including solid walls.
    template <class Stencil>
    struct CharacteristicGeometryT
    {
        Runtime::ArrayView<const Stencil, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> stencil;
        void ValidateDevice(Runtime::Device device) const
        {
            stencil.ValidateDevice(device);
        }
    };
    using CharacteristicGeometry = CharacteristicGeometryT<FiniteVolumeStencilView>;
    /** @brief Enqueue the perfect-gas flow-five characteristic producer.
     * @details Operands remain retained by the enclosing operator. Outputs are
     * full canonical-face tables of 25 column-major values; unused faces are
     * identity. No RANS scalar is transformed. Status/fallback are per face;
     * the controller checks/reduces them at an existing segment boundary.
     * Invalid physical states write identity plus failure, not a successful
     * fallback. The optional inverse-residual componentwise fallback preserves
     * the CPU policy. CFV inverse diagnostics are separate and off by default.
     * Normally enqueue producer then WBAP on the same stream, without a drain.
     */
    template <class Stencil>
    void PrepareFaceCharacteristicMatrices(Runtime::ExecutionContext, CharacteristicGeometryT<Stencil>,
                                           Runtime::PairReadView<real, Runtime::AccessBoundsChecks, Runtime::TableRows> mean,
                                           PerfectGas gas, CharacteristicOutput forward, CharacteristicOutput inverse,
                                           Runtime::ArrayView<NumericalStatus, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> status,
                                           Runtime::ArrayView<int, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> fallback,
                                           bool checkInverse = false);
    inline void PrepareFaceCharacteristicMatrices(Runtime::ExecutionContext c, CharacteristicGeometry g,
                                                  Runtime::PairReadView<real, Runtime::AccessBoundsChecks, Runtime::TableRows> m, PerfectGas p,
                                                  CharacteristicOutput l, CharacteristicOutput r,
                                                  Runtime::ArrayView<NumericalStatus, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> s,
                                                  Runtime::ArrayView<int, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> f, bool check = false)
    {
        PrepareFaceCharacteristicMatrices<FiniteVolumeStencilView>(c, g, m, p, l, r, s, f, check);
    }
    /// Deterministic integer summary; partial rows = min(256, ceil(faces/128)),
    /// with at least one row for an empty mesh. Result has one row. No host wait.
    void ReduceCharacteristicFallbacks(Runtime::ExecutionContext,
                                       Runtime::ArrayView<const int, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> flags,
                                       Runtime::ArrayView<index, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> partial,
                                       Runtime::ArrayView<index, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>> result);
}
