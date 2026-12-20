#pragma once
#include "Cauchy/State/QueuedEquationOperations.hpp"
#include "CFV/Plans/FiniteVolumePlan.hpp"

namespace DNDS::Cauchy
{
    /// pMG's selected-component algebra and explicit equal-cell-order transfer.
    /// All value operations use the caller's compute lane; only CheckFrozen
    /// observes a compact result. Array ownership/leases stay in this layer.
    /// Full-state cycles allocate no frozen-component reduction scratch.
    /// A geometry-bound instance admits each level explicitly. Its immutable
    /// read is retained by queued operations; physical state copies preserve
    /// inactive bytes, while residual/correction arithmetic is active-only.
    class PolynomialMultigridOperations : public QueuedEquationOperations
    {
        struct Data;
        std::shared_ptr<Data> _data;

    public:
        PolynomialMultigridOperations() = default;
        /// Legacy explicitly all-active algebra without a mesh association.
        explicit PolynomialMultigridOperations(Runtime::ExecutionStream);
        /// Bind the existing numerical activity; no mask or metric is copied.
        PolynomialMultigridOperations(Runtime::ExecutionStream, CFV::FiniteVolumePlan);
        /// Setup-only admission of another p-level's DofSpace. Cell identity,
        /// order, placement and solid publication must equal the bound level.
        void BindLevel(const CFV::FiniteVolumePlan &) const;
        static index ComponentNumber(const EquationDofs &state) { return state.ComponentNumber(); }
        void Copy(EquationDofs &, const EquationDofs &) const;
        void CopyGuess(EquationDofs &out, const EquationDofs &input) const { Copy(out, input); }
        /// Residual/correction combinations write neutral inactive rows before
        /// reading either input. State additions preserve inactive bytes.
        void LinearCombination(EquationDofs &, real, const EquationDofs &, real, const EquationDofs &) const;
        void Axpy(EquationDofs &, real, const EquationDofs &) const;
        void CheckFrozen(const EquationDofs &, const EquationDofs &, const std::vector<index> &) const;
        void ProjectCorrection(EquationDofs &, const std::vector<index> &) const;
        void AddSelected(EquationDofs &, const EquationDofs &, const std::vector<index> &) const;
        /// Caller proves the levels have identical cell identity AND order.
        /// Distinct row-space handles are allowed only at this explicit edge;
        /// ordinary equation algebra continues requiring the same DofSpace.
        void CopyIdentityRows(const EquationDofs &input, EquationDofs &output) const;
        /// Residual restriction and correction prolongation use the same
        /// admitted cross-space map, with zeros instead of inactive input reads.
        void CopyActiveIdentityRows(const EquationDofs &input, EquationDofs &output) const;
    };
}
