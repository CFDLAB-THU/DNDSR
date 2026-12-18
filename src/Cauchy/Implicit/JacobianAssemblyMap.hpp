#pragma once
#include "DNDS/Core/RowRanges.hpp"

namespace DNDS::Cauchy
{
    class FiniteVolume;
    class LinearProblemContext;

    /// Borrowed for one assembly. A default view preserves the original
    /// domain numbering. A combined view omits inactive rows and redirects
    /// ordinary neighbor blocks into the union with directed donor columns.
    class JacobianAssemblyMap
    {
        friend class RankLinearSystem;
        const FiniteVolume *_source = nullptr;
        const LinearProblemContext *_target = nullptr;
        const index *_rows = nullptr;
        const index *const *_slots = nullptr;

        JacobianAssemblyMap(const FiniteVolume &source, const LinearProblemContext &target,
                            const index *rows, const index *const *slots)
            : _source(&source), _target(&target), _rows(rows), _slots(slots) {}

    public:
        constexpr JacobianAssemblyMap() = default;
        bool Matches(const FiniteVolume &source, const LinearProblemContext &target) const
        {
            return _source == &source && _target == &target;
        }
        DNDS_DEVICE_CALLABLE explicit operator bool() const { return _source != nullptr; }
        DNDS_DEVICE_CALLABLE index Row(index cell) const { return _rows ? _rows[cell] : cell; }
        DNDS_DEVICE_CALLABLE index Slot(index cell, index slot) const { return _slots ? _slots[cell][slot] : slot; }
    };
}
