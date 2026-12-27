#pragma once
#include "DNDS/Core/OptionalRef.hpp"
#include "DNDS/Runtime/Communication/RowTransfer.hpp"

namespace DNDS::CFV::Detail
{
    /// One unpublished parent permutation. Add retains array handles and
    /// copies any needed offsets. No domain communicates during registration.
    /// Destination owned rows become readable only after the joint Exchange.
    /// Empty control slots require no parent route.
    class ParentColumns
    {
        struct Data;
        std::unique_ptr<Data> _data;

    public:
        ParentColumns();
        ~ParentColumns();
        ParentColumns(ParentColumns &&) noexcept;
        ParentColumns &operator=(ParentColumns &&) noexcept;
        void Assign(const Runtime::RowTransferPlan &parents);
        template <class T>
        void Add(const Runtime::Array<T> &source, Runtime::Array<T> &destination, index width,
                 OptionalRef<const std::vector<index>> sourceOffsets = {},
                 OptionalRef<const std::vector<index>> destinationOffsets = {});

        /// Add variable children of owned cells, excluding both ghost suffixes.
        template <class I>
        index AddChildren(const Runtime::Array<real> &source, Runtime::Array<real> &destination, index width,
                          const Runtime::Array<I> &from, const Runtime::Array<I> &to);

        /// Collective on control. Each membership supplies the same typed
        /// column ordering, even on ranks with no local rows.
        static void Exchange(const MPIInfo &control, std::vector<ParentColumns> &slots);
    };
}
