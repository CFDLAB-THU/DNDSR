#pragma once
#include "CFV/Plans/FiniteVolumeCellView.hpp"
#include "DNDS/Runtime/Execution/EagerArray.hpp"

namespace DNDS::Cauchy::CUDA::Pressure
{
    template <class T>
    using Scalars = Runtime::ArrayView<T, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    template <class T>
    using Pairs = Runtime::ArrayView<T, Runtime::AccessBoundsChecks, Runtime::FixedRows<2>>;
    template <class T>
    using Fields = Runtime::ArrayView<T, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>;
    void Clear(Runtime::ExecutionContext, Pairs<real>);
    template <class Geometry>
    void Accumulate(Runtime::ExecutionContext, Geometry, Fields<const real>, Scalars<const index>, Pairs<real>);
    void Reduce(Runtime::ExecutionContext, Scalars<const index>, Pairs<real>, Pairs<real>);
    void Compute(Runtime::ExecutionContext, Pairs<const real>, Scalars<const real>, Scalars<real>, Scalars<int>);
    void Offset(Runtime::ExecutionContext, Scalars<const index>, Scalars<const real>, Fields<real>);
}
