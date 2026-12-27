#pragma once
#include "Cauchy/Implicit/InterfaceBlocks.hpp"
#include "Cauchy/Implicit/CUDA/LinearBlockKernels.hpp"

namespace DNDS::Cauchy::CUDA::Combined
{
    struct Sample
    {
        index row, column, slot, auxiliary;
        InterfaceMetric metric;
    };
    struct Group
    {
        index begin, end;
    };
    template <class T>
    using Flags = Runtime::ArrayView<T, Runtime::AccessBoundsChecks, Runtime::FixedRows<1>>;
    using Blocks = Algebra::BlockMatrixArrayView<real>;
    void Clear(Runtime::ExecutionContext, Flags<int>, MatrixWriteRows);
    void Gather(Runtime::ExecutionContext, SpanView<const index>, bool, VectorReadRows, VectorReadRows,
                MatrixWriteRows, MatrixWriteRows, Flags<int>, MatrixWriteRows);
    void Scatter(Runtime::ExecutionContext, SpanView<const index>, VectorReadRows, MatrixWriteRows);
    void Accumulate(Runtime::ExecutionContext, SpanView<const Group>, SpanView<const Sample>,
                    InterfacePhysics, real, VectorReadRows, VectorReadRows, VectorReadRows, MatrixWriteRows, Blocks, Flags<int>);
    void Project(Runtime::ExecutionContext, Flags<const int>, MatrixWriteRows);
}
