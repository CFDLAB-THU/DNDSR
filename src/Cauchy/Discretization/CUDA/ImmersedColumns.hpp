#pragma once
#include "Cauchy/Discretization/ImmersedColumnKernels.hpp"
namespace DNDS::Cauchy::CUDA
{
    template <class T>
    using ColumnInput = Runtime::ArrayView<const T, Runtime::AccessBoundsChecks, Runtime::FixedRows<1, 1>>;
    template <class T>
    using ColumnTable = Runtime::ArrayView<T, Runtime::AccessBoundsChecks, Runtime::UniformTableRows>;
    void EvaluateImmersedColumns(Runtime::ExecutionContext, PerfectGas, ColumnInput<ImmersedColumn>,
                                 ColumnInput<WallModel::PointRow>, ColumnTable<const real>, ColumnTable<real>,
                                 WallModel::MixedControls, ColumnTable<const real>, ImmersedStationSampling);
    void PackImmersedSamples(Runtime::ExecutionContext, SpanView<const ImmersedPolynomialPoint>,
                             ColumnTable<const real>, ColumnTable<const real>, ColumnTable<real>);
    void ProjectImmersedFlux(Runtime::ExecutionContext, ColumnInput<ImmersedFluxRow>, ColumnInput<ImmersedFluxWeight>,
                             ColumnTable<const real>, ColumnTable<const real>, ColumnTable<real>);
}
