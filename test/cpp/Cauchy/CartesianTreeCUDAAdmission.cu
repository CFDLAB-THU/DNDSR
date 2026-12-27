#include "CartesianTreeFixture.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeRHSKernels.hpp"
#include "Cauchy/Discretization/CUDA/FiniteVolumeBoundaryKernels.hpp"
#include "DNDS/Runtime/Execution/CUDAStream.hpp"
#include "DNDS/Runtime/Execution/KernelArguments.hpp"
#include <cuda_runtime.h>

namespace
{
    namespace T = CartesianTreeCauchyTest;
    namespace K = DNDS::Cauchy::CUDA;
    namespace F = DNDS::CFV;
    // Boundary requests embed their point basis by value. This guard covers
    // both Cartesian dimensions without raising the shared launch budget or
    // adding a device metadata upload to each boundary update.
    static_assert([]
                  {
        T::R::CheckKernelArgumentBudget<K::BoundaryTraceRequestT<T::C::CartesianFiniteVolumeStencilView<2>>>();
        T::R::CheckKernelArgumentBudget<K::BoundaryTraceRequestT<T::C::CartesianFiniteVolumeStencilView<3>>>();
        return true; }());
    template <class Value>
    T::R::Array<Value> Filled(T::I rows, T::I width, const Value &value, T::R::ExecutionContext context)
    {
        T::R::Array<Value> host(T::R::RowLayout::Dense(rows, width));
        {
            auto write = host.Write();
            for (T::I row = 0; row < rows; ++row)
                for (T::I col = 0; col < width; ++col)
                    write.View()(row, col) = value;
        }
        return host.To(context.device, context);
    }
}

TEST_CASE("Cartesian CUDA face admission validates optional operands even for an empty selected set")
{
    const T::R::ExecutionContext context{T::TestDevice(), nullptr};
    T::Fixture<2> fixture(false, T::Solid::None, 0, false, false, 0);
    F::FiniteVolumeMetricOptions options;
    options.integrationOrder = options.faceIntegrationOrder = 1;
    const auto host = F::FiniteVolumePlan::ConstructMetrics(fixture.space, fixture.mask, options);
    const auto metric = host.Placed(context.device, context);
    const auto metricRead = metric.AcquireRead(context);
    const T::I owned = metric.NumCell(), local = metric.NumCellProc(), faces = metric.NumFaceProc();
    auto offsets = Filled<F::LocalIndex>(owned + 1, 1, 0, context);
    auto faceIds = Filled<T::C::LocalIndex>(faces, 1, 0, context);
    const auto offsetsRead = offsets.Read(context);
    const auto faceIdsRead = faceIds.Read(context);
    K::CartesianRHSGeometry<2> geometry;
    metricRead.VisitTyped([&](const auto &view)
                          {
        if constexpr (std::is_same_v<std::decay_t<decltype(view)>, F::CartesianFiniteVolumeView<2>>)
        {
            geometry.stencil.metric = T::C::CartesianStencilMetricView<2>::From(view);
            geometry.stencil.topology.numerical = view.NumericalTopology();
        }
        else FAIL("expected real Cartesian metric publication"); });
    geometry.stencil.jacobianOffsets = offsetsRead.View<T::R::FixedRows<1, 1>>();
    geometry.stencil.stencilFaces = faceIdsRead.View<T::R::FixedRows<1, 1>>();
    T::C::PerfectGasBoundaryParameters extrapolate;
    extrapolate.kind = T::C::BoundaryKind::Extrapolate;
    auto conditions = Filled<T::C::PerfectGasBoundaryParameters>(1, 1, extrapolate, context);
    const auto conditionsRead = conditions.Read(context);
    geometry.conditions = conditionsRead.View<T::R::FixedRows<1>>();
    // Real mesh/solid/rule owners stay live. Empty selection intentionally
    // needs no routing records and launches no numerical kernel: this checks
    // public launch admission, including the empty-rank/core-phase contract.
    const K::RHSGeometryPublication published(geometry, context);
    const auto equation = T::C::EquationSystem::Resolve(T::C::EquationSettings{});
    T::C::ThermalPolicy thermal(equation, 1e-12, 1e-12, 0, 1e-12);
    K::RHSKernelParameters parameter;
    parameter.physics = T::C::PerfectGasSpatialParameters::FromEquation(equation, 2);
    parameter.thermal = thermal.View();
    auto parameters = Filled<K::RHSKernelParameters>(1, 1, parameter, context);
    const auto parameterRead = parameters.Read(context);
    auto mean = Filled<double>(owned, 5, 1, context), ghost = Filled<double>(local - owned, 5, 1, context);
    auto high = Filled<double>(faces, 5, T::Sentinel, context), low = Filled<double>(faces, 5, T::Sentinel, context);
    auto badLow = Filled<double>(faces + 1, 5, T::Sentinel, context);
    auto prepared = Filled<double>(local, 2, 1, context), badPrepared = Filled<double>(local + 1, 2, 1, context);
    auto wave = Filled<double>(owned, 1, 1, context), ghostWave = Filled<double>(local - owned, 1, 1, context);
    auto badWave = Filled<double>(owned, 2, 1, context);
    auto pressure = Filled<double>(owned, 2, 1, context), ghostPressure = Filled<double>(local - owned, 2, 1, context);
    auto badPressure = Filled<double>(owned, 1, 1, context);
    auto incoming = Filled<double>(faces, 5, 1, context), badIncoming = Filled<double>(faces, 4, 1, context);
    auto status = Filled<DNDS::NumericalStatus>(faces, 1, {}, context);
    auto counts = Filled<T::I>(faces, 1, 0, context);
    auto badCounts = Filled<T::I>(faces + 1, 1, 0, context);
    const auto meanRead = mean.Read(context), ghostRead = ghost.Read(context);
    const auto preparedRead = prepared.Read(context), badPreparedRead = badPrepared.Read(context);
    const auto waveRead = wave.Read(context), ghostWaveRead = ghostWave.Read(context), badWaveRead = badWave.Read(context);
    const auto pressureRead = pressure.Read(context), ghostPressureRead = ghostPressure.Read(context), badPressureRead = badPressure.Read(context);
    const auto incomingRead = incoming.Read(context), badIncomingRead = badIncoming.Read(context);
    const K::RHSIndices none{T::R::RowSelectionShape::AllRows(0), {}};
    K::RHSKernelControls controls;
    controls.dimension = 2;
    controls.components = 5;
    controls.direct = controls.firstOrder = true;
    controls.mapping = K::RHSFaceMapping::Thread;
    controls.fluxPolicy.rusanov = true;
    controls.fluxPolicy.required = T::C::Riemann::RequiredInputs(T::C::Riemann::Solver::Rusanov);
    K::RHSFields fields;
    fields.mean = {meanRead.View<T::R::UniformTableRows>(), ghostRead.View<T::R::UniformTableRows>()};
    {
        auto highWrite = high.Write(context), lowWrite = low.Write(context), badLowWrite = badLow.Write(context);
        auto statusWrite = status.Write(context);
        auto countsWrite = counts.Write(context), badCountsWrite = badCounts.Write(context);
        K::RHSFaceOutputs output{highWrite.View<T::R::TableRows>(), {}, {}, statusWrite.View<T::R::FixedRows<1>>(), countsWrite.View<T::R::FixedRows<1>>()};
        const auto evaluate = [&](const auto &choice, const auto &input, const auto &result)
        {
            K::EvaluateFluxFaces(context, published, parameterRead.View<T::R::FixedRows<1>>(), choice, input, result, none, true);
        };
        CHECK_NOTHROW(evaluate(controls, fields, output));
        for (int defect = 0; defect < 11; ++defect)
        {
            INFO("optional operand defect=", defect);
            auto choice = controls;
            auto input = fields;
            auto result = output;
            if (defect == 0)
                choice.dimension = 3;
            if (defect == 1)
                choice.primitiveGradient = true;
            if (defect == 2)
                choice.produceLow = true;
            if (defect == 3)
            {
                choice.produceLow = true;
                result.low = badLowWrite.View<T::R::TableRows>();
            }
            if (defect == 4)
            {
                input.hasPreparedMean = true;
                input.preparedMean = badPreparedRead.View<T::R::TableRows>();
            }
            if (defect == 5 || defect == 6)
            {
                choice.useStencil = choice.fluxPolicy.transverseSignal = true;
                if (defect == 6)
                {
                    input.hasWave = true;
                    input.waveJump = {badWaveRead.View<T::R::UniformTableRows>(), ghostWaveRead.View<T::R::UniformTableRows>()};
                }
            }
            if (defect == 7 || defect == 8)
            {
                choice.useStencil = choice.fluxPolicy.pressureStencil = true;
                if (defect == 8)
                {
                    input.hasPressure = true;
                    input.pressureMinimum = {badPressureRead.View<T::R::UniformTableRows>(), ghostPressureRead.View<T::R::UniformTableRows>()};
                }
            }
            if (defect == 9)
            {
                input.hasIncoming = true;
                input.incoming = badIncomingRead.View<T::R::TableRows>();
            }
            if (defect == 10)
                result.fallbackCounts = badCountsWrite.View<T::R::FixedRows<1>>();
            CHECK_THROWS(evaluate(choice, input, result));
            CHECK_NOTHROW(evaluate(controls, fields, output));
        }
        // A missing count array has exactly the required extent on empty ranks.
        auto missingCounts = output;
        missingCounts.fallbackCounts = {};
        if (faces)
            CHECK_THROWS(evaluate(controls, fields, missingCounts));
        else
            CHECK_NOTHROW(evaluate(controls, fields, missingCounts));
        // Matching optional operands are admitted after every rejected call;
        // presence flags and fields must agree even with no selected work.
        controls.produceLow = controls.useStencil = true;
        controls.fluxPolicy.transverseSignal = controls.fluxPolicy.pressureStencil = true;
        fields.hasPreparedMean = fields.hasWave = fields.hasPressure = fields.hasIncoming = true;
        fields.preparedMean = preparedRead.View<T::R::TableRows>();
        fields.waveJump = {waveRead.View<T::R::UniformTableRows>(), ghostWaveRead.View<T::R::UniformTableRows>()};
        fields.pressureMinimum = {pressureRead.View<T::R::UniformTableRows>(), ghostPressureRead.View<T::R::UniformTableRows>()};
        fields.incoming = incomingRead.View<T::R::TableRows>();
        output.low = lowWrite.View<T::R::TableRows>();
        CHECK_NOTHROW(evaluate(controls, fields, output));
        REQUIRE(cudaStreamSynchronize(DNDS::Runtime::CUDAStream(context)) == cudaSuccess);
    }
    for (const auto *array : {&high, &low})
    {
        const auto downloaded = array->To(T::R::Device::Host(), context);
        const auto read = downloaded.Read();
        for (T::I row = 0; row < faces; ++row)
            for (T::I col = 0; col < 5; ++col)
                CHECK(read.View()(row, col) == T::Sentinel);
    }
}
