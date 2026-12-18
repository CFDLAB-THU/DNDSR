#include "Cauchy/Discretization/FlowErrorOperator.hpp"
#include "Cauchy/Discretization/FiniteVolume.hpp"
#include "Cauchy/Discretization/CPU/FiniteVolumeStateKernels.hpp"
#include "Cauchy/Core/NumericalFailure.hpp"
#include "Cauchy/State/EquationArrayOperands.hpp"
#include "Geom/Quadratures/Quadrature.hpp"
#include "DNDS/Core/OMP.hpp"
#ifdef DNDS_USE_CUDA
#    include "Cauchy/Discretization/CUDA/FiniteVolumeStateKernels.hpp"
#endif

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    struct FlowErrorOperator::Data
    {
        FiniteVolume plan;
        R::ExecutionContext context;
        std::vector<NumericalResult<CPU::FlowErrorStatistics>> workers;
        std::optional<CFV::FiniteVolumePlan> geometry;
#ifdef DNDS_USE_CUDA
        R::Array<CUDA::FlowErrorReduction> partial, result;
        std::array<std::shared_ptr<const R::GlobalReductionBinding>, 3> sums;
        R::Array<unsigned int> completed;
#endif
        Data(FiniteVolume spatial, R::ExecutionContext where) : plan(std::move(spatial)), context(where)
        {
            DNDS_check_throw_info(plan.Device() == context.device && !plan.Equation().HasMixture() && !plan.Equation().IsACM(), "flow error operator requires matching placement and compressible perfect gas");
            constexpr int order = Geom::Elem::INT_ORDER_MAX;
            if (plan.Metrics().IsCartesian() || context.device != R::Device::Host())
                geometry.emplace(plan.Metrics().WithCellQuadratures({{order, false, true, true}}, context));
            if (context.device == R::Device::Host())
                return;
#ifdef DNDS_USE_CUDA
            DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA, "unsupported flow error backend");
            const index rows = plan.Metrics().NumCell();
            partial = R::Array<CUDA::FlowErrorReduction>(R::RowLayout::Dense(CUDA::StateReductionScratchRows(rows), 1), context.device);
            result = R::Array<CUDA::FlowErrorReduction>(R::RowLayout::Dense(1, 1), context.device);
            completed = R::Array<unsigned int>(R::RowLayout::Dense(1, 1), context.device);
            partial.SetName("flowError/partials", DNDS_ALLOCATION_SITE());
            result.SetName("flowError/result", DNDS_ALLOCATION_SITE());
            using Summary = CUDA::FlowErrorReduction;
            const auto &collectives = plan.Reductions();
            static_assert(sizeof(FlowState) == 5 * sizeof(real));
            sums[0] = collectives.BindInPlace<real>(result.Storage(), offsetof(Summary, errors), 10, R::Reduction::Sum);
            sums[1] = collectives.BindInPlace<real>(result.Storage(), offsetof(Summary, errors) + 2 * sizeof(FlowState), 5, R::Reduction::Max);
            sums[2] = collectives.BindInPlace<real>(result.Storage(), offsetof(Summary, volume), 1, R::Reduction::Sum);
            completed.SetName("flowError/completedBlocks", DNDS_ALLOCATION_SITE());
#else
            DNDS_check_throw_info(false, "CUDA flow error is not compiled");
#endif
        }
    };
    FlowErrorOperator::FlowErrorOperator(FiniteVolume spatial, R::ExecutionContext context)
        : _data(std::make_shared<Data>(std::move(spatial), context)) {}
    std::array<FlowState, 3> FlowErrorOperator::Evaluate(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                                         const EquationDofs &state, const FlowProfileSettings &profile, const FlowState &primitive, real time)
    {
        const auto retained = _data;
        std::array<FlowState, 3> errors{};
        real volume = 0;
        retained->plan.Metrics().Communication()->LocalStage([&]
                                                             {
        state.RequireSchema(retained->plan.Equation().Schema());
        DNDS_check_throw_info(engine.Owns(stream) && stream.Context().device == retained->context.device &&
            (retained->context.device == R::Device::Host() || stream.Context().stream == retained->context.stream) && state.Device() == retained->context.device &&
            state.Space().Same(retained->plan.Metrics().Space()) && std::isfinite(time), "flow error stream or state differs");
        const auto geometry = std::make_shared<CFV::FiniteVolumeRead>(retained->plan.Metrics().AcquireRead(stream.Context()));
        const auto quadrature = retained->geometry ? std::make_shared<CFV::CellQuadratureRead>(retained->geometry->AcquireVolumeQuadratureRead(Geom::Elem::INT_ORDER_MAX, stream.Context())) : nullptr;
        const auto gas = retained->plan.Equation().Gas();
        const auto frame = retained->plan.Motion().At(time);
        if (retained->context.device == R::Device::Host())
        {
            const auto mesh = !retained->plan.Metrics().IsCartesian() ? std::make_shared<Geom::MeshReadAccess>(retained->plan.AcquireMeshRead(Geom::MeshReadRequirements::CellFlux())) : nullptr;
            retained->workers.resize(OMP::DistributedThreads(), NumericalResult<CPU::FlowErrorStatistics>{CPU::FlowErrorStatistics{}});
            const auto result = std::make_shared<NumericalResult<CPU::FlowErrorStatistics>>(CPU::FlowErrorStatistics{});
            EquationArrayOperands::Inputs inputs;
            const auto mean = EquationArrayOperands::AddInput(state, inputs);
            index flowBlock = -1;
            for (index i = 0; i < state.BlockNumber(); ++i) if (state.Schema().blocks[i].name == "flow") flowBlock = i;
            DNDS_check_throw_info(flowBlock >= 0, "flow error needs a flow block");
            R::SubmitArrayBatch(engine, stream, [retained, geometry, quadrature, mesh, mean, flowBlock, result, profile, primitive, gas, frame, time](auto, auto input, auto)
            {
                const EquationArrayOperands::Binding::ReadBlocks blocks{mean, input};
                if (mesh)
                    *result = CPU::MeasureFlowError(mesh->HostView(), geometry->HostView(), blocks.Block(flowBlock).owned,
                        profile, primitive, gas, time, frame, {retained->workers.data(), index(retained->workers.size())});
                else
                    quadrature->VisitTyped([&](auto points) { geometry->VisitCells([&](auto cells) {
                        using Q = decltype(points); using C = decltype(cells);
                        if constexpr ((std::is_same_v<Q, CFV::StoredCellQuadratureView> && std::is_same_v<C, CFV::StoredFiniteVolumeCellView>) ||
                                      (std::is_same_v<Q, CFV::CartesianCellQuadratureView<2>> && std::is_same_v<C, CFV::CartesianFiniteVolumeCellView<2>>) ||
                                      (std::is_same_v<Q, CFV::CartesianCellQuadratureView<3>> && std::is_same_v<C, CFV::CartesianFiniteVolumeCellView<3>>))
                            *result = CPU::MeasureFlowError(points, cells, blocks.Block(flowBlock).owned, profile, primitive, gas, time, frame,
                                {retained->workers.data(), index(retained->workers.size())});
                        else DNDS_check_throw_info(false, "flow error quadrature differs from cell geometry"); }); });
            }, std::move(inputs), EquationArrayOperands::Outputs{});
            engine.Synchronize();
            const auto value = RequireNumericalSuccess(*result, "flow error oracle");
            errors = value.errors; volume = value.volume;
        }
        else
        {
#ifdef DNDS_USE_CUDA
            const auto parameters = PrepareFlowProfile(profile);
            R::SubmitArrays(engine, stream, [retained, geometry, quadrature, parameters, primitive, gas, frame = frame.KernelParameters(), time](auto context, auto means, auto partial, auto result, auto completed)
            {
                quadrature->VisitTyped([&](auto points) {
                    using Q = decltype(points);
                    CUDA::TypedFlowProfileQuadrature<Q> sampling{points, {}};
                    if constexpr (std::is_same_v<Q, CFV::StoredCellQuadratureView>)
                        geometry->VisitCells([&](auto cells) {
                            if constexpr (std::is_same_v<decltype(cells), CFV::StoredFiniteVolumeCellView>) sampling.storedVolumes = cells.volume;
                            else DNDS_check_throw_info(false, "stored flow error quadrature differs from cell geometry"); });
                    CUDA::MeasureFlowError(context, sampling, means, parameters, primitive, gas, frame, time, partial, result, completed); });
            }, R::ReadAs<R::TableRows>(state.CoupledField().Owned()), R::WriteAs<R::FixedRows<1>>(retained->partial),
                R::WriteAs<R::FixedRows<1>>(retained->result), R::WriteAs<R::FixedRows<1>>(retained->completed));
            for (const auto &reduction : retained->sums)
                reduction->Submit(engine, stream);
            engine.Synchronize();
            const auto host = retained->result.To(R::Device::Host(), stream.Context());
            const auto read = host.Read();
            const auto value = read.View()(0, 0);
            RequireNumericalSuccess(value.status, "flow error oracle");
            errors = value.errors; volume = value.volume;
#else
            DNDS_check_throw_info(false, "CUDA flow error is not compiled");
#endif
        } });
        if (stream.Context().device == R::Device::Host())
        {
            const auto &collectives = retained->plan.Reductions();
            volume = collectives.Value<R::Reduction::Sum>(volume);
            collectives.Reduce<R::Reduction::Sum>(SpanView<real>{errors[0].data(), 5});
            collectives.Reduce<R::Reduction::Sum>(SpanView<real>{errors[1].data(), 5});
            collectives.Reduce<R::Reduction::Max>(SpanView<real>{errors[2].data(), 5});
        }
        DNDS_check_throw_info(std::isfinite(volume) && volume > 0, "flow error requires positive global active volume");
        for (int j = 0; j < 5; ++j)
        {
            errors[0][j] /= volume;
            errors[1][j] = std::sqrt(errors[1][j] / volume);
        }
        return errors;
    }
}
