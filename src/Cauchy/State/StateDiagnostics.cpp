#include "Cauchy/State/StateDiagnostics.hpp"
#include "Cauchy/State/EquationArrayOperands.hpp"
#include "Cauchy/State/CPU/StatePropertiesKernels.hpp"
#include "Cauchy/Core/NumericalFailure.hpp"
#include "Cauchy/Physics/PointWorkerContexts.hpp"
#include "DNDS/Core/OMP.hpp"
#include "DNDS/MPI/CollectiveStage.hpp"
#ifdef DNDS_USE_CUDA
#    include "Cauchy/State/CUDA/StateDiagnosticsKernels.hpp"
#endif

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    using namespace EquationArrayOperands;
    struct StateDiagnostics::Data
    {
        CFV::FiniteVolumePlan metrics;
        // Optional standalone compatibility override. A local measurement
        // neither creates a reduction context nor binds a global operation.
        std::optional<NumericalReductions> reductions;
        EquationSystem equation;
        R::ExecutionContext context;
        std::optional<Physics::Chemistry::ChemicalWorkerPool> workers;
#ifdef DNDS_USE_CUDA
        R::Array<CUDA::StateDiagnosticSummary> partial, result;
        R::Array<unsigned int> completed;
        std::optional<R::Array<real>> boundsPartial, boundsResult;
#endif
        Data(CFV::FiniteVolumePlan geometry, EquationSystem physics, R::ExecutionContext where,
             std::optional<Physics::Chemistry::ChemicalWorkerPool> pool)
            : metrics(std::move(geometry)), equation(std::move(physics)), context(where), workers(std::move(pool))
        {
            DNDS_check_throw_info(metrics.Device() == context.device && bool(workers) == equation.HasMixture(), "diagnostic placement or physics worker mismatch");
            if (context.device == R::Device::Host())
                return;
#ifdef DNDS_USE_CUDA
            DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && !equation.HasMixture(), "CUDA diagnostics require perfect gas or constant-density ACM");
            partial = R::Array<CUDA::StateDiagnosticSummary>(R::RowLayout::Dense(CUDA::StateDiagnosticScratchRows(metrics.NumCell()), 1), context.device);
            result = R::Array<CUDA::StateDiagnosticSummary>(R::RowLayout::Dense(1, 1), context.device);
            completed = R::Array<unsigned int>(R::RowLayout::Dense(1, 1), context.device);
            partial.SetName("diagnostics/partials", DNDS_ALLOCATION_SITE());
            result.SetName("diagnostics/result", DNDS_ALLOCATION_SITE());
            completed.SetName("diagnostics/completedBlocks", DNDS_ALLOCATION_SITE());
#else
            DNDS_check_throw_info(false, "CUDA diagnostics are not compiled");
#endif
        }
    };
    StateDiagnostics::StateDiagnostics(CFV::FiniteVolumePlan geometry, EquationSystem equation, R::ExecutionContext context,
                                       std::optional<Physics::Chemistry::ChemicalWorkerPool> workers, std::optional<NumericalReductions> reductions)
        : _data(std::make_shared<Data>(std::move(geometry), std::move(equation), context, std::move(workers)))
    {
        if (reductions)
            _data->reductions = *reductions;
    }

    void StateDiagnostics::PrepareBounds() const
    {
#ifdef DNDS_USE_CUDA
        if (_data->context.device == R::Device::Host())
            return;
        const index width = 2 * index(_data->equation.Schema().LogicalComponents().size());
        if (!_data->boundsPartial)
        {
            _data->boundsPartial.emplace(R::RowLayout::Dense(CUDA::StateDiagnosticScratchRows(_data->metrics.NumCell()), width), _data->context.device);
            _data->boundsResult.emplace(R::RowLayout::Dense(1, width), _data->context.device);
            _data->boundsPartial->SetName("diagnostics/stateBoundsPartials", DNDS_ALLOCATION_SITE());
            _data->boundsResult->SetName("diagnostics/stateBoundsResult", DNDS_ALLOCATION_SITE());
        }
#endif
    }
    std::vector<real> StateDiagnostics::LocalBounds(R::LocalCompute compute,
                                                    const EquationDofs &mean) const
    {
        const auto retained = _data;
        const auto context = compute.Context();
        mean.RequireSchema(retained->equation.Schema());
        DNDS_check_throw_info(context.device == mean.Device() &&
                                  context.device == retained->context.device &&
                                  (context.device == R::Device::Host() || context.stream == retained->context.stream) &&
                                  mean.Space().Same(retained->metrics.Space()),
                              "state bounds stream, space or residency differs");
        const index width = 2 * mean.ComponentNumber();
        std::vector<real> bounds(size_t(width), 0);
        Inputs inputs;
        const auto means = AddInput(mean, inputs);
        const auto geometry = std::make_shared<CFV::FiniteVolumeRead>(retained->metrics.AcquireRead(context));
        if (context.device == R::Device::Host())
        {
            const auto buffer = std::make_shared<std::vector<real>>(size_t(width + width * OMP::DistributedThreads()));
            compute.SubmitArrayBatch([geometry, means, buffer, width](auto, auto input, auto)
                                     {
                const auto components = means.Components(input);
                geometry->VisitCells([&](auto cells) { CPU::MeasureStateBounds(components.View(), cells, {buffer->data(), width},
                                        {buffer->data() + width, index(buffer->size()) - width}); }); }, std::move(inputs), Outputs{});
            compute.Record().WaitHost();
            std::copy_n(buffer->begin(), width, bounds.begin());
        }
#ifdef DNDS_USE_CUDA
        else
        {
            mean.CoupledField();
            PrepareBounds();
            compute.SubmitArrayBatch([retained, geometry, means](auto launch, auto input, auto, auto partial, auto result, auto completed)
                                     { geometry->VisitCells([&](auto cells)
                                                            { CUDA::MeasureStateBounds(launch, Table(input[means.firstSlot]), cells, partial, result, completed); }); }, std::move(inputs), Outputs{}, std::make_tuple(R::WriteAs<R::TableRows>(*retained->boundsPartial), R::WriteAs<R::TableRows>(*retained->boundsResult), R::WriteAs<R::FixedRows<1>>(retained->completed)));
            compute.Record().WaitHost();
            const auto host = retained->boundsResult->To(R::Device::Host(), context);
            const auto read = host.Read();
            for (index j = 0; j < width; ++j)
                bounds[j] = read.View()(0, j);
        }
#endif
        return bounds;
    }
    std::vector<real> StateDiagnostics::MeasureBounds(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                                      const EquationDofs &mean) const
    {
        std::vector<real> bounds;
        const auto reductions = _data->reductions ? *_data->reductions : NumericalReductions(_data->metrics.Communication());
        reductions.LocalStage([&]
                              { bounds = LocalBounds({engine, stream}, mean); });
        const index width = index(bounds.size());
        reductions.Reduce<R::Reduction::Max>(SpanView<real>{bounds.data(), width});
        for (index j = 0; j < width; j += 2)
            bounds[j] = -bounds[j];
        return bounds;
    }

    std::array<real, 14> StateDiagnostics::Evaluate(R::LocalCompute compute,
                                                    const EquationDofs &mean, const EquationDofs &residual) const
    {
        mean.RequireCompatible(residual);
        const auto retained = _data;
        mean.RequireSchema(retained->equation.Schema());
        DNDS_check_throw_info(compute.Context().device == retained->context.device &&
                                  (retained->context.device == R::Device::Host() || compute.Context().stream == retained->context.stream) && mean.Device() == retained->context.device &&
                                  mean.Space().Same(retained->metrics.Space()),
                              "diagnostic stream, space or residency differs");
        const auto geometry = std::make_shared<CFV::FiniteVolumeRead>(retained->metrics.AcquireRead(compute.Context()));
        Inputs inputs;
        const auto means = AddInput(mean, inputs), rhs = AddInput(residual, inputs);
        index flowBlock = -1;
        for (index iBlock = 0; iBlock < mean.BlockNumber(); ++iBlock)
            if (mean.Schema().blocks[iBlock].name == "flow")
                flowBlock = iBlock;
        DNDS_check_throw_info(flowBlock >= 0, "diagnostics require the flow block");
        if (retained->context.device == R::Device::Host())
        {
            struct Result
            {
                std::array<real, 14> values{};
                NumericalStatus status;
            };
            const auto result = std::make_shared<Result>();
            result->values[2] = result->values[3] = result->values[13] = std::numeric_limits<real>::max();
            compute.SubmitArrayBatch([retained, geometry, result, means, rhs, flowBlock](auto, auto input, auto)
                                     {
                auto workers = MakeCPUPointWorkers<CPU::StatePropertiesWorker>(retained->equation, retained->workers, {});
                const Binding::ReadBlocks blocks{means, input};
                std::optional<EquationBlockReadView> species;
                for (index iBlock = 0; iBlock < means.state.BlockNumber(); ++iBlock)
                    if (means.state.Schema().blocks[iBlock].name == "species") species = blocks.Block(iBlock);
                const auto components = rhs.Components(input);
                result->status = geometry->VisitCells([&](auto cells) { return CPU::AccumulateStateDiagnostics(blocks.Block(flowBlock), species, components.View(), cells,
                    {workers.data(), index(workers.size())},
                    {result->values.data(), index(result->values.size())}); }); }, std::move(inputs), Outputs{});
            compute.Record().WaitHost();
            RequireNumericalSuccess(result->status, "AccumulateStateDiagnostics");
            if (retained->equation.IsACM())
                result->values[13] = std::numeric_limits<real>::quiet_NaN();
            return result->values;
        }
#ifdef DNDS_USE_CUDA
        mean.CoupledField();
        residual.CoupledField();
        compute.SubmitArrayBatch([retained, geometry, means, rhs](auto context, auto input, auto, auto partial, auto result, auto completed)
                                 { geometry->VisitCells([&](auto cells)
                                                        { CUDA::AccumulateStateDiagnostics(context, Table(input[means.firstSlot]), Table(input[rhs.firstSlot]),
                                                                                           cells, retained->equation.IsACM() ? std::nullopt : std::optional{retained->equation.Gas()}, partial, result, completed); }); }, std::move(inputs), Outputs{}, std::make_tuple(R::WriteAs<R::FixedRows<1>>(retained->partial), R::WriteAs<R::FixedRows<1>>(retained->result), R::WriteAs<R::FixedRows<1>>(retained->completed)));
        compute.Record().WaitHost();
        const auto host = retained->result.To(R::Device::Host(), compute.Context());
        const auto read = host.Read();
        const auto value = read.View()(0, 0);
        RequireNumericalSuccess(value.status, "AccumulateStateDiagnostics");
        std::array<real, 14> result{};
        result[0] = value.mass;
        result[1] = value.energy;
        result[4] = value.squaredResidual;
        result[10] = value.squaredContinuity;
        result[11] = value.integratedPressure;
        result[2] = value.densityMinimum;
        result[3] = value.pressureMinimum;
        result[13] = retained->equation.IsACM() ? std::numeric_limits<real>::quiet_NaN() : value.temperatureMinimum;
        return result;
#else
        DNDS_check_throw_info(false, "CUDA diagnostics are not compiled");
        return {};
#endif
    }
}
