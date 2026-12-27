#include "Cauchy/Implicit/NonlinearOperators_Internal.hpp"

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    using namespace NonlinearOperatorDetail;
    NonlinearOperators::Data::Data(CFV::FiniteVolumePlan metrics, AdmissibilityPolicy bounds, R::ExecutionContext where, std::optional<R::Array<real>> scale,
                                   R::MetadataBuffer<uint8_t> constraints)
        : context(where), geometry(std::move(metrics)), policy(std::move(bounds)), wallConstraints(std::move(constraints)), meanCheck(geometry, policy, context),
          emptySmoothScale(R::RowLayout::Dense(0, 1), context.device), cartesianSmoothScale(std::move(scale))
    {
        DNDS_check_throw_info(context.device == geometry.Device(), "nonlinear operator geometry placement differs");
        emptySmoothScale.SetName("nonlinear/optional/smoothScale", DNDS_ALLOCATION_SITE());
        if (cartesianSmoothScale)
            CheckScalar(*cartesianSmoothScale);
        const auto view = policy.View();
        flowFirst = view.thermal.flowFirst;
        speciesFirst = view.thermal.speciesFirst;
        independent = view.thermal.independent;
        ransFirst = view.ransFirst;
        DNDS_check_throw_info(wallConstraints.empty() || (wallConstraints.GetDevice() == context.device &&
                                                          index(wallConstraints.size()) == geometry.NumCell() && ransFirst >= 0),
                              "invalid wall-function constraint layout");
        if (context.device == R::Device::Host())
            return;
#ifdef DNDS_USE_CUDA
        const int flowWidth = flowFirst < 0 ? 4 : 5;
        DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA && independent == 0 &&
                                  view.thermal.components == flowWidth + view.rans.components,
                              "nonlinear CUDA operators require flow4 or flow5 with optional RANS");
        const index rows = geometry.NumCell();
        partial = R::Array<CUDA::NonlinearSummary>(R::RowLayout::Dense(CUDA::NonlinearScratchRows(rows), 1), context.device);
        summary = R::Array<CUDA::NonlinearSummary>(R::RowLayout::Dense(1, 1), context.device);
        partial.SetName("nonlinear/reduction/partials", DNDS_ALLOCATION_SITE());
        summary.SetName("nonlinear/reduction/summary", DNDS_ALLOCATION_SITE());

#else
        Unavailable{}();
#endif
    }
    NonlinearOperators::NonlinearOperators(CFV::FiniteVolumePlan geometry, AdmissibilityPolicy policy, R::ExecutionContext context,
                                           std::optional<R::Array<real>> scale, R::MetadataBuffer<uint8_t> wallConstraints)
        : _data(std::make_shared<Data>(std::move(geometry), std::move(policy), context, std::move(scale), std::move(wallConstraints)))
    {
    }
    void NonlinearOperators::Data::Check(R::LocalCompute compute, const EquationDofs &state) const
    {
        state.Validate();
        DNDS_check_throw_info(compute.Context().device == context.device && (context.device == R::Device::Host() || compute.Context().stream == context.stream) &&
                                  state.Device() == context.device && state.Space().Same(geometry.Space()) && state.ComponentNumber() == policy.View().thermal.components,
                              "nonlinear operator stream, shape, space or placement differs");
        if (context.device != R::Device::Host())
            DNDS_check_throw_info(state.CoupledField().Owned().Layout().Kind() == R::RowLayoutKind::Table,
                                  "nonlinear CUDA operators require combined AoS");
    }
    void NonlinearOperators::Data::CheckPair(const EquationDofs &input, const EquationDofs &output) const
    {
        input.RequireCompatible(output);
        EquationDofOperations::RequireDistinct(input, output);
        if (context.device != R::Device::Host())
            DNDS_check_throw_info(output.CoupledField().Owned().Layout().Kind() == R::RowLayoutKind::Table,
                                  "nonlinear CUDA output requires combined AoS");
    }
    void NonlinearOperators::Data::CheckScalar(const R::Array<real> &array) const
    {
        DNDS_check_throw_info(array.GetDevice() == context.device && array.RowCount() == geometry.NumCell() &&
                                  !array.Layout().IsVariable() && array.Layout().Width() == 1,
                              "nonlinear scalar field shape or placement differs");
    }
    void NonlinearOperators::ValidateMeans(R::LocalCompute compute, const EquationDofs &state) const
    {
        _data->Check(compute, state);
        RequireNumericalSuccess(_data->meanCheck.Evaluate(compute, state), "ValidateMeanState");
    }

    void NonlinearOperators::SubmitMeanCheck(R::LocalCompute compute, const EquationDofs &state, IterationChecks &checks) const
    {
        _data->Check(compute, state);
        _data->meanCheck.Submit(compute, state, checks);
    }

    std::vector<real> NonlinearOperators::AssembleDefect(R::LocalCompute compute,
                                                         const EquationDofs &mean, const EquationDofs &residual, const EquationDofs &constant, EquationDofs &output,
                                                         real inverseDt, real rhsScale, SpanView<const uint8_t> active, int normOrder, bool measureNorm) const
    {
        return SubmitDefect(compute, mean, residual, constant, output, inverseDt, rhsScale, active, normOrder, measureNorm)();
    }
    std::function<std::vector<real>()> NonlinearOperators::SubmitDefect(R::LocalCompute compute,
                                                                        const EquationDofs &mean, const EquationDofs &residual, const EquationDofs &constant, EquationDofs &output,
                                                                        real inverseDt, real rhsScale, SpanView<const uint8_t> active, int normOrder, bool measureNorm, std::shared_ptr<LocalNorm> partialNorm, OptionalRef<IterationChecks> checks) const
    {
        _data->Check(compute, mean);
        _data->Check(compute, residual);
        _data->Check(compute, constant);
        for (const auto *input : {&mean, &residual, &constant})
            _data->CheckPair(*input, output);
        DNDS_check_throw_info(std::isfinite(inverseDt) && inverseDt >= 0 && std::isfinite(rhsScale) && rhsScale >= 0 && (normOrder == 1 || normOrder == 2),
                              "invalid nonlinear defect coefficients");
        const auto selection = Selection(active, mean.ComponentNumber());
        Inputs inputs;
        Outputs outputs;
        const auto u = AddInput(mean, inputs), r = AddInput(residual, inputs), b = AddInput(constant, inputs), y = AddOutput(output, outputs);
        auto geometry = std::make_shared<CFV::FiniteVolumeRead>(_data->geometry.AcquireRead(compute.Context()));
        const bool onHost = compute.Context().device == R::Device::Host();
        const auto accumulation = mean.Schema().AccumulationKind();
        const auto masks = _data->wallConstraints;
        const auto first = _data->ransFirst;
        auto host = [geometry = onHost ? std::move(geometry) : std::shared_ptr<CFV::FiniteVolumeRead>{}, u, r, b, y, selection, masks, first, accumulation, inverseDt, rhsScale, normOrder, measureNorm](auto input, auto output, Result &result)
        {
            const auto mean = u.Layout(input), residual = r.Layout(input), constant = b.Layout(input);
            const auto target = y.Layout(output);
            result.status = geometry->VisitCells([&](auto cells)
                                                 { return CPU::AssembleDefect(mean.Descriptor(), residual.Descriptor(), constant.Descriptor(), target.Descriptor(),
                                                                              cells, accumulation, inverseDt, rhsScale, selection.HostView(), normOrder, measureNorm,
                                                                              {result.norms.data(), index(result.norms.size())}, {result.workerSums.data(), index(result.workerSums.size())},
                                                                              {masks.empty() ? nullptr : masks.data(), first}); });
        };
#ifdef DNDS_USE_CUDA
        auto device = [geometry = !onHost ? std::move(geometry) : std::shared_ptr<CFV::FiniteVolumeRead>{}, u, r, b, y, selection, masks, first, accumulation, inverseDt, rhsScale, normOrder, measureNorm](auto context, auto input, auto output, auto scratch, auto summary)
        { auto selected = DeviceSelection(selection);
          selected.wall = {masks.empty() ? nullptr : masks.View(context.device).data(), first};
          geometry->VisitCells([&](auto cells)
                               { return CUDA::AssembleDefect(context, cells, Table(input[u.firstSlot]), Table(input[r.firstSlot]), Table(input[b.firstSlot]),
                                                             Table(output[y.firstSlot]), selected, inverseDt, rhsScale, normOrder, measureNorm, scratch, summary,
                                                             accumulation); }); };
#else
        Unavailable device;
#endif
        const bool continuity = measureNorm && accumulation == PhysicalAccumulationKind::ConstantDensityVelocityPressure;
        auto observe = _data->SubmitReduction(compute, mean.ComponentNumber() + continuity, std::move(inputs), std::move(outputs), std::move(host), std::move(device), std::move(partialNorm), checks);
        return [observe = std::move(observe)]
        { return observe().norms; };
    }
    std::pair<R::Buffer, R::Buffer> NonlinearOperators::DeviceAlpha() const
    {
#ifdef DNDS_USE_CUDA
        DNDS_check_throw_info(_data->context.device.space == R::MemorySpace::CUDA, "local CUDA alpha summary required");
        auto summary = _data->summary.Storage();
        return {summary.Subspan(offsetof(CUDA::NonlinearSummary, limited), sizeof(index)),
                summary.Subspan(offsetof(CUDA::NonlinearSummary, minimum), sizeof(real))};
#else
        throw std::logic_error("CUDA nonlinear operators are not compiled");
#endif
    }
    std::function<std::vector<real>()> NonlinearOperators::SubmitLocalPressure(R::LocalCompute compute, const EquationDofs &state, std::shared_ptr<LocalNorm> local) const
    {
        _data->Check(compute, state);
        DNDS_check_throw_info(state.Schema().AccumulationKind() == PhysicalAccumulationKind::ConstantDensityVelocityPressure,
                              "pressure gauge requires an ACM state");
        Inputs reads;
        const auto pressure = AddInput(state, reads);
        auto geometry = std::make_shared<CFV::FiniteVolumeRead>(_data->geometry.AcquireRead(compute.Context()));
        const bool onHost = compute.Context().device == R::Device::Host();
        auto host = [geometry = onHost ? std::move(geometry) : std::shared_ptr<CFV::FiniteVolumeRead>{}, pressure](auto input, auto, Result &result)
        {
            const auto field = pressure.Components(input);
            result.status = geometry->VisitCells([&](auto metric)
                                                 { return OMP::SumRows(field.View().RowCount(), SpanView<real>{result.norms.data(), 2},
                                                                       {result.workerSums.data(), index(result.workerSums.size())}, [&](index i, SpanView<real> sums) -> NumericalStatus
                                                                       {
                    if (!metric.IsActive(i)) return {};
                    const real volume = metric.GetCellVol(i);
                    sums[0] += volume * field.View()(i, 3);
                    sums[1] += volume;
                    return {}; }); });
        };
#ifdef DNDS_USE_CUDA
        auto device = [geometry = !onHost ? std::move(geometry) : std::shared_ptr<CFV::FiniteVolumeRead>{}, pressure](auto context, auto input, auto, auto scratch, auto summary)
        { geometry->VisitCells([&](auto cells)
                               { return CUDA::PressureGaugeSum(context, cells, Table(input[pressure.firstSlot]), scratch, summary); }); };
#else
        Unavailable device;
#endif
        auto observe = _data->SubmitReduction(compute, 1, std::move(reads), {}, std::move(host), std::move(device), std::move(local));
        return [observe = std::move(observe)]
        { return observe().norms; };
    }
    void NonlinearOperators::SubmitPressureShift(R::LocalCompute compute,
                                                 EquationDofs &candidate, real pressureMean, const R::Array<real> &sum) const
    {
        _data->Check(compute, candidate);
        DNDS_check_throw_info(std::isfinite(pressureMean) && sum.RowCount() == 1 && !sum.Layout().IsVariable() && sum.Layout().Width() == 2 &&
                                  sum.GetDevice() == candidate.Device() && candidate.Schema().AccumulationKind() == PhysicalAccumulationKind::ConstantDensityVelocityPressure,
                              "invalid pressure projection operands");
        const auto flow = candidate.LocateBlock("flow");
        auto geometry = std::make_shared<CFV::FiniteVolumeRead>(_data->geometry.AcquireRead(compute.Context()));
        compute.SubmitArrays([geometry, target = pressureMean, column = flow.firstComponent + 3](auto where, auto integral, auto means)
                             { geometry->VisitCells([&](auto cells)
                                                    {
                                                        if (where.device == R::Device::Host())
                                                        {
                                                            const real offset = integral(0, 1) > 0 ? target - integral(0, 0) / integral(0, 1) : std::numeric_limits<real>::quiet_NaN();
                                                            OMP::ForRows(0, means.RowCount(), [&](index i)
                                                                         { if (cells.IsActive(i)) means(i, column) += offset; });
                                                        }
#ifdef DNDS_USE_CUDA
                                                        else
                                                            CUDA::ShiftPressure(where, cells, Table(means), target, Table(integral));
#endif
                                                    }); }, R::ReadAs<R::UniformTableRows>(sum), R::ReadWriteAs<R::UniformTableRows>(candidate.PhysicalField(flow.physicalField).Owned()));
    }
    std::function<std::vector<real>()> NonlinearOperators::SubmitLocalMeanScale(R::LocalCompute compute, const EquationDofs &mean, std::shared_ptr<LocalNorm> partial) const
    {
        _data->Check(compute, mean);
        Inputs inputs;
        const auto u = AddInput(mean, inputs);
        auto geometry = std::make_shared<CFV::FiniteVolumeRead>(_data->geometry.AcquireRead(compute.Context()));
        const bool onHost = compute.Context().device == R::Device::Host();
        auto host = [geometry = onHost ? std::move(geometry) : std::shared_ptr<CFV::FiniteVolumeRead>{}, u](auto input, auto, Result &result)
        {
            const auto layout = u.Components<const real>(input);
            geometry->VisitCells([&](auto cells)
                                 { return CPU::AccumulateMeanScale(layout.View(), cells, index(u.columns.size()),
                                                                   {result.norms.data(), index(result.norms.size())}, {result.workerSums.data(), index(result.workerSums.size())}); });
        };
#ifdef DNDS_USE_CUDA
        auto device = [geometry = !onHost ? std::move(geometry) : std::shared_ptr<CFV::FiniteVolumeRead>{}, u](auto context, auto input, auto, auto scratch, auto summary)
        { geometry->VisitCells([&](auto cells)
                               { return CUDA::MeasureMeanState(context, cells, Table(input[u.firstSlot]), scratch, summary); }); };
#else
        Unavailable device;
#endif
        auto read = _data->SubmitReduction(compute, mean.ComponentNumber(), std::move(inputs), {}, std::move(host), std::move(device), std::move(partial));
        return [read = std::move(read)]
        { return read().norms; };
    }
    std::vector<real> NonlinearOperators::MeasureMeanState(R::LocalCompute compute, const EquationDofs &mean) const
    {
        return SubmitLocalMeanScale(compute, mean, {})();
    }
    std::vector<real> NonlinearOperators::MeasureRateNorm(R::LocalCompute compute,
                                                          const EquationDofs &rate, int normOrder, OptionalRef<const EquationDofs> reference,
                                                          OptionalRef<const EquationDofs> rawACMRate) const
    {
        return SubmitRateNorm(compute, rate, normOrder, reference, rawACMRate, {})();
    }
    std::function<std::vector<real>()> NonlinearOperators::SubmitRateNorm(R::LocalCompute compute,
                                                                          const EquationDofs &rate, int normOrder, OptionalRef<const EquationDofs> reference,
                                                                          OptionalRef<const EquationDofs> rawACMRate, std::shared_ptr<LocalNorm> partialNorm) const
    {
        _data->Check(compute, rate);
        if (reference)
        {
            _data->Check(compute, *reference);
            rate.RequireCompatible(*reference);
        }
        if (rawACMRate)
        {
            _data->Check(compute, *rawACMRate);
            rate.RequireCompatible(*rawACMRate);
            DNDS_check_throw_info(rate.Schema().AccumulationKind() == PhysicalAccumulationKind::ConstantDensityVelocityPressure,
                                  "independent continuity norm requires ACM");
        }
        DNDS_check_throw_info(normOrder == 1 || normOrder == 2, "invalid nonlinear rate norm order");
        Inputs inputs;
        const auto u = AddInput(rate, inputs);
        const auto ref = reference ? std::optional(AddInput(*reference, inputs)) : std::nullopt;
        const auto raw = rawACMRate ? std::optional(AddInput(*rawACMRate, inputs)) : std::nullopt;
        auto geometry = std::make_shared<CFV::FiniteVolumeRead>(_data->geometry.AcquireRead(compute.Context()));
        const bool onHost = compute.Context().device == R::Device::Host();
        auto host = [geometry = onHost ? std::move(geometry) : std::shared_ptr<CFV::FiniteVolumeRead>{}, u, ref, raw, normOrder, masks = _data->wallConstraints, first = _data->ransFirst](auto input, auto, Result &result)
        {
            const auto values = u.Components<const real>(input);
            const auto reference = ref ? std::optional(ref->Components<const real>(input)) : std::nullopt;
            const auto spatial = raw ? std::optional(raw->Components<const real>(input)) : std::nullopt;
            result.status = geometry->VisitCells([&](auto cells)
                                                 { return CPU::MeasureRateNorm(values.View(), reference ? reference->View() : Algebra::DofComponentView<const real>{},
                                                                               cells, normOrder, {result.norms.data(), index(result.norms.size())},
                                                                               {result.workerSums.data(), index(result.workerSums.size())},
                                                                               spatial ? spatial->View() : Algebra::DofComponentView<const real>{},
                                                                               {masks.empty() ? nullptr : masks.data(), first}); });
        };
#ifdef DNDS_USE_CUDA
        auto device = [geometry = !onHost ? std::move(geometry) : std::shared_ptr<CFV::FiniteVolumeRead>{}, u, ref, raw, normOrder, masks = _data->wallConstraints, first = _data->ransFirst](auto context, auto input, auto, auto scratch, auto summary)
        { geometry->VisitCells([&](auto cells)
                               { return CUDA::MeasureRateNorm(context, cells, Table(input[u.firstSlot]),
                                                              ref ? Table(input[ref->firstSlot]) : CUDA::LinearReadRows{}, normOrder, scratch, summary,
                                                              raw ? Table(input[raw->firstSlot]) : CUDA::LinearReadRows{},
                                                              {masks.empty() ? nullptr : masks.View(context.device).data(), first}); }); };
#else
        Unavailable device;
#endif
        auto observe = _data->SubmitReduction(compute, rate.ComponentNumber() + bool(raw), std::move(inputs), {}, std::move(host), std::move(device), std::move(partialNorm));
        return [observe = std::move(observe)]
        { return observe().norms; };
    }
    void NonlinearOperators::SubmitScaleRate(R::LocalCompute compute,
                                             const EquationDofs &input, EquationDofs &output, bool multiply) const
    {
        _data->Check(compute, input);
        _data->CheckPair(input, output);
        Inputs inputs;
        Outputs outputs;
        const auto x = AddInput(input, inputs), y = AddOutput(output, outputs);
        auto geometry = std::make_shared<CFV::FiniteVolumeRead>(_data->geometry.AcquireRead(compute.Context()));
        compute.SubmitArrayBatch([geometry = std::move(geometry), x, y, multiply](R::ExecutionContext context, auto input, auto output)
                                 {
            if (context.device == R::Device::Host())
            {
                const auto from = x.Components<const real>(input);
                const auto to = y.Components<real>(output);
                if (multiply) geometry->VisitCells([&](auto cells) { return CPU::ScaleRateByVolume(from.View(), to.View(), cells, index(x.columns.size())); });
                else geometry->VisitCells([&](auto cells) { return CPU::NormalizeRateByVolume(from.View(), to.View(), cells, index(x.columns.size())); });
            }
            else
            {
#ifdef DNDS_USE_CUDA
                geometry->VisitCells([&](auto cells) { return CUDA::ScaleRateByVolume(context, cells, Table(input[x.firstSlot]), Table(output[y.firstSlot]), multiply); });
#else
                Unavailable{}();
#endif
            } }, std::move(inputs), std::move(outputs));
    }
    void NonlinearOperators::SubmitEquation(R::LocalCompute compute,
                                            const EquationDofs &mean, const EquationDofs &residual, EquationDofs &output, OptionalRef<EquationDofs> rate, real inverseDt, real rhsScale) const
    {
        _data->Check(compute, mean);
        _data->Check(compute, residual);
        _data->CheckPair(mean, output);
        _data->CheckPair(residual, output);
        if (rate)
        {
            _data->CheckPair(mean, *rate);
            _data->CheckPair(residual, *rate);
            _data->CheckPair(output, *rate);
        }
        DNDS_check_throw_info(std::isfinite(inverseDt) && inverseDt >= 0 && std::isfinite(rhsScale) && rhsScale >= 0, "invalid nonlinear equation coefficients");
        Inputs inputs;
        Outputs outputs;
        const auto u = AddInput(mean, inputs), r = AddInput(residual, inputs), y = AddOutput(output, outputs);
        const auto rateBinding = rate ? std::optional(AddOutput(*rate, outputs)) : std::nullopt;
        auto geometry = std::make_shared<CFV::FiniteVolumeRead>(_data->geometry.AcquireRead(compute.Context()));
        const auto accumulation = mean.Schema().AccumulationKind();
        compute.SubmitArrayBatch([geometry = std::move(geometry), u, r, y, rateBinding, accumulation, inverseDt, rhsScale](R::ExecutionContext context, auto input, auto output)
                                 {
            if (context.device == R::Device::Host())
            {
                const auto mean = u.Components<const real>(input), residual = r.Components<const real>(input);
                const auto target = y.Components<real>(output);
                NumericalStatus status;
                DispatchStageShape(accumulation, index(u.columns.size()), [&](auto kind, auto width)
                {
                    if (rateBinding)
                    {
                        const auto rate = rateBinding->Components<real>(output);
                        status = geometry->VisitCells([&](auto cells) { return CPU::AssembleEquationRows<StageAssembly::EquationAndRate, decltype(kind)::value, decltype(width)::value>(
                            mean.View(), residual.View(), target.View(), rate.View(), cells, index(u.columns.size()), inverseDt, rhsScale); });
                    }
                    else
                        status = geometry->VisitCells([&](auto cells) { return CPU::AssembleEquationRows<StageAssembly::Equation, decltype(kind)::value, decltype(width)::value>(
                            mean.View(), residual.View(), target.View(), nullptr, cells, index(u.columns.size()), inverseDt, rhsScale); });
                });
                DNDS_check_throw_info(status, "nonlinear equation row assembly failed");
            }
            else
            {
#ifdef DNDS_USE_CUDA
                geometry->VisitCells([&](auto cells) { return CUDA::AssembleEquation(context, cells, Table(input[u.firstSlot]), Table(input[r.firstSlot]),
                    Table(output[y.firstSlot]), rateBinding ? Table(output[rateBinding->firstSlot]) : CUDA::LinearWriteRows{}, inverseDt, rhsScale,
                    accumulation); });
#else
                Unavailable{}();
#endif
            } }, std::move(inputs), std::move(outputs));
    }
}
