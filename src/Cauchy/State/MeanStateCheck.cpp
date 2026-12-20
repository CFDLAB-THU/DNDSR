#include "Cauchy/State/MeanStateCheck.hpp"
#include "Cauchy/Implicit/IterationChecks.hpp"
#include "Cauchy/State/EquationArrayOperands.hpp"
#include "Cauchy/State/CPU/StatePropertiesKernels.hpp"
#ifdef DNDS_USE_CUDA
#    include "Cauchy/Discretization/CUDA/FiniteVolumeStateKernels.hpp"
#endif

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    using namespace EquationArrayOperands;
    struct MeanStateCheck::Data
    {
        Algebra::DofSpace space;
        AdmissibilityPolicy policy;
        R::ExecutionContext context;
        R::Array<uint8_t> activeRows;
        std::optional<CFV::FiniteVolumePlan> metrics;
#ifdef DNDS_USE_CUDA
        R::Array<CUDA::StateReductionValue> summary;
#endif
        Data(Algebra::DofSpace rows, AdmissibilityPolicy bounds, R::ExecutionContext where, std::optional<R::Array<uint8_t>> active)
            : space(std::move(rows)), policy(std::move(bounds)), context(where),
              activeRows(active ? *active : R::Array<uint8_t>(R::RowLayout::Dense(0, 1), where.device))
        {
            DNDS_check_throw_info(activeRows.GetDevice() == context.device && activeRows.Layout().Kind() == R::RowLayoutKind::Table &&
                                      activeRows.Layout().Width() == 1 && (!active || activeRows.RowCount() == index(space.OwnedRows())),
                                  "mean-state active row mask shape/placement differs");
            if (context.device == R::Device::Host())
                return;
#ifdef DNDS_USE_CUDA
            const auto thermal = policy.View().thermal;
            const int flowWidth = thermal.flowFirst < 0 ? 4 : 5;
            DNDS_check_throw_info(context.device.space == R::MemorySpace::CUDA &&
                                      thermal.independent == 0 && thermal.components == flowWidth + policy.RANS().components &&
                                      thermal.speciesEnergies[0].empty() && thermal.speciesEnergies[1].empty(),
                                  "CUDA mean-state check requires flow4 or flow5 with optional RANS");
            summary = R::Array<CUDA::StateReductionValue>(R::RowLayout::Dense(1, 1), context.device);
            summary.SetName("mean-state/check/summary", DNDS_ALLOCATION_SITE());
#else
            DNDS_check_throw_info(false, "CUDA mean-state check is not compiled");
#endif
        }
    };
    MeanStateCheck::MeanStateCheck(Algebra::DofSpace space, AdmissibilityPolicy policy, R::ExecutionContext context,
                                   std::optional<R::Array<uint8_t>> activeRows)
        : _data(std::make_shared<Data>(std::move(space), std::move(policy), context, std::move(activeRows))) {}
    MeanStateCheck::MeanStateCheck(CFV::FiniteVolumePlan metrics, AdmissibilityPolicy policy, R::ExecutionContext context)
        : _data(std::make_shared<Data>(metrics.Space(), std::move(policy), context, std::nullopt))
    {
        metrics.Validate();
        DNDS_check_throw_info(metrics.Device() == context.device, "mean-state metric placement differs");
        _data->metrics.emplace(std::move(metrics));
    }
    NumericalStatus MeanStateCheck::Evaluate(R::EagerEngine &engine, const R::ExecutionStream &stream, const EquationDofs &state) const
    {
        return EvaluateImpl(engine, stream, state, {});
    }
    void MeanStateCheck::Submit(R::EagerEngine &engine, const R::ExecutionStream &stream, const EquationDofs &state, IterationChecks &checks) const
    {
        (void)EvaluateImpl(engine, stream, state, std::ref(checks));
    }
    NumericalStatus MeanStateCheck::EvaluateImpl(R::EagerEngine &engine, const R::ExecutionStream &stream, const EquationDofs &state, OptionalRef<IterationChecks> checks) const
    {
        state.Validate();
        const auto retained = _data;
        const auto policy = retained->policy.View();
        DNDS_check_throw_info(engine.Owns(stream) && stream.Context().device == retained->context.device &&
                                  state.Device() == retained->context.device &&
                                  state.Space().Same(retained->space) && state.ComponentNumber() == policy.thermal.components,
                              "mean-state check stream, placement, space or width differs");
        Inputs inputs;
        const auto binding = AddInput(state, inputs);
        const auto geometry = retained->metrics ? std::make_shared<CFV::FiniteVolumeRead>(retained->metrics->AcquireRead(stream.Context())) : nullptr;
        if (retained->context.device == R::Device::Host())
        {
            const auto status = std::make_shared<NumericalStatus>();
            R::SubmitArrayBatch(engine, stream, [retained, geometry, binding, status](auto, auto input, auto, auto active)
                                {
                const auto layout = binding.Layout(input);
                if (geometry)
                    *status = geometry->VisitCells([&](auto cells) { return CPU::ValidateMeanState(layout.Descriptor(), retained->policy.View(), cells); });
                else
                    *status = CPU::ValidateMeanState(layout.Descriptor(), retained->policy.View(), active); }, std::move(inputs), Outputs{}, std::make_tuple(R::ReadAs<R::FixedRows<1>>(retained->activeRows)));
            if (checks)
            {
                checks->CaptureHost(IterationPhase::Candidate, [status]
                                    { return *status; });
                return {};
            }
            engine.Synchronize();
            return *status;
        }
#ifdef DNDS_USE_CUDA
        DNDS_check_throw_info(state.CoupledField().Owned().Layout().Kind() == R::RowLayoutKind::Table,
                              "CUDA mean-state check requires combined AoS");
        R::SubmitArrayBatch(engine, stream, [retained, geometry, binding](auto context, auto input, auto, auto summary, auto active)
                            {
            if (geometry)
                geometry->VisitCells([&](auto cells) { CUDA::AdmissibleMeans(context, Table(input[binding.firstSlot]), retained->policy.View(), summary, cells); });
            else
                CUDA::AdmissibleMeans(context, Table(input[binding.firstSlot]), retained->policy.View(), summary, active); }, std::move(inputs), Outputs{}, std::make_tuple(R::WriteAs<R::FixedRows<1>>(retained->summary), R::ReadAs<R::FixedRows<1>>(retained->activeRows)));
        if (checks)
        {
            auto row = R::Array<index>::FromStorage(R::RowLayout::Dense(1, 1), retained->summary.Storage().Subspan(offsetof(CUDA::StateReductionValue, firstInvalid), sizeof(index)));
            checks->CaptureInvalidRow(IterationPhase::Candidate, row);
            return {};
        }
        engine.Synchronize();
        const auto host = retained->summary.To(R::Device::Host(), stream.Context());
        const auto read = host.Read();
        const auto result = read.View<R::FixedRows<1>>()(0, 0);
        return result.value == 1 ? NumericalStatus{} : NumericalStatus{NumericalError::InvalidState, 1, result.firstInvalid};
#else
        DNDS_check_throw_info(false, "CUDA mean-state check is not compiled");
        return {NumericalError::UnsupportedRequest};
#endif
    }
}
