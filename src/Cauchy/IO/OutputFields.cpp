#include "Cauchy/IO/OutputFields.hpp"
#include "Cauchy/IO/CPU/OutputFieldsKernels.hpp"
#include "Cauchy/Physics/PointWorkerContexts.hpp"
#include "Cauchy/State/EquationArrayOperands.hpp"
#include "Cauchy/Core/NumericalFailure.hpp"
#include "CFV/Plans/FiniteVolumePlan.hpp"
#ifdef DNDS_USE_CUDA
#    include "Cauchy/IO/CUDA/OutputFieldsKernels.hpp"
#endif

namespace DNDS::Cauchy
{
    namespace R = Runtime;
    OutputFields OutputFields::Submit(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                      const EquationDofs &state, const EquationSystem &equation,
                                      std::optional<Physics::Chemistry::ChemicalWorkerPool> pool)
    {
        return SubmitImpl(engine, stream, state, equation, std::move(pool), {});
    }
    OutputFields OutputFields::Submit(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                      const CFV::FiniteVolumePlan &metrics, const EquationDofs &state, const EquationSystem &equation,
                                      std::optional<Physics::Chemistry::ChemicalWorkerPool> pool)
    {
        metrics.Validate();
        DNDS_check_throw_info(metrics.Space().Same(state.Space()) && metrics.Device() == stream.Context().device,
                              "output state space or placement differs from metrics");
        return SubmitImpl(engine, stream, state, equation, std::move(pool),
                          std::make_shared<CFV::FiniteVolumeRead>(metrics.AcquireRead(stream.Context())));
    }
    OutputFields OutputFields::SubmitImpl(R::EagerEngine &engine, const R::ExecutionStream &stream,
                                          const EquationDofs &state, const EquationSystem &equation,
                                          std::optional<Physics::Chemistry::ChemicalWorkerPool> pool,
                                          std::shared_ptr<CFV::FiniteVolumeRead> geometry)
    {
        state.RequireSchema(equation.Schema());
        DNDS_check_throw_info(engine.Owns(stream) && stream.Context().device == state.Device(), "output field stream and state placement differ");
        const int species = equation.HasMixture() ? equation.Mixture().SpeciesNumber() : 0;
#ifndef DNDS_USE_CUDA
        DNDS_check_throw_info(state.Device() == R::Device::Host(), "CUDA output fields are not compiled");
#endif
        if (state.Device() != R::Device::Host())
            DNDS_check_throw_info(state.Device().space == R::MemorySpace::CUDA && !equation.HasMixture() &&
                                      state.PhysicalFieldNumber() == 1 && state.ComponentNumber() >= (equation.IsACM() ? 4 : 5) && state.ComponentNumber() <= (equation.IsACM() ? 6 : 7) &&
                                      state.CoupledField().Owned().Layout().Kind() == R::RowLayoutKind::Table,
                                  "CUDA output requires combined AoS perfect-gas or constant-density ACM flow with optional SA/2EQ");
        OutputFields result;
        const index rows = index(state.Space().OwnedRows());
        result._values = R::Array<real>(R::RowLayout::Dense(rows, state.ComponentNumber() + (equation.IsACM() ? 0 : 6 + species)), state.Device());
        result._status = R::Array<NumericalStatus>(R::RowLayout::Dense(rows, 1), state.Device());
        result._values.SetName("output/preparedFields", DNDS_ALLOCATION_SITE());
        result._status.SetName("output/fieldStatus", DNDS_ALLOCATION_SITE());
        EquationArrayOperands::Inputs inputs;
        const auto binding = EquationArrayOperands::AddInput(state, inputs);
        R::SubmitArrayBatch(engine, stream, [binding, equation, pool, species, geometry](auto context, auto input, auto, auto output, auto status)
                            {
                                Geom::GeometryRows<uint8_t, 1> active;
                                if (geometry)
                                    active = geometry->VisitCells([device = context.device](auto cells) -> Geom::GeometryRows<uint8_t, 1>
                                                                  {
                                        if constexpr (std::is_same_v<decltype(cells), CFV::StoredFiniteVolumeCellView>)
                                        {
                                            if (!cells.active) return {};
                                            return {cells.active, nullptr, cells.NumCellProc(), 1, 1, nullptr, R::RowLayoutKind::Table, device};
                                        }
                                        else return cells.active; });
                                if (context.device == R::Device::Host())
                                {
                                    auto workers = MakeCPUPointWorkers<CPU::OutputFieldsWorker>(equation, pool, {});
                                    const auto layout = binding.Layout(input);
                                    CPU::PrepareOutputFields(layout.Descriptor(), species, output, status, {workers.data(), index(workers.size())}, active);
                                }
#ifdef DNDS_USE_CUDA
                                else if (equation.IsACM())
                                    CUDA::PrepareVelocityPressureOutput(context, EquationArrayOperands::Table(input[binding.firstSlot]), output, status, active);
                                else
                                    CUDA::PrepareOutputFields(context, equation.Gas(), EquationArrayOperands::Table(input[binding.firstSlot]), output, status, active);
#endif
                            },
                            std::move(inputs), EquationArrayOperands::Outputs{}, std::make_tuple(R::WriteAs<R::TableRows>(result._values), R::WriteAs<R::FixedRows<1>>(result._status)));
        return result;
    }
    R::Array<real> OutputFields::CopyToHost(R::ExecutionContext context) const
    {
        OutputStaging local;
        return CopyToHost(context, local);
    }
    R::Array<real> OutputFields::CopyToHost(R::ExecutionContext context, OutputStaging &batch) const
    {
        DNDS_check_throw_info(_values.Storage().IsIdle() && _status.Storage().IsIdle(), "output fields require completed production before host observation");
        const auto hostStatus = batch.HostValues(_status, context, "fieldStatus");
        const auto read = hostStatus.Read();
        const auto status = read.View<R::FixedRows<1>>();
        for (index iRow = 0; iRow < status.RowCount(); ++iRow)
            RequireNumericalSuccess(status(iRow, 0), "output point properties");
        return batch.HostValues(_values, context, "volumeFields");
    }
}
